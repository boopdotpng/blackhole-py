"""Single Blackhole card interface: KMD/PCIe, ARC telemetry, harvested grid boot, memory arenas, and queues."""
from __future__ import annotations
import atexit, collections, contextlib, mmap, os, struct, sys, time
from dataclasses import dataclass
from functools import cached_property
from tinybh.autogen.rv32 import jal as _jal
from tinybh.helpers import getenv, round_up
from tinybh.runtime import abi
from tinybh.runtime.abi import (ARENA_MIN, CP_NOC, CP_RING, DATA_BASE, DMA_NCRISC_BASE, DMA_RING, DRAM_BANKS_ADDR,
                                DRAM_BASE, DRAM_PAGE, ERISC_CODE, ERISC_PC, ERISC_RESET, ETH_X, FW_ABI_VERSION,
                                FW_SUPPORTED_BANKS, GRID_X, KERNEL_CTRL, L1_END, L1Overflow, LINK_BOX, LINK_LINKS,
                                LINK_NOC, LINK_RANK, NCRISC_GO, PKT_COPY, PKT_SIGNAL, PKT_SIZE, PKT_WAIT, QUEUE_ABI,
                                QUEUE_FW_BASE, READY, RING_DEPTH, RING_ENTRY, STAGE_CHUNK, STAGE_SLOTS, STATE,
                                STATE_SIZE, STEP_EPOCH, TRISC_BOOT, WORKER_BASE, WORK_READY, WPTR)
from tinybh.runtime.grid import DRAM_BANK_SIZE, Grid, MAX_ROWS
from tinybh.runtime.sys import Allocator, FileIOInterface, MMIOInterface, probe_sysfs, visible_cards

# tt-kmd ioctl numbers (ioctl.h)
RESET_DEVICE, PIN_PAGES, LOCK_CTL, UNPIN_PAGES, ALLOCATE_TLB, CONFIGURE_TLB, SET_POWER_STATE = 6, 7, 8, 10, 11, 13, 15
SET_NOC_CLEANUP, NOC_READ = 14, 18
RESET_PCIE_LINK, RESET_ASIC, RESET_ASIC_DMC, RESET_POST = 1, 4, 5, 6
TLB_SIZE = 2 << 20

# ARC & telemetry tags (tt-system-firmware telemetry_bh.c)
ARC, ARC_BOOT_STATUS, TELEMETRY_DATA, TELEMETRY_PTR = (8, 0), 0x80030408, 0x80030430, 0x80030434
TAG_ETH_LIVE_STATUS, TAG_HEARTBEAT, TAG_TENSIX_COLS, TAG_ENABLED_ETH, TAG_GDDR_BANKS = 21, 32, 34, 35, 36
TAG_GDDR_MRISC_NOC2AXI_PORT, MRISC_PORTS = 72, 0x2

SOFT_RESET, RESET_ALL, RESET_BRISC, RESET_HOLD = 0xFFB121B0, 0x47800, 1 << 11, 0x180BF
TT_TIMEOUT_MS = float(getenv("TT_TIMEOUT_MS", 30000))

def until(what:str, fn, timeout:float=30.0):
  st = time.perf_counter()
  while not (ret := fn()):
    if time.perf_counter() - st > timeout: raise RuntimeError(f"timed out waiting for {what}")
  return ret

@dataclass
class Mem:
  """One allocation (or view) in DRAM, persistent worker L1, IOMMU-pinned host memory, or a pending graph temp."""
  card: Card
  addr: int
  nbytes: int
  space: str                 # "dram" | "l1" | "host" | "pending"
  host: MMIOInterface | None = None
  _heap: Allocator | None = None
  _freed: bool = False
  _parent: Mem | None = None
  _graph: Any = None
  _views: list[Mem] | None = None

  @property
  def root(self) -> Mem: return self if self._parent is None else self._parent

  def check(self, graph:Any=None):
    if self.root._freed: raise ValueError("use of freed device memory")
    if self.space == "pending" and (graph is None or self.root._graph is not graph):
      raise ValueError("temporary belongs to an uncompiled or different CommandGraph")

  def __del__(self):
    if self._parent is None and self.space != "pending" and not getattr(self.card, "_closed", True): self.free()

  def view(self, offset:int, nbytes:int) -> Mem:
    if offset < 0 or nbytes < 0 or offset + nbytes > self.nbytes: raise ValueError(f"slice [{offset}:{offset+nbytes}] out of {self.nbytes}")
    v = Mem(self.card, self.addr + offset, nbytes, self.space,
            self.host.view(offset, nbytes) if self.host is not None else None, _parent=self.root)
    if self.space == "pending" and self.root._views is not None: self.root._views.append(v)
    return v

  def free(self):
    if self.space == "pending": raise ValueError("cannot free an uncompiled graph temporary")
    if self._freed or (self._heap is None and id(self) not in self.card.l1_allocs): return
    self._freed = True
    self.card._free_mem(self)

class RingQueue:
  """One firmware command ring (CP compute queue or DMA copy queue) in uncached L1."""
  def __init__(self, card:Card, core:tuple[int, int], offset:int):
    self.card, self.put = card, 0
    _, l1 = card.window(core)
    self.ring = l1.view(offset, RING_DEPTH * RING_ENTRY * 4, fmt="I").mv
    self.ptrs = l1.view(WPTR, 8, fmt="I").mv

  def submit(self, cmd_addr:int, nbytes:int):
    seq = (self.put + 1) & 0xffffffff
    if (seq - self.ptrs[1]) & 0xffffffff > RING_DEPTH:
      st = time.perf_counter()
      while (seq - self.ptrs[1]) & 0xffffffff > RING_DEPTH:
        if time.perf_counter() - st > self.card.timeout_s: self.card.on_hang()
    at = (seq % RING_DEPTH) * RING_ENTRY
    self.ring[at], self.ring[at + 1], self.ring[at + 2] = cmd_addr & 0xffffffff, cmd_addr >> 32, nbytes
    self.ptrs[0] = self.put = seq

class Card:
  """One Tenstorrent Blackhole ASIC (auto-detects P150 140/138, P100A 120/118, P300, or harvested grids via ARC telemetry)."""
  @staticmethod
  def attach(node:int, *, allow_reset:bool=False) -> Card:
    """Monitor a physical /dev/tenstorrent node without claiming it, voting power or booting firmware."""
    return _AttachedCard(node, allow_reset=allow_reset)

  def __init__(self, index:int=0, *, timeout_ms:float=TT_TIMEOUT_MS):
    cards = visible_cards()
    if index >= len(cards): raise RuntimeError(f"card {index} does not exist ({len(cards)} available)")
    self.index, self.name, self.timeout_s, self.node = index, f"TT:{index}" if index else "TT", timeout_ms / 1000.0, cards[index]
    self.fd = FileIOInterface(f"/dev/tenstorrent/{self.node}", os.O_RDWR | os.O_CLOEXEC | os.O_APPEND)
    if not self.ioctl(LOCK_CTL, "IIB3xB3x", 4, 0, 20, 0)[-1]: raise RuntimeError(f"{self.name} is in use by another process")
    self._tlb_mmaps: list[int] = []
    (self.tlb, self.win), self.target = self.window(), None
    info = probe_sysfs(self.node)
    if not info.iommu_dma: raise RuntimeError("Blackhole requires IOMMU enabled for pinned host memory")
    self.card = info.card_type or "blackhole"
    self.asic_id = info.asic_id
    self.bdf = info.bdf
    self.set_power(True)
    cols_mask = self.telemetry(TAG_TENSIX_COLS)
    banks_mask = self.telemetry(TAG_GDDR_BANKS)
    self.eth_enabled = self.telemetry(TAG_ENABLED_ETH) & 0x3fff
    self.grid = Grid.from_telemetry(cols_mask, banks_mask, self.eth_enabled, sku=self.card)
    if self.grid.banks not in FW_SUPPORTED_BANKS:
      raise RuntimeError(f"{self.card} has {self.grid.banks} DRAM banks, firmware supports {FW_SUPPORTED_BANKS}")
    try: mrisc = self.telemetry(TAG_GDDR_MRISC_NOC2AXI_PORT)
    except RuntimeError: mrisc = MRISC_PORTS
    if mrisc != MRISC_PORTS: raise RuntimeError(f"CMFW reports MRISC DRAM ports {mrisc:#x}, expected {MRISC_PORTS:#x}")
    self.workers = list(self.grid.worker_coords())
    self.cp, self.dma = self.grid.cp_coord, self.grid.dma_coord
    self.all_tiles = self.grid.all_tiles_rect()
    self.rects = list(self.grid.worker_rects())
    self.bcast = [self.window(r)[1] for r in self.rects]
    self.exchange_peer: Card | None = None
    self.eriscs: dict[int, tuple[tuple[int, int], int]] = {}  # ch -> (core, saved_soft_reset)
    self._boot()
    self.dram_heap = Allocator(self.grid.banks * DRAM_BANK_SIZE, base=DRAM_BASE, block_size=self.grid.banks * DRAM_PAGE)
    self.l1_allocs: dict[int, tuple[int, int, int]] = {}
    self._l1_limits: tuple[int, ...] | None = None
    self.host_arenas: dict[Allocator, tuple[int, int, int, MMIOInterface]] = {}
    self.deferred: collections.deque[tuple[int, Mem]] = collections.deque()
    self.compute = RingQueue(self, self.cp, CP_RING)
    self.copy_q = RingQueue(self, self.dma, DMA_RING)
    self.timeline = self.alloc_host(16)
    self.tl = self.timeline.host.view(0, 16, fmt="Q").mv  # [0]=done (GPU), [1]=submitted (host)
    self.tl[0] = self.tl[1] = 0
    self.stage = self.alloc_host(STAGE_SLOTS * STAGE_CHUNK)
    self.stagectl = self.alloc_host(32)
    self._dma_cmd = self.alloc_host(4096)
    self.reset_stage()
    self._closed = False
    atexit.register(self.close)

  # ---- KMD / MMIO ----

  def ioctl(self, nr:int, fmt:str, *args:int) -> tuple[int, ...]:
    self.fd.ioctl(0xfa00 | nr, data := bytearray(struct.pack("<" + fmt, *args)))
    return struct.unpack("<" + fmt, data)
  def in_use(self) -> bool: return bool(self.ioctl(LOCK_CTL, "IIB3xB3x", 4, 2, 20, 0)[-1] & 2)
  def reset_device(self, flag:int) -> bool: return self.ioctl(RESET_DEVICE, "IIII", 8, flag, 0, 0)[-1] == 0
  def set_power(self, on:bool): self.ioctl(SET_POWER_STATE, "IIBBH28x", 40, 0, 0, 15, 7 if on else 0)
  def pin(self, va:int, size:int) -> int: return self.ioctl(PIN_PAGES, "IIQQQQ", 16, 2, va, size, 0, 0)[-1]
  def unpin(self, va:int, size:int): self.ioctl(UNPIN_PAGES, "QQQ", va, size, 0)

  def window(self, core:tuple[int, ...]|None=None) -> tuple[int, MMIOInterface]:
    _, _, tlb, _, offset, _, _ = self.ioctl(ALLOCATE_TLB, "QQIIQQQ", TLB_SIZE, 0, 0, 0, 0, 0, 0)
    if core is not None: self.configure(tlb, core, 0)
    va = self.fd.mmap(0, TLB_SIZE, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, offset)
    self._tlb_mmaps.append(va)
    return tlb, MMIOInterface(va, TLB_SIZE)
  def configure(self, tlb:int, core:tuple[int, ...], addr:int):
    x0, y0, x1, y1 = core * (4 // len(core))
    self.ioctl(CONFIGURE_TLB, "IIQ4HBBB21x", tlb, 0, addr, x1, y1, x0, y0, 0, len(core) == 4, 1)

  def at(self, core:tuple[int, ...], addr:int, fmt:str="B") -> MMIOInterface:
    if self.target != (target := (core, addr & -TLB_SIZE)): self.configure(self.tlb, *target)
    self.target = target
    return self.win.view(addr % TLB_SIZE, fmt=fmt)
  def read32(self, core:tuple[int, ...], addr:int) -> int: return self.at(core, addr, "I")[0]
  def write32(self, core:tuple[int, ...], addr:int, val:int): self.at(core, addr, "I")[0] = val

  @cached_property
  def telemetry_table(self) -> dict[int, int]:
    table, data = self.read32(ARC, TELEMETRY_PTR), self.read32(ARC, TELEMETRY_DATA)
    if table in (0, 0xffffffff) or data in (0, 0xffffffff) or (self.read32(ARC, table) >> 16) & 0xff > 1:
      raise OSError("bad ARC telemetry table")
    count = self.read32(ARC, table + 4)
    if not 0 < count <= 256: raise OSError(f"invalid ARC telemetry count {count}")
    entries = (self.read32(ARC, table + 8 + 4 * i) for i in range(count))
    return {entry & 0xffff: data + 4 * (entry >> 16) for entry in entries}

  def telemetry(self, tag:int) -> int:
    if tag not in self.telemetry_table: raise RuntimeError(f"ARC has no telemetry tag {tag}")
    return self.read32(ARC, self.telemetry_table[tag])

  # ---- Firmware boot & Ethernet ----

  def _wait_for(self, core:tuple[int, int], addr:int): until(f"{self.name} core {core} boot", lambda: self.read32(core, addr) == 1, 5.0)

  def _boot(self):
    self.write32(self.all_tiles, SOFT_RESET, RESET_ALL | RESET_HOLD)
    for core, imgs in ((self.dma, zip((QUEUE_FW_BASE, DMA_NCRISC_BASE), abi.dma_images())), (self.cp, [(QUEUE_FW_BASE, abi.cp_image())])):
      self.at(core, STATE)[:STATE_SIZE] = bytes(STATE_SIZE)
      self.write32(core, DRAM_BANKS_ADDR, self.grid.banks)
      for base, img in imgs: self.at(core, base)[:len(img)] = img
      self.write32(core, 0, _jal(0, QUEUE_FW_BASE))
      self.write32(core, SOFT_RESET, RESET_ALL & ~RESET_BRISC)
      self._wait_for(core, READY)
      if self.read32(core, QUEUE_ABI) != FW_ABI_VERSION: raise RuntimeError("firmware ABI mismatch: run make -C fw")
    self._boot_workers()

  def _boot_workers(self):
    for r in self.rects: self.write32(r, SOFT_RESET, RESET_ALL | RESET_HOLD)
    low = bytearray(WORKER_BASE)
    struct.pack_into("<I", low, 0, _jal(0, WORKER_BASE))
    struct.pack_into("<3I", low, GRID_X, self.grid.cols, 0, len(self.workers))
    struct.pack_into("<I", low, CP_NOC, (self.cp[1] << 6) | self.cp[0])
    struct.pack_into("<I", low, DRAM_BANKS_ADDR, self.grid.banks)
    blob = bytes(low) + abi.worker_image()
    for w in self.bcast:
      w.mv[:4] = blob[:4]
      # Leave the ARC throttle word at 0x10 intact. BRISC initializes 0x14..0x1f.
      w.mv[GRID_X:len(blob)] = blob[GRID_X:]
    for r in self.rects: self.write32(r, SOFT_RESET, RESET_ALL & ~RESET_BRISC)
    for w in self.workers: self._wait_for(w, WORK_READY)

  def trained_eth(self) -> dict[int, tuple[tuple[int, ...], tuple[int, ...]]]:
    """Safely inspect ONLY enabled & trained Ethernet channels (never touching harvested cores!)."""
    live = (self.telemetry(TAG_ETH_LIVE_STATUS) >> 16) & self.eth_enabled
    out = {}
    for ch in range(len(ETH_X)):
      if not (live & (1 << ch)): continue
      core = (ETH_X[ch], 1)
      if self.read32(core, 0x7cc04) == 1 and self.read32(core, 0x7ce04) == 1:
        out[ch] = (tuple(self.at(core, 0x7cfc0, "I")[:4]), tuple(self.at(core, 0x7cfe0, "I")[:4]))
    return out

  def start_eth(self, ch:int, *, set_worker_link:bool=False):
    if ch in self.eriscs:
      if set_worker_link: self.configure_exchange([ch])
      return
    if not (self.eth_enabled & (1 << ch)): raise RuntimeError(f"{self.name}: Ethernet channel {ch} is harvested/disabled")
    core = (ETH_X[ch], 1)
    held = self.read32(core, SOFT_RESET)
    if (held & RESET_BRISC) or not (held & ERISC_RESET): raise RuntimeError(f"cannot claim ERISC1 on {self.name} {core} ({held:#x})")
    img = abi.erisc_image()
    if not 0 < len(img) <= 0x8000: raise ValueError("invalid ERISC image size")
    self.at(core, LINK_BOX)[:0x2000] = bytes(0x2000)
    self.write32(core, LINK_BOX + 8, self.grid.banks)
    self.at(core, ERISC_CODE)[:len(img)] = img
    if self.at(core, ERISC_CODE)[:len(img)] != img: raise RuntimeError("ERISC image readback mismatch")
    self.write32(core, ERISC_PC, ERISC_CODE)
    if not self.eriscs:
      self.ioctl(SET_NOC_CLEANUP, "IIBBBBIQQ", 32, 0, 1, *core, 0, 0, SOFT_RESET, held)
    self.eriscs[ch] = (core, held)
    self.write32(core, SOFT_RESET, held & ~ERISC_RESET)
    self._wait_for(core, LINK_BOX)
    if self.read32(core, LINK_BOX + 4) != FW_ABI_VERSION: raise RuntimeError("ERISC firmware ABI mismatch: run make -C fw")
    if set_worker_link or len(self.eriscs) == 1: self.configure_exchange([ch])

  def configure_exchange(self, channels:list[int] | tuple[int, ...]):
    """Assign workers round-robin across `channels` for multi-link striped FW_EXCHANGE."""
    self.exchange_peer = None
    k = len(channels)
    if k == 0: return
    nocs = [(1 << 30) | (1 << 6) | ETH_X[ch] for ch in channels]
    if k == 1:
      for r in self.rects:
        self.write32(r, LINK_NOC, nocs[0])
        self.write32(r, LINK_LINKS, 1)
    else:
      for cid, w in enumerate(self.workers):
        lane, slot = cid % k, cid // k
        self.at(w, LINK_NOC, "I")[0] = nocs[lane]
        self.at(w, LINK_RANK, "B")[0:12] = struct.pack("<3I", slot, lane, k)

  def stop_eth(self):
    self.exchange_peer = None
    if not self.eriscs: return
    for _, (core, held) in list(self.eriscs.items()):
      with contextlib.suppress(OSError): self.write32(core, SOFT_RESET, held)
    with contextlib.suppress(OSError): self.ioctl(SET_NOC_CLEANUP, "IIBBBBIQQ", 32, 0, 0, 0, 0, 0, 0, 0, 0)
    self.eriscs.clear()

  # ---- Memory & Sync ----

  @property
  def l1_limits(self) -> tuple[int, ...]:
    if self._l1_limits is None:
      self._l1_limits = tuple(min((a for a, _, m in self.l1_allocs.values() if (m >> i) & 1), default=L1_END)
                              for i in range(len(self.workers)))
    return self._l1_limits

  def check_l1(self, ends, name:str=""):
    """Verify per-worker scratch + temporary reservations fit below persistent L1."""
    self._reap()
    if not 0 < len(ends) <= len(self.workers): raise ValueError(f"{name}: invalid active worker count")
    limits = self.l1_limits[:len(ends)]
    if all(e <= l for e, l in zip(ends, limits)): return
    if self.deferred:
      self.sync()
      return self.check_l1(ends, name)
    i = next(i for i, (e, l) in enumerate(zip(ends, limits)) if e > l)
    raise L1Overflow(f"{self.name}: {name} reserves through {ends[i]:#x} on core {i}, persistent L1 starts at {limits[i]:#x}")

  def _reap(self):
    if not self.deferred: return
    done = self.tl[0]
    while self.deferred and self.deferred[0][0] <= done:
      _, m = self.deferred.popleft()
      if m.space == "l1":
        del self.l1_allocs[id(m)]
        self._l1_limits = None
      elif m._heap is not None:
        m._heap.free(m.addr)
        if m._heap in self.host_arenas and m._heap.empty:
          va, sz, _, _ = self.host_arenas.pop(m._heap)
          self.unpin(va, sz)
          FileIOInterface.munmap(va, sz)

  def _free_mem(self, m:Mem):
    self.deferred.append((int(self.tl[1]), m))
    self._reap()

  def alloc_dram(self, nbytes:int) -> Mem:
    self._reap()
    sz = round_up(max(1, nbytes), self.dram_heap.block_size)
    try: addr = self.dram_heap.alloc(sz)
    except MemoryError:
      self.sync(); self._reap()
      addr = self.dram_heap.alloc(sz)
    return Mem(self, addr, nbytes, "dram", None, self.dram_heap)

  def alloc_l1(self, nbytes:int, cores:int|None=None) -> Mem:
    self._reap()
    mask = ((1 << len(self.workers)) - 1) if cores is None else cores
    if not 0 < mask < (1 << len(self.workers)): raise ValueError("invalid L1 worker mask")
    size = round_up(max(64, nbytes), 64)
    addr = L1_END - size
    for lo, hi, used in sorted(self.l1_allocs.values(), reverse=True):
      if mask & used and addr < hi and lo < addr + size: addr = lo - size
    if addr < DATA_BASE:
      if not self.deferred: raise L1Overflow(f"cannot allocate {nbytes} bytes of persistent L1")
      self.sync()
      return self.alloc_l1(nbytes, mask)
    m = Mem(self, addr, nbytes, "l1")
    self.l1_allocs[id(m)] = (addr, addr + size, mask)
    self._l1_limits = None
    return m

  def alloc_host(self, nbytes:int) -> Mem:
    self._reap()
    sz = round_up(max(64, nbytes), 64)
    for heap, (_, _, base, mmio) in self.host_arenas.items():
      try:
        addr = heap.alloc(sz)
        return Mem(self, addr, nbytes, "host", mmio.view(addr - base, nbytes), heap)
      except MemoryError: pass
    cap = round_up(max(ARENA_MIN, 1 << (sz - 1).bit_length(), sum(h.size for h in self.host_arenas)), mmap.PAGESIZE)
    va = FileIOInterface.anon_mmap(0, cap, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, 0)
    base = self.pin(va, cap)
    mmio = MMIOInterface(va, cap)
    heap = Allocator(cap, base=base, block_size=64)
    self.host_arenas[heap] = (va, cap, base, mmio)
    addr = heap.alloc(sz)
    return Mem(self, addr, nbytes, "host", mmio.view(addr - base, nbytes), heap)

  def reset_stage(self): self.stagectl.host[0:24] = struct.pack("<3Q", *[STAGE_SLOTS] * 3)

  def _dma_copy(self, dst:int, src:int, nbytes:int):
    mv, seq = self._dma_cmd.host.mv, int(self.tl[1])
    mv[:3 * PKT_SIZE] = bytes(3 * PKT_SIZE)
    struct.pack_into("<IIQQ", mv, 0, PKT_WAIT, 0, self.timeline.addr, seq)
    struct.pack_into("<IIQQI", mv, PKT_SIZE, PKT_COPY, 0, dst, src, nbytes)
    struct.pack_into("<IIQQ", mv, 2 * PKT_SIZE, PKT_SIGNAL, 0, self.timeline.addr, seq + 1)
    self.copy_q.submit(self._dma_cmd.addr, 3 * PKT_SIZE)
    self.tl[1] = seq + 1
    self.sync()

  def copy_host(self, cin:bool, addr:int, raw:bytes|bytearray|memoryview, nbytes:int|None=None):
    """Synchronous host <-> DRAM copy reusing Card.stage (no throwaway CommandGraph allocation)."""
    mv = memoryview(raw).cast("B")
    nb = mv.nbytes if nbytes is None else nbytes
    stage, cap = self.stage.host.mv, self.stage.nbytes
    self.sync()
    for off in range(0, nb, cap):
      take = min(cap, nb - off)
      if cin: stage[:take] = mv[off:off + take]
      self._dma_copy(addr + off if cin else self.stage.addr, self.stage.addr if cin else addr + off, take)
      if not cin: mv[off:off + take] = stage[:take]

  def wait_signal(self, mv, value:int, idx:int=0):
    if mv[idx] >= value: return
    st = time.perf_counter()
    while mv[idx] < value:
      if time.perf_counter() - st > self.timeout_s: self.on_hang()

  def sync(self): self.wait_signal(self.tl, int(self.tl[1]), 0)

  def hang_report(self, *, max_workers:int=8) -> str:
    """Best-effort CP, DMA, and worker status snapshot read over PCIe/NoC on timeout."""
    errors = 0
    def read(core, addr:int) -> int|None:
      nonlocal errors
      try: return int(self.read32(core, addr))
      except Exception: errors += 1; return None
    fmt = lambda v: "?" if v is None else str(v) if v < 10 else hex(v)
    fields = lambda st: " ".join(f"{k}={fmt(v)}" for k, v in st.items())
    lines = ["Blackhole hang snapshot"]
    progress = (("CP", self.cp, ("CP_WORK_DONE", "CP_PROG_COUNT", "CP_CODE_GEN", "CP_PMC_DONE")),
                ("DMA", self.dma, ("DMA_COPY_GO", "DMA_COPY_DONE", "DMA_PIPE_PROD", "DMA_PIPE_CONS")))
    for name, core, counters in progress:
      state = {k: read(core, a) for k, a in (("WPTR", WPTR), ("RPTR", WPTR + 4), ("READY", READY))}
      lines.append(f"  {name} {core} {fields(state)}")
      lines.append("    " + fields({key: read(core, getattr(abi, key)) for key in counters}))
      code = read(core, abi.QUEUE_FAULT)
      if code:
        fault = abi.QUEUE_FAULT_NAMES[code] if code < len(abi.QUEUE_FAULT_NAMES) else fmt(code)
        detail = {key: read(core, abi.QUEUE_FAULT + i * 4)
                  for i, key in enumerate(("seq", "offset", "opcode", "expected", "remaining"), 1)}
        lines.append(f"    fault={fault} {fields(detail)}")
      elif opcode := read(core, abi.QUEUE_DEBUG):
        lines.append(f"    last_opcode={fmt(opcode)} offset={fmt(read(core, abi.QUEUE_DEBUG + 4))}")
    status = (("WORK_READY", WORK_READY), ("STEP_EPOCH", STEP_EPOCH), ("NCRISC_GO", NCRISC_GO), ("TRISC_BOOT", TRISC_BOOT), ("SOFT_RESET", SOFT_RESET))
    idle, stuck, unknown = 0, [], []
    for core in self.workers:
      st = {k: read(core, a) for k, a in status}
      if st["WORK_READY"] == 0 or st["STEP_EPOCH"] or st["NCRISC_GO"] or st["TRISC_BOOT"] == 0 or st["SOFT_RESET"]: stuck.append((core, st))
      elif None in st.values(): unknown.append(core)
      else: idle += 1
    lines.append(f"  workers: {idle} idle, {len(stuck)} stuck, {len(unknown)} unknown")
    if unknown: lines.append("  unreadable: " + ", ".join(map(str, unknown)))
    for core, st in stuck[:max(0, max_workers)]:
      lines.append(f"  {core} {fields(st)}")
      before = errors
      counters = [f"{a:#x}={fmt(v)}" for a in range(KERNEL_CTRL, KERNEL_CTRL + 0x100, 4) if (v := read(core, a))]
      if errors > before: counters.append(f"{errors - before} unreadable")
      lines.append("    CB: " + (" ".join(counters) or "all zero"))
    if len(stuck) > max_workers: lines.append("  other stuck: " + ", ".join(str(c) for c, _ in stuck[max_workers:]))
    if errors: lines.append(f"  {errors} read errors (?)")
    return "\n".join(lines)

  def on_hang(self):
    msg = f"{self.name} hang detected (timeout {self.timeout_s * 1000:.0f} ms)"
    try: msg += f"\n{self.name}: {self.hang_report()}"
    except Exception as e: msg += f"\n{self.name} hang snapshot failed: {e!r}"
    raise RuntimeError(msg)

  def close(self):
    if self._closed: return
    self._closed = True
    atexit.unregister(self.close)
    with contextlib.suppress(Exception): self.sync()
    self.stop_eth()
    for va, sz, _, _ in list(self.host_arenas.values()):
      with contextlib.suppress(OSError): self.unpin(va, sz)
      if not sys.is_finalizing():
        with contextlib.suppress(OSError): FileIOInterface.munmap(va, sz)
    self.host_arenas.clear()
    with contextlib.suppress(OSError): self.write32(self.all_tiles, SOFT_RESET, RESET_ALL | RESET_HOLD)
    with contextlib.suppress(OSError): self.set_power(False)
    with contextlib.suppress(OSError): self.ioctl(LOCK_CTL, "IIB3xB3x", 4, 1, 20, 0)
    if not sys.is_finalizing():
      for va in self._tlb_mmaps:
        with contextlib.suppress(OSError): FileIOInterface.munmap(va, TLB_SIZE)
    self._tlb_mmaps.clear()
    with contextlib.suppress(OSError): self.fd.close()

class _AttachedCard(Card):
  """Use tt-kmd's reset-safe NOC_READ instead of mapping a TLB into the monitoring process."""
  def __init__(self, node:int, *, allow_reset:bool):
    self.node, self.allow_reset = node, allow_reset
    flags = os.O_RDWR if allow_reset else os.O_RDONLY
    self.fd = FileIOInterface(f"/dev/tenstorrent/{node}", flags | os.O_CLOEXEC | os.O_APPEND | os.O_NONBLOCK)

  def ioctl(self, nr:int, fmt:str, *args:int) -> tuple[int, ...]:
    if nr != NOC_READ and not (nr == LOCK_CTL and args[1] == 2):
      if not self.allow_reset or nr not in (RESET_DEVICE, SET_POWER_STATE): raise PermissionError("read-only card attachment")
    return super().ioctl(nr, fmt, *args)

  def read32(self, core:tuple[int, ...], addr:int) -> int:
    # Passive monitors hold no power vote. A read from a clock-gated Tensix can hang PCIe.
    x, y = core
    if 1 <= x <= 16 and 2 <= y < 2 + MAX_ROWS:
      raise PermissionError("worker reads require a powered Card, not Card.attach()")
    return self.ioctl(NOC_READ, "IIHHBB2xQQ", 32, 0, *core, 0, 4, addr, 0)[-1]

  def close(self): self.fd.close()
