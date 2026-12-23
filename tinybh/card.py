"""Standalone Tenstorrent Blackhole hardware interface, memory allocators, Ethernet discovery, and cross-card PCIe rings.

Zero dependency on tinybh.ir or tinygrad's runtime/device layers."""
from __future__ import annotations
import atexit, collections, contextlib, glob, mmap, os, struct, sys, time
from dataclasses import dataclass
from functools import cached_property
from tinybh import hw as fw
from tinybh.hw import cfg, pmc
from tinybh.hw.program import DATA_BASE, GRID_ROWS, L1_END, Grid, L1Overflow
from tinybh.sys import FileIOInterface, MMIOInterface, TLSFAllocator, visible_cards
from tinybh.helpers import getenv, round_up

# tt-kmd ioctl numbers (ioctl.h)
RESET_DEVICE, PIN_PAGES, LOCK_CTL, UNPIN_PAGES, ALLOCATE_TLB, CONFIGURE_TLB, SET_POWER_STATE = 6, 7, 8, 10, 11, 13, 15
SET_NOC_CLEANUP, NOC_READ = 14, 18
RESET_PCIE_LINK, RESET_ASIC, RESET_ASIC_DMC, RESET_POST = 1, 4, 5, 6
TLB_SIZE = 2 << 20
CARDS, FW_BANKS = ("p100a", "p150a", "p150b", "p150c"), (7, 8)

# ARC & telemetry tags (tt-system-firmware telemetry_bh.c)
ARC, ARC_BOOT_STATUS, TELEMETRY_DATA, TELEMETRY_PTR = (8, 0), 0x80030408, 0x80030430, 0x80030434
TAG_ETH_LIVE_STATUS, TAG_HEARTBEAT, TAG_TENSIX_COLS, TAG_ENABLED_ETH, TAG_GDDR_BANKS = 21, 32, 34, 35, 36
TAG_GDDR_MRISC_NOC2AXI_PORT, MRISC_PORTS = 72, 0x2

# Core reset & boot layout (fw/src/abi.hpp)
SOFT_RESET, RESET_ALL, RESET_BRISC, RESET_HOLD = 0xffb121b0, 0x47800, 1 << 11, 0x180bf
GRID_X, NUM_WORKERS, CP_NOC, WORK_READY, WORKER_BASE, ARG_BYTES = 0x20, 0x28, 0x2c, 0x34, 0x200, 0x1c0
STATE, STATE_SIZE, WPTR, READY, QUEUE_ABI, QUEUE_FW_BASE, DMA_NCRISC_BASE, DMA_RING, CP_RING = 0x80, 0x100, 0x80, 0xa0, 0xa4, 0x200, 0x4000, 0x9000, 0x5000
RING_DEPTH, RING_ENTRY = 64, 8
PKT_SIZE, PKT_EXEC, PKT_WAIT, PKT_SIGNAL, PKT_TIMESTAMP, PKT_COPY, PKT_LINK = 64, 1, 3, 4, 5, 7, 8
INLINE_BYTES, EXEC_INDIRECT = 128, 1
LINK_ASYNC = 2  # PKT_LINK p[1] flag: issue without blocking so multiple Ethernet channels run concurrently

# Ethernet channel -> NoC0 X at Y=1 (ERISC0 runs vendor firmware; ERISC1 runs fw/src/erisc.c)
ETH_X = (1, 16, 2, 15, 3, 14, 4, 13, 5, 12, 6, 11, 7, 10)
ERISC_PC, ERISC_RESET, ERISC_CODE, LINK_BOX = 0xffb14008, 1 << 12, 0x20000, 0x2c000

# DRAM virtual address space: bit 63 = DRAM, bits 56..62 = log2(4096) = 12, bits 0..55 = byte offset
DRAM_BASE, DRAM_PAGE, DRAM_BANK_SIZE = (1 << 63) | (12 << 56), 4096, 0xff000000
MAX_COPY = 1 << 30
ARENA_MIN = 32 << 20
STAGE_SLOTS, STAGE_CHUNK = 4, 1 << 20
WALL_CLOCK_HZ = 1350.0  # ticks per microsecond
TT_TIMEOUT_MS = float(getenv("TT_TIMEOUT_MS", 30000))

def tile(x:int, y:int) -> tuple[int, int]:
  """Logical worker (x, y) -> translated NoC0 coordinates (columns 8 and 9 are non-Tensix)."""
  return x + (1 if x < 7 else 3), y + 2

def _jal(imm:int, rd:int=0) -> int:
  return ((imm >> 20 & 1) << 31) | ((imm >> 1 & 0x3ff) << 21) | ((imm >> 11 & 1) << 20) | ((imm >> 12 & 0xff) << 12) | (rd << 7) | 0x6f

def until(what:str, fn, timeout:float=30.0):
  st = time.perf_counter()
  while not (ret := fn()):
    if time.perf_counter() - st > timeout: raise RuntimeError(f"timed out waiting for {what}")
  return ret

@dataclass
class Mem:
  """One allocation (or view) in DRAM, persistent worker L1, or IOMMU-pinned host memory."""
  card: Card
  addr: int
  nbytes: int
  space: str                 # "dram" | "l1" | "host"
  host: MMIOInterface|None = None
  _heap: TLSFAllocator|None = None
  _freed: bool = False
  _parent: Mem|None = None
  _contract: tuple|None = None

  @property
  def root(self): return self if self._parent is None else self._parent

  def check(self, *, write=False):
    if self.root._freed: raise ValueError("use of freed device memory")
    if self.space == "pending": raise ValueError("temporary belongs to a different or uncompiled graph")
    if write and self.root._contract: raise ValueError("cannot write a tensor with verified padding or value_range")

  def __del__(self):
    if self._parent is None and self.space != "pending" and not getattr(self.card, "_closed", True): self.free()

  def view(self, offset:int, nbytes:int) -> Mem:
    if offset < 0 or nbytes < 0 or offset + nbytes > self.nbytes: raise ValueError(f"slice [{offset}:{offset+nbytes}] out of {self.nbytes}")
    return Mem(self.card, self.addr + offset, nbytes, self.space,
               self.host.view(offset, nbytes) if self.host is not None else None, _parent=self.root)

  def free(self):
    if self.space == "pending": raise ValueError("graph temporaries expire automatically")
    if self._freed or (self._heap is None and id(self) not in self.card.l1_allocs): return
    self._freed = True
    self.card._free_mem(self)

class RingQueue:
  """One firmware command ring (CP compute queue or DMA copy queue) in uncached L1."""
  def __init__(self, card_or_dev, core:tuple[int, int], offset:int):
    self.card = getattr(card_or_dev, "iface", card_or_dev)
    self._owner = card_or_dev
    self.put = 0
    _, l1 = self.card.window(core)
    self.ring = l1.view(offset, RING_DEPTH * RING_ENTRY * 4, fmt="I").mv
    self.ptrs = l1.view(WPTR, 8, fmt="I").mv

  def submit(self, cmd_addr_or_buf, nbytes:int|None=None):
    if nbytes is None: cmd_addr, nbytes = cmd_addr_or_buf._buf, cmd_addr_or_buf.nbytes
    else: cmd_addr = cmd_addr_or_buf
    seq = (self.put + 1) & 0xffffffff
    if (seq - self.ptrs[1]) & 0xffffffff > RING_DEPTH:
      st = time.perf_counter()
      timeout_s = getattr(self.card, "timeout_s", TT_TIMEOUT_MS / 1000.0)
      while (seq - self.ptrs[1]) & 0xffffffff > RING_DEPTH:
        if time.perf_counter() - st > timeout_s:
          (getattr(self._owner, "on_device_hang", None) or self.card.on_hang)()
    at = (seq % RING_DEPTH) * RING_ENTRY
    self.ring[at], self.ring[at + 1], self.ring[at + 2] = cmd_addr & 0xffffffff, cmd_addr >> 32, nbytes
    self.ptrs[0] = self.put = seq

@dataclass(frozen=True)
class EthLink:
  """One directed Ethernet link between two cards."""
  src: Card
  dst: Card
  src_ch: int
  dst_ch: int
  @property
  def src_coord(self) -> int: return 64 + ETH_X[self.src_ch]
  @property
  def dst_coord(self) -> int: return 64 + ETH_X[self.dst_ch]

class SharedRing:
  """One pinned host ring buffer mapped via IOMMU into multiple cards simultaneously.
  Allows autonomous card->card PCIe transfers (PKT_WAIT + PKT_COPY + PKT_SIGNAL) with zero CPU memcpy."""
  def __init__(self, cards:tuple[Card, ...], slots:int=4, slot_bytes:int=1 << 20):
    self.cards, self.slots, self.slot_bytes = cards, slots, slot_bytes
    self.ctl_bytes = 4096  # keep slot payloads 4 KiB page-aligned for DRAM/PCIe DMA
    self.nbytes = round_up(self.ctl_bytes + slots * slot_bytes, mmap.PAGESIZE)
    self.va = FileIOInterface.anon_mmap(0, self.nbytes, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, 0)
    self.mv = MMIOInterface(self.va, self.nbytes)
    self.ctl = self.mv.view(0, 16, fmt="Q").mv  # [0]=prod, [1]=cons
    self.bus:dict[Card, int] = {}
    try:
      for c in cards: self.bus[c] = c.pin(self.va, self.nbytes)
    except BaseException:
      self.close()
      raise
    self.reset()

  def reset(self): self.ctl[0] = self.ctl[1] = 0
  def prod_addr(self, card:Card) -> int: return self.bus[card]
  def cons_addr(self, card:Card) -> int: return self.bus[card] + 8
  def slot_addr(self, card:Card, slot:int) -> int: return self.bus[card] + self.ctl_bytes + (slot % self.slots) * self.slot_bytes

  def close(self):
    if self.va is None: return
    for c in list(self.bus):
      with contextlib.suppress(OSError): c.unpin(self.va, self.nbytes)
    self.bus.clear()
    FileIOInterface.munmap(self.va, self.nbytes)
    self.va = None

class Card:
  """Standalone Tenstorrent Blackhole card (supports 8-bank P150 and 7-bank P100A)."""
  @staticmethod
  def attach(node:int, *, allow_reset:bool=False) -> Card:
    """Monitor a physical /dev/tenstorrent node without claiming it, voting power or booting firmware."""
    return _AttachedCard(node, allow_reset=allow_reset)

  def __init__(self, index:int=0, *, reset:bool|None=None, timeout_ms:float=TT_TIMEOUT_MS):
    cards = visible_cards()
    if index >= len(cards): raise RuntimeError(f"card {index} does not exist ({len(cards)} available)")
    self.index, self.name, self.timeout_s = index, f"TT:{index}" if index else "TT", timeout_ms / 1000.0
    do_reset = (getenv("TT_RESET", 0) == 1) if reset is None else reset
    node = self._reset(cards[index]) if do_reset else cards[index]
    self.node = node
    self.fd = FileIOInterface(f"/dev/tenstorrent/{node}", os.O_RDWR | os.O_CLOEXEC | os.O_APPEND)
    if not self.ioctl(LOCK_CTL, "IIB3xB3x", 4, 0, 20, 0)[-1]: raise RuntimeError(f"{self.name} is in use by another process")
    self._tlb_mmaps:list[int] = []
    (self.tlb, self.win), self.target = self.window(), None
    if do_reset:
      until(f"{self.name} ARC boot", lambda: self.read32(ARC, ARC_BOOT_STATUS) & 1)
      until(f"{self.name} ARC telemetry", lambda: self.telemetry(TAG_HEARTBEAT))
    sysfs = f"/sys/class/tenstorrent/tenstorrent!{node}"
    if not FileIOInterface.exists(iommu := f"{sysfs}/device/iommu_group/type") or not FileIOInterface(iommu).read().startswith("DMA"):
      raise RuntimeError("Blackhole requires IOMMU enabled for pinned host memory")
    if (card := FileIOInterface(f"{sysfs}/tt_card_type").read().strip()) not in CARDS: raise RuntimeError(f"unsupported TT card {card}")
    self.card = card
    self.set_power(True)
    cols = (self.telemetry(TAG_TENSIX_COLS) & 0x3fff).bit_count()
    banks = (self.telemetry(TAG_GDDR_BANKS) & 0xff).bit_count()
    self.eth_enabled = self.telemetry(TAG_ENABLED_ETH) & 0x3fff
    self.grid = Grid(cols, banks)
    if banks not in FW_BANKS: raise RuntimeError(f"{card} has {banks} DRAM banks, firmware supports {FW_BANKS}")
    try: mrisc = self.telemetry(TAG_GDDR_MRISC_NOC2AXI_PORT)
    except RuntimeError: mrisc = MRISC_PORTS
    if mrisc != MRISC_PORTS: raise RuntimeError(f"CMFW reports MRISC DRAM ports {mrisc:#x}, expected {MRISC_PORTS:#x}")
    *self.workers, self.cp, self.dma = [tile(x, y) for x in range(cols) for y in range(GRID_ROWS)]
    x0, y0 = self.workers[0]
    self.all_tiles = (x0, y0, *self.dma)
    self.rects = [(x0, y0, tile(cols - 2, 0)[0], self.dma[1]), (self.dma[0], y0, *self.workers[-1])]
    self.bcast = [self.window(r)[1] for r in self.rects]
    self.exchange_peer:Card|None = None
    self.eriscs:dict[int, tuple[tuple[int, int], int]] = {}  # ch -> (core, saved_soft_reset)
    self._boot()
    self.inline_args = INLINE_BYTES
    self.dram_heap = TLSFAllocator(banks * DRAM_BANK_SIZE, base=DRAM_BASE, block_size=banks * DRAM_PAGE)
    self.l1_allocs:dict[int, tuple[int, int, int]] = {}
    self._l1_limits:tuple[int, ...]|None = None
    self.host_arenas:dict[TLSFAllocator, tuple[int, int, int, MMIOInterface]] = {}
    self.deferred:collections.deque[tuple[int, Mem]] = collections.deque()
    self.compute = RingQueue(self, self.cp, CP_RING)
    self.copy_q = RingQueue(self, self.dma, DMA_RING)
    self.timeline = self.alloc_host(16)
    self.tl = self.timeline.host.view(0, 16, fmt="Q").mv  # [0]=done (GPU), [1]=submitted (host)
    self.tl[0] = self.tl[1] = 0
    self.stage = self.alloc_host(STAGE_SLOTS * STAGE_CHUNK)
    self.stagectl = self.alloc_host(32)
    self.reset_stage()
    self._closed = False
    atexit.register(self.close)

  # ---- KMD / MMIO ----

  def _reset(self, node:int) -> int:
    bdf = FileIOInterface.readlink(f"/sys/class/tenstorrent/tenstorrent!{node}/device").rsplit("/", 1)[-1]
    self.fd = FileIOInterface(f"/dev/tenstorrent/{node}", os.O_RDWR | os.O_CLOEXEC)
    with contextlib.suppress(OSError):
      if self.in_use(): raise RuntimeError(f"{self.name} is in use by another process")
    for flag in (RESET_PCIE_LINK, RESET_ASIC): self.reset_device(flag)
    def find() -> str|None:
      nodes = [p.rsplit("!", 1)[1] for p in glob.glob(f"/sys/bus/pci/devices/{bdf}/tenstorrent/tenstorrent!*")]
      return next((n for n in nodes if FileIOInterface.exists(f"/dev/tenstorrent/{n}")), None)
    time.sleep(2)
    node = int(until(f"{self.name} reset", find))
    self.fd = FileIOInterface(f"/dev/tenstorrent/{node}", os.O_RDWR | os.O_CLOEXEC)
    until(f"{self.name} config ready", lambda: not FileIOInterface(f"/sys/bus/pci/devices/{bdf}/config").read(5, binary=True)[4] & 0x40)
    self.reset_device(RESET_POST)
    return node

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
    for core, imgs in ((self.dma, zip((QUEUE_FW_BASE, DMA_NCRISC_BASE), fw.dma_images())), (self.cp, [(QUEUE_FW_BASE, fw.cp_image())])):
      self.at(core, STATE)[:STATE_SIZE] = bytes(STATE_SIZE)
      self.write32(core, cfg.DRAM_BANKS_ADDR, self.grid.banks)
      for base, img in imgs: self.at(core, base)[:len(img)] = img
      self.write32(core, 0, _jal(QUEUE_FW_BASE))
      self.write32(core, SOFT_RESET, RESET_ALL & ~RESET_BRISC)
      self._wait_for(core, READY)
      if self.read32(core, QUEUE_ABI) != fw.FW_ABI_VERSION: raise RuntimeError("firmware ABI mismatch: run make -C fw")
    self._boot_workers()

  def _boot_workers(self):
    for r in self.rects: self.write32(r, SOFT_RESET, RESET_ALL | RESET_HOLD)
    low = bytearray(WORKER_BASE)
    struct.pack_into("<I", low, 0, _jal(WORKER_BASE))
    struct.pack_into("<3I", low, GRID_X, self.grid.cols, 0, len(self.workers))
    struct.pack_into("<I", low, CP_NOC, self.cp[1] << 6 | self.cp[0])
    struct.pack_into("<I", low, cfg.DRAM_BANKS_ADDR, self.grid.banks)
    blob = bytes(low) + fw.worker_image()
    for w in self.bcast:
      w.mv[:4] = blob[:4]
      # Leave the ARC throttle word at 0x10 intact. BRISC initializes 0x14..0x1f.
      w.mv[GRID_X:len(blob)] = blob[GRID_X:]
    for r in self.rects: self.write32(r, SOFT_RESET, RESET_ALL & ~RESET_BRISC)
    for w in self.workers: self._wait_for(w, WORK_READY)

  def trained_eth(self) -> dict[int, tuple[tuple[int, ...], tuple[int, ...]]]:
    """Safely inspect ONLY enabled & trained Ethernet channels (never touching harvested cores!).
    Returns {ch: (local_id[4], remote_id[4])}."""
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
    img = fw.load_fw("erisc.bin")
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
    if self.read32(core, LINK_BOX + 4) != fw.FW_ABI_VERSION: raise RuntimeError("ERISC firmware ABI mismatch: run make -C fw")
    if set_worker_link or len(self.eriscs) == 1: self.configure_exchange([ch])

  def configure_exchange(self, channels:list[int]|tuple[int, ...]):
    """Assign workers round-robin across `channels` for multi-link striped FW_EXCHANGE (cid % k -> lane, cid // k -> slot)."""
    self.exchange_peer = None
    k = len(channels)
    if k == 0: return
    nocs = [1 << 30 | (1 << 6) | ETH_X[ch] for ch in channels]
    if k == 1:
      for r in self.rects:
        self.write32(r, cfg.LINK_NOC, nocs[0])
        self.write32(r, cfg.LINK_LINKS, 1)
    else:
      for cid, w in enumerate(self.workers):
        lane, slot = cid % k, cid // k
        self.at(w, cfg.LINK_NOC, "I")[0] = nocs[lane]
        self.at(w, cfg.LINK_RANK, "B")[0:12] = struct.pack("<3I", slot, lane, k)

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
    # Graph replay checks the same persistent reservations for every launch.
    if self._l1_limits is None:
      self._l1_limits = tuple(min((a for a, _, m in self.l1_allocs.values() if m >> i & 1), default=L1_END) for i in range(len(self.workers)))
    return self._l1_limits

  def check_l1(self, ends, name=""):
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
        if m._heap in self.host_arenas and len(m._heap.blocks) == 1:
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
    mask = (1 << len(self.workers))-1 if cores is None else cores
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
    self.l1_allocs[id(m)] = (addr, addr+size, mask)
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
    heap = TLSFAllocator(cap, base=base, block_size=64)
    self.host_arenas[heap] = (va, cap, base, mmio)
    addr = heap.alloc(sz)
    return Mem(self, addr, nbytes, "host", mmio.view(addr - base, nbytes), heap)

  def reset_stage(self): self.stagectl.host[0:24] = struct.pack("<3Q", *[STAGE_SLOTS] * 3)

  def wait_signal(self, mv, value:int, idx:int=0):
    if mv[idx] >= value: return
    st = time.perf_counter()
    while mv[idx] < value:
      if time.perf_counter() - st > self.timeout_s: self.on_hang()

  def sync(self): self.wait_signal(self.tl, int(self.tl[1]), 0)

  def on_hang(self):
    from tinybh.hw.debug import collect_hang_report
    msg = f"{self.name} hang detected (timeout {self.timeout_s*1000:.0f} ms)"
    try: msg += f"\n{self.name}: {collect_hang_report(self)}"
    except Exception as e: msg += f"\n{self.name} hang snapshot failed: {e!r}"
    try:
      chs = list(self.eriscs)
      self.stop_eth()
      self._boot()
      self.compute.put = self.copy_q.put = 0
      self.reset_stage()
      self.tl[0] = self.tl[1]
      for ch in chs: self.start_eth(ch)
      if chs: self.configure_exchange(chs)
    except Exception as e: msg += f"\nrecovery failed: {e!r}"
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
    with contextlib.suppress(OSError): self.ioctl(LOCK_CTL, "IIB3xB3x", 4, 1, 20, 0)  # release lock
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
    if 1 <= x <= 16 and 2 <= y < 2 + GRID_ROWS:
      raise PermissionError("worker reads require a powered Card, not Card.attach()")
    return self.ioctl(NOC_READ, "IIHHBB2xQQ", 32, 0, *core, 0, 4, addr, 0)[-1]

  def close(self): self.fd.close()

class Cluster:
  """Heterogeneous multi-card cluster (e.g. 2x P150 over multi-link Ethernet + 1x P100A over PCIe).
  Auto-discovers direct Ethernet links via safe ARC telemetry and lazily creates shared pinned host rings for PCIe pairs."""
  def __init__(self, cards:list[Card]|None=None, *, eth:bool=True):
    if cards is None: cards = [Card(i) for i in range(len(visible_cards()))]
    self.cards = list(cards)
    self.links:dict[tuple[Card, Card], list[EthLink]] = collections.defaultdict(list)
    self.rings:dict[tuple[Card, Card], SharedRing] = {}
    self.p2p:dict[tuple[Card, Card], int] = {}  # optional future direct PCIe P2P BAR aperture
    if eth and len(self.cards) > 1: self._discover_eth()
    atexit.register(self.close)

  def _discover_eth(self):
    info = {c: c.trained_eth() for c in self.cards}
    seen_pairs:set[tuple[int, int, int, int]] = set()
    for i, a in enumerate(self.cards):
      for j in range(i + 1, len(self.cards)):
        b = self.cards[j]
        for ch_a, (loc_a, rem_a) in info[a].items():
          for ch_b, (loc_b, rem_b) in info[b].items():
            if rem_a == loc_b and rem_b == loc_a and (i, ch_a, j, ch_b) not in seen_pairs:
              seen_pairs.add((i, ch_a, j, ch_b))
              a.start_eth(ch_a, set_worker_link=not self.links[a, b])
              b.start_eth(ch_b, set_worker_link=not self.links[b, a])
              self.links[a, b].append(EthLink(a, b, ch_a, ch_b))
              self.links[b, a].append(EthLink(b, a, ch_b, ch_a))
    # Configure multi-link striped FW_EXCHANGE on every linked pair (preserving matched lane order on both cards).
    configured:set[Card] = set()
    for (a, b), ls in self.links.items():
      if a not in configured and ls:
        a.configure_exchange([l.src_ch for l in ls])
        a.exchange_peer = b
        configured.add(a)

  def shared_ring(self, src:Card, dst:Card, *, slots:int=4, slot_bytes:int=1 << 20) -> SharedRing:
    key = (src, dst)
    if key not in self.rings: self.rings[key] = SharedRing((src, dst), slots=slots, slot_bytes=slot_bytes)
    return self.rings[key]

  def transport(self, src:Card, dst:Card, *, via:str|None=None) -> tuple[str, object]:
    """Select transport between two cards: 'eth' (multi-link ERISC1), 'p2p' (direct PCIe BAR), or 'pcie' (autonomous pinned host ring)."""
    if src is dst: return ("local", None)
    if via == "eth" or (via is None and self.links.get((src, dst))):
      if not (ls := self.links.get((src, dst))): raise ValueError(f"no Ethernet link between {src.name} and {dst.name}")
      return ("eth", ls)
    if via == "p2p" or (via is None and (src, dst) in self.p2p):
      if (src, dst) not in self.p2p: raise ValueError(f"no PCIe P2P mapping between {src.name} and {dst.name}")
      return ("p2p", self.p2p[src, dst])
    return ("pcie", self.shared_ring(src, dst))

  def sync(self):
    for c in self.cards: c.sync()

  def close(self):
    for r in list(self.rings.values()): r.close()
    self.rings.clear()
