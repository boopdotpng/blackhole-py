"""Single-card Blackhole device interface (`Card`), resident firmware boot, DRAM/L1 heaps (`Mem`), and queue dispatch."""
from __future__ import annotations
import atexit, collections, contextlib, mmap, os, struct, sys, time
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Callable, TypeVar, cast
from tinybh.helpers import getenv, round_up
from tinybh.runtime import abi
from tinybh.runtime.grid import DRAM_BANK_SIZE, Grid
from tinybh.runtime.sys import Allocator, FileIOInterface, MMIOInterface, probe_sysfs, visible_cards

PIN_PAGES, LOCK_CTL, UNPIN_PAGES, ALLOCATE_TLB, CONFIGURE_TLB, SET_NOC_CLEANUP, SET_POWER_STATE = 7, 8, 10, 11, 13, 14, 15
TLB_SIZE, MRISC_PORTS, BOOT_RESULTS = 2 << 20, 0x2, 0x7CC00
ARC, ARC_BOOT_STATUS, TELEMETRY_DATA, TELEMETRY_PTR = (8, 0), 0x80030408, 0x80030430, 0x80030434
TAG_L2CPUCLK0, TAG_ETH_LIVE_STATUS, TAG_HEARTBEAT, TAG_TENSIX_COLS, TAG_ENABLED_ETH, TAG_GDDR_BANKS, TAG_ENABLED_L2CPU, TAG_GDDR_MRISC = (
  17, 21, 32, 34, 35, 36, 37, 72)
L2CPU_RESET_REG, PLL4_CNTL1, PLL4_CNTL5 = 0x80030014, 0x80020504, 0x80020514
X280_PERIPH_HI = 0xFFFF_F7FE_FFF1_0000
X280_RESET_VEC_HI, X280_SCRATCH_HI, X280_RNMI_TRIG_HI, X280_RNMI_VEC_HI = (
  X280_PERIPH_HI, X280_PERIPH_HI + 0x100, X280_PERIPH_HI + 0x414, X280_PERIPH_HI + 0x418)
X280_SCRATCH_PA, X280_CCACHE_WAYEN = 0x0000_2001_0100, 0x0000_0201_0008
X280_CLUSTERS = (abi.X280_TILE, (8, 9), (8, 5), (8, 7))
X280_CLUSTER_BASES = (abi.X280_DDR_BASE,) * 3 + (abi.X280_DDR_BASE + 0x400000,)
X280_CLUSTER_LOCAL_BANKS = (5, 6, 7, 7)
X280_PLL_SOLUTIONS = {200: (128, (15, 15, 15, 15)), 1750: (140, (1, 1, 1, 1))}
SOFT_RESET, RESET_ALL, RESET_BRISC, RESET_HOLD = 0xFFB121B0, 0x47800, 1 << 11, 0x180BF
TT_TIMEOUT_MS = float(getenv("TT_TIMEOUT_MS", 30000))
_T = TypeVar("_T")

def until(what:str, fn, timeout:float=30.0, *, step:float=0.0, on_timeout=None):
  """Poll `fn()` until it returns a value other than `None` or `False`, raising `RuntimeError` after `timeout` seconds."""
  if (ret := fn()) is not None and ret is not False: return ret
  end = time.perf_counter() + timeout
  while (ret := fn()) is None or ret is False:
    if time.perf_counter() > end:
      if on_timeout: on_timeout()
      raise RuntimeError(f"timed out waiting for {what}")
    if step: time.sleep(step)
  return ret

@dataclass(slots=True)
class Mem:
  """Backing allocation handle for device DRAM, per-worker L1 SRAM, or pinned host memory."""
  card: Card
  addr: int
  nbytes: int
  space: str                 # "dram" | "l1" | "host"
  host: MMIOInterface | _NullMem | None = None
  _heap: Allocator | None = None
  _freed: bool = False
  _parent: Mem | None = None
  @property
  def root(self) -> Mem: return self if self._parent is None else self._parent
  def check(self, graph:Any=None) -> None:
    if self.root._freed: raise ValueError("use of freed device memory")
  def __del__(self):
    if self._parent is None and not getattr(self.card, "_closed", True): self.free()
  def view(self, offset:int, nbytes:int) -> Mem:
    if offset < 0 or nbytes < 0 or offset + nbytes > self.nbytes: raise ValueError(f"slice [{offset}:{offset + nbytes}] out of {self.nbytes}")
    return Mem(self.card, self.addr + offset, nbytes, self.space,
               self.host.view(offset, nbytes) if self.host is not None else None, _parent=self.root)
  def free(self) -> None:
    if self._freed or (self._heap is None and id(self) not in self.card.l1_allocs): return
    self._freed = True
    self.card._free_mem(self)

class RingQueue:
  """One ordered X280 ring. Small streams live in the same MMIO window as the descriptors."""
  def __init__(self, card:Card):
    self.card, win = card, card._x280_win
    self.ring = win.view(abi.X280_RING_OFF, abi.RING_DEPTH * abi.RING_ENTRY * 4, fmt="I").mv
    self.ptrs = win.view(abi.X280_CTRL_OFF, 8, fmt="I").mv
    self.inline = win.view(abi.X280_INLINE_OFF, abi.INLINE_SLOTS * abi.INLINE_BYTES, fmt="Q").mv
    struct.pack_into("<Q", win.mv, abi.X280_CTRL_OFF + 8, card.timeline.addr)

  def submit(self, cmd_addr:int, cmd:memoryview, seq:int):
    inline = (nbytes := cmd.nbytes) <= abi.INLINE_BYTES
    depth = abi.INLINE_SLOTS if inline else abi.RING_DEPTH
    until("ring slot", lambda: (seq - self.ptrs[1]) & 0xffffffff <= depth, self.card.timeout_s, on_timeout=self.card.on_hang)
    if inline:
      off = (seq % abi.INLINE_SLOTS) * abi.INLINE_BYTES
      self.inline[off // 8:(off + nbytes) // 8] = cmd.cast("Q")
      cmd_addr = (1 << 63) | (abi.X280_INLINE_OFF + off)
    at = (seq % abi.RING_DEPTH) * abi.RING_ENTRY
    self.ring[at], self.ring[at + 1], self.ring[at + 2] = cmd_addr & 0xffffffff, cmd_addr >> 32, nbytes
    self.ptrs[0] = seq

@dataclass(frozen=True, slots=True)
class Workers:
  """Worker-set handle (`card.all`) binding both a `Card` and all of its active worker cores."""
  card: Card
  def __len__(self) -> int: return self.card.grid.workers
  @property
  def mask(self) -> int: return (1 << len(self)) - 1

class Card:
  """Single Tenstorrent Blackhole card handle managing firmware, DRAM/L1/host heaps, MMIO, and the X280 command ring."""
  @property
  def all(self) -> Workers: return Workers(self)

  def _init_heaps(self):
    self.workers = list(self.grid.worker_coords())
    self.dram_heap = Allocator(self.grid.banks * DRAM_BANK_SIZE, base=abi.DRAM_BASE, block_size=self.grid.banks * abi.DRAM_PAGE)
    self.l1_allocs, self._l1_limits, self.host_arenas, self.deferred = {}, None, {}, collections.deque()
    self.exchange_peer, self._viz_oob, self._closed = None, None, False
    self.timeline = self.alloc_host(16)
    assert self.timeline.host is not None
    self.tl = self.timeline.host.view(0, 16, fmt="I").mv  # [0]=done (X280), [1]=submitted (host)
    self.tl[0] = self.tl[1] = 0

  def __init__(self, index:int=0, *, timeout_ms:float=TT_TIMEOUT_MS):
    if not 0 <= index < len(cards := visible_cards()): raise RuntimeError(f"card {index} does not exist ({len(cards)} available)")
    self.index, self.name, self.timeout_s, self.node = index, f"TT:{index}" if index else "TT", timeout_ms / 1000.0, cards[index]
    self.fd = FileIOInterface(f"/dev/tenstorrent/{self.node}", os.O_RDWR | os.O_CLOEXEC | os.O_APPEND)
    if not self.ioctl(LOCK_CTL, "IIB3xB3x", 4, 0, 20, 0)[-1]: raise RuntimeError(f"{self.name} is in use by another process")
    self._tlb_mmaps: list[int] = []
    (self.tlb, self.win), self.target = self.window(), None
    if not (info := probe_sysfs(self.node)).iommu_dma: raise RuntimeError("Blackhole requires IOMMU enabled for pinned host memory")
    self.sku, self.asic_id, self.bdf = info.card_type or "blackhole", info.asic_id, info.bdf
    self.set_power(True)
    self.eth_enabled = self.telemetry(TAG_ENABLED_ETH) & 0x3fff
    self.grid = Grid.from_telemetry(self.telemetry(TAG_TENSIX_COLS), self.telemetry(TAG_GDDR_BANKS), self.eth_enabled, sku=self.sku)
    if self.grid.banks not in abi.FW_SUPPORTED_BANKS:
      raise RuntimeError(f"{self.sku} has {self.grid.banks} DRAM banks, firmware supports {abi.FW_SUPPORTED_BANKS}")
    try: mrisc = self.telemetry(TAG_GDDR_MRISC)
    except RuntimeError: mrisc = MRISC_PORTS
    if mrisc != MRISC_PORTS: raise RuntimeError(f"CMFW reports MRISC DRAM ports {mrisc:#x}, expected {MRISC_PORTS:#x}")
    self.all_tiles, self.eriscs = self.grid.all_tiles_rect(), {}
    self._x280_win = self.window(abi.X280_TILE, abi.X280_DDR_BASE)[1]
    self.write32(self.all_tiles, SOFT_RESET, RESET_ALL | RESET_HOLD)
    self._init_heaps()
    self._boot_x280()
    self._boot_workers()
    self.ring = RingQueue(self)
    self.stage = self.alloc_host(abi.STAGE_SLOTS * abi.STAGE_CHUNK)
    atexit.register(self.close)

  # ---- KMD / MMIO ----

  def ioctl(self, nr:int, fmt:str, *args:int) -> tuple[int, ...]:
    self.fd.ioctl(0xfa00 | nr, data := bytearray(struct.pack("<" + fmt, *args)))
    return struct.unpack("<" + fmt, data)
  def set_power(self, on:bool): self.ioctl(SET_POWER_STATE, "IIBBH28x", 40, 0, 0, 15, 15 if on else 0)
  def pin(self, va:int, size:int) -> int: return self.ioctl(PIN_PAGES, "IIQQQQ", 16, 2, va, size, 0, 0)[-1]
  def unpin(self, va:int, size:int): self.ioctl(UNPIN_PAGES, "QQQ", va, size, 0)
  def window(self, core:tuple[int, ...]|None=None, addr:int=0) -> tuple[int, MMIOInterface]:
    _, _, tlb, _, offset, _, _ = self.ioctl(ALLOCATE_TLB, "QQIIQQQ", TLB_SIZE, 0, 0, 0, 0, 0, 0)
    if core is not None: self.configure(tlb, core, addr)
    self._tlb_mmaps.append(va := self.fd.mmap(0, TLB_SIZE, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, offset))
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
    if not 0 < (count := self.read32(ARC, table + 4)) <= 256: raise OSError(f"invalid ARC telemetry count {count}")
    return {(e := self.read32(ARC, table + 8 + 4 * i)) & 0xffff: data + 4 * (e >> 16) for i in range(count)}

  def telemetry(self, tag:int) -> int:
    if tag not in self.telemetry_table: raise RuntimeError(f"ARC has no telemetry tag {tag}")
    return self.read32(ARC, self.telemetry_table[tag])

  # ---- Firmware boot & Ethernet ----

  def _wait_for(self, core:tuple[int, int], addr:int): until(f"{self.name} core {core} boot", lambda: self.read32(core, addr) == 1, 5.0)

  def _slew_pll4(self, target_mhz:int):
    fb_tgt, pd_tgt = X280_PLL_SOLUTIONS[target_mhz]
    c1, c5 = self.read32(ARC, PLL4_CNTL1), self.read32(ARC, PLL4_CNTL5)
    low16, fb, pd = c1 & 0xFFFF, (c1 >> 16) & 0xFFFF, [(c5 >> (8 * i)) & 0xFF for i in range(4)]
    def step_pd(up:bool):
      for i in range(4):
        while (pd[i] < pd_tgt[i]) if up else (pd[i] > pd_tgt[i]):
          pd[i] += 1 if up else -1
          self.write32(ARC, PLL4_CNTL5, pd[0] | (pd[1] << 8) | (pd[2] << 16) | (pd[3] << 24))
    step_pd(True)
    while fb != fb_tgt:
      fb += 1 if fb_tgt > fb else -1
      self.write32(ARC, PLL4_CNTL1, (fb << 16) | low16)
    step_pd(False)
    if TAG_L2CPUCLK0 in self.telemetry_table:
      until(f"PLL4 {target_mhz} MHz", lambda: self.telemetry(TAG_L2CPUCLK0) == target_mhz or None, 2.0, step=0.01)

  def _boot_x280(self):
    win, has_clk = self._x280_win, TAG_L2CPUCLK0 in self.telemetry_table
    if has_clk: until("PLL4 clock enable", lambda: self.telemetry(TAG_L2CPUCLK0) > 0 or None, 2.0, step=0.01)
    rst = self.read32(ARC, L2CPU_RESET_REG)
    padded = lambda name: (b := abi.load_fw(name)) + bytes((-len(b)) & 3)
    padded_fw, padded_rnmi = padded("x280.bin"), padded("rnmi.bin")
    en_l2 = self.telemetry(TAG_ENABLED_L2CPU) if TAG_ENABLED_L2CPU in self.telemetry_table else 1
    if not en_l2 & 1: raise RuntimeError(f"{self.name} requires X280 cluster 0 for dispatch")
    want = [cid for cid in range(4) if (en_l2 >> cid) & 1]
    cold_mask = sum(1 << (4 + cid) for cid in want if not (rst & (1 << (4 + cid))))
    warm = [cid for cid in want if rst & (1 << (4 + cid))]
    for cid in warm: self.write32(X280_CLUSTERS[cid], X280_RNMI_TRIG_HI, 0xF)
    for cid in warm:
      ct = X280_CLUSTERS[cid]
      until(f"{self.name} X280 C{cid} RNMI park", lambda ct=ct: self.read32(ct, X280_SCRATCH_HI + 0x3C) != 0 or None, 2.0, step=0.001)
    self._slew_pll4(200 if cold_mask else 1750)
    self._x280_clusters, aux_mask = [X280_CLUSTERS[cid] for cid in want], 0
    for cid in want:
      ct, base = X280_CLUSTERS[cid], X280_CLUSTER_BASES[cid]
      if cold_mask & (1 << (4 + cid)):
        self.write32(ct, X280_CCACHE_WAYEN, 15)
        if (self.read32(ct, X280_CCACHE_WAYEN) & 0xF) != 15: raise RuntimeError(f"{self.name}: L2CPU C{cid} WayEnable=15 did not commit")
        self.at(ct, X280_SCRATCH_HI)[:len(padded_rnmi)] = padded_rnmi
        self.write32(ct, X280_SCRATCH_HI + 0x3C, 0)
        for h in range(8):
          self.write32(ct, X280_RNMI_VEC_HI + h * 8, X280_SCRATCH_PA & 0xFFFFFFFF)
          self.write32(ct, X280_RNMI_VEC_HI + h * 8 + 4, X280_SCRATCH_PA >> 32)
      for h in range(4):
        self.write32(ct, X280_RESET_VEC_HI + h * 8, base & 0xFFFFFFFF)
        self.write32(ct, X280_RESET_VEC_HI + h * 8 + 4, base >> 32)
      if cid:
        self.at(ct, base)[:len(padded_fw)] = padded_fw
        self.at(ct, base + abi.X280_AUX_MB_OFF)[:64] = struct.pack("<4I", 0, cid, X280_CLUSTER_LOCAL_BANKS[cid], self.grid.banks) + bytes(48)
        self.at(ct, base + abi.OOB_CTRL_OFF)[:64] = bytes(64)
        aux_mask |= 1 << cid
    win.mv[abi.X280_AUX_MB_OFF:abi.X280_AUX_MB_OFF + 64] = bytes(64)
    win.mv[abi.X280_CTRL_OFF:abi.X280_CTRL_OFF + 64] = bytes(64)
    stats = win.view(abi.X280_STATS_OFF, 224, fmt="I").mv
    stats[7], stats[8], stats[10], stats[52] = len(self.workers), self.grid.banks, 1, aux_mask
    win.mv[:len(padded_fw)] = padded_fw
    if cold_mask: self.write32(ARC, L2CPU_RESET_REG, rst | cold_mask)
    for cid in warm: self.write32(X280_CLUSTERS[cid], X280_RNMI_TRIG_HI, 0)
    hdr = win.view(abi.X280_CTRL_OFF, 0x40, fmt="I").mv
    until(f"{self.name} X280 boot", lambda: hdr[8] == 1, 5.0, step=0.001)
    for cid in want:
      if cid:
        ct, mb = X280_CLUSTERS[cid], X280_CLUSTER_BASES[cid] + abi.X280_AUX_MB_OFF
        until(f"{self.name} X280 Aux C{cid} boot", lambda ct=ct, mb=mb: self.read32(ct, mb) == 1, 5.0, step=0.001)
    if cold_mask:
      self._slew_pll4(1750)
      stats[6] = (self.telemetry(TAG_L2CPUCLK0) * 1000) if has_clk else 1750000

  def x280_stats(self) -> dict[str, Any]:
    from tinybh.tools.oob import x280_stats
    return x280_stats(self)
  def x280_profile(self, limit:int=256) -> list[dict[str, int | float]]:
    from tinybh.tools.oob import x280_profile
    return x280_profile(self, limit=limit)
  def hang_report(self, *, max_workers:int=8) -> str:
    from tinybh.tools.oob import hang_report
    return hang_report(self, max_workers=max_workers)

  def _boot_workers(self):
    from tinybh.autogen.rv32 import jal as _jal
    low = bytearray(abi.WORKER_BASE)
    struct.pack_into("<I", low, 0, _jal(0, abi.WORKER_BASE))
    struct.pack_into("<I", low, abi.DRAM_BANKS_ADDR, self.grid.banks)
    blob = bytes(low) + abi.load_fw("worker.bin")
    w = self.at(self.all_tiles, 0)
    w.mv[:4], w.mv[abi.NCRISC_GO:len(blob)] = blob[:4], blob[abi.NCRISC_GO:]  # keep ARC throttle at 0x10
    self.write32(self.all_tiles, SOFT_RESET, RESET_ALL & ~RESET_BRISC)
    for c in self.workers: self._wait_for(c, abi.WORK_READY)

  def trained_eth(self) -> dict[int, tuple[tuple[int, ...], tuple[int, ...]]]:
    live = (self.telemetry(TAG_ETH_LIVE_STATUS) >> 16) & self.eth_enabled
    return {ch: (tuple(self.at(c, BOOT_RESULTS + 0x3c0, "I")[:4]), tuple(self.at(c, BOOT_RESULTS + 0x3e0, "I")[:4]))
            for ch, x in enumerate(abi.ETH_X) if (live & (1 << ch)) and (c := (x, 1))
            and self.read32(c, BOOT_RESULTS + 4) == 1 and self.read32(c, BOOT_RESULTS + 0x204) == 1}

  def start_eth(self, ch:int):
    if ch in self.eriscs: return
    if not (self.eth_enabled & (1 << ch)): raise RuntimeError(f"{self.name}: Ethernet channel {ch} is harvested/disabled")
    core = (abi.ETH_X[ch], 1)
    held = self.read32(core, SOFT_RESET)
    if (held & RESET_BRISC) or not (held & abi.ERISC_RESET): raise RuntimeError(f"cannot claim ERISC1 on {self.name} {core} ({held:#x})")
    if not 0 < len(img := abi.load_fw("erisc.bin")) <= 0x8000: raise ValueError("invalid ERISC image size")
    self.at(core, abi.LINK_BOX)[:0x2000] = bytes(0x2000)
    self.write32(core, abi.LINK_BOX + 8, self.grid.banks)
    self.at(core, abi.ERISC_CODE)[:len(img)] = img
    if self.at(core, abi.ERISC_CODE)[:len(img)] != img: raise RuntimeError("ERISC image readback mismatch")
    self.write32(core, abi.ERISC_PC, abi.ERISC_CODE)
    if not self.eriscs: self.ioctl(SET_NOC_CLEANUP, "IIBBBBIQQ", 32, 0, 1, *core, 0, 0, SOFT_RESET, held)
    self.eriscs[ch] = (core, held)
    self.write32(core, SOFT_RESET, held & ~abi.ERISC_RESET)
    self._wait_for(core, abi.LINK_BOX)
    if len(self.eriscs) == 1: self.configure_exchange([ch])

  def configure_exchange(self, channels:list[int] | tuple[int, ...]):
    self.exchange_peer = None
    if not (k := len(channels)): return
    nocs = [(1 << 30) | (1 << 6) | abi.ETH_X[ch] for ch in channels]
    if k == 1:
      self.write32(self.all_tiles, abi.LINK_NOC, nocs[0]); self.write32(self.all_tiles, abi.LINK_LINKS, 1)
    else:
      for cid, w in enumerate(self.workers):
        slot, lane = divmod(cid, k)
        self.write32(w, abi.LINK_NOC, nocs[lane])
        self.at(w, abi.LINK_RANK)[:12] = struct.pack("<3I", slot, lane, k)

  def stop_eth(self):
    self.exchange_peer = None
    if not self.eriscs: return
    for core, held in list(self.eriscs.values()):
      with contextlib.suppress(OSError): self.write32(core, SOFT_RESET, held)
    with contextlib.suppress(OSError): self.ioctl(SET_NOC_CLEANUP, "IIBBBBIQQ", 32, 0, 0, 0, 0, 0, 0, 0, 0)
    self.eriscs.clear()

  # ---- Memory & Sync ----

  @property
  def l1_limits(self) -> tuple[int, ...]:
    if self._l1_limits is None:
      self._l1_limits = tuple(min((a for a, _, m in self.l1_allocs.values() if (m >> i) & 1), default=abi.L1_END)
                              for i in range(len(self.workers)))
    return self._l1_limits

  def _release_arena(self, va:int, sz:int):
    with contextlib.suppress(OSError): self.unpin(va, sz)
    if not sys.is_finalizing():
      with contextlib.suppress(OSError): FileIOInterface.munmap(va, sz)

  def _reap(self):
    if not self.deferred: return
    done = int(self.tl[0])
    while self.deferred and ((done - self.deferred[0][0]) & 0xffffffff) < 0x80000000:
      _, m = self.deferred.popleft()
      if m.space == "l1": del self.l1_allocs[id(m)]; self._l1_limits = None
      elif m._heap is not None:
        m._heap.free(m.addr)
        if m._heap in self.host_arenas and not m._heap.used: self._release_arena(*self.host_arenas.pop(m._heap)[:2])

  def _free_mem(self, m:Mem):
    self.deferred.append((int(self.tl[1]), m))
    self._reap()

  def _retry(self, fn:Callable[[], _T], exc:type[Exception]) -> _T:
    self._reap()
    try: return fn()
    except exc:
      if not self.deferred: raise
      self.sync(); self._reap()
      return fn()

  def check_l1(self, ends, name:str=""):
    if not 0 < len(ends) <= len(self.workers): raise ValueError(f"{name}: invalid active worker count")
    def _check():
      if (bad := next((i for i, (e, l) in enumerate(zip(ends, self.l1_limits)) if e > l), None)) is not None:
        raise abi.L1Overflow(f"{self.name}: {name} reserves through {ends[bad]:#x} on core {bad}, persistent L1 starts at {self.l1_limits[bad]:#x}")
    self._retry(_check, abi.L1Overflow)

  def alloc_dram(self, nbytes:int) -> Mem:
    return Mem(self, self._retry(lambda: self.dram_heap.alloc(nbytes), MemoryError), nbytes, "dram", None, self.dram_heap)

  def alloc_l1(self, nbytes:int, cores:int|None=None) -> Mem:
    mask = ((1 << len(self.workers)) - 1) if cores is None else cores
    if not 0 < mask < (1 << len(self.workers)): raise ValueError("invalid L1 worker mask")
    size = round_up(max(64, nbytes), 64)
    def _find() -> int:
      addr = abi.L1_END - size
      for lo, hi, used in sorted(self.l1_allocs.values(), reverse=True):
        if mask & used and addr < hi and lo < addr + size: addr = lo - size
      if addr < abi.DATA_BASE: raise abi.L1Overflow(f"cannot allocate {nbytes} bytes of persistent L1")
      return addr
    m = Mem(self, addr := self._retry(_find, abi.L1Overflow), nbytes, "l1")
    self.l1_allocs[id(m)], self._l1_limits = (addr, addr + size, mask), None
    return m

  def alloc_host(self, nbytes:int) -> Mem:
    self._reap()
    for heap, (_, _, base, mmio) in self.host_arenas.items():
      try: return Mem(self, addr := heap.alloc(nbytes), nbytes, "host", mmio.view(addr - base, nbytes), heap)
      except MemoryError: pass
    cap = round_up(max(abi.ARENA_MIN, 1 << (max(64, nbytes) - 1).bit_length(), sum(h.size for h in self.host_arenas)), mmap.PAGESIZE)
    va = FileIOInterface.anon_mmap(0, cap, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, 0)
    base, mmio = self.pin(va, cap), MMIOInterface(va, cap)
    self.host_arenas[heap := Allocator(cap, base=base, block_size=64)] = (va, cap, base, mmio)
    return Mem(self, addr := heap.alloc(nbytes), nbytes, "host", mmio.view(addr - base, nbytes), heap)

  def _fast_dma_ok(self) -> bool:
    return not self._closed and len(self.workers) >= 16 and all(l >= abi.DATA_BASE + 65536 for l in self.l1_limits[:16])

  def _get_fast_dma_prog(self) -> abi.Program:
    if (prog := getattr(self, "_fast_dma_prog", None)) is None:
      self._fast_dma_prog = prog = abi.Program(abi.load_fw("fast_dma.bin"), "x280_fast_dma", (abi.DATA_BASE + 65536,) * 16)
    return prog

  def copy_host(self, cin:bool, addr:int, raw:Any, nbytes:int|None=None):
    """Synchronously copy `nbytes` between host buffer `raw` and device DRAM `addr` (`cin=True` uploads)."""
    assert self.stage.host is not None
    mv = memoryview(raw).cast("B")
    nb, stage = mv.nbytes if nbytes is None else nbytes, self.stage.host.mv
    if not 0 <= nb <= mv.nbytes: raise ValueError("copy exceeds host buffer")
    self.sync()
    if not nb: return
    if nb >= 256 * 1024 and (addr & 63) == 0 and self._fast_dma_ok():
      prog = self._get_fast_dma_prog()
      if (lib := getattr(self, "_fast_dma_lib", None)) is None:
        self._fast_dma_lib = lib = self.alloc_host(len(prog.image))
        assert lib.host is not None
        lib.host[:] = prog.image
      bulk, chunk, pending = nb & ~16383, abi.STAGE_CHUNK, collections.deque()
      def finish():
        seq, pos, off, size = pending.popleft()
        self.wait_signal(self.tl, seq)
        if not cin: mv[off:off + size] = stage[pos:pos + size]
      for i, off in enumerate(range(0, bulk, chunk)):
        if len(pending) == abi.STAGE_SLOTS: finish()
        pos, size = (i % abi.STAGE_SLOTS) * chunk, min(chunk, bulk - off)
        if cin: stage[pos:pos + size] = mv[off:off + size]
        dst, src = (addr + off, self.stage.addr + pos) if cin else (self.stage.addr + pos, addr + off)
        cmd = struct.pack("<IIQIIQQQI12x", abi.PKT_EXEC, 24, lib.addr, len(prog.image), 0, prog.pid, dst, src, size // 16384)
        pending.append((self.submit(0, memoryview(cmd)), pos, off, size))
      while pending: finish()
      addr, mv, nb = addr + bulk, mv[bulk:], nb - bulk
    for off in range(0, nb, stage.nbytes):
      take = min(nb - off, stage.nbytes)
      if cin: stage[:take] = mv[off:off + take]
      dst, src = (addr + off, self.stage.addr) if cin else (self.stage.addr, addr + off)
      self.submit(0, memoryview(struct.pack("<IIQQI4x", abi.PKT_COPY, 0, dst, src, take)))
      self.sync()
      if not cin: mv[off:off + take] = stage[:take]

  def submit(self, addr:int, cmd:memoryview) -> int:
    seq = (int(self.tl[1]) + 1) & 0xffffffff
    self.ring.submit(addr, cmd, seq)
    self.tl[1] = seq
    return seq

  def wait_signal(self, mv, value:int, idx:int=0):
    until("signal", lambda: ((int(mv[idx]) - value) & 0xffffffff) < 0x80000000, self.timeout_s, on_timeout=self.on_hang)
  def sync(self) -> None: self.wait_signal(self.tl, int(self.tl[1]), 0)

  def on_hang(self):
    msg = f"{self.name} hang detected (timeout {self.timeout_s * 1000:.0f} ms)"
    try: msg += f"\n{self.name}: {self.hang_report()}"
    except Exception as e: msg += f"\n{self.name} hang snapshot failed: {e!r}"
    raise RuntimeError(msg)

  def close(self) -> None:
    if self._closed: return
    self._closed = True
    atexit.unregister(self.close)
    with contextlib.suppress(Exception): self.sync()
    self.stop_eth()
    for va, sz, _, _ in list(self.host_arenas.values()): self._release_arena(va, sz)
    self.host_arenas.clear()
    for fn in (lambda: self.write32(self.all_tiles, SOFT_RESET, RESET_ALL | RESET_HOLD),
               lambda: [self.write32(ct, X280_RNMI_TRIG_HI, 0xF) for ct in getattr(self, "_x280_clusters", ())],
               lambda: self.set_power(False), lambda: self.ioctl(LOCK_CTL, "IIB3xB3x", 4, 1, 20, 0)):
      with contextlib.suppress(OSError): fn()
    if not sys.is_finalizing():
      for va in self._tlb_mmaps:
        with contextlib.suppress(OSError): FileIOInterface.munmap(va, TLB_SIZE)
    self._tlb_mmaps.clear()
    with contextlib.suppress(OSError): self.fd.close()

class _NullMem:
  def __init__(self, n:int): self.buf = bytearray(n); self.mv = memoryview(self.buf)
  def __getitem__(self, k): return self.buf[k]
  def __setitem__(self, k, v): self.buf[k] = v
  def view(self, off:int=0, sz:int|None=None, fmt:str="B"):
    v = _NullMem(0); v.mv = self.mv[off:None if sz is None else off + sz].cast(cast(Any, fmt)); return v

class NullCard(Card):
  """No-hardware Blackhole device (`NULL=1`): real DRAM/L1 heaps, Queue compilation, DEBUG, VIZ, precision, sim, and verify."""
  def __init__(self, index:int=0, grid:Grid|None=None):
    from tinybh.runtime.grid import detect_grid
    self.index, self.name, self.grid = index, f"NULL:{index}" if index else "NULL", grid or detect_grid()
    self._next_host, self._x280_win = 0x10000, None
    self._init_heaps()
    self.stage = self.alloc_host(16)
  def alloc_host(self, nbytes:int) -> Mem:
    addr, self._next_host = self._next_host, self._next_host + round_up(max(64, nbytes), 64)
    return Mem(self, addr, nbytes, "host", _NullMem(nbytes))
  def pin(self, va:int, size:int) -> int: return va
  def unpin(self, va:int, size:int): pass
  def submit(self, addr:int, cmd:memoryview) -> int:
    self.tl[1] = (self.tl[1] + 1) & 0xffffffff
    return self.tl[1]
  def wait_signal(self, mv, val:int, idx:int=0): pass
  def sync(self) -> None: self.tl[0] = self.tl[1]
  def copy_host(self, cin:bool, addr:int, raw:Any, nbytes:int|None=None):
    if not cin: raise RuntimeError("no copyout on NULL")
  def trained_eth(self) -> dict: return {}
  def close(self) -> None: self._closed = True
