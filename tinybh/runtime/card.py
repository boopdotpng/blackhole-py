"""Single-card Blackhole device interface (`Card`), resident firmware boot, DRAM/L1 heaps (`Mem`), and queue dispatch."""
from __future__ import annotations
import atexit, collections, contextlib, mmap, os, struct, sys, time
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Callable, TypeVar, cast
from tinybh.helpers import getenv, round_up
from tinybh.runtime import abi
from tinybh.runtime.grid import DRAM_BANK_SIZE, Grid, MAX_ROWS
from tinybh.runtime.sys import Allocator, FileIOInterface, MMIOInterface, probe_sysfs, visible_cards

RESET_DEVICE, PIN_PAGES, LOCK_CTL, UNPIN_PAGES, ALLOCATE_TLB, CONFIGURE_TLB, SET_POWER_STATE = 6, 7, 8, 10, 11, 13, 15
SET_NOC_CLEANUP, NOC_READ = 14, 18
RESET_PCIE_LINK, RESET_ASIC, RESET_ASIC_DMC, RESET_POST, TLB_SIZE = 1, 4, 5, 6, 2 << 20
ARC, ARC_BOOT_STATUS, TELEMETRY_DATA, TELEMETRY_PTR = (8, 0), 0x80030408, 0x80030430, 0x80030434
TAG_ETH_LIVE_STATUS, TAG_HEARTBEAT, TAG_TENSIX_COLS, TAG_ENABLED_ETH, TAG_GDDR_BANKS = 21, 32, 34, 35, 36
TAG_GDDR_MRISC_NOC2AXI_PORT, MRISC_PORTS, BOOT_RESULTS = 72, 0x2, 0x7CC00
L2CPU_RESET_REG, PLL4_CNTL1, PLL4_CNTL5, TAG_L2CPUCLK0, TAG_ENABLED_L2CPU = 0x80030014, 0x80020504, 0x80020514, 17, 37
X280_PERIPH_HI = 0xFFFF_F7FE_FFF1_0000
X280_RESET_VEC_HI, X280_SCRATCH_HI = X280_PERIPH_HI + 0x000, X280_PERIPH_HI + 0x100
X280_RNMI_TRIG_HI, X280_RNMI_VEC_HI = X280_PERIPH_HI + 0x414, X280_PERIPH_HI + 0x418
X280_SCRATCH_PA, X280_CCACHE_WAYEN = 0x0000_2001_0100, 0x0000_0201_0008
X280_CLUSTERS = (abi.X280_TILE, (8, 9), (8, 5), (8, 7))
X280_CLUSTER_BASES = (abi.X280_DDR_BASE,) * 3 + (abi.X280_DDR_BASE + 0x400000,)
X280_CLUSTER_LOCAL_BANKS = (5, 6, 7, 7)
X280_PLL_SOLUTIONS = {200: (128, (15, 15, 15, 15)), 800: (64, (1, 1, 1, 1)), 1000: (80, (1, 1, 1, 1)), 1750: (140, (1, 1, 1, 1))}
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

@dataclass
class Mem:
  """Backing allocation handle for device DRAM, per-worker L1 SRAM, pinned host memory, or pending `Queue` temporary."""
  card: Card
  addr: int
  nbytes: int
  space: str                 # "dram" | "l1" | "host" | "pending"
  host: MMIOInterface | _NullMem | None = None
  _heap: Allocator | None = None
  _freed: bool = False
  _parent: Mem | None = None
  _graph: Any = None
  _views: list[Mem] | None = None
  @property
  def root(self) -> Mem:
    """Root allocation owning this `Mem` (returns `self` if not a view)."""
    return self if self._parent is None else self._parent
  def check(self, graph:Any=None) -> None:
    """Validate that this allocation is live and belongs to `graph` if pending."""
    if self.root._freed: raise ValueError("use of freed device memory")
    if self.space == "pending" and (graph is None or self.root._graph is not graph):
      raise ValueError("temporary belongs to an uncompiled or different Queue")
  def __del__(self):
    if self._parent is None and self.space != "pending" and not getattr(self.card, "_closed", True): self.free()
  def view(self, offset:int, nbytes:int) -> Mem:
    """Return a zero-copy byte-range view `[offset : offset + nbytes]` into this allocation."""
    if offset < 0 or nbytes < 0 or offset + nbytes > self.nbytes: raise ValueError(f"slice [{offset}:{offset + nbytes}] out of {self.nbytes}")
    v = Mem(self.card, self.addr + offset, nbytes, self.space,
            self.host.view(offset, nbytes) if self.host is not None else None, _parent=self.root)
    if self.space == "pending" and self.root._views is not None: self.root._views.append(v)
    return v
  def free(self) -> None:
    """Schedule this allocation to be freed once all previously submitted device work completes."""
    if self.space == "pending": raise ValueError("cannot free an uncompiled graph temporary")
    if self._freed or (self._heap is None and id(self) not in self.card.l1_allocs): return
    self._freed = True
    self.card._free_mem(self)

class RingQueue:
  """One ordered X280 ring. Small streams live in the same MMIO window as the descriptors."""
  def __init__(self, card:Card):
    self.card = card
    win = card._x280_win
    self.ring = win.view(abi.X280_RING_OFF, abi.RING_DEPTH * abi.RING_ENTRY * 4, fmt="I").mv
    self.ptrs = win.view(abi.X280_CTRL_OFF, 8, fmt="I").mv
    self.inline = win.view(abi.X280_INLINE_OFF, abi.INLINE_SLOTS * abi.INLINE_BYTES, fmt="Q").mv
    struct.pack_into("<Q", win.mv, abi.X280_CTRL_OFF + 8, card.timeline.addr)

  def submit(self, cmd_addr:int, cmd:memoryview, seq:int):
    """Enqueue a command stream (inline if small enough, else by bus address) and advance the write pointer."""
    nbytes = cmd.nbytes
    inline = nbytes <= abi.INLINE_BYTES
    depth = abi.INLINE_SLOTS if inline else abi.RING_DEPTH
    until("ring slot", lambda: (seq - self.ptrs[1]) & 0xffffffff <= depth, self.card.timeout_s, on_timeout=self.card.on_hang)
    if inline:
      off = (seq % abi.INLINE_SLOTS) * abi.INLINE_BYTES
      self.inline[off // 8:(off + nbytes) // 8] = cmd.cast("Q")
      cmd_addr = (1 << 63) | (abi.X280_INLINE_OFF + off)
    at = (seq % abi.RING_DEPTH) * abi.RING_ENTRY
    self.ring[at], self.ring[at + 1], self.ring[at + 2] = cmd_addr & 0xffffffff, cmd_addr >> 32, nbytes
    self.ptrs[0] = seq

@dataclass(frozen=True)
class Workers:
  """Worker-set handle (`card.all`) binding both a `Card` and all of its active worker cores."""
  card: Card
  def __len__(self) -> int: return self.card.grid.workers
  @property
  def mask(self) -> int:
    """Bitmask covering every active worker core on `self.card`."""
    return (1 << len(self)) - 1

class Card:
  """Single Tenstorrent Blackhole card handle managing firmware, DRAM/L1/host heaps, MMIO, and the X280 command ring."""
  @property
  def all(self) -> Workers:
    """Handle representing all active worker cores on this card (for `cores=card.all`)."""
    return Workers(self)
  @staticmethod
  def attach(node:int, *, allow_reset:bool=False) -> Card:
    """Attach read-only to `/dev/tenstorrent/<node>` for telemetry/monitoring without locking or booting firmware."""
    return _AttachedCard(node, allow_reset=allow_reset)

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
    try: mrisc = self.telemetry(TAG_GDDR_MRISC_NOC2AXI_PORT)
    except RuntimeError: mrisc = MRISC_PORTS
    if mrisc != MRISC_PORTS: raise RuntimeError(f"CMFW reports MRISC DRAM ports {mrisc:#x}, expected {MRISC_PORTS:#x}")
    self.workers = list(self.grid.worker_coords())
    self.all_tiles, self.eriscs = self.grid.all_tiles_rect(), {}
    self.exchange_peer: Card | None = None
    self._viz_oob: Any = None
    self._x280_win = self.window(abi.X280_TILE, abi.X280_DDR_BASE)[1]
    self.write32(self.all_tiles, SOFT_RESET, RESET_ALL | RESET_HOLD)
    self._boot_x280()
    self._boot_workers()
    self.dram_heap = Allocator(self.grid.banks * DRAM_BANK_SIZE, base=abi.DRAM_BASE, block_size=self.grid.banks * abi.DRAM_PAGE)
    self.l1_allocs, self._l1_limits, self.host_arenas, self.deferred = {}, None, {}, collections.deque()
    self.timeline = self.alloc_host(16)
    assert self.timeline.host is not None
    self.tl = self.timeline.host.view(0, 16, fmt="I").mv  # [0]=done (X280), [1]=submitted (host)
    self.tl[0] = self.tl[1] = 0
    self.ring = RingQueue(self)
    self.stage, self.stagectl = self.alloc_host(abi.STAGE_SLOTS * abi.STAGE_CHUNK), self.alloc_host(32)
    self.reset_stage()
    self._closed = False
    atexit.register(self.close)

  # ---- KMD / MMIO ----

  def ioctl(self, nr:int, fmt:str, *args:int) -> tuple[int, ...]:
    """Issue a `tt-kmd` ioctl `nr` packed with struct `fmt` and return the unpacked response fields."""
    self.fd.ioctl(0xfa00 | nr, data := bytearray(struct.pack("<" + fmt, *args)))
    return struct.unpack("<" + fmt, data)
  def in_use(self) -> bool:
    """Return True if another process holds the exclusive device lock."""
    return bool(self.ioctl(LOCK_CTL, "IIB3xB3x", 4, 2, 20, 0)[-1] & 2)
  def reset_device(self, flag:int) -> bool:
    """Request a `tt-kmd` device reset with `flag` and return True on success."""
    return self.ioctl(RESET_DEVICE, "IIII", 8, flag, 0, 0)[-1] == 0
  def set_power(self, on:bool):
    """Toggle card high-power / active clock state via `tt-kmd`."""
    self.ioctl(SET_POWER_STATE, "IIBBH28x", 40, 0, 0, 15, 15 if on else 0)
  def pin(self, va:int, size:int) -> int:
    """Pin host virtual memory `[va, va + size)` for IOMMU DMA and return its bus address."""
    return self.ioctl(PIN_PAGES, "IIQQQQ", 16, 2, va, size, 0, 0)[-1]
  def unpin(self, va:int, size:int):
    """Release an IOMMU DMA pin previously created by `pin()`."""
    self.ioctl(UNPIN_PAGES, "QQQ", va, size, 0)
  def window(self, core:tuple[int, ...]|None=None, addr:int=0) -> tuple[int, MMIOInterface]:
    """Allocate and mmap a 2 MiB PCIe TLB window, optionally targeting `core` at `addr`."""
    _, _, tlb, _, offset, _, _ = self.ioctl(ALLOCATE_TLB, "QQIIQQQ", TLB_SIZE, 0, 0, 0, 0, 0, 0)
    if core is not None: self.configure(tlb, core, addr)
    self._tlb_mmaps.append(va := self.fd.mmap(0, TLB_SIZE, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, offset))
    return tlb, MMIOInterface(va, TLB_SIZE)
  def configure(self, tlb:int, core:tuple[int, ...], addr:int):
    """Retarget an allocated TLB handle to unicast `(x, y)` or multicast `(x0, y0, x1, y1)` at `addr`."""
    x0, y0, x1, y1 = core * (4 // len(core))
    self.ioctl(CONFIGURE_TLB, "IIQ4HBBB21x", tlb, 0, addr, x1, y1, x0, y0, 0, len(core) == 4, 1)
  def at(self, core:tuple[int, ...], addr:int, fmt:str="B") -> MMIOInterface:
    """Return an `MMIOInterface` view onto `core` at `addr` using the card's reusable scratch TLB."""
    if self.target != (target := (core, addr & -TLB_SIZE)): self.configure(self.tlb, *target)
    self.target = target
    return self.win.view(addr % TLB_SIZE, fmt=fmt)
  def read32(self, core:tuple[int, ...], addr:int) -> int:
    """Read a 32-bit little-endian word from `core` at `addr` over NOC MMIO."""
    return self.at(core, addr, "I")[0]
  def write32(self, core:tuple[int, ...], addr:int, val:int):
    """Write a 32-bit little-endian word `val` to `core` at `addr` over NOC MMIO."""
    self.at(core, addr, "I")[0] = val

  @cached_property
  def telemetry_table(self) -> dict[int, int]:
    """Cached map from ARC firmware telemetry tag IDs to their ARC MMIO addresses."""
    table, data = self.read32(ARC, TELEMETRY_PTR), self.read32(ARC, TELEMETRY_DATA)
    if table in (0, 0xffffffff) or data in (0, 0xffffffff) or (self.read32(ARC, table) >> 16) & 0xff > 1:
      raise OSError("bad ARC telemetry table")
    if not 0 < (count := self.read32(ARC, table + 4)) <= 256: raise OSError(f"invalid ARC telemetry count {count}")
    return {(e := self.read32(ARC, table + 8 + 4 * i)) & 0xffff: data + 4 * (e >> 16) for i in range(count)}

  def telemetry(self, tag:int) -> int:
    """Read a single 32-bit ARC telemetry value by `tag` ID."""
    if tag not in self.telemetry_table: raise RuntimeError(f"ARC has no telemetry tag {tag}")
    return self.read32(ARC, self.telemetry_table[tag])

  # ---- Firmware boot & Ethernet ----

  def _wait_for(self, core:tuple[int, int], addr:int): until(f"{self.name} core {core} boot", lambda: self.read32(core, addr) == 1, 5.0)

  def _slew_pll4(self, target_mhz:int):
    fb_tgt, pd_tgt = X280_PLL_SOLUTIONS[target_mhz]
    c1, c5 = self.read32(ARC, PLL4_CNTL1), self.read32(ARC, PLL4_CNTL5)
    low16, fb = c1 & 0xFFFF, (c1 >> 16) & 0xFFFF
    pd = [(c5 >> (8 * i)) & 0xFF for i in range(4)]
    def wpd():
      v = pd[0] | (pd[1] << 8) | (pd[2] << 16) | (pd[3] << 24)
      self.write32(ARC, PLL4_CNTL5, v)
    def wfb(): self.write32(ARC, PLL4_CNTL1, (fb << 16) | low16)
    for i in range(4):
      while pd[i] < pd_tgt[i]: pd[i] += 1; wpd()
    while fb != fb_tgt: fb += 1 if fb_tgt > fb else -1; wfb()
    for i in range(4):
      while pd[i] > pd_tgt[i]: pd[i] -= 1; wpd()
    if TAG_L2CPUCLK0 in self.telemetry_table:
      until(f"PLL4 {target_mhz} MHz", lambda: self.telemetry(TAG_L2CPUCLK0) == target_mhz or None, 2.0, step=0.01)

  def _write_u64(self, tile:tuple[int, int], addr:int, val:int):
    self.write32(tile, addr, val & 0xFFFFFFFF)
    self.write32(tile, addr + 4, val >> 32)

  def _boot_x280(self):
    win = self._x280_win
    if TAG_L2CPUCLK0 in self.telemetry_table:
      until("PLL4 clock enable", lambda: self.telemetry(TAG_L2CPUCLK0) > 0 or None, 2.0, step=0.01)
    rst = self.read32(ARC, L2CPU_RESET_REG)
    x280_img, rnmi_img = abi.load_fw("x280.bin"), abi.load_fw("rnmi.bin")
    padded_rnmi = rnmi_img + bytes((-len(rnmi_img)) & 3)
    padded_fw = x280_img + bytes((-len(x280_img)) & 3)

    en_l2 = self.telemetry(TAG_ENABLED_L2CPU) if TAG_ENABLED_L2CPU in self.telemetry_table else 1
    if not en_l2 & 1: raise RuntimeError(f"{self.name} requires X280 cluster 0 for dispatch")
    want_clusters = [cid for cid in range(4) if (en_l2 >> cid) & 1]
    cold_mask = sum((1 << (4 + cid)) for cid in want_clusters if not (rst & (1 << (4 + cid))))
    warm_clusters = [cid for cid in want_clusters if rst & (1 << (4 + cid))]

    # Park any already-running clusters via RNMI before modifying code or PLL
    for cid in warm_clusters:
      self.write32(X280_CLUSTERS[cid], X280_RNMI_TRIG_HI, 0xF)
    for cid in warm_clusters:
      ct = X280_CLUSTERS[cid]
      until(f"{self.name} X280 C{cid} RNMI park", lambda ct=ct: self.read32(ct, X280_SCRATCH_HI + 0x3C) != 0 or None, 2.0, step=0.001)

    # Release reset at 200 MHz. Warm harts resume through the resident RNMI trampoline.
    self._slew_pll4(200 if cold_mask else 1750)
    for cid in want_clusters:
      ct, base = X280_CLUSTERS[cid], X280_CLUSTER_BASES[cid]
      if cold_mask & (1 << (4 + cid)):
        self.write32(ct, X280_CCACHE_WAYEN, 15)
        if (self.read32(ct, X280_CCACHE_WAYEN) & 0xF) != 15:
          raise RuntimeError(f"{self.name}: L2CPU C{cid} WayEnable=15 did not commit")
        self.at(ct, X280_SCRATCH_HI)[:len(padded_rnmi)] = padded_rnmi
        self.write32(ct, X280_SCRATCH_HI + 0x3C, 0)
        for h in range(4):
          self._write_u64(ct, X280_RNMI_VEC_HI + h * 16, X280_SCRATCH_PA)
          self._write_u64(ct, X280_RNMI_VEC_HI + h * 16 + 8, X280_SCRATCH_PA)
      for h in range(4): self._write_u64(ct, X280_RESET_VEC_HI + h * 8, base)
    self._x280_clusters = [X280_CLUSTERS[cid] for cid in want_clusters]

    # Load unified position-independent x280.bin onto Aux clusters (1, 2, 3) + mailbox seeds.
    aux_mask = 0
    for cid in want_clusters:
      if cid == 0: continue
      ct, base = X280_CLUSTERS[cid], X280_CLUSTER_BASES[cid]
      self.at(ct, base, "B")[:len(padded_fw)] = padded_fw
      mb = base + abi.X280_AUX_MB_OFF
      self.at(ct, mb, "B")[:64] = struct.pack("<4I", 0, cid, X280_CLUSTER_LOCAL_BANKS[cid], self.grid.banks) + bytes(48)
      self.at(ct, base + 0x10100, "B")[:64] = bytes(64)  # zero OobCtrl so Harts 1..3 start idle.
      aux_mask |= (1 << cid)

    # Clear C0's mailbox cluster_id (=0) and ready word before releasing harts.
    win.mv[abi.X280_AUX_MB_OFF:abi.X280_AUX_MB_OFF + 64] = bytes(64)
    win.mv[abi.X280_CTRL_OFF:abi.X280_CTRL_OFF + 64] = bytes(64)
    stats_mv = win.view(abi.X280_STATS_OFF, 224, fmt="I").mv
    stats_mv[7] = len(self.workers)       # n_workers
    stats_mv[8] = self.grid.banks         # n_banks
    stats_mv[10] = 1                      # prof_enable
    stats_mv[52] = aux_mask               # aux_mask (offset 208 = 52 * 4)
    win.mv[:len(padded_fw)] = padded_fw

    # Release cold clusters from reset, and unpark warm clusters.
    if cold_mask:
      self.write32(ARC, L2CPU_RESET_REG, rst | cold_mask)
    for cid in warm_clusters:
      self.write32(X280_CLUSTERS[cid], X280_RNMI_TRIG_HI, 0x0)

    hdr = win.view(abi.X280_CTRL_OFF, 0x40, fmt="I").mv
    until(f"{self.name} X280 boot", lambda: hdr[8] == 1, 5.0, step=0.001)
    for cid in want_clusters:
      if cid == 0: continue
      ct, mb = X280_CLUSTERS[cid], X280_CLUSTER_BASES[cid] + abi.X280_AUX_MB_OFF
      until(f"{self.name} X280 Aux C{cid} boot", lambda ct=ct, mb=mb: self.read32(ct, mb) == 1, 5.0, step=0.001)
    if cold_mask:
      self._slew_pll4(1750)
      stats_mv[6] = (self.telemetry(TAG_L2CPUCLK0) * 1000) if TAG_L2CPUCLK0 in self.telemetry_table else 1750000

  def x280_stats(self) -> dict[str, Any]:
    """Read live X280 dispatch, copy, sampler, and cycle-breakdown counters directly from coherent L3."""
    raw = bytes(self._x280_win.mv[abi.X280_STATS_OFF:abi.X280_STATS_OFF + 208])
    u32s = struct.unpack_from("<12I", raw, 0)
    u64s = struct.unpack_from("<6Q", raw, 48)
    traps = struct.unpack_from("<12Q", raw, 96)
    s_rd, s_cmp = struct.unpack_from("<2Q", raw, 192)
    return {
      "cp_work_done": u32s[0], "cp_prog_count": u32s[1], "cp_code_gen": u32s[2],
      "cp_exec_count": u32s[3], "dma_copy_count": u32s[4], "cpu_call_count": u32s[5],
      "khz": u32s[6], "n_workers": u32s[7], "n_banks": u32s[8], "prof_head": u32s[9],
      "prof_enable": u32s[10], "last_sample_tok": u32s[11],
      "cp_launch_us": u64s[0] / 50.0, "cp_wait_us": u64s[1] / 50.0, "cp_code_us": u64s[2] / 50.0,
      "dma_bytes": u64s[3], "dma_us": u64s[4] / 50.0, "cpu_call_us": u64s[5] / 50.0,
      "sample_read_us": s_rd / 50.0, "sample_compute_us": s_cmp / 50.0,
      "traps": [(traps[i], traps[4 + i], traps[8 + i]) for i in range(4)],
    }

  def x280_profile(self, limit:int=256) -> list[dict[str, int | float]]:
    """Read recent hardware profiler events recorded by X280 (20 ns mtime resolution)."""
    head = int(self._x280_win.view(abi.X280_STATS_OFF + 36, 4, fmt="I").mv[0])
    n = min(head, abi.X280_PROF_CAP, limit)
    out = []
    for k in range(head - n, head):
      off = abi.X280_PROF_OFF + (k % abi.X280_PROF_CAP) * 32
      t0, t1, seq, op, aux0, aux1 = struct.unpack_from("<QQIIII", self._x280_win.mv, off)
      out.append({"seq": seq, "opcode": op, "start_us": t0 / 50.0, "dur_us": (t1 - t0) / 50.0, "aux0": aux0, "aux1": aux1})
    return out

  def _boot_workers(self):
    from tinybh.autogen.rv32 import jal as _jal
    low = bytearray(abi.WORKER_BASE)
    struct.pack_into("<I", low, 0, _jal(0, abi.WORKER_BASE))
    struct.pack_into("<I", low, abi.DRAM_BANKS_ADDR, self.grid.banks)
    blob = bytes(low) + abi.load_fw("worker.bin")
    w = self.at(self.all_tiles, 0)
    w.mv[:4] = blob[:4]
    w.mv[abi.NCRISC_GO:len(blob)] = blob[abi.NCRISC_GO:]  # keep ARC throttle at 0x10
    self.write32(self.all_tiles, SOFT_RESET, RESET_ALL & ~RESET_BRISC)
    for w in self.workers: self._wait_for(w, abi.WORK_READY)

  def trained_eth(self) -> dict[int, tuple[tuple[int, ...], tuple[int, ...]]]:
    """Return `{channel: (local_id, remote_id)}` for all trained, enabled Ethernet links on this card."""
    live = (self.telemetry(TAG_ETH_LIVE_STATUS) >> 16) & self.eth_enabled
    return {ch: (tuple(self.at(c, BOOT_RESULTS + 0x3c0, "I")[:4]), tuple(self.at(c, BOOT_RESULTS + 0x3e0, "I")[:4]))
            for ch, x in enumerate(abi.ETH_X) if (live & (1 << ch)) and (c := (x, 1))
            and self.read32(c, BOOT_RESULTS + 4) == 1 and self.read32(c, BOOT_RESULTS + 0x204) == 1}

  def start_eth(self, ch:int):
    """Boot resident `erisc.bin` link firmware on Ethernet channel `ch`."""
    if ch in self.eriscs: return
    if not (self.eth_enabled & (1 << ch)): raise RuntimeError(f"{self.name}: Ethernet channel {ch} is harvested/disabled")
    core, held = (abi.ETH_X[ch], 1), self.read32((abi.ETH_X[ch], 1), SOFT_RESET)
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
    """Stripe worker-to-ERISC exchange routing across the active Ethernet `channels`."""
    self.exchange_peer = None
    if not (k := len(channels)): return
    nocs = [(1 << 30) | (1 << 6) | abi.ETH_X[ch] for ch in channels]
    if k == 1:
      self.write32(self.all_tiles, abi.LINK_NOC, nocs[0])
      self.write32(self.all_tiles, abi.LINK_LINKS, 1)
    else:
      for cid, w in enumerate(self.workers):
        slot, lane = divmod(cid, k)
        self.write32(w, abi.LINK_NOC, nocs[lane])
        self.at(w, abi.LINK_RANK, "B")[0:12] = struct.pack("<3I", slot, lane, k)

  def stop_eth(self):
    """Hold all claimed ERISC cores back in reset and clear NOC cleanup registrations."""
    self.exchange_peer = None
    if not self.eriscs: return
    for core, held in list(self.eriscs.values()):
      with contextlib.suppress(OSError): self.write32(core, SOFT_RESET, held)
    with contextlib.suppress(OSError): self.ioctl(SET_NOC_CLEANUP, "IIBBBBIQQ", 32, 0, 0, 0, 0, 0, 0, 0, 0)
    self.eriscs.clear()

  # ---- Memory & Sync ----

  @property
  def l1_limits(self) -> tuple[int, ...]:
    """Per-worker upper L1 byte limit available to kernel scratch before persistent L1 allocations."""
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
      if m.space == "l1":
        del self.l1_allocs[id(m)]
        self._l1_limits = None
      elif m._heap is not None:
        m._heap.free(m.addr)
        if m._heap in self.host_arenas and m._heap.empty: self._release_arena(*self.host_arenas.pop(m._heap)[:2])

  def _free_mem(self, m:Mem):
    self.deferred.append((int(self.tl[1]), m))
    self._reap()

  def _with_reap(self, fn:Callable[[bool], _T | None]) -> _T:
    for retry in (True, False):
      self._reap()
      if (res := fn(retry)) is not None: return res
      self.sync()
    raise RuntimeError("unreachable")

  def check_l1(self, ends, name:str=""):
    """Verify per-worker kernel scratch `ends` do not collide with persistent top-of-L1 allocations."""
    if not 0 < len(ends) <= len(self.workers): raise ValueError(f"{name}: invalid active worker count")
    def step(retry:bool) -> bool | None:
      limits = self.l1_limits[:len(ends)]
      if (bad := next((i for i, (e, l) in enumerate(zip(ends, limits)) if e > l), None)) is None: return True
      if not (retry and self.deferred):
        raise abi.L1Overflow(f"{self.name}: {name} reserves through {ends[bad]:#x} on core {bad}, persistent L1 starts at {limits[bad]:#x}")
      return None
    self._with_reap(step)

  def alloc_dram(self, nbytes:int) -> Mem:
    """Allocate `nbytes` of bank-interleaved device DRAM."""
    def step(retry:bool) -> int | None:
      try: return self.dram_heap.alloc(nbytes)
      except MemoryError:
        if not retry: raise
        return None
    return Mem(self, self._with_reap(step), nbytes, "dram", None, self.dram_heap)

  def alloc_l1(self, nbytes:int, cores:int|None=None) -> Mem:
    """Allocate `nbytes` of persistent top-of-L1 SRAM across workers in bitmask `cores` (default: all workers)."""
    mask = ((1 << len(self.workers)) - 1) if cores is None else cores
    if not 0 < mask < (1 << len(self.workers)): raise ValueError("invalid L1 worker mask")
    size = round_up(max(64, nbytes), 64)
    def step(retry:bool) -> int | None:
      addr = abi.L1_END - size
      for lo, hi, used in sorted(self.l1_allocs.values(), reverse=True):
        if mask & used and addr < hi and lo < addr + size: addr = lo - size
      if addr >= abi.DATA_BASE: return addr
      if not (retry and self.deferred): raise abi.L1Overflow(f"cannot allocate {nbytes} bytes of persistent L1")
      return None
    m = Mem(self, addr := self._with_reap(step), nbytes, "l1")
    self.l1_allocs[id(m)], self._l1_limits = (addr, addr + size, mask), None
    return m

  def alloc_host(self, nbytes:int) -> Mem:
    """Allocate `nbytes` of IOMMU-pinned DMA-visible host memory."""
    self._reap()
    for heap, (_, _, base, mmio) in self.host_arenas.items():
      try: return Mem(self, addr := heap.alloc(nbytes), nbytes, "host", mmio.view(addr - base, nbytes), heap)
      except MemoryError: pass
    cap = round_up(max(abi.ARENA_MIN, 1 << (max(64, nbytes) - 1).bit_length(), sum(h.size for h in self.host_arenas)), mmap.PAGESIZE)
    va = FileIOInterface.anon_mmap(0, cap, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, 0)
    base, mmio = self.pin(va, cap), MMIOInterface(va, cap)
    self.host_arenas[heap := Allocator(cap, base=base, block_size=64)] = (va, cap, base, mmio)
    return Mem(self, addr := heap.alloc(nbytes), nbytes, "host", mmio.view(addr - base, nbytes), heap)

  def reset_stage(self):
    """Reset the pinned host<->DRAM staging ring producer and consumer counters."""
    assert self.stagectl.host is not None
    ctl = self.stagectl.host.view(0, 32, fmt="I").mv
    ctl[0] = ctl[4] = abi.STAGE_SLOTS

  def feed_stage(self, n:int, cin:bool, host_mv:memoryview, off:int, nb:int):
    """Service one pipelined staging-ring slot `n` for host-to-device (`cin=True`) or device-to-host transfer."""
    assert self.stagectl.host is not None and self.stage.host is not None
    ctl, stage = self.stagectl.host.view(0, 32, fmt="I").mv, self.stage.host.mv
    self.wait_signal(ctl, (n + 1 - abi.STAGE_SLOTS if cin else n + 1) & 0xffffffff, 4)
    pos = (n % abi.STAGE_SLOTS) * abi.STAGE_CHUNK
    if cin: stage[pos:pos + nb] = host_mv[off:off + nb]
    else: host_mv[off:off + nb] = stage[pos:pos + nb]
    ctl[0] = (n + 1) & 0xffffffff

  def finish_stage(self, count:int):
    """Wait for `count` queued staging transfers to drain and reset staging counters."""
    assert self.stagectl.host is not None
    self.wait_signal(self.stagectl.host.view(0, 32, fmt="I").mv, (abi.STAGE_SLOTS + count) & 0xffffffff, 4)
    self.reset_stage()

  def _fast_dma_ok(self) -> bool:
    if self._closed: return False
    nw = min(16, len(self.workers))
    return nw > 0 and all(l >= abi.DATA_BASE + 65536 for l in self.l1_limits[:nw])

  def _get_fast_dma_prog(self):
    if (prog := getattr(self, "_fast_dma_prog", None)) is not None: return prog
    from tinybh.asm import RInst, RV32Builder, S0, ZERO, assemble_rv32
    from tinybh.runtime.abi import Program
    nw, chunk, slots = min(16, len(self.workers)), 16384, 4
    PROD, CONS, shift, smask = abi.KERNEL_CTRL, abi.KERNEL_CTRL + 4, 14, slots - 1
    def build_role(is_write: bool):
      b = RV32Builder()
      cid, n_chunks = b.ld(ZERO, abi.CORE_ID), b.ld(S0, 16)
      buf_ptr = S0 if is_write else b.op("addi", S0, imm=8)
      idx, step, k = b.vreg(), b.li(nw), b.vreg()
      b.emit(RInst("addi", idx, cid, imm=0))
      b.emit(RInst("li", k, imm=0))
      top, done = b.label("L"), b.label("D")
      b.emit(RInst("label", label=top))
      b.emit(RInst("bge", rs1=idx, rs2=n_chunks, label=done))
      k1 = b.op("addi", k, imm=1)
      if is_write: b.fw.wait(PROD, k1)
      else:
        skip = b.label("W")
        b.emit(RInst("blt", rs1=k, rs2=b.li(slots), label=skip))
        b.fw.wait(CONS, b.op("addi", k, imm=-(slots - 1)))
        b.emit(RInst("label", label=skip))
      local = b.op("add", b.li(abi.DATA_BASE), b.op("slli", b.op("andi", k, imm=smask), imm=shift))
      b.fw.dma(buf_ptr, b.op("slli", idx, imm=shift), local, chunk, out=(CONS if is_write else PROD), val=k1)
      b.emit(RInst("add", idx, idx, step))
      b.emit(RInst("addi", k, k, imm=1))
      b.emit(RInst("j", label=top))
      b.emit(RInst("label", label=done))
      b.fw.drain()
      return assemble_rv32(b.insts)[0]
    ret = assemble_rv32([])[0]
    prog = Program.pack((build_role(False), build_role(True), ret, ret, ret),
                        active=nw, ctrl=16, flags=abi.PROG_DMA_ONLY,
                        scratch=(abi.DATA_BASE + slots * chunk,) * nw, name="x280_fast_dma")
    self._fast_dma_prog = prog
    return prog

  def _fast_dma_mem(self) -> tuple[abi.Program, Mem]:
    if (cached := getattr(self, "_fast_dma_prog_mem", None)) is not None: return cached
    prog = self._get_fast_dma_prog()
    lib = self.alloc_host(len(prog.image))
    assert lib.host is not None
    lib.host[:] = prog.image
    self._fast_dma_prog_mem = (prog, lib)
    return prog, lib

  def copy_host(self, cin:bool, addr:int, raw:Any, nbytes:int|None=None):
    """Synchronously copy `nbytes` between host buffer `raw` and device DRAM `addr` (`cin=True` uploads)."""
    assert self.stage.host is not None
    mv = memoryview(raw).cast("B")
    nb, stage = mv.nbytes if nbytes is None else nbytes, self.stage.host.mv
    if not 0 <= nb <= mv.nbytes: raise ValueError("copy exceeds host buffer")
    self.sync()
    if not nb: return
    # Pipeline host staging memcpy with 16-worker Tensix DMA across STAGE_SLOTS pinned slots.
    if nb >= 256 * 1024 and (addr & 63) == 0 and self._fast_dma_ok():
      prog, lib = self._fast_dma_mem()
      bulk_total, n_slots, slot_sz = nb & ~16383, abi.STAGE_SLOTS, abi.STAGE_CHUNK
      def launch(dst:int, src:int, take:int) -> int:
        cmd = struct.pack("<IIQIIQQQI12x", abi.PKT_EXEC, 24, lib.addr, len(prog.image), 0, prog.pid, dst, src, take // 16384)
        return self.submit(0, memoryview(cmd))
      if cin:
        seqs = [0] * n_slots
        for k, off in enumerate(range(0, bulk_total, slot_sz)):
          s, take = k % n_slots, min(slot_sz, bulk_total - off)
          if seqs[s]: self.wait_signal(self.tl, seqs[s], 0)
          pos = s * slot_sz
          stage[pos:pos + take] = mv[off:off + take]
          seqs[s] = launch(addr + off, self.stage.addr + pos, take)
        if (rem := nb - bulk_total):
          s = (bulk_total // slot_sz) % n_slots
          if seqs[s]: self.wait_signal(self.tl, seqs[s], 0)
          pos = s * slot_sz
          stage[pos:pos + rem] = mv[bulk_total:nb]
          self.submit(0, memoryview(struct.pack("<IIQQI4x", abi.PKT_COPY, 0, addr + bulk_total, self.stage.addr + pos, rem)))
        self.sync()
      else:
        chunks = [(off, min(slot_sz, bulk_total - off)) for off in range(0, bulk_total, slot_sz)]
        pending: collections.deque[tuple[int, int, int, int]] = collections.deque()
        def issue(k:int):
          off, take = chunks[k]
          pos = (k % n_slots) * slot_sz
          pending.append((launch(self.stage.addr + pos, addr + off, take), pos, off, take))
        nxt = min(n_slots, len(chunks))
        for k in range(nxt): issue(k)
        while pending:
          seq, pos, off, take = pending.popleft()
          self.wait_signal(self.tl, seq, 0)
          mv[off:off + take] = stage[pos:pos + take]
          if nxt < len(chunks):
            issue(nxt)
            nxt += 1
        if (rem := nb - bulk_total):
          self.submit(0, memoryview(struct.pack("<IIQQI4x", abi.PKT_COPY, 0, self.stage.addr, addr + bulk_total, rem)))
          self.sync()
          mv[bulk_total:nb] = stage[:rem]
      return
    # Synchronous copies can reuse the entire pinned stage between submissions.
    for off in range(0, nb, stage.nbytes):
      take = min(nb - off, stage.nbytes)
      if cin: stage[:take] = mv[off:off + take]
      dst, src = (addr + off, self.stage.addr) if cin else (self.stage.addr, addr + off)
      cmd = struct.pack("<IIQQI4x", abi.PKT_COPY, 0, dst, src, take)
      self.submit(0, memoryview(cmd))
      self.sync()
      if not cin: mv[off:off + take] = stage[:take]

  def submit(self, addr:int, cmd:memoryview) -> int:
    """Publish one stream. X280 writes its sequence to pinned memory after all packets finish."""
    seq = (int(self.tl[1]) + 1) & 0xffffffff
    self.ring.submit(addr, cmd, seq)
    self.tl[1] = seq
    return seq

  def wait_signal(self, mv, value:int, idx:int=0):
    """Spin until unsigned 32-bit counter `mv[idx]` reaches or passes `value` (mod 2^32)."""
    until("signal", lambda: ((int(mv[idx]) - value) & 0xffffffff) < 0x80000000, self.timeout_s, on_timeout=self.on_hang)
  def sync(self) -> None:
    """Block until all submitted compute and copy work on this card has completed."""
    self.wait_signal(self.tl, int(self.tl[1]), 0)

  def hang_report(self, *, max_workers:int=8) -> str:
    """Inspect X280 and worker L1 status registers to format a diagnostic hang report."""
    errors = 0
    def read(core, addr:int) -> int|None:
      nonlocal errors
      try: return int(self.read32(core, addr))
      except Exception:
        errors += 1
        return None
    def fmt(v): return "?" if v is None else str(v) if v < 10 else hex(v)
    def fields(st): return " ".join(f"{k}={fmt(v)}" for k, v in st.items())
    lines = ["Blackhole hang snapshot"]
    hdr = self._x280_win.view(abi.X280_CTRL_OFF, 0x30, fmt="I").mv
    st = self.x280_stats()
    cols = [hex(int(self._x280_win.view(abi.X280_COL_DONE_OFF + 16 * i, 4, fmt="I").mv[0])) for i in range(self.grid.cols)]
    lines += [f"  X280 {abi.X280_TILE} WPTR={hdr[0]} RPTR={hdr[1]} READY={hdr[8]} timeline={self.tl[0]}/{self.tl[1]}",
              f"  exec={st['cp_exec_count']} work_done={st['cp_work_done']} copies={st['dma_copy_count']} bytes={st['dma_bytes']}",
              f"  col_done: {' '.join(cols)} traps={st['traps']}"]
    status = (("WORK_READY", abi.WORK_READY), ("STEP_EPOCH", abi.STEP_EPOCH), ("NCRISC_GO", abi.NCRISC_GO),
              ("TRISC_BOOT", abi.TRISC_BOOT), ("SOFT_RESET", SOFT_RESET))
    idle, stuck, unknown = 0, [], []
    for core in self.workers:
      st = {k: read(core, a) for k, a in status}
      if st["WORK_READY"] == 0 or st["STEP_EPOCH"] or st["NCRISC_GO"] or st["TRISC_BOOT"] == 0 or st["SOFT_RESET"]: stuck.append((core, st))
      elif None in st.values(): unknown.append(core)
      else: idle += 1
    lines.append(f"  workers: {idle} idle, {len(stuck)} stuck, {len(unknown)} unknown")
    if unknown: lines.append("  unreadable: " + ", ".join(map(str, unknown)))
    for core, st in stuck[:max(0, max_workers)]:
      before = errors
      cb = [f"{a:#x}={fmt(v)}" for a in range(abi.KERNEL_CTRL, abi.KERNEL_CTRL + 0x100, 4) if (v := read(core, a))]
      if errors > before: cb.append(f"{errors - before} unreadable")
      lines += [f"  {core} {fields(st)}", "    CB: " + (" ".join(cb) or "all zero")]
    if len(stuck) > max_workers: lines.append("  other stuck: " + ", ".join(str(c) for c, _ in stuck[max_workers:]))
    if errors: lines.append(f"  {errors} read errors (?)")
    return "\n".join(lines)

  def on_hang(self):
    """Collect a hang snapshot and raise `RuntimeError` when a device wait times out."""
    msg = f"{self.name} hang detected (timeout {self.timeout_s * 1000:.0f} ms)"
    try: msg += f"\n{self.name}: {self.hang_report()}"
    except Exception as e: msg += f"\n{self.name} hang snapshot failed: {e!r}"
    raise RuntimeError(msg)

  def close(self) -> None:
    """Sync, stop Ethernet/worker cores, unpin host arenas, power down, and close the device fd."""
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
    self.workers = list(self.grid.worker_coords())
    self.dram_heap = Allocator(self.grid.banks * DRAM_BANK_SIZE, base=abi.DRAM_BASE, block_size=self.grid.banks * abi.DRAM_PAGE)
    self.l1_allocs, self._l1_limits, self.host_arenas, self.deferred, self._next_host = {}, None, {}, collections.deque(), 0x10000
    self.exchange_peer, self._closed, self._x280_win, self._viz_oob = None, False, None, None
    self.timeline = self.alloc_host(16)
    assert self.timeline.host is not None
    self.tl = self.timeline.host.view(0, 16, fmt="I").mv
    self.stage, self.stagectl = self.alloc_host(16), self.alloc_host(32)
  def alloc_host(self, nbytes:int) -> Mem:
    """Allocate a mock pinned host buffer backed by an in-process `bytearray`."""
    addr, self._next_host = self._next_host, self._next_host + round_up(max(64, nbytes), 64)
    return Mem(self, addr, nbytes, "host", _NullMem(nbytes))
  def pin(self, va:int, size:int) -> int:
    """No-op DMA pin returning `va` unchanged."""
    return va
  def unpin(self, va:int, size:int):
    """No-op DMA unpin."""
    pass
  def submit(self, addr:int, cmd:memoryview) -> int:
    """Record a mock command stream submission and advance the submitted sequence counter."""
    self.tl[1] = (self.tl[1] + 1) & 0xffffffff
    return self.tl[1]
  def wait_signal(self, mv, val:int, idx:int=0):
    """No-op signal wait."""
    pass
  def sync(self) -> None:
    """Mark all submitted mock streams as completed."""
    self.tl[0] = self.tl[1]
  def feed_stage(self, *args):
    """No-op host staging transfer."""
    pass
  def finish_stage(self, count:int):
    """No-op host staging completion."""
    pass
  def copy_host(self, cin:bool, addr:int, raw:Any, nbytes:int|None=None):
    """Accept host-to-device uploads as a no-op; raise `RuntimeError` on device-to-host copyout."""
    if not cin: raise RuntimeError("no copyout on NULL")
  def trained_eth(self) -> dict:
    """Return an empty Ethernet link map (no physical links on `NullCard`)."""
    return {}
  def close(self) -> None:
    """Mark this `NullCard` closed."""
    self._closed = True

class _AttachedCard(Card):
  # Use tt-kmd's reset-safe NOC_READ instead of mapping a TLB into the monitoring process.
  def __init__(self, node:int, *, allow_reset:bool):
    self.node, self.allow_reset = node, allow_reset
    self.fd = FileIOInterface(f"/dev/tenstorrent/{node}", (os.O_RDWR if allow_reset else os.O_RDONLY) | os.O_CLOEXEC | os.O_APPEND | os.O_NONBLOCK)
  def ioctl(self, nr:int, fmt:str, *args:int) -> tuple[int, ...]:
    if nr != NOC_READ and not (nr == LOCK_CTL and args[1] == 2):
      if not self.allow_reset or nr not in (RESET_DEVICE, SET_POWER_STATE): raise PermissionError("read-only card attachment")
    return super().ioctl(nr, fmt, *args)
  def read32(self, core:tuple[int, ...], addr:int) -> int:
    x, y = core
    if 1 <= x <= 16 and 2 <= y < 2 + MAX_ROWS: raise PermissionError("worker reads require a powered Card, not Card.attach()")
    return self.ioctl(NOC_READ, "IIHHBB2xQQ", 32, 0, *core, 0, 4, addr, 0)[-1]
  def close(self) -> None: self.fd.close()
