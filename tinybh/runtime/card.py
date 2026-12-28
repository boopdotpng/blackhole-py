"""Single-card Blackhole device interface (`Card`), resident firmware boot, DRAM/L1 heaps (`Mem`), and queue dispatch."""
from __future__ import annotations
import atexit, collections, contextlib, mmap, os, struct, sys, time
from dataclasses import dataclass
from functools import cached_property
from typing import Any
from tinybh.autogen.rv32 import jal as _jal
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
L2CPU_RESET_REG, PLL4_CNTL1, PLL4_CNTL5, TAG_L2CPUCLK0 = 0x80030014, 0x80020504, 0x80020514, 17
X280_PERIPH_HI = 0xFFFF_F7FE_FFF1_0000
X280_RESET_VEC_HI, X280_SCRATCH_HI = X280_PERIPH_HI + 0x000, X280_PERIPH_HI + 0x100
X280_RNMI_TRIG_HI, X280_RNMI_VEC_HI = X280_PERIPH_HI + 0x414, X280_PERIPH_HI + 0x418
X280_SCRATCH_PA, X280_CCACHE_WAYEN = 0x0000_2001_0100, 0x0000_0201_0008
X280_CLUSTERS = ((8, 3), (8, 9), (8, 5), (8, 7))
X280_CLUSTER_BASES = (0x40012E000000, 0x40012E000000, 0x40012E000000, 0x40012E400000)
X280_CLUSTER_LOCAL_BANKS = (5, 6, 7, 7)
X280_PLL_SOLUTIONS = {200: (128, (15, 15, 15, 15)), 800: (64, (1, 1, 1, 1)), 1000: (80, (1, 1, 1, 1)), 1750: (140, (1, 1, 1, 1))}
SOFT_RESET, RESET_ALL, RESET_BRISC, RESET_HOLD = 0xFFB121B0, 0x47800, 1 << 11, 0x180BF
TT_TIMEOUT_MS = float(getenv("TT_TIMEOUT_MS", 30000))

def until(what:str, fn, timeout:float=30.0, *, step:float=0.0, on_timeout=None):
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
  host: MMIOInterface | None = None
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
  def __init__(self, card:Card, core:tuple[int, int], offset:int, *, win:MMIOInterface|None=None, ptrs_off:int=abi.WPTR,
               inline_base:int=0, inline_slots:int=0, inline_slot_sz:int=2048):
    self.card, self.put = card, 0
    l1 = card.window(core)[1] if win is None else win
    self.ring = l1.view(offset, abi.RING_DEPTH * abi.RING_ENTRY * 4, fmt="I").mv
    self.ptrs = l1.view(ptrs_off, 8, fmt="I").mv
    self._inline_base, self._inline_slots, self._inline_slot_sz = inline_base, inline_slots, inline_slot_sz
    self._inline_mv = l1.view(inline_base, inline_slots * inline_slot_sz, fmt="Q").mv if inline_slots else None
  def submit(self, cmd_addr:int, nbytes:int, cmd_mv=None):
    seq = (self.put + 1) & 0xffffffff
    use_inline = self._inline_mv is not None and cmd_mv is not None and nbytes <= self._inline_slot_sz and (nbytes & 7) == 0
    depth = self._inline_slots if use_inline else abi.RING_DEPTH
    until("ring slot", lambda: (seq - self.ptrs[1]) & 0xffffffff <= depth, self.card.timeout_s, on_timeout=self.card.on_hang)
    if use_inline:
      qwords = nbytes >> 3
      qoff = ((seq % self._inline_slots) * self._inline_slot_sz) >> 3
      self._inline_mv[qoff:qoff + qwords] = cmd_mv[:nbytes].cast("Q")
      cmd_addr = (1 << 63) | (self._inline_base + (qoff << 3))
    at = (seq % abi.RING_DEPTH) * abi.RING_ENTRY
    self.ring[at], self.ring[at + 1], self.ring[at + 2] = cmd_addr & 0xffffffff, cmd_addr >> 32, nbytes
    self.ptrs[0] = self.put = seq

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
  """Single Tenstorrent Blackhole card handle managing firmware, DRAM/L1/host heaps, MMIO, and command rings."""
  @property
  def all(self) -> Workers:
    """Handle representing all active worker cores on this card (for `cores=card.all`)."""
    return Workers(self)
  @property
  def cp_hi(self) -> int:
    return abi.X280_CP_HI_TAG if self.grid.reserved == 0 else (1 << 30) | (self.grid.cp_coord[1] << 6) | self.grid.cp_coord[0]
  @property
  def dma_hi(self) -> int:
    return abi.X280_DMA_HI_TAG if self.grid.reserved == 0 else (1 << 30) | (self.grid.dma_coord[1] << 6) | self.grid.dma_coord[0]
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
    self.card, self.asic_id, self.bdf = info.card_type or "blackhole", info.asic_id, info.bdf
    self.set_power(True)
    self.eth_enabled = self.telemetry(TAG_ENABLED_ETH) & 0x3fff
    self.grid = Grid.from_telemetry(self.telemetry(TAG_TENSIX_COLS), self.telemetry(TAG_GDDR_BANKS), self.eth_enabled, sku=self.card)
    if self.grid.banks not in abi.FW_SUPPORTED_BANKS:
      raise RuntimeError(f"{self.card} has {self.grid.banks} DRAM banks, firmware supports {abi.FW_SUPPORTED_BANKS}")
    try: mrisc = self.telemetry(TAG_GDDR_MRISC_NOC2AXI_PORT)
    except RuntimeError: mrisc = MRISC_PORTS
    if mrisc != MRISC_PORTS: raise RuntimeError(f"CMFW reports MRISC DRAM ports {mrisc:#x}, expected {MRISC_PORTS:#x}")
    self.workers, self.cp, self.dma = list(self.grid.worker_coords()), self.grid.cp_coord, self.grid.dma_coord
    self.all_tiles, self.rects = self.grid.all_tiles_rect(), list(self.grid.worker_rects())
    self.bcast, self.exchange_peer, self.eriscs = [self.window(r)[1] for r in self.rects], None, {}
    self._x280_win = self.window(abi.X280_TILE, abi.X280_DDR_BASE)[1] if self.grid.reserved == 0 else None
    self._boot()
    self.dram_heap = Allocator(self.grid.banks * DRAM_BANK_SIZE, base=abi.DRAM_BASE, block_size=self.grid.banks * abi.DRAM_PAGE)
    self.l1_allocs, self._l1_limits, self.host_arenas, self.deferred = {}, None, {}, collections.deque()
    if self._x280_win is not None:
      self.compute = RingQueue(self, self.cp, abi.X280_CP_RING_OFF, win=self._x280_win, ptrs_off=abi.X280_CP_STATE_OFF,
                               inline_base=0x0B0000, inline_slots=8, inline_slot_sz=16384)
      self.copy_q = RingQueue(self, self.dma, abi.X280_DMA_RING_OFF, win=self._x280_win, ptrs_off=abi.X280_DMA_STATE_OFF,
                              inline_base=0x0D0000, inline_slots=8, inline_slot_sz=16384)
    else:
      self.compute, self.copy_q = RingQueue(self, self.cp, abi.CP_RING), RingQueue(self, self.dma, abi.DMA_RING)
    self.timeline = self.alloc_host(16)
    self.tl = self.timeline.host.view(0, 16, fmt="I").mv  # [0]=done (GPU), [1]=submitted (host)
    self.tl[0] = self.tl[1] = 0
    self.cp_sync = self.dma_sync = 0
    self.stage, self.stagectl, self._dma_cmd = self.alloc_host(abi.STAGE_SLOTS * abi.STAGE_CHUNK), self.alloc_host(32), self.alloc_host(4096)
    self.reset_stage()
    self._closed = False
    atexit.register(self.close)

  # ---- KMD / MMIO ----

  def ioctl(self, nr:int, fmt:str, *args:int) -> tuple[int, ...]:
    self.fd.ioctl(0xfa00 | nr, data := bytearray(struct.pack("<" + fmt, *args)))
    return struct.unpack("<" + fmt, data)
  def in_use(self) -> bool: return bool(self.ioctl(LOCK_CTL, "IIB3xB3x", 4, 2, 20, 0)[-1] & 2)
  def reset_device(self, flag:int) -> bool: return self.ioctl(RESET_DEVICE, "IIII", 8, flag, 0, 0)[-1] == 0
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
    tile, win = abi.X280_TILE, self._x280_win
    assert win is not None
    if TAG_L2CPUCLK0 in self.telemetry_table:
      until("PLL4 clock enable", lambda: self.telemetry(TAG_L2CPUCLK0) > 0 or None, 2.0, step=0.01)
    rst = self.read32(ARC, L2CPU_RESET_REG)
    x280_img, aux_img, rnmi_img = abi.load_fw("x280.bin"), abi.load_fw("x280_aux.bin"), abi.load_fw("rnmi.bin")
    padded_rnmi = rnmi_img + bytes((-len(rnmi_img)) & 3)
    padded_aux = aux_img + bytes((-len(aux_img)) & 3)

    # Boot ALL 4 L2CPU clusters (16 X280 cores!) when enabled_l2cpu == 0xF (or just cluster 0 otherwise)
    en_l2 = self.telemetry(37) if 37 in self.telemetry_table else 1
    want_clusters = [cid for cid in range(4) if (en_l2 >> cid) & 1]
    cold_mask = sum((1 << (4 + cid)) for cid in want_clusters if not (rst & (1 << (4 + cid))))
    warm_clusters = [cid for cid in want_clusters if rst & (1 << (4 + cid))]

    # Park any already-running clusters via RNMI before modifying code or PLL
    for cid in warm_clusters:
      self.write32(X280_CLUSTERS[cid], X280_RNMI_TRIG_HI, 0xF)
    for cid in warm_clusters:
      ct = X280_CLUSTERS[cid]
      until(f"{self.name} X280 C{cid} RNMI park", lambda ct=ct: self.read32(ct, X280_SCRATCH_HI + 0x3C) != 0 or None, 2.0, step=0.001)

    # Cold clusters need 200 MHz safe reset release + WayEnable=15 + RNMI trampoline
    if cold_mask:
      self._slew_pll4(200)
      for cid in want_clusters:
        ct, base = X280_CLUSTERS[cid], X280_CLUSTER_BASES[cid]
        if cold_mask & (1 << (4 + cid)):
          self.write32(ct, X280_CCACHE_WAYEN, 15)
          if (self.read32(ct, X280_CCACHE_WAYEN) & 0xF) != 15:
            raise RuntimeError(f"{self.name}: L2CPU C{cid} WayEnable=15 did not commit")
          self.at(ct, X280_SCRATCH_HI, "B")[:len(padded_rnmi)] = padded_rnmi
          self.write32(ct, X280_SCRATCH_HI + 0x3C, 0)
          for h in range(4):
            self._write_u64(ct, X280_RNMI_VEC_HI + h * 16 + 0, X280_SCRATCH_PA)
            self._write_u64(ct, X280_RNMI_VEC_HI + h * 16 + 8, X280_SCRATCH_PA)
        for h in range(4): self._write_u64(ct, X280_RESET_VEC_HI + h * 8, base)
    else:
      self._slew_pll4(1750)
      for cid in want_clusters:
        ct, base = X280_CLUSTERS[cid], X280_CLUSTER_BASES[cid]
        for h in range(4): self._write_u64(ct, X280_RESET_VEC_HI + h * 8, base)
    self._x280_clusters = [X280_CLUSTERS[cid] for cid in want_clusters]

    # Load Aux clusters (1, 2, 3) code + mailbox seeds
    aux_mask = 0
    for cid in want_clusters:
      if cid == 0: continue
      ct, base = X280_CLUSTERS[cid], X280_CLUSTER_BASES[cid]
      self.at(ct, base, "B")[:len(padded_aux)] = padded_aux
      mb = base + 0x10000
      self.at(ct, mb, "B")[:64] = struct.pack("<4I", 0, cid, X280_CLUSTER_LOCAL_BANKS[cid], self.grid.banks) + bytes(48)
      self.at(ct, base + 0x10100, "B")[:64] = bytes(64)  # zero OobCtrl so Harts 1..3 start cleanly idle!
      aux_mask |= (1 << cid)

    # Zero Cluster 0 CP/DMA headers (cp.abi=0 so Harts 1..3 wait for Hart 0's init!) and seed config
    win.mv[abi.X280_CP_STATE_OFF:abi.X280_CP_STATE_OFF + 0x200] = bytes(0x200)
    stats_mv = win.view(abi.X280_STATS_OFF, 224, fmt="I").mv
    stats_mv[7] = len(self.workers)       # n_workers
    stats_mv[8] = self.grid.banks         # n_banks
    stats_mv[10] = 1                      # prof_enable
    stats_mv[52] = aux_mask               # aux_mask (offset 208 = 52 * 4)
    stats_mv[53] = 0                      # aux_lock
    padded_fw = x280_img + bytes((-len(x280_img)) & 3)
    win.mv[:len(padded_fw)] = padded_fw

    # Release cold clusters from reset, and unpark warm clusters!
    if cold_mask:
      self.write32(ARC, L2CPU_RESET_REG, rst | cold_mask)
    for cid in warm_clusters:
      self.write32(X280_CLUSTERS[cid], X280_RNMI_TRIG_HI, 0x0)

    # Wait for Cluster 0 CP+DMA and all Aux clusters to report ready!
    cp_hdr = win.view(abi.X280_CP_STATE_OFF, 0x40, fmt="I").mv
    dma_hdr = win.view(abi.X280_DMA_STATE_OFF, 0x40, fmt="I").mv
    until(f"{self.name} X280 CP+DMA boot", lambda: (cp_hdr[8] == 1 and dma_hdr[8] == 1) or None, 5.0, step=0.001)
    if cp_hdr[9] != abi.FW_ABI_VERSION or dma_hdr[9] != abi.FW_ABI_VERSION:
      raise RuntimeError("X280 firmware ABI mismatch: run make -C fw")
    for cid in want_clusters:
      if cid == 0: continue
      ct, mb = X280_CLUSTERS[cid], X280_CLUSTER_BASES[cid] + 0x10000
      until(f"{self.name} X280 Aux C{cid} boot", lambda ct=ct, mb=mb: self.read32(ct, mb) == 1 or None, 5.0, step=0.001)
    if cold_mask:
      self._slew_pll4(1750)
      stats_mv[6] = (self.telemetry(TAG_L2CPUCLK0) * 1000) if TAG_L2CPUCLK0 in self.telemetry_table else 1750000

  def x280_stats(self) -> dict[str, int | float]:
    """Read live X280 CQ, DMA, sampler, and cycle-breakdown counters directly from coherent L3."""
    if self._x280_win is None: return {}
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
    """Read recent hardware profiler events recorded by X280 CQ/DMA (20 ns mtime resolution)."""
    if self._x280_win is None: return []
    head = int(self._x280_win.view(abi.X280_STATS_OFF + 36, 4, fmt="I").mv[0])
    n = min(head, abi.X280_PROF_CAP, limit)
    out = []
    for k in range(head - n, head):
      off = abi.X280_PROF_OFF + (k % abi.X280_PROF_CAP) * 32
      t0, t1, seq, op, aux0, aux1 = struct.unpack_from("<QQIIII", self._x280_win.mv, off)
      out.append({"seq": seq, "opcode": op, "start_us": t0 / 50.0, "dur_us": (t1 - t0) / 50.0, "aux0": aux0, "aux1": aux1})
    return out

  def _boot(self):
    self.write32(self.all_tiles, SOFT_RESET, RESET_ALL | RESET_HOLD)
    if self._x280_win is not None:
      self._boot_x280()
    else:
      for core, imgs in ((self.dma, ((abi.QUEUE_FW_BASE, abi.load_fw("dma0.bin")), (abi.DMA_NCRISC_BASE, abi.load_fw("dma1.bin")))),
                         (self.cp, ((abi.QUEUE_FW_BASE, abi.load_fw("cp.bin")),))):
        self.at(core, abi.STATE)[:abi.STATE_SIZE] = bytes(abi.STATE_SIZE)
        self.write32(core, abi.DRAM_BANKS_ADDR, self.grid.banks)
        for base, img in imgs: self.at(core, base)[:len(img)] = img
        self.write32(core, 0, _jal(0, abi.QUEUE_FW_BASE))
        self.write32(core, SOFT_RESET, RESET_ALL & ~RESET_BRISC)
        self._wait_for(core, abi.READY)
        if self.read32(core, abi.QUEUE_ABI) != abi.FW_ABI_VERSION: raise RuntimeError("firmware ABI mismatch: run make -C fw")
    self._boot_workers()

  def _boot_workers(self):
    for r in self.rects: self.write32(r, SOFT_RESET, RESET_ALL | RESET_HOLD)
    low = bytearray(abi.WORKER_BASE)
    struct.pack_into("<I", low, 0, _jal(0, abi.WORKER_BASE))
    struct.pack_into("<I", low, abi.CP_NOC, (self.cp[1] << 6) | self.cp[0])
    struct.pack_into("<I", low, abi.DRAM_BANKS_ADDR, self.grid.banks)
    blob = bytes(low) + abi.load_fw("worker.bin")
    for w in self.bcast:
      w.mv[:4] = blob[:4]
      w.mv[abi.CP_NOC:len(blob)] = blob[abi.CP_NOC:]  # keep ARC throttle word at 0x10; BRISC sets 0x14..0x1f
    for r in self.rects: self.write32(r, SOFT_RESET, RESET_ALL & ~RESET_BRISC)
    for w in self.workers: self._wait_for(w, abi.WORK_READY)

  def trained_eth(self) -> dict[int, tuple[tuple[int, ...], tuple[int, ...]]]:
    live = (self.telemetry(TAG_ETH_LIVE_STATUS) >> 16) & self.eth_enabled
    return {ch: (tuple(self.at(c, BOOT_RESULTS + 0x3c0, "I")[:4]), tuple(self.at(c, BOOT_RESULTS + 0x3e0, "I")[:4]))
            for ch, x in enumerate(abi.ETH_X) if (live & (1 << ch)) and (c := (x, 1))
            and self.read32(c, BOOT_RESULTS + 4) == 1 and self.read32(c, BOOT_RESULTS + 0x204) == 1}

  def start_eth(self, ch:int):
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
    if self.read32(core, abi.LINK_BOX + 4) != abi.FW_ABI_VERSION: raise RuntimeError("ERISC firmware ABI mismatch: run make -C fw")
    if len(self.eriscs) == 1: self.configure_exchange([ch])

  def configure_exchange(self, channels:list[int] | tuple[int, ...]):
    self.exchange_peer = None
    if not (k := len(channels)): return
    nocs = [(1 << 30) | (1 << 6) | abi.ETH_X[ch] for ch in channels]
    if k == 1:
      for r in self.rects:
        self.write32(r, abi.LINK_NOC, nocs[0])
        self.write32(r, abi.LINK_LINKS, 1)
    else:
      for cid, w in enumerate(self.workers):
        slot, lane = divmod(cid, k)
        self.write32(w, abi.LINK_NOC, nocs[lane])
        self.at(w, abi.LINK_RANK, "B")[0:12] = struct.pack("<3I", slot, lane, k)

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
      if m.space == "l1":
        del self.l1_allocs[id(m)]
        self._l1_limits = None
      elif m._heap is not None:
        m._heap.free(m.addr)
        if m._heap in self.host_arenas and m._heap.empty: self._release_arena(*self.host_arenas.pop(m._heap)[:2])

  def _free_mem(self, m:Mem):
    self.deferred.append((int(self.tl[1]), m))
    self._reap()

  def _with_reap(self, fn):
    for retry in (True, False):
      self._reap()
      if (res := fn(retry)) is not None: return res
      self.sync()

  def check_l1(self, ends, name:str=""):
    if not 0 < len(ends) <= len(self.workers): raise ValueError(f"{name}: invalid active worker count")
    def step(retry):
      limits = self.l1_limits[:len(ends)]
      if (bad := next((i for i, (e, l) in enumerate(zip(ends, limits)) if e > l), None)) is None: return True
      if not (retry and self.deferred):
        raise abi.L1Overflow(f"{self.name}: {name} reserves through {ends[bad]:#x} on core {bad}, persistent L1 starts at {limits[bad]:#x}")
    self._with_reap(step)

  def alloc_dram(self, nbytes:int) -> Mem:
    """Allocate `nbytes` of bank-interleaved device DRAM."""
    def step(retry):
      try: return self.dram_heap.alloc(nbytes)
      except MemoryError:
        if not retry: raise
    return Mem(self, self._with_reap(step), nbytes, "dram", None, self.dram_heap)

  def alloc_l1(self, nbytes:int, cores:int|None=None) -> Mem:
    """Allocate `nbytes` of persistent top-of-L1 SRAM across workers in bitmask `cores` (default: all workers)."""
    mask = ((1 << len(self.workers)) - 1) if cores is None else cores
    if not 0 < mask < (1 << len(self.workers)): raise ValueError("invalid L1 worker mask")
    size = round_up(max(64, nbytes), 64)
    def step(retry):
      addr = abi.L1_END - size
      for lo, hi, used in sorted(self.l1_allocs.values(), reverse=True):
        if mask & used and addr < hi and lo < addr + size: addr = lo - size
      if addr >= abi.DATA_BASE: return addr
      if not (retry and self.deferred): raise abi.L1Overflow(f"cannot allocate {nbytes} bytes of persistent L1")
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
    ctl = self.stagectl.host.view(0, 32, fmt="I").mv
    ctl[0] = ctl[4] = abi.STAGE_SLOTS

  def feed_stage(self, feeds):
    ctl, stage = self.stagectl.host.view(0, 32, fmt="I").mv, self.stage.host.mv
    for n, (cin, host_mv, off, nb) in enumerate(feeds, abi.STAGE_SLOTS):
      self.wait_signal(ctl, (n + 1 - abi.STAGE_SLOTS if cin else n + 1) & 0xffffffff, 4)
      pos = (n % abi.STAGE_SLOTS) * abi.STAGE_CHUNK
      if cin: stage[pos:pos + nb] = host_mv[off:off + nb]
      else: host_mv[off:off + nb] = stage[pos:pos + nb]
      ctl[0] = (n + 1) & 0xffffffff
    self.wait_signal(ctl, (abi.STAGE_SLOTS + len(feeds)) & 0xffffffff, 4)
    self.reset_stage()

  def _fast_dma_ok(self) -> bool:
    if self.grid.reserved != 0 or self._closed: return False
    nw = min(16, len(self.workers))
    return nw > 0 and all(l >= abi.DATA_BASE + 65536 for l in self.l1_limits[:nw])

  def _get_fast_dma_prog(self):
    if (prog := getattr(self, "_fast_dma_prog", None)) is not None: return prog
    from tinybh.asm import RInst, RV32Builder, S0, ZERO, assemble_rv32
    from tinybh.runtime.graph import Program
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

  def _get_fast_dma_cg(self):
    if (cg := getattr(self, "_fast_dma_cg", None)) is not None: return cg
    from tinybh.runtime.graph import Param, Queue
    q = Queue()
    q.exec(self, self._get_fast_dma_prog(),
           [Param("dst", "Q"), Param("src", "Q"), Param("n_chunks", "I")],
           name="x280_fast_dma")
    cg = q.compile()
    self._fast_dma_cg = cg
    return cg

  def copy_host(self, cin:bool, addr:int, raw:bytes|bytearray|memoryview, nbytes:int|None=None):
    mv = memoryview(raw).cast("B")
    nb, stage, cmd = mv.nbytes if nbytes is None else nbytes, self.stage.host.mv, self._dma_cmd.host.mv
    self.sync()
    if not nb: return
    # Fast path on X280 (0 reserved cores): dispatch 16-worker on-demand Tensix DMA burst (~57 GB/s PCIe!)
    if nb >= 256 * 1024 and (addr & 63) == 0 and self._fast_dma_ok():
      cg = self._get_fast_dma_cg()
      bulk_total = nb & ~16383
      win = abi.STAGE_SLOTS * abi.STAGE_CHUNK  # 4 MiB pinned stage buffer
      for off in range(0, bulk_total, win):
        take = min(win, bulk_total - off)
        if cin: stage[:take] = mv[off:off + take]
        cg.run({"dst": addr + off if cin else self.stage.addr,
                "src": self.stage.addr if cin else addr + off,
                "n_chunks": take // 16384}, wait=True)
        if not cin: mv[off:off + take] = stage[:take]
      rem = nb - bulk_total
      if rem:
        self.copy_host(cin, addr + bulk_total, mv[bulk_total:nb], rem)
      return
    if nb <= abi.STAGE_CHUNK:
      seq = (int(self.tl[1]) + 1) & 0xffffffff
      if cin: stage[:nb] = mv[:nb]
      cmd[:4 * abi.PKT_SIZE] = bytes(4 * abi.PKT_SIZE)
      struct.pack_into("<IIQQI", cmd, 0, abi.PKT_COPY, 0, addr if cin else self.stage.addr, self.stage.addr if cin else addr, nb)
      struct.pack_into("<IIIII", cmd, abi.PKT_SIZE, abi.PKT_SIGNAL, abi.SYNC_LOCAL, abi.QUEUE_TL, 0, seq)
      struct.pack_into("<IIIII", cmd, 2 * abi.PKT_SIZE, abi.PKT_SIGNAL, 0, abi.QUEUE_TL, self.cp_hi, seq)
      struct.pack_into("<IIQI", cmd, 3 * abi.PKT_SIZE, abi.PKT_SIGNAL, 0, self.timeline.addr, seq)
      self.copy_q.submit(self._dma_cmd.addr, 4 * abi.PKT_SIZE)
      self.tl[1] = seq
      self.sync()
      if not cin: mv[:nb] = stage[:nb]
      return
    win = 32 * abi.STAGE_CHUNK
    for base in range(0, nb, win):
      chunk_nb, seq, pos, feeds = min(win, nb - base), (int(self.tl[1]) + 1) & 0xffffffff, 0, []
      for off in range(0, chunk_nb, abi.STAGE_CHUNK):
        n, take = abi.STAGE_SLOTS + len(feeds), min(abi.STAGE_CHUNK, chunk_nb - off)
        slot = self.stage.addr + (n % abi.STAGE_SLOTS) * abi.STAGE_CHUNK
        cmd[pos:pos + 3 * abi.PKT_SIZE] = bytes(3 * abi.PKT_SIZE)
        struct.pack_into("<IIQI", cmd, pos, abi.PKT_WAIT, 0, self.stagectl.addr, (n + 1 if cin else n + 1 - abi.STAGE_SLOTS) & 0xffffffff)
        struct.pack_into("<IIQQI", cmd, pos + abi.PKT_SIZE, abi.PKT_COPY, 0,
                         addr + base + off if cin else slot, slot if cin else addr + base + off, take)
        struct.pack_into("<IIQI", cmd, pos + 2 * abi.PKT_SIZE, abi.PKT_SIGNAL, 0, self.stagectl.addr + 16, (n + 1) & 0xffffffff)
        pos += 3 * abi.PKT_SIZE
        feeds.append((cin, mv, base + off, take))
      cmd[pos:pos + 3 * abi.PKT_SIZE] = bytes(3 * abi.PKT_SIZE)
      struct.pack_into("<IIIII", cmd, pos, abi.PKT_SIGNAL, abi.SYNC_LOCAL, abi.QUEUE_TL, 0, seq)
      struct.pack_into("<IIIII", cmd, pos + abi.PKT_SIZE, abi.PKT_SIGNAL, 0, abi.QUEUE_TL, self.cp_hi, seq)
      struct.pack_into("<IIQI", cmd, pos + 2 * abi.PKT_SIZE, abi.PKT_SIGNAL, 0, self.timeline.addr, seq)
      pos += 3 * abi.PKT_SIZE
      self.copy_q.submit(self._dma_cmd.addr, pos)
      self.tl[1] = seq
      self.feed_stage(feeds)
      self.sync()

  def wait_signal(self, mv, value:int, idx:int=0):
    until("signal", lambda: ((int(mv[idx]) - value) & 0xffffffff) < 0x80000000, self.timeout_s, on_timeout=self.on_hang)
  def sync(self) -> None:
    """Block until all submitted compute and copy work on this card has completed."""
    self.wait_signal(self.tl, int(self.tl[1]), 0)

  def hang_report(self, *, max_workers:int=8) -> str:
    """Inspect CP, DMA, and worker L1 status registers to format a diagnostic hang report."""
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
    if self._x280_win is not None:
      cp_h = self._x280_win.view(abi.X280_CP_STATE_OFF, 0x30, fmt="I").mv
      dm_h = self._x280_win.view(abi.X280_DMA_STATE_OFF, 0x30, fmt="I").mv
      st = self.x280_stats()
      cols = [hex(int(self._x280_win.view(abi.X280_COL_DONE_OFF + 16 * i, 4, fmt="I").mv[0])) for i in range(self.grid.cols)]
      lines += [f"  X280 CP  (8,3) WPTR={cp_h[0]} RPTR={cp_h[1]} TL={cp_h[2]} SYNC={cp_h[3]} READY={cp_h[8]} exec={st['cp_exec_count']} work_done={st['cp_work_done']}",
                f"  X280 DMA (8,3) WPTR={dm_h[0]} RPTR={dm_h[1]} TL={dm_h[2]} SYNC={dm_h[3]} READY={dm_h[8]} copies={st['dma_copy_count']} bytes={st['dma_bytes']}",
                f"  X280 col_done: {' '.join(cols)} traps={st['traps']}"]
    else:
      for name, core, counters in (("CP", self.cp, ("CP_WORK_DONE", "CP_PROG_COUNT", "CP_CODE_GEN")),
                                   ("DMA", self.dma, ("DMA_COPY_GO", "DMA_COPY_DONE", "DMA_PIPE_PROD", "DMA_PIPE_CONS"))):
        lines += [f"  {name} {core} {fields({k: read(core, a) for k, a in (('WPTR', abi.WPTR), ('RPTR', abi.WPTR + 4), ('READY', abi.READY))})}",
                  "    " + fields({k: read(core, getattr(abi, k)) for k in counters})]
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
  def __setitem__(self, k, v): self.buf[k] = v
  def view(self, off:int=0, sz:int|None=None, fmt:str="B"):
    v = _NullMem(0); v.mv = self.mv[off:None if sz is None else off + sz].cast(fmt); return v

class NullCard(Card):
  """No-hardware Blackhole device (`NULL=1`): real DRAM/L1 heaps, Queue compilation, DEBUG, VIZ, precision, sim, and verify."""
  def __init__(self, index:int=0, grid:Grid|None=None):
    from tinybh.runtime.grid import detect_grid
    self.index, self.name, self.grid = index, f"NULL:{index}" if index else "NULL", grid or detect_grid()
    self.workers, self.cp, self.dma = list(self.grid.worker_coords()), self.grid.cp_coord, self.grid.dma_coord
    self.dram_heap = Allocator(self.grid.banks * DRAM_BANK_SIZE, base=abi.DRAM_BASE, block_size=self.grid.banks * abi.DRAM_PAGE)
    self.l1_allocs, self._l1_limits, self.host_arenas, self.deferred, self._next_host = {}, None, {}, collections.deque(), 0x10000
    self.compute = self.copy_q = self
    self.exchange_peer, self.cp_sync, self.dma_sync, self._closed = None, 0, 0, False
    self.timeline = self.alloc_host(16)
    self.tl = self.timeline.host.view(0, 16, fmt="I").mv
    self.stage, self.stagectl = self.alloc_host(16), self.alloc_host(32)
  def alloc_host(self, nbytes:int) -> Mem:
    addr, self._next_host = self._next_host, self._next_host + round_up(max(64, nbytes), 64)
    return Mem(self, addr, nbytes, "host", _NullMem(nbytes))
  def pin(self, va:int, size:int) -> int: return va
  def unpin(self, va:int, size:int): pass
  def submit(self, cmd_addr:int, nbytes:int, cmd_mv=None): pass
  def wait_signal(self, mv, val:int, idx:int=0): pass
  def sync(self): self.tl[0] = self.tl[1]
  def feed_stage(self, feeds): pass
  def copy_host(self, cin:bool, addr:int, raw:bytes|bytearray|memoryview, nbytes:int|None=None):
    if not cin: raise RuntimeError("no copyout on NULL")
  def trained_eth(self) -> dict: return {}
  def close(self) -> None: self._closed = True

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
