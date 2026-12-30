"""Blackhole device interface (`Card`, `NullCard`, `Cluster`, `SharedRing`), KMD/MMIO/allocator, firmware boot, and DRAM/L1 heaps."""
from __future__ import annotations
import atexit, collections, contextlib, ctypes, fcntl, mmap, os, struct, sys, time
from bisect import bisect_left
from ctypes import c_int, c_int64, c_size_t, c_uint64, c_void_p
from dataclasses import dataclass
from functools import cached_property
from typing import Any, cast
from tinybh.helpers import NULL, getenv, round_up, to_mv
from tinybh.runtime import abi
from tinybh.runtime.grid import DRAM_BANK_SIZE, Grid, P150

SYSFS_ROOT = "/sys/class/tenstorrent"
_libc = ctypes.CDLL(None, use_errno=True)
_mmap, _munmap = _libc.mmap, _libc.munmap
_mmap.restype, _mmap.argtypes = c_uint64, [c_void_p, c_size_t, c_int, c_int, c_int, c_int64]
_munmap.restype, _munmap.argtypes = c_int, [c_void_p, c_size_t]

def read_sysfs(path: str, default: str | None = "") -> str | None:
  try:
    with open(path) as f: return f.read().strip()
  except OSError: return default

def probe_sysfs(node: int) -> tuple[str, bool]:
  base = f"{SYSFS_ROOT}/tenstorrent!{node}"
  return (read_sysfs(f"{base}/tt_card_type") or "").lower(), (read_sysfs(f"{base}/device/iommu_group/type") or "").startswith("DMA")

def visible_cards() -> list[int]:
  try: cards = sorted(int(x) for x in os.listdir("/dev/tenstorrent") if x.isdigit())
  except FileNotFoundError: return []
  if not (visible := getenv("TT_DEVICES", "")): return cards
  ids = [int(x) for x in visible.split(",")]
  if len(set(ids)) != len(ids) or any(not 0 <= i < len(cards) for i in ids): raise ValueError(f"invalid TT_DEVICES={visible} for {cards}")
  return [cards[i] for i in ids]

class FileIOInterface:
  def __init__(self, path: str, flags: int = os.O_RDONLY): self.fd = os.open(path, flags)
  def close(self):
    if getattr(self, "fd", -1) >= 0: os.close(self.fd); self.fd = -1
  def __del__(self): self.close()
  def ioctl(self, request, arg): return fcntl.ioctl(self.fd, request, arg)
  def mmap(self, start, sz, prot, flags, offset): return FileIOInterface._mmap(start, sz, prot, flags, self.fd, offset)
  @staticmethod
  def _mmap(start, sz, prot, flags, fd, offset):
    if (x := _mmap(start, sz, prot, flags, fd, offset)) == 0xffffffffffffffff:
      raise OSError(f"Failed to mmap {sz} bytes at {hex(start)}: {os.strerror(ctypes.get_errno())}")
    return x
  @staticmethod
  def anon_mmap(start, sz, prot, flags, offset): return FileIOInterface._mmap(start, sz, prot, flags, -1, offset)
  @staticmethod
  def munmap(buf, sz): return _munmap(buf, sz)

class MMIOInterface:
  def __init__(self, src: int | bytearray | memoryview, nbytes: int, fmt: str = "B"):
    self.src, self.nbytes, self.fmt = src, nbytes, fmt
    raw = to_mv(src, nbytes) if isinstance(src, int) else memoryview(src)[:nbytes]
    self.mv = raw.cast(cast(Any, fmt))
  def __getitem__(self, k): return (self.mv[k] if self.fmt == "B" else self.mv[k].tolist()) if isinstance(k, slice) else self.mv[k]
  def __setitem__(self, k, v): self.mv[k] = v
  def view(self, offset: int = 0, size: int | None = None, fmt: str | None = None) -> MMIOInterface:
    sz = (self.nbytes - offset) if size is None else size
    src = (self.src + offset) if isinstance(self.src, int) else memoryview(self.src)[offset:offset + sz]
    return MMIOInterface(src, sz, fmt=fmt or self.fmt)

class Allocator:
  def __init__(self, size: int, base: int = 0, block_size: int = 64):
    self.size, self.base, self.block_size = size, base, block_size
    self.free_blocks: list[tuple[int, int]] = [(0, size)] if size > 0 else []
    self.used: dict[int, int] = {}
  def alloc(self, req_size: int) -> int:
    sz = round_up(max(self.block_size, req_size), self.block_size)
    for i, (lo, length) in enumerate(self.free_blocks):
      if sz <= length:
        self.free_blocks[i:i + 1] = [(lo + sz, length - sz)] if sz < length else []
        self.used[lo] = sz
        return lo + self.base
    raise MemoryError(f"Can't allocate {req_size} bytes")
  def free(self, addr: int):
    lo = addr - self.base
    hi = lo + self.used.pop(lo)
    i = bisect_left(self.free_blocks, (lo, 0))
    if i > 0 and sum(self.free_blocks[i - 1]) == lo: lo = self.free_blocks.pop(i := i - 1)[0]
    if i < len(self.free_blocks) and self.free_blocks[i][0] == hi: hi += self.free_blocks.pop(i)[1]
    self.free_blocks.insert(i, (lo, hi - lo))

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

def until(what: str, fn, timeout: float = 30.0, *, step: float = 0.0, on_timeout=None):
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
  card: Card; addr: int; nbytes: int; space: str
  host: MMIOInterface | None = None; _heap: Allocator | None = None; _freed: bool = False; _parent: Mem | None = None
  @property
  def root(self) -> Mem: return self if self._parent is None else self._parent
  def check(self, graph: Any = None) -> None:
    if self.root._freed: raise ValueError("use of freed device memory")
  def __del__(self):
    if self._parent is None and not getattr(self.card, "_closed", True): self.free()
  def view(self, offset: int, nbytes: int) -> Mem:
    if offset < 0 or nbytes < 0 or offset + nbytes > self.nbytes: raise ValueError(f"slice [{offset}:{offset + nbytes}] out of {self.nbytes}")
    return Mem(self.card, self.addr + offset, nbytes, self.space, self.host.view(offset, nbytes) if self.host is not None else None, _parent=self.root)
  def free(self) -> None:
    if self._freed or (self._heap is None and id(self) not in self.card.l1_allocs): return
    self._freed = True
    self.card._free_mem(self)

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
    self.l1_allocs, self._l1_limits, self.host_arenas = {}, None, {}
    self.exchange_peer, self._viz_oob, self._closed = None, None, False
    self.timeline = self.alloc_host(16)
    assert self.timeline.host is not None
    self.tl = self.timeline.host.view(0, 16, fmt="I").mv
    self.tl[0] = self.tl[1] = 0

  def __init__(self, index: int = 0, *, timeout_ms: float = TT_TIMEOUT_MS):
    if not 0 <= index < len(cards := visible_cards()): raise RuntimeError(f"card {index} does not exist ({len(cards)} available)")
    self.index, self.name, self.timeout_s, self.node = index, f"TT:{index}" if index else "TT", timeout_ms / 1000.0, cards[index]
    self.fd = FileIOInterface(f"/dev/tenstorrent/{self.node}", os.O_RDWR | os.O_CLOEXEC | os.O_APPEND)
    if not self.ioctl(LOCK_CTL, "IIB3xB3x", 4, 0, 20, 0)[-1]: raise RuntimeError(f"{self.name} is in use by another process")
    self._tlb_mmaps: list[int] = []
    (self.tlb, self.win), self.target = self.window(), None
    card_type, iommu_dma = probe_sysfs(self.node)
    if not iommu_dma: raise RuntimeError("Blackhole requires IOMMU enabled for pinned host memory")
    self.sku = card_type or "blackhole"
    self.set_power(True)
    self.eth_enabled = self.telemetry(TAG_ENABLED_ETH) & 0x3fff
    self.grid = Grid.from_telemetry(self.telemetry(TAG_TENSIX_COLS), self.telemetry(TAG_GDDR_BANKS))
    if self.grid.banks not in abi.FW_SUPPORTED_BANKS: raise RuntimeError(f"{self.sku} has {self.grid.banks} DRAM banks, firmware supports {abi.FW_SUPPORTED_BANKS}")
    try: mrisc = self.telemetry(TAG_GDDR_MRISC)
    except RuntimeError: mrisc = MRISC_PORTS
    if mrisc != MRISC_PORTS: raise RuntimeError(f"CMFW reports MRISC DRAM ports {mrisc:#x}, expected {MRISC_PORTS:#x}")
    self.all_tiles, self.eriscs = self.grid.all_tiles_rect(), {}
    self._x280_win = win = self.window(abi.X280_TILE, abi.X280_DDR_BASE)[1]
    self.write32(self.all_tiles, SOFT_RESET, RESET_ALL | RESET_HOLD)
    self._init_heaps()
    self._boot_x280()
    self._boot_workers()
    self._ring = win.view(abi.X280_RING_OFF, abi.RING_DEPTH * abi.RING_ENTRY * 4, fmt="I").mv
    self._ptrs = win.view(abi.X280_CTRL_OFF, 8, fmt="I").mv
    self._inline = win.view(abi.X280_INLINE_OFF, abi.INLINE_SLOTS * abi.INLINE_BYTES, fmt="Q").mv
    struct.pack_into("<Q", win.mv, abi.X280_CTRL_OFF + 8, self.timeline.addr)
    self.stage = self.alloc_host(abi.STAGE_SLOTS * abi.STAGE_CHUNK)
    atexit.register(self.close)

  def ioctl(self, nr: int, fmt: str, *args: int) -> tuple[int, ...]:
    self.fd.ioctl(0xfa00 | nr, data := bytearray(struct.pack("<" + fmt, *args)))
    return struct.unpack("<" + fmt, data)
  def set_power(self, on: bool): self.ioctl(SET_POWER_STATE, "IIBBH28x", 40, 0, 0, 15, 15 if on else 0)
  def pin(self, va: int, size: int) -> int: return self.ioctl(PIN_PAGES, "IIQQQQ", 16, 2, va, size, 0, 0)[-1]
  def unpin(self, va: int, size: int): self.ioctl(UNPIN_PAGES, "QQQ", va, size, 0)
  def window(self, core: tuple[int, ...] | None = None, addr: int = 0) -> tuple[int, MMIOInterface]:
    _, _, tlb, _, offset, _, _ = self.ioctl(ALLOCATE_TLB, "QQIIQQQ", TLB_SIZE, 0, 0, 0, 0, 0, 0)
    if core is not None: self.configure(tlb, core, addr)
    self._tlb_mmaps.append(va := self.fd.mmap(0, TLB_SIZE, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, offset))
    return tlb, MMIOInterface(va, TLB_SIZE)
  def configure(self, tlb: int, core: tuple[int, ...], addr: int):
    x0, y0, x1, y1 = core * (4 // len(core))
    self.ioctl(CONFIGURE_TLB, "IIQ4HBBB21x", tlb, 0, addr, x1, y1, x0, y0, 0, len(core) == 4, 1)
  def at(self, core: tuple[int, ...], addr: int, fmt: str = "B") -> MMIOInterface:
    if self.target != (target := (core, addr & -TLB_SIZE)): self.configure(self.tlb, *target)
    self.target = target
    return self.win.view(addr % TLB_SIZE, fmt=fmt)
  def read32(self, core: tuple[int, ...], addr: int) -> int: return self.at(core, addr, "I")[0]
  def write32(self, core: tuple[int, ...], addr: int, val: int): self.at(core, addr, "I")[0] = val

  @cached_property
  def telemetry_table(self) -> dict[int, int]:
    table, data = self.read32(ARC, TELEMETRY_PTR), self.read32(ARC, TELEMETRY_DATA)
    if table in (0, 0xffffffff) or data in (0, 0xffffffff) or (self.read32(ARC, table) >> 16) & 0xff > 1: raise OSError("bad ARC telemetry table")
    if not 0 < (count := self.read32(ARC, table + 4)) <= 256: raise OSError(f"invalid ARC telemetry count {count}")
    return {(e := self.read32(ARC, table + 8 + 4 * i)) & 0xffff: data + 4 * (e >> 16) for i in range(count)}

  def telemetry(self, tag: int) -> int:
    if tag not in self.telemetry_table: raise RuntimeError(f"ARC has no telemetry tag {tag}")
    return self.read32(ARC, self.telemetry_table[tag])

  def _wait_for(self, core: tuple[int, int], addr: int): until(f"{self.name} core {core} boot", lambda: self.read32(core, addr) == 1, 5.0)

  def _slew_pll4(self, target_mhz: int):
    fb_tgt, pd_tgt = X280_PLL_SOLUTIONS[target_mhz]
    c1, c5 = self.read32(ARC, PLL4_CNTL1), self.read32(ARC, PLL4_CNTL5)
    low16, fb, pd = c1 & 0xFFFF, (c1 >> 16) & 0xFFFF, [(c5 >> (8 * i)) & 0xFF for i in range(4)]
    def step_pd(up: bool):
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
        self.at(ct, X280_RNMI_VEC_HI)[:64] = struct.pack("<8Q", *([X280_SCRATCH_PA] * 8))
      self.at(ct, X280_RESET_VEC_HI)[:32] = struct.pack("<4Q", *([base] * 4))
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
    if cold_mask: self._slew_pll4(1750)
    stats[6] = (self.telemetry(TAG_L2CPUCLK0) * 1000) if has_clk else 1750000

  def _boot_workers(self):
    from tinybh.autogen.rv32 import jal as _jal
    low = bytearray(abi.WORKER_BASE)
    struct.pack_into("<I", low, 0, _jal(0, abi.WORKER_BASE))
    struct.pack_into("<I", low, abi.DRAM_BANKS_ADDR, self.grid.banks)
    blob = bytes(low) + abi.load_fw("worker.bin")
    w = self.at(self.all_tiles, 0)
    w.mv[:4], w.mv[abi.NCRISC_GO:len(blob)] = blob[:4], blob[abi.NCRISC_GO:]
    self.write32(self.all_tiles, SOFT_RESET, RESET_ALL & ~RESET_BRISC)
    for c in self.workers: self._wait_for(c, abi.WORK_READY)

  def trained_eth(self) -> dict[int, tuple[tuple[int, ...], tuple[int, ...]]]:
    live = (self.telemetry(TAG_ETH_LIVE_STATUS) >> 16) & self.eth_enabled
    return {ch: (tuple(self.at(c, BOOT_RESULTS + 0x3c0, "I")[:4]), tuple(self.at(c, BOOT_RESULTS + 0x3e0, "I")[:4]))
            for ch, x in enumerate(abi.ETH_X) if (live & (1 << ch)) and (c := (x, 1))
            and self.read32(c, BOOT_RESULTS + 4) == 1 and self.read32(c, BOOT_RESULTS + 0x204) == 1}

  def start_eth(self, ch: int):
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

  def configure_exchange(self, channels: list[int] | tuple[int, ...]):
    self.exchange_peer = None
    if not (k := len(channels)): return
    nocs = [(1 << 30) | (1 << 6) | abi.ETH_X[ch] for ch in channels]
    if k == 1: self.write32(self.all_tiles, abi.LINK_NOC, nocs[0]); self.write32(self.all_tiles, abi.LINK_LINKS, 1)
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

  @property
  def l1_limits(self) -> tuple[int, ...]:
    if self._l1_limits is None:
      self._l1_limits = tuple(min((a for a, _, m in self.l1_allocs.values() if (m >> i) & 1), default=abi.L1_END)
                              for i in range(len(self.workers)))
    return self._l1_limits

  def _release_arena(self, va: int, sz: int):
    with contextlib.suppress(OSError): self.unpin(va, sz)
    if not sys.is_finalizing():
      with contextlib.suppress(OSError): FileIOInterface.munmap(va, sz)

  def _free_mem(self, m: Mem):
    if self.tl[0] != self.tl[1]: self.sync()
    if m.space == "l1": del self.l1_allocs[id(m)]; self._l1_limits = None
    elif m._heap is not None:
      m._heap.free(m.addr)
      if m._heap in self.host_arenas and not m._heap.used: self._release_arena(*self.host_arenas.pop(m._heap)[:2])

  def check_l1(self, ends, name: str = ""):
    if not 0 < len(ends) <= len(self.workers): raise ValueError(f"{name}: invalid active worker count")
    if (bad := next((i for i, (e, l) in enumerate(zip(ends, self.l1_limits)) if e > l), None)) is not None:
      raise abi.L1Overflow(f"{self.name}: {name} reserves through {ends[bad]:#x} on core {bad}, persistent L1 starts at {self.l1_limits[bad]:#x}")

  def alloc_dram(self, nbytes: int) -> Mem:
    return Mem(self, self.dram_heap.alloc(nbytes), nbytes, "dram", None, self.dram_heap)

  def alloc_l1(self, nbytes: int, cores: int | None = None) -> Mem:
    mask = ((1 << len(self.workers)) - 1) if cores is None else cores
    if not 0 < mask < (1 << len(self.workers)): raise ValueError("invalid L1 worker mask")
    size, addr = round_up(max(64, nbytes), 64), abi.L1_END - round_up(max(64, nbytes), 64)
    for lo, hi, used in sorted(self.l1_allocs.values(), reverse=True):
      if mask & used and addr < hi and lo < addr + size: addr = lo - size
    if addr < abi.DATA_BASE: raise abi.L1Overflow(f"cannot allocate {nbytes} bytes of persistent L1")
    m = Mem(self, addr, nbytes, "l1")
    self.l1_allocs[id(m)], self._l1_limits = (addr, addr + size, mask), None
    return m

  def alloc_host(self, nbytes: int) -> Mem:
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

  def copy_host(self, cin: bool, addr: int, raw: Any, nbytes: int | None = None):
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

  def submit(self, addr: int, cmd: memoryview) -> int:
    seq = (int(self.tl[1]) + 1) & 0xffffffff
    inline = (nbytes := cmd.nbytes) <= abi.INLINE_BYTES
    depth = abi.INLINE_SLOTS if inline else abi.RING_DEPTH
    until("ring slot", lambda: (seq - self._ptrs[1]) & 0xffffffff <= depth, self.timeout_s, on_timeout=self.on_hang)
    if inline:
      off = (seq % abi.INLINE_SLOTS) * abi.INLINE_BYTES
      self._inline[off // 8:(off + nbytes) // 8] = cmd.cast("Q")
      addr = (1 << 63) | (abi.X280_INLINE_OFF + off)
    at = (seq % abi.RING_DEPTH) * abi.RING_ENTRY
    self._ring[at], self._ring[at + 1], self._ring[at + 2] = addr & 0xffffffff, addr >> 32, nbytes
    self._ptrs[0] = self.tl[1] = seq
    return seq

  def wait_signal(self, mv, value: int, idx: int = 0):
    until("signal", lambda: ((int(mv[idx]) - value) & 0xffffffff) < 0x80000000, self.timeout_s, on_timeout=self.on_hang)
  def sync(self) -> None: self.wait_signal(self.tl, int(self.tl[1]), 0)

  def on_hang(self):
    msg = f"{self.name} hang detected (timeout {self.timeout_s * 1000:.0f} ms)"
    try:
      from tinybh.tools.oob import hang_report
      msg += f"\n{self.name}: {hang_report(self)}"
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

class NullCard(Card):
  """No-hardware Blackhole device (`NULL=1`): real DRAM/L1 heaps, Queue compilation, DEBUG, VIZ, precision, sim, and verify."""
  def __init__(self, index: int = 0, grid: Grid | None = None):
    self.index, self.name, self.grid = index, f"NULL:{index}" if index else "NULL", grid or P150
    self._next_host, self._x280_win = 0x10000, None
    self._init_heaps()
    self.stage = self.alloc_host(16)
  def alloc_host(self, nbytes: int) -> Mem:
    addr, self._next_host = self._next_host, self._next_host + round_up(max(64, nbytes), 64)
    return Mem(self, addr, nbytes, "host", MMIOInterface(bytearray(nbytes), nbytes))
  def pin(self, va: int, size: int) -> int: return va
  def unpin(self, va: int, size: int): pass
  def submit(self, addr: int, cmd: memoryview) -> int:
    self.tl[1] = (self.tl[1] + 1) & 0xffffffff
    return self.tl[1]
  def wait_signal(self, mv, val: int, idx: int = 0): pass
  def sync(self) -> None: self.tl[0] = self.tl[1]
  def copy_host(self, cin: bool, addr: int, raw: Any, nbytes: int | None = None):
    if not cin: raise RuntimeError("no copyout on NULL")
  def trained_eth(self) -> dict: return {}
  def close(self) -> None: self._closed = True

class SharedRing:
  """Pinned host-memory ring buffer used for PCIe peer transfers between two cards."""
  def __init__(self, cards: tuple[Card, ...], slots: int = 4, slot_bytes: int = 1 << 20):
    self.cards, self.slots, self.slot_bytes, self.bus = cards, slots, slot_bytes, {}
    self.nbytes = round_up(4096 + slots * slot_bytes, mmap.PAGESIZE)
    self.va = FileIOInterface.anon_mmap(0, self.nbytes, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, 0)
    self.ctl = MMIOInterface(self.va, 32, fmt="I").mv
    try:
      for c in cards: self.bus[c] = c.pin(self.va, self.nbytes)
    except BaseException: self.close(); raise
    self.reset()
  def reset(self):
    if self.va is None: raise ValueError("PCIe ring is closed")
    self.ctl[0] = self.ctl[4] = 0
  def close(self):
    if self.va is None: return
    for c in list(self.bus):
      with contextlib.suppress(OSError): c.unpin(self.va, self.nbytes)
    self.bus.clear()
    FileIOInterface.munmap(self.va, self.nbytes)
    self.va = None

class Cluster:
  """Multi-card Blackhole cluster managing cards, trained Ethernet links, and PCIe shared rings."""
  def __init__(self, cards: int | list[Card | int] | tuple[Card | int, ...] | None = None, *, eth: bool = True):
    src = range(1 if NULL else len(visible_cards())) if cards is None else (range(cards) if isinstance(cards, int) else cards)
    self.cards = [get_card(c) for c in src]
    self.links: dict[tuple[Card, Card], list[tuple[int, int]]] = collections.defaultdict(list)
    self.rings: dict[tuple[Card, Card], SharedRing] = {}
    if eth and len(self.cards) > 1: self._discover_eth()
  def __len__(self) -> int: return len(self.cards)
  def __getitem__(self, i: int) -> Card: return self.cards[i]
  def __iter__(self): return iter(self.cards)

  def _discover_eth(self):
    info = {c: c.trained_eth() for c in self.cards}
    for i, a in enumerate(self.cards):
      for b in self.cards[i + 1:]:
        for ch_a, (loc_a, rem_a) in info[a].items():
          for ch_b, (loc_b, rem_b) in info[b].items():
            if rem_a == loc_b and rem_b == loc_a:
              a.start_eth(ch_a); b.start_eth(ch_b)
              self.links[a, b].append((ch_a, ch_b)); self.links[b, a].append((ch_b, ch_a))
    for (a, b), ls in self.links.items():
      if a.exchange_peer is None and ls: a.configure_exchange([ch for ch, _ in ls]); a.exchange_peer = b

  def transport(self, src: Card, dst: Card, *, via: str | None = None) -> tuple[str, object]:
    if via not in (None, "eth", "pcie"): raise ValueError(f"unknown transport {via!r}")
    if via == "eth" or (via is None and self.links.get((src, dst))):
      if not (ls := self.links.get((src, dst))): raise ValueError(f"no Ethernet link between {src.name} and {dst.name}")
      return ("eth", ls)
    if (key := (src, dst)) not in self.rings: self.rings[key] = SharedRing(key)
    return ("pcie", self.rings[key])

  def close(self) -> None:
    if self.rings:
      for c in self.cards:
        if not c._closed: c.sync()
    for r in list(self.rings.values()): r.close()
    self.rings.clear()

_cards: dict[int, Card] = {}
_null_cards: dict[int, NullCard] = {}
_clusters: dict[bool, Cluster] = {}

def get_card(idx: int | Card = 0) -> Card:
  if not isinstance(idx, int): return idx
  pool: dict[int, Any] = _null_cards if NULL else _cards
  if idx not in pool: pool[idx] = (NullCard if NULL else Card)(idx)
  return pool[idx]

def ensure_cluster(cards: tuple[Card, ...] | list[Card]) -> Cluster:
  cs = list(cards)
  if len(cs) < 2: raise ValueError("expected at least two cards")
  null = isinstance(cs[0], NullCard)
  if (cl := _clusters.get(null)) and all(c in cl.cards for c in cs): return cl
  _clusters[null] = Cluster(list(dict.fromkeys([*(cl.cards if cl else ()), *cs])), eth=not null)
  return _clusters[null]

def get_cluster() -> Cluster:
  null = bool(NULL)
  if null not in _clusters: _clusters[null] = Cluster()
  return _clusters[null]

def _cleanup():
  for obj in (*_clusters.values(), *_cards.values()):
    with contextlib.suppress(Exception): obj.close()
  _clusters.clear(); _cards.clear()

atexit.register(_cleanup)
