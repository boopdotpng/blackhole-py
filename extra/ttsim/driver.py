"""Tenstorrent `libttsim.so` backend for tinybh (lives in `extra/ttsim`, activated via `TTSIM=/path/to/libttsim.so`).

Bypasses CP/DMA firmware and PCIe host DMA by writing DRAM and worker L1 directly through `libttsim.so`'s
BAR0 (2 MiB) and BAR4 (4 GiB) TLB windows, and executing the compiler's exact emitted RV32 + Tensix bytes
via the minimal barebones worker stub in `extra/ttsim/fw/sim_worker.bin`.
"""
from __future__ import annotations
import atexit, collections, ctypes, os, struct, subprocess, sys, time
from pathlib import Path
from tinybh.autogen.rv32 import jal as _jal
from tinybh.helpers import round_up, to_mv
from tinybh.runtime import abi
from tinybh.runtime.card import (
  Card, RESET_ALL, RESET_BRISC, SOFT_RESET, TAG_ENABLED_ETH, TAG_GDDR_BANKS, TAG_TENSIX_COLS, TLB_SIZE, TT_TIMEOUT_MS,
)
from tinybh.runtime.grid import DRAM_BANK_SIZE, Grid
from tinybh.runtime.sys import Allocator, FileIOInterface, SysfsCardInfo

# Handshake addresses shared with extra/ttsim/fw/sim_worker.cpp
SIM_DONE, SIM_GO, SIM_READY = 0x180, 0x194, 0x198
PROG_SLOT0, DISPATCH_SLOT0 = 0x6000, 0x4A00

# BAR0 TLB config register base and BAR4 DRAM channel coordinates (Blackhole).
_BAR0_TLB_CFG = 0x1FC00000
_DRAM_COORDS = ((0, 0), (0, 2), (0, 4), (0, 5), (9, 0), (9, 2), (9, 4), (9, 5))
_FW_DIR = Path(__file__).resolve().parent / "fw"
_FW_BIN = _FW_DIR / "build" / "sim_worker.bin"

_DMA_RD_CB = ctypes.CFUNCTYPE(None, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint32)
_DMA_WR_CB = ctypes.CFUNCTYPE(None, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint32)


def _resolve_so_path(spec: str | None = None) -> Path:
  val = (os.getenv("TTSIM", "") if spec is None else spec).strip()
  if not val: raise ValueError("set TTSIM=/path/to/libttsim.so")
  p = Path(val).expanduser().resolve()
  if not p.is_file(): raise FileNotFoundError(f"TTSIM library not found: {p}")
  return p


def _load_sim_fw() -> bytes:
  if not _FW_BIN.is_file():
    subprocess.run(["make", "-C", str(_FW_DIR)], check=True)
  return _FW_BIN.read_bytes()


class _TTSimLib:
  """Process-wide singleton wrapper around `libttsim.so`."""
  def __init__(self, path: Path):
    self.path = path
    self.dll = ctypes.CDLL(str(path))
    self._init = self.dll.libttsim_init
    self._init.argtypes, self._init.restype = [], None
    self._exit = self.dll.libttsim_exit
    self._exit.argtypes, self._exit.restype = [], None
    self._set_dma = self.dll.libttsim_set_pci_dma_mem_callbacks
    self._set_dma.argtypes, self._set_dma.restype = [_DMA_RD_CB, _DMA_WR_CB], None
    self._cfg_rd = self.dll.libttsim_pci_config_rd32
    self._cfg_rd.argtypes, self._cfg_rd.restype = [ctypes.c_uint32, ctypes.c_uint32], ctypes.c_uint32
    self._cfg_wr = self.dll.libttsim_pci_config_wr32
    self._cfg_wr.argtypes, self._cfg_wr.restype = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32], None
    self._mem_rd = self.dll.libttsim_pci_mem_rd_bytes
    self._mem_rd.argtypes, self._mem_rd.restype = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint32], None
    self._mem_wr = self.dll.libttsim_pci_mem_wr_bytes
    self._mem_wr.argtypes, self._mem_wr.restype = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint32], None
    self._clock = self.dll.libttsim_clock
    self._clock.argtypes, self._clock.restype = [ctypes.c_uint32], None

    # Keep callback refs alive for the lifetime of the process.
    self._rd_cb = _DMA_RD_CB(lambda paddr, dst, sz: ctypes.memmove(dst, paddr, sz))
    self._wr_cb = _DMA_WR_CB(lambda paddr, src, sz: ctypes.memmove(paddr, src, sz))
    self._set_dma(self._rd_cb, self._wr_cb)
    self._init()
    self._closed = False
    self.clocks = 0
    atexit.register(self.close)

    # Enumerate host-visible Blackhole PCIe endpoints (vendor 0x1E52, device 0xB140).
    self.devices: list[tuple[int, int, int]] = []  # (bdf, bar0_base, bar4_base)
    for bus in range(256):
      for dev in range(32):
        bdf = (bus << 8) | (dev << 3)
        vid_did = self._cfg_rd(bdf, 0)
        if vid_did == 0xFFFFFFFF: continue
        if vid_did != (0x1E52 | (0xB140 << 16)):
          raise RuntimeError(f"unsupported ttsim PCI ID {vid_did:#x} (expected Blackhole 0xB1401E52)")
        b0 = (self._cfg_rd(bdf, 0x10) & ~0xF) | (self._cfg_rd(bdf, 0x14) << 32)
        b4 = (self._cfg_rd(bdf, 0x20) & ~0xF) | (self._cfg_rd(bdf, 0x24) << 32)
        self.devices.append((bdf, b0, b4))
    if not self.devices: raise RuntimeError(f"no Blackhole PCIe endpoints exposed by {path}")

  def rd(self, paddr: int, nbytes: int) -> bytes:
    buf = ctypes.create_string_buffer(nbytes)
    self._mem_rd(paddr, buf, nbytes)
    return buf.raw

  def wr(self, paddr: int, data: bytes | bytearray | memoryview):
    if isinstance(data, bytes):
      self._mem_wr(paddr, data, len(data))
      return
    mv = memoryview(data).cast("B")
    if not mv.c_contiguous: mv = memoryview(mv.tobytes())
    arr = (ctypes.c_uint8 * mv.nbytes).from_buffer(mv) if not mv.readonly else (ctypes.c_uint8 * mv.nbytes).from_buffer_copy(mv)
    self._mem_wr(paddr, arr, mv.nbytes)

  def rd32(self, paddr: int) -> int:
    v = ctypes.c_uint32()
    self._mem_rd(paddr, ctypes.byref(v), 4)
    return v.value

  def wr32(self, paddr: int, val: int):
    v = ctypes.c_uint32(val & 0xFFFFFFFF)
    self._mem_wr(paddr, ctypes.byref(v), 4)

  def clock(self, n: int):
    self._clock(n)
    self.clocks += n

  def close(self):
    if not self._closed:
      self._closed = True
      self._exit()


class _SimSliceView:
  """Minimal `.mv` slice proxy for `Card.at(core, addr).mv[:n]` reads/writes."""
  def __init__(self, card: SimCard, core: tuple[int, ...], addr: int, fmt: str = "B"):
    self.card, self.core, self.addr, self.fmt = card, core, addr, fmt
    self.isz = struct.calcsize("<" + fmt)

  def __getitem__(self, k):
    if isinstance(k, slice):
      start, stop = k.start or 0, k.stop
      if stop is None or k.step not in (None, 1): raise ValueError("SimMMIO slice requires explicit contiguous stop")
      raw = self.card._tile_rd(self.core, self.addr + start * self.isz, (stop - start) * self.isz)
      return raw if self.fmt == "B" else list(struct.unpack(f"<{stop - start}{self.fmt}", raw))
    raw = self.card._tile_rd(self.core, self.addr + k * self.isz, self.isz)
    return struct.unpack("<" + self.fmt, raw)[0]

  def __setitem__(self, k, v):
    if isinstance(k, slice):
      start = k.start or 0
      raw = bytes(v) if self.fmt == "B" else struct.pack(f"<{len(v)}{self.fmt}", *v)
      if k.stop is not None and len(raw) != (k.stop - start) * self.isz:
        raise ValueError(f"slice length mismatch ({len(raw)} vs {(k.stop - start) * self.isz})")
      self.card._tile_wr(self.core, self.addr + start * self.isz, raw)
      return
    self.card._tile_wr(self.core, self.addr + k * self.isz, struct.pack("<" + self.fmt, v))


class _SimMMIO:
  def __init__(self, card: SimCard, core: tuple[int, ...], addr: int, fmt: str = "B"):
    self.mv = _SimSliceView(card, core, addr, fmt)
  def __getitem__(self, k): return self.mv[k]
  def __setitem__(self, k, v): self.mv[k] = v
  def view(self, offset: int = 0, size: int | None = None, fmt: str | None = None) -> _SimMMIO:
    return _SimMMIO(self.mv.card, self.mv.core, self.mv.addr + offset, fmt or self.mv.fmt)


class _SimQueue:
  """Command queue stub capturing submitted host command buffers for Python-side packet execution."""
  def __init__(self, card: SimCard, kind: str):
    self.card, self.kind = card, kind
    self.pending: collections.deque[tuple[int, int, int]] = collections.deque()  # (addr, off, end)
    self.tl = self.sync = 0

  def submit(self, cmd_addr: int, nbytes: int):
    self.pending.append((cmd_addr, 0, nbytes))


def _before(a: int, b: int) -> bool:
  return ((a - b) & 0xFFFFFFFF) >= 0x80000000


class SimCard(Card):
  """`Card` backed by `libttsim.so` (direct BAR0/BAR4 TLB access + barebones worker firmware)."""
  def __init__(self, index: int = 0, *, timeout_ms: float = TT_TIMEOUT_MS):
    lib = _get_lib()
    if not 0 <= index < len(lib.devices):
      raise RuntimeError(f"ttsim card {index} does not exist ({len(lib.devices)} available)")
    self._lib = lib
    self._bdf, self._bar0, self._bar4 = lib.devices[index]
    self.index, self.name, self.timeout_s, self.node = index, f"TT:{index}" if index else "TT", timeout_ms / 1000.0, index
    self.card, self.asic_id, self.bdf = "p100", 1 + index, f"ttsim:{self._bdf:04x}"
    self._tlb_target: tuple[tuple[int, ...], int] | None = None
    self._loaded_pid: dict[tuple[int, int], int] = {}

    # Configure BAR4 4 GiB TLBs (indices 202..209) once for direct host access to all 8 DRAM channels.
    for bank, (dx, dy) in enumerate(_DRAM_COORDS):
      base = self._bar0 + _BAR0_TLB_CFG + 12 * (202 + bank)
      lib.wr32(base + 0, 0)
      lib.wr32(base + 4, (dy << 6) | dx)
      lib.wr32(base + 8, 0)

    self.eth_enabled = self.telemetry(TAG_ENABLED_ETH) & 0x3FFF
    self.grid = Grid.from_telemetry(self.telemetry(TAG_TENSIX_COLS), self.telemetry(TAG_GDDR_BANKS), self.eth_enabled, sku=self.card)
    self.workers, self.cp, self.dma = list(self.grid.worker_coords()), self.grid.cp_coord, self.grid.dma_coord
    self.all_tiles, self.rects = self.grid.all_tiles_rect(), list(self.grid.worker_rects())
    self.bcast, self.exchange_peer, self.eriscs = [], None, {}
    self._boot()

    self.dram_heap = Allocator(self.grid.banks * DRAM_BANK_SIZE, base=abi.DRAM_BASE, block_size=self.grid.banks * abi.DRAM_PAGE)
    self.l1_allocs, self._l1_limits, self.host_arenas, self.deferred = {}, None, {}, collections.deque()
    self.compute, self.copy_q = _SimQueue(self, "compute"), _SimQueue(self, "copy")
    self.timeline = self.alloc_host(16)
    self.tl = self.timeline.host.view(0, 16, fmt="I").mv
    self.tl[0] = self.tl[1] = 0
    self.cp_sync = self.dma_sync = 0
    self.stage, self.stagectl, self._dma_cmd = self.alloc_host(abi.STAGE_SLOTS * abi.STAGE_CHUNK), self.alloc_host(32), self.alloc_host(4096)
    self.reset_stage()
    self._closed = False
    atexit.register(self.close)

  # ---- BAR0 / BAR4 TLB I/O ----

  def _cfg_tlb0(self, core: tuple[int, ...], page_base: int):
    target = (core, page_base)
    if self._tlb_target == target: return
    addr_bits = page_base >> 21
    cfg0 = addr_bits & 0xFFFFFFFF
    if len(core) == 2:
      x, y = core
      cfg1 = ((addr_bits >> 32) & 0x7FF) | (((y << 6) | x) << 11)
      cfg2 = 0
    else:
      x0, y0, x1, y1 = core
      cfg1 = ((addr_bits >> 32) & 0x7FF) | (((y1 << 6) | x1) << 11) | ((x0 & 0x3F) << 23) | ((y0 & 7) << 29)
      cfg2 = ((y0 >> 3) & 7) | (1 << 5)
    base = self._bar0 + _BAR0_TLB_CFG
    self._lib.wr32(base + 0, cfg0)
    self._lib.wr32(base + 4, cfg1)
    self._lib.wr32(base + 8, cfg2)
    self._tlb_target = target

  def _tile_rd(self, core: tuple[int, ...], addr: int, nbytes: int) -> bytes:
    if not nbytes: return b""
    out = bytearray()
    while nbytes > 0:
      page = addr & -TLB_SIZE
      off = addr - page
      take = min(nbytes, TLB_SIZE - off)
      self._cfg_tlb0(core, page)
      out += self._lib.rd(self._bar0 + off, take)
      addr += take
      nbytes -= take
    return bytes(out)

  def _tile_wr(self, core: tuple[int, ...], addr: int, data: bytes | bytearray | memoryview):
    mv = memoryview(data).cast("B")
    pos, n = 0, mv.nbytes
    while pos < n:
      cur = addr + pos
      page = cur & -TLB_SIZE
      off = cur - page
      take = min(n - pos, TLB_SIZE - off)
      self._cfg_tlb0(core, page)
      self._lib.wr(self._bar0 + off, mv[pos:pos + take])
      pos += take

  def at(self, core: tuple[int, ...], addr: int, fmt: str = "B") -> _SimMMIO:
    return _SimMMIO(self, core, addr, fmt)

  def read32(self, core: tuple[int, ...], addr: int) -> int:
    page = addr & -TLB_SIZE
    self._cfg_tlb0(core, page)
    return self._lib.rd32(self._bar0 + (addr - page))

  def write32(self, core: tuple[int, ...], addr: int, val: int):
    if addr == SOFT_RESET: val &= RESET_ALL  # ttsim rejects RESET_HOLD bits outside 0x47800
    page = addr & -TLB_SIZE
    self._cfg_tlb0(core, page)
    self._lib.wr32(self._bar0 + (addr - page), val)

  def _dram_io(self, write: bool, addr: int, mv: memoryview):
    nb = mv.nbytes
    banks, pos = self.grid.banks, 0
    while pos < nb:
      cur = addr + pos
      lo, hi = cur & 0xFFFFFFFF, (cur >> 32) & 0xFF
      page, within = (lo >> 12) | (hi << 20), lo & 4095
      take = min(nb - pos, 4096 - within)
      if banks == 8:
        bank = (page ^ (page >> 5) ^ (page >> 9)) & 7
        off = ((page >> 3) << 12) + within
      else:
        q, r = divmod(page, 7)
        bank = (r + (q & 3)) % 7
        off = (q << 12) + within
      paddr = self._bar4 + (bank << 32) + off
      if write: self._lib.wr(paddr, mv[pos:pos + take])
      else: mv[pos:pos + take] = self._lib.rd(paddr, take)
      pos += take

  # ---- Boot & Host Memory ----

  def _boot(self):
    fw = _load_sim_fw()
    low = bytearray(abi.WORKER_BASE)
    struct.pack_into("<I", low, 0, _jal(0, abi.WORKER_BASE))
    struct.pack_into("<I", low, abi.DRAM_BANKS_ADDR, self.grid.banks)
    blob = bytes(low) + fw
    for r in self.rects:
      self.write32(r, SOFT_RESET, RESET_ALL)
      self._tile_wr(r, 0, blob[:4])
      self._tile_wr(r, abi.DRAM_BANKS_ADDR, blob[abi.DRAM_BANKS_ADDR:])

  def pin(self, va: int, size: int) -> int: return va
  def unpin(self, va: int, size: int): pass
  def set_power(self, on: bool): pass
  def trained_eth(self): return {}
  def stop_eth(self): pass

  def copy_host(self, cin: bool, addr: int, raw: bytes | bytearray | memoryview, nbytes: int | None = None):
    mv = memoryview(raw).cast("B")
    if nbytes is not None: mv = mv[:nbytes]
    self.sync()
    if not mv.nbytes: return
    if addr >> 63:
      self._dram_io(cin, addr, mv)
    elif (addr >> 62) & 1:
      coord = (addr >> 32) & 0xFFF
      core, l1_addr = (coord & 63, coord >> 6), addr & 0xFFFFFFFF
      if cin: self._tile_wr(core, l1_addr, mv)
      else: mv[:] = self._tile_rd(core, l1_addr, mv.nbytes)
    else:
      hmv = to_mv(addr, mv.nbytes)
      if cin: hmv[:] = mv
      else: mv[:] = hmv

  # ---- Packet Execution & Kernel Dispatch ----

  def _mem_read(self, addr: int, nbytes: int) -> bytearray:
    buf = bytearray(nbytes)
    mv = memoryview(buf)
    if addr >> 63: self._dram_io(False, addr, mv)
    elif (addr >> 62) & 1:
      coord = (addr >> 32) & 0xFFF
      mv[:] = self._tile_rd((coord & 63, coord >> 6), addr & 0xFFFFFFFF, nbytes)
    else: mv[:] = to_mv(addr, nbytes)
    return buf

  def _mem_write(self, addr: int, data: bytes | bytearray | memoryview):
    mv = memoryview(data).cast("B")
    if addr >> 63: self._dram_io(True, addr, mv)
    elif (addr >> 62) & 1:
      coord = (addr >> 32) & 0xFFF
      self._tile_wr((coord & 63, coord >> 6), addr & 0xFFFFFFFF, mv)
    else: to_mv(addr, mv.nbytes)[:] = mv

  def _exec_kernel(self, prog_addr: int, prog_bytes: int, prog_id: int, args: bytes):
    prog = bytes(to_mv(prog_addr, prog_bytes))
    e0, e1, e2, e3, e4, ctrl, cores, flags, _, _ = struct.unpack_from("<10I", prog, 0)
    active = cores if (cores and cores < len(self.workers)) else len(self.workers)
    pcs = tuple(PROG_SLOT0 + e for e in (e0, e1, e2, e3, e4))
    ctrl = min(ctrl, abi.CTRL_MAX)
    slot = struct.pack("<16I", *pcs, ctrl, flags & (abi.PROG_DMA_ONLY | abi.PROG_READ_PORTS), 0, active, 0, 0, 0, 0, 0, 0, 0) + args
    zero_ctrl = bytes(ctrl)
    zero_sim = bytes(48)

    running = self.workers[:active]
    for core in running:
      self.write32(core, SOFT_RESET, RESET_ALL)
      if self._loaded_pid.get(core) != prog_id:
        self._tile_wr(core, PROG_SLOT0, prog)
        self._loaded_pid[core] = prog_id
      self._tile_wr(core, DISPATCH_SLOT0, slot)
      if ctrl: self._tile_wr(core, abi.KERNEL_CTRL, zero_ctrl)
      self._tile_wr(core, SIM_DONE, zero_sim)
    for core in running:
      self.write32(core, SOFT_RESET, RESET_ALL & ~RESET_BRISC)

    unfinished = list(running)
    end = time.perf_counter() + self.timeout_s
    step = 2048
    while unfinished:
      self._lib.clock(step)
      if step < 16384: step = min(16384, step * 2)
      still = []
      for core in unfinished:
        done = struct.unpack("<5I", self._tile_rd(core, SIM_DONE, 20))
        if all(done): self.write32(core, SOFT_RESET, RESET_ALL)
        else: still.append(core)
      unfinished = still
      if unfinished and time.perf_counter() > end:
        st = ", ".join(f"{c}:done={struct.unpack('<5I', self._tile_rd(c, SIM_DONE, 20))}" for c in unfinished[:4])
        raise RuntimeError(f"{self.name} ttsim kernel timeout after {self._lib.clocks} clocks ({len(unfinished)} cores left: {st})")

  def _step_queue(self, q: _SimQueue) -> bool:
    """Execute packets from `q` until empty or blocked on a WAIT. Returns True if any progress was made."""
    progressed = False
    while q.pending:
      base, off, end = q.pending[0]
      if off >= end:
        q.pending.popleft()
        continue
      hdr = bytes(to_mv(base + off, abi.PKT_SIZE))
      op = struct.unpack_from("<I", hdr, 0)[0]
      if op == abi.PKT_EXEC:
        _, arg_bytes, prog_addr, prog_bytes, _, prog_id, _ = struct.unpack_from("<IIQIIQQ", bytes(to_mv(base + off, 40)), 0)
        sz = round_up(40 + arg_bytes, abi.PKT_SIZE)
        args = bytes(to_mv(base + off + 40, arg_bytes))
        self._exec_kernel(prog_addr, prog_bytes, prog_id, args)
      elif op == abi.PKT_COPY:
        _, _, dst, src, nbytes = struct.unpack_from("<IIQQI", hdr, 0)
        sz = abi.PKT_SIZE
        if nbytes: self._mem_write(dst, self._mem_read(src, nbytes))
      elif op == abi.PKT_WAIT:
        _, flags, addr_lo, addr_hi, val = struct.unpack_from("<IIIII", hdr, 0)
        sz = abi.PKT_SIZE
        if flags & abi.SYNC_LOCAL:
          cur = q.tl if addr_lo == abi.QUEUE_TL else q.sync
        else:
          addr = addr_lo | (addr_hi << 32)
          cur = struct.unpack("<I", bytes(to_mv(addr, 4)))[0]
        if _before(cur, val): return progressed
      elif op == abi.PKT_SIGNAL:
        _, flags, addr_lo, addr_hi, val = struct.unpack_from("<IIIII", hdr, 0)
        sz = abi.PKT_SIZE
        if flags & abi.SYNC_LOCAL:
          if addr_lo == abi.QUEUE_TL: q.tl = val
          elif addr_lo == abi.QUEUE_SYNC: q.sync = val
        elif (addr_hi >> 30) == 1:
          other = self.copy_q if q is self.compute else self.compute
          if addr_lo == abi.QUEUE_TL: other.tl = val
          elif addr_lo == abi.QUEUE_SYNC: other.sync = val
        else:
          addr = addr_lo | (addr_hi << 32)
          to_mv(addr, 4)[:] = struct.pack("<I", val)
      elif op == abi.PKT_TIMESTAMP:
        _, _, addr, _ = struct.unpack_from("<IIQI", hdr, 0)
        sz = abi.PKT_SIZE
        to_mv(addr, 8)[:] = struct.pack("<Q", self._lib.clocks)
      elif op == abi.PKT_LINK:
        raise NotImplementedError("PKT_LINK (Ethernet) is not yet wired in extra/ttsim; use via='pcie'")
      else:
        raise RuntimeError(f"unknown queue packet opcode {op}")
      q.pending[0] = (base, off + sz, end)
      progressed = True
    return progressed

  def _drain_queues(self):
    while self._step_queue(self.compute) or self._step_queue(self.copy_q):
      pass

  def wait_signal(self, mv, value: int, idx: int = 0):
    self._drain_queues()
    if ((int(mv[idx]) - value) & 0xFFFFFFFF) >= 0x80000000:
      raise RuntimeError(f"{self.name}: ttsim signal stalled waiting for {value} (got {int(mv[idx])})")

  def sync(self):
    self._drain_queues()
    self.wait_signal(self.tl, int(self.tl[1]), 0)

  def close(self):
    if self._closed: return
    self._closed = True
    atexit.unregister(self.close)
    for va, sz, _, _ in list(self.host_arenas.values()):
      if not sys.is_finalizing():
        FileIOInterface.munmap(va, sz)
    self.host_arenas.clear()


_lib: _TTSimLib | None = None
_installed = False


def _get_lib(path: str | None = None) -> _TTSimLib:
  global _lib
  if _lib is None: _lib = _TTSimLib(_resolve_so_path(path))
  return _lib


def install(path: str | None = None):
  """Patch `tinybh.runtime` and disable `SFPLOADMACRO` so all device execution runs on `libttsim.so`."""
  global _installed
  if _installed: return
  lib = _get_lib(path)

  from tinybh.compiler import sfpu as _sfpu
  from tinybh.runtime import card as _card, cluster as _cluster, grid as _grid, sys as _sys
  import tinybh.runtime as _rt

  def _sim_visible_cards() -> list[int]: return list(range(len(lib.devices)))
  def _sim_probe_sysfs(node: int) -> SysfsCardInfo:
    return SysfsCardInfo(node, "p100", 1 + node, f"ttsim:{node}", True)

  for mod in (_sys, _card, _cluster, _grid, _rt):
    if hasattr(mod, "visible_cards"): mod.visible_cards = _sim_visible_cards
    if hasattr(mod, "probe_sysfs"): mod.probe_sysfs = _sim_probe_sysfs

  _cluster.Card = SimCard
  _sfpu.sfpu_macro = lambda op, rows: None  # SFPLOADMACRO is explicitly out of scope in ttsim
  _installed = True
