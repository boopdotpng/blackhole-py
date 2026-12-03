"""Pallas/NKI-style traced Python DSL for writing Blackhole kernels without AST parsing."""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
import builtins, inspect, struct, time
from typing import TYPE_CHECKING, Any, Callable, Sequence, get_type_hints
from . import compiler, fw
from .compiler import ir
from .compiler.ir import (Axis, Broadcast, Cmp, DstBuf, DstMode, FpuOp, Kernel, L1Buf, Param, Rect, Reduce,
                          SFlag, SVal, Scalar, Space, SrcReg, VecBin, VecSrc, VecUnary, WaitMode)
from .dtype import DType, dtypes
from .helpers import debug
from .symbolic import BufVar, SymInt

if TYPE_CHECKING:
  from .device import Buffer, Device, Event
  from .pci import Core, CoreRect

_ACTIVE_KERNEL: ContextVar[Kernel | None] = ContextVar("tinybh_active_kernel", default=None)

def _k() -> Kernel:
  k = _ACTIVE_KERNEL.get()
  if k is None: raise RuntimeError("tinybh kernel ops must run inside trace() or dev.compile()")
  return k

# ---- Parameter annotations for traced kernel functions (real types for ty/mypy/pyright) ----

class _ParamSpec:
  __slots__ = ("space", "dtype")
  def __init__(self, space: Space, dtype: DType): self.space, self.dtype = space, dtype
  def __repr__(self) -> str: return f"{self.space.name}[{self.dtype}]"

class DRAM(Param):
  """Type annotation for a DRAM Buffer parameter in a traced kernel (`x: DRAM`)."""
  _space = Space.DRAM
  def __class_getitem__(cls, dtype: DType) -> _ParamSpec:
    if not isinstance(dtype, DType): raise TypeError(f"expected a DType (e.g. dtypes.bf16), got {dtype!r}")
    return _ParamSpec(Space.DRAM, dtype)

class Host(Param):
  """Type annotation for a pinned Host Buffer parameter in a traced kernel (`table: Host`)."""
  _space = Space.HOST
  def __class_getitem__(cls, dtype: DType) -> _ParamSpec:
    if not isinstance(dtype, DType): raise TypeError(f"expected a DType (e.g. dtypes.u32), got {dtype!r}")
    return _ParamSpec(Space.HOST, dtype)

class U32(SVal):
  """Type annotation for a 32-bit scalar kernel argument (`n: U32`)."""
  _space = Space.ARG

# ---- Core identity proxy ----

class _CoreProxy:
  @property
  def x(self) -> SVal: return _k().core_x
  @property
  def y(self) -> SVal: return _k().core_y
  @property
  def id(self) -> SVal: return _k().core_id
  @property
  def grid_x(self) -> SVal: return _k().grid_x
  @property
  def grid_y(self) -> SVal: return _k().grid_y
  @property
  def device(self) -> SVal: return _k().core_device
  @property
  def num_devices(self) -> SVal: return _k().core_num_devices

core = _CoreProxy()

# ---- Declarations & structured control flow ----

def l1(nbytes: int, *, depth: int = 1, grid: bool = False, at: int | None = None, name: str | None = None) -> L1Buf:
  return _k().l1(nbytes, depth=depth, grid=grid, at=at, name=name)

def dst(faces: int, *, base: int | None = None, dtype: DType = dtypes.fp32, name: str | None = None) -> DstBuf:
  return _k().dst(faces, base=base, fmt=dtype, name=name)

def zeros(faces: int, *, base: int | None = None, dtype: DType = dtypes.fp32, name: str | None = None) -> DstBuf:
  d = _k().dst(faces, base=base, fmt=dtype, name=name)
  _k().zero(d)
  return d

def sflag(count: int = 1, *, grid: bool = False, at: int | None = None, name: str | None = None) -> SFlag:
  return _k().sflag(count, grid=grid, at=at, name=name)

def loop(start: Scalar, end: Scalar, step: int = 1, name: str = ""):
  return _k().loop(start, end, step, name)

def if_(cond: SVal): return _k().if_(cond)
def else_(if_node: ir.If): return _k().else_(if_node)
def dst_scope(mode: DstMode = DstMode.DOUBLE): return _k().dst_scope(mode)

# ---- Scalar & DMA & Sync ----

def imm(val: int, name: str = "") -> SVal: return _k().imm(val, name)
def var(init: Scalar = 0, name: str = "") -> SVal: return _k().var(init, name)
def sld(buf: L1Buf, off: Scalar = 0, name: str = "") -> SVal: return _k().sld(buf, off, name, width=32)
def sld16(buf: L1Buf, off: Scalar = 0, name: str = "") -> SVal: return _k().sld(buf, off, name, width=16)
def sst(buf: L1Buf, off: Scalar, val: Scalar, *, role: ir.Role = "brisc"): return _k().sst(buf, off, val, width=32, role=role)
def sst16(buf: L1Buf, off: Scalar, val: Scalar, *, role: ir.Role = "brisc"): return _k().sst(buf, off, val, width=16, role=role)
def l1_copy(dst: L1Buf, dst_off: Scalar, src: L1Buf, src_off: Scalar, nbytes: int, *,
            stride: int = 0, count: int = 1, role: ir.Role = "brisc"):
  """Fast 4-wide pipelined L1->L1 word copy (supports `count` blocks of `nbytes` separated by `stride`)."""
  return _k().l1_copy(dst, dst_off, src, src_off, nbytes, stride=stride, count=count, role=role)
def l1_zero(dst: L1Buf, dst_off: Scalar, nbytes: int, *, stride: int = 0, count: int = 1, role: ir.Role = "brisc"):
  """Fast L1 word zero-fill (supports `count` blocks of `nbytes` separated by `stride`)."""
  return _k().l1_zero(dst, dst_off, nbytes, stride=stride, count=count, role=role)

def dma_batch(noc: int = 0):
  """Batch multiple independent dma_read()s asynchronously on one NoC TID and wait once on exit (auto-syncs non-grid CBs)."""
  return _k().dma_batch(noc=noc)

def alloc_tids(n: int, *, noc: int = 0) -> int:
  """Reserve `n` consecutive async DMA transaction IDs on `noc` (0: BRISC, 1: NCRISC)."""
  return _k().alloc_tids(n, noc=noc)

def dma_read(l1_buf: L1Buf, ext: Param, nbytes: Scalar, *, l1_off: Scalar = 0, ext_off: Scalar = 0, stride=None, noc: int = 0,
             tid: Scalar | None = None):
  """Read nbytes into L1. Synchronous by default; with tid (a NoC transaction id in 3..15, may be runtime) the read is
  only issued, and dma_wait(tid) waits for every read issued with that id (grid buffers only: sync is manual)."""
  return _k().dma_rd(l1_buf, ext, nbytes, l1_off=l1_off, ext_off=ext_off, stride=stride, noc=noc, tid=tid)

def dma_wait(tid: Scalar, *, noc: int = 0): return _k().dma_wait(tid, noc=noc)

def dma_write(ext: Param, l1_buf: L1Buf, nbytes: Scalar, *, ext_off: Scalar = 0, l1_off: Scalar = 0, stride=None, noc: int = 1):
  return _k().dma_wr(ext, l1_buf, nbytes, ext_off=ext_off, l1_off=l1_off, stride=stride, noc=noc)

def dma_mcast(l1_dst: L1Buf, l1_src: L1Buf, rect: Rect, nbytes: Scalar, flag: SFlag, val: Scalar, *, noc: int = 0,
              include_self: bool = True, off: Scalar = 0, idx: Scalar = 0, dst_off: Scalar | None = None,
              device: Scalar | None = None):
  return _k().dma_mcast(l1_dst, l1_src, rect, nbytes, flag, val, noc=noc, include_self=include_self, off=off, idx=idx,
                        dst_off=dst_off, device=device)

def dma_put(l1_dst: L1Buf, l1_src: L1Buf, remote: tuple[Scalar, Scalar], nbytes: Scalar,
            flag: SFlag | None = None, *, delta: Scalar = 1, off: Scalar = 0, dst_off: Scalar | None = None,
            idx: Scalar = 0, noc: int = 0, device: Scalar | None = None):
  """Acked unicast L1->L1 write to remote worker (x, y) (on this or another device), optionally followed by a remote
  atomic flag increment."""
  if device is not None:
    _k().dma_put(l1_dst, l1_src, remote, nbytes, noc=noc, off=off, dst_off=dst_off,
                 flag=flag, delta=delta, idx=idx, device=device)
  else:
    _k().dma_put(l1_dst, l1_src, remote, nbytes, noc=noc, off=off, dst_off=dst_off)
    if flag is not None:
      _k().sync_add(flag, delta, idx=idx, remote=remote, noc=noc)

def sync_set(flag: SFlag, val: Scalar, idx: Scalar = 0, *, role: ir.Role = "brisc"):
  return _k().sync_set(flag, val, idx, role=role)
def sync_add(flag: SFlag, delta: Scalar = 1, *, idx: Scalar = 0, remote=None, noc: int = 1,
             device: Scalar | None = None):
  """flag[idx] += delta locally (BRISC) or, with remote=(x, y) (and optional device=), as a NoC atomic on that worker."""
  return _k().sync_add(flag, delta, idx=idx, remote=remote, noc=noc, device=device)
def wait(flag: SFlag, val: Scalar, *, idx: Scalar = 0, mode: WaitMode = WaitMode.GE, role: ir.Role | None = None):
  """Spin until flag[idx] reaches val. Every role waits (ordering all later work) unless role names a single one."""
  return _k().wait(flag, val, idx=idx, mode=mode, role=role)

# ---- Structured work distribution, tile layout & compiler-managed async/mcast rings ----

@contextmanager
def for_units(total: Scalar, workers: int):
  """Distribute `total` work items cyclically across `workers` cores, yielding `(local_idx, global_unit)`."""
  units = (total + workers - 1 - core.id) // workers
  with loop(0, units) as j:
    yield j, core.id + j * workers

def tile_row_off(r: Scalar, dtype: DType = dtypes.bf16) -> Scalar:
  """Byte offset of face-0/face-2 row `r` (0..31) inside a standard 32x32 Blackhole tile (cols 16..31 at +face_bytes)."""
  if dtype is dtypes.bf16: return (r >> 4) * 1024 + (r & 15) * 32
  if dtype is dtypes.fp32: return (r >> 4) * 2048 + (r & 15) * 64
  raise ValueError(f"tile_row_off supports bf16/fp32, got {dtype}")

def tile_elem_off(r: Scalar, c: Scalar, dtype: DType = dtypes.bf16) -> Scalar:
  """Byte offset of element `(r, c)` inside a horizontal strip of 32x32 Blackhole tiles."""
  if dtype is dtypes.bf16: return (c >> 5) * 2048 + (r >> 4) * 1024 + ((c >> 4) & 1) * 512 + (r & 15) * 32 + (c & 15) * 2
  if dtype is dtypes.fp32: return (c >> 5) * 4096 + (r >> 4) * 2048 + ((c >> 4) & 1) * 1024 + (r & 15) * 64 + (c & 15) * 4
  raise ValueError(f"tile_elem_off supports bf16/fp32, got {dtype}")

class PrefetchRing:
  """Compiler-managed async DMA prefetch ring with automatic TID allocation and BRISC<->TRISC0 sync."""
  def __init__(self, slot_bytes: int, total: Scalar, issue: Callable[[Scalar, L1Buf, Scalar, Scalar], Any], *,
               depth: int = 4, noc: int = 0):
    if depth < 2: raise ValueError(f"prefetch_ring requires depth >= 2, got {depth}")
    self.slot_bytes, self.total, self.issue, self.depth, self.noc = slot_bytes, total, issue, depth, noc
    self.ahead = depth - 1
    self.role: ir.Role = "brisc" if noc == 0 else "ncrisc"
    self.tid_base = _k().alloc_tids(depth, noc=noc)
    self.buf = l1(depth * slot_bytes, grid=True)
    self.sf_in = sflag(grid=True)
    self.sf_done = sflag(grid=True)
    with loop(0, self.ahead) as i:
      with if_(i.lt(total)):
        issue(i, self.buf, i * slot_bytes, self.tid_base + i)

  @contextmanager
  def step(self, idx: Scalar):
    """Consume global step `idx` (0..total-1); yields byte offset in `self.buf` and pipelines prefetch of `idx + ahead`."""
    slot = idx % self.depth
    dma_wait(self.tid_base + slot, noc=self.noc)
    sync_set(self.sf_in, idx + 1, role=self.role)
    nxt = idx + self.ahead
    with if_(nxt.lt(self.total)):
      with if_(nxt.ge(self.depth)):
        wait(self.sf_done, nxt + 1 - self.depth, role=self.role)
      self.issue(nxt, self.buf, (nxt % self.depth) * self.slot_bytes, self.tid_base + nxt % self.depth)
    wait(self.sf_in, idx + 1, role="trisc0")
    try:
      yield slot * self.slot_bytes
    finally:
      sync_set(self.sf_done, idx + 1, role="trisc0")

def prefetch_ring(slot_bytes: int, total: Scalar, issue: Callable[[Scalar, L1Buf, Scalar, Scalar], Any], *,
                  depth: int = 4, noc: int = 0) -> PrefetchRing:
  return PrefetchRing(slot_bytes, total, issue, depth=depth, noc=noc)

class ColumnBcast:
  """Column-leader streamed DRAM->L1 broadcast with automatic TID allocation and guaranteed end-of-kernel drain.
  Supports irregular last column (e.g. 138 workers = 13x10 + 1x8) when `workers` is provided."""
  def __init__(self, buf: L1Buf, count: int, nbytes: int,
               read_chunk: Callable[[Scalar, L1Buf, Scalar, Scalar], Any], *,
               rows: int = 10, depth: int = 6, noc: int = 0, workers: int | None = None):
    if not buf.grid: raise ValueError("column_bcast requires a grid=True L1 buffer")
    if count < 1: raise ValueError(f"column_bcast requires count >= 1, got {count}")
    self.buf, self.count, self.nbytes = buf, count, nbytes
    self.sf = sflag(count, grid=True)
    xd = builtins.min(depth, count)
    tid_base = _k().alloc_tids(xd, noc=noc)
    last_rows = workers % rows if (workers is not None and workers % rows) else rows
    last_x = workers // rows if workers is not None else -1
    y_end: Scalar = (rows - 1) if last_rows == rows else ((rows - 1) - (rows - last_rows) * core.x.eq(last_x))
    with if_(core.y.eq(0)):
      col = Rect(core.x, 0, core.x, y_end)
      with loop(0, xd) as g:
        read_chunk(g, buf, g * nbytes, tid_base + g)
      with loop(0, count) as h:
        slot = h % xd
        dma_wait(tid_base + slot, noc=noc)
        dma_mcast(buf, buf, col, nbytes, self.sf, 1, noc=noc, off=h * nbytes, idx=h)
        nxt = h + xd
        with if_(nxt.lt(count)):
          read_chunk(nxt, buf, nxt * nbytes, tid_base + slot)
    drain_role: ir.Role = "brisc" if noc == 0 else "ncrisc"
    def _drain():
      with loop(0, count) as h:
        wait(self.sf, 1, idx=h, role=drain_role)
    _k().on_exit(_drain)

  def wait(self, idx: Scalar, *, role: ir.Role = "trisc0"):
    wait(self.sf, 1, idx=idx, role=role)

def column_bcast(buf: L1Buf, count: int, nbytes: int,
                 read_chunk: Callable[[Scalar, L1Buf, Scalar, Scalar], Any], *,
                 rows: int = 10, depth: int = 6, noc: int = 0, workers: int | None = None) -> ColumnBcast:
  return ColumnBcast(buf, count, nbytes, read_chunk, rows=rows, depth=depth, noc=noc, workers=workers)

def _grid_rects(x0: int, x1: int, rows: int, last_x: int, last_rows: int) -> list[Rect]:
  """Cover worker columns [x0..x1] where column `last_x` has `last_rows` rows and earlier columns have `rows` rows."""
  if x1 < last_x or last_rows == rows: return [Rect(x0, 0, x1, rows - 1)]
  if x0 == last_x: return [Rect(last_x, 0, last_x, last_rows - 1)]
  return [Rect(x0, 0, last_x - 1, rows - 1), Rect(last_x, 0, last_x, last_rows - 1)]

def mcast_all(buf: L1Buf, nbytes: int, *, workers: int, rows: int = 10, noc: int = 0,
              wait_roles: tuple[ir.Role | None, ...] | None = None) -> SFlag | None:
  """One-shot 2D multicast from core 0 to all `workers` cores (handles irregular last column, DRAM gap, and >16 KiB).
  By default every role waits on the flag so scalar loads (`sld`) and unpacks (`load`) on any RISC see the broadcast."""
  if not buf.grid: raise ValueError("mcast_all requires a grid=True L1 buffer")
  if workers <= 1: return None
  role: ir.Role = "brisc" if noc == 0 else "ncrisc"
  sf = sflag(grid=True)
  n_cols = (workers + rows - 1) // rows
  last_rows = workers % rows or rows
  rects = _grid_rects(0, n_cols - 1, rows, n_cols - 1, last_rows)
  nch = (nbytes + 16383) // 16384
  with if_(core.id.eq(0)):
    for ci in range(nch):
      off = ci * 16384
      sz = builtins.min(16384, nbytes - off)
      for r in rects:
        dma_mcast(buf, buf, r, sz, sf, ci + 1, noc=noc, off=off, include_self=False)
    sync_set(sf, nch, role=role)
  for wr in (wait_roles if wait_roles is not None else (None,)):
    wait(sf, nch, role=wr)
  return sf

class GridBcast:
  """1- or 2-leader 2D streamed DRAM->L1 broadcast across all `workers` (splits at `split_x`, avoiding DRAM-gap overhead
  and cutting redundant DRAM activation reads from 14x to 2x). With no reader, chunks already reside on the leaders."""
  def __init__(self, buf: L1Buf, count: int, nbytes: int,
               read_chunk: Callable[[Scalar, L1Buf, Scalar, Scalar], Any] | None, *,
               workers: int, rows: int = 10, depth: int = 5, noc: int = 0, split_x: int = 7, starts: tuple[int, ...] | None = None):
    if not buf.grid: raise ValueError("grid_bcast requires a grid=True L1 buffer")
    if count < 1: raise ValueError(f"grid_bcast requires count >= 1, got {count}")
    self.buf, self.count, self.nbytes = buf, count, nbytes
    self.sf = sflag(count, grid=True)
    xd = builtins.min(depth, count)
    tid_base = _k().alloc_tids(xd, noc=noc) if read_chunk is not None else 0
    role: ir.Role = "brisc" if noc == 0 else "ncrisc"
    n_cols = (workers + rows - 1) // rows
    last_rows = workers % rows or rows
    last_x = n_cols - 1

    def emit_leader(rects: list[Rect]):
      if read_chunk is not None:
        with loop(0, xd) as g: read_chunk(g, buf, g * nbytes, tid_base + g)
      with loop(0, count) as h:
        slot = h % xd
        if read_chunk is not None: dma_wait(tid_base + slot, noc=noc)
        for r in rects:
          dma_mcast(buf, buf, r, nbytes, self.sf, 1, noc=noc, off=h * nbytes, idx=h, include_self=False)
        sync_set(self.sf, 1, idx=h, role=role)
        if read_chunk is not None:
          nxt = h + xd
          with if_(nxt.lt(count)): read_chunk(nxt, buf, nxt * nbytes, tid_base + slot)

    if starts is not None:
      if not starts or starts[0] != 0 or tuple(sorted(set(starts))) != starts or starts[-1] >= workers:
        raise ValueError("grid broadcast group starts must increase from zero within the grid")
      for begin, end in zip(starts, (*starts[1:], workers)):
        # Cover a contiguous range of worker IDs. Its two edge columns can be partial.
        rects = []
        first, last = begin // rows, (end - 1) // rows
        if first == last:
          rects.append(Rect(first, begin % rows, last, (end - 1) % rows))
        else:
          if begin % rows:
            rects.append(Rect(first, begin % rows, first, rows - 1))
            first += 1
          full_end = end // rows
          if first < full_end: rects.append(Rect(first, 0, full_end - 1, rows - 1))
          if end % rows: rects.append(Rect(last, 0, last, end % rows - 1))
        # A one-worker edge containing only the sender has no multicast destinations.
        sx, sy = divmod(begin, rows)
        rects = [r for r in rects if (r.x0, r.y0, r.x1, r.y1) != (sx, sy, sx, sy)]
        with if_(core.id.eq(begin)): emit_leader(rects)
    elif n_cols <= split_x:
      with if_(core.id.eq(0)):
        emit_leader(_grid_rects(0, last_x, rows, last_x, last_rows))
    else:
      with if_(core.id.eq(0)):
        emit_leader(_grid_rects(0, split_x - 1, rows, last_x, last_rows))
      with if_(core.id.eq(split_x * rows)):
        emit_leader(_grid_rects(split_x, last_x, rows, last_x, last_rows))

    def _drain():
      with loop(0, count) as h:
        wait(self.sf, 1, idx=h, role=role)
    _k().on_exit(_drain)

  def wait(self, idx: Scalar, *, role: ir.Role = "trisc0"):
    wait(self.sf, 1, idx=idx, role=role)

def grid_bcast(buf: L1Buf, count: int, nbytes: int,
               read_chunk: Callable[[Scalar, L1Buf, Scalar, Scalar], Any] | None, *,
               workers: int, rows: int = 10, depth: int = 5, noc: int = 0, split_x: int = 7, starts: tuple[int, ...] | None = None) -> GridBcast:
  return GridBcast(buf, count, nbytes, read_chunk, workers=workers, rows=rows, depth=depth, noc=noc, split_x=split_x, starts=starts)

class McastRing:
  """Column-leader streaming multicast ring with per-row follower credits and guaranteed end-of-kernel drain.
  Supports irregular last column (e.g. 138 workers = 13x10 + 1x8) when `workers` is provided."""
  def __init__(self, slot_bytes: int, total: Scalar, issue: Callable[[Scalar, L1Buf, Scalar, Scalar], Any], *,
               rows: int = 10, depth: int = 8, ahead: int = 4, noc: int = 0, workers: int | None = None):
    if depth < 2 * ahead: raise ValueError(f"mcast_ring requires depth ({depth}) >= 2 * ahead ({ahead})")
    self.slot_bytes, self.total, self.issue = slot_bytes, total, issue
    self.rows, self.depth, self.ahead, self.noc = rows, depth, ahead, noc
    self.last_rows = workers % rows if (workers is not None and workers % rows) else rows
    self.last_x = workers // rows if workers is not None else -1
    self.role: ir.Role = "brisc" if noc == 0 else "ncrisc"
    self.tid_base = _k().alloc_tids(ahead, noc=noc)
    self.buf = l1(depth * slot_bytes, grid=True)
    self.sf_a = sflag(grid=True)
    self.sf_done = sflag(grid=True)
    self.sf_cred = sflag(rows, grid=True)
    self.lead = core.y.eq(0)
    y_end: Scalar = (rows - 1) if self.last_rows == rows else ((rows - 1) - (rows - self.last_rows) * core.x.eq(self.last_x))
    self.rect = Rect(core.x, 1, core.x, y_end)
    with if_(self.lead):
      with loop(0, ahead) as s0:
        if isinstance(total, SVal):
          with if_(s0.lt(total)):
            self._issue_checked(s0)
        elif ahead <= total:
          self._issue_checked(s0)
        else:
          with if_(s0.lt(total)):
            self._issue_checked(s0)
    def _drain():
      with if_(self.lead) as ld:
        self._wait_credits(total)
      with else_(ld):
        if isinstance(total, SVal):
          with if_(total.gt(0)):
            wait(self.sf_done, total, role=self.role)
            sync_add(self.sf_cred, 1, idx=core.y, remote=(core.x, 0), noc=noc)
        elif total > 0:
          wait(self.sf_done, total, role=self.role)
          sync_add(self.sf_cred, 1, idx=core.y, remote=(core.x, 0), noc=noc)
      wait(self.sf_a, total, role=self.role)
    _k().on_exit(_drain)

  def _wait_credits(self, target: Scalar):
    for y in range(1, self.last_rows):
      wait(self.sf_cred, target, idx=y, role=self.role)
    if self.last_rows < self.rows:
      with if_(core.x.lt(self.last_x)):
        for y in range(self.last_rows, self.rows):
          wait(self.sf_cred, target, idx=y, role=self.role)

  def _issue_checked(self, t: Scalar):
    with if_(t.ge(self.depth)):
      self._wait_credits(t - self.depth + 1)
      wait(self.sf_done, t - self.depth + 1, role=self.role)
    self.issue(t, self.buf, (t % self.depth) * self.slot_bytes, self.tid_base + t % self.ahead)

  @contextmanager
  def step(self, s: Scalar):
    """Consume global step `s` (0..total-1); yields byte offset in `self.buf`."""
    with if_(self.lead) as ld:
      dma_wait(self.tid_base + s % self.ahead, noc=self.noc)
      for offset in range(0, self.slot_bytes, fw.NOC_MAX_BURST):
        size = builtins.min(fw.NOC_MAX_BURST, self.slot_bytes - offset)
        # Publish the slot only after the final packet.
        dma_mcast(self.buf, self.buf, self.rect, size, self.sf_a, s + int(offset + size == self.slot_bytes),
                  noc=self.noc, off=(s % self.depth) * self.slot_bytes + offset, include_self=False)
      sync_set(self.sf_a, s + 1, role=self.role)
      with if_((s + self.ahead).lt(self.total)):
        self._issue_checked(s + self.ahead)
    with else_(ld):
      with if_(s.gt(0)):
        wait(self.sf_done, s, role=self.role)
        sync_add(self.sf_cred, 1, idx=core.y, remote=(core.x, 0), noc=self.noc)
    wait(self.sf_a, s + 1, role="trisc0")
    try:
      yield (s % self.depth) * self.slot_bytes
    finally:
      sync_set(self.sf_done, s + 1, role="trisc0")

def mcast_ring(slot_bytes: int, total: Scalar, issue: Callable[[Scalar, L1Buf, Scalar, Scalar], Any], *,
               rows: int = 10, depth: int = 8, ahead: int = 4, noc: int = 0, workers: int | None = None) -> McastRing:
  return McastRing(slot_bytes, total, issue, rows=rows, depth=depth, ahead=ahead, noc=noc, workers=workers)

def all_reduce_sum(buf: L1Buf, ntiles: int, *, gx: int, gy: int, noc: int = 0, epoch: Scalar = 1,
                   broadcast: bool = True) -> None:
  """In-place 2D FP32 tile all-reduce (sum) across a gx x gy rectangular worker grid.
  `buf` must be a `grid=True` L1Buf of at least `ntiles * 4096` bytes already packed by TRISC2 on each worker.
  Pass monotonically increasing `epoch = p + 1` (1, 2, ...) when invoking inside a runtime loop.
  With `broadcast=True` (default), every worker's `buf[0 : ntiles*4096]` holds the global sum; with
  `broadcast=False`, only core (0, 0) holds the global sum (skips the final multicast)."""
  if not buf.grid: raise ValueError("all_reduce_sum requires a grid=True L1 buffer")
  if ntiles < 1 or buf.nbytes < ntiles * 4096: raise ValueError(f"all_reduce_sum buf too small for {ntiles} FP32 tiles")
  if gx < 1 or gy < 1: raise ValueError(f"invalid all_reduce_sum grid ({gx}, {gy})")
  role: ir.Role = "brisc" if noc == 0 else "ncrisc"
  sf_init = sflag(grid=True)
  sync_set(sf_init, epoch, role="trisc2")
  wait(sf_init, epoch, role="trisc0")
  if gx == 1 and gy == 1: return
  wait(sf_init, epoch, role=role)

  nbytes = ntiles * 4096
  # In a half tile the last live row ends in the second horizontal face.
  # Keep normal tile strides for every unpack and send through the last live word.
  rows = _k().tile_rows
  transfer_bytes = nbytes - 4096 + 1024 + rows * 64 if rows <= 16 else nbytes
  use_fanin = (broadcast or not isinstance(epoch, SVal)) and (gx + gy - 2) * nbytes <= 384 * 1024
  if use_fanin:
    # 2-level direct fan-in: all y>0 -> (x, 0) in parallel, then all x>0 -> (0, 0) in parallel (2 hops vs 7 tree levels).
    if gy > 1:
      peer_y = l1((gy - 1) * nbytes, grid=True)
      sf_rx_y, sf_step_y = sflag(grid=True), sflag(grid=True)
      with if_(core.y.gt(0)):
        dma_put(peer_y, buf, (core.x, 0), transfer_bytes, flag=sf_rx_y, dst_off=(core.y - 1) * nbytes, noc=noc)
      with if_(core.y.eq(0)):
        wait(sf_rx_y, epoch * (gy - 1), role="trisc0")
        with loop(0, ntiles) as t:
          off = t * 4096
          acc = load(buf, dtypes.fp32, faces=8, off=off)
          with loop(0, gy - 1) as k:
            acc += load(peer_y, dtypes.fp32, faces=8, off=k * nbytes + off)
          store(buf, acc, dtypes.fp32, off=off)
        sync_set(sf_step_y, epoch, role="trisc2")
        wait(sf_step_y, epoch, role=role)
        wait(sf_step_y, epoch, role="trisc0")
    if gx > 1:
      peer_x = l1((gx - 1) * nbytes, grid=True)
      sf_rx_x, sf_step_x = sflag(grid=True), sflag(grid=True)
      with if_(core.y.eq(0) & core.x.gt(0)):
        dma_put(peer_x, buf, (0, 0), transfer_bytes, flag=sf_rx_x, dst_off=(core.x - 1) * nbytes, noc=noc)
      with if_(core.y.eq(0) & core.x.eq(0)):
        wait(sf_rx_x, epoch * (gx - 1), role="trisc0")
        with loop(0, ntiles) as t:
          off = t * 4096
          acc = load(buf, dtypes.fp32, faces=8, off=off)
          with loop(0, gx - 1) as k:
            acc += load(peer_x, dtypes.fp32, faces=8, off=k * nbytes + off)
          store(buf, acc, dtypes.fp32, off=off)
        sync_set(sf_step_x, epoch, role="trisc2")
        wait(sf_step_x, epoch, role=role)
        wait(sf_step_x, epoch, role="trisc0")
  else:
    y_steps, x_steps = (gy - 1).bit_length(), (gx - 1).bit_length()
    nsteps = y_steps + x_steps
    peer = l1(nbytes, grid=True)
    sf_rx = sflag(nsteps, grid=True)
    sf_rdy = sflag(nsteps, grid=True)
    sf_step = sflag(nsteps, grid=True)

    def reduce_axis(extent: int, steps: int, along_y: bool):
      if not steps: return
      coord = core.y if along_y else core.x
      with loop(0, steps) as i:
        stride = imm(1) << i
        step = i if along_y else y_steps + i
        active = (coord & (stride - 1)).eq(0)
        if not along_y: active = active & core.y.eq(0)
        with if_(active & (coord & stride).ne(0)):
          wait(sf_rdy, epoch, idx=step, role=role)
          parent = (core.x, coord - stride) if along_y else (coord - stride, 0)
          dma_put(peer, buf, parent, transfer_bytes, flag=sf_rx, idx=step, noc=noc)
        with if_(active & (coord & stride).eq(0) & (coord + stride).lt(extent)):
          child = (core.x, coord + stride) if along_y else (coord + stride, 0)
          sync_add(sf_rdy, 1, idx=step, remote=child, noc=noc)
          wait(sf_rx, epoch, idx=step, role="trisc0")
          with loop(0, ntiles) as t:
            off = t * 4096
            store(buf, load(buf, dtypes.fp32, faces=8, off=off) + load(peer, dtypes.fp32, faces=8, off=off), dtypes.fp32, off=off)
          sync_set(sf_step, epoch, idx=step, role="trisc2")
          wait(sf_step, epoch, idx=step, role=role)
          wait(sf_step, epoch, idx=step, role="trisc0")

    reduce_axis(gy, y_steps, True)
    reduce_axis(gx, x_steps, False)

  if not broadcast: return

  # Broadcast global sum from (0, 0) to all gx x gy workers (split across physical DRAM columns between x=6 and x=7)
  sf_bc = sflag(grid=True)
  full_chunks, tail = divmod(transfer_bytes, 16384)
  nch = full_chunks + bool(tail)
  rects = [Rect(0, 0, builtins.min(gx - 1, 6), gy - 1)]
  if gx > 7: rects.append(Rect(7, 0, gx - 1, gy - 1))
  def broadcast_chunk(chunk, size):
    for rect in rects:
      dma_mcast(buf, buf, rect, size, sf_bc, (epoch - 1) * nch + chunk + 1, noc=noc, include_self=False, off=chunk * 16384)
  with if_(core.x.eq(0) & core.y.eq(0)):
    if full_chunks:
      with loop(0, full_chunks) as ci: broadcast_chunk(ci, 16384)
    if tail: broadcast_chunk(full_chunks, tail)
    sync_set(sf_bc, epoch * nch, role=role)
  wait(sf_bc, epoch * nch, role=role)
  wait(sf_bc, epoch * nch, role="trisc0")

# ---- L1 <-> Register <-> Register ----

def load(l1_buf: L1Buf, fmt: DType = dtypes.bf16, *, faces: int | None = None, off: Scalar = 0,
         xpose: bool = False, stride: Scalar = 0, out: DstBuf | None = None) -> DstBuf:
  k = _k()
  if out is None:
    if faces is None: raise ValueError("load() needs faces= when out= is not given")
    out = k.dst(faces)
  k.ld(out, l1_buf, fmt=fmt, n=faces, off=off, xpose=xpose, stride=stride)
  return out

def load_srca(l1_buf: L1Buf, fmt: DType, faces: int, *, off: Scalar = 0, xpose: bool = False, stride: Scalar = 0):
  return _k().ld(SrcReg.A, l1_buf, fmt=fmt, n=faces, off=off, xpose=xpose, stride=stride)

def load_srcb(l1_buf: L1Buf, fmt: DType, faces: int, *, off: Scalar = 0, stride: Scalar = 0):
  return _k().ld(SrcReg.B, l1_buf, fmt=fmt, n=faces, off=off, stride=stride)

def store(l1_buf: L1Buf, src: DstBuf, fmt: DType = dtypes.bf16, *, faces: int | None = None, off: Scalar = 0,
          acc: bool = False, untilize: bool = False, datums: Scalar | None = None):
  return _k().st(l1_buf, src, fmt=fmt, n=faces, off=off, acc=acc, untilize=untilize, datums=datums)

def mov(target: DstBuf | SrcReg, src: DstBuf | SrcReg, faces: int | None = None):
  return _k().mov(target, src, faces)

# ---- Matrix / FPU ----

def zero(d: DstBuf, faces: int | None = None): return _k().zero(d, faces)

def mvmul(acc: DstBuf, bm: int, bn: int, *, a: tuple[L1Buf, Scalar, DType] | None = None,
          b: tuple[L1Buf, Scalar, DType] | None = None, fid: int | None = None,
          keep_a: bool = False, keep_b: bool = False, xpose_a: bool = False) -> DstBuf:
  _k().mvmul(acc, bm, bn, a=a, b=b, fid=fid, keep_a=keep_a, keep_b=keep_b, xpose_a=xpose_a)
  return acc

def mvmul_tile(acc: DstBuf, *, a: tuple[L1Buf, Scalar, DType] | None = None,
               b: tuple[L1Buf, Scalar, DType] | None = None, fid: int | None = None,
               keep_a: bool = False, keep_b: bool = False, xpose_a: bool = False) -> DstBuf:
  _k().mvmul_tile(acc, a=a, b=b, fid=fid, keep_a=keep_a, keep_b=keep_b, xpose_a=xpose_a)
  return acc

def fpu_elw(op: FpuOp, target: DstBuf, *, faces: int | None = None, bcast: Broadcast = Broadcast.NONE,
            acc: bool = False, keep_a: bool = False, keep_b: bool = False) -> DstBuf:
  _k().fpu_elw(op, target, faces, bcast=bcast, acc=acc, keep_a=keep_a, keep_b=keep_b)
  return target

def mul_bf16_tiles(a: L1Buf, b: L1Buf, *, a_off: Scalar = 0, b_off: Scalar = 0) -> DstBuf:
  """Full-fidelity elementwise BF16 product in FP32 Dst, using the matrix unit."""
  load_srca(a, dtypes.bf16, 4, off=a_off)
  load_srcb(b, dtypes.bf16, 8, off=b_off)
  out = dst(8)
  fpu_elw(FpuOp.MUL, out)
  return out

# ---- Vector / SFPU ----

def _unary(op: VecUnary, x: DstBuf, out: DstBuf | None = None) -> DstBuf:
  k = _k()
  res = k.dst(x.faces, fmt=x.fmt) if out is None else out
  k.vunary(op, res, x, x.faces)
  return res

def _binary(op: VecBin, a: DstBuf, b: VecSrc, out: DstBuf | None = None) -> DstBuf:
  k = _k()
  res = k.dst(a.faces, fmt=a.fmt) if out is None else out
  k.vbin(op, res, a, b, a.faces)
  return res

def vimm(val: float | int | SVal, faces: int, *, dtype: DType = dtypes.fp32, out: DstBuf | None = None) -> DstBuf:
  k = _k()
  res = k.dst(faces, fmt=dtype) if out is None else out
  k.vimm(res, val, faces, dtype)
  return res

def exp(x: DstBuf, out: DstBuf | None = None) -> DstBuf: return _unary(VecUnary.EXP, x, out)
def rcp(x: DstBuf, out: DstBuf | None = None) -> DstBuf: return _unary(VecUnary.RCP, x, out)
def rsqrt(x: DstBuf, out: DstBuf | None = None) -> DstBuf: return _unary(VecUnary.RSQRT, x, out)
def sqrt(x: DstBuf, out: DstBuf | None = None) -> DstBuf: return _unary(VecUnary.SQRT, x, out)
def vabs(x: DstBuf, out: DstBuf | None = None) -> DstBuf: return _unary(VecUnary.ABS, x, out)
def neg(x: DstBuf, out: DstBuf | None = None) -> DstBuf: return _unary(VecUnary.NEG, x, out)
def rnd_bf16(x: DstBuf, out: DstBuf | None = None) -> DstBuf: return _unary(VecUnary.RND_BF16, x, out)
def cast_f32(x: DstBuf, out: DstBuf | None = None) -> DstBuf: return _unary(VecUnary.CAST_F32, x, out)

def sigmoid(x: DstBuf) -> DstBuf: return rcp(1.0 + exp(minimum(-x, 80.0)))
def tanh(x: DstBuf) -> DstBuf: return 1.0 - 2.0 * rcp(1.0 + exp(minimum(x * 2.0, 80.0)))

def maximum(a: DstBuf, b: VecSrc, out: DstBuf | None = None) -> DstBuf: return _binary(VecBin.MAX, a, b, out)
def minimum(a: DstBuf, b: VecSrc, out: DstBuf | None = None) -> DstBuf: return _binary(VecBin.MIN, a, b, out)

def mad(a: DstBuf, b: DstBuf, c: DstBuf, out: DstBuf | None = None) -> DstBuf:
  k = _k()
  res = k.dst(a.faces, fmt=a.fmt) if out is None else out
  k.vmad(res, a, b, c, a.faces)
  return res

def where(cmp: Cmp, lhs: DstBuf, rhs: VecSrc, t: VecSrc, f: VecSrc, out: DstBuf | None = None) -> DstBuf:
  k = _k()
  res = k.dst(lhs.faces, fmt=lhs.fmt) if out is None else out
  k.vsel(res, cmp, lhs, rhs, t, f, lhs.faces)
  return res

def reduce_sum(x: DstBuf, axis: Axis, out: DstBuf | None = None) -> DstBuf:
  k = _k()
  res = k.dst(x.faces, fmt=x.fmt) if out is None else out
  k.vreduce(Reduce.ADD, axis, res, x, x.faces)
  return res

def reduce_max(x: DstBuf, axis: Axis, out: DstBuf | None = None) -> DstBuf:
  k = _k()
  res = k.dst(x.faces, fmt=x.fmt) if out is None else out
  k.vreduce(Reduce.MAX, axis, res, x, x.faces)
  return res

def tile_sum(x: DstBuf, out: DstBuf | None = None) -> DstBuf:
  k = _k()
  res = k.dst(8, fmt=x.fmt) if out is None else out
  k.vtile_reduce(Reduce.ADD, 32, res, x)
  return res

def tile_max(x: DstBuf, out: DstBuf | None = None) -> DstBuf:
  k = _k()
  res = k.dst(8, fmt=x.fmt) if out is None else out
  k.vtile_reduce(Reduce.MAX, 32, res, x)
  return res

def face_sum(x: DstBuf, out: DstBuf | None = None) -> DstBuf:
  k = _k()
  res = k.dst(8, fmt=x.fmt) if out is None else out
  k.vtile_reduce(Reduce.ADD, 16, res, x)
  return res

def col_mask(x: DstBuf, cmp: Cmp, bound: Scalar, fill: float = float("-inf"), *, causal: bool = False) -> DstBuf:
  _k().vcol_mask(x, cmp, bound, fill, causal=causal)
  return x

def relative_shift(current: DstBuf, previous: DstBuf) -> DstBuf:
  """Skew two column-reversed relative-logit tiles into attention scores, in place.
  Output [r,j] reads [(r), (j-r) % 32] from current if j <= r or previous otherwise."""
  _k().vrelative_shift(current, previous)
  return current

def col_insert(dst_tile: DstBuf, src_tile: DstBuf, col: Scalar) -> DstBuf:
  """Insert column `col` of `src_tile` (32x32 FP32) into column `col` of `dst_tile`, preserving other columns."""
  _k().vcol_insert(dst_tile, src_tile, col)
  return dst_tile

def col_bcast(src_tile: DstBuf, col: Scalar, out: DstBuf | None = None) -> DstBuf:
  """Broadcast column `col` of `src_tile` (32x32 FP32) across all 32 columns of a 32x32 FP32 Dst tile."""
  k = _k()
  res = k.dst(8, fmt=src_tile.fmt) if out is None else out
  k.vcol_bcast(res, src_tile, col)
  return res

def bcast(x: DstBuf, axis: Axis, out: DstBuf | None = None) -> DstBuf:
  k = _k()
  res = k.dst(x.faces, fmt=x.fmt) if out is None else out
  k.vbcast(axis, res, x, x.faces)
  return res

# ---- Tracing a plain Python function into an IR Kernel ----

@contextmanager
def build_kernel(name: str = "kernel", grid: tuple[int, ...] | None = (14, 10)):
  """Context manager that activates a Kernel for module-level DSL ops."""
  k = Kernel(name, grid)
  tok = _ACTIVE_KERNEL.set(k)
  try:
    yield k
    k.run_epilogue()
  finally: _ACTIVE_KERNEL.reset(tok)

def _resolve_spec(ann: Any) -> _ParamSpec | None:
  if isinstance(ann, _ParamSpec): return ann
  if ann is DRAM: return _ParamSpec(Space.DRAM, dtypes.fp32)
  if ann is Host: return _ParamSpec(Space.HOST, dtypes.u32)
  if ann is U32: return _ParamSpec(Space.ARG, dtypes.u32)
  return None

def trace(fn: Callable[..., Any], *, grid: tuple[int, ...] | None = None, name: str | None = None,
          tile_rows: int = 32, **consts: Any) -> Kernel:
  """Trace a plain Python kernel function into an IR Kernel (zero AST parsing).
  Annotated DRAM/Host/U32 parameters become kernel args; keyword constants specialize the kernel.
  tile_rows specifies the live row prefix for row-local operations and tile matmuls.
  Use it only when subsequent consumers depend exclusively on the leading rows."""
  sig = inspect.signature(fn)
  try: hints = get_type_hints(fn)
  except Exception: hints = fn.__annotations__

  fn_name = getattr(fn, "__name__", "kernel")
  k = Kernel(name or fn_name, grid)
  # Row-local vector ops and tile matmuls may skip padding when only the leading rows are consumed.
  if tile_rows not in (4, 8, 16, 32): raise ValueError("tile_rows must be 4, 8, 16 or 32")
  k.tile_rows = tile_rows
  tok = _ACTIVE_KERNEL.set(k)
  try:
    call_args: list[Any] = []
    call_kwargs: dict[str, Any] = {}
    used_consts: set[str] = set()
    for pname, p in sig.parameters.items():
      spec = _resolve_spec(hints.get(pname, p.annotation))
      if spec is not None:
        if pname in consts: raise TypeError(f"{fn_name}(): runtime parameter {pname!r} cannot be passed as a compile-time constant")
        val: Any = k.arg_u32(pname) if spec.space is Space.ARG else k.param(pname, spec.space, spec.dtype)
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD): call_args.append(val)
        else: call_kwargs[pname] = val
      elif pname in consts:
        used_consts.add(pname)
        if p.kind is inspect.Parameter.POSITIONAL_ONLY: call_args.append(consts[pname])
        else: call_kwargs[pname] = consts[pname]
      elif p.default is not inspect.Parameter.empty:
        continue
      else:
        raise TypeError(f"{fn_name}(): missing compile-time constant {pname!r} (or annotate with DRAM/Host/U32)")
    if extra := set(consts) - used_consts:
      raise TypeError(f"{fn_name}(): unexpected compile-time constant(s): {sorted(extra)}")
    fn(*call_args, **call_kwargs)
    k.run_epilogue()
  finally:
    _ACTIVE_KERNEL.reset(tok)
  return k

# ---- Compiled executable kernel bound to a Device ----

class CompiledKernel:
  """Compiled 5-core program uploaded once to a Device; callable in both eager mode and inside `with dev.graph():`."""
  def __init__(self, device: Device, kernel: Kernel, *, cores: Sequence[Core | CoreRect] | None = None):
    self.device = device
    self.kernel = kernel
    self.name = kernel.name
    self.params = tuple(kernel.params)
    self._param_map = {p.name: p for p in self.params}
    t0 = time.perf_counter()
    self.images, self.layout, split = compiler.compile_split(kernel)
    self.streams = split.streams
    self.compile_ms = (time.perf_counter() - t0) * 1e3
    self.ctrl_bytes = self.layout.ctrl_bytes
    self.uses_remote_device = self.layout.uses_remote_device
    self.prog_addr, self.prog_bytes, self.prog_key = device.upload_program(self.images, ctrl_bytes=self.ctrl_bytes)
    self.cores = self._resolve_cores(device, kernel.grid, cores)
    self.args_bytes = builtins.max((p.offset + 8 for p in self.params), default=0)
    if self.args_bytes > fw.ARG_BYTES: raise ValueError(f"kernel {self.name} args ({self.args_bytes} B) exceed {fw.ARG_BYTES} B")
    if (level := debug()) >= 1: print(self.listing(level))

  def listing(self, level: int = 4, *, color: bool | None = None) -> str:
    """DEBUG-style listing: 1 summary, 2 + traced IR, 3 + each core's IR, 4 + each core's disassembly."""
    ncores = None if self.cores is None else len(self.device._launch_layout(self.cores)[0])
    return compiler.listing.format_kernel(self.kernel, self.streams, self.images, level, args_bytes=self.args_bytes,
                                          cores=ncores if ncores is not None else len(self.device.workers), color=color)

  def asm(self, core: str | None = None, *, color: bool | None = None) -> str:
    """Disassembly (RV32IM + inline Tensix) of one core ("brisc", "ncrisc", "trisc0".."trisc2") or of all five."""
    roles = [core] if core else [r for r in ir.ROLES if self.images.get(r)]
    out = []
    for r in roles:
      if r not in ir.ROLES: raise ValueError(f"unknown core {r!r}; expected one of {ir.ROLES}")
      if len(roles) > 1: out.append(compiler.listing.colored(f"── {r.upper()} ──", bold=True, on=color))
      out += compiler.listing.disassemble(self.images.get(r, b""), color=color) + [""]
    return "\n".join(out).rstrip()

  def __str__(self) -> str: return self.listing(3)   # the IR; .asm() for the machine code
  def __repr__(self) -> str:
    return f"<CompiledKernel {self.name} {sum(map(len, self.images.values()))} B code, {self.args_bytes} B args>"

  @staticmethod
  def _resolve_cores(device: Device, grid: tuple[int, ...] | None,
                     cores: Sequence[Core | CoreRect] | None) -> Sequence[Core | CoreRect] | None:
    if cores is not None: return cores
    if grid is None: return None
    if len(grid) == 1:
      n = grid[0]
      if not 1 <= n <= len(device.workers): raise ValueError(f"grid ({n},) exceeds {len(device.workers)} workers")
      return device.workers[:n]
    if len(grid) == 2:
      gx, gy = grid
      if gx == device.cols and gy == 10: return None  # full grid (138 workers on P150 / 118 on P100a)
      return device.worker_grid(gx, gy)
    raise ValueError(f"unsupported grid shape {grid!r}")

  def bind(self, *pos_args: Any, **kw_args: Any) -> tuple[bytes, list[tuple[int, SymInt | BufVar, bool]]]:
    """Pack concrete args into a 128B-compatible byte block + collect symbolic patches `(byte_off, expr, is_u64)`."""
    if len(pos_args) > len(self.params):
      raise TypeError(f"{self.name}() takes {len(self.params)} arguments, got {len(pos_args)}")
    bound: dict[str, Any] = {}
    for p, v in zip(self.params, pos_args): bound[p.name] = v
    for k, v in kw_args.items():
      if k in bound: raise TypeError(f"{self.name}() got multiple values for argument {k!r}")
      if k not in self._param_map: raise TypeError(f"{self.name}() got unexpected argument {k!r}")
      bound[k] = v
    if missing := [p.name for p in self.params if p.name not in bound]:
      raise TypeError(f"{self.name}() missing required argument(s): {missing}")

    block = bytearray(self.args_bytes)
    patches: list[tuple[int, SymInt | BufVar, bool]] = []
    for p in self.params:
      v = bound[p.name]
      if p.space is Space.ARG:
        if isinstance(v, SymInt):
          patches.append((p.offset, v, False))
        elif isinstance(v, int):
          struct.pack_into("<Q", block, p.offset, v & 0xFFFFFFFF)
        else:
          raise TypeError(f"{self.name}({p.name}): expected int or Variable, got {type(v).__name__}")
      else:
        want_host = p.space is Space.HOST
        if isinstance(v, BufVar):
          if v.host != want_host:
            raise TypeError(f"{self.name}({p.name}): expected a {'host' if want_host else 'DRAM'} BufVar")
          patches.append((p.offset, v, True))
        elif hasattr(v, "addr") and hasattr(v, "host"):
          buf: Buffer = v
          if buf.host != want_host:
            raise TypeError(f"{self.name}({p.name}): expected a {'host' if want_host else 'DRAM'} Buffer")
          if buf.device is not self.device:
            raise ValueError(f"{self.name}({p.name}): Buffer belongs to another Device")
          struct.pack_into("<Q", block, p.offset, buf.addr)
        else:
          raise TypeError(f"{self.name}({p.name}): expected Buffer or BufVar, got {type(v).__name__}")
    return bytes(block), patches

  def __call__(self, *args: Any, cores: Sequence[Core | CoreRect] | None = None, tag: str | None = None, **kwargs: Any) -> Event:
    from .device import Event
    block, patches = self.bind(*args, **kwargs)
    target_cores = self.cores if cores is None else cores
    if self.device._capture is not None:
      self.device._capture.record(self, block, patches, target_cores, name=tag)
      return Event(self.device, 0)
    if patches:
      raise TypeError(f"symbolic arguments {[e for _, e, _ in patches]} can only be passed inside `with dev.graph():`")
    return self.device._launch_compiled(self, block, target_cores, name=tag)
