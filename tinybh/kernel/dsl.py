"""Trace pure Python control flow and the ten hardware effects into memory SSA."""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields, is_dataclass, replace
from functools import partial
from math import prod
from typing import Callable
from tinybh.dtype import AddrSpace, DType, dtypes
from tinybh.helpers import TT_GRID, VIZ
from tinybh.hw import cfg, tensix as tt
from tinybh.hw.program import GRID_ROWS, Grid, L1_END
from tinybh.kernel.emit import assemble_tile_kernel, compile_tile_kernel
from tinybh.kernel.ir import (Barrier, Copy, Elw, Fill, Gather, Group, Kernel, LConst, LRef, LaneExpr, Loop, MATH, Mov, Mvmul, PACK,
                              Pack, SRCA, SRCB, Send, SfpMacro, Sfpu, Transpose, Unpack, When, as_faces, bind_lane, bind_ssa,
                              face_shape, lane_refs, resolve_precision)
from tinybh.kernel.sym import Const, Index, Sym, Var, is_core_only, sym
from tinybh.kernel.spec import Signature, Spec
from tinybh.kernel.view import Buf, Pad, ROW_MAJOR, TILED, View

Broadcast = tt.Broadcast
F32, BF16, F16, I32 = dtypes.f32, dtypes.bf16, dtypes.f16, dtypes.i32

def _index(x):
  if isinstance(x, Index): return x.expr
  if isinstance(x, TileView): return x._snapshot()
  if isinstance(x, tuple): return tuple(map(_index,x))
  if isinstance(x, slice): return slice(_index(x.start),_index(x.stop),_index(x.step))
  return x

class TileView(LaneExpr):
  """The user handle is mutable by assignment. The IR only receives immutable View snapshots."""
  __slots__ = ("_view",)
  def __init__(self, view:View): self._view = view

  @property
  def shape(self): return self._view.shape
  @property
  def dtype(self): return self._view.dtype
  @property
  def layout(self): return self._view.layout
  @property
  def numel(self): return self._view.numel
  @property
  def nbytes(self): return self._view.nbytes
  @property
  def logical_shape(self): return self._view.logical_shape
  @property
  def spec(self):
    space = AddrSpace.LOCAL if self._view.buf.l1 else AddrSpace.GLOBAL
    return Spec(self.shape,self.dtype,space,layout=self.layout,pad=self._view.buf.pad)
  @property
  def tiles(self): return self.spec.tiles
  @property
  def T(self): return _Transpose(self._snapshot())

  def __getitem__(self, key): return type(self)(self._view[_index(key)])
  def __setitem__(self, key, value): _store(self[key]._snapshot(), value)

  def _snapshot(self):
    b = self._view.buf
    live = _trace().live
    if b not in live: raise ValueError(f"block-local value {self._view.render()} used outside its scope")
    return replace(self._view,stamp=live[b])

  def _as_lane(self):
    v = self._snapshot()
    if v.buf.dram: raise TypeError("stage DRAM with load() before doing arithmetic")
    if v.buf.l1 and v.numel == 1: return LRef(v._scalar(),v.dtype)
    # Keep the SRAM reference lazy. The consumer determines row broadcasts,
    # and identical references in the same expression need just one unpack.
    return LRef(v,_compute_dtype(v.dtype) if v.buf.l1 else v.dtype)

  def reshape(self, *shape):
    if len(shape) == 1 and isinstance(shape[0],Spec):
      spec = shape[0]
      if self.dtype is not spec.dtype or self.layout is not spec.layout or self._view.buf.pad != spec.pad:
        raise ValueError("reshape preserves dtype, layout and padding")
      shape = spec.shape
    return type(self)(self._view.reshape(*shape))

  def permute(self, *order): return type(self)(self._view.permute(order))
  def bitcast(self, dtype): return TileView(self._view.bitcast(dtype))

class Reg(TileView):
  """A Dst allocation or slice. Each update defines the next version of its backing buffer."""
  __slots__ = ()

  def __setitem__(self, key, value):
    dst = self[key]._snapshot()
    # Python writes the result of a slice's __iadd__ back to that slice.
    if isinstance(value,Reg) and value._snapshot() == dst: return
    _write(dst,value)

  def __iadd__(self, value):
    if isinstance(value,_Fpu): value.issue(self._snapshot())
    else: self[...] = self + value
    return self
  def __isub__(self, value):
    self[...] = self - value
    return self
  def __imul__(self, value):
    self[...] = self * value
    return self
  def __itruediv__(self, value):
    self[...] = self / value
    return self

  def bitcast(self,dtype): return LaneExpr.bitcast(self,dtype)

  def read(self,dtype:DType):
    v = self._snapshot()
    if v.buf.pad or v.shape != v.buf.shape or v.shape[-2:] != (16,16) or v.dtype is not v.buf.dtype:
      raise ValueError("select Dst read format on the full allocation before indexing")
    if dtype not in (F32,I32,BF16,F16) or dtype is v.dtype: raise ValueError("expected a different Dst format")
    n, rem = divmod(v.nbytes, 256 * dtype.itemsize)
    if rem: raise ValueError("Dst read must cover whole tiles")
    return Reg(replace(v, shape=(n,16,16), strides=(256,16,1), dtype=dtype))

@dataclass(frozen=True, slots=True)
class _Transpose:
  view: View

@dataclass(frozen=True, eq=False, slots=True)
class _Source:
  bank: int
  shape: tuple[int, ...]
  dtype: DType
  pad: Pad|None = None

  @property
  def T(self):
    if self.bank != SRCB or prod(self.shape) != 256 or self.shape[-2:] != (16, 16):
      raise ValueError("TRNSPSRCB needs one 16x16 SrcB face")
    _trace().use(self, SRCB)
    return _trace().source(Transpose(), SRCB, self.shape, self.dtype, _transpose_pad(self.pad))

_current = ContextVar("kernel_trace", default=None)

def _trace():
  if (tr := _current.get()) is None: raise RuntimeError("hardware effects require @kernel")
  return tr

class _Trace:
  def __init__(self, cores, nargs):
    self.cores, self.nargs = cores, nargs
    self.body, self.bufs, self.outputs = [], [], []
    self.live, self.banks = {}, {}
    self.last_b = None
    self.local_outputs = []
    self.thread, self.level, self.counter = MATH, 0, 0
    self.aborted = self.probing = False

  def alloc(self, space, shape, dtype, d=1, at=None, layout=TILED, value_range=None, output=False, pad=None):
    if at is not None and (type(at) is not int or at < 0): raise ValueError("at must be a nonnegative integer")
    if d is not None and (type(d) is not int or not 1 <= d <= (2 if space == AddrSpace.REG else 8)):
      raise ValueError(f"invalid ring depth {d}")
    if output and self.level: raise ValueError("declare outputs at kernel scope")
    b = Buf(self.nargs + len(self.bufs) + 1, space, dtype, tuple(shape), slot=self.nargs + len(self.outputs) if output else -1,
            depth=d, at=at, layout=layout, value_range=value_range, output=output, pad=pad)
    if output: self.outputs.append(b)
    self.bufs.append(b)
    return self.view(b)

  def view(self, b):
    self.live[b] = 0
    return b.view()

  def check(self,v):
    if v.buf not in self.live: raise ValueError(f"block-local value {v.render()} used outside its scope")
    if self.live[v.buf] != v.stamp:
      raise ValueError(f"stale {'Dst' if v.buf.dst else 'memory'} reference to {v.render()}. Materialize the expression before updating it")

  def emit(self, op, where=None):
    for v in (*op.read_views, *op.write_views): self.check(v)
    self.body.append(op if where is None else When(_predicate(where), [op]))
    if op.write_views:
      v, = op.write_views
      self.live[v.buf] += 1
      return replace(v,stamp=v.stamp+1)

  def source(self, op, bank, shape, dtype, pad=None):
    self.emit(op)
    if bank == SRCB: self.last_b = None
    self.banks[bank] = val = _Source(bank, shape, dtype, pad)
    return val

  def use(self, x, bank):
    if not isinstance(x, _Source) or x.bank != bank: raise TypeError(f"expected Src{'A' if bank == SRCA else 'B'}")
    if self.banks.get(bank) is not x: raise ValueError("stale or block-local source bank")

  @contextmanager
  def block(self, isolate=False):
    outer, banks, live = self.body, self.banks, self.live
    self.body, self.banks = [], {} if isolate else banks.copy()
    self.live = {b:v for b,v in live.items() if not (isolate and b.dst)}
    self.last_b = None
    self.level += 1
    try: yield self.body
    except GeneratorExit:
      self.aborted = True
      raise
    finally:
      self.last_b = None
      self.level -= 1
      if isolate: live.update((b, v) for b,v in self.live.items() if b.l1)
      else: live.update((b, self.live[b]) for b in live)
      self.body, self.banks, self.live = outer, banks, live

def _predicate(cond):
  if isinstance(cond,Index): cond = cond.expr
  if not isinstance(cond, Sym) or not cond.is_bool: raise TypeError("expected a symbolic predicate")
  if any(v.kind == "scalar" for v in cond.vars()): raise ValueError("L1-dependent control is unsynchronized")
  return cond

def loop(start, stop=None, step=1):
  if stop is None: start, stop = 0, start
  if type(step) is not int or step == 0: raise ValueError("loop step must be a nonzero constant integer")
  start, stop = sym(start), sym(stop)
  # bind_ssa verifies that any scalar trip count is stable across all five RISCs.
  delta = stop - start if step > 0 else start - stop
  count = (delta.max(0) + abs(step) - 1) // abs(step)
  if count.vmax >= 2**31: raise ValueError("loop trip count must fit a signed RV32 word")
  tr = _trace()
  v = Var(f"i{tr.counter}", 0, max(0, count.vmax - 1), "loop")
  tr.counter += 1
  # Replay once to test carried handles. A probe only needs the final
  # versions of its outer places, so nested loops validate on the real pass.
  mark, serial, first = len(tr.bufs), tr.counter, None
  if not tr.probing:
    tr.probing = True
    try:
      with tr.block() as first: yield Index(start + v * step)
    finally: tr.probing = False
    del tr.bufs[mark:]
    tr.counter = serial
  with tr.block() as body: yield Index(start + v * step)
  if not body or first is not None and list(map(type, first)) != list(map(type, body)):
    raise SyntaxError("empty or inconsistent loop body")
  tr.body.append(Loop(v, int(count) if count.is_const else count, body, tuple(tr.bufs[mark:])))

@contextmanager
def on(target):
  tr = _trace()
  if target is PACK:
    prev, tr.thread = tr.thread, PACK
    try: yield
    finally: tr.thread = prev
  else:
    target = _predicate(target)
    if not is_core_only(target): raise ValueError("on(mask) depends only on core coordinates")
    with tr.block(isolate=True) as body: yield
    if body: tr.body.append(When(target, body))

def grid():
  if not TT_GRID: return Grid()
  cols, banks = map(int, TT_GRID.value.split(","))
  if not (1 <= cols <= Grid.cols and 1 <= banks <= Grid.banks): raise ValueError(f"invalid TT_GRID={TT_GRID.value}")
  return Grid(cols, banks)

class _Core:
  @property
  def id(self):
    tr = _trace()
    return self.x*tr.grid[1]+self.y if tr.partial else Index(Var("core_id", 0, tr.cores - 1, "special"))
  @property
  def x(self): return Index(Var("core_x", 0, (_trace().cores-1) // GRID_ROWS, "special"))
  @property
  def y(self): return Index(Var("core_y", 0, min(_trace().cores-1, GRID_ROWS - 1), "special"))

core = _Core()

def coord(x, y):
  x, y = sym(x), sym(y)
  valid = (x >= 0) & (y >= 0) & (y < GRID_ROWS) & (x*GRID_ROWS+y < _trace().cores)
  return Index(valid.where((y + 2) * 64 + x + (x < 7).where(1, 3), 0xfff))

def rect(x0, y0, w, h, lead_x, lead_y, noc=0):
  if noc not in (0, 1): raise ValueError("expected NoC 0 or 1")
  x0, y0, w, h, x, y = map(sym, (x0, y0, w, h, lead_x, lead_y))
  return Group(w*h, (sym(core.y)-y0)*w + sym(core.x)-x0, (y-y0)*w + x-x0, sym(coord(x,y)),
               sym(coord(x0,y0)) + sym(coord(x0+w-1,y0+h-1))*4096 + (noc << 24), noc=noc)

def all_cores(noc=1):
  if noc not in (0, 1): raise ValueError("expected NoC 0 or 1")
  if _trace().partial: return rect(0, 0, *_trace().grid, 0, 0, noc)
  return Group(Const(_trace().cores), sym(core.id), Const(0), sym(coord(0, 0)), Const(cfg.RECT_ALL | (noc << 24)), "all", noc)

def barrier(group):
  if not isinstance(group, Group): raise TypeError("barrier expects rect(...) or all_cores()")
  _trace().emit(Barrier(group))

def partition(extent, *, skew=None):
  if type(extent) is not int or extent < 0: raise ValueError("expected a nonnegative core extent")
  n = prod(_trace().grid) if _trace().partial else _trace().cores
  def split(i, jobs, width):
    q, r = divmod(jobs, width)
    return i*q + i.min(r), (i < r).where(q+1, q)
  if skew is None: return tuple(map(Index,split(sym(core.id), extent, n)))
  if len(skew) != min(n, GRID_ROWS) or min(skew) < 0 or sum(skew) != extent: raise ValueError("invalid row skew")
  # Consecutive rows with identical partitions share one affine expression.
  row = 0
  while row < len(skew):
    width, jobs = len(range(row, n, GRID_ROWS)), skew[row]
    start, size = split(sym(core.x), jobs, width)
    start += sum(skew[:row]) + (sym(core.y)-row)*jobs
    if row == 0: base, count = start, size
    else:
      base = (sym(core.y) < row).where(base, start)
      count = (sym(core.y) < row).where(count, size)
    row += 1
    while row < len(skew) and skew[row] == jobs and len(range(row, n, GRID_ROWS)) == width: row += 1
  return Index(base), Index(count)

def shard(*dims, skew=None):
  if not dims or any(type(n) is not int or n < 0 for n in dims): raise ValueError("shard expects nonnegative integer extents")
  if not prod(dims): return
  base, size = partition(prod(dims), skew=skew)
  for step in loop(size):
    idx = base + step
    if len(dims) == 1: yield idx
    else:
      stride, out = prod(dims), []
      for d in dims:
        stride //= d
        q = idx // stride if stride > 1 else idx
        out.append(q % d if out else q)
      yield tuple(out)

def grid_2d(mb, nb, *, step=(1, 1)):
  rm, rn = step
  if min(rm, rn, mb, nb) < 1 or mb % rm or nb % rn: raise ValueError("grid_2d requires complete per-worker blocks")
  def waves(n, width):
    full, tail = divmod(n, width)
    if full:
      for i in loop(full): yield i*width, width
    if tail: yield full*width, tail
  cols, rows = _trace().grid
  for m, h in waves(mb//rm, rows):
    for n, w in waves(nb//rn, cols):
      with on((core.x < w) & (core.y < h)):
        row = rect(0, core.y, w, 1, core.y % w, core.y, 0)
        col = rect(core.x, 0, 1, h, core.x, (core.x+1) % h, 1)
        yield (m+core.y)*rm, (n+core.x)*rn, row, col

def _allocate(spec,space,stages=None,at=None,*,output=False):
  if not isinstance(spec,Spec): raise TypeError("expected a tensor spec")
  spec.concrete({})
  if space is AddrSpace.REG:
    if spec.layout is not TILED or spec.dtype not in (F32,BF16,F16,I32):
      raise ValueError("registers require Tile or Row with f32, bf16, f16 or i32")
    return _dst(spec.shape,spec.dtype,at=at,stages=stages,pad=spec.pad)
  return _trace().alloc(space,spec.shape,spec.dtype,stages,at,spec.layout,output=output,pad=spec.pad)

def sram(spec, *, stages=None, at=None):
  return TileView(_allocate(spec,AddrSpace.LOCAL,stages,at))

def output(spec):
  if not isinstance(spec,Spec): raise TypeError("output expects a tensor spec")
  if _trace().level: raise ValueError("declare outputs at kernel scope")
  if spec.space is AddrSpace.LOCAL:
    v = _allocate(spec,AddrSpace.LOCAL,1)
    _trace().local_outputs.append(v.buf)
    return TileView(v)
  return TileView(_allocate(spec,AddrSpace.GLOBAL,1,output=True))

def scalar(x):
  if not isinstance(x,TileView) or not dtypes.is_int(x.dtype): raise TypeError("scalar requires a 32-bit SRAM integer")
  return Index(x._snapshot()._scalar())

def _transfer(src,dst,route=None,where=None):
  if isinstance(route, Send): route = Send(sym(route.to), sym(route.frm))
  if isinstance(route, Gather):
    # Predicate only the sender. A worker that sends nothing can still
    # be the rendezvous point for other workers, so it must wait too.
    dest = sym(route.to)
    route = Gather(dest if where is None else _predicate(where).where(dest,0))
    where = None
  _trace().emit(Copy(dst,src,route),where)

def load(src, *, route=None, stages=None):
  if not isinstance(src,TileView) or not src._view.buf.dram: raise TypeError("load requires DRAM")
  v = src._snapshot()
  dst = _trace().alloc(AddrSpace.LOCAL,v.shape,v.dtype,stages,layout=v.layout,pad=v.buf.pad,
                       value_range=v.buf.value_range if v.dtype is v.buf.dtype else None)
  _transfer(v,dst,route)
  return TileView(dst)

def copy(src,to,*,route=None,where=None):
  if route is None and where is None: raise TypeError("plain stores use dst[...] = value")
  if not isinstance(src,TileView) or not isinstance(to,TileView): raise TypeError("copy requires storage views")
  _transfer(src._snapshot(),to._snapshot(),route,where)

def _transpose_pad(p): return Pad(p.cols,p.rows,p.fill) if p else None

def _tileize(v): return v.layout is ROW_MAJOR and len(v.shape) == 4 and v.shape[-2] == 1 and v.shape[0] > 1

def _compute_dtype(dt):
  if dt in (*dtypes.bfps,BF16): return F32
  if dt is dtypes.fp8e4m3: return F16
  return dt

def _operand(x):
  if isinstance(x,_Fpu): x = x.result()
  if isinstance(x,TileView): return x._snapshot()
  if isinstance(x,(_Source,_Transpose)): return x
  raise TypeError("an FPU operand must be in SRAM, a register or a source bank")

def _shape(x):
  if isinstance(x,_Source): return x.shape
  return face_shape(x.view if isinstance(x,_Transpose) else x)

def _source(bank, x):
  tr = _trace()
  if isinstance(x,_Source):
    if bank != SRCA: raise TypeError("only SrcB can be moved to SrcA")
    tr.use(x,SRCB)
    return tr.source(Mov(SRCA,SRCB),bank,x.shape,x.dtype,x.pad)
  transpose = isinstance(x,_Transpose)
  v = as_faces(x.view if transpose else x)
  if transpose and bank == SRCB: return _source(SRCB,v).T
  if v.buf.l1: op = Unpack(bank-1,v,transpose=transpose)
  elif v.buf.dst and not transpose: op = Mov(bank,v)
  else: raise TypeError("stage DRAM with load() and transpose in SRAM")
  return tr.source(op,bank,face_shape(v),v.dtype,_transpose_pad(v.buf.pad) if transpose else v.buf.pad)

def src_a(x): return _source(SRCA,_operand(x))
def src_b(x): return _source(SRCB,_operand(x))

def _dst(shape,dtype,to=None,at=None,stages=None,pad=None):
  if len(shape) < 2 or shape[-1] != 16 or shape[-2] not in (1,2,4,8,16): raise ValueError(f"invalid Dst shape {shape}")
  if to is None: return _trace().alloc(AddrSpace.REG,shape,dtype,stages,at,pad=pad)
  if not to.buf.dst or to.shape != shape or to.dtype is not dtype or pad and not to.buf.pad: raise ValueError("incompatible register destination")
  return to

def _fill(dst,value):
  if dst.dtype is not dst.buf.dtype: raise ValueError("a reinterpreted Dst view is read-only")
  if type(value) not in (int,float): raise TypeError("full expects a scalar constant")
  if dtypes.is_int(dst.dtype) and (type(value) is not int or not -2**31 <= value < 2**31):
    raise ValueError("expected a signed integer fill")
  _trace().emit(Fill(dst,value,_trace().thread))

def full(spec,value,*,at=None,stages=None):
  dst = _allocate(spec,AddrSpace.REG,stages,at)
  _fill(dst,value)
  return Reg(dst)

def _move(x, *, dtype=None, to=None, at=None, stages=None, row=0, bcast=Broadcast.NONE, shape=None):
  tr = _trace()
  if not isinstance(x,_Source):
    transpose = isinstance(x,_Transpose)
    v = as_faces(x.view if transpose else x)
    if not v.buf.l1: raise TypeError("a register move needs SRAM or a source bank")
    tr.check(v)
    shape = shape or face_shape(v)
    if transpose and shape[-2] != 16: raise ValueError("transpose requires full faces")
    if transpose:
      # Transpose is applied on the SrcA path. Direct UNPACK_TO_DEST
      # with the transpose bit set corrupts multi-face BF16 transfers.
      if row or bcast: raise ValueError("materialize the transpose before broadcasting")
      x = _source(SRCA,x)
    elif row or bcast:
      # Moving both halves through SrcB preserves FP32 values exactly.
      if v.dtype is F32: v = _move(v)
      x = _source(SRCB,v)
    elif v.dtype in dtypes.bfps or v.dtype is dtypes.fp8e4m3 or dtype is not None and dtype is not v.dtype:
      if v.dtype is BF16 and dtype is F32 and prod(shape[:-2]) > 4:
        return _compute(LRef(_move(x),BF16).cast(F32),to=to,at=at,stages=stages)
      x = _source(SRCA,x)
    else:
      out = _dst(shape,v.dtype,to,at,stages,v.buf.pad)
      return tr.emit(Unpack(0,v,out))
  tr.use(x,x.bank)
  if x.bank == SRCA and (row or bcast): raise ValueError("broadcast needs SrcB")
  if x.pad and (bcast or row): raise ValueError("broadcast requires an unpadded source row")
  default = _compute_dtype(x.dtype) if x.dtype in (*dtypes.bfps,dtypes.fp8e4m3) else x.dtype
  shape = to.shape if to is not None else shape or x.shape
  if bcast & 2 and to is None and shape == x.shape: shape = (*shape[:-2],16,16)
  out = _dst(shape,dtype or default,to,at,stages,x.pad)
  n,r = prod(out.shape[:-2]),out.shape[-2]
  if (type(row) is not int or row < 0 or prod(x.shape[:-2]) not in (1,n) or
      row + (1 if bcast & 2 else r) > x.shape[-2] or x.bank == SRCA and out.shape != x.shape):
    raise ValueError(f"cannot move source {x.shape} at row {row} to {out.shape}")
  return tr.emit(Mov(out,x.bank,bcast=int(Broadcast(bcast)),row=row))

def _compute(expr, *, to=None, dtype=None, at=None, stages=None, shape=None):
  refs = [v for v in lane_refs(expr) if isinstance(v,View)]
  shapes = [face_shape(v) for v in refs]
  if to is not None: shape,dtype = to.shape,to.dtype
  if shape is None:
    shape = max(shapes,key=lambda s:prod(s[:-2]),default=(1,1,16))
    shape = (*shape[:-2],max((s[-2] for s in shapes),default=1),16)
  dtype = dtype or (F32 if expr.dtype is dtypes.bool else expr.dtype)
  pad = next((v.buf.pad for v in refs if v.buf.pad),None)
  operands = {}
  def promote(ref):
    v = ref.ref
    if not isinstance(v,View): return ref
    if v not in operands:
      _trace().check(v)
      x = _move(v,dtype=ref.dtype) if v.buf.l1 else v
      if prod(x.shape[:-2]) not in (1,prod(shape[:-2])): raise ValueError(f"incompatible tile counts {x.shape} and {shape}")
      if x.shape[-2] not in (1,shape[-2]): raise ValueError(f"incompatible row counts {x.shape} and {shape}")
      if x.shape[-2] == 1 and shape[-2] > 1:
        x = _move(_source(SRCB,x),bcast=Broadcast.ROW,shape=(*x.shape[:-2],shape[-2],16))
      operands[v] = LRef(x,x.dtype)
    return operands[v]
  if refs: expr,_ = bind_lane(expr,transform=promote)
  if dtypes.is_float(dtype) is not dtypes.is_float(expr.dtype): expr = expr.cast(dtype)
  dst = _dst(shape,dtype,to,at,stages,pad)
  return _trace().emit(Sfpu(dst,expr,thread=_trace().thread))

def reg(x, *, dtype=None, bcast=Broadcast.NONE, row=0, at=None, stages=None):
  if isinstance(x,_Fpu):
    if not (row or bcast) and dtype is None and at is None and stages is None: return x.result()
    x = x.result()
  if isinstance(x,Reg) and (bcast or row): x = src_b(x)
  if isinstance(x,(_Source,_Transpose)) or isinstance(x,TileView) and x._view.buf.l1 and x.numel != 1:
    return Reg(_move(_operand(x),dtype=dtype,bcast=bcast,row=row,at=at,stages=stages))
  if row or bcast: raise ValueError("broadcast needs a source operand")
  if not isinstance(x,LaneExpr): raise TypeError("reg expects a value. Use full(spec, value) for constants")
  return Reg(_compute(x._as_lane(),dtype=dtype,at=at,stages=stages))

def _write(dst,x):
  if type(x) in (int,float): _fill(dst,x)
  elif isinstance(x,_Fpu): x.issue(dst,accumulate=False)
  elif isinstance(x,(_Source,_Transpose)) or isinstance(x,TileView) and x._view.buf.l1 and x.numel != 1:
    _move(_operand(x),to=dst,dtype=dst.dtype)
  elif isinstance(x,LaneExpr): _compute(x._as_lane(),to=dst)
  else: raise TypeError("expected a register expression")

def _reduce(op, x, axis):
  if not isinstance(x,Reg): x = reg(x)
  v = x._snapshot()
  ndim = len(v.shape)
  axes = tuple(range(ndim)) if axis is None else (axis,) if type(axis) is int else tuple(axis)
  if not axes or any(type(a) is not int or not -ndim <= a < ndim for a in axes): raise ValueError("invalid reduction axes")
  selected = {a%ndim for a in axes}
  if len(selected) != len(axes): raise ValueError("duplicate reduction axes")
  # Preserve the grouping of surviving tile axes and keep reduced axes at size one.
  tiles = tuple(1 if i in selected else n for i,n in enumerate(v.shape[:-2]))
  row, col = ndim-2 in selected, ndim-1 in selected
  rows = 1 if row else v.shape[-2]
  shape = (*tiles,rows,16)
  pad = v.buf.pad
  if pad:
    valid = rows if row else pad.rows, 16 if col else pad.cols
    pad = None if valid == shape[-2:] else Pad(*valid)
  dst = _dst(shape,v.dtype,pad=pad)
  _trace().emit(Sfpu(dst,LRef(v,v.dtype),thread=_trace().thread,reduce=op,axis=tuple(sorted(selected))))
  return Reg(dst)

class _Fpu(LaneExpr):
  """Delay bank selection until we know whether Python used an accumulator."""
  __slots__ = ("op","a","b","phases","bcast","_result")
  dtype = F32

  def __init__(self,op,a,b,phases,bcast):
    if phases is not None and (type(phases) is not int or not 1 <= phases <= 4): raise ValueError("phases must be 1..4")
    self.op,self.a,self.b = op,_operand(a),_operand(b)
    self.phases,self.bcast,self._result = phases or 0,bcast,None

  def issue(self, dst=None, *, accumulate=True):
    tr = _trace()
    if self._result is not None: raise ValueError("an already materialized FPU result cannot be accumulated again")
    a,b = self.a,self.b
    # Check both snapshots even when the left operand reuses a live SrcB.
    for x in (a,b):
      if not isinstance(x,_Source): tr.check(x.view if isinstance(x,_Transpose) else x)
    if dst is None:
      ash,bsh = _shape(a),_shape(b)
      shape = (*bsh[:-2],*ash[:-2],bsh[-2],16) if self.op == "mm" else (1,1,16) if self.op == "pool" else ash
      dst = _dst(shape,F32)
      accumulate = False
    if not accumulate and self.op in ("mm","pool","mul"):
      _fill(dst,-float("inf") if self.op == "pool" else 0.)
      dst = replace(dst,stamp=tr.live[dst.buf])
    if isinstance(b,_Source): tr.use(b,SRCB)
    elif tr.last_b is None or tr.last_b != b:
      _source(SRCB,b)
      tr.last_b = b
    if isinstance(a,_Source): tr.use(a,SRCA)
    else: _source(SRCA,a)
    if self.op in ("mm","pool"):
      return tr.emit(Mvmul(dst,self.phases,bcast=self.bcast,pool=self.op == "pool"))
    return tr.emit(Elw(self.op,dst,accumulate,int(self.bcast),self.phases))

  def result(self):
    if self._result is None: self._result = self.issue()
    _trace().check(self._result)
    return Reg(self._result)

  def _as_lane(self): return self.result()._as_lane()

def mm(lhs,rhs,*,phases=None,bcast=False):
  if type(bcast) is not bool: raise TypeError("mm bcast must be bool")
  return _Fpu("mm",rhs,lhs,phases,bcast)

def gmpool(src,mask): return _Fpu("pool",src,mask,None,False)

def fpu(op,lhs,rhs,*,bcast=Broadcast.NONE,phases=None):
  if op not in ("add","sub","mul"): raise ValueError("fpu expects add, sub or mul")
  if op != "mul" and phases not in (None,1): raise ValueError("only mul has multiple fidelity phases")
  return _Fpu(op,lhs,rhs,phases,Broadcast(bcast))

def sfpmacro(x, words, *, templates=(), seqs=(), setup=(), store_format=0, span=1, spec=None):
  if not isinstance(x,Reg): raise TypeError("sfpmacro requires a register")
  v = x._snapshot()
  _trace().emit(SfpMacro(v,(v,),tuple(map(int,words)),tuple(map(int,templates)),tuple(seqs),
                         tuple(map(int,setup)),store_format,_trace().thread,span,spec._as_lane() if spec is not None else None))

def _value(x,shape=None):
  if isinstance(x,_Fpu): x = x.result()
  if isinstance(x,Reg): return x._snapshot()
  if isinstance(x,LaneExpr) and not isinstance(x,TileView):
    return _compute(x._as_lane(),shape=shape)
  return reg(x)._snapshot()

def _store(dst,x):
  if isinstance(x,TileView) and not isinstance(x,Reg):
    src = x._snapshot()
    if not (dst.buf.l1 and src.buf.l1): return _transfer(src,dst)
  shape = face_shape(dst) if isinstance(x,LaneExpr) and not isinstance(x,(TileView,_Fpu)) else None
  v = _value(x,shape)
  if dst.buf.l1: _pack(v,dst)
  else: _transfer(_pack(v,dtype=dst.dtype,layout=dst.layout,pad=dst.buf.pad),dst)

def pack(x,to=None,*,dtype=None,layout=None,stages=None,relu=False,add=False,mask=None,fill=None,where=None):
  if to is not None:
    if not isinstance(to,TileView) or not to._view.buf.l1: raise TypeError("pack destination must be SRAM")
    if dtype is not None or layout is not None or stages is not None: raise ValueError("dtype, layout and stages belong to the destination")
    if relu is False and add is False and mask is None and fill is None and where is None:
      raise TypeError("plain stores use dst[...] = value")
  elif where is not None or add is not False: raise ValueError("predication and accumulation need an existing SRAM destination")
  if isinstance(x,TileView) and not isinstance(x,Reg): raise TypeError("pack requires a register or lane expression")
  v = _value(x)
  out = _pack(v,None if to is None else to._snapshot(),dtype=dtype,layout=layout,stages=stages,
              relu=relu,add=add,mask=mask,fill=fill,where=where)
  if to is None: return TileView(out)

def _pack(x,to=None,*,dtype=None,layout=None,stages=None,relu=False,add=False,mask=None,fill=None,where=None,pad=None):
  if isinstance(add,Index): add = _predicate(add)
  elif type(add) is not bool: raise TypeError("pack add= requires bool or an index predicate")
  pad = (to.buf.pad if to is not None else pad) or x.buf.pad
  rows, cols = mask if mask is not None else (pad.rows, pad.cols) if pad else (16,16)
  if any(type(k) is not int or not 1 <= k <= 16 for k in (rows, cols)): raise ValueError("mask extents must be 1..16")
  rows, cols = int(rows), int(cols)
  if pad and (rows,cols) != (pad.rows,pad.cols): raise ValueError("mask conflicts with tile axes")
  if mask and (rows < x.shape[-2] or cols < 16): pad = Pad(min(rows, x.shape[-2]),cols)
  if to is None:
    if add is not False: raise ValueError("accumulation needs an existing L1 destination")
    shape, dtype = x.shape, dtype or x.dtype
    if dtype in dtypes.bfps:
      if shape[-2] != 16: raise ValueError("BFP requires full faces")
      shape = (*shape[:-2], 17 if dtype is dtypes.bfp8 else 9, 16)
    if layout is ROW_MAJOR: shape = (shape[-2], prod(shape[:-2]), 1, 16)
    to = _trace().alloc(AddrSpace.LOCAL, shape, dtype, stages, layout=layout or TILED, pad=pad)
  to = as_faces(to)
  if not to.buf.l1: raise TypeError("pack destination must be L1")
  if to.dtype is dtypes.fp8e4m3 and x.dtype in (F32, BF16): x = _compute(LRef(x,x.dtype),dtype=F16)
  if type(relu) is not bool and not (isinstance(relu, tuple) and len(relu) == 2 and relu[0] in ("min", "max")
                                    and type(relu[1]) in (int, float) and 0 <= relu[1] < float("inf")):
    raise ValueError('relu must be bool, ("min", threshold), or ("max", threshold) with a nonnegative threshold')
  if fill is None and not to.buf.pad: fill = 0.
  return _trace().emit(Pack(to, x, relu, add, cols, fill, rows), where)

def _bind_outputs(ir, local, body, pads):
  """A returned L1 place becomes a kernarg, with the exact mask of its producers."""
  from tinybh.kernel.verify import verify_memory
  masks = verify_memory(ir, body, local) if local else {}
  replacements = {b:replace(b,pad=pad) for b,pad in pads.items()}
  for i,b in enumerate(local):
    replacements[b] = replace(b,slot=len(ir.params)+i,at=None,depth=1,core_mask=masks[b],output=True,pad=pads.get(b))
  def rewrite(x):
    if isinstance(x, Buf): return replacements.get(x, x)
    if isinstance(x, (tuple, list)): return type(x)(map(rewrite, x))
    if is_dataclass(x) and not isinstance(x, DType):
      return replace(x, **{f.name:rewrite(getattr(x, f.name)) for f in fields(x)})
    return x
  return rewrite(replace(ir, params=ir.params + tuple(local)))

class KernelDef:
  def __init__(self, fxn:Callable, *, cores):
    self.fxn, self.cores = fxn, cores
    self.signature = Signature(fxn)
    self._ir_cache, self._cache = {}, {}

  def trace(self, *specs, **config) -> Kernel:
    specs = self.signature.bind(specs,config)
    key = (tuple(0 if type(x) is int else x for x in specs), tuple(sorted(config.items())))
    if key in self._ir_cache: return self._ir_cache[key]
    n = self.cores
    if isinstance(n, tuple):
      w, h = n
      if not (1 <= w <= grid().cols and 1 <= h <= GRID_ROWS): raise ValueError("invalid launch rectangle")
      n = (w-1)*GRID_ROWS + h
    else: w, h = max(1, n//GRID_ROWS), min(n, GRID_ROWS)
    if type(n) is not int or not 1 <= n <= grid().workers: raise ValueError("invalid worker count")
    tr = _Trace(n, len(specs))
    tr.grid, tr.partial = (w, h), w > 1 and h < GRID_ROWS
    args, params = [], []
    for slot, spec in enumerate(specs):
      if isinstance(spec, Spec):
        b = Buf(slot+1, spec.space, spec.dtype, spec.shape, spec.name or f"p{slot}", slot, layout=spec.layout,
                value_range=spec.value_range, core_mask=spec.core_mask, pad=spec.pad)
        params.append(b)
        args.append(TileView(tr.view(b)))
      elif type(spec) is int:
        params.append(Var(f"s{slot}", -2**31, 2**31-1, "param", slot=slot))
        args.append(Index(params[-1]))
      else: raise TypeError(f"invalid argument specification {spec!r}")
    token = _current.set(tr)
    try:
      result = self.fxn(*args, **config)
      if tr.level or tr.aborted: raise SyntaxError("cannot break or return from a traced loop")
      if w > 1 and h < GRID_ROWS: tr.body = [When(sym(core.y < h), tr.body)]
    finally: _current.reset(token)
    returned = () if result is None else result if isinstance(result, tuple) else (result,)
    if any(not isinstance(x,TileView) or x._view != x._view.buf.view() or x._view.buf not in tr.live for x in returned):
      raise ValueError("return whole, in-scope allocations")
    outputs = tuple(v._view.buf for v in returned)
    local = tr.local_outputs
    if len(set(outputs)) != len(outputs) or set(outputs) != set(tr.outputs + local):
      raise ValueError("return each output allocation exactly once")
    if not tr.body: raise SyntaxError("empty kernel")
    name = self.fxn.__name__
    body = resolve_precision(name, tr.body)
    pads = {}
    if any(isinstance(b,Buf) and b.pad for b in (*params,*tr.bufs)):
      from tinybh.kernel.padding import resolve_padding
      body, pads = resolve_padding(body, outputs)
    ir = Kernel(name, tuple(params + tr.outputs), n, bind_ssa(body), tuple(tr.bufs), outputs)
    if local or pads: ir = _bind_outputs(ir,local,body,pads)
    self._ir_cache[key] = ir
    return ir

  def build(self, *specs, l1_limit=L1_END, **config):
    ir = self.trace(*specs, **config)
    if not isinstance(l1_limit, int):
      l1_limit = tuple(l1_limit[:ir.cores])
      if len(l1_limit) == ir.cores and len(set(l1_limit)) == 1: l1_limit = l1_limit[0]
    key = (id(ir), l1_limit, bool(VIZ))
    if key not in self._cache: self._cache[key] = compile_tile_kernel(ir, l1_limit=l1_limit)
    return ir, self._cache[key]

  def compile(self, *specs, **config): return self.build(*specs, **config)[1]

  def assemble(self, *specs, l1_limit=L1_END, **config):
    return assemble_tile_kernel(self.trace(*specs, **config), l1_limit=l1_limit)

  def __call__(self, *args, **config):
    from tinybh.tensor import Tensor
    from tinybh.queue import CommandGraph, _capture
    if (graph := _capture.get()) is not None: return graph(self, *args, **config)
    if not any(isinstance(x, Tensor) for x in args): return self.compile(*args, **config)
    graph = CommandGraph()
    result = graph(self, *args, **config)
    if not graph.is_offline: graph.compile(outputs=result).run(wait=True)
    return result

def kernel(*, cores): return partial(KernelDef, cores=cores)
