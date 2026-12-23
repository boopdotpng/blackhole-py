"""Trace pure Python control flow and the ten hardware effects into memory SSA."""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, fields, is_dataclass, replace
from functools import partial
from math import prod
from typing import Callable
from tinybh.dtype import AddrSpace, DType, dtypes
from tinybh.helpers import TT_GRID, VIZ
from tinybh.hw import cfg, tensix as tt
from tinybh.hw.program import GRID_ROWS, Grid, L1_END
from tinybh.kernel.emit import assemble_tile_kernel, compile_tile_kernel
from tinybh.kernel.ir import (Barrier, Copy, Elw, Gather, Group, Kernel, LConst, LRef, LaneExpr, Loop, MATH, Mov, Mvmul, PACK,
                              Pack, SRCA, SRCB, Send, SfpMacro, Sfpu, Transpose, Unpack, When, ZeroDst, bind_ssa,
                              face_shape, lane_refs, resolve_precision)
from tinybh.kernel.sym import Const, Sym, Var, is_core_only, sym
from tinybh.kernel.view import Buf, Layout, Pad, Range, ROW_MAJOR, TILED, Tile, View, dimensions

Broadcast = tt.Broadcast
F32, BF16, F16, I32 = dtypes.f32, dtypes.bf16, dtypes.f16, dtypes.i32

@dataclass(frozen=True, slots=True)
class ArgSpec:
  shape: tuple[int, ...]
  dtype: DType = F32
  space: AddrSpace = AddrSpace.GLOBAL
  name: str = field(default="", compare=False)
  layout: Layout = TILED
  value_range: Range|None = None
  core_mask: int|None = None
  pad: Pad|None = None

  def __post_init__(self):
    shape, pad = dimensions(self.shape, self.layout, self.pad)
    object.__setattr__(self,"shape",shape)
    object.__setattr__(self,"pad",pad)

class TileView(View, LaneExpr):
  __slots__ = ()

  def _as_lane(self):
    if self.buf.dst: return LRef(self, self.dtype)
    if self.buf.l1: return LRef(self._scalar(), self.dtype)
    raise TypeError("SFPU requires Dst or a 32-bit L1 scalar")

  @property
  def flat(self): return self.reshape(-1, *self.shape[-3:])

  def permute(self, *order):
    return super().permute(tuple(order[0]) if len(order) == 1 and isinstance(order[0], (tuple, list)) else order)

  def read(self, dtype:DType):
    if self.buf.pad or not self.buf.dst or self.shape != self.buf.shape or self.shape[-2:] != (16, 16) or self.dtype is not self.buf.dtype:
      raise ValueError("select Dst read format on the full allocation before indexing")
    if dtype not in (F32, I32, BF16, F16) or dtype is self.dtype: raise ValueError("expected a different Dst format")
    n, rem = divmod(self.nbytes, 256 * dtype.itemsize)
    if rem: raise ValueError("Dst read must cover whole tiles")
    return replace(self, shape=(n, 16, 16), strides=(256, 16, 1), dtype=dtype)

  def bitcast(self, dtype):
    return LaneExpr.bitcast(self, dtype) if self.buf.dst else View.bitcast(self, dtype)

@dataclass(frozen=True, eq=False, slots=True)
class _Source:
  bank: int
  shape: tuple[int, ...]
  dtype: DType
  pad: Pad|None = None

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
    self.thread, self.level, self.counter = MATH, 0, 0
    self.aborted = self.probing = False

  def alloc(self, space, shape, dtype, d=1, at=None, layout=TILED, value_range=None, output=False, pad=None):
    shape, pad = dimensions(shape, layout, pad)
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
    return TileView(b, b.shape, Const(0), b.view().strides, b.dtype)

  def emit(self, op, where=None):
    for v in (*op.read_views, *op.write_views):
      if v.buf not in self.live: raise ValueError(f"block-local value {v.render()} used outside its scope")
      if self.live[v.buf] != v.stamp: raise ValueError(f"stale Dst {v.render()}: bind the updated result")
    self.body.append(op if where is None else When(_predicate(where), [op]))
    if op.write_views:
      v, = op.write_views
      if v.buf.dst:
        self.live[v.buf] += 1
        base = v.buf.view()
        return TileView(v.buf, base.shape, base.offset, base.strides, base.dtype, v.stamp + 1)
      return v

  def source(self, op, bank, shape, dtype, pad=None):
    self.emit(op)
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
    self.level += 1
    try: yield self.body
    except GeneratorExit:
      self.aborted = True
      raise
    finally:
      self.level -= 1
      if isolate: live.update((b, v) for b,v in self.live.items() if b.l1)
      else: live.update((b, self.live[b]) for b in live)
      self.body, self.banks, self.live = outer, banks, live

def _predicate(cond):
  if not isinstance(cond, Sym) or not cond.is_bool: raise TypeError("expected a symbolic predicate, use .eq() or .ne()")
  if any(v.kind == "scalar" for v in cond.vars()): raise ValueError("L1-dependent control is unsynchronized")
  return cond

def loop(start, stop=None, step=1):
  if stop is None: start, stop = 0, start
  if type(step) is not int or step == 0: raise ValueError("loop step must be a nonzero constant integer")
  start, stop = sym(start), sym(stop)
  if any(v.kind == "scalar" for v in start.vars() | stop.vars()): raise ValueError("L1-dependent loop bound")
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
      with tr.block() as first: yield start + v * step
    finally: tr.probing = False
    del tr.bufs[mark:]
    tr.counter = serial
  with tr.block() as body: yield start + v * step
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
    if not is_core_only(_predicate(target)): raise ValueError("on(mask) depends only on core coordinates")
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
    return self.x*tr.grid[1]+self.y if tr.partial else Var("core_id", 0, tr.cores - 1, "special")
  @property
  def x(self): return Var("core_x", 0, (_trace().cores-1) // GRID_ROWS, "special")
  @property
  def y(self): return Var("core_y", 0, min(_trace().cores-1, GRID_ROWS - 1), "special")

core = _Core()

def coord(x, y):
  x, y = sym(x), sym(y)
  valid = (x >= 0) & (y >= 0) & (y < GRID_ROWS) & (x*GRID_ROWS+y < _trace().cores)
  return valid.where((y + 2) * 64 + x + (x < 7).where(1, 3), 0xfff)

def rect(x0, y0, w, h, lead_x, lead_y, noc=0):
  if noc not in (0, 1): raise ValueError("expected NoC 0 or 1")
  x0, y0, w, h, x, y = map(sym, (x0, y0, w, h, lead_x, lead_y))
  return Group(w*h, (core.y-y0)*w + core.x-x0, (y-y0)*w + x-x0, coord(x, y),
               coord(x0, y0) + coord(x0+w-1, y0+h-1)*4096 + (noc << 24), noc=noc)

def all_cores(noc=1):
  if noc not in (0, 1): raise ValueError("expected NoC 0 or 1")
  if _trace().partial: return rect(0, 0, *_trace().grid, 0, 0, noc)
  return Group(Const(_trace().cores), core.id, Const(0), coord(0, 0), Const(cfg.RECT_ALL | (noc << 24)), "all", noc)

def barrier(group):
  if not isinstance(group, Group): raise TypeError("barrier expects rect(...) or all_cores()")
  _trace().emit(Barrier(group))

def axis(extent, role, *, skew=None):
  if role == "time": return loop(extent)
  if role == "tile":
    if type(extent) is not int or not 1 <= extent <= 16: raise ValueError("tile extent must be 1..16")
    return Tile(extent)
  if role != "core" or type(extent) is not int or extent < 0: raise ValueError("expected a nonnegative core extent")
  n = prod(_trace().grid) if _trace().partial else _trace().cores
  def split(i, jobs, width):
    q, r = divmod(jobs, width)
    return i*q + i.min(r), (i < r).where(q+1, q)
  if skew is None: return split(core.id, extent, n)
  if len(skew) != min(n, GRID_ROWS) or min(skew) < 0 or sum(skew) != extent: raise ValueError("invalid row skew")
  # Consecutive rows with identical partitions share one affine expression.
  row = 0
  while row < len(skew):
    width, jobs = len(range(row, n, GRID_ROWS)), skew[row]
    start, size = split(core.x, jobs, width)
    start += sum(skew[:row]) + (core.y-row)*jobs
    if row == 0: base, count = start, size
    else:
      base = (core.y < row).where(base, start)
      count = (core.y < row).where(count, size)
    row += 1
    while row < len(skew) and skew[row] == jobs and len(range(row, n, GRID_ROWS)) == width: row += 1
  return base, count

def shard(*dims, skew=None):
  if not dims or any(type(n) is not int or n < 0 for n in dims): raise ValueError("shard expects nonnegative integer extents")
  base, size = axis(prod(dims), "core", skew=skew)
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

def l1(shape, dtype=F32, *, d=None, at=None, layout=TILED):
  return _trace().alloc(AddrSpace.LOCAL, shape, dtype, d, at, layout)

def output(shape, dtype=F32, *, layout=TILED):
  return _trace().alloc(AddrSpace.GLOBAL, shape, dtype, layout=layout, output=True)

def scalar(x):
  if not isinstance(x, TileView) or not dtypes.is_int(x.dtype): raise TypeError("scalar requires a 32-bit L1 integer")
  return x._scalar()

def copy(src, to=None, route=None, *, d=None, where=None):
  if to is None:
    if not src.buf.dram: raise ValueError("only DRAM reads infer an L1 destination")
    to = _trace().alloc(AddrSpace.LOCAL, src.shape, src.dtype, d, layout=src.layout, value_range=src.buf.value_range if src.dtype is src.buf.dtype else None, pad=src.buf.pad)
  elif d is not None: raise ValueError("d belongs to the destination")
  if isinstance(route, Send): route = Send(sym(route.to), sym(route.frm))
  if isinstance(route, Gather):
    dest = sym(route.to)
    route = Gather(dest if route.where is None else _predicate(route.where).where(dest, 0))
  return _trace().emit(Copy(to, src, route), where)

def _transpose_pad(p): return Pad(p.cols, p.rows, p.fill) if p else None

def _source(bank, x, T):
  tr = _trace()
  if T and bank == SRCB: return B(x).T()  # Unpacker 1 ignores transpose
  if isinstance(x, _Source):
    if bank != SRCA or T: raise TypeError("expected A(b)")
    tr.use(x, SRCB)
    return tr.source(Mov(SRCA, SRCB), bank, x.shape, x.dtype, x.pad)
  if x.buf.l1: op = Unpack(bank-1, x, transpose=bool(T), tileize=_tileize(x))
  elif x.buf.dst and not T: op = Mov(bank, x)
  else: raise TypeError("A/B require L1 or an untransposed Dst")
  return tr.source(op, bank, face_shape(x), x.dtype, _transpose_pad(x.buf.pad) if T else x.buf.pad)

def A(x, *, T=False): return _source(SRCA, x, T)
def B(x, *, T=False): return _source(SRCB, x, T)
def _tileize(x): return x.layout is ROW_MAJOR and len(x.shape) == 4 and x.shape[-2] == 1 and x.shape[0] > 1

def _dst(shape, dtype, to, at=None, d=None, pad=None):
  shape, pad = dimensions(shape, pad=pad)
  if len(shape) < 2 or shape[-1] != 16 or not 1 <= shape[-2] <= 16: raise ValueError(f"invalid Dst shape {shape}")
  if to is None: return _trace().alloc(AddrSpace.REG, shape, dtype, d, at, pad=pad)
  if at is not None or d is not None: raise ValueError("placement belongs to the existing destination")
  if not to.buf.dst or to.shape != shape or to.dtype is not dtype or pad and not to.buf.pad: raise ValueError("incompatible Dst destination")
  return to

def empty(shape, dtype=F32, *, at=None, d=None):
  dst = _dst(shape.shape, shape.dtype, shape, at, d) if isinstance(shape, TileView) else _dst(tuple(shape), dtype, None, at, d)
  return _trace().emit(ZeroDst(dst))

def D(x, shape=None, dtype=None, *, to=None, bcast=Broadcast.NONE, row=0, at=None, d=None):
  tr = _trace()
  if isinstance(x, _Source):
    tr.use(x, x.bank)
    if x.bank == SRCA and (row or bcast): raise ValueError("broadcast needs SrcB")
    default = F32 if x.dtype in dtypes.bfps else F16 if x.dtype is dtypes.fp8e4m3 else x.dtype
    if x.pad and (bcast or row): raise ValueError("broadcast requires an unpadded source row")
    out = _dst(tuple(shape or (to.shape if to is not None else x.shape)), dtype or (to.dtype if to is not None else default), to, at, d, x.pad)
    n, r = prod(out.shape[:-2]), out.shape[-2]
    if (type(row) is not int or row < 0 or prod(x.shape[:-2]) not in (1, n) or
        row + (1 if bcast & 2 else r) > x.shape[-2] or x.bank == SRCA and out.shape != x.shape):
      raise ValueError(f"cannot move source {x.shape} at row {row} to {out.shape}")
    return tr.emit(Mov(out, x.bank, bcast=int(Broadcast(bcast)), row=row))
  if row or bcast: raise ValueError("broadcast needs SrcB")
  if isinstance(x, TileView) and x.buf.l1 and x.numel != 1:
    if x.dtype in dtypes.bfps: raise ValueError("unpack BFP via A or B before moving to Dst")
    if shape is not None and tuple(shape) != face_shape(x): raise ValueError("D(L1) preserves shape")
    out = _dst(face_shape(x), dtype or x.dtype, to, at, d, x.buf.pad)
    return tr.emit(Unpack(0, x, out, tileize=_tileize(x)))
  pad = None
  if isinstance(x, LaneExpr):
    expr = x._as_lane()
    refs = [v for v in lane_refs(expr) if isinstance(v, View)]
    pad = next((v.buf.pad for v in refs if v.buf.pad), None)
    if shape is None and refs and to is None: shape = max(refs, key=lambda v:v.numel).shape
    dtype = dtype or expr.dtype
  elif isinstance(x, (int, float)):
    dtype = dtype or (to.dtype if to is not None else F32)
    expr = LConst(x, dtype)
  else: raise TypeError("D requires L1, a source bank, a constant or a lane expression")
  if shape is None and to is not None: shape = to.shape
  if shape is None: raise ValueError("D needs a shape")
  out = _dst(tuple(shape), dtype, to, at, d, pad)
  return tr.emit(Sfpu(out, expr, thread=tr.thread))

def _reduce(op, x, axis, to):
  if not isinstance(x, TileView): x = D(x)
  if not x.buf.dst: raise TypeError("reduction needs Dst")
  axes = (1, 2) if axis is None else (axis,) if isinstance(axis, int) else tuple(axis)
  if axes not in ((2,), (1, 2), (0, 1, 2), (0,), (0, 2), (1,), (0, 1)): raise ValueError("invalid reduction axes")
  rows = x.shape[-2] if 1 not in axes or 2 in axes else 1
  shape = (1 if 0 in axes else prod(x.shape[:-2]), to.shape[-2] if 1 in axes and to is not None else rows, 16)
  pad = x.buf.pad
  if pad:
    valid = rows if 1 in axes else pad.rows, 16 if 2 in axes else pad.cols
    pad = None if valid == shape[-2:] else Pad(*valid)
  dst = _dst(shape, x.dtype, to, pad=pad)
  return _trace().emit(Sfpu(dst, x._as_lane(), thread=_trace().thread, reduce=op, axis=axes))

def _operands(a, b, p):
  _trace().use(a, SRCA)
  _trace().use(b, SRCB)
  if p is not None and (type(p) is not int or not 1 <= p <= 4): raise ValueError("fidelity p must be 1..4")
  return p or 0

def mm(acc, a, b, *, p=None, bcast=False):
  if type(bcast) is not bool: raise TypeError("mm bcast must be bool")
  return _trace().emit(Mvmul(acc, _operands(a, b, p), bcast=bcast))

def gmpool(acc, a, b):
  _operands(a, b, None)
  return _trace().emit(Mvmul(acc, pool=True))

def elw(op, a, b, *, acc=None, to=None, bcast=Broadcast.NONE, p=None):
  if op not in ("add", "sub", "mul"): raise ValueError("elw requires add, sub or mul")
  if op != "mul" and p not in (None, 1): raise ValueError("only mul has multiple fidelity phases")
  if acc is not None and to is not None and acc != to: raise ValueError("FPU accumulates in place")
  phases = _operands(a, b, p)
  target = acc if acc is not None else to
  dst = _dst(a.shape, target.dtype if target is not None else F32, target, pad=a.pad or b.pad)
  if op == "mul" and acc is None: dst = replace(dst, stamp=empty(dst).stamp)
  return _trace().emit(Elw(op, dst, acc is not None, int(Broadcast(bcast)), phases))

def sfpmacro(x, words, *, templates=(), seqs=(), setup=(), store_format=0, span=1, spec=None):
  if not x.buf.dst: raise TypeError("sfpmacro requires Dst")
  return _trace().emit(SfpMacro(x, (x,), tuple(map(int, words)), tuple(map(int, templates)), tuple(seqs),
                                tuple(map(int, setup)), store_format, _trace().thread, span, spec._as_lane() if spec is not None else None))

def pack(x, to=None, *, dtype=None, layout=None, d=None, relu=False, add=False, mask=None, fill=None, where=None):
  if not isinstance(x, TileView) or not x.buf.dst: raise TypeError("pack requires Dst")
  if isinstance(add, Sym): add = _predicate(add)
  elif type(add) is not bool: raise TypeError("pack add= requires bool or Sym")
  pad = (to.buf.pad if to is not None else None) or x.buf.pad
  rows, cols = mask if mask is not None else (pad.rows, pad.cols) if pad else (16,16)
  if any(type(k) not in (int,Tile) or not 1 <= k <= 16 for k in (rows, cols)): raise ValueError("mask extents must be 1..16")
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
    to = _trace().alloc(AddrSpace.LOCAL, shape, dtype, d, layout=layout or TILED, pad=pad)
  elif dtype is not None or layout is not None or d is not None: raise ValueError("dtype, layout and d belong to the destination")
  if not to.buf.l1: raise TypeError("pack destination must be L1")
  if to.dtype is dtypes.fp8e4m3 and x.dtype in (F32, BF16): x = D(x, dtype=F16)
  if type(relu) is not bool and not (isinstance(relu, tuple) and len(relu) == 2 and relu[0] in ("min", "max")
                                    and type(relu[1]) in (int, float) and 0 <= relu[1] < float("inf")):
    raise ValueError('relu must be bool, ("min", threshold), or ("max", threshold) with a nonnegative threshold')
  if fill is None and not to.buf.pad: fill = 0.
  return _trace().emit(Pack(to, x, relu, add, cols, fill, _tileize(to), rows), where)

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
    self._ir_cache, self._cache = {}, {}

  def trace(self, *specs, **config) -> Kernel:
    specs = tuple(ArgSpec(*x) if isinstance(x, tuple) else x for x in specs)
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
      if isinstance(spec, ArgSpec):
        b = Buf(slot+1, spec.space, spec.dtype, spec.shape, spec.name or f"p{slot}", slot, layout=spec.layout,
                value_range=spec.value_range, core_mask=spec.core_mask, pad=spec.pad)
        params.append(b)
        args.append(tr.view(b))
      elif type(spec) is int:
        params.append(Var(f"s{slot}", -2**31, 2**31-1, "param", slot=slot))
        args.append(params[-1])
      else: raise TypeError(f"invalid argument specification {spec!r}")
    token = _current.set(tr)
    try:
      result = self.fxn(*args, **config)
      if tr.level or tr.aborted: raise SyntaxError("cannot break or return from a traced loop")
      if w > 1 and h < GRID_ROWS: tr.body = [When(core.y < h, tr.body)]
    finally: _current.reset(token)
    returned = () if result is None else result if isinstance(result, tuple) else (result,)
    if any(not isinstance(v, TileView) or v.buf not in tr.live or v.shape != v.buf.shape or v.dtype is not v.buf.dtype
           or not v.is_contiguous() or v.offset != Const(0) for v in returned):
      raise ValueError("return whole, in-scope allocations")
    outputs = tuple(v.buf for v in returned)
    local = [b for b in outputs if b.l1 and not b.is_param]
    if len(set(outputs)) != len(outputs) or set(outputs) != set(tr.outputs + local):
      raise ValueError("return each output allocation exactly once")
    if any(b.depth not in (None, 1) or b.at is not None for b in local):
      raise ValueError("returned L1 uses graph placement and a single slot")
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
