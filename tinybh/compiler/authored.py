"""Author movement in program order and math as expressions over local tiles.

A block orders effects: reads, writes, packs, collectives, regions and carry.next.
Math is a hash-consed DAG of pure nodes that belongs to the block it was written
in. Lowering emits, at each effect, the nodes it needs, so math nothing reaches is
never emitted. Expressions with free axes stay in the DAG until a reduction binds
them. Only _Lower creates register tokens, assigns trace ids and opens regions.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, replace
from functools import cached_property
from itertools import count
from math import prod

from tinybh.arch import DST_F32_FACES
from tinybh.dtype import AddrSpace, DType, dtypes
from tinybh.helpers import VIZ
from tinybh.runtime import CommandGraph, get_card
from tinybh.runtime.abi import L1_END
from tinybh.runtime.buffer import ROW_MAJOR, TILED, Buffer
from tinybh.runtime.card import Workers
from tinybh.runtime.graph import Param, _capture
from tinybh.runtime.grid import Grid
from . import TT_KERNEL_CACHE, cached_emit, dsl, lower, sfpu
from .emit import launch_config
from .uir import const_name
from .ir import (PACK, UNPACK, Gather, KernelProgram, Lanes, MemRef, Multicast, Op, ProgramIndex, Region, Scalar, Send, Val, load_refs, node, opener_of,
                 param, val)


@dataclass(frozen=True, slots=True, eq=False)
class Axis(Val):
  length: Val = field(kw_only=True)


@dataclass(frozen=True)
class Span(dsl.BlockSpan):
  first: bool | Val
  last: bool | Val


@dataclass(frozen=True, eq=False)
class Expr:
  op: str
  src: tuple
  dst: Value | None
  opts: dict
  origin: str
  seq: int = 0  # program order, across effects and pure nodes


@dataclass(eq=False)
class Loop:
  index: Val
  bound: Val
  body: list[Expr | Loop | Branch]
  initial: tuple[MathOps, ...]
  arguments: tuple[Math, ...]
  origin: str
  scope: int
  backedge: tuple[MathOps, ...] = ()
  results: tuple[Math, ...] = ()


@dataclass(eq=False)
class Branch:
  pred: Val
  taken: list[Expr | Loop | Branch]
  scopes: list[int]
  other: list[Expr | Loop | Branch] | None = None


@dataclass(frozen=True)
class AuthoredProgram:
  name: str
  grid: Grid
  cores: int
  inputs: tuple[Memory, ...]
  outputs: tuple[Memory, ...]
  body: tuple[Expr | Loop | Branch, ...]
  nodes: dict[int, Expr]  # pure math by result id, each with the scope of the block that wrote it
  scopes: dict[int, int]
  params: tuple[tuple[str, int, int], ...] = ()


@contextmanager
def _using(t):
  token = dsl._current.set(t)
  try: yield
  finally: dsl._current.reset(token)


def _axes(x):
  if isinstance(x, Axis): return frozenset((x.arg,))
  if isinstance(x, Value): return x.axes
  if isinstance(x, Val): return _axes(x.src)
  if isinstance(x, dsl.CoreGroup): return _axes((x.bounds, x.root))
  if isinstance(x, slice): return _axes((x.start, x.stop))
  if isinstance(x, dict): return _axes(tuple(x.values()))
  if isinstance(x, (tuple, list)): return frozenset().union(*map(_axes, x))
  return frozenset()


def _explicit(op, *args):
  if _axes(args): raise ValueError(f"{op} touches a lazy axis. Use 'for i in g.loop(n)' for movement and control flow")


@dataclass(frozen=True, eq=False, repr=False)
class Value:
  g: GraphBuilder | None
  ref: MemRef
  axes: frozenset = frozenset()
  transpose: bool = False

  def __repr__(self): return f"{type(self).__name__}<{self.dtype.name}>{self.shape}"

  def __getattr__(self, name):
    if hasattr(MemRef, name): return getattr(self.ref, name)
    raise AttributeError(name)

  def __bool__(self): raise TypeError("use g.when(pred) or pred.where(a, b) with symbolic values")

  def __getitem__(self, key):
    if key is Ellipsis: return self
    with _using(self.g.context): ref = dsl._index(self.ref, self.g._fit_key(self.ref, key))
    return replace(self, ref=ref, axes=self.axes | _axes(key))

  def __iter__(self):
    if len(self.shape) <= 2: raise TypeError("iteration requires a leading dimension")
    return (self[i] for i in range(self.shape[0]))

  def __setitem__(self, key, x):
    dst = self[key]
    x = _Accumulate(self.g._bind(x.value)) if isinstance(x, _Accumulate) else self.g._bind(x)
    _explicit("write", x, dst)
    if isinstance(x, _Accumulate):
      if dst.dtype is dtypes.f16:
        raise ValueError("FP16 Pack_L1_Acc can produce NaNs on Blackhole. Use explicit .pack(to=..., add=...) to opt in")
      x.value.pack(to=dst, add=self.g._accumulate(dst))
    elif isinstance(self, L1): x.pack(to=dst)
    elif isinstance(self, DRAM):
      if isinstance(x, Math) or x.transpose or x.dtype is not dst.dtype: x = x.pack(dst.dtype)
      self.g._emit("write", (x, dst))
    else: raise TypeError("math values are immutable")


class Memory(Value):
  def view(self, *shape):
    if self.pitch != 1 or self.row_pitch: raise ValueError("view needs contiguous L1 or DRAM")
    s = self.ref.buffer().view(*shape)
    # Offsets are in faces. Keep the byte address when the face height changes.
    if self.rows % s.face[0] and (self.offset.op != "const" or self.offset.arg * self.rows % s.face[0]):
      raise ValueError("view changes the alignment of a slice")
    offset = self.offset if self.rows == s.face[0] else self.offset * self.rows // s.face[0]
    return replace(self, ref=replace(self.ref, tiles=s.tiles, rows=s.face[0], block=s.block, offset=offset))

  def mcast(self, **kw): return self.g._move("multicast", self, **kw)
  multicast = mcast


class DRAM(Memory):
  def read(self, *, depth=None): return self.g._move("read", self, depth=depth)


def _method(name):
  def call(self, *args, **kw): return _lane(name, self, *args, **kw)
  return call


class MathOps(Value):
  """Pure math, written as methods with tinygrad's names: (a + b).exp(), x.maximum(y), x.sum(over=bh.cols), x.cast(dtypes.i32),
  pred.where(a, b), a @ b. Nothing runs where it is written. An effect that needs it emits it."""
  __add__, __sub__, __mul__, __truediv__, __rsub__, __rtruediv__ = map(
    _method, ("__add__", "__sub__", "__mul__", "__truediv__", "__rsub__", "__rtruediv__"))
  __rmul__ = __mul__
  __neg__, __abs__, __invert__ = map(_method, ("__neg__", "__abs__", "__invert__"))
  __lt__, __le__, __gt__, __ge__, __eq__, __ne__ = map(_method, ("__lt__", "__le__", "__gt__", "__ge__", "__eq__", "__ne__"))
  __or__, __xor__, __lshift__, __rshift__ = map(_method, ("__or__", "__xor__", "__lshift__", "__rshift__"))
  __ror__, __rxor__ = __or__, __xor__
  def __and__(self, x): return _Guard(x, self) if isinstance(x, Val) else _lane("__and__", self, x)
  __rand__ = __and__
  def __radd__(self, x): return self if type(x) is int and x == 0 else self + x

  def where(self, x, y): return _lane("where", self, x, y)
  def sum(self, over=None): return _reduce("sum", self, over)
  def max(self, over=None): return _reduce("max", self, over)

  def bcast(self, *, row=None, col=None):
    shape = self.shape if row is None else (*self.shape[:-2], max(self.shape[-2], 16), self.shape[-1])
    return _math("bcast", (self,), shape, _dtype(self), row=row, col=col)

  def matmul(self, other, *, T=False, fidelity=None):  # noqa: N803
    """The FPU product self @ other of two L1 values, in Dst. T=True transposes other. `acc + a @ b` accumulates into acc."""
    if not isinstance(self, L1) or not isinstance(other, L1) or self.transpose:
      raise TypeError("matmul multiplies L1 values: pack math operands first, and transpose only the right one")
    return _math("mma", (self, other), (self.rows * self.faces, 16 * other.faces), T=T ^ other.transpose, fidelity=fidelity)
  def __matmul__(self, other): return self.matmul(other)

  def _elementwise(self, name, other, **opts):
    if not isinstance(self, L1) or not isinstance(other, L1): raise TypeError(f"{name} takes L1 values: pack math operands first")
    if self.shape != other.shape or self.rows != 16: raise ValueError(f"{name} expects matching full faces")
    # Only SrcA can be read transposed. A difference reads its left operand there; a sum or product may read either one there.
    left, right = (other, self) if name == "elwsub" or self.transpose else (self, other)
    if left.transpose: raise ValueError(f"{name} can transpose one operand" + (", the left one: a.T.elwsub(b)" if name == "elwsub" else ""))
    return _math(name, (left, right), self.shape, T=right.transpose, **opts)

  def elwadd(self, other):
    """The FPU elementwise sum of two L1 values with full faces, in Dst. One operand may be transposed: a.elwadd(b.T). Its operands pass
    through SrcA and SrcB, so FP32 inputs are read at TF32 precision, and it runs at L1 bandwidth. `a + b` is the SFPU add, at FP32."""
    return self._elementwise("elwadd", other)

  def elwsub(self, other):
    """The FPU elementwise difference self - other of two L1 values with full faces, in Dst. Only self may be transposed: a.T.elwsub(b)."""
    return self._elementwise("elwsub", other)

  def elwmul(self, other, *, fidelity=None):
    """The FPU elementwise product of two L1 values with full faces, in Dst. One operand may be transposed. Like matmul it multiplies in
    fidelity phases (each adds mantissa bits and costs a pass; None runs what the dtypes need), and `acc + a.elwmul(b)` accumulates into acc."""
    return self._elementwise("elwmul", other, fidelity=fidelity)

  def pack(self, dtype=None, *, to=None, add=None, round=None, relu=False, layout=TILED, depth=1):  # noqa: A002
    g = to.g if to is not None else self.g
    if g is None: raise TypeError(f"{self!r} is in no graph yet: combine it with a graph value, or pack it to a buffer")
    x = g._bind(self)
    _explicit("pack", x, to, add)
    out = to if to is not None else g._new(L1, x.shape, dtype or _dtype(x))
    if to is None: out = replace(out, ref=replace(out.ref, row_major=layout is ROW_MAJOR, depth=depth))
    g._emit("pack", (x,), out, dtype=dtype, to=to, add=add, round=round, relu=relu, layout=layout, depth=depth)
    return out


for _name in (*dsl.MATH_APPROX, *dsl.MATH_EXACT, "log", "maximum", "minimum", "cast", "bitcast", "trunc", "eval", "stoch_round"):
  setattr(MathOps, _name, _method(_name))


class Math(MathOps): pass


@dataclass(frozen=True, eq=False, repr=False)
class Free(MathOps):
  """Math that touches no graph value yet, such as bh.zeros(shape). It joins the graph of the first value or effect it meets."""
  op: str = ""
  src: tuple = ()
  opts: tuple = ()


class Lane(sfpu.LaneExpr):
  """A lane expression with no shape of its own, such as bh.lane_row(). It takes the shape of the math it meets."""
  __slots__ = ("lane",)
  def __init__(self, lane): self.lane = lane
  @property
  def dtype(self): return self.lane.dtype
  def _as_lane(self): return self.lane
  def __repr__(self): return f"Lane({self.lane})"
  def where(self, x, y): return _lane("where", self, x, y)
  def maximum(self, x): return _lane("maximum", self, x)
  def minimum(self, x): return _lane("minimum", self, x)
  def __and__(self, x): return _Guard(x, self) if isinstance(x, Val) else self._wrapped("__and__", x)
  def __rand__(self, x): return _Guard(x, self) if isinstance(x, Val) else self._wrapped("__rand__", x)

  def _wrapped(self, name, *args):
    r = getattr(sfpu.LaneExpr, name)(self, *args)
    return Lane(r) if isinstance(r, sfpu.LaneExpr) and not isinstance(r, Lane) else r


for _name in ("__add__", "__radd__", "__sub__", "__rsub__", "__mul__", "__rmul__", "__or__", "__ror__", "__xor__", "__rxor__", "__lt__", "__gt__",
              "__le__", "__ge__", "__eq__", "__ne__", "__lshift__", "__rshift__", "__neg__", "__invert__", "__abs__", "__truediv__",
              "__rtruediv__", "cast", "bitcast", "trunc", "stoch_round"):
  setattr(Lane, _name, (lambda name: lambda self, *args: self._wrapped(name, *args))(_name))


@dataclass(frozen=True)
class _Accumulate:
  value: MathOps


class L1(MathOps, Memory):
  def __iadd__(self, x): return _Accumulate(x)

  @property
  def T(self): return replace(self, transpose=not self.transpose)
  def send(self, **kw): return self.g._move("send", self, **kw)
  def gather(self, **kw): return self.g._move("gather", self, **kw)
  def exchange(self): return self.g._move("exchange", self)

  def scalar(self, index=0):
    """Load one i32/u32 element into an RV32 scalar of unknown range. Indexing a buffer axis with it clamps it to the axis."""
    _explicit("scalar", self, index)
    if self.dtype not in (dtypes.i32, dtypes.u32): raise TypeError("scalar expects an i32/u32 L1 tile")
    if self.transpose or self.row_major: raise TypeError("scalar expects a tiled L1 value")
    limit = self.faces * self.rows * 16
    idx = self.g._fit(val(index), limit - 1)
    if idx.vmin < 0 or idx.vmax >= limit: raise IndexError(f"scalar index [{idx.vmin}, {idx.vmax}] outside [0, {limit})")
    return node("load_l1", (idx,), self, -(1 << 31), (1 << 31) - 1)


_BIG, _HALF = 1 << 40, 1 << 30


def _walk(v):
  yield v
  for s in v.src: yield from _walk(s)


def _has(v, p): return any(x is p for x in _walk(v))


def _solve(ctx, x, p, lo, hi):
  """The range of param p that keeps x in [lo, hi] for every value of the rest of x. None unless x is monotone in one p."""
  if x is p: return max(lo, -(1 << 31)), min(hi, (1 << 31) - 1)
  if x.op in ("add", "sub"):
    a, b = x.src
    if _has(a, p) == _has(b, p): return None
    if x.op == "add":
      y, (olo, ohi) = (a, ctx.refined_bounds(b)) if _has(a, p) else (b, ctx.refined_bounds(a))
      return _solve(ctx, y, p, lo - olo, hi - ohi)
    if _has(a, p):
      olo, ohi = ctx.refined_bounds(b)
      return _solve(ctx, a, p, lo + ohi, hi + olo)
    olo, ohi = ctx.refined_bounds(a)
    return _solve(ctx, b, p, ohi - hi, olo - lo)
  if x.op == "mul":
    a, b = x.src
    y, c = (a, b.arg) if b.op == "const" else (b, a.arg) if a.op == "const" else (None, 0)
    return _solve(ctx, y, p, -(-lo // c), hi // c) if c > 0 else None
  if x.op == "div" and x.src[1].op == "const" and x.src[1].arg > 0:
    c = x.src[1].arg
    return _solve(ctx, x.src[0], p, lo * c, hi * c + c - 1)
  return None


def _dtype(x):
  return dtypes.f32 if isinstance(x, L1) and x.dtype not in (dtypes.i32, dtypes.u32) else x.dtype


class Carry:
  def __init__(self, values, g):
    self._values, self._next, self._g = values, None, g

  def __getattr__(self, name):
    try: return self._values[name]
    except KeyError: raise AttributeError(name) from None

  @property
  def result(self): return self._values

  def next(self, **updates):
    if self._next is not None or updates.keys() != self._values.keys():
      raise ValueError("carry.next must set each carried value exactly once")
    _explicit("carry.next", updates)
    self._next = tuple(self._g._bind(updates[k]) for k in self._values)
    # An effect: the math of the next values is emitted here, in program order.
    self._g._emit("next", self._next)


# **** math without a builder: graph nodes where a graph value takes part, free values where none does ****

def _graph(xs):
  for x in xs:
    if isinstance(x, Value) and x.g is not None: return x.g
    if isinstance(x, (tuple, list)) and (g := _graph(x)) is not None: return g
  return None


def _math(op, src, shape, dtype=dtypes.f32, **opts):
  if (g := _graph(src)) is not None: return g._math(op, tuple(g._bind(x, lanes=op == "lane") for x in src), shape, dtype, **opts)
  s = dsl._allocation(shape, dtype)
  return Free(None, MemRef(-1, "Free", s.tiles, s.dtype, s.face[0], valid=s.valid, block=s.block), op=op, src=tuple(src), opts=tuple(opts.items()))


def _lane(name, *args, **kw):
  xs = [x for x in args if isinstance(x, MathOps)]
  if not xs:
    lanes = [x.lane if isinstance(x, Lane) else x for x in args]
    if name in ("where", "maximum", "minimum"): r = getattr(sfpu, name)(*lanes)
    elif name.startswith("sfpu."): r = getattr(sfpu, name[5:])(*lanes, **kw)
    else: r = getattr(lanes[0], name)(*lanes[1:], **kw)
    return Lane(r) if isinstance(r, sfpu.LaneExpr) else r
  if {x.rows for x in xs} == {1, 16}:
    args = tuple(x.bcast(row=0) if isinstance(x, MathOps) and x.rows == 1 else x for x in args)
    xs = [x for x in args if isinstance(x, MathOps)]
  # Use the SFPU's own promotion rules, including scalar branches of where.
  lanes = [sfpu.LParam(i, _dtype(x)) if isinstance(x, MathOps) else x.lane if isinstance(x, Lane) else x for i, x in enumerate(args)]
  if name in ("where", "maximum", "minimum"): dtype = getattr(sfpu, name)(*lanes).dtype
  elif name.startswith("sfpu."): dtype = getattr(sfpu, name[5:])(*lanes, **kw).dtype
  elif name.startswith("__") or name in ("cast", "bitcast"): dtype = getattr(lanes[0], name)(*lanes[1:]).dtype
  else: dtype = _dtype(xs[0])
  return _math("lane", args, max(xs, key=lambda x: x.faces).shape, dtype, name=name, **kw)


def _reduce(op, x, over):
  if isinstance(over, Axis):
    if over.arg not in x.axes: raise ValueError("reduction axis does not occur in the expression")
    return x.g._math("fold", (x,), x.shape, _dtype(x), axes=x.axes - {over.arg}, axis=over, kind=op)
  shape = x.shape
  if over is None: shape = (1, 16)
  elif over == dsl.rows and x.rows != 1:
    shape = (*x.shape[:-2], *((x.shape[-2] // 16,) if x.shape[-2] > 16 else ()), 1, x.shape[-1])
  return _math("reduce", (x,), shape, _dtype(x), kind=op, over=over)


def _select(p, x, y):
  """Select per worker on a scalar predicate: the graph branches, and each arm computes only its own math."""
  if isinstance(x, (int, float)): x = full(y.shape, x)
  if isinstance(y, (int, float)): y = full(x.shape, y)
  if not isinstance(x, MathOps) or not isinstance(y, MathOps): raise TypeError("a scalar where selects math values or numbers")
  if x.shape != y.shape or _dtype(x) is not _dtype(y): raise ValueError("scalar where needs matching shapes and dtypes")
  return _math("select", (val(p), x, y), x.shape, _dtype(x))


MathOps._select = Lane._select = staticmethod(_select)


@dataclass(frozen=True)
class _Guard:
  """A scalar predicate and a lane predicate: (kt == qt) & (bh.lane_row() < bh.lane_col())."""
  scalar: Val
  lane: Lane | MathOps

  def where(self, x, y): return self.scalar.where(self.lane.where(x, y), y)


# **** sources and constants. bh.zeros and the rest dispatch: inside an old DSL trace they keep their old meaning ****

def _old(): return dsl._current.get(None) is not None


def zeros(shape, dtype: DType = dtypes.f32):
  """Zeros of `shape`. In a graph kernel this is pure math. Inside a @dsl.kernel trace it is a zeroed accumulator."""
  return dsl.zeros(shape, dtype) if _old() else _math("zero", (), shape, dtype)


def full(shape, value: float, dtype: DType = dtypes.f32):
  return dsl.full(shape, value, dtype) if _old() else zeros(shape, dtype) + value


def splat(v, shape=(1, 16)):
  """An i32 value holding the RV32 scalar `v` in every lane."""
  return dsl.splat(v, shape) if _old() else _math("splat", (val(v),), shape, dtypes.i32)


def stack(*values):
  """Stack matching math values along a new leading axis."""
  if _old(): return dsl.stack(*values)
  if not values or any(not isinstance(x, MathOps) for x in values): raise TypeError("stack expects math values")
  x = values[0]
  if any(v.shape != x.shape or v.rows != x.rows or _dtype(v) is not _dtype(x) for v in values): raise ValueError("stack needs matching values")
  return _math("stack", values, (len(values), *x.shape), _dtype(x))


def const(value, name: str, dtype: DType = dtypes.f32):
  """A constant with a name. Math reads it as the plain value; UIR shows the name, and the value once in its `consts` header."""
  if type(value) not in (int, float, bool): raise TypeError("const expects a Python number")
  return Lane(sfpu.LConst(float(value) if dtypes.is_float(dtype) else value, dtype, const_name(name)))


def lane(): return dsl.lane() if _old() else Lane(sfpu.lane())
def lane_row(): return dsl.lane_row() if _old() else Lane(sfpu.lane_row())
def lane_col(): return dsl.lane_col() if _old() else Lane(sfpu.lane_col())


def where(p, x, y):
  if not _old() and any(isinstance(v, (MathOps, Lane, _Guard)) for v in (p, x, y)): raise TypeError("in a graph kernel, write pred.where(x, y)")
  return dsl.where(p, x, y)


class _Sfpu:
  """The raw SFPU intrinsics of compiler/sfpu.py: bh.sfpu.exexp(x), bh.sfpu.lut6(x, slopes, offsets)."""
  def __getattr__(self, name):
    fn = getattr(sfpu, name)
    if not callable(fn) or isinstance(fn, type): return fn
    def intrinsic(*args, **kw): return getattr(dsl.sfpu, name)(*args, **kw) if _old() else _lane(f"sfpu.{name}", *args, **kw)
    return intrinsic


sfpu_ops = _Sfpu()


def _function(name):
  old = getattr(dsl, name)
  def fn(x, *args, **kw):
    if not _old() and isinstance(x, (MathOps, Lane)): raise TypeError(f"in a graph kernel, write x.{name}(...)")
    return old(x, *args, **kw)
  fn.__name__, fn.__doc__ = name, old.__doc__
  return fn


recip, exp, exp2, rsqrt, sigmoid, silu, tanh, gelu, log2, sqrt, log, maximum, minimum = map(
  _function, (*dsl.MATH_APPROX, *dsl.MATH_EXACT, "log", "maximum", "minimum"))


class GraphBuilder:
  """Build a concrete worker program. Inputs in declaration order form the launch ABI."""
  def __init__(self, name, *, grid=None, cores=None, bounds=None, exact=True):
    self.name, self.workers = name, cores
    self.grid, self.cores = launch_config(grid, cores)
    self.context = dsl.Trace(self.grid, self.cores)  # topology and index bounds only
    self.inputs, self.body, self.params, self._bounds = [], [], [], dict(bounds or {})
    self.nodes, self.scopes, self._cons, self._version = {}, {}, {}, Counter()
    self._depth, self._scope, self._fresh, self._seq = 0, 0, 1, count()
    self._iterations, self._written, self._allocated = [], set(), {}
    self.narrow = {}  # param name -> [lo, hi] its indices need. The build traces again with these bounds.
    self.exact, self.provisional = exact, False

  @cached_property
  def core(self):
    with _using(self.context):
      group = _AllCores(dsl.core.all.root, dsl.core.all.noc, (), self.cores)
      return _Core(self.cores, self.grid, dsl.core.id, dsl.core.x, dsl.core.y, dsl.core.row, dsl.core.col, group)

  def _new(self, cls, shape, dtype=None, axes=frozenset()):
    s = dsl._allocation(shape.ref if isinstance(shape, Value) else shape, dtype)
    ref = self.context.new(cls.__name__, s.tiles, s.dtype, s.face[0], block=s.block, valid=s.valid)
    return cls(self, ref, axes)

  def input(self, spec, dtype=None):
    if self._depth: raise ValueError("declare inputs outside control flow")
    if isinstance(spec, Buffer): spec = spec.concrete({})
    cls = L1 if isinstance(spec, Buffer) and spec.space is AddrSpace.LOCAL else DRAM
    x = self._new(cls, spec, dtype)
    self.inputs.append(x)
    return x

  def param(self, name, lo=-(1 << 31), hi=1 << 31):
    """A launch scalar in [lo, hi), passed by keyword: k(*buffers, name=value). bh.kernel narrows the bounds to every buffer
    axis the param indexes, and the launch checks the value on the host."""
    if self._depth: raise ValueError("declare params outside control flow")
    if not isinstance(name, str) or any(n == name for n, _, _ in self.params): raise ValueError(f"invalid or duplicate param {name!r}")
    if type(lo) is not int or type(hi) is not int or lo < -(1 << 31) or hi > 1 << 31: raise ValueError("param bounds must be RV32 integers")
    hi -= 1
    if (b := self._bounds.get(name)) is not None: lo, hi = max(lo, b[0]), min(hi, b[1])
    if lo > hi: raise ValueError(f"{name}: empty param bounds [{lo}, {hi}]")
    self.params.append((name, lo, hi))
    if not self.exact and (lo < -_HALF or hi >= _HALF):
      # While bounds are inferred, half the range lets `p + 1` trace. The last trace has the full range.
      lo, hi, self.provisional = max(lo, -_HALF), min(hi, _HALF - 1), True
    return param(len(self.params) - 1, name, lo, hi)

  def dram(self, shape, dtype=None):
    if self._depth: raise ValueError("declare outputs outside control flow")
    return self._emit("dram", (), self._new(DRAM, shape, dtype))

  def l1(self, shape, dtype=None): return self._emit("l1", (), self._new(L1, shape, dtype))

  def _accumulate(self, dst):
    def depends(v, index):
      return v is index or any(depends(x, index) for x in v.src)
    if not self._iterations: return None
    if dst.id in self._written or any(x.id == dst.id for x in self.inputs): return True
    # Ignore dimensions enumerating distinct output slices and loops outside
    # the allocation. Only the remaining iterations revisit the same tile.
    add = None
    for index, start in self._iterations[self._allocated.get(dst.id, 0):]:
      if index is None: return start > 0
      if not depends(dst.offset, index):
        add = start > 0
        if index.vmax: break
    return add

  def _emit(self, op, src, dst=None, **opts):
    for x in (*src, dst, opts.get("to")):
      if isinstance(x, Value) and x.g is not self: raise ValueError("value belongs to another graph")
    if op == "l1": self._allocated[dst.id] = len(self._iterations)
    if op == "pack":
      self._written.add(dst.id)
      if opts["to"] is not None: self._version[dst.id] += 1
    self.body.append(Expr(op, src, dst, opts, dsl._origin(), next(self._seq)))
    return dst

  def _move(self, op, x, **kw):
    _explicit(op, x, kw)
    if x.transpose: raise ValueError("transpose is a math operation")
    shape = (kw["count"], *x.shape) if op == "gather" else x.shape
    return self._emit(op, (x,), self._new(L1, shape, x.dtype), **kw)

  def _math(self, op, src, shape, dtype=dtypes.f32, axes=None, **opts):
    """A pure node. Identical math written in the same block, over the same L1 contents, is one node."""
    for x in src:
      if isinstance(x, Value) and x.g is not self: raise ValueError("value belongs to another graph")
    key = self._scope, op, self._key(src), self._key(opts), self._key(shape), dtype
    if (x := self._cons.get(key)) is None:
      x = self._cons[key] = self._new(Math, shape, dtype, _axes((src, opts)) if axes is None else axes)
      self.nodes[x.id], self.scopes[x.id] = Expr(op, src, x, opts, dsl._origin(), next(self._seq)), self._scope
    return x

  def _key(self, x):
    if isinstance(x, Value):
      r = x.ref
      # An L1 value is read when its node runs. A pack into it starts a new version, so earlier reads stay distinct.
      return type(x), r.id, id(r.offset), r.tiles, r.rows, r.block, r.pitch, r.row_pitch, x.transpose, self._version[r.id]
    if isinstance(x, (tuple, list)): return type(x), tuple(map(self._key, x))
    if isinstance(x, dict): return tuple((k, self._key(v)) for k, v in x.items())
    if isinstance(x, float): return float, x.hex()
    if x is None or isinstance(x, (int, str, DType)): return type(x), x
    if isinstance(x, sfpu.LaneExpr): return type(x), tuple(self._key(getattr(x, f.name)) for f in fields(x))
    return type(x), id(x)  # kept alive by the node that holds it

  def _bind(self, x, lanes=True):
    """Bring free math (bh.zeros, ...) into this graph. A shapeless lane expression only enters as an operand of lane math."""
    if isinstance(x, Free): return self._math(x.op, tuple(self._bind(v, x.op == "lane") for v in x.src), x.shape, x.dtype, **dict(x.opts))
    if isinstance(x, Lane):
      if not lanes: raise TypeError(f"{x} takes its shape from the math it meets: combine it with a value first")
      return x.lane
    if isinstance(x, Value) and x.g is not self: raise ValueError("value belongs to another graph")
    return x

  rect = staticmethod(dsl.rect)

  def _fit_key(self, ref, key):
    keys = key if isinstance(key, tuple) else (key,)
    out = []
    for n, k in zip(ref.tiles, keys):
      if isinstance(k, dsl.BlockSpan): k = slice(k.start, k.stop)
      if isinstance(k, slice) and isinstance(k.start, Val) and k.step in (None, 1):
        size = val((n if k.stop is None else k.stop) - k.start)
        if size.vmin == size.vmax > 0 and (start := self._fit(k.start, n - size.vmin)) is not k.start: k = slice(start, start + size.vmin)
      elif isinstance(k, Val): k = self._fit(k, n - 1)
      out.append(k)
    out += keys[len(out):]
    return tuple(out) if isinstance(key, tuple) else out[0]

  def _fit(self, x, hi):
    """Keep a runtime index in [0, hi]. A loaded scalar is clamped in the kernel. A launch param instead narrows its bounds:
    the trace goes on with a clamp, and bh.kernel traces again with the bounds and no clamp."""
    if not isinstance(x, Val) or x.op == "const" or (x.vmin >= 0 and x.vmax <= hi): return x
    if load_refs(x): return x.clamp(0, hi)
    params = {id(v): v for v in _walk(x) if v.op == "param"}
    lo_, hi_ = self.context.refined_bounds(x)
    if (lo_ >= 0 and hi_ <= hi) or self.context.within(x, hi):
      # In range here, but the param's own bounds may still be wide before inference: a clamp keeps the offset in RV32.
      if self.exact or not params: return x
      self.provisional = True
      return x.clamp(0, hi)
    if len(params) != 1: return x
    p, = params.values()
    r = _solve(self.context, x, p, 0 if lo_ < 0 else -_BIG, hi if hi_ > hi else _BIG)
    if r is None: return x
    name, (plo, phi) = p.arg[1], self.narrow.get(p.arg[1], (-(1 << 31), (1 << 31) - 1))
    self.narrow[name] = max(plo, r[0]), min(phi, r[1])
    return x.clamp(0, hi)

  def range(self, n):
    n = val(n)
    if n.vmin <= 0: raise ValueError("lazy reductions require a positive length")
    return Axis("axis", (), object(), 0, n.vmax - 1, dtypes.i32, length=n)

  def _open(self):
    self._fresh += 1
    return self._fresh - 1

  @contextmanager
  def _block(self, body, scope, pred=None):
    outer, self.body, (outer_scope, self._scope) = self.body, body, (self._scope, scope)
    self._depth += 1
    if pred is not None: self.context.bounds_stack.append(dsl._constraints(pred))
    try: yield
    finally:
      if pred is not None: self.context.bounds_stack.pop()
      self._depth -= 1
      self.body, self._scope = outer, outer_scope

  def loop(self, n, *, carry=None):
    _explicit("loop", n, carry)
    n = val(n)
    initial = tuple(self._bind(x) for x in (carry or {}).values())
    if any(not isinstance(x, MathOps) or x.g is not self for x in initial): raise ValueError("carry expects this graph's local or math values")
    args = tuple(self._new(Math, x.shape, _dtype(x)) for x in initial)
    loop = Loop(Val("iter", (), object(), 0, max(0, n.vmax - 1)), n, [], initial, args, dsl._origin(), self._open())
    self.body.append(loop)
    state = Carry(dict(zip(carry or {}, args)), self)
    self._iterations.append((loop.index, loop.index))
    with self._block(loop.body, loop.scope):
      try: yield loop.index if carry is None else (loop.index, state)
      finally: self._iterations.pop()
    if carry is not None:
      if state._next is None: raise ValueError("missing carry.next(...)")
      if any(not isinstance(x, MathOps) or x.g is not self for x in state._next): raise ValueError("invalid carry.next value")
      loop.backedge = state._next
      loop.results = tuple(self._new(Math, x.shape, x.dtype) for x in args)
      state._values = dict(zip(carry, loop.results))

  def shard(self, *dims):
    if not dims or any(type(n) is not int or n <= 0 for n in dims): raise ValueError("shard expects positive dimensions")
    q, r = divmod(prod(dims), self.cores)
    cid = self.core.id
    start = cid * q + dsl.where(cid < r, cid, r) if r else cid * q
    for i in self.loop(q + (cid < r) if r else q):
      flat = start + i
      if r: flat = node(flat.op, flat.src, flat.arg, 0, prod(dims) - 1)
      yield flat if len(dims) == 1 else tuple(flat // prod(dims[j + 1:]) % n for j, n in enumerate(dims))

  def blocks(self, n, size, *, first=None, last=None):
    if any(type(x) is not int or x < 1 for x in (n, size, *(x for x in (first, last) if x is not None))):
      raise ValueError("blocks expects positive static lengths")
    lo, hi = first or 0, n - (last or 0)
    if lo > hi: raise ValueError("peeled blocks overlap")
    def peeled(span):
      self._iterations.append((None, span.start))
      try: yield span
      finally: self._iterations.pop()
    if first: yield from peeled(Span(0, 0, first, first, True, first == n))
    count, rem = divmod(hi - lo, size)
    index = int(bool(first))
    if count:
      for i in self.loop(count):
        start = lo + i * size
        self._iterations[-1] = i, start
        yield Span(index + i, start, start + size, size, False if first else i == 0, False if last or rem else i == count - 1)
    if rem: yield from peeled(Span(index + count, hi - rem, hi, rem, hi == rem, not last))
    if last: yield from peeled(Span(index + count + bool(rem), hi, n, last, hi == 0, True))

  @contextmanager
  def when(self, pred):
    _explicit("when", pred)
    branch = Branch(val(pred), [], [self._open()])
    self.body.append(branch)
    with self._block(branch.taken, branch.scopes[0], branch.pred): yield

  @contextmanager
  def otherwise(self):
    if not self.body or not isinstance(b := self.body[-1], Branch) or b.other is not None:
      raise ValueError("otherwise must follow when")
    b.other = []
    b.scopes.append(self._open())
    with self._block(b.other, b.scopes[1], ~b.pred): yield

  def build(self, *outputs):
    if any(not isinstance(x, Memory) or x.g is not self for x in outputs): raise ValueError("return this graph's L1 or DRAM outputs")
    if self._depth: raise ValueError("unclosed region")
    if self.narrow:
      raise IndexError("params index buffers beyond their bounds: " + ", ".join(f"{k} needs [{lo}, {hi + 1})" for k, (lo, hi) in self.narrow.items())
                       + ". Pass the bounds to g.param, or build with bh.kernel, which infers them")
    if not outputs: outputs = tuple(e.dst for e in self.body if isinstance(e, Expr) and e.op == "dram")
    ap = AuthoredProgram(self.name, self.grid, self.cores, tuple(self.inputs), outputs, tuple(self.body), dict(self.nodes), dict(self.scopes),
                         tuple(self.params))
    return BuiltKernel(ap, self.workers)


@dataclass(frozen=True)
class _AllCores(dsl.CoreGroup):
  count: int

  @property
  def size(self): return self.count


@dataclass(frozen=True)
class _Core:
  count: int
  grid: Grid
  id: Val
  x: Val
  y: Val
  row: dsl.CoreGroup
  col: dsl.CoreGroup
  all: dsl.CoreGroup  # noqa: A003


Graph = GraphBuilder


# The trace backend provides the same validation, layouts, topology and pack
# conversions as the low-level DSL. No hardware tokens escape this class.
class _Lower:
  def __init__(self, ap):
    self.ap, self.t = ap, dsl.Trace(ap.grid, ap.cores)
    self.values, self.indices, self.loads, self.held, self.l1_loads = {}, {}, {}, {}, {}
    self.notes = []
    self.nodes, self.scopes = dict(ap.nodes), ap.scopes
    self.liveness()
    # acc + a @ b accumulates the product into acc on the FPU, where nothing else reads a @ b.
    for n in list(self.users):
      e = self.nodes.get(n)
      if e is None or e.op != "lane" or e.opts["name"] != "__add__" or len(e.src) != 2: continue
      for m, acc in (e.src, e.src[::-1]):
        product = self.nodes.get(m.id) if isinstance(m, Math) else None
        if product is None or product.op not in ("mma", "elwmul") or len(product.src) != 2 or m is not product.dst or self.users[m.id] != {n}: continue
        if not isinstance(acc, MathOps) or (acc.faces, acc.rows, _dtype(acc)) != (m.faces, m.rows, dtypes.f32): continue
        self.nodes[n] = Expr(product.op, (acc, *product.src), e.dst, product.opts, e.origin, e.seq)
        break
    self.liveness()

  def liveness(self):
    """A node no effect reaches is never emitted, and does not count as a user."""
    self.users, live, stack = {}, set(), [r for e in self.ap.body for r in self.roots(e)]
    while stack:
      n = stack.pop()
      if n in live: continue
      live.add(n)
      stack.extend(self.deps(n))
    for n in live:
      for d in self.deps(n): self.users.setdefault(d, set()).add(n)
    def effects(body):
      for e in body:
        if isinstance(e, Branch): yield from effects((*e.taken, *(e.other or ())))
        elif isinstance(e, Loop):
          yield from effects(e.body)
          yield e
        else: yield e
    for e in effects(self.ap.body):
      for r in self.roots(e, nested=False): self.users.setdefault(r, set()).add(None)

  # **** the pure DAG ****

  def deps(self, n):
    return [x.id for x in self.nodes[n].src if isinstance(x, Math) and x.id in self.nodes]

  def roots(self, e, nested=True):
    """The pure nodes an effect reads. A region reads what its initial values and its body read."""
    if isinstance(e, Branch): return [r for x in (*e.taken, *(e.other or ())) for r in self.roots(x)] if nested else []
    if isinstance(e, Loop):
      return [x.id for x in e.initial if x.id in self.nodes] + ([r for x in e.body for r in self.roots(x)] if nested else [])
    xs = (*e.src, *(v for v in e.opts.values() if isinstance(v, Value)))
    return [x.id for x in xs if isinstance(x, Math) and x.id in self.nodes]

  def writes(self, e):
    """The L1 buffers an effect packs into, each with the program position of its first write there. Math written before
    that position reads the old contents, so it must run first."""
    if isinstance(e, (Loop, Branch)):
      out = {}
      for x in (e.body if isinstance(e, Loop) else (*e.taken, *(e.other or ()))):
        for b, at in self.writes(x).items(): out[b] = min(at, out.get(b, at))
      return out
    return {e.opts["to"].id: e.seq} if e.op == "pack" and e.opts["to"] is not None else {}

  def reads(self, n):
    e = self.nodes[n]
    out = {x.id for x in e.src if isinstance(x, L1)}
    if e.op == "fold": out.update(b for m in self.owned(n) for b in self.reads(m))
    return out

  def owned(self, n):
    """The nodes a reduction over a lazy axis emits inside its own loop, up to nested reductions."""
    seen, stack = set(), [x.id for x in self.nodes[n].src if isinstance(x, Math) and x.id in self.nodes]
    while stack:
      m = stack.pop()
      if m in seen or not self.nodes[m].dst.axes: continue
      seen.add(m)
      if self.nodes[m].op != "fold": stack.extend(self.deps(m))
    return seen

  def inputs(self, n):
    """What a node needs emitted before it. A reduction over a lazy axis emits the nodes it owns itself."""
    if self.nodes[n].op != "fold": return self.deps(n)
    owned = self.owned(n)
    return {d for m in (n, *owned) for d in (self.inputs(m) if m != n else self.deps(m)) if d not in owned}

  def pending(self, roots, scope):
    """Unemitted nodes of this block that the roots need. Nodes of inner blocks are emitted there, nodes with axes by their reduction."""
    out, seen, stack = set(), set(), list(roots)
    while stack:
      n = stack.pop()
      if n in seen or n in self.values: continue
      seen.add(n)
      if self.scopes[n] == scope and not self.nodes[n].dst.axes: out.add(n)
      stack.extend(self.deps(n))
    return out

  def available(self, n, writes):
    """Whether a node can run now: every value it reads exists, and no pack it was written after is still to come."""
    if any(b in writes and writes[b] < self.nodes[n].seq for b in self.reads(n)): return False
    def defined(x):
      if isinstance(x, Val): return all(defined(r) for r in load_refs(x))
      if isinstance(x, (tuple, list)): return all(map(defined, x))
      return not isinstance(x, Value) or x.id in self.values or x.id in self.nodes
    return defined(self.nodes[n].src)

  def operands(self, ns):
    """The Dst faces the lane nodes of a set read from outside it: L1 loads and values made before."""
    out = {}
    for n in ns:
      if self.nodes[n].op != "lane": continue
      for x in self.nodes[n].src:
        if isinstance(x, L1): out[_Lower.key(x, x.transpose)] = x.faces
        elif isinstance(x, Value) and not (x.id in ns and self.nodes[x.id].op == "lane"):
          out[x.id] = (self.nodes[x.id].dst if x.id in self.nodes else x).faces
    return out

  def companions(self, group, rest, scope):
    """Pending lane nodes a later effect needs that extend a lane value of this group: one pass can compute both. They may
    not need more Dst operands than eight faces hold, or the values they keep resident would be spilled instead."""
    writes = {}
    for e in rest:
      for b, at in self.writes(e).items(): writes[b] = min(at, writes.get(b, at))
    wanted = self.pending([r for e in rest[1:] for r in self.roots(e)], scope) - group
    def lane(n): return self.nodes[n].op == "lane"
    extra, changed = set(), True
    while changed:
      changed = False
      for n in sorted(wanted - extra):
        if not lane(n): continue
        need = self.pending([n], scope) - group - extra
        if not all(lane(m) and self.available(m, writes) for m in need): continue
        if not any(d in group or d in extra for m in need for d in self.deps(m) if lane(d)): continue
        before, after = self.operands(group | extra), self.operands(group | extra | need)
        if after.keys() - before.keys() and sum(after.values()) > 8: continue
        extra |= need
        changed = True
    return extra

  def arms(self, s, group):
    """The nodes of the group only one arm of a scalar select reads. They run inside that arm."""
    e = self.nodes[s]
    out = []
    for i, x in enumerate(e.src[1:]):
      other = e.src[2 - i]
      mine = set()
      if isinstance(x, Math) and x.id in group:
        for n in sorted(self.pending([x.id], self.scopes[s]) & group, reverse=True):
          if all(u in mine or (u == s and n == x.id and not (isinstance(other, Math) and other.id == n)) for u in self.users.get(n, ())):
            mine.add(n)
      group -= mine
      out.append(mine)
    return out

  def emit(self, group):
    """Run a set of nodes whose other inputs exist, in rounds. A round runs the non-lane nodes that are ready, then the lane
    nodes they make ready, contiguous after their Dst loads, so each run of lane operations is as large as the DAG allows.
    Inside a round, what reads only Dst goes first. The reads the round needs come next, then everything that unpacks L1."""
    group, arms = set(group), {}
    for n in sorted(group, reverse=True):
      if n in group and self.nodes[n].op == "select": arms[n] = self.arms(n, group)
    def ready(n): return all(d in self.values or any(d in a for a in arms.get(n, ())) for d in self.inputs(n))
    def unpacks(n): return any(isinstance(x, L1) for x in self.nodes[n].src)
    def lanes(made):
      out, changed = [], True
      while changed:
        changed = False
        for n in sorted(group - set(out)):
          if self.nodes[n].op == "lane" and all(d in self.values or d in made or d in out for d in self.deps(n)):
            out.append(n)
            changed = True
      return out
    while group:
      while early := sorted(sorted(n for n in group if self.nodes[n].op != "lane" and ready(n)), key=unpacks):
        for i, n in enumerate(early):
          if unpacks(n) and not (i and unpacks(early[i - 1])):
            self.need(tuple(x for m in (*early[i:], *lanes(set(early))) for x in self.nodes[m].src))
          group.discard(n)
          # A reduction over a lazy axis or a scalar select opens a region: no read may sink into it.
          self.need(self.nodes[n].src, everything=self.nodes[n].op in ("fold", "select"))
          self.node(n, self.nodes[early[i + 1]] if i + 1 < len(early) else None, arms.get(n))
      run = lanes(set())
      if not run:
        if group: raise ValueError("pure math depends on a value no effect provides")
        return
      group.difference_update(run)
      self.prepare_lanes(sorted(run))
      for n in sorted(run): self.node(n)

  def prepare_lanes(self, lanes):
    """Load L1 operands ahead of the whole run of lane operations."""
    for n in lanes: self.need(self.nodes[n].src)
    ops = self.t.ops
    base = len(ops)
    for n in lanes:
      for x in self.nodes[n].src:
        if isinstance(x, L1): self.math(x)
    # unpack_dst may emit exponent correction for FP16 and E4M3. These
    # lane ops depend only on their widen, so fuse them with the user math.
    loads = sorted(ops[base:], key=lambda o: o.kind == "SFPU")
    ops[base:] = [replace(o, id=i) for i, o in enumerate(loads, base)]
    origin = self.nodes[lanes[0]].origin
    for j in range(base, len(ops)): ops[j] = replace(ops[j], origin=origin)

  def node(self, n, following=None, arms=None):
    e = self.nodes[n]
    if e.op not in ("mma", "elwmul"): self.held.clear()
    start = len(self.t.ops)
    self.values[n] = self.select(e, arms) if e.op == "select" else self.expr(e, following)
    for j in range(start, len(self.t.ops)): self.t.ops[j] = replace(self.t.ops[j], origin=e.origin)

  # **** scalars and values ****

  def scalar(self, v):
    if isinstance(v, tuple): return tuple(map(self.scalar, v))
    if isinstance(v, dsl.CoreGroup): return replace(v, root=self.scalar(v.root), bounds=self.scalar(v.bounds))
    if not isinstance(v, Val): return v
    if v.op in ("iter", "axis"):
      if v.arg not in self.indices: raise ValueError("index escapes its loop or lazy reduction")
      return self.indices[v.arg]
    # Authored loads name a builder value. Load from its lowered reference once.
    if v.op == "load_l1" and isinstance(v.arg, Value):
      if id(v) not in self.l1_loads: self.l1_loads[id(v)] = v, self.value(v.arg).scalar(self.scalar(v.src[0]))
      return self.l1_loads[id(v)][1]
    return node(v.op, tuple(map(self.scalar, v.src)), v.arg, v.vmin, v.vmax)

  def value(self, x):
    if not isinstance(x, Value): return self.scalar(x)
    if x.id not in self.values: raise ValueError("value escapes its region or has an unbound lazy axis")
    base = self.values[x.id]
    ref = base.ref
    if x.tiles == ref.tiles and x.shape == ref.shape and x.rows == ref.rows and x.offset is val(0) and x.pitch == 1 and not x.row_pitch:
      return base
    return dsl._wrap(replace(ref, tiles=x.tiles, rows=x.rows, block=x.block, offset=self.scalar(x.offset), pitch=x.pitch, row_pitch=x.row_pitch))

  @staticmethod
  def key(x, transpose):
    return x.id, id(x.offset), x.pitch, x.signature, transpose

  def math(self, x):
    v = self.value(x)
    if not isinstance(x, L1): return v
    key = self.key(v.ref, x.transpose)
    if key not in self.loads: self.loads[key] = v.unpack_dst(T=x.transpose)
    return self.loads[key]

  def mma(self, e, acc=None, following=None):
    left, right = map(self.value, e.src[-2:])
    if acc is None:
      acc = dsl.var(self.math(e.src[0])) if len(e.src) == 3 else dsl.zeros(e.dst.shape)
    operands = (("B", left, False), ("A", right, e.opts["T"]))
    # Load the resident operand first so the changing operand can stream.
    if isinstance(following, Expr) and following.op in ("mma", "elwmul"):
      if self.key(e.src[-1], e.opts["T"]) == self.key(following.src[-1], following.opts["T"]): operands = operands[::-1]
    decisions = []
    for bank, x, trans in operands:
      key = self.key(x.ref, trans)
      if bank in self.held and self.held[bank][0] == key:
        action = "held"
      else:
        action = "re-unpacked" if bank in self.held else "unpacked"
        self.held[bank] = key, x.unpack_b() if bank == "B" else x.unpack_a(T=trans)
      decisions.append(f"{action} Src{bank} from {x.ref}")
    product = dsl._mvmul if e.op == "mma" else dsl._elwmul
    result = acc.set(product(acc.ref, self.held["B"][1].ref, self.held["A"][1].ref, e.opts["fidelity"])).value
    self.notes.append(f"{result.ref} = {e.op}, {', '.join(decisions)}")
    return result


  def fold(self, e):
    axis, kind = e.opts["axis"], e.opts["kind"]
    x, = e.src
    root = self.nodes.get(x.id)
    fused = kind == "sum" and root is not None and x is root.dst and root.op == "mma" and len(root.src) == 2
    owned = self.owned(e.dst.id)
    if fused: owned.discard(x.id)
    acc = dsl.zeros(x.shape, _dtype(x)) if kind == "sum" else dsl.full(x.shape, float("-inf"))
    r = self.t.begin("RANGE", self.scalar(axis.length))
    self.indices[axis.arg] = r.index
    self.barrier()
    self.emit(owned)
    if fused: self.mma(root, acc)
    else:
      y = self.math(x)
      acc.set(acc.value + y if kind == "sum" else acc.value.maximum(y))
    self.t.end_loop(r)
    del self.indices[axis.arg]
    for key in owned: self.values.pop(key)
    self.barrier()
    return acc.value

  def barrier(self):
    self.loads.clear()
    self.held.clear()

  def loop(self, loop):
    states, taken = [], set()
    for x in loop.initial:
      v = self.math(x)
      # Carries that start from one hash-consed zero each get their own: a fresh zero is cheaper than the copy placement makes.
      if v.ref.id in taken and self.nodes.get(x.id) is not None and self.nodes[x.id].op == "zero": v = dsl.zeros(x.shape, x.dtype).value
      taken.add(v.ref.id)
      states.append(dsl.var(v))
    self.barrier()
    bound = self.scalar(loop.bound)
    # Short triangular folds can be lifted by the verifier as a bounded
    # recurrence. Keep loops with explicit movement at their original trips.
    guarded = (states and bound.op != "const" and bound.vmax <= 64
               and all(isinstance(e, Expr) and (e.op == "next" or (e.op == "pack" and e.opts["to"] is None)) for e in loop.body))
    r = self.t.begin("RANGE", bound.vmax if guarded else bound)
    self.t.ops[r.opener] = replace(self.t.ops[r.opener], origin=loop.origin)
    self.indices[loop.index.arg] = r.index
    for x, acc in zip(loop.arguments, states): self.values[x.id] = acc.value
    def step():
      self.block(loop.body, loop.scope)
      # Resolve all values before mutating any state (simultaneous backedges).
      updates = [self.math(x) for x in loop.backedge]
      for acc, y in zip(states, updates, strict=True): acc.set(y)
    if guarded:
      with dsl.when(r.index < bound): step()
    else: step()
    self.t.end_loop(r)
    self.t.ops[-1] = replace(self.t.ops[-1], origin=loop.origin)
    del self.indices[loop.index.arg]
    for x, acc in zip(loop.results, states): self.values[x.id] = acc.value
    self.barrier()

  def branch(self, b):
    pred = self.scalar(b.pred)
    if pred.vmin == pred.vmax:
      if pred.vmin: self.block(b.taken, b.scopes[0])
      elif b.other is not None: self.block(b.other, b.scopes[1])
      return
    with dsl.when(pred): self.block(b.taken, b.scopes[0])
    if b.other is not None:
      with dsl.otherwise(): self.block(b.other, b.scopes[1])
    self.barrier()

  def select(self, e, arms):
    pred, x, y = e.src
    pred = self.scalar(pred)
    def arm(i):
      self.barrier()
      self.emit(arms[i])
      return self.math((x, y)[i])
    if pred.vmin == pred.vmax: return arm(int(not pred.vmin))
    result = dsl.var()
    with dsl.when(pred): result.set(arm(0))
    with dsl.otherwise(): result.set(arm(1))
    self.barrier()
    return result.value

  def expr(self, e, following):
    src, out, kw = e.src, e.dst, e.opts
    match e.op:
      case "dram" | "l1": return getattr(dsl, e.op).empty(out.ref.buffer())
      case "read" | "multicast" | "send" | "gather" | "exchange":
        return getattr(self.value(src[0]), e.op)(**{k: self.scalar(v) for k, v in kw.items()})
      case "write":
        self.value(src[1])[...] = self.value(src[0])
      case "pack":
        result = self.math(src[0]).pack(**{k: self.value(v) for k, v in kw.items()})
        if kw["to"] is not None: self.barrier()
        return result
      case "stack": return dsl.stack(*map(self.math, src))
      case "elwadd" | "elwsub":
        b, a = map(self.value, src)
        b, a = b.unpack_b(), a.unpack_a(T=kw["T"])
        return dsl.elwadd(b, a) if e.op == "elwadd" else dsl._elwsub(a, b)
      case "zero": return dsl.zeros(out.shape, out.dtype).value
      case "splat": return dsl.splat(self.scalar(src[0]), out.shape)
      case "mma" | "elwmul": return self.mma(e, following=following)
      case "fold": return self.fold(e)
      case "reduce": return getattr(self.math(src[0]), kw["kind"])(over=kw["over"])
      case "bcast": return self.math(src[0]).bcast(**kw)
      case "lane":
        args = tuple(map(self.math, src))
        name, rest = kw["name"], {k: v for k, v in kw.items() if k != "name"}
        if name == "where": return dsl.where(*args)
        if name.startswith("sfpu."): return getattr(dsl.sfpu, name[5:])(*args, **rest)
        return getattr(args[0], name)(*args[1:], **rest)
      case _: raise ValueError(f"unknown authored op {e.op}")


  def need(self, xs, everything=False):
    """Lower the deferred reads up to the last one these operands need, in program order."""
    def l1(x):
      if isinstance(x, L1): yield x.id
      elif isinstance(x, Val): yield from (r.id for r in load_refs(x) if isinstance(r, Value))
      elif isinstance(x, (tuple, list)):
        for y in x: yield from l1(y)
    ids = set(l1(xs))
    last = len(self.deferred) if everything else max((i + 1 for i, e in enumerate(self.deferred) if e.dst.id in ids), default=0)
    reads, self.deferred[:last] = self.deferred[:last], []
    for e in reads: self.effect(e)

  def effect(self, e):
    start = len(self.t.ops)
    result = self.expr(e, None)
    if e.dst is not None and (e.op != "pack" or e.opts["to"] is None): self.values[e.dst.id] = result
    for j in range(start, len(self.t.ops)):
      self.t.ops[j] = replace(self.t.ops[j], origin=e.origin)

  def block(self, body, scope):
    """Lower the effects of one block in order. Before each, emit the math it needs that is not emitted yet, the pending
    reads of an L1 buffer it overwrites, and the lane math later effects need that can share a pass with that math.

    A read is lowered where its value is first needed, and never after the next other effect or into a region: movement
    keeps its order, and math that does not need the read runs before it. The backend hands a read's value to the unpacker
    together with every read issued before it, so a read issued early would delay the math that needs only earlier ones."""
    self.barrier()
    outer, self.deferred = getattr(self, "deferred", []), []
    for i, e in enumerate(body):
      if isinstance(e, Expr) and e.op == "read":
        self.deferred.append(e)
        continue
      group = self.pending(self.roots(e), scope)
      for b, at in self.writes(e).items():
        group |= self.pending([n for n, s in self.scopes.items() if s == scope and n not in self.values and n in self.users
                               and self.nodes[n].seq < at and b in self.reads(n)], scope)
      if group: self.emit(group | self.companions(group, body[i:], scope))
      self.need((), everything=True)
      if isinstance(e, Loop): self.loop(e)
      elif isinstance(e, Branch): self.branch(e)
      elif e.op != "next":
        self.held.clear()
        self.effect(e)
    self.need((), everything=True)
    self.deferred = outer

  def run(self):
    t, ap = self.t, self.ap
    t.params = list(ap.params)
    with _using(t):
      for x in ap.inputs:
        ref = t.new(x.space, x.tiles, x.dtype, x.rows, block=x.block, valid=x.valid)
        t.inputs.append(ref)
        self.values[x.id] = dsl._wrap(ref)
      self.block(ap.body, 0)
      result = tuple(map(self.value, ap.outputs))
      # The existing validator needs just the completed trace and return values.
      outputs, updates = dsl.Kernel._validate_outputs(None, t, result)
    p = KernelProgram(ap.name, ap.grid, ap.cores, tuple(t.inputs), outputs, tuple(t.ops), params=ap.params, updates=updates,
                      scratch=tuple(t.scratch_l1.values()), return_count=len(result), lowering_notes=tuple(self.notes))
    return _fit(p, t)


# Probe selection and coalescing, but keep only edits to the trace. In
# particular, never hand selected plans or placement copies to the verifier.
def _lane_passes(selected):
  """The trace lane ops each selected SFPU pass covers, keyed by the id of every member."""
  by_id = {o.id: o for o in selected.trace.ops}
  passes = [[by_id[i] for i in o.arg.members] for o in selected.ops if o.kind == "SFPU" and getattr(o.arg, "members", ())]
  return {o.id: group for group in passes for o in group}


def _split_pass(p, group, reason):
  """Cut a pass in two after its middle operation: the first half keeps the pass, the rest becomes a new one."""
  cut = (len(group) - 1) // 2
  fresh = 1 + max((o.arg.group for o in p.ops if isinstance(o.arg, Lanes) and o.arg.group is not None), default=-1)
  later = {o.id for o in group[cut + 1:]}
  ops = tuple(replace(o, arg=replace(o.arg, group=fresh)) if o.id in later else o for o in p.ops)
  cut = group[cut]
  note = f"auto-split SFPU at {cut.dst[0]} ({reason})"
  return replace(p, ops=ops, lowering_notes=(*p.lowering_notes, note))


def _pressure(selected, reloads):
  """First-fit Dst intervals, with exactly the backend's join copies and aliases."""
  ops, groups = lower._coalesce(selected)
  idx = ProgramIndex(ops)
  spans, required = {}, []
  for i, o in enumerate(ops):
    need = set()
    for x in (*o.dst, *o.src):
      if x.space != "Dst": continue
      key = groups.get(x.id, x.id)
      need.add(key)
      span = spans.setdefault(key, [i, i, x.faces, o.scope])
      span[1] = max(i, span[1], *(idx.ends[l] for l in o.scope if l in idx.loops and l not in span[3]))
    # Loop arguments remain resident across backedges. An arm's parallel
    # copies must also fit alongside the other results of that join.
    for l in o.scope:
      if l in idx.loops: need.update(groups[x.id] for x in idx.by_id[l].dst)
    if o.id < 0 and o.scope and (arm := opener_of(o.scope[-1])) in idx.branches:
      need.update(groups.get(x.id, x.id) for x in idx.end_ops[arm].dst)
    required.append(need)
  # The authored target is eight FP32 faces. A single wide instruction,
  # parallel join or MMA accumulator can need the entire physical half.
  budget = 8
  if any(sum(spans[k][2] for k in need) > budget for need in required): budget = DST_F32_FACES
  active = {}
  for key, (i, end, size, _) in spans.items():
    active = {k: slot for k, slot in active.items() if slot[2] >= i}
    at = 0
    for lo, hi, _ in sorted(active.values()):
      if at < hi and lo < at + size: at = hi
    if at + size > budget:
      # A copy inserted by coalescing belongs to the next real instruction.
      op = next(o for o in ops[i:] if o.id >= 0)
      if ops[i].id < 0 and op.kind in ("END", "ELSE") and op.arg.opener in idx.branches:
        return op, None
      candidates, choices = {}, []
      for o in ops[:i]:
        for x in o.dst:
          k = groups.get(x.id, x.id)
          if k in active and k not in required[i] and x.id >= 0 and x.id not in reloads and x.dtype is dtypes.f32 and not x.valid:
            candidates[k] = x
      def reads(sequence, loop=None):
        for user in sequence:
          for x in user.src:
            k = groups.get(x.id, x.id)
            if k in candidates and candidates[k].id == x.id and loop not in x.scope:
              choices.append(candidates.pop(k))
      reads(ops[i:])
      # A loop-invariant value read earlier in this trip still has its
      # next use on the backedge, even when there is no later textual use.
      for l in reversed(ops[i].scope):
        if l in idx.loops: reads(ops[idx.pos[l]:i], l)
      if choices: return op, choices[-1]
      raise ValueError(f"{op.origin}: Dst cannot fit the simultaneous operands of {op.kind}")
    active[key] = at, at + size, end


def _renumber(p, ops):
  """Inserting ops shifts region ids. Preserve reference identity for fusion and UIR."""
  ids = {o.id: i for i, o in enumerate(ops) if o.kind in ("RANGE", "IF")}
  refs = {}
  def scope(s): return tuple(ids[k] if k >= 0 else ~ids[~k] for k in s)
  def remap(x):
    if isinstance(x, tuple): return tuple(map(remap, x))
    if isinstance(x, MemRef):
      if id(x) not in refs: refs[id(x)] = replace(x, scope=scope(x.scope), offset=remap(x.offset))
      return refs[id(x)]
    if isinstance(x, Val):
      arg = ids[x.arg] if x.op == "index" else remap(x.arg)
      return node(x.op, remap(x.src), arg, x.vmin, x.vmax)
    if isinstance(x, Region): return Region(ids[x.opener], remap(x.bound), remap(x.index))
    if isinstance(x, (Scalar, Gather, Send, Multicast)): return replace(x, **{f.name: remap(getattr(x, f.name)) for f in fields(x)})
    return x
  result = tuple(Op(i, o.kind, remap(o.src), remap(o.dst), remap(o.arg), o.role, o.origin, scope(o.scope)) for i, o in enumerate(ops))
  return replace(p, ops=result, inputs=remap(p.inputs), outputs=remap(p.outputs), scratch=remap(p.scratch))


def _spill_join(p, op, t):
  """Let both arms pack the widest result to one scratch slot before closing."""
  idx = ProgramIndex(p.ops)
  end = idx.end_ops[op.arg.opener]
  slot = max(range(len(end.dst)), key=lambda i: end.dst[i].faces)
  x = end.dst[slot]
  buf = t.like(x, "L1", scope=end.scope)
  def omit(xs): return xs[:slot] + xs[slot+1:]
  ops = []
  for o in p.ops:
    if o.kind not in ("ELSE", "END") or o.arg.opener != end.arg.opener:
      ops.append(o)
      continue
    arm = o.arg.opener if o.kind == "ELSE" else ~o.arg.opener
    ops.append(Op(-1, "PACK", (o.src[slot],), (buf,), (False, None), PACK, o.origin, o.scope + (arm,)))
    ops.append(replace(o, src=omit(o.src), dst=omit(o.dst)))
    if o is end: ops.append(Op(-1, "UNPACK", (buf,), (x,), "unpack", UNPACK, o.origin, o.scope))
  note = f"auto-spilled {x} ({x.faces} face{'s' if x.faces != 1 else ''}) to L1 {buf} across branch join"
  return _renumber(replace(p, scratch=(*p.scratch, buf), lowering_notes=(*p.lowering_notes, note)), ops)


def _spill(p, x, t, passes):
  """Pack once and reload in the consuming arm, before its fused lane pass."""
  buf = t.like(x, "L1", scope=x.scope)
  idx = ProgramIndex(p.ops)
  starts = {i: group[0].id for i, group in passes.items()}
  definition = next(o.id for o in p.ops if any(v.id == x.id for v in o.dst))
  before, replacements = {}, {}
  for user in idx.users[x.id]:
    scope = user.scope
    if user.kind in ("ELSE", "END"):
      k = user.arg.opener
      scope += (k if user.kind == "ELSE" or k in idx.loops else ~k,)
    start = max(definition + 1, starts.get(user.id, user.id))
    if start not in before: before[start] = t.like(x, scope=scope)
    replacements[user.id] = before[start]
  ops = []
  for o in p.ops:
    if o.id in before:
      y = before[o.id]
      ops.append(Op(-1, "UNPACK", (buf,), (y,), "unpack", UNPACK, o.origin, y.scope))
    if o.id in replacements:
      y = replacements[o.id]
      def use(v):
        if v.id != x.id: return v
        return y if v is x else replace(v, id=y.id, scope=y.scope)
      o = replace(o, src=tuple(map(use, o.src)))
    ops.append(o)
    if o.id == definition:
      ops.append(Op(-1, "PACK", (x,), (buf,), (False, None), PACK, o.origin, x.scope))
  note = f"auto-spilled {x} ({x.faces} face{'s' if x.faces != 1 else ''}) to L1 {buf}"
  return _renumber(replace(p, lowering_notes=(*p.lowering_notes, note)), ops)


def _hoist(p):
  """Once the passes are decided, move a broadcast or reduction up to the pass boundary after its last input. The passes
  stay what they are. Only the run they were chosen in is cut where the value is already complete."""
  ops = list(p.ops)
  for i, o in enumerate(ops):
    if o.kind != "SFPU" or isinstance(o.arg, Lanes) or not o.src or any(x.space != "Dst" for x in o.src): continue
    srcs, j = {x.id for x in o.src}, i
    while j and isinstance(ops[j-1].arg, Lanes) and ops[j-1].scope == o.scope and not srcs & {x.id for x in ops[j-1].dst}: j -= 1
    while 0 < j < i and isinstance(ops[j-1].arg, Lanes) and ops[j-1].arg.group is not None and ops[j-1].arg.group == ops[j].arg.group: j += 1
    if j < i: ops[j:i+1] = [replace(x, id=k) for k, x in enumerate((o, *ops[j:i]), j)]
  return replace(p, ops=tuple(ops))


def _fit(p, t):
  # Decide the SFPU passes first and write them into the trace, each one contiguous. Spills then go between passes.
  p = _hoist(lower.fuse(p))
  reloads = set()
  while True:
    selected = lower.select(replace(p, trace=p))
    passes = _lane_passes(selected)
    # A long reduction can use few LRegs yet need all its inputs resident in
    # Dst. Split that pass before spilling, so its reloads can fit as well.
    for op in selected.ops:
      if op.kind == "SFPU" and len({x.id for x in op.src}) > 8:
        group = passes.get(op.arg.members[-1], ()) if getattr(op.arg, "members", ()) else ()
        if len(group) > 1:
          p = _split_pass(p, group, "Dst operands")
          break
    else:
      overflow = _pressure(selected, reloads)
      if overflow is None: return p
      op, victim = overflow
      start = t.next_id
      p = _spill_join(p, op, t) if victim is None else _spill(p, victim, t, passes)
      reloads.update(range(start, t.next_id))


def lower_authored(ap: AuthoredProgram) -> KernelProgram:
  return _Lower(ap).run()


def _launch(k, args, kwargs, run):
  if (hook := dsl._trace_hook.get()) is not None: return hook(k, args, kwargs)
  if (graph := _capture.get()) is not None: return run(graph)
  graph = CommandGraph()
  result = run(graph)
  graph.compile().run(wait=True)
  return result


def _card(cores, buffers):
  card = cores.card if isinstance(cores, Workers) else None
  for b in buffers:
    if isinstance(b, Buffer) and b.mem is not None:
      if card is not None and card is not b.card: raise ValueError("kernel inputs and workers must share a device")
      card = b.card
  return card


class BuiltKernel:
  """A concrete specialization: positional input buffers, keyword launch scalars.

  There is no Python function to re-trace or introspect. Pass None for an input
  the builder received as None; it is not part of the launch ABI.
  """
  def __init__(self, ap, workers):
    self.authored, self.cores, self.__name__ = ap, workers, ap.name
    self.trace = lower_authored(ap)
    self._cache = {}

  def _inputs(self, args):
    bufs = [b for b in args if b is not None]
    p = self.trace
    if len(bufs) != len(p.inputs): raise TypeError(f"{self.__name__}: expected {len(p.inputs)} input buffers, got {len(bufs)}")
    for x, b in zip(p.inputs, bufs):
      if not isinstance(b, Buffer): continue
      if b.replace(cores=None).key != x.buffer().key: raise TypeError("graph input layout mismatch")
      if b.core_mask is not None and b.core_mask & ((1 << p.cores) - 1) != (1 << p.cores) - 1: raise ValueError("missing L1 workers")
    return bufs

  def lower(self, *args, grid=None, to="emit", **scalars):
    p = self.trace
    if grid is not None and grid != p.grid: raise ValueError("grid differs from the built graph")
    if scalars.keys() - {n for n, _, _ in p.params}: raise TypeError(f"{self.__name__}: unknown launch scalars {sorted(scalars)}")
    if args:
      card = _card(self.cores, self._inputs(args))
      if card is not None and card.grid != p.grid: raise ValueError("grid does not match the selected device")
      p = replace(p, l1_limit=min(card.l1_limits[:p.cores]) if card is not None else L1_END)
    if not TT_KERNEL_CACHE or VIZ or to == "trace": return p.lower(to)
    key = to, p.l1_limit
    if key not in self._cache: self._cache[key] = cached_emit(p) if to == "emit" else p.lower(to)
    return self._cache[key]

  def compile(self, *args, **kw): return self.lower(*args, **kw).binary  # noqa: A003
  def explain(self, *args, **kw): print(self.lower(*args, **kw).summary())
  def __call__(self, *args, **scalars): return _launch(self, args, scalars, lambda graph: self._enqueue(graph, args, scalars, False))
  def enqueue(self, graph, /, *args, timed=False, **scalars): return self._enqueue(graph, args, scalars, timed)

  def _enqueue(self, graph, args, scalars, timed):
    ins = self._inputs(args)
    if any(not isinstance(b, Buffer) or b.mem is None for b in ins): raise TypeError("launch expects live input buffers")
    card = _card(self.cores, ins) or get_card()
    p = self.lower(*args, grid=card.grid, **scalars)
    values = []
    for name, lo, hi in p.params:  # checked before anything is allocated or sent
      if name not in scalars: raise TypeError(f"{self.__name__}: missing launch scalar {name!r}")
      v = scalars[name]
      if isinstance(v, Param): values.append(replace(v, bounds=(lo, hi)))
      elif type(v) is not int or not lo <= v <= hi: raise ValueError(f"param {name}={v!r} outside [{lo}, {hi}]")
      else: values.append(v)
    upd = dict(p.updates)
    out = tuple(
      ins[upd[i]] if i in upd else (
        Buffer.l1(x.buffer(), device=card, cores=(1 << p.cores) - 1) if x.space == "L1" else graph.empty(x.buffer(), device=card)
      )
      for i, x in enumerate(p.outputs)
    )
    reads, writes = [x.mem for x in ins], [x.mem for x in out]
    graph.exec(card, p.binary, reads + writes + values, reads=reads, writes=writes, timed=timed, _kernel=p)
    return p.result(out)


_builds: dict[tuple, BuiltKernel] = {}


def _layout(s):
  if s is None or not isinstance(s, Buffer): return s
  return s.concrete({}).replace(cores=None).key


class Kernel:
  """fn(g, *inputs, **options) bound to workers and static options.

  Every Kernel with the same function, workers, options, grid, input layouts
  and Param bounds shares one build, so k = bh.kernel(fn, cores=n, x=1) is
  cheap to write inline at a call site.
  """
  def __init__(self, fn, cores=None, **options):
    self.fn, self.cores, self.options, self.__name__ = fn, cores, options, fn.__name__
    for k, v in options.items():
      try: hash(v)
      except TypeError: raise TypeError(f"{fn.__name__}: option {k}={v!r} is not hashable") from None
    self._key = fn, cores, tuple(sorted(options.items()))

  def build(self, *inputs, grid=None, **scalars):
    bounds = tuple(sorted((k, v.bounds) for k, v in scalars.items() if isinstance(v, Param) and v.bounds is not None))
    if grid is None and (card := _card(self.cores, inputs)) is not None: grid = card.grid
    grid, _ = launch_config(grid, self.cores)
    key = (*self._key, grid, tuple(map(_layout, inputs)), bounds)
    if (built := _builds.get(key) if TT_KERNEL_CACHE else None) is None:
      def trace(need, exact):
        g = GraphBuilder(self.fn.__name__, grid=grid, cores=self.cores, bounds=need, exact=exact)
        return g, self.fn(g, *(None if s is None else g.input(s) for s in inputs), **self.options)
      # A param that indexes buffers takes the bounds its indices need. Trace until they settle, then once more without clamps.
      need = dict(bounds)
      for _ in range(8):
        g, result = trace(need, False)
        if not g.narrow: break
        for k, (lo, hi) in g.narrow.items(): need[k] = (max(lo, need[k][0]), min(hi, need[k][1])) if k in need else (lo, hi)
      if g.provisional: g, result = trace(need, True)
      built = g.build(*(() if result is None else dsl._tuple(result)))
      if TT_KERNEL_CACHE: _builds[key] = built
    return built

  def lower(self, *inputs, grid=None, to="emit", **scalars):
    built = self.build(*inputs, grid=grid, **scalars)
    live = all(s is None or isinstance(s, Buffer) for s in inputs)
    return built.lower(*(inputs if live else ()), grid=grid, to=to, **scalars)

  def compile(self, *args, **kw): return self.lower(*args, **kw).binary  # noqa: A003
  def explain(self, *args, **kw): print(self.lower(*args, **kw).summary())
  def __call__(self, *args, **scalars): return _launch(self, args, scalars, lambda graph: self._enqueue(graph, args, scalars, False))
  def enqueue(self, graph, /, *args, timed=False, **scalars): return self._enqueue(graph, args, scalars, timed)

  def _enqueue(self, graph, args, scalars, timed):
    card = _card(self.cores, args) or get_card()
    return self.build(*args, grid=card.grid, **scalars)._enqueue(graph, args, scalars, timed)


def kernel(fn, *, cores=None, **options):
  """Bind a builder fn(g, *inputs, **options) to workers and static options. Call it with buffers and keyword scalars."""
  return Kernel(fn, cores, **options)


def build_kernel(fn, *inputs, grid=None, cores=None, **options):
  """Call fn(g, *handles, **options) once and bind its returned outputs. An input passed as None reaches fn as None."""
  return Kernel(fn, cores, **options).build(*inputs, grid=grid)


def launch_inputs(k, args, kwargs):
  """The buffers one launch reads, in ABI order, for a graph kernel or an old DSL kernel."""
  if isinstance(k, dsl.Kernel):
    bound = k.sig.bind(*args, **kwargs)
    bound.apply_defaults()
    return [s for s in bound.arguments.values() if isinstance(s, Buffer)]
  return [b for b in args if b is not None]
