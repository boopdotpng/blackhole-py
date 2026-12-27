"""Author movement in program order and math as expressions over local tiles.

A block orders effects and provides a topological order for its pure expressions.
Expressions with free axes stay in the DAG until a reduction binds them. Only
_Lower creates register tokens, assigns trace ids and opens trace regions.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field, fields, replace
from functools import cached_property
from itertools import islice
from math import prod

from tinybh.arch import DST_F32_FACES
from tinybh.dtype import AddrSpace, dtypes
from tinybh.helpers import VIZ
from tinybh.runtime import CommandGraph, get_card
from tinybh.runtime.abi import L1_END
from tinybh.runtime.buffer import ROW_MAJOR, TILED, Buffer
from tinybh.runtime.card import Workers
from tinybh.runtime.graph import Param, _capture
from tinybh.runtime.grid import Grid
from . import TT_KERNEL_CACHE, cached_emit, dsl, lower, sfpu
from .emit import launch_config
from .ir import (PACK, UNPACK, Gather, KernelProgram, Lanes, MemRef, Multicast, Op, ProgramIndex, Region, Scalar, Send, Val, node, opener_of,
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


@dataclass(eq=False)
class Loop:
  index: Val
  bound: Val
  body: list[Expr | Loop | Branch]
  initial: tuple[MathOps, ...]
  arguments: tuple[Math, ...]
  origin: str
  backedge: tuple[MathOps, ...] = ()
  results: tuple[Math, ...] = ()


@dataclass(eq=False)
class Branch:
  pred: Val
  taken: list[Expr | Loop | Branch]
  other: list[Expr | Loop | Branch] | None = None


@dataclass(frozen=True)
class AuthoredProgram:
  name: str
  grid: Grid
  cores: int
  inputs: tuple[Memory, ...]
  outputs: tuple[Memory, ...]
  body: tuple[Expr | Loop | Branch, ...]
  lazy: dict[int, Expr]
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
  g: GraphBuilder
  ref: MemRef
  axes: frozenset = frozenset()
  transpose: bool = False

  def __repr__(self): return f"{type(self).__name__}<{self.dtype.name}>{self.shape}"

  def __getattr__(self, name):
    if hasattr(MemRef, name): return getattr(self.ref, name)
    raise AttributeError(name)

  def __bool__(self): raise TypeError("use g.when or g.where with symbolic values")

  def __getitem__(self, key):
    if key is Ellipsis: return self
    with _using(self.g.context): ref = dsl._index(self.ref, key)
    return replace(self, ref=ref, axes=self.axes | _axes(key))

  def __iter__(self):
    if len(self.shape) <= 2: raise TypeError("iteration requires a leading dimension")
    return (self[i] for i in range(self.shape[0]))

  def __setitem__(self, key, x):
    dst = self[key]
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
  def call(self, *args, **kw): return self.g._lane(name, self, *args, **kw)
  return call


class MathOps(Value):
  __add__, __sub__, __mul__, __truediv__, __rsub__, __rtruediv__ = map(
    _method, ("__add__", "__sub__", "__mul__", "__truediv__", "__rsub__", "__rtruediv__"))
  __rmul__ = __mul__
  __neg__, __abs__, __invert__ = map(_method, ("__neg__", "__abs__", "__invert__"))
  __lt__, __le__, __gt__, __ge__, __eq__, __ne__ = map(_method, ("__lt__", "__le__", "__gt__", "__ge__", "__eq__", "__ne__"))
  __and__, __or__, __xor__, __lshift__, __rshift__ = map(_method, ("__and__", "__or__", "__xor__", "__lshift__", "__rshift__"))
  __rand__, __ror__, __rxor__ = __and__, __or__, __xor__
  def __radd__(self, x): return self if type(x) is int and x == 0 else self + x

  def where(self, x, y): return self.g.where(self, x, y)
  def sum(self, over=None): return self.g._reduce("sum", self, over)
  def max(self, over=None): return self.g._reduce("max", self, over)

  def bcast(self, *, row=None, col=None):
    shape = self.shape if row is None else (*self.shape[:-2], max(self.shape[-2], 16), self.shape[-1])
    return self.g._math("bcast", (self,), shape, row=row, col=col)

  def pack(self, dtype=None, *, to=None, add=None, round=None, relu=False, layout=TILED, depth=1):  # noqa: A002
    _explicit("pack", self, to, add)
    out = to if to is not None else self.g._new(L1, self.shape, dtype or _dtype(self))
    if to is None: out = replace(out, ref=replace(out.ref, row_major=layout is ROW_MAJOR, depth=depth))
    self.g._emit("pack", (self,), out, dtype=dtype, to=to, add=add, round=round, relu=relu, layout=layout, depth=depth)
    return out


for _name in (*dsl.MATH_APPROX, *dsl.MATH_EXACT, "log", "maximum", "minimum", "cast", "bitcast", "trunc", "eval", "stoch_round"):
  setattr(MathOps, _name, _method(_name))


class Math(MathOps): pass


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

  def scalar(self, index=0, *, clamp=None):
    """Load one i32/u32 element into an RV32 scalar. `clamp=(lo, hi)` gives it a usable range."""
    _explicit("scalar", self, index)
    if self.dtype not in (dtypes.i32, dtypes.u32): raise TypeError("scalar expects an i32/u32 L1 tile")
    if self.transpose or self.row_major: raise TypeError("scalar expects a tiled L1 value")
    idx, limit = val(index), self.faces * self.rows * 16
    if idx.vmin < 0 or idx.vmax >= limit: raise IndexError(f"scalar index [{idx.vmin}, {idx.vmax}] outside [0, {limit})")
    v = node("load_l1", (idx,), self, -(1 << 31), (1 << 31) - 1)
    return v.clamp(*clamp) if clamp is not None else v


def _dtype(x):
  return dtypes.f32 if isinstance(x, L1) and x.dtype not in (dtypes.i32, dtypes.u32) else x.dtype


class Carry:
  def __init__(self, values):
    self._values, self._next = values, None

  def __getattr__(self, name):
    try: return self._values[name]
    except KeyError: raise AttributeError(name) from None

  @property
  def result(self): return self._values

  def next(self, **updates):
    if self._next is not None or updates.keys() != self._values.keys():
      raise ValueError("carry.next must set each carried value exactly once")
    _explicit("carry.next", updates)
    self._next = tuple(updates[k] for k in self._values)


@dataclass(frozen=True)
class _Guard:
  scalar: Val
  lane: sfpu.LaneExpr | MathOps


class _Predicate(Val):
  def __and__(self, other):
    if isinstance(other, (sfpu.LaneExpr, MathOps)): return _Guard(self, other)
    return super().__and__(other)


def _comparison(fn):
  def compare(self, other):
    p = fn(self, other)
    return _Predicate(p.op, p.src, p.arg, p.vmin, p.vmax)
  return compare


class _Index(Val):
  # Val.__and__ only accepts RV32 integers. Keep mixed predicates in the
  # frontend until where() separates the scalar guard and lane condition.
  __eq__, __ne__, __lt__, __le__, __gt__, __ge__ = map(_comparison, (Val.__eq__, Val.__ne__, Val.__lt__, Val.__le__, Val.__gt__, Val.__ge__))


class GraphBuilder:
  """Build a concrete worker program. Inputs in declaration order form the launch ABI."""
  def __init__(self, name, *, grid=None, cores=None, bounds=None):
    self.name, self.workers = name, cores
    self.grid, self.cores = launch_config(grid, cores)
    self.context = dsl.Trace(self.grid, self.cores)  # topology and index bounds only
    self.inputs, self.body, self.lazy, self.params, self._bounds = [], [], {}, [], dict(bounds or {})
    self._depth = 0
    self._iterations, self._written, self._allocated = [], set(), {}

  @cached_property
  def core(self):
    with _using(self.context):
      group = _AllCores(dsl.core.all.root, dsl.core.all.noc, (), self.cores)
      coords = (_Index(x.op, x.src, x.arg, x.vmin, x.vmax) for x in (dsl.core.id, dsl.core.x, dsl.core.y))
      return _Core(self.cores, self.grid, *coords, dsl.core.row, dsl.core.col, group)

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
    """A launch scalar in [lo, hi), passed by keyword: k(*buffers, name=value)."""
    if self._depth: raise ValueError("declare params outside control flow")
    if not isinstance(name, str) or any(n == name for n, _, _ in self.params): raise ValueError(f"invalid or duplicate param {name!r}")
    if type(lo) is not int or type(hi) is not int or lo < -(1 << 31) or hi > 1 << 31: raise ValueError("param bounds must be RV32 integers")
    hi -= 1
    if (b := self._bounds.get(name)) is not None: lo, hi = max(lo, b[0]), min(hi, b[1])
    if lo > hi: raise ValueError(f"{name}: empty param bounds [{lo}, {hi}]")
    self.params.append((name, lo, hi))
    p = param(len(self.params) - 1, name, lo, hi)
    return _Index(p.op, p.src, p.arg, p.vmin, p.vmax)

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
    if op == "pack": self._written.add(dst.id)
    expr = Expr(op, src, dst, opts, dsl._origin())
    if dst is not None and dst.axes: self.lazy[dst.id] = expr
    else: self.body.append(expr)
    return dst

  def _move(self, op, x, **kw):
    _explicit(op, x, kw)
    if x.transpose: raise ValueError("transpose is a math operation")
    shape = (kw["count"], *x.shape) if op == "gather" else x.shape
    return self._emit(op, (x,), self._new(L1, shape, x.dtype), **kw)

  def _math(self, op, src, shape, dtype=dtypes.f32, **opts):
    return self._emit(op, src, self._new(Math, shape, dtype, _axes((src, opts))), **opts)

  def _lane(self, name, *args, **kw):
    xs = [x for x in args if isinstance(x, MathOps)]
    if not xs: return dsl.where(*args)
    if {x.rows for x in xs} == {1, 16}:
      args = tuple(x.bcast(row=0) if isinstance(x, MathOps) and x.rows == 1 else x for x in args)
      xs = [x for x in args if isinstance(x, MathOps)]
    # Use the SFPU's own promotion rules, including scalar branches of where.
    lanes = [sfpu.LParam(i, _dtype(x)) if isinstance(x, MathOps) else x for i, x in enumerate(args)]
    if name in ("where", "maximum", "minimum"): dtype = getattr(sfpu, name)(*lanes).dtype
    elif name.startswith("sfpu."): dtype = getattr(sfpu, name[5:])(*lanes, **kw).dtype
    elif name.startswith("__") or name in ("cast", "bitcast"): dtype = getattr(lanes[0], name)(*lanes[1:]).dtype
    else: dtype = _dtype(xs[0])
    return self._math("lane", args, max(xs, key=lambda x: x.faces).shape, dtype, name=name, **kw)

  def _reduce(self, op, x, over):
    if isinstance(over, Axis):
      if over.arg not in x.axes: raise ValueError("reduction axis does not occur in the expression")
      dst = self._new(Math, x.shape, _dtype(x), x.axes - {over.arg})
      return self._emit("fold", (x,), dst, axis=over, kind=op)
    shape = x.shape
    if over is None: shape = (1, 16)
    elif over == dsl.rows and x.rows != 1:
      shape = (*x.shape[:-2], *((x.shape[-2] // 16,) if x.shape[-2] > 16 else ()), 1, x.shape[-1])
    return self._math("reduce", (x,), shape, kind=op, over=over)

  def mma(self, *args, T=False, fidelity=None):
    if len(args) not in (2, 3): raise TypeError("expected mma([acc,] left, right)")
    left, right = args[-2:]
    if not isinstance(left, L1) or not isinstance(right, L1) or left.transpose: raise TypeError("mma expects L1 left and right operands")
    if len(args) == 3 and not isinstance(args[0], Math): raise TypeError("mma accumulator must be a Math expression")
    shape = args[0].shape if len(args) == 3 else (left.rows * left.faces, 16 * right.faces)
    return self._math("mma", args, shape, T=T ^ right.transpose, fidelity=fidelity)

  def elwadd(self, left, right):
    """FPU elementwise left + right of two L1 operands. Use right.T to transpose the right operand."""
    if not isinstance(left, L1) or not isinstance(right, L1) or left.transpose: raise TypeError("elwadd expects L1 left and right operands")
    if left.shape != right.shape or left.rows != 16: raise ValueError("elwadd expects matching full faces")
    return self._math("elwadd", (left, right), left.shape, T=right.transpose)

  def stack(self, *values):
    """Stack matching math values along a new leading axis."""
    if not values or any(not isinstance(x, MathOps) for x in values): raise TypeError("stack expects math values")
    x = values[0]
    if any(v.shape != x.shape or v.rows != x.rows or _dtype(v) is not _dtype(x) for v in values): raise ValueError("stack needs matching values")
    return self._math("stack", values, (len(values), *x.shape), _dtype(x))

  @cached_property
  def sfpu(self): return _Sfpu(self)

  def zeros(self, shape, dtype=dtypes.f32): return self._math("zero", (), shape, dtype)
  def full(self, shape, value): return self.zeros(shape) + value
  def splat(self, v, shape=(1, 16)): return self._math("splat", (v,), shape, dtypes.i32)
  def where(self, p, x, y):
    if isinstance(p, _Guard): return self.where(p.scalar, self.where(p.lane, x, y), y)
    if isinstance(p, (Val, bool)) and (isinstance(x, MathOps) or isinstance(y, MathOps)):
      if isinstance(x, (int, float)): x = self.full(y.shape, x)
      if isinstance(y, (int, float)): y = self.full(x.shape, y)
      if x.shape != y.shape or _dtype(x) is not _dtype(y): raise ValueError("scalar where needs matching shapes and dtypes")
      return self._math("select", (val(p), x, y), x.shape, _dtype(x))
    return self._lane("where", p, x, y)
  lane, lane_row, lane_col, rect = staticmethod(dsl.lane), staticmethod(dsl.lane_row), staticmethod(dsl.lane_col), staticmethod(dsl.rect)

  def range(self, n):
    n = val(n)
    if n.vmin <= 0: raise ValueError("lazy reductions require a positive length")
    return Axis("axis", (), object(), 0, n.vmax - 1, dtypes.i32, length=n)

  @contextmanager
  def _block(self, body, pred=None):
    outer, self.body = self.body, body
    self._depth += 1
    if pred is not None: self.context.bounds_stack.append(dsl._constraints(pred))
    try: yield
    finally:
      if pred is not None: self.context.bounds_stack.pop()
      self._depth -= 1
      self.body = outer

  def loop(self, n, *, carry=None):
    _explicit("loop", n, carry)
    n = val(n)
    initial = tuple((carry or {}).values())
    if any(not isinstance(x, MathOps) or x.g is not self for x in initial): raise ValueError("carry expects this graph's local or math values")
    args = tuple(self._new(Math, x.shape, _dtype(x)) for x in initial)
    loop = Loop(_Index("iter", (), object(), 0, max(0, n.vmax - 1)), n, [], initial, args, dsl._origin())
    self.body.append(loop)
    state = Carry(dict(zip(carry or {}, args)))
    self._iterations.append((loop.index, loop.index))
    with self._block(loop.body):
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
    branch = Branch(val(pred), [])
    self.body.append(branch)
    with self._block(branch.taken, branch.pred): yield

  @contextmanager
  def otherwise(self):
    if not self.body or not isinstance(b := self.body[-1], Branch) or b.other is not None:
      raise ValueError("otherwise must follow when")
    b.other = []
    with self._block(b.other, ~b.pred): yield

  def build(self, *outputs):
    if any(not isinstance(x, Memory) or x.g is not self for x in outputs): raise ValueError("return this graph's L1 or DRAM outputs")
    if self._depth: raise ValueError("unclosed region")
    if not outputs: outputs = tuple(e.dst for e in self.body if isinstance(e, Expr) and e.op == "dram")
    ap = AuthoredProgram(self.name, self.grid, self.cores, tuple(self.inputs), outputs, tuple(self.body), dict(self.lazy), tuple(self.params))
    return BuiltKernel(ap, self.workers)


class _Sfpu:
  """The raw SFPU intrinsics of compiler/sfpu.py on math values: g.sfpu.exexp(x), g.sfpu.lut6(x, slopes, offsets)."""
  def __init__(self, g): self.g = g

  def __getattr__(self, name):
    fn = getattr(sfpu, name)
    if not callable(fn) or isinstance(fn, type): return fn
    def intrinsic(*args, **kw):
      return self.g._lane(f"sfpu.{name}", *args, **kw) if any(isinstance(x, MathOps) for x in args) else fn(*args, **kw)
    return intrinsic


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
    self.readers = Counter()
    def count(body):
      for e in body:
        if isinstance(e, Branch):
          count(e.taken)
          count(e.other or ())
          continue
        if isinstance(e, Loop): count(e.body)
        src = (*e.initial, *e.backedge) if isinstance(e, Loop) else e.src
        self.readers.update(x.id for x in src if isinstance(x, Math))
    count(ap.body)
    count(ap.lazy.values())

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
    if isinstance(following, Expr) and following.op == "mma":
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
    result = acc.mvmul(self.held["B"][1], self.held["A"][1], fidelity=e.opts["fidelity"]).value
    self.notes.append(f"{result.ref} = mma, {', '.join(decisions)}")
    return result

  def fold(self, e):
    axis, kind = e.opts["axis"], e.opts["kind"]
    x, = e.src
    root = self.ap.lazy.get(x.id)
    fused = kind == "sum" and root is not None and x is root.dst and root.op == "mma" and len(root.src) == 2
    # Collect the DAG up to nested reductions, which schedule their own axes.
    ordered = {}
    def visit(v):
      if not isinstance(v, Math) or v.id not in self.ap.lazy or v.id in ordered: return
      expr = self.ap.lazy[v.id]
      if expr.op != "fold":
        for dep in expr.src: visit(dep)
      ordered[v.id] = expr
    visit(x)
    if fused: del ordered[x.id]
    acc = dsl.zeros(x.shape, _dtype(x)) if kind == "sum" else dsl.full(x.shape, float("-inf"))
    r = self.t.begin("RANGE", self.scalar(axis.length))
    self.indices[axis.arg] = r.index
    self.block(tuple(ordered.values()))
    if fused: self.mma(root, acc)
    else:
      y = self.math(x)
      acc.set(acc.value + y if kind == "sum" else acc.value.maximum(y))
    self.t.end_loop(r)
    del self.indices[axis.arg]
    for key in ordered: self.values.pop(key)
    self.barrier()
    return acc.value

  def barrier(self):
    self.loads.clear()
    self.held.clear()

  def loop(self, loop):
    states = [dsl.var(self.math(x)) for x in loop.initial]
    self.barrier()
    bound = self.scalar(loop.bound)
    # Short triangular folds can be lifted by the verifier as a bounded
    # recurrence. Keep loops with explicit movement at their original trips.
    guarded = (states and bound.op != "const" and bound.vmax <= 64
               and all(isinstance(e, Expr) and isinstance(e.dst, MathOps) and (isinstance(e.dst, Math) or
                       (e.op == "pack" and e.opts["to"] is None)) for e in loop.body))
    r = self.t.begin("RANGE", bound.vmax if guarded else bound)
    self.t.ops[r.opener] = replace(self.t.ops[r.opener], origin=loop.origin)
    self.indices[loop.index.arg] = r.index
    for x, acc in zip(loop.arguments, states): self.values[x.id] = acc.value
    def step():
      self.block(loop.body)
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
      self.block(b.taken if pred.vmin else b.other or ())
      return
    with dsl.when(pred): self.block(b.taken)
    if b.other is not None:
      with dsl.otherwise(): self.block(b.other)
    self.barrier()

  def selections(self, body):
    """Sink pure producers used exclusively by one arm into that arm."""
    body = list(body)
    for i in reversed(range(len(body))):
      e = body[i]
      if not isinstance(e, Expr) or e.op != "select": continue
      arms = []
      for x in e.src[1:]:
        needed, arm = Counter([x.id]), []
        for j in reversed(range(i)):
          dep = body[j]
          if dep is None: continue
          if not isinstance(dep, Expr) or dep.op in ("write", "pack"): break
          if not isinstance(dep.dst, Math) or not needed[dep.dst.id] or needed[dep.dst.id] != self.readers[dep.dst.id]: continue
          arm.append(dep)
          needed.update(a.id for a in dep.src if isinstance(a, Math))
          body[j] = None
        arms.append(tuple(reversed(arm)))
      body[i] = replace(e, opts=dict(arms=arms))
    return (e for e in body if e is not None)

  def select(self, e):
    pred, x, y = e.src
    pred = self.scalar(pred)
    def arm(i):
      self.block(e.opts["arms"][i])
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
      case "select": return self.select(e)
      case "stack": return dsl.stack(*map(self.math, src))
      case "elwadd":
        left, right = map(self.value, src)
        return dsl.elwadd(left.unpack_b(), right.unpack_a(T=kw["T"]))
      case "zero": return dsl.zeros(out.shape, out.dtype).value
      case "splat": return dsl.splat(self.scalar(src[0]), out.shape)
      case "mma": return self.mma(e, following=following)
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

  @staticmethod
  def schedule(body):
    """Let independent reads and broadcasts precede pending lane operations.

    Preserve movement order. A pack, control boundary or other consumer of
    the deferred math always flushes it in its original scope.
    """
    pending = []
    for e in body:
      if isinstance(e, Expr):
        if e.op == "lane":
          pending.append(e)
          continue
        if e.op in ("read", "multicast", "send", "gather", "exchange") or (e.op == "bcast" and isinstance(e.src[0], L1)):
          yield e
          continue
      yield from pending
      pending.clear()
      yield e
    yield from pending

  def prepare_lanes(self, body, start):
    """Move independent L1 loads ahead of the entire lane expression run."""
    ops = self.t.ops
    base = len(ops)
    for e in islice(body, start, None):
      if not isinstance(e, Expr) or e.op != "lane": break
      for x in e.src:
        if isinstance(x, L1): self.math(x)
    # unpack_dst may emit exponent correction for FP16 and E4M3. These
    # lane ops depend only on their widen, so fuse them with the user math.
    loads = sorted(ops[base:], key=lambda o: o.kind == "SFPU")
    ops[base:] = [replace(o, id=i) for i, o in enumerate(loads, base)]

  def block(self, body):
    body = tuple(self.schedule(self.selections(body)))
    self.barrier()
    for i, e in enumerate(body):
      if isinstance(e, Loop):
        self.loop(e)
        continue
      if isinstance(e, Branch):
        self.branch(e)
        continue
      if e.op != "mma": self.held.clear()
      start = len(self.t.ops)
      if e.op == "lane" and (not i or getattr(body[i-1], "op", None) != "lane"): self.prepare_lanes(body, i)
      result = self.expr(e, body[i+1] if i+1 < len(body) else None)
      if e.dst is not None and (e.op != "pack" or e.opts["to"] is None): self.values[e.dst.id] = result
      for j in range(start, len(self.t.ops)):
        self.t.ops[j] = replace(self.t.ops[j], origin=e.origin)

  def run(self):
    t, ap = self.t, self.ap
    t.params = list(ap.params)
    with _using(t):
      for x in ap.inputs:
        ref = t.new(x.space, x.tiles, x.dtype, x.rows, block=x.block, valid=x.valid)
        t.inputs.append(ref)
        self.values[x.id] = dsl._wrap(ref)
      self.block(ap.body)
      result = tuple(map(self.value, ap.outputs))
      # The existing validator needs just the completed trace and return values.
      outputs, updates = dsl.Kernel._validate_outputs(None, t, result)
    p = KernelProgram(ap.name, ap.grid, ap.cores, tuple(t.inputs), outputs, tuple(t.ops), params=ap.params, updates=updates,
                      scratch=tuple(t.scratch_l1.values()), return_count=len(result), lowering_notes=tuple(self.notes))
    return _fit(p, t)


# Probe selection and coalescing, but keep only edits to the trace. In
# particular, never hand selected plans or placement copies to the verifier.
def _lane_passes(ops):
  """Reconstruct the single-consumer groups of _fuse, including pinned cuts."""
  users = ProgramIndex(ops).users
  roots, groups = {}, {}
  for o in reversed(ops):
    if not isinstance(o.arg, Lanes):
      if isinstance(o.arg, Region) or any(x.space == "Dst" for x in (*o.src, *o.dst)): roots.clear()
      continue
    x, = o.dst
    consumers = {roots.get(u.id) for u in users[x.id]}
    root = consumers.pop() if len(consumers) == 1 else None
    if not root or o.arg.pinned or root.dst[0].faces != x.faces: root = o
    roots[o.id] = root
    groups.setdefault(root.id, []).append(o)
  return {k: v[::-1] for k, v in groups.items()}


def _split_pass(p, group, reason):
  cut = group[(len(group) - 1) // 2]
  ops = tuple(replace(o, arg=replace(o.arg, pinned=True)) if o.id == cut.id else o for o in p.ops)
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


def _spill(p, x, t):
  """Pack once and reload in the consuming arm, before its fused lane pass."""
  buf = t.like(x, "L1", scope=x.scope)
  idx = ProgramIndex(p.ops)
  passes = _lane_passes(p.ops)
  starts = {o.id: group[0].id for group in passes.values() for o in group}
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


def _fit(p, t):
  reloads = set()
  while True:
    try: selected = lower.select(p)
    except sfpu.SFPUError:
      for group in _lane_passes(p.ops).values():
        if len(group) == 1: continue
        try: lower._lane_group(group, False)
        except sfpu.SFPUError as error:
          p = _split_pass(p, group, str(error).split(" (")[0])
          break
      else: raise
      continue
    # A long reduction can use few LRegs yet need all its inputs resident in
    # Dst. Split that pass before spilling, so its reloads can fit as well.
    for op in selected.ops:
      if op.kind == "SFPU" and len({x.id for x in op.src}) > 8:
        group = _lane_passes(p.ops).get(op.id, ())
        if len(group) > 1:
          p = _split_pass(p, group, "Dst operands")
          break
    else:
      overflow = _pressure(selected, reloads)
      if overflow is None: return p
      op, victim = overflow
      start = t.next_id
      p = _spill_join(p, op, t) if victim is None else _spill(p, victim, t)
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
    upd = dict(p.updates)
    out = tuple(
      ins[upd[i]] if i in upd else (
        Buffer.l1(x.buffer(), device=card, cores=(1 << p.cores) - 1) if x.space == "L1" else graph.empty(x.buffer(), device=card)
      )
      for i, x in enumerate(p.outputs)
    )
    reads, writes, values = [x.mem for x in ins], [x.mem for x in out], []
    for name, lo, hi in p.params:
      if name not in scalars: raise TypeError(f"{self.__name__}: missing launch scalar {name!r}")
      v = scalars[name]
      if isinstance(v, Param): values.append(replace(v, bounds=(lo, hi)))
      elif type(v) is not int or not lo <= v <= hi: raise ValueError(f"param {name}={v!r} outside [{lo}, {hi}]")
      else: values.append(v)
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
      g = GraphBuilder(self.fn.__name__, grid=grid, cores=self.cores, bounds=dict(bounds))
      result = self.fn(g, *(None if s is None else g.input(s) for s in inputs), **self.options)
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
