"""Author movement in program order and math as expressions over local tiles.

A block orders effects and provides a topological order for its pure expressions.
Expressions with free axes stay in the DAG until a reduction binds them. Only
_Lower creates register tokens, assigns trace ids and opens trace regions.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from inspect import Parameter, Signature
from itertools import islice
from math import prod

from tinybh.dtype import AddrSpace, dtypes
from tinybh.helpers import VIZ
from tinybh.runtime.buffer import Buffer
from tinybh.runtime.grid import Grid
from . import TT_KERNEL_CACHE, cached_emit, dsl, sfpu
from .emit import launch_config
from .ir import KernelProgram, MemRef, Val, node, val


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


@dataclass(frozen=True, eq=False)
class Value:
  g: GraphBuilder
  ref: MemRef
  axes: frozenset = frozenset()
  transpose: bool = False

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
    if isinstance(self, L1): x.pack(to=dst)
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

  def pack(self, dtype=None, *, to=None, add=None, round=None, relu=False, **kw):  # noqa: A002
    _explicit("pack", self, to, add)
    out = to if to is not None else self.g._new(L1, self.shape, dtype or _dtype(self))
    self.g._emit("pack", (self,), out, dtype=dtype, to=to, add=add, round=round, relu=relu, **kw)
    return out


for _name in (*dsl.MATH_APPROX, *dsl.MATH_EXACT, "log", "maximum", "minimum", "cast", "bitcast", "trunc", "eval", "stoch_round"):
  setattr(MathOps, _name, _method(_name))


class Math(MathOps): pass


class L1(MathOps, Memory):
  @property
  def T(self): return replace(self, transpose=not self.transpose)
  def send(self, **kw): return self.g._move("send", self, **kw)
  def gather(self, **kw): return self.g._move("gather", self, **kw)
  def exchange(self): return self.g._move("exchange", self)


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


class GraphBuilder:
  """Build a concrete worker program. Inputs in declaration order form the launch ABI."""
  def __init__(self, name, *, grid=None, cores=None):
    self.name, self.workers = name, cores
    self.grid, self.cores = launch_config(grid, cores)
    self.context = dsl.Trace(self.grid, self.cores)  # topology and index bounds only
    self.inputs, self.body, self.lazy = [], [], {}
    self._depth = 0

  @property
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

  def dram(self, shape, dtype=None):
    if self._depth: raise ValueError("declare outputs outside control flow")
    return self._emit("dram", (), self._new(DRAM, shape, dtype))

  def l1(self, shape, dtype=None): return self._emit("l1", (), self._new(L1, shape, dtype))

  def _emit(self, op, src, dst=None, **opts):
    for x in (*src, dst, opts.get("to")):
      if isinstance(x, Value) and x.g is not self: raise ValueError("value belongs to another graph")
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

  def zeros(self, shape, dtype=dtypes.f32): return self._math("zero", (), shape, dtype)
  def full(self, shape, value): return self.zeros(shape) + value
  def splat(self, v, shape=(1, 16)): return self._math("splat", (v,), shape, dtypes.i32)
  def where(self, p, x, y): return self._lane("where", p, x, y)
  lane_row, lane_col, rect = staticmethod(dsl.lane_row), staticmethod(dsl.lane_col), staticmethod(dsl.rect)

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
    loop = Loop(node("iter", (), object(), 0, max(0, n.vmax - 1)), n, [], initial, args, dsl._origin())
    self.body.append(loop)
    state = Carry(dict(zip(carry or {}, args)))
    with self._block(loop.body):
      yield loop.index if carry is None else (loop.index, state)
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
    if first: yield Span(0, 0, first, first, True, first == n)
    count, rem = divmod(hi - lo, size)
    index = int(bool(first))
    if count:
      for i in self.loop(count):
        start = lo + i * size
        yield Span(index + i, start, start + size, size, False if first else i == 0, False if last or rem else i == count - 1)
    if rem: yield Span(index + count, hi - rem, hi, rem, hi == rem, not last)
    if last: yield Span(index + count + bool(rem), hi, n, last, hi == 0, True)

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
    ap = AuthoredProgram(self.name, self.grid, self.cores, tuple(self.inputs), outputs, tuple(self.body), dict(self.lazy))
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
    self.values, self.indices, self.loads, self.held = {}, {}, {}, {}
    self.notes = []

  def scalar(self, v):
    if isinstance(v, tuple): return tuple(map(self.scalar, v))
    if not isinstance(v, Val): return v
    if v.op in ("iter", "axis"):
      if v.arg not in self.indices: raise ValueError("index escapes its loop or lazy reduction")
      return self.indices[v.arg]
    if not v.src: return v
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
    r = self.t.begin("RANGE", self.scalar(loop.bound))
    self.t.ops[r.opener] = replace(self.t.ops[r.opener], origin=loop.origin)
    self.indices[loop.index.arg] = r.index
    for x, acc in zip(loop.arguments, states): self.values[x.id] = acc.value
    self.block(loop.body)
    # Resolve all values before mutating any state (simultaneous backedges).
    updates = [self.math(x) for x in loop.backedge]
    for acc, y in zip(states, updates, strict=True): acc.set(y)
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
      case "zero": return dsl.zeros(out.shape, out.dtype).value
      case "splat": return dsl.splat(self.scalar(src[0]), out.shape)
      case "mma": return self.mma(e, following=following)
      case "fold": return self.fold(e)
      case "reduce": return getattr(self.math(src[0]), kw["kind"])(over=kw["over"])
      case "bcast": return self.math(src[0]).bcast(**kw)
      case "lane":
        args = tuple(map(self.math, src))
        if kw["name"] == "where": return dsl.where(*args)
        return getattr(args[0], kw["name"])(*args[1:], **{k: v for k, v in kw.items() if k != "name"})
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
    body = tuple(self.schedule(body))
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
    with _using(t):
      for x in ap.inputs:
        ref = t.new(x.space, x.tiles, x.dtype, x.rows, block=x.block, valid=x.valid)
        t.inputs.append(ref)
        self.values[x.id] = dsl._wrap(ref)
      self.block(ap.body)
      result = tuple(map(self.value, ap.outputs))
      # The existing validator needs just the completed trace and return values.
      outputs, updates = dsl.Kernel._validate_outputs(None, t, result)
    return KernelProgram(ap.name, ap.grid, ap.cores, tuple(t.inputs), outputs, tuple(t.ops), updates=updates,
                         scratch=tuple(t.scratch_l1.values()), return_count=len(result), lowering_notes=tuple(self.notes))


def lower_authored(ap: AuthoredProgram) -> KernelProgram:
  return _Lower(ap).run()


class BuiltKernel(dsl.Kernel):
  """A concrete specialization. Use the existing launch, capture and verifier ABI.

  There is no Python function to re-trace or introspect. A fixed positional
  signature lets CommandGraph and the verifier bind the actual input buffers.
  """
  def __init__(self, ap, workers):
    self.authored, self.cores, self.__name__ = ap, workers, ap.name
    self.sig = Signature(Parameter(f"arg{i}", Parameter.POSITIONAL_ONLY) for i in range(len(ap.inputs)))
    self.trace = lower_authored(ap)
    self._cache = {}

  def lower(self, *args, grid=None, to="emit"):
    p = self.trace
    if grid is not None and grid != p.grid: raise ValueError("grid differs from the built graph")
    if args:
      bound = self.sig.bind(*args)
      for x, b in zip(p.inputs, args):
        if not isinstance(b, Buffer) or b.replace(cores=None).key != x.buffer().key: raise TypeError("graph input layout mismatch")
        if b.core_mask is not None and b.core_mask & ((1 << p.cores) - 1) != (1 << p.cores) - 1: raise ValueError("missing L1 workers")
      _, _, limit = self._resolve_device(bound, p.grid)
      p = replace(p, l1_limit=limit)
    if not TT_KERNEL_CACHE or VIZ or to == "trace": return p.lower(to)
    key = to, p.l1_limit
    if key not in self._cache: self._cache[key] = cached_emit(p) if to == "emit" else p.lower(to)
    return self._cache[key]


def build_kernel(fn, *inputs, grid=None, cores=None, **kw):
  """Call fn(g, *handles, **static_options) once and bind its returned outputs.

  Pass descriptors or live buffers in input order. The result can be inspected
  offline with .lower(to="trace") or launched with kernel(*live_buffers).
  """
  if grid is None:
    grid = next((s.card.grid for s in inputs if isinstance(s, Buffer) and s.mem is not None), None)
  g = GraphBuilder(fn.__name__, grid=grid, cores=cores)
  result = fn(g, *map(g.input, inputs), **kw)
  return g.build(*(() if result is None else dsl._tuple(result)))
