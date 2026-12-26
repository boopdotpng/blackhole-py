"""Trace ordinary Python once. Only RANGE and IF introduce symbolic control flow."""

from __future__ import annotations

import inspect
import sys
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import update_wrapper
from itertools import count

from tinybh.arch import FACE_ROWS, SRCA_MAX_FACES, SRCB_MAX_FACES
from tinybh.dtype import AddrSpace, BoundedDType, DTypeUnion, dtypes
from tinybh.helpers import VIZ
from tinybh.runtime import P150, CommandGraph
from tinybh.runtime.buffer import TILED, Buffer
from tinybh.runtime.graph import Param, _capture

from .uop import (
  BRISC,
  CFG,
  MATH,
  NCRISC,
  PACK,
  RELEASE,
  TX,
  UNPACK,
  Base,
  DstCoord,
  KernelProgram,
  MemRef,
  Op,
  Region,
  Row as DstRow,
  alu,
  has_param,
  node,
  param,
  val,
)

_current = ContextVar("kernel_trace")


def _origin():
  f = sys._getframe(2)
  while f and f.f_globals.get("__package__") == __package__:
    f = f.f_back
  return f"{f.f_code.co_filename}:{f.f_lineno}" if f else ""


def _tuple(x):
  return x if isinstance(x, tuple) else (x,)


class Trace:
  def __init__(self, grid, cores):
    self.grid, self.cores = grid, cores
    self.ops, self.scope = [], ()
    self.ids, self.owner = count(), object()
    self.inputs, self.outputs, self.params = [], [], []

  def new(self, space, shape, dtype, rows=16, **kw):
    if rows not in FACE_ROWS or any(type(n) is not int or n <= 0 for n in shape):
      raise ValueError("invalid tile shape")
    return MemRef(next(self.ids), space, tuple(shape), dtype, rows, owner=self.owner, scope=kw.pop("scope", self.scope), **kw)

  def like(self, x, space=None, **kw):
    return self.new(space or x.space, x.shape, kw.pop("dtype", x.dtype), x.rows, valid=x.valid, **kw)

  def use(self, x):
    if x.owner is not self.owner:
      raise ValueError("value belongs to another trace")
    if self.scope[: len(x.scope)] != x.scope:
      raise ValueError(f"{x} escapes its region: return it through fold or cond")
    self.scalar(x.offset)

  def scalar(self, v):
    if v.op == "index" and v.arg not in self.scope:
      raise ValueError(f"{v} escapes its loop")
    for s in v.src:
      self.scalar(s)

  def emit(self, kind, src=(), dst=(), arg=None, role=None):
    for x in src:
      self.use(x)
    op = Op(len(self.ops), kind, tuple(src), tuple(dst), arg, role, _origin(), self.scope)
    self.ops.append(op)
    return dst[0] if len(dst) == 1 else tuple(dst)

  def begin(self, kind, n, init=()):
    n = val(n)
    self.scalar(n)
    i = len(self.ops)
    idx = None
    if kind == "RANGE":
      if n.vmin < 0:
        raise ValueError("negative trip count")
      idx = node("index", (), i, 0, max(0, n.vmax - 1))
    region = Region(i, n, idx)
    body = self.scope + (i,)
    args = tuple(self.like(x, scope=body) for x in init)
    self.emit(kind, init, args, region)
    self.scope = body
    return region, args

  def end(self, r, results=()):
    self.scope = self.scope[:-1]
    out = tuple(self.like(x) for x in results)
    self.emit("END", dst=out, arg=r)
    return out


def _yield(r, xs, expected):
  if len(xs) != len(expected) or any(not isinstance(x, MemRef) or x.signature != y.signature for x, y in zip(xs, expected)):
    raise TypeError("YIELD must match arity, space, shape, dtype, face and validity")
  _current.get().emit("YIELD", xs, arg=r)


def fold(n, init, fn):
  t, initial = _current.get(), _tuple(init)
  if not initial or any(not isinstance(x, MemRef) or x.space != "Dst" for x in initial):
    raise TypeError("fold expects Dst values")
  r, args = t.begin("RANGE", n, initial)
  result = fn(r.index, *args)
  if isinstance(result, tuple) != isinstance(init, tuple):
    raise TypeError("fold body must preserve tuple structure")
  _yield(r, _tuple(result), initial)
  out = t.end(r, initial)
  return out if isinstance(init, tuple) else out[0]


def loop(n):
  t = _current.get()
  r, _ = t.begin("RANGE", n)
  yield r.index
  t.end(r)


@contextmanager
def on(pred):
  t = _current.get()
  r, _ = t.begin("IF", pred)
  yield
  t.end(r)


def cond(pred, then_fn, else_fn):
  t = _current.get()
  r, _ = t.begin("IF", pred)
  yes = then_fn()
  xs = _tuple(yes)
  if not xs or any(not isinstance(x, MemRef) or x.space != "Dst" for x in xs):
    raise TypeError("cond expects Dst values")
  _yield(r, xs, xs)
  t.scope = t.scope[:-1]
  t.emit("ELSE", arg=r)
  t.scope += (~r.opener,)
  no = else_fn()
  if isinstance(yes, tuple) != isinstance(no, tuple):
    raise TypeError("cond branches must preserve tuple structure")
  _yield(r, _tuple(no), xs)
  out = t.end(r, xs)
  return out if isinstance(yes, tuple) else out[0]


def where(p, x, y):
  return alu("select", p, x, y)


class _Core:
  @property
  def id(self):
    return node("special", (), "id", 0, _current.get().cores - 1)

  @property
  def x(self):
    return node("special", (), "x", 0, _current.get().grid.cols - 1)

  @property
  def y(self):
    return node("special", (), "y", 0, _current.get().grid.rows - 1)


core = _Core()


def shard(n):
  if type(n) is not int or n < 1:
    raise ValueError("shard expects a positive static size")
  q, r = divmod(n, _current.get().cores)
  if not r:
    for i in loop(q):
      yield core.id * q + i
    return
  start = core.id * q + where(core.id < r, core.id, r)
  for i in loop(q + (core.id < r)):
    yield start + i


class _Spec:
  def __init__(self, rows):
    self.rows = rows

  def __getitem__(self, key):
    dt, *shape = _tuple(key)
    return Buffer(tuple(shape) or (1,), dt, face=self.rows)


Tile, Row = _Spec(16), _Spec(1)


class _L1:
  def __getitem__(self, spec):
    return spec.replace(space=AddrSpace.LOCAL)


L1 = _L1()


def _buffer(x):
  return Buffer(x.shape, x.dtype, face=x.rows, valid=x.valid, space=AddrSpace.LOCAL if x.space == "L1" else AddrSpace.GLOBAL)


class dram:
  @staticmethod
  def alloc(shape, dtype=dtypes.f32, *, face=16):
    t = _current.get()
    if t.scope:
      raise ValueError("allocate outputs outside control flow")
    s = _buffer(shape) if isinstance(shape, MemRef) else shape if isinstance(shape, Buffer) else Buffer(shape, dtype, face=face)
    x = t.new("DRAM", s.shape, s.dtype, s.face[0], valid=s.valid)
    t.outputs.append(x)
    return x


class noc:
  @staticmethod
  def read(x, *, stages=None):
    t = _current.get()
    if x.space != "DRAM" or any(o.id == x.id for o in t.outputs):
      raise ValueError("expected immutable DRAM input")
    depth = stages if stages is not None else (2 if t.scope else 1)
    if type(depth) is not int or depth < 1:
      raise ValueError("invalid ring depth")
    return t.emit("COPY", (x,), (t.like(x, "L1", stages=depth),), "read", BRISC)

  @staticmethod
  def write(x, *, to):
    t = _current.get()
    t.use(to)
    if not any(o.id == to.id for o in t.outputs):
      raise ValueError("inputs are immutable")
    if x.pitch != 1:
      raise ValueError("expected contiguous DMA source")
    if x.space != "L1" or (x.faces, x.rows, x.dtype) != (to.faces, to.rows, to.dtype):
      raise TypeError("write shape or dtype mismatch")
    t.emit("COPY", (x,), (to,), "write", NCRISC)


class dst:
  @staticmethod
  def zeros(shape, dtype=dtypes.f32, *, face=16):
    t = _current.get()
    if isinstance(shape, Buffer):
      shape, dtype, face = shape.shape, shape.dtype, shape.face[0]
    return t.emit("MAP", dst=(t.new("Dst", _tuple(shape), dtype, face),), arg="zero", role=MATH)


@dataclass(frozen=True)
class Block:
  kind: str
  body: tuple
  inplace: bool = False


def _move(space, x, T=False):
  t = _current.get()
  if x.space != "L1":
    raise TypeError("unpack requires L1")
  if T and (space != "A" or x.rows != 16):
    raise ValueError("transpose requires full SrcA faces")
  if space in ("A", "B") and x.faces > (SRCA_MAX_FACES if space == "A" else SRCB_MAX_FACES):
    raise ValueError(f"too many faces for Src{space}")
  return t.emit("MOVE", (x,), (t.like(x, space),), "transpose" if T else "unpack", UNPACK)


class unpack:
  @staticmethod
  def a(x, T=False):
    return _move("A", x, T)

  @staticmethod
  def b(x):
    return _move("B", x)

  @staticmethod
  def dst(x):
    if x.space == "L1" and x.dtype is dtypes.f32:
      return _move("Dst", x)
    if x.space == "L1":
      x = unpack.a(x)
    if x.space != "A":
      raise TypeError("expected L1 or SrcA")
    t = _current.get()
    return t.emit("MOVE", (x,), (t.like(x, "Dst", dtype=dtypes.f32),), "widen", MATH)


@dataclass(frozen=True)
class Matrix:
  kind: str
  fidelity: int | None


class fpu:
  @staticmethod
  def mvmul(acc, b, a, *, fidelity=None):
    if (acc.space, b.space, a.space) != ("Dst", "B", "A"):
      raise TypeError("mvmul expects Dst, SrcB, SrcA")
    if acc.faces != b.faces * a.faces or acc.rows != b.rows or a.rows != 16:
      raise ValueError("mvmul shape mismatch")
    t = _current.get()
    return t.emit("FPU", (acc, b, a), (t.like(acc),), Matrix("mma", fidelity), MATH)

  @staticmethod
  def add(b, a):
    if (b.space, a.space) != ("B", "A") or b.shape != a.shape or b.rows != a.rows or a.rows != 16:
      raise TypeError("expected matching full B,A faces")
    t = _current.get()
    return t.emit("FPU", (b, a), (t.like(b, "Dst", dtype=dtypes.f32),), Matrix("add", 1), MATH)


def lane_map(kind, *xs):
  t = _current.get()
  x = xs[0]
  if any(type(y) in (float, int) for y in xs):
    return sfpu.map(lambda a: a._bin(kind, xs[1]), x)
  if any(y.space != "Dst" or y.signature != x.signature for y in xs):
    raise TypeError("expected matching Dst values")
  return t.emit("MAP", xs, (t.like(x),), kind, MATH)


def _unary(name):
  def fn(x, *, approx=None):
    if approx not in (None, "fast", "exact"):
      raise ValueError("expected approx='exact' or 'fast'")
    if approx == "fast" and (name + "_fast" not in vars(sfpu)):
      raise ValueError(f"no fast variant of {name}")
    return lane_map(name + ("_fast" if approx == "fast" else ""), x)

  fn.__name__ = name
  return staticmethod(fn)


class sfpu:
  exp, exp2, log2, recip, sqrt, rsqrt = map(_unary, ("exp", "exp2", "log2", "recip", "sqrt", "rsqrt"))
  sigmoid, silu, tanh, gelu = map(_unary, ("sigmoid", "silu", "tanh", "gelu"))
  recip_fast, exp_fast, exp2_fast, rsqrt_fast = map(_unary, ("recip_fast", "exp_fast", "exp2_fast", "rsqrt_fast"))
  sigmoid_fast, silu_fast, tanh_fast, gelu_fast = map(_unary, ("sigmoid_fast", "silu_fast", "tanh_fast", "gelu_fast"))

  @staticmethod
  def map(fn, *xs):
    from . import lregs as lr

    expr = fn(*(lr.LParam(i, x.dtype) for i, x in enumerate(xs)))
    if not isinstance(expr, lr.LaneExpr) or expr.dtype is not dtypes.f32:
      raise TypeError("expected a float32 lane expression")
    return lane_map(expr, *xs)

  @staticmethod
  def maximum(x, y):
    return lane_map("maximum", x, y)

  @staticmethod
  def row_sum(x):
    return _reduce(x, "row_sum")

  @staticmethod
  def row_max(x):
    return _reduce(x, "row_max")

  @staticmethod
  def sum(x, *, over=all):
    if over is not all:
      raise ValueError("use row_sum for a row reduction")
    return _reduce(x, "sum_all")


def _reduce(x, kind):
  if x.space != "Dst":
    raise TypeError("reduction requires Dst")
  t = _current.get()
  out = t.new("Dst", (), x.dtype, 1) if kind == "sum_all" else t.like(x)
  return t.emit("REDUCE", (x,), (out,), kind, MATH)


def log(x):
  return sfpu.log2(x) * 0.6931471805599453


def pack(x, *, dtype=None, stages=1, relu=False):
  if x.space != "Dst":
    raise TypeError("pack expects Dst")
  if type(stages) is not int or stages < 1:
    raise ValueError("invalid ring depth")
  t = _current.get()
  if dtype is dtypes.bf16 and x.dtype is dtypes.f32:
    x = lane_map("round_bf16", x)
  return t.emit("PACK", (x,), (t.like(x, "L1", dtype=dtype or x.dtype, stages=stages),), relu, PACK)


class TxBlock:
  """Inline relocatable Tensix instruction block inside a functional SSA @kernel."""

  def __init__(self, trace, role, kind, srcs, out, inplace=False):
    self._trace, self._role, self._kind = trace, role, kind
    self._srcs, self.out, self._inplace = srcs, out, inplace
    self._allowed = {out.id, *(x.id for x in srcs)}
    self.body = []
    self.release = RELEASE
    self.unit = int(out.space == "B")

  def row(self, ref=None):
    x = self.out if ref is None else ref
    if not isinstance(x, MemRef) or x.space != "Dst" or x.id not in self._allowed:
      raise ValueError(f"{x} is not a declared Dst operand of this tx block")
    return DstRow(x, 0)

  def dst_z(self, ref):
    return DstCoord(self.row(ref).ref, "z")

  def dst_w(self, ref):
    return DstCoord(self.row(ref).ref, "w")

  def cfg(self, *settings):
    self.body.append(CFG(settings))

  def base(self, field, ref=None):
    x = (self._srcs[0] if self._role == UNPACK else self.out) if ref is None else ref
    if not isinstance(x, MemRef) or x.space != "L1" or x.id not in self._allowed:
      raise ValueError(f"{x} is not a declared L1 operand of this tx block")
    self.body.append(Base(field, x))

  def emit(self, ctor, **kw):
    self.body.append(TX(ctor, tuple(kw.items())))

  def tx(self, *words):
    for w in words:
      self.body.append(TX(lambda _w=w: _w))

  def __enter__(self):
    return self

  def __exit__(self, exc_type, *_):
    if exc_type is None:
      self._trace.emit("TX", self._srcs, (self.out,), Block(self._kind, tuple(self.body), self._inplace), self._role)


class tx:
  """Inline raw Tensix blocks inside @kernel: compiler owns placement, KPN SYNCs, and missing hazards."""

  @staticmethod
  def unpack(x, *, out=None, space="A", dtype=None, shape=None, rows=None):
    if x.space != "L1":
      raise TypeError("tx.unpack requires an L1 input")
    if space not in ("A", "B", "Dst"):
      raise ValueError("tx.unpack space must be 'A', 'B', or 'Dst'")
    t = _current.get()
    if isinstance(out, Buffer):
      out_ref = t.new(space, out.shape, out.dtype, out.face[0], valid=out.valid)
    else:
      out_ref = t.new(space, _tuple(shape) if shape is not None else x.shape, dtype or x.dtype, rows or x.rows, valid=x.valid)
    return TxBlock(t, UNPACK, "unpack", (x,), out_ref)

  @staticmethod
  def math(*inputs, out=None, update=None, space="Dst", dtype=dtypes.f32, shape=None, rows=None):
    t = _current.get()
    srcs = ((update,) if update is not None else ()) + inputs
    if any(not isinstance(x, MemRef) or x.space not in ("Dst", "A", "B") for x in srcs):
      raise TypeError("tx.math inputs must be Dst, SrcA, or SrcB values")
    if update is not None and update.space != "Dst":
      raise TypeError("tx.math update= requires a Dst value")
    if update is not None:
      out_ref = t.like(update)
    elif isinstance(out, Buffer):
      out_ref = t.new(space, out.shape, out.dtype, out.face[0], valid=out.valid)
    elif out is not None:
      out_ref = t.new(space, _tuple(out), dtype, rows or 16)
    elif srcs:
      out_ref = t.new(space, _tuple(shape) if shape is not None else srcs[0].shape, dtype, rows or srcs[0].rows, valid=srcs[0].valid)
    else:
      out_ref = t.new(space, _tuple(shape) if shape is not None else (), dtype, rows or 16)
    return TxBlock(t, MATH, "math", srcs, out_ref, inplace=update is not None)

  @staticmethod
  def pack(x, *, dtype=None, stages=1):
    if x.space != "Dst":
      raise TypeError("tx.pack expects Dst")
    if type(stages) is not int or stages < 1:
      raise ValueError("invalid ring depth")
    t = _current.get()
    return TxBlock(t, PACK, "pack", (x,), t.like(x, "L1", dtype=dtype or x.dtype, stages=stages))


class Kernel:
  def __init__(self, fn, cores):
    update_wrapper(self, fn)
    self.fn, self.cores = fn, cores
    self.sig = inspect.signature(fn, eval_str=True)

  def lower(self, *args, grid=P150, to="emit", **kw):
    t0 = time.perf_counter() if VIZ else 0.0
    symbolic = {
      d
      for p in self.sig.parameters.values()
      if isinstance(p.annotation, Buffer)
      for d in p.annotation.shape
      if isinstance(d, str)
    } | {
      d
      for p in self.sig.parameters.values()
      if isinstance(p.annotation, BoundedDType)
      for d in (p.annotation.lo, p.annotation.hi)
      if isinstance(d, str)
    }
    dims = {k: kw.pop(k) for k in list(kw) if k in symbolic and k not in self.sig.parameters}
    bound = self.sig.bind_partial(*args, **kw)
    bound.apply_defaults()
    cores = grid.workers if self.cores is None else self.cores
    if type(cores) is not int or not 1 <= cores <= grid.workers:
      raise ValueError("invalid worker count")
    t = Trace(grid, cores)
    scalar_params = []
    for name, p in self.sig.parameters.items():
      ann = p.annotation
      s = bound.arguments.get(name, ann)
      if isinstance(ann, BoundedDType) or ann in (dtypes.i32, dtypes.u32, Param) or isinstance(s, Param):
        scalar_params.append((name, ann, s))
        continue
      if not isinstance(s, Buffer):
        continue
      if s is not ann and isinstance(ann, Buffer):
        if s.face != ann.face or s.space != ann.space or len(s.shape) != len(ann.shape):
          raise TypeError(f"{name}: layout mismatch")
        if s.dtype not in (ann.dtype.choices if isinstance(ann.dtype, DTypeUnion) else (ann.dtype,)):
          raise TypeError(f"{name}: dtype mismatch")
        for n, d in zip(s.shape, ann.shape):
          if n != (dims.setdefault(d, n) if isinstance(d, str) else d):
            raise ValueError(f"{name}: dimension {d} mismatch")
      s = s.concrete(dims)
      if s.layout != TILED:
        raise TypeError("expected tiled buffer")
      if s.core_mask is not None and s.core_mask & ((1 << cores) - 1) != (1 << cores) - 1:
        raise ValueError("missing L1 workers")
      x = t.new("L1" if s.space == AddrSpace.LOCAL else "DRAM", s.shape, s.dtype, s.face[0], valid=s.valid)
      t.inputs.append(x)
      bound.arguments[name] = x
    for name, ann, s in scalar_params:
      if isinstance(ann, BoundedDType):
        lo = dims[ann.lo] if isinstance(ann.lo, str) else ann.lo
        hi = (dims[ann.hi] if isinstance(ann.hi, str) else ann.hi) - 1
      elif isinstance(s, Param) and s.bounds is not None:
        lo, hi = s.bounds
      else:
        lo, hi = (0, (1 << 31) - 1) if ann is dtypes.u32 else (-(1 << 31), (1 << 31) - 1)
      if isinstance(s, Param) and s.bounds is not None:
        lo, hi = max(lo, s.bounds[0]), min(hi, s.bounds[1])
      if lo > hi:
        raise ValueError(f"{name}: empty param bounds [{lo}, {hi}]")
      slot = len(t.params)
      t.params.append((name, lo, hi))
      bound.arguments[name] = param(slot, name, lo, hi)
    token = _current.set(t)
    try:
      result = _tuple(self.fn(*bound.args, **bound.kwargs))
    finally:
      _current.reset(token)
    if t.scope:
      raise ValueError("unclosed loop")
    if not t.outputs or len(result) != len(t.outputs) or set(result) != set(t.outputs):
      raise ValueError("return each fresh output once")
    program = KernelProgram(self.fn.__name__, grid, cores, tuple(t.inputs), result, tuple(t.ops), params=tuple(t.params))
    _coverage(program)
    return program.lower(to, _trace_ms=(time.perf_counter() - t0) * 1000.0 if VIZ else None)

  def compile(self, *args, **kwargs):
    return self.lower(*args, **kwargs).binary

  def explain(self, *args, **kwargs):
    print(self.lower(*args, **kwargs).summary())

  def __call__(self, *args, **kwargs):
    bound = self.sig.bind(*args, **kwargs)
    bound.apply_defaults()
    ins = [s for s in bound.arguments.values() if isinstance(s, Buffer)]
    card = ins[0].card
    if any(s.card is not card for s in ins):
      raise ValueError("kernel inputs must share a card")
    p = self.lower(*args, grid=card.grid, **kwargs)
    out = tuple(Buffer.empty(_buffer(x), device=card) for x in p.outputs)
    reads, writes = [x.mem for x in ins], [x.mem for x in out]
    scalars = []
    for name, lo, hi in p.params:
      v = bound.arguments[name]
      if isinstance(v, Param):
        scalars.append(replace(v, bounds=(lo, hi)))
      else:
        if not lo <= v <= hi:
          raise ValueError(f"param {name}={v} outside [{lo}, {hi}]")
        scalars.append(v)
    graph = _capture.get()
    g = graph or CommandGraph()
    g.exec(card, p.binary, reads + writes + scalars, reads=reads, writes=writes)
    if graph is None:
      g.compile().run(wait=True)
    return out[0] if len(out) == 1 else out


def kernel(fn=None, *, cores=None):
  return (lambda f: Kernel(f, cores)) if fn is None else Kernel(fn, cores)


def _step(v, index):
  """Upper bound on forward movement in one iteration for monotone addresses."""
  if not v.src:
    return int(v is index)
  steps = [_step(x, index) for x in v.src]
  if all(s == 0 for s in steps):
    return 0
  if None in steps:
    return None
  if v.op == "add":
    return sum(steps)
  if v.op == "mul" and v.src[1].op == "const" and v.src[1].arg >= 0:
    return steps[0] * v.src[1].arg
  if v.op == "clamp":
    return steps[0]
  return None


def _prove_bounds(v, lo, hi):
  """Exact per-core + loop-endpoint bounds check when independent [vmin, vmax] over-approximates."""
  t = _current.get(None)
  if t is None or has_param(v):
    return False
  bounds = {o.id: o.arg for o in t.ops if o.kind in ("RANGE", "IF")}
  if any(has_param(bounds[k if k >= 0 else ~k].bound) for k in t.scope):
    return False

  def check_scope(scope, env):
    if not scope:
      return lo <= v.evaluate(env) <= hi
    key, *rest = scope
    r = bounds[key if key >= 0 else ~key]
    n = r.bound.evaluate(env)
    if r.index is None:
      return True if bool(n) != (key >= 0) else check_scope(rest, env)
    if n <= 0:
      return True
    has_cond = any(bounds[k if k >= 0 else ~k].index is None for k in rest)
    pts = (0, n - 1) if (not has_cond and _step(v, r.index) is not None) else range(n) if n <= 256 else None
    if pts is None:
      return False
    for i in pts:
      env["index", key] = i
      if not check_scope(rest, env):
        return False
    return True

  for cid in range(t.cores):
    env = {("special", "id"): cid, ("special", "x"): cid // t.grid.rows, ("special", "y"): cid % t.grid.rows}
    if not check_scope(t.scope, env):
      return False
  return True


def _coverage(p):
  """Verify write domains only. Combine dense inner loops into one interval per worker."""
  bounds = {o.id: o.arg for o in p.ops if o.kind in ("RANGE", "IF")}
  written = {x.id: [] for x in p.outputs}

  def visit(scope):
    if not scope:
      i = out.offset.evaluate(env)
      runs.append((i, i + out.faces, op.origin))
      return
    key, *rest = scope
    r = bounds[key if key >= 0 else ~key]
    n = r.bound.evaluate(env)
    if r.index is None:
      if bool(n) == (key >= 0):
        visit(rest)
    elif n and not rest and _step(out.offset, r.index) == out.faces:
      env["index", key] = 0
      start = out.offset.evaluate(env)
      env["index", key] = n - 1
      end = out.offset.evaluate(env) + out.faces
      if end - start != out.faces * n:
        raise ValueError(f"{op.origin}: duplicate output write in loop")
      runs.append((start, end, op.origin))
    else:
      for i in range(n):
        env["index", key] = i
        visit(rest)

  for op in p.ops:
    if op.kind != "COPY" or op.arg != "write":
      continue
    (out,) = op.dst
    if has_param(out.offset) or any(has_param(bounds[k if k >= 0 else ~k].bound) for k in op.scope):
      raise ValueError(f"{op.origin}: dynamic output write cannot prove complete coverage of fresh output")
    runs = written[out.id]
    for cid in range(p.cores):
      env = {("special", "id"): cid, ("special", "x"): cid // p.grid.rows, ("special", "y"): cid % p.grid.rows}
      visit(op.scope)
  for x in p.outputs:
    cursor = 0
    for start, end, origin in sorted(written[x.id]):
      if start < cursor:
        raise ValueError(f"{origin}: duplicate output write at tile {start}")
      if start > cursor:
        raise ValueError(f"{x}: unwritten output tile {cursor}")
      cursor = end
    if cursor != x.faces:
      raise ValueError(f"{x}: unwritten output tile {cursor}")
