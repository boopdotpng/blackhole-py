from __future__ import annotations
import inspect, sys, time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import update_wrapper
from itertools import count
from tinybh.arch import FACE_ROWS, SRCA_MAX_FACES, SRCB_MAX_FACES
from tinybh.dtype import AddrSpace, BoundedDType, DType, DTypeUnion, dtypes
from tinybh.helpers import VIZ
from tinybh.runtime import CommandGraph, get_card
from tinybh.runtime.abi import RECT_ALL
from tinybh.runtime.buffer import ROW_MAJOR, TILED, Buffer
from tinybh.runtime.card import Workers
from tinybh.runtime.graph import Param, _capture
from . import TT_KERNEL_CACHE, cached_emit, lregs as lr, specialization
from .emit import launch_config
from .uop import (
  BRISC, MATH, NCRISC, PACK, UNPACK, Gather, KernelProgram, MemRef, Multicast, Op, Region, Send, Val,
  alu, has_param, node, opener_of, param, val,
)

_current: ContextVar[Trace] = ContextVar("kernel_trace")
_trace_hook: ContextVar = ContextVar("kernel_trace_hook", default=None)

def _origin() -> str:
  f = sys._getframe(2)
  while f and f.f_globals.get("__package__") == __package__: f = f.f_back
  return f"{f.f_code.co_filename}:{f.f_lineno}" if f else ""

def _tuple(x) -> tuple:
  return x if isinstance(x, tuple) else (x,)

def _unwrap(x):
  return x._ref if isinstance(x, DstAcc) else x

def _parse_element_shape(shape, dtype: DType, face: int | None) -> tuple[tuple[int, ...], DType, int]:
  """Convert a Buffer, explicit face shape, or element-dimension shape (..., H, W) into (tile_shape, dtype, rows)."""
  if isinstance(shape, Buffer): return shape.shape, shape.dtype if dtype is None else dtype, shape.face[0]
  if face is not None: return _tuple(shape), dtype, face
  dims = _tuple(shape)
  if len(dims) >= 2 and all(type(d) is int and d > 0 for d in dims):
    h, w = dims[-2], dims[-1]
    if w % 16 == 0 and (h in FACE_ROWS or h % 16 == 0):
      rows = h if h in (1, 2, 4, 8) else 16
      th, tw = h // rows, w // 16
      tail = (tw,) if th == 1 and tw > 1 else () if th == 1 and tw == 1 else (th, tw)
      return (*dims[:-2], *tail), dtype, rows
  return dims, dtype, 16

def _extract_constraints(pred: Val) -> dict[int, tuple[int, int]]:
  out: dict[int, tuple[int, int]] = {}
  def add(v: Val, lo: int, hi: int):
    cur = out.get(id(v), (v.vmin, v.vmax))
    out[id(v)] = max(cur[0], lo), min(cur[1], hi)
  def walk(p: Val):
    match p.op:
      case "and":
        walk(p.src[0])
        walk(p.src[1])
      case "slt":
        a, b = p.src
        add(a, a.vmin, b.vmax - 1)
        add(b, a.vmin + 1, b.vmax)
      case "eq":
        a, b = p.src
        add(a, b.vmin, b.vmax)
        add(b, a.vmin, a.vmax)
      case "xor" if p.src[1].op == "const" and p.src[1].arg == 1 and p.src[0].op == "slt":
        a, b = p.src[0].src  # !(a < b)  <=>  a >= b
        add(a, b.vmin, a.vmax)
        add(b, b.vmin, a.vmax)
  walk(pred)
  return out

class DstAcc:
  """Mutable Dst accumulator handle; arithmetic reads its current value, mvmul/+=/.set mutate it in place."""
  __slots__ = ("_ref", "_scope", "_trace")
  __hash__ = None  # type: ignore[assignment]

  def __init__(self, ref: MemRef, trace: Trace):
    self._ref, self._scope, self._trace = ref, ref.scope, trace

  @property
  def shape(self): return self._ref.shape
  @property
  def tiles(self): return self._ref.tiles
  @property
  def face(self): return self._ref.face
  @property
  def faces(self): return self._ref.faces
  @property
  def dtype(self): return self._ref.dtype
  @property
  def space(self): return self._ref.space
  @property
  def rows(self): return self._ref.rows
  @property
  def valid(self): return self._ref.valid

  def set(self, value) -> DstAcc:
    v = _unwrap(value)
    if not isinstance(v, MemRef) or v.signature != self._ref.signature:
      raise TypeError("Dst accumulator update must match shape, dtype, face and validity")
    self._trace.record_acc_write(self, v)
    return self

  def __iadd__(self, other) -> DstAcc: return self.set(self._ref + _unwrap(other))
  def __isub__(self, other) -> DstAcc: return self.set(self._ref - _unwrap(other))
  def __imul__(self, other) -> DstAcc: return self.set(self._ref * _unwrap(other))
  def __getitem__(self, key): return self._ref if key is Ellipsis else self._ref[key]
  def __setitem__(self, key, value):
    if key is not Ellipsis: raise IndexError("Dst accumulator assignment expects acc[...] = value")
    self.set(value)

  def __add__(self, x): return self._ref + _unwrap(x)
  def __radd__(self, x): return _unwrap(x) + self._ref
  def __sub__(self, x): return self._ref - _unwrap(x)
  def __rsub__(self, x): return _unwrap(x) - self._ref
  def __mul__(self, x): return self._ref * _unwrap(x)
  def __rmul__(self, x): return _unwrap(x) * self._ref
  def __truediv__(self, x): return self._ref / _unwrap(x)
  def __rtruediv__(self, x): return _unwrap(x) / self._ref
  def __neg__(self): return -self._ref
  def __abs__(self): return abs(self._ref)
  def __lt__(self, x): return self._ref < _unwrap(x)
  def __le__(self, x): return self._ref <= _unwrap(x)
  def __gt__(self, x): return self._ref > _unwrap(x)
  def __ge__(self, x): return self._ref >= _unwrap(x)
  def __eq__(self, x): return self._ref == _unwrap(x)  # type: ignore[override]
  def __ne__(self, x): return self._ref != _unwrap(x)  # type: ignore[override]
  def __getattr__(self, name: str): return getattr(self._ref, name)
  def __repr__(self) -> str: return f"DstAcc({self._ref!r})"

class Trace:
  def __init__(self, grid, cores: int):
    self.grid, self.cores = grid, cores
    self.ops: list[Op] = []
    self.scope: tuple[int, ...] = ()
    self.ids, self.owner = count(), object()
    self.inputs: list[MemRef] = []
    self.outputs: list[MemRef] = []
    self.params: list[tuple[str, int, int]] = []
    self.zero_init: dict[int, Val] = {}
    self.updates: dict[int, int] = {}
    self.unwritten: set[int] = set()
    self.scratch_l1: set[int] = set()
    self.mutated_inputs: set[int] = set()
    self.bounds_stack: list[dict[int, tuple[int, int]]] = []
    self.acc_frames: list[dict[DstAcc, MemRef]] = []

  def refined_bounds(self, v: Val) -> tuple[int, int]:
    lo, hi = v.vmin, v.vmax
    for frame in self.bounds_stack:
      if id(v) in frame:
        flo, fhi = frame[id(v)]
        lo, hi = max(lo, flo), min(hi, fhi)
    match v.op:
      case "add":
        a, b = self.refined_bounds(v.src[0]), self.refined_bounds(v.src[1])
        return max(lo, a[0] + b[0]), min(hi, a[1] + b[1])
      case "sub":
        a, b = self.refined_bounds(v.src[0]), self.refined_bounds(v.src[1])
        return max(lo, a[0] - b[1]), min(hi, a[1] - b[0])
      case "mul" if v.src[1].op == "const" and v.src[1].arg >= 0:
        a = self.refined_bounds(v.src[0])
        return max(lo, a[0] * v.src[1].arg), min(hi, a[1] * v.src[1].arg)
      case "div" if v.src[1].op == "const" and v.src[1].arg > 0:
        a = self.refined_bounds(v.src[0])
        return max(lo, a[0] // v.src[1].arg), min(hi, a[1] // v.src[1].arg)
    return lo, hi

  def record_acc_write(self, acc: DstAcc, new_ref: MemRef):
    for frame in reversed(self.acc_frames):
      if len(acc._scope) < len(self.scope): frame.setdefault(id(acc), (acc, acc._ref))
    acc._ref = new_ref

  def new(self, space: str, shape, dtype: DType, rows: int = 16, **kw) -> MemRef:
    if rows not in FACE_ROWS or any(type(n) is not int or n <= 0 for n in shape): raise ValueError("invalid tile shape")
    return MemRef(next(self.ids), space, tuple(shape), dtype, rows, owner=self.owner, scope=kw.pop("scope", self.scope), **kw)

  def like(self, x: MemRef, space: str | None = None, **kw) -> MemRef:
    return self.new(space or x.space, x.shape, kw.pop("dtype", x.dtype), x.rows, valid=x.valid, **kw)

  def use(self, x: MemRef, *, write: bool = False):
    x = _unwrap(x)
    if x.owner is not self.owner: raise ValueError("value belongs to another trace")
    if self.scope[:len(x.scope)] != x.scope: raise ValueError(f"{x} escapes its region: mutate an outer Dst accumulator or use fold/cond")
    self.scalar(x.offset)
    if x.space in ("L1", "DRAM"):
      is_output = any(o.id == x.id for o in self.outputs)
      if is_output and not write: raise ValueError("allocated outputs are write-only")
      if write and not is_output and x.id not in self.scratch_l1:
        if any(i.id == x.id for i in self.inputs): self.mutated_inputs.add(x.id)
        else: raise ValueError("cannot write to an anonymous read-only buffer")

  def scalar(self, v: Val):
    if v.op == "index" and v.arg not in self.scope: raise ValueError(f"{v} escapes its loop")
    for s in v.src: self.scalar(s)

  def emit(self, kind: str, src=(), dst=(), arg=None, role: int | None = None):
    src = tuple(_unwrap(x) for x in src)
    for x in src: self.use(x)
    op = Op(len(self.ops), kind, src, tuple(dst), arg, role, _origin(), self.scope)
    self.ops.append(op)
    return dst[0] if len(dst) == 1 else tuple(dst)

  def begin(self, kind: str, n, init=()):
    nv = val(n)
    self.scalar(nv)
    i, idx = len(self.ops), None
    if kind == "RANGE":
      if nv.vmin < 0: raise ValueError("negative trip count")
      idx = node("index", (), i, 0, max(0, nv.vmax - 1))
    region = Region(i, nv, idx)
    body = self.scope + (i,)
    init = tuple(_unwrap(x) for x in init)
    args = tuple(self.like(x, scope=body) for x in init)
    self.emit(kind, init, args, region)
    self.scope = body
    self.acc_frames.append({})
    self.bounds_stack.append(_extract_constraints(nv) if kind == "IF" else {})
    return region, args

  def _rewrite_ref(self, start_idx: int, old_ref: MemRef, new_ref: MemRef):
    for j in range(start_idx, len(self.ops)):
      o = self.ops[j]
      if any(x.id == old_ref.id for x in o.src):
        nsrc = tuple(replace(x, id=new_ref.id, scope=new_ref.scope) if x.id == old_ref.id else x for x in o.src)
        self.ops[j] = replace(o, src=nsrc)

  def end(self, r: Region, results=()):
    frame = self.acc_frames.pop()
    self.bounds_stack.pop()
    opener = self.ops[r.opener]
    if not results and frame:
      # Normalize mutated outer DstAcc handles into SSA RANGE carries or IF merges.
      outer_muts = [(acc, init_ref) for acc, init_ref in frame.values() if len(acc._scope) < len(self.scope)]
      if outer_muts:
        if opener.kind == "RANGE":
          inits, phis, finals = [], [], []
          for acc, init_ref in outer_muts:
            phi = self.like(init_ref, scope=self.scope)
            self._rewrite_ref(r.opener + 1, init_ref, phi)
            inits.append(init_ref)
            phis.append(phi)
            finals.append(acc._ref)
          self.ops[r.opener] = replace(opener, src=opener.src + tuple(inits), dst=opener.dst + tuple(phis))
          self.emit("YIELD", finals, arg=r)
          self.scope = self.scope[:-1]
          out = tuple(self.like(x) for x in inits)
          self.emit("END", dst=out, arg=r)
          for (acc, init_ref), oref in zip(outer_muts, out):
            acc._ref = oref
            if self.acc_frames and len(acc._scope) < len(self.scope): self.acc_frames[-1].setdefault(id(acc), (acc, init_ref))
          return out
        if opener.kind == "IF":
          inits = [init_ref for _, init_ref in outer_muts]
          finals = [acc._ref for acc, _ in outer_muts]
          self.emit("YIELD", finals, arg=r)
          self.scope = self.scope[:-1]
          self.emit("ELSE", arg=r)
          self.scope += (~r.opener,)
          self.emit("YIELD", inits, arg=r)
          self.scope = self.scope[:-1]
          out = tuple(self.like(x) for x in inits)
          self.emit("END", dst=out, arg=r)
          for (acc, init_ref), oref in zip(outer_muts, out):
            acc._ref = oref
            if self.acc_frames and len(acc._scope) < len(self.scope): self.acc_frames[-1].setdefault(id(acc), (acc, init_ref))
          return out
    self.scope = self.scope[:-1]
    out = tuple(self.like(_unwrap(x)) for x in results)
    self.emit("END", dst=out, arg=r)
    return out

def _yield(r: Region, xs, expected):
  xs = tuple(_unwrap(x) for x in xs)
  expected = tuple(_unwrap(y) for y in expected)
  if len(xs) != len(expected) or any(not isinstance(x, MemRef) or x.signature != y.signature for x, y in zip(xs, expected)):
    raise TypeError("YIELD must match arity, space, shape, dtype, face and validity")
  _current.get().emit("YIELD", xs, arg=r)

def _blocks_yield(t: Trace, r: Region, prev: MemRef, body):
  block = next(body, None)
  uses = [o for o in t.ops[r.opener + 1:] if any(x.id == prev.id for x in o.src)]
  if len(uses) != 1 or uses[0].kind != "PACK" or uses[0].dst[0] is not block or uses[0].scope != t.scope:
    raise ValueError("yield the matching pack(add=prev[...]) once")
  region = [t.ops[i] for i in t.scope[len(prev.scope):]]
  if any(o.kind != "RANGE" or o.arg.bound.op != "const" for o in region): raise ValueError("block yields require static loops")
  if prev.shape != (*[o.arg.bound.arg for o in region], *block.shape) or prev[tuple(o.arg.index for o in region)].offset is not block.offset:
    raise ValueError("yield each L1 block once in dense loop order")
  t.emit("YIELD", (block,), arg=r)
  done = object()
  if next(body, done) is not done or t.scope != prev.scope or any(x.id == prev.id for o in t.ops[uses[0].id + 1:] for x in o.src):
    raise ValueError("expected one symbolic block yield and no reuse of the carry")

def fold(n, init, fn):
  t = _current.get()
  initial = tuple(_unwrap(x) for x in _tuple(init))
  zero = isinstance(init, Buffer) and init.space == AddrSpace.LOCAL
  if zero:
    if val(n).vmin < 1 or init.layout != TILED or init.valid or init.mem is not None:
      raise ValueError("zero-initialized L1 fold needs a nonempty range and a tiled descriptor")
    initial = (t.emit("INIT", dst=(t.new("L1", init.shape, init.dtype, init.face[0]),)),)
  if not initial or any(not isinstance(x, MemRef) or x.space not in ("Dst", "L1") or x.row_major for x in initial):
    raise TypeError("fold expects Dst values or tiled L1 accumulators")
  r, args = t.begin("RANGE", n, initial)
  if zero: t.zero_init[args[0].id] = r.index
  result = fn(r.index, *args)
  if inspect.isgenerator(result) and not isinstance(init, tuple) and args[0].space == "L1":
    _blocks_yield(t, r, args[0], result)
    return t.end(r, initial)[0]
  if zero: raise TypeError("a zero-initialized L1 fold must yield its packed blocks")
  if isinstance(result, tuple) != isinstance(init, tuple): raise TypeError("fold body must preserve tuple structure")
  _yield(r, _tuple(result), initial)
  out = t.end(r, initial)
  return out if isinstance(init, tuple) else out[0]

def loop(n):
  """Device loop executing `n` iterations on hardware (use Python `range` for trace-time unrolling)."""
  t = _current.get()
  r, _ = t.begin("RANGE", n)
  yield r.index
  t.end(r)

@dataclass(frozen=True, slots=True)
class BlockSpan:
  index: Val | int
  start: Val | int
  stop: Val | int
  length: int
  @property
  def slice(self) -> slice: return slice(self.start, self.stop)

def blocks(n: int, size: int):
  """Device loop over full `size`-wide blocks of `0..n`, followed by a static tail block if `n % size`."""
  if type(n) is not int or type(size) is not int or n < 0 or size < 1:
    raise ValueError("blocks expects nonnegative int n and positive int size")
  full, rem = divmod(n, size)
  if full:
    for b in loop(full):
      s = b * size
      yield BlockSpan(b, s, s + size, size)
  if rem:
    yield BlockSpan(full, full * size, n, rem)

@contextmanager
def when(pred):
  """Conditional device execution; refines scalar bounds inside the block and merges mutated Dst accumulators."""
  t = _current.get()
  r, _ = t.begin("IF", pred)
  yield
  t.end(r)

on = when

def cond(pred, then_fn, else_fn):
  t = _current.get()
  r, _ = t.begin("IF", pred)
  yes = then_fn()
  xs = tuple(_unwrap(x) for x in _tuple(yes))
  if not xs or any(not isinstance(x, MemRef) or x.space != "Dst" for x in xs): raise TypeError("cond expects Dst values")
  _yield(r, xs, xs)
  t.scope = t.scope[:-1]
  t.emit("ELSE", arg=r)
  t.scope += (~r.opener,)
  no = else_fn()
  if isinstance(yes, tuple) != isinstance(no, tuple): raise TypeError("cond branches must preserve tuple structure")
  _yield(r, _tuple(no), xs)
  out = t.end(r, xs)
  return out if isinstance(yes, tuple) else out[0]

def where(p, x, y):
  p, x, y = _unwrap(p), _unwrap(x), _unwrap(y)
  if isinstance(p, MemRef): return sfpu.map(lr.where, p, x, y)
  if isinstance(p, lr.LaneExpr): return lr.where(p, x, y)
  return alu("select", p, x, y)

def lane(): return lr.lane()

def scalar(x, index=0, *, clamp=None) -> Val:
  """Read one int32/uint32 element from an L1 tile into an RV32 scalar Val."""
  x = _unwrap(x)
  if not isinstance(x, MemRef) or x.space != "L1" or x.dtype not in (dtypes.i32, dtypes.u32):
    raise TypeError("scalar expects an i32/u32 L1 tile")
  idx, t = val(index), _current.get()
  t.use(x)
  t.scalar(idx)
  limit = x.faces * x.rows * 16
  if idx.vmin < 0 or idx.vmax >= limit: raise IndexError(f"scalar index [{idx.vmin}, {idx.vmax}] outside [0, {limit})")
  v = node("load_l1", (idx,), x, -(1 << 31), (1 << 31) - 1)
  return v.clamp(*clamp) if clamp is not None else v

def coord(x, y): return val(x), val(y)

def _physical(x, y): return ((y + 2) << 6) + x + where(x < 7, 1, 3)

def _core_only(v: Val) -> bool:
  return v.op in ("const", "special") or (v.op != "load_l1" and bool(v.src) and all(_core_only(s) for s in v.src))

@dataclass(frozen=True)
class CoreGroup:
  root: tuple | None
  noc: int
  bounds: tuple

  @property
  def size(self):
    if not self.bounds: return _current.get().cores
    return self.bounds[2] * self.bounds[3]

  def with_root(self, root, noc: int | None = None) -> CoreGroup:
    return CoreGroup(coord(*root), self.noc if noc is None else noc, self.bounds)

  def route(self, t: Trace) -> Multicast:
    if type(self.noc) is not int or self.noc not in (0, 1): raise ValueError("expected NoC 0 or 1")
    root = coord(0, 0) if self.root is None else self.root
    if not all(_core_only(v) for v in (*root, *self.bounds)): raise ValueError("multicast topology must be fixed per worker")
    if all(v.op == "const" for v in root):
      x, y = (v.arg for v in root)
      if x < 0 or not 0 <= y < t.grid.rows or x * t.grid.rows + y >= t.cores: raise ValueError("multicast root outside active grid")
    rx, ry = root
    if self.bounds:
      x, y, w, h = self.bounds
      if w.vmin < 1 or h.vmin < 1 or x.vmin < 0 or y.vmin < 0 or (x + w).vmin > t.grid.cols or (y + h).vmin > t.grid.rows:
        raise ValueError("invalid multicast rectangle")
      route, peers = _physical(x, y) | (_physical(x + w - 1, y + h - 1) << 12), w * h - 1
    else:
      route, peers = val(RECT_ALL), val(t.cores - 1)
    niu = self.noc << 24
    return Multicast((core.x == rx) & (core.y == ry), _physical(rx, ry) | niu, route | niu, peers, self.noc, (rx, ry))

def rect(x, y, w, h, *, root=None, noc: int = 0) -> CoreGroup:
  return CoreGroup(None if root is None else coord(*root), noc, tuple(map(val, (x, y, w, h))))

def all_cores(noc: int = 1, *, root=(0, 0)) -> CoreGroup:
  return CoreGroup(coord(*root), noc, ())

class Core:
  @property
  def count(self) -> int: return _current.get().cores
  @property
  def grid(self): return _current.get().grid
  @property
  def id(self) -> Val: return node("special", (), "id", 0, _current.get().cores - 1)
  @property
  def x(self) -> Val:
    t = _current.get()
    return node("special", (), "x", 0, (t.cores - 1) // t.grid.rows)
  @property
  def y(self) -> Val:
    t = _current.get()
    return node("special", (), "y", 0, min(t.grid.rows, t.cores) - 1)
  @property
  def all(self) -> CoreGroup: return all_cores()
  @property
  def row(self) -> CoreGroup:
    g = _current.get().grid
    w = where(self.y < g.rows - g.reserved, g.cols, g.cols - 1)
    return rect(0, self.y, w, 1, noc=0)
  @property
  def col(self) -> CoreGroup:
    g = _current.get().grid
    h = where(self.x < g.cols - 1, g.rows, g.rows - g.reserved)
    return rect(self.x, 0, 1, h, noc=1)
  @staticmethod
  def rect(x, y, w, h, *, root=None, noc: int = 0) -> CoreGroup: return rect(x, y, w, h, root=root, noc=noc)

core = Core()

def shard(n: int):
  """Distribute `0..n` evenly across all active workers, yielding one device loop per worker."""
  if type(n) is not int or n < 1: raise ValueError("shard expects a positive static size")
  q, r = divmod(n, _current.get().cores)
  if not r:
    for i in loop(q): yield core.id * q + i
    return
  start = core.id * q + where(core.id < r, core.id, r)
  for i in loop(q + (core.id < r)):
    x = start + i
    yield node(x.op, x.src, x.arg, 0, n - 1)

class TileSpec:
  def __init__(self, face_rows: int): self.rows = face_rows
  def __getitem__(self, key):
    dt, *shape = _tuple(key)
    return Buffer(tuple(shape) or (1,), dt, face=self.rows)

Tile, Row = TileSpec(16), TileSpec(1)

def _buffer(x: MemRef) -> Buffer:
  if x.row_major: return Buffer((x.rows, 16 * x.faces), x.dtype, layout=ROW_MAJOR, space=AddrSpace.LOCAL)
  return Buffer(x.shape or (1,), x.dtype, face=x.rows, valid=x.valid, space=AddrSpace.LOCAL if x.space == "L1" else AddrSpace.GLOBAL)

def _output(space: str, shape, dtype: DType | None, face: int) -> MemRef:
  t = _current.get()
  if t.scope: raise ValueError("allocate outputs outside control flow")
  if isinstance(shape, MemRef): shape = _buffer(shape)
  s = shape if isinstance(shape, Buffer) else Buffer(shape, dtype or dtypes.f32, face=face)
  if s.layout != TILED: raise TypeError("expected tiled output")
  x = t.new(space, s.shape, dtype or s.dtype, s.face[0], valid=s.valid)
  t.outputs.append(x)
  t.unwritten.add(x.id)
  return x

class L1Mem:
  @staticmethod
  def alloc(shape, dtype: DType | None = None, *, face: int = 16) -> MemRef:
    """Declare a persistent tiled L1 output returned from each worker."""
    return _output("L1", shape, dtype, face)

  @staticmethod
  def empty(shape, dtype: DType = dtypes.f32, *, face: int | None = None) -> MemRef:
    """Allocate a mutable core-local L1 scratch buffer (uninitialized; pack into slices with pack(..., to=buf[...]))."""
    t = _current.get()
    shp, dt, r = _parse_element_shape(shape, dtype, face)
    x = t.emit("INIT", dst=(t.new("L1", shp, dt, r),))
    t.scratch_l1.add(x.id)
    return x

  def __getitem__(self, spec): return spec.replace(space=AddrSpace.LOCAL)

L1 = L1Mem()

class DramMem:
  @staticmethod
  def alloc(shape, dtype: DType | None = None, *, face: int = 16) -> MemRef:
    """Declare a fresh shared DRAM output allocated by the runtime."""
    return _output("DRAM", shape, dtype, face)

  @staticmethod
  def update(base: MemRef) -> MemRef:
    """Legacy functional alias for sparse/in-place DRAM update (new kernels may mutate DRAM params directly)."""
    t = _current.get()
    if t.scope: raise ValueError("allocate outputs outside control flow")
    if not isinstance(base, MemRef) or base.space != "DRAM" or base.offset is not val(0) or not any(i.id == base.id for i in t.inputs):
      raise ValueError("dram.update requires a whole DRAM kernel input")
    x = t.new("DRAM", base.shape, base.dtype, base.rows, valid=base.valid)
    t.outputs.append(x)
    t.updates[x.id] = base.id
    return x

dram = Dram = DramMem()

def _core_envs(t: Trace):
  for cid in range(t.cores):
    cx, cy = divmod(cid, t.grid.rows)
    yield cx, cy, {("special", "id"): cid, ("special", "x"): cx, ("special", "y"): cy}

def _check_coord(t: Trace, tx: int, ty: int, label: str):
  if not (0 <= tx < t.grid.cols and 0 <= ty < t.grid.rows and tx * t.grid.rows + ty < t.cores):
    raise ValueError(f"{label} ({tx}, {ty}) outside active grid")

def read(x: MemRef, *, depth: int | None = None, stages: int | None = None, multicast: CoreGroup | None = None) -> MemRef:
  """BRISC unicast DRAM -> L1 read on this core. `depth=None` auto-sizes L1 ring buffering inside loops."""
  t = _current.get()
  if x.space != "DRAM" or any(o.id == x.id for o in t.outputs): raise ValueError("expected immutable DRAM input")
  if depth is not None and stages is not None: raise ValueError("specify depth or stages, not both")
  if stages is not None: d = stages
  elif depth is not None: d = depth
  else: d = 0 if t.scope else 1  # 0 = auto-size from remaining L1 budget in place.py
  if type(d) is not int or d < 0: raise ValueError("invalid ring depth")
  if multicast is not None and not isinstance(multicast, CoreGroup): raise TypeError("expected rect(...) or all_cores(...)")
  route = multicast.route(t) if multicast is not None else None
  return t.emit("COPY", (x,), (t.like(x, "L1", stages=d),), route or "read", route.noc if route else BRISC)

def multicast(x: MemRef, *, root=(0, 0), to: CoreGroup | None = None, noc: int | None = None, depth: int | None = None) -> MemRef:
  """Root core reads DRAM (or uses its L1) and NoC-multicasts into every core's L1 in `to` (default: core.all)."""
  t = _current.get()
  grp = (core.all if to is None else to)
  if not isinstance(grp, CoreGroup): raise TypeError("expected core.all, core.row, core.col, or core.rect(...)")
  grp = grp.with_root(root, noc)
  if x.space == "DRAM":
    d = (0 if t.scope else 1) if depth is None else depth
    if type(d) is not int or d < 0: raise ValueError("invalid ring depth")
    route = grp.route(t)
    return t.emit("COPY", (x,), (t.like(x, "L1", stages=d),), route, route.noc)
  if x.space == "L1":
    if x.row_major or x.pitch != 1: raise TypeError("broadcast requires contiguous tiled L1")
    route = grp.route(t)
    return t.emit("BCAST_L1", (x,), (t.like(x, "L1", stages=1),), route, route.noc)
  raise TypeError("multicast expects a DRAM or L1 buffer")

def send(x: MemRef, *, peer, from_peer=None, where=None, recv_where=None) -> MemRef:
  """NCRISC point-to-point L1 -> L1 transfer to `peer=(x, y)`."""
  t = _current.get()
  if x.space != "L1" or x.row_major or x.pitch != 1: raise TypeError("send requires contiguous tiled L1")
  px, py = val(peer[0]), val(peer[1])
  sp = val(1) if where is None else val(where)
  rp = sp if recv_where is None else val(recv_where)
  fx, fy = (px, py) if from_peer is None else (val(from_peer[0]), val(from_peer[1]))
  if all(_core_only(v) for v in (px, py, fx, fy, sp, rp)):
    sent_map, recv_map = {}, {}
    for cx, cy, env in _core_envs(t):
      if sp.evaluate(env):
        tx, ty = px.evaluate(env), py.evaluate(env)
        _check_coord(t, tx, ty, "send peer")
        if (tx, ty) in sent_map: raise ValueError(f"multiple senders target ({tx}, {ty}); use gather instead")
        sent_map[(tx, ty)] = (cx, cy)
      if rp.evaluate(env):
        sx, sy = fx.evaluate(env), fy.evaluate(env)
        _check_coord(t, sx, sy, "send from_peer")
        recv_map[(cx, cy)] = (sx, sy)
    if sent_map != recv_map: raise ValueError("send peer and from_peer do not match across active workers (pass from_peer=...)")
  elif from_peer is None:
    raise ValueError("pass from_peer=(fx, fy) when send routing is dynamic")
  return t.emit("SEND", (x,), (t.like(x, "L1", stages=1),), Send(_physical(px, py), _physical(fx, fy), (px, py), (fx, fy), sp, rp), NCRISC)

def gather(x: MemRef, *, root, at, count: int, where=None, root_where=None) -> MemRef:
  """NCRISC many-to-one L1 -> L1 gather into `count` slots at `root=(rx, ry)`."""
  t = _current.get()
  if x.space != "L1" or x.row_major or x.pitch != 1: raise TypeError("gather requires contiguous tiled L1")
  if type(count) is not int or count < 1: raise ValueError("gather count must be a positive int")
  rx, ry, at_v = val(root[0]), val(root[1]), val(at)
  pred = val(1) if where is None else val(where)
  base_root = (core.x == rx) & (core.y == ry)
  rw = None if root_where is None else val(root_where)
  single_root = rx.op == "const" and ry.op == "const"
  if not single_root and any(t.ops[opener_of(k)].kind == "RANGE" and t.ops[opener_of(k)].arg.bound.vmax > 1 for k in t.scope):
    raise ValueError("multi-root gather inside a loop is not yet supported")
  if all(_core_only(v) for v in (rx, ry, at_v, pred) + (() if rw is None else (rw,))):
    targets: dict[tuple[int, int], set[int]] = {}
    for _, _, env in _core_envs(t):
      if pred.evaluate(env):
        tx, ty = rx.evaluate(env), ry.evaluate(env)
        _check_coord(t, tx, ty, "gather root")
        slot = at_v.evaluate(env)
        if not 0 <= slot < count: raise ValueError(f"gather slot {slot} outside [0, {count - 1}]")
        slots = targets.setdefault((tx, ty), set())
        if slot in slots: raise ValueError(f"duplicate gather slot {slot} at root ({tx}, {ty})")
        slots.add(slot)
    for tgt, slots in targets.items():
      if len(slots) != count: raise ValueError(f"gather root {tgt} received {len(slots)} slots, expected {count}")
    def _matches(expr: Val) -> bool:
      return {(cx, cy) for cx, cy, env in _core_envs(t) if expr.evaluate(env)} == set(targets)
    if rw is not None:
      is_root = base_root & rw
      if not _matches(is_root): raise ValueError("gather root_where does not match active target roots")
    elif _matches(base_root): is_root = base_root
    elif _matches(base_root & pred): is_root = base_root & pred
    else: raise ValueError("gather roots do not match active senders; pass root_where=...")
  else:
    if at_v.vmin < 0 or at_v.vmax >= count: raise ValueError(f"gather slot {at_v} outside [0, {count - 1}]")
    is_root = base_root if rw is None else (base_root & rw)
  out = t.new("L1", (count, *x.shape), x.dtype, x.rows, valid=x.valid)
  return t.emit("GATHER", (x,), (out,), Gather(_physical(rx, ry), (rx, ry), at_v, count, pred, is_root, single_root), NCRISC)

def exchange(x: MemRef) -> MemRef:
  """NCRISC symmetric 2x400G Ethernet peer-card L1 exchange (TP=2 / DDP)."""
  t = _current.get()
  if x.space != "L1" or x.row_major or x.pitch != 1: raise TypeError("exchange requires contiguous tiled L1")
  return t.emit("EXCHANGE", (x,), (t.like(x, "L1", stages=1),), "exchange", NCRISC)

def _noc_write(x, *, to=None):
  t, x = _current.get(), _unwrap(x)
  if to is None: to = Dram.alloc(x)
  if to.space != "DRAM": raise TypeError("noc.write requires a DRAM destination")
  t.use(to, write=True)
  if x.space == "Dst": x = pack(x, dtype=to.dtype)
  if x.row_major: raise ValueError("cannot write row-major data to tiled DRAM")
  if x.pitch != 1 or to.row_pitch: raise ValueError("expected contiguous DMA source")
  if x.space != "L1" or (x.faces, x.rows, x.dtype) != (to.faces, to.rows, to.dtype): raise TypeError("write shape or dtype mismatch")
  if to.id not in t.updates and to.id not in t.mutated_inputs:
    if has_param(to.offset) or any(has_param(t.ops[opener_of(k)].arg.bound) for k in t.scope):
      raise ValueError("dynamic output write requires dram.update or an input buffer")
    if not t.scope and t.cores > 1 and to.offset.op == "const": raise ValueError("duplicate output write across workers")
  t.unwritten.discard(to.id)
  return t.emit("COPY", (x,), (to,), "write", NCRISC)

class NocNs:
  @staticmethod
  def read(x, *, stages=None, multicast=None):
    t = _current.get()
    depth = stages if stages is not None else (2 if t.scope else 1)
    if type(depth) is not int or depth < 1: raise ValueError("invalid ring depth")
    return read(x, stages=depth, multicast=multicast)
  write = staticmethod(_noc_write)
  @staticmethod
  def broadcast(x, *, group):
    t = _current.get()
    if x.space != "L1" or x.row_major or x.pitch != 1: raise TypeError("broadcast requires contiguous tiled L1")
    if not isinstance(group, CoreGroup): raise TypeError("expected rect(...) or all_cores(...)")
    route = group.route(t)
    return t.emit("BCAST_L1", (x,), (t.like(x, "L1", stages=1),), route, route.noc)
  send = staticmethod(send)
  gather = staticmethod(gather)
  exchange = staticmethod(exchange)

noc = NocNs()

def stack(values) -> MemRef:
  """Stack matching unpadded Dst values along a new leading axis."""
  t = _current.get()
  xs = tuple(_unwrap(v) for v in values)
  if not xs or xs[0].space != "Dst" or xs[0].valid or any(x.signature != xs[0].signature for x in xs):
    raise ValueError("stack needs matching unpadded Dst values")
  x = xs[0]
  return t.emit("STACK", xs, (t.new("Dst", (len(xs), *x.shape), x.dtype, x.rows),), role=MATH)

def zeros(shape, dtype: DType = dtypes.f32, *, face: int | None = None) -> DstAcc:
  """Create a zero-initialized mutable Dst accumulator (lowers to ZEROACC when feeding mvmul)."""
  t = _current.get()
  shp, dt, r = _parse_element_shape(shape, dtype, face)
  ref = t.emit("MAP", dst=(t.new("Dst", shp, dt, r),), arg="zero", role=MATH)
  return DstAcc(ref, t)

class DstNs:
  stack = staticmethod(stack)
  @staticmethod
  def zeros(shape, dtype=dtypes.f32, *, face=16) -> MemRef:
    t = _current.get()
    if isinstance(shape, Buffer): shape, dtype, face = shape.shape, shape.dtype, shape.face[0]
    return t.emit("MAP", dst=(t.new("Dst", _tuple(shape), dtype, face),), arg="zero", role=MATH)

dst = DstNs()

def _move(space: str, x: MemRef, T: bool = False) -> MemRef:
  t = _current.get()
  if x.space != "L1" or x.row_major: raise TypeError("unpack requires tiled L1")
  if T and (space != "A" or x.rows != 16): raise ValueError("transpose requires full SrcA faces")
  if space in ("A", "B") and x.faces > (SRCA_MAX_FACES if space == "A" else SRCB_MAX_FACES):
    raise ValueError(f"too many faces for Src{space}")
  return t.emit("MOVE", (x,), (t.like(x, space),), "transpose" if T else "unpack", UNPACK)

def unpack_a(x: MemRef, T: bool = False) -> MemRef:
  """TRISC0 unpack L1 -> SrcA (optional 16x16 face transpose)."""
  return _move("A", x, T)

def unpack_b(x: MemRef) -> MemRef:
  """TRISC0 unpack L1 -> SrcB."""
  return _move("B", x)

def unpack_dst(x: MemRef, *, T: bool = False, bcast=None, row: int = 0) -> MemRef:
  """TRISC0 unpack L1 -> Dst (direct for f32/i32/u32; via SrcA + MOVA2D widen for narrower floats)."""
  if T: x = unpack_a(x, T=True)
  if bcast is not None: return unpack_dst(x).bcast(bcast, row)
  if row: raise ValueError("row requires a broadcast")
  if x.space == "L1" and x.dtype in (dtypes.f32, dtypes.i32, dtypes.u32): return _move("Dst", x)
  if x.space == "L1": x = unpack_a(x)
  if x.space != "A": raise TypeError("expected L1 or SrcA")
  v = _current.get().emit("MOVE", (x,), (_current.get().like(x, "Dst", dtype=dtypes.f32),), "widen", MATH)
  return v * (2.0 ** (127 - 15)) if x.dtype in (dtypes.f16, dtypes.fp8e4m3) else v

def load(x: MemRef, *, stages=None, multicast=None, T: bool = False) -> MemRef:
  """Load tiled DRAM or L1 into Dst. DRAM reads may use a ring or multicast."""
  if x.space == "DRAM": x = noc.read(x, stages=stages, multicast=multicast)
  elif x.space != "L1" or stages is not None or multicast is not None:
    raise TypeError("load expects DRAM or L1, with stages and multicast only for DRAM")
  return unpack_dst(x, T=T)

class UnpackNs:
  a = staticmethod(unpack_a)
  b = staticmethod(unpack_b)
  dst = staticmethod(unpack_dst)

unpack = UnpackNs()

@dataclass(frozen=True)
class Matrix:
  kind: str
  fidelity: int | None

def mvmul(acc, b: MemRef, a: MemRef, *, fidelity: int | None = None):
  """TRISC1 FPU matrix multiply: accumulates `b @ a` into `acc` (mutates DstAcc in place, or returns new MemRef)."""
  acc_ref = _unwrap(acc)
  if (acc_ref.space, b.space, a.space) != ("Dst", "B", "A"): raise TypeError("mvmul expects Dst, SrcB, SrcA")
  if acc_ref.faces != b.faces * a.faces or acc_ref.rows != b.rows or a.rows != 16: raise ValueError("mvmul shape mismatch")
  t = _current.get()
  res = t.emit("FPU", (acc_ref, b, a), (t.like(acc_ref),), Matrix("mma", fidelity), MATH)
  if isinstance(acc, DstAcc): return acc.set(res)
  return res

def elwadd(b: MemRef, a: MemRef) -> MemRef:
  """TRISC1 FPU elementwise add of SrcB + SrcA -> Dst."""
  if (b.space, a.space) != ("B", "A") or b.shape != a.shape or b.rows != a.rows or a.rows != 16:
    raise TypeError("expected matching full B,A faces")
  t = _current.get()
  return t.emit("FPU", (b, a), (t.like(b, "Dst", dtype=dtypes.f32),), Matrix("add", 1), MATH)

class FpuNs:
  mvmul = staticmethod(mvmul)
  add = staticmethod(elwadd)

fpu = FpuNs()

rows, cols = "rows", "cols"

class Broadcast:
  ROW, COL, SCALAR = rows, cols, "scalar"
  COLUMN = COL

def _splat(x: MemRef, row: int | None, col: int | None) -> MemRef:
  t = _current.get()
  return t.emit("BCAST", (x,), (t.new("Dst", x.shape, x.dtype, x.rows if row is None else 16),), (row, col), MATH)

def _broadcast(x, mode, row: int = 0) -> MemRef:
  x = _unwrap(x)
  if x.space != "Dst" or x.dtype is not dtypes.f32 or x.valid: raise TypeError("broadcast requires an unpadded FP32 Dst value")
  if type(row) is not int or not 0 <= row < x.rows: raise IndexError("broadcast row outside face")
  if mode == Broadcast.ROW: return _splat(x, row, None)
  if mode == Broadcast.SCALAR: return _splat(x, row, 0)
  if mode == Broadcast.COL and not row: return _splat(x, None, 0)
  raise ValueError("expected ROW, COL or SCALAR broadcast")

@dataclass(frozen=True)
class _Elements:
  x: MemRef
  def __getitem__(self, index: int) -> MemRef:
    x = self.x
    if x.space not in ("L1", "Dst") or x.rows != 1 or x.faces != 1 or x.valid:
      raise TypeError("elem requires a single unpadded L1 or Dst row")
    if type(index) is not int or not 0 <= index < 16: raise IndexError("expected a static column in [0, 16)")
    return _splat(unpack_dst(x) if x.space == "L1" else x, None, index)

def lane_map(kind, x) -> MemRef:
  x = _unwrap(x)
  if x.space != "Dst" or x.dtype is not dtypes.f32: raise TypeError("expected FP32 Dst")
  t = _current.get()
  return t.emit("MAP", (x,), (t.like(x),), kind, MATH)

def _unary(name: str):
  def fn(x, *, approx=None):
    if approx not in (None, "fast", "exact"): raise ValueError("expected approx='exact' or 'fast'")
    if approx == "fast" and (name + "_fast" not in vars(SfpuNs)): raise ValueError(f"no fast variant of {name}")
    return lane_map(name + ("_fast" if approx == "fast" else ""), x)
  fn.__name__ = name
  return staticmethod(fn)

def _reduce(x, kind: str, over) -> MemRef:
  x = _unwrap(x)
  if x.space != "Dst" or x.dtype is not dtypes.f32: raise TypeError("reduction requires FP32 Dst")
  t = _current.get()
  if over is all:
    if x.rows != 1: x = _reduce(x, kind, rows)
    out, name = t.new("Dst", (), x.dtype, 1), kind + "_all"
  elif over == cols: out, name = t.like(x), "row_" + kind
  elif over == rows and not x.valid:
    if x.rows == 1: return x
    out, name = t.new("Dst", x.shape, x.dtype, 1), "col_" + kind
  else: raise ValueError("expected cols, rows or all on supported faces")
  return t.emit("REDUCE", (x,), (out,), name, MATH)

class SfpuNs:
  exp, exp2, log2, recip, sqrt, rsqrt = map(_unary, ("exp", "exp2", "log2", "recip", "sqrt", "rsqrt"))
  sigmoid, silu, tanh, gelu = map(_unary, ("sigmoid", "silu", "tanh", "gelu"))
  recip_fast, exp_fast, exp2_fast, rsqrt_fast = map(_unary, ("recip_fast", "exp_fast", "exp2_fast", "rsqrt_fast"))
  sigmoid_fast, silu_fast, tanh_fast, gelu_fast = map(_unary, ("sigmoid_fast", "silu_fast", "tanh_fast", "gelu_fast"))

  @staticmethod
  def map(fn, *xs) -> MemRef:
    t = _current.get()
    xs = tuple(_unwrap(x) for x in xs)
    refs = [x for x in xs if isinstance(x, MemRef)]
    if not refs or any(x.space != "Dst" for x in refs): raise TypeError("expected Dst operands")
    like = max(refs, key=lambda x: x.faces)
    inputs, args = [], []
    for x in xs:
      if isinstance(x, (int, float)):
        args.append(x)
        continue
      if not isinstance(x, MemRef): raise TypeError("expected a Dst operand or scalar constant")
      if (x.faces != 1 and x.shape != like.shape) or (x.rows, x.valid) != (like.rows, like.valid):
        raise TypeError("expected matching Dst shapes")
      args.append(lr.LParam(len(inputs), x.dtype))
      inputs.append(x)
    expr = fn(*args)
    if not isinstance(expr, lr.LaneExpr) or expr.dtype not in (dtypes.f32, dtypes.i32, dtypes.bool):
      raise TypeError("expected an FP32, int32 or predicate lane expression")
    return t.emit("MAP", inputs, (t.like(like, dtype=expr.dtype),), expr, MATH)

  @staticmethod
  def maximum(x, y): return sfpu.map(lr.maximum, x, y)
  @staticmethod
  def minimum(x, y): return sfpu.map(lr.minimum, x, y)
  @staticmethod
  def sum(x, *, over=all): return _reduce(x, "sum", over)
  @staticmethod
  def max(x, *, over=all): return _reduce(x, "max", over)
  @staticmethod
  def row_sum(x): return sfpu.sum(x, over=cols)
  @staticmethod
  def row_max(x): return sfpu.max(x, over=cols)

sfpu = SfpuNs()

def log(x): return sfpu.log2(x) * 0.6931471805599453

def pack(x, dtype: DType | None = None, *, stages: int = 1, relu: bool = False, layout=TILED,
         add=None, l1_acc=None, to: MemRef | None = None, round: bool | None = None):  # noqa: A002
  """TRISC2 Packer: Dst -> L1. Pass `to=` for an L1 buffer slice, `l1_acc=` for hardware L1 accumulation, `round=` for BF16 rounding."""
  x = _unwrap(x)
  if x.space != "Dst": raise TypeError("pack expects Dst")
  if type(stages) is not int or stages < 1: raise ValueError("invalid ring depth")
  if add is not None and l1_acc is not None: raise ValueError("specify add or l1_acc, not both")
  t = _current.get()
  if layout not in (TILED, ROW_MAJOR): raise TypeError("expected TILED or ROW_MAJOR")
  if layout is ROW_MAJOR and len(x.shape) > 1 and x.faces != x.shape[-1]:
    raise ValueError("row-major pack expects a horizontal strip of faces")
  accumulate, blocked = None, False
  if to is not None:
    if to.space != "L1" or to.pitch != 1 or layout != TILED or stages != 1 or add is not None:
      raise TypeError("pack destination must be a contiguous tiled L1 output or scratch buffer")
    t.use(to, write=True)
    if (x.faces, x.rows) != (to.faces, to.rows) or dtype not in (None, to.dtype): raise TypeError("L1 write shape or dtype mismatch")
    if to.nbytes % 64 and any(o.id == to.id and o.nbytes != to.nbytes for o in t.outputs):
      raise ValueError("pack short L1 rows together in 64-byte blocks")
    dtype = to.dtype
    if l1_acc is not None:
      accumulate = val(l1_acc)
      t.scalar(accumulate)
      if accumulate.vmin < 0 or accumulate.vmax > 1: raise ValueError("expected an l1_acc predicate")
      if dtype not in (dtypes.f32, dtypes.bf16, dtypes.f16): raise TypeError("L1 accumulation requires FP32, BF16 or FP16")
  elif l1_acc is not None:
    raise ValueError("l1_acc requires an explicit `to=` L1 destination")
  if add is not None:
    add_ref, pred = add if isinstance(add, tuple) else (add, True)
    accumulate = val(pred)
    t.scalar(accumulate)
    if accumulate.vmin < 0 or accumulate.vmax > 1: raise ValueError("expected an accumulation predicate")
    if not isinstance(add_ref, MemRef) or add_ref.space != "L1" or add_ref.row_major or layout is not TILED or stages != 1:
      raise TypeError("pack(add=...) expects a tiled L1 accumulator")
    blocked = add_ref.scope != t.scope or add_ref.id in t.zero_init
    if add_ref.id in t.zero_init: accumulate = accumulate & (t.zero_init[add_ref.id] > 0)
    dtype = dtype or add_ref.dtype
    if dtype not in (dtypes.f32, dtypes.bf16, dtypes.f16) or (x.shape, x.rows, dtype) != (add_ref.shape, add_ref.rows, add_ref.dtype):
      raise TypeError("L1 accumulation requires matching FP32, BF16 or FP16 tiles")
    add = add_ref
  do_round = (not blocked and l1_acc is None) if round is None else round
  if dtype is dtypes.bf16 and x.dtype is dtypes.f32 and do_round: x = lane_map("round_bf16", x)
  elif dtype in (dtypes.i32, dtypes.u32) and x.dtype is dtypes.f32: x = sfpu.map(lambda v: v.cast(dtypes.i32), x)
  elif x.dtype in (dtypes.i32, dtypes.u32) and dtype is not None and dtype not in (dtypes.i32, dtypes.u32):
    raise TypeError("cast integer Dst to f32 before packing as float")
  if to is not None:
    t.unwritten.discard(to.id)
    out = to
  else:
    out = t.like(x, "L1", dtype=dtype or x.dtype, stages=stages, row_major=layout is ROW_MAJOR)
  if blocked: out = replace(out, offset=add.offset)
  return t.emit("PACK", (x,) if add is None else (x, add), (out,), (relu, accumulate), PACK)

class Kernel:
  def __init__(self, fn, cores):
    update_wrapper(self, fn)
    self.fn, self.cores = fn, cores
    self.sig = inspect.signature(fn, eval_str=True)
    self._cache: dict[tuple, KernelProgram] = {}

  def _symbolic_dims(self) -> set[str]:
    out: set[str] = set()
    for p in self.sig.parameters.values():
      if isinstance(p.annotation, Buffer): out.update(d for d in p.annotation.shape if isinstance(d, str))
      elif isinstance(p.annotation, BoundedDType): out.update(d for d in (p.annotation.lo, p.annotation.hi) if isinstance(d, str))
    return out

  def _resolve_device(self, bound, grid):
    card = self.cores.card if isinstance(self.cores, Workers) else None
    for arg in bound.arguments.values():
      if isinstance(arg, Buffer) and arg.mem is not None:
        if card is not None and card is not arg.card: raise ValueError("kernel inputs and workers must share a device")
        card = arg.card
    if card is not None:
      if grid is not None and grid != card.grid: raise ValueError("grid does not match the selected device")
      grid = card.grid
    return launch_config(grid, self.cores)

  def _bind_args(self, t: Trace, bound, dims: dict[str, int], cores: int) -> set[str]:
    scalar_params = []
    for name, p in self.sig.parameters.items():
      ann, s = p.annotation, bound.arguments.get(name, p.annotation)
      if isinstance(ann, BoundedDType) or ann in (dtypes.i32, dtypes.u32, Param) or isinstance(s, Param):
        scalar_params.append((name, ann, s))
        continue
      if not isinstance(s, Buffer): continue
      if s is not ann and isinstance(ann, Buffer):
        if s.face != ann.face or s.space != ann.space or len(s.shape) != len(ann.shape): raise TypeError(f"{name}: layout mismatch")
        if s.dtype not in (ann.dtype.choices if isinstance(ann.dtype, DTypeUnion) else (ann.dtype,)): raise TypeError(f"{name}: dtype mismatch")
        for n, d in zip(s.shape, ann.shape):
          if n != (dims.setdefault(d, n) if isinstance(d, str) else d): raise ValueError(f"{name}: dimension {d} mismatch")
      s = s.concrete(dims)
      if s.layout != TILED: raise TypeError("expected tiled buffer")
      if s.core_mask is not None and s.core_mask & ((1 << cores) - 1) != (1 << cores) - 1: raise ValueError("missing L1 workers")
      x = t.new("L1" if s.space == AddrSpace.LOCAL else "DRAM", s.shape, s.dtype, s.face[0], valid=s.valid)
      t.inputs.append(x)
      bound.arguments[name] = x
    for name, ann, s in scalar_params:
      if isinstance(ann, BoundedDType):
        lo = dims[ann.lo] if isinstance(ann.lo, str) else ann.lo
        hi = (dims[ann.hi] if isinstance(ann.hi, str) else ann.hi) - 1
      elif isinstance(s, Param) and s.bounds is not None: lo, hi = s.bounds
      else: lo, hi = (0, (1 << 31) - 1) if ann is dtypes.u32 else (-(1 << 31), (1 << 31) - 1)
      if isinstance(s, Param) and s.bounds is not None: lo, hi = max(lo, s.bounds[0]), min(hi, s.bounds[1])
      if lo > hi: raise ValueError(f"{name}: empty param bounds [{lo}, {hi}]")
      t.params.append((name, lo, hi))
      bound.arguments[name] = param(len(t.params) - 1, name, lo, hi)
    return {name for name, _, _ in scalar_params}

  def _validate_outputs(self, t: Trace, raw_result) -> tuple[tuple[MemRef, ...], tuple[tuple[int, int], ...]]:
    in_slot = {x.id: i for i, x in enumerate(t.inputs)}
    if raw_result is None and not t.outputs and t.mutated_inputs:
      mut_outs = tuple(x for x in t.inputs if x.id in t.mutated_inputs)
      return mut_outs, tuple((i, in_slot[x.id]) for i, x in enumerate(mut_outs))
    result = () if raw_result is None else tuple(_unwrap(x) for x in _tuple(raw_result))
    returned, allocated = {x.id for x in result}, {x.id for x in t.outputs}
    if not result or len(returned) != len(result) or not allocated <= returned: raise ValueError("return each fresh output once")
    if t.unwritten:
      space = next(o.space for o in t.outputs if o.id in t.unwritten)
      raise ValueError(f"unwritten {space} output")
    if local := returned - allocated:
      used = {x.id for o in t.ops for x in o.src}
      terminal = {x.id for o in t.ops if not o.scope for x in o.dst if x.space == "L1" and x.id not in used and x.offset is val(0)}
      if not local <= terminal: raise ValueError("return each fresh output once (expected a whole L1 or DRAM buffer)")
    updates = [(oi, in_slot[t.updates[o.id]]) for oi, o in enumerate(result) if o.id in t.updates]
    # Include any directly mutated DRAM/L1 inputs alongside explicit returned outputs.
    out_list = list(result)
    for x in t.inputs:
      if x.id in t.mutated_inputs and x.id not in {t.updates.get(o.id) for o in result}:
        updates.append((len(out_list), in_slot[x.id]))
        out_list.append(x)
    return tuple(out_list), tuple(updates)

  def lower(self, *args, grid=None, to: str = "emit", **kw) -> KernelProgram:
    t0 = time.perf_counter() if VIZ else 0.0
    sym = self._symbolic_dims()
    dims = {k: kw.pop(k) for k in list(kw) if k in sym and k not in self.sig.parameters}
    bound = self.sig.bind_partial(*args, **kw)
    bound.apply_defaults()
    grid, cores = self._resolve_device(bound, grid)
    t = Trace(grid, cores)
    scalar_names = self._bind_args(t, bound, dims, cores)
    cache_key = None
    if TT_KERNEL_CACHE:
      static_args = tuple((k, v) for k, v in bound.arguments.items() if not isinstance(v, MemRef) and k not in scalar_names)
      if (static := specialization(self.fn, static_args)) is not None:
        cache_key = (grid, cores, to, bool(VIZ), tuple(x.signature for x in t.inputs), tuple(t.params), static)
        if (hit := self._cache.get(cache_key)) is not None: return hit
    token = _current.set(t)
    try: raw_result = self.fn(*bound.args, **bound.kwargs)
    finally: _current.reset(token)
    if t.scope: raise ValueError("unclosed loop")
    outputs, updates = self._validate_outputs(t, raw_result)
    program = KernelProgram(self.fn.__name__, grid, cores, tuple(t.inputs), outputs, tuple(t.ops), params=tuple(t.params), updates=updates)
    if TT_KERNEL_CACHE and to == "emit" and not VIZ: lowered = cached_emit(program)
    else: lowered = program.lower(to, _trace_ms=(time.perf_counter() - t0) * 1000.0 if VIZ else None)
    if cache_key is not None: self._cache[cache_key] = lowered
    return lowered

  def compile(self, *args, **kwargs): return self.lower(*args, **kwargs).binary
  def explain(self, *args, **kwargs): print(self.lower(*args, **kwargs).summary())

  def __call__(self, *args, **kwargs):
    if (hook := _trace_hook.get()) is not None: return hook(self, args, kwargs)
    if (graph := _capture.get()) is not None: return self._enqueue(graph, args, kwargs, False)
    graph = CommandGraph()
    result = self._enqueue(graph, args, kwargs, False)
    graph.compile().run(wait=True)
    return result

  def enqueue(self, graph, /, *args, timed: bool = False, **kwargs):
    return self._enqueue(graph, args, kwargs, timed)

  def _enqueue(self, graph, args, kwargs, timed: bool):
    bound = self.sig.bind(*args, **kwargs)
    bound.apply_defaults()
    ins = [s for s in bound.arguments.values() if isinstance(s, Buffer)]
    card = self.cores.card if isinstance(self.cores, Workers) else ins[0].card if ins else get_card()
    p = self.lower(*args, grid=card.grid, **kwargs)
    upd = dict(p.updates)
    out = tuple(
      ins[upd[i]] if i in upd else (
        Buffer.l1(_buffer(x), device=card, cores=(1 << p.cores) - 1) if x.space == "L1" else graph.empty(_buffer(x), device=card)
      )
      for i, x in enumerate(p.outputs)
    )
    reads, writes = [x.mem for x in ins], [x.mem for x in out]
    scalars = []
    for name, lo, hi in p.params:
      v = bound.arguments[name]
      if isinstance(v, Param): scalars.append(replace(v, bounds=(lo, hi)))
      else:
        if not lo <= v <= hi: raise ValueError(f"param {name}={v} outside [{lo}, {hi}]")
        scalars.append(v)
    graph.exec(card, p.binary, reads + writes + scalars, reads=reads, writes=writes, timed=timed, _kernel=p)
    return None if not out else out[0] if len(out) == 1 else out

def kernel(fn=None, *, cores=None):
  """Launch on all input-device workers, a worker count, or a specific device's .all."""
  return (lambda f: Kernel(f, cores)) if fn is None else Kernel(fn, cores)
