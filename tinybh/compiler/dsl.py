"""The kernel DSL.

A kernel is a five-process network that runs on every worker. Each verb fires one process: it takes
tokens from one store and puts a token in another. A value's type is the store it lives in.

  DRAM --read--> L1 --unpack--> SrcA/SrcB/Dst --math--> Dst --pack--> L1 --write--> DRAM
       BRISC        TRISC0                    TRISC1        TRISC2       NCRISC

Python runs the body once. `Trace` records each firing as an SSA op, `Kernel` binds the arguments
and hands the finished program to the compiler.
"""
from __future__ import annotations
import inspect, operator, sys, time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import update_wrapper
from math import prod
from tinybh.arch import FACE_ROWS, SRCA_MAX_FACES, SRCB_MAX_FACES
from tinybh.dtype import AddrSpace, BoundedDType, DType, DTypeUnion, dtypes
from tinybh.helpers import VIZ
from tinybh.runtime import CommandGraph, get_card
from tinybh.runtime.abi import L1_END, RECT_ALL
from tinybh.runtime.buffer import ROW_MAJOR, TILED, Buffer, split_shape
from tinybh.runtime.card import Workers
from tinybh.runtime.graph import Param, _capture
from . import TT_KERNEL_CACHE, cached_emit, specialization
from . import sfpu as lr
from .emit import launch_config
from .ir import (
  BRISC, MATH, NCRISC, PACK, UNPACK, Bcast, Gather, KernelProgram, Lanes, Matrix, MemRef, Multicast, Op, Reduce, Region, Scalar, Send, Stack, Val,
  alu, has_param, load_refs, node, opener_of, param, val,
)

# **** Tracer ****

_current: ContextVar[Trace] = ContextVar("kernel_trace")

def _origin() -> str:
  f = sys._getframe(2)
  while f and f.f_globals.get("__package__") == __package__: f = f.f_back
  return f"{f.f_code.co_filename}:{f.f_lineno}" if f else ""

def _tuple(x) -> tuple:
  return x if isinstance(x, tuple) else (x,)

def _ref(x):
  """The IR reference behind a DSL value."""
  return x.ref if isinstance(x, Value) else x

def _constraints(pred: Val) -> dict[int, tuple[int, int]]:
  """The scalar ranges a true predicate implies, keyed by scalar identity."""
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

@dataclass
class Capture:
  """An accumulator first touched inside a region: its value before, and the value the region sees on entry."""
  acc: Acc
  initial: MemRef | None
  argument: MemRef | None
  written: bool = False

@dataclass
class Branch:
  """A closed `when` block, kept until the next op so that `otherwise` can still attach its else branch."""
  region: Region
  scope: tuple[int, ...]
  cut: int                 # ops before the implicit ELSE and END
  end: int                 # ops after END
  ids: tuple[int, int]     # the id counter before and after the implicit END
  taken: list              # (accumulator, value before, value in the taken branch)

class Trace:
  def __init__(self, grid, cores: int):
    self.grid, self.cores = grid, cores
    self.ops: list[Op] = []
    self.scope: tuple[int, ...] = ()
    self.next_id, self.accs, self.owner = 0, 0, object()
    self.inputs: list[MemRef] = []
    self.outputs: list[MemRef] = []
    self.params: list[tuple[str, int, int]] = []
    self.unwritten: set[int] = set()
    self.scratch_l1: dict[int, MemRef] = {}
    self.written_l1: set[int] = set()
    self.mutated_inputs: set[int] = set()
    self.bounds_stack: list[dict[int, tuple[int, int]]] = []
    self.acc_frames: list[dict[int, Capture]] = []
    self.branch: Branch | None = None

  # Values

  def new(self, space: str, shape, dtype: DType, rows: int = 16, **kw) -> MemRef:
    if rows not in FACE_ROWS or any(type(n) is not int or n <= 0 for n in shape): raise ValueError("invalid tile shape")
    self.next_id += 1
    return MemRef(self.next_id - 1, space, tuple(shape), dtype, rows, owner=self.owner, scope=kw.pop("scope", self.scope), **kw)

  def like(self, x: MemRef, space: str | None = None, **kw) -> MemRef:
    return self.new(space or x.space, x.tiles, kw.pop("dtype", x.dtype), x.rows, valid=x.valid, block=x.block, **kw)

  def use(self, x, *, write: bool = False):
    x = _ref(x)
    if x.owner is not self.owner: raise ValueError("value belongs to another trace")
    if self.scope[:len(x.scope)] != x.scope:
      raise ValueError(f"{x} escapes its region: a value made inside bh.loop or bh.when is gone after it. Carry it in bh.var(...) and .set() it")
    self.scalar(x.offset)
    if x.space in ("L1", "DRAM"):
      is_output = any(o.id == x.id for o in self.outputs)
      if is_output and not write: raise ValueError("allocated outputs are write-only")
      if not write and x.id in self.scratch_l1 and x.id not in self.written_l1:
        raise ValueError("unwritten L1 scratch")
      if write and not is_output and x.id not in self.scratch_l1:
        if any(i.id == x.id for i in self.inputs): self.mutated_inputs.add(x.id)
        else: raise ValueError("cannot write to an anonymous read-only buffer")

  def scalar(self, v: Val):
    if v.op == "index" and v.arg not in self.scope: raise ValueError(f"{v} escapes its loop")
    for s in v.src: self.scalar(s)

  def pin(self, x: MemRef):
    """Keep the lane op that made `x` out of the pass that reads it."""
    self.use(x)
    for i in range(len(self.ops) - 1, -1, -1):
      o = self.ops[i]
      if any(y.id == x.id for y in o.dst):
        if isinstance(o.arg, Lanes): self.ops[i] = replace(o, arg=replace(o.arg, pinned=True))
        return

  def emit(self, kind: str, src=(), dst=(), arg=None, role: int | None = None):
    src = tuple(map(_ref, src))
    for x in src: self.use(x)
    if kind == "PACK": self.written_l1.add(dst[0].id)
    self.ops.append(Op(len(self.ops), kind, src, tuple(dst), arg, role, _origin(), self.scope))
    return dst[0] if len(dst) == 1 else tuple(dst)

  # Scalar ranges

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

  def within(self, x: Val, hi: int) -> bool:
    """Prove 0 <= x <= hi from the enclosing loops and branches when the scalar's own range is too wide."""
    if x.op == "const": return False
    lo, top = self.refined_bounds(x)
    if lo >= 0 and top <= hi: return True
    if x.vmin < 0: return False
    if x.op == "add":
      base, i = x.src
      if i.op == "index" and i.arg in self.scope:
        stop = self.ops[i.arg].arg.bound
        if stop.op == "sub" and stop.src[1] is base and stop.src[0].vmax <= hi + 1: return True
      if i.op == "const": x, hi = base, hi - i.arg
    for k in self.scope:
      if k < 0 or self.ops[k].kind != "IF": continue
      pred = self.ops[k].arg.bound
      match pred.op:
        case "slt" if pred.src[0] is x and pred.src[1].vmax <= hi + 1: return True
        case "eq" if pred.src[1].vmax == pred.src[1].vmin == 0:
          group = pred.src[0]
          if group.op == "special" and group.arg == "x" and x.op == "special" and x.arg == "id": return self.grid.rows <= hi + 1
          if group.op == "div" and group.src[0] is x and group.src[1].vmax <= hi + 1: return True
    return False

  # Regions

  def capture(self, acc: Acc) -> MemRef | None:
    """An accumulator's current value. Every loop entered since it was made gets its own argument, so snapshots taken outside keep their identity."""
    if self.scope[:len(acc._scope)] != acc._scope: raise ValueError("accumulator escapes its region")
    for depth in range(len(acc._scope), len(self.scope)):
      frame = self.acc_frames[depth]
      if id(acc) in frame: continue
      initial = acc._value
      is_loop = self.ops[opener_of(self.scope[depth])].kind == "RANGE"
      if is_loop and initial is None: raise ValueError("set a bh.var() variable before the loop that carries it")
      frame[id(acc)] = Capture(acc, initial, self.like(initial, scope=self.scope[:depth + 1]) if is_loop else initial)
      acc._value = frame[id(acc)].argument
    return acc._value

  def begin(self, kind: str, n) -> Region:
    nv = val(n)
    self.scalar(nv)
    i, idx = len(self.ops), None
    if kind == "RANGE":
      if nv.vmin < 0: raise ValueError("negative trip count")
      idx = node("index", (), i, 0, max(0, nv.vmax - 1))
    region = Region(i, nv, idx)
    self.emit(kind, arg=region)
    self.scope += (i,)
    self.acc_frames.append({})
    self.bounds_stack.append(_constraints(nv) if kind == "IF" else {})
    return region

  def _settle(self, r: Region) -> list[Capture]:
    """Leave a region's frame: restore the accumulators it only read and return the ones it wrote."""
    frame = self.acc_frames.pop()
    self.bounds_stack.pop()
    written, invariant = [], {}
    for c in sorted(frame.values(), key=lambda c: c.acc._order):  # carried in declaration order, however the body happens to touch them
      if c.written or c.acc._value is not c.argument: written.append(c)
      else:
        c.acc._value = c.initial
        if c.argument is not c.initial: invariant[c.argument.id] = c.initial
    if invariant:
      # A loop that only reads an accumulator sees a loop invariant. Put the outer value back in place of the provisional argument.
      def resolve(x):
        if (base := invariant.get(x.id)) is None: return x
        if x.signature == base.signature and x.offset is base.offset: return base
        return replace(x, id=base.id, scope=base.scope, offset=base.offset + x.offset)
      for i in range(r.opener + 1, len(self.ops)):
        self.ops[i] = replace(self.ops[i], src=tuple(map(resolve, self.ops[i].src)))
      for c in written: c.acc._value = resolve(c.acc._value)
    return written

  def _close(self, kind: str, r: Region, yielded=(), accs=(), like=()):
    """Leave the arm of `r` that ends here. The ELSE or END sits in the enclosing scope, and its sources are the values this arm
    hands to the join. END defines the join: one fresh value per carried accumulator."""
    for x in yielded: self.use(x)
    self.scope = self.scope[:-1]
    out = tuple(self.like(x) for x in like)
    self.ops.append(Op(len(self.ops), kind, tuple(yielded), out, r, None, _origin(), self.scope))
    for acc, y in zip(accs, out): acc._value = y

  def end_loop(self, r: Region):
    written = self._settle(r)
    if written:
      self.ops[r.opener] = replace(self.ops[r.opener], src=tuple(c.initial for c in written), dst=tuple(c.argument for c in written))
    self._close("END", r, [c.acc._value for c in written], [c.acc for c in written], [c.initial for c in written])

  def end_when(self, r: Region):
    """Close a `when` as if it had no else: accumulators keep their old value when the predicate is false."""
    outer = self.scope[:-1]
    taken = [(c.acc, c.initial, c.acc._value) for c in self._settle(r)]
    carried = [t for t in taken if t[1] is not None]
    befores = [before for _, before, _ in carried]
    cut, before_end = len(self.ops), self.next_id
    if carried:
      self._close("ELSE", r, [value for _, _, value in carried])
      self.scope = outer + (~r.opener,)
    self._close("END", r, befores, [acc for acc, _, _ in carried], befores)
    # A variable that had no value before is set only on this branch. It stays unset unless `otherwise` sets it too.
    for acc, before, _ in taken:
      if before is None: acc._value = None
    self.branch = Branch(r, outer, cut, len(self.ops), (before_end, self.next_id), taken)

  def begin_otherwise(self) -> Branch:
    b = self.branch
    if b is None or len(self.ops) != b.end or self.next_id != b.ids[1] or self.scope != b.scope:
      raise ValueError("bh.otherwise() must directly follow a bh.when() block")
    r, self.branch = b.region, None
    del self.ops[b.cut:]
    self.next_id = b.ids[0]
    for acc, before, _ in b.taken: acc._value = before
    self.scope = b.scope + (r.opener,)
    self._close("ELSE", r)  # `end_otherwise` knows what the taken branch hands on, and fills in the sources
    self.scope = b.scope + (~r.opener,)
    self.acc_frames.append({})
    self.bounds_stack.append(_constraints(~r.bound))
    return b

  def end_otherwise(self, b: Branch):
    r = b.region
    then = {id(acc): (acc, before, value) for acc, before, value in b.taken}
    other = {id(c.acc): (c.acc, c.initial, c.acc._value) for c in self._settle(r)}
    accs, yes, no = [], [], []
    for key in sorted({**then, **other}, key=lambda k: (then.get(k) or other[k])[0]._order):
      acc, before, _ = then.get(key) or other[key]
      accs.append(acc)
      yes.append(then[key][2] if key in then else before)
      no.append(other[key][2] if key in other else before)
    if any(x is None for x in (*yes, *no)): raise ValueError("a bh.var() variable must be set in both the bh.when block and its bh.otherwise")
    self.ops[b.cut] = replace(self.ops[b.cut], src=tuple(yes))
    self._close("END", r, no, accs, yes)

# **** Stores: a value is a token in one of five stores ****

class Value:
  """A token in a store. `ref` is its IR reference; descriptor fields such as `rows` and `nbytes` read through to it."""
  __slots__ = ("ref",)
  __hash__ = None  # type: ignore[assignment]

  def __init__(self, ref: MemRef): self.ref = ref
  def __getattr__(self, name: str):
    if hasattr(MemRef, name): return getattr(self.ref, name)
    raise AttributeError(f"{type(self).__name__} has no {name!r}: it lives in a different store, see the verbs on {type(self).__name__} in the DSL")
  def __bool__(self): raise TypeError("a traced value has no Python truth value: use bh.when or bh.where")
  def __repr__(self) -> str: return f"{type(self).__name__}<{self.ref.dtype.name}>{self.ref.shape}"

def _wrap(ref: MemRef) -> Value:
  return {"DRAM": DRAM, "L1": L1, "A": SrcA, "B": SrcB, "Dst": Dst}[ref.space](ref)

def _index(x: MemRef, key) -> MemRef:
  """Select leading blocks. The last two dimensions are the elements of one matrix and are never indexed."""
  if x.row_pitch: raise ValueError("consume a pitched DRAM view directly with read()")
  if x.row_major: raise ValueError("cannot slice a row-major strip by face")
  keys = key if isinstance(key, tuple) else (key,)
  if len(keys) > len(x.tiles): raise IndexError("too many tile indices")
  if len(keys) > len(x.shape) - 2: raise IndexError("index the leading block dimensions, not elements inside a matrix")
  off, shape, strides = x.offset, [], []
  for i, n in enumerate(x.tiles):
    k = keys[i] if i < len(keys) else slice(None)
    if isinstance(k, BlockSpan): k = slice(k.start, k.stop)
    if isinstance(k, slice):
      if k.step not in (None, 1): raise ValueError("expected contiguous slice")
      k, stop = 0 if k.start is None else k.start, n if k.stop is None else k.stop
      size_v = val(stop - k)
      if size_v.vmin != size_v.vmax or size_v.vmin <= 0: raise ValueError("expected fixed positive slice size")
      size = size_v.vmin
      shape.append(size)
      strides.append(x.pitch * prod(x.tiles[i + 1:]))
    else:
      size = 1
    kv = val(k)
    if (kv.vmin < 0 or kv.vmax + size > n) and not _current.get().within(kv, n - size):
      raise IndexError(f"axis {i}: {kv} [{kv.vmin},{kv.vmax + size - 1}] outside [0,{n - 1}]")
    off += kv * (x.pitch * prod(x.tiles[i + 1:]))
  pitch = 1 if x.space == "DRAM" else next((s for n, s in reversed(list(zip(shape, strides))) if n > 1), 1)
  breaks = [i for i, n in enumerate(shape) if n > 1 and strides[i] != pitch * prod(shape[i + 1:])]
  if x.space == "DRAM" and breaks == [0] and pitch == 1 and not x.valid:
    return replace(x, tiles=tuple(shape), offset=off, row_pitch=strides[0])
  if breaks: raise ValueError("expected a uniform face stride")
  if pitch != 1 and x.space != "L1": raise ValueError("non-contiguous slice requires L1")
  if x.valid and tuple(shape) != x.tiles: raise ValueError("cannot slice padded axes")
  return replace(x, tiles=tuple(shape), offset=off, pitch=pitch)

class Blocks(Value):
  """The stores addressed by block: DRAM, L1 and Dst."""
  __slots__ = ()

  def __getitem__(self, key): return _wrap(_index(self.ref, key))
  def __iter__(self):
    if len(self.ref.shape) <= 2: raise TypeError("iteration requires a leading block dimension")
    return (self[i] for i in range(self.ref.tiles[0]))

def _contiguous(x: MemRef, verb: str):
  if x.row_major or x.pitch != 1: raise TypeError(f"{verb} requires contiguous tiled L1")

class DRAM(Blocks):
  """Shared memory: kernel inputs and outputs."""
  __slots__ = ()
  def read(self, *, depth: int | None = None) -> L1:
    """BRISC: DRAM -> L1. `depth` is how many tokens may wait in L1; omit it to let placement size the ring."""
    return _transfer(self.ref, depth, None)

  def multicast(self, *, to: CoreGroup | None = None, root=None, noc: int | None = None, depth: int | None = None) -> L1:
    """One worker of the group reads DRAM and the NoC delivers the data to every member's L1."""
    return _transfer(self.ref, depth, _group(to, root, noc))

  def __setitem__(self, key, x):
    """NCRISC: L1 -> DRAM."""
    _write(x, self.ref if key is Ellipsis else _index(self.ref, key))

class L1(Blocks):
  """Worker-local memory."""
  __slots__ = ()
  def __setitem__(self, key, x): raise TypeError("L1 is written by the packer: v.pack(to=buf[i])")

  def unpack_a(self, T: bool = False) -> SrcA:
    """TRISC0: L1 -> SrcA, the right operand. `T` transposes each 16x16 face."""
    return _unpack("A", self.ref, T)

  def unpack_b(self) -> SrcB:
    """TRISC0: L1 -> SrcB, the left operand."""
    return _unpack("B", self.ref)

  def unpack_dst(self, T: bool = False) -> Dst:
    """TRISC0: L1 -> Dst. 32-bit data goes direct. Narrower floats and transposes pass through SrcA and TRISC1 widens them."""
    if T or self.ref.dtype not in (dtypes.f32, dtypes.i32, dtypes.u32): return self.unpack_a(T).widen()
    return _unpack("Dst", self.ref)

  def scalar(self, index=0, *, clamp=None) -> Val:
    """Load one i32/u32 element into an RV32 scalar. `clamp=(lo, hi)` gives it a usable range."""
    x, idx, t = self.ref, val(index), _current.get()
    if x.dtype not in (dtypes.i32, dtypes.u32): raise TypeError("scalar expects an i32/u32 L1 tile")
    t.use(x)
    t.scalar(idx)
    limit = x.faces * x.rows * 16
    if idx.vmin < 0 or idx.vmax >= limit: raise IndexError(f"scalar index [{idx.vmin}, {idx.vmax}] outside [0, {limit})")
    v = node("load_l1", (idx,), x, -(1 << 31), (1 << 31) - 1)
    return v.clamp(*clamp) if clamp is not None else v

  def multicast(self, *, to: CoreGroup | None = None, root=None, noc: int | None = None) -> L1:
    """NCRISC: the group's root sends its L1 block to every member."""
    t, x = _current.get(), self.ref
    _contiguous(x, "broadcast")
    route = _group(to, root, noc).route(t)
    return L1(t.emit("COPY", (x,), (t.like(x, "L1"),), route, route.noc))

  def send(self, *, to, source=None, when=None, recv_when=None) -> L1:
    """NCRISC: point-to-point L1 -> L1 to the worker at `to=(x, y)`. `source` is who each receiver hears from, needed when routing is dynamic."""
    t, x = _current.get(), self.ref
    _contiguous(x, "send")
    px, py = val(to[0]), val(to[1])
    sp = val(1) if when is None else val(when)
    rp = sp if recv_when is None else val(recv_when)
    fx, fy = (px, py) if source is None else (val(source[0]), val(source[1]))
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
          _check_coord(t, sx, sy, "send source")
          recv_map[(cx, cy)] = (sx, sy)
      if sent_map != recv_map: raise ValueError("send `to` and `source` do not match across active workers (pass source=...)")
    elif source is None:
      raise ValueError("pass source=(fx, fy) when send routing is dynamic")
    return L1(t.emit("COPY", (x,), (t.like(x, "L1"),), Send(_physical(px, py), _physical(fx, fy), (px, py), (fx, fy), sp, rp), NCRISC))

  def gather(self, *, root, at, count: int, when=None, root_when=None) -> L1:
    """NCRISC: many workers send their block into slot `at` of a `count`-slot buffer on `root=(x, y)`."""
    t, x = _current.get(), self.ref
    _contiguous(x, "gather")
    if type(count) is not int or count < 1: raise ValueError("gather count must be a positive int")
    rx, ry, at_v = val(root[0]), val(root[1]), val(at)
    pred = val(1) if when is None else val(when)
    base_root = (core.x == rx) & (core.y == ry)
    rw = None if root_when is None else val(root_when)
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
      def matches(expr: Val) -> bool:
        return {(cx, cy) for cx, cy, env in _core_envs(t) if expr.evaluate(env)} == set(targets)
      if rw is not None:
        is_root = base_root & rw
        if not matches(is_root): raise ValueError("gather root_when does not match active target roots")
      elif matches(base_root): is_root = base_root
      elif matches(base_root & pred): is_root = base_root & pred
      else: raise ValueError("gather roots do not match active senders; pass root_when=...")
    else:
      if at_v.vmin < 0 or at_v.vmax >= count: raise ValueError(f"gather slot {at_v} outside [0, {count - 1}]")
      is_root = base_root if rw is None else (base_root & rw)
    out = t.new("L1", (count, *x.tiles), x.dtype, x.rows, valid=x.valid, block=x.block)
    return L1(t.emit("COPY", (x,), (out,), Gather(_physical(rx, ry), (rx, ry), at_v, count, pred, is_root, single_root), NCRISC))

  def exchange(self) -> L1:
    """NCRISC: swap an L1 block with the same worker on the peer card over Ethernet."""
    t, x = _current.get(), self.ref
    _contiguous(x, "exchange")
    return L1(t.emit("COPY", (x,), (t.like(x, "L1"),), "exchange", NCRISC))

class SrcA(Value):
  """The right operand register. It holds one token, which the FPU consumes."""
  __slots__ = ()

  def widen(self) -> Dst:
    """TRISC1: SrcA -> Dst as FP32."""
    t, x = _current.get(), self.ref
    v = Dst(t.emit("FPU", (x,), (t.like(x, "Dst", dtype=dtypes.f32),), Matrix("widen", None), MATH))
    return v * (2.0 ** (127 - 15)) if x.dtype in (dtypes.f16, dtypes.fp8e4m3) else v

class SrcB(Value):
  """The left operand register. It holds one token, which the FPU consumes."""
  __slots__ = ()

rows, cols = "rows", "cols"

def _lanewise(fn):
  return lambda self, *args: _map(fn, self, *args)

class Dst(Blocks):
  """An immutable value in the Dst register. Arithmetic runs on the SFPU, lane by lane."""
  __slots__ = ()

  __add__, __sub__, __mul__, __truediv__ = map(_lanewise, (operator.add, operator.sub, operator.mul, operator.truediv))
  __rmul__ = __mul__
  __rsub__, __rtruediv__ = _lanewise(lambda a, b: b - a), _lanewise(lambda a, b: b / a)
  __neg__, __abs__, __invert__ = _lanewise(operator.neg), _lanewise(abs), _lanewise(operator.invert)
  __lt__, __le__, __gt__, __ge__, __eq__, __ne__ = map(_lanewise, (operator.lt, operator.le, operator.gt, operator.ge, operator.eq, operator.ne))  # type: ignore[assignment]
  __and__, __or__, __xor__, __lshift__, __rshift__ = map(_lanewise, (operator.and_, operator.or_, operator.xor, operator.lshift, operator.rshift))
  __rand__, __ror__, __rxor__ = __and__, __or__, __xor__
  def __radd__(self, x): return Dst(self.ref) if type(x) is int and x == 0 else self + x  # lets sum() add up a list of values

  def log(self) -> Dst: return self.log2() * 0.6931471805599453
  def maximum(self, y) -> Dst: return _map(lr.maximum, self, y)
  def minimum(self, y) -> Dst: return _map(lr.minimum, self, y)
  def cast(self, dtype: DType) -> Dst: return self if dtype is self.ref.dtype else _map(lambda x: x.cast(dtype), self)
  def bitcast(self, dtype: DType) -> Dst: return self if dtype is self.ref.dtype else _map(lambda x: x.bitcast(dtype), self)
  def trunc(self) -> Dst: return _map(lambda x: x.trunc(), self)

  def stoch_round(self, dtype: DType) -> Dst:
    """Round stochastically to the precision of `dtype` (BF16 or FP16). The value stays FP32 in Dst."""
    return _map(lambda x: x.stoch_round(dtype).cast(dtypes.f32), self)

  def eval(self) -> Dst:  # noqa: A003
    """Finish this value in an SFPU pass of its own, where it would otherwise fuse into the expression that uses it."""
    _current.get().pin(self.ref)
    return Dst(self.ref)

  def sum(self, *, over=None) -> Dst:
    """Sum within each face: `over=cols` gives row sums, `over=rows` one row per face, and no `over` the total in every lane of one row."""
    return _reduce(self.ref, "sum", over)

  def max(self, *, over=None) -> Dst:
    """Maximum within each face, with the same axes as `sum`."""
    return _reduce(self.ref, "max", over)

  def bcast(self, *, row: int | None = None, col: int | None = None) -> Dst:
    """Repeat one row down every row (`row=r`), one column across every column (`col=c`), or element `(r, 0)` across each face (`row=r, col=0`).

    A column other than 0 needs a single-row value, so spreading lane `c` over a face is `.bcast(col=c).bcast(row=0)`.
    """
    x = self.ref
    if x.dtype is not dtypes.f32 or x.valid: raise TypeError("broadcast requires an unpadded FP32 Dst value")
    if row is None and col is None: raise ValueError("bcast needs row=, col= or both")
    if row is not None and (type(row) is not int or not 0 <= row < x.rows): raise IndexError("broadcast row outside face")
    if col is not None and (type(col) is not int or not 0 <= col < 16): raise IndexError("expected a static column in [0, 16)")
    if col and (row is not None or x.rows != 1 or x.faces != 1): raise TypeError("a column other than 0 requires a single unpadded row")
    t = _current.get()
    block = x.block if row is None else (max(16, x.shape[-2]), x.shape[-1])
    return Dst(t.emit("SFPU", (x,), (t.new("Dst", x.tiles, x.dtype, x.rows if row is None else 16, block=block),), Bcast(row, col), MATH))

  def pack(self, dtype: DType | None = None, *, to: L1 | None = None, add=None, round: bool | None = None,  # noqa: A002
           relu: bool = False, layout=TILED, depth: int = 1) -> L1:
    """TRISC2: Dst -> L1.

    Without `to` the result is a fresh L1 token, and `depth` is how many of them may wait for their consumer.
    `to=buf[i]` packs into scratch or an L1 output, and `add=pred` makes the packer add to what is there.
    BF16 rounds to nearest unless `add` is given; `round` overrides that. `relu` clamps negatives to zero.
    """
    t, x, to = _current.get(), self.ref, _ref(to)
    if type(depth) is not int or depth < 1: raise ValueError("invalid ring depth")
    if layout not in (TILED, ROW_MAJOR): raise TypeError("expected TILED or ROW_MAJOR")
    if layout is ROW_MAJOR and len(x.tiles) > 1 and x.faces != x.tiles[-1]:
      raise ValueError("row-major pack expects a horizontal strip of faces")
    accumulate = None
    if to is not None:
      if to.space != "L1" or to.pitch != 1 or layout != TILED or depth != 1:
        raise TypeError("pack destination must be a contiguous tiled L1 output or scratch buffer")
      t.use(to, write=True)
      if (x.faces, x.rows) != (to.faces, to.rows) or dtype not in (None, to.dtype): raise TypeError("L1 write shape or dtype mismatch")
      if to.nbytes % 64 and any(y.id == to.id and y.nbytes != to.nbytes for y in (*t.outputs, *t.inputs, *t.scratch_l1.values())):
        raise ValueError("pack short L1 rows together in 64-byte blocks")
      dtype = to.dtype
      if add is not None:
        accumulate = val(add)
        t.scalar(accumulate)
        if accumulate.vmin == 1: t.use(to)
        if accumulate.vmin < 0 or accumulate.vmax > 1: raise ValueError("expected an `add` predicate")
        if dtype not in (dtypes.f32, dtypes.bf16, dtypes.f16): raise TypeError("L1 accumulation requires FP32, BF16 or FP16")
    elif add is not None:
      raise ValueError("`add` requires an explicit `to=` L1 destination")
    v = Dst(x)
    if dtype is dtypes.bf16 and x.dtype is dtypes.f32 and (add is None if round is None else round): v = _lane("round_bf16", v)
    elif dtype in (dtypes.i32, dtypes.u32) and x.dtype is dtypes.f32: v = v.cast(dtypes.i32)
    elif x.dtype in (dtypes.i32, dtypes.u32) and dtype is not None and dtype not in (dtypes.i32, dtypes.u32):
      raise TypeError("cast integer Dst to f32 before packing as float")
    if to is not None: t.unwritten.discard(to.id)
    else: to = t.like(v.ref, "L1", dtype=dtype or v.ref.dtype, depth=depth, row_major=layout is ROW_MAJOR)
    return L1(t.emit("PACK", (v.ref,), (to,), (relu, accumulate), PACK))

# The SFPU math library. `fast=True` picks the cheaper approximation where one exists.
MATH_APPROX = ("recip", "exp", "exp2", "rsqrt", "sigmoid", "silu", "tanh", "gelu")
MATH_EXACT = ("log2", "sqrt")

def _approx(name: str):
  def method(self, *, fast: bool = False) -> Dst: return _lane(name + "_fast" if fast else name, self)
  method.__name__ = name
  return method

def _exact(name: str):
  def method(self) -> Dst: return _lane(name, self)
  method.__name__ = name
  return method

for _name in MATH_APPROX: setattr(Dst, _name, _approx(_name))
for _name in MATH_EXACT: setattr(Dst, _name, _exact(_name))

class Acc(Dst):
  """A mutable Dst variable. It reads as its current value; `mvmul`, `+=` and `set` replace that value, including across loops and branches."""
  __slots__ = ("_value", "_scope", "_trace", "_signature", "_order")

  def __init__(self, value: MemRef | None, signature: tuple, trace: Trace):
    self._value, self._signature, self._scope, self._trace, self._order = value, signature, trace.scope, trace, trace.accs
    trace.accs += 1

  @property
  def ref(self) -> MemRef:
    if (x := self._trace.capture(self)) is None: raise ValueError("this bh.var() variable is read before both branches have set it")
    return x

  @property
  def value(self) -> Dst:
    """A snapshot of the current value, unaffected by later updates."""
    return Dst(self.ref)

  def set(self, value) -> Acc:  # noqa: A003
    t, x = self._trace, _ref(value)
    t.capture(self)
    if not isinstance(x, MemRef) or x.space != "Dst" or x.signature != (self._signature or x.signature):
      raise TypeError("Dst accumulator update must match shape, dtype, face and validity")
    t.use(x)
    self._signature = x.signature
    if t.scope != self._scope: t.acc_frames[-1][id(self)].written = True
    self._value, t.branch = x, None
    return self

  def mvmul(self, b: SrcB, a: SrcA, *, fidelity: int | None = None) -> Acc:
    """TRISC1 FPU: add the matrix product `b @ a` to this accumulator. Each fidelity phase adds mantissa bits and costs one pass."""
    return self.set(_mvmul(self.ref, _ref(b), _ref(a), fidelity))

  def __iadd__(self, x) -> Acc: return self.set(self.value + x)
  def __isub__(self, x) -> Acc: return self.set(self.value - x)
  def __imul__(self, x) -> Acc: return self.set(self.value * x)

def _transfer(x: MemRef, depth: int | None, group: CoreGroup | None) -> L1:
  t = _current.get()
  if depth is not None and (type(depth) is not int or depth < 1): raise ValueError("invalid ring depth")
  route = group.route(t) if group else None
  return L1(t.emit("COPY", (x,), (t.like(x, "L1", depth=depth if t.scope else 1),), route or "read", route.noc if route else BRISC))

def _write(x, to: MemRef):
  t, x = _current.get(), _ref(x)
  t.use(to, write=True)
  if x.space == "Dst": raise TypeError("pack a Dst value before writing it: out[i] = v.pack(dtype)")
  if x.row_major: raise ValueError("cannot write row-major data to tiled DRAM")
  if x.pitch != 1 or to.row_pitch: raise ValueError("expected contiguous DMA source")
  if x.space != "L1" or (x.faces, x.rows, x.dtype) != (to.faces, to.rows, to.dtype): raise TypeError("write shape or dtype mismatch")
  if to.id not in t.mutated_inputs:
    if has_param(to.offset) or any(has_param(t.ops[opener_of(k)].arg.bound) for k in t.scope):
      raise ValueError("dynamic output write requires an input buffer")
    if not t.scope and t.cores > 1 and to.offset.op == "const": raise ValueError("duplicate output write across workers")
  t.unwritten.discard(to.id)
  t.emit("COPY", (x,), (to,), "write", NCRISC)

def _unpack(space: str, x: MemRef, T: bool = False):
  t = _current.get()
  if x.row_major: raise TypeError("unpack requires tiled L1")
  if T and (space != "A" or x.rows != 16): raise ValueError("transpose requires full SrcA faces")
  if space in ("A", "B") and x.faces > (SRCA_MAX_FACES if space == "A" else SRCB_MAX_FACES):
    raise ValueError(f"too many faces for Src{space}")
  return _wrap(t.emit("UNPACK", (x,), (t.like(x, space),), "transpose" if T else "unpack", UNPACK))

def _mvmul(acc: MemRef, b: MemRef, a: MemRef, fidelity: int | None) -> MemRef:
  if (acc.space, b.space, a.space) != ("Dst", "B", "A"): raise TypeError("mvmul expects a Dst accumulator, then SrcB, then SrcA")
  if b.shape[-1] != 16 or a.shape[-2] != 16: raise ValueError("mvmul contracts groups of 16 elements")
  if acc.block and acc.block != acc.face and acc.block != (b.rows * b.faces, 16 * a.faces):
    raise ValueError("mvmul output matrix shape mismatch")
  if acc.faces != b.faces * a.faces or acc.rows != b.rows or a.rows != 16: raise ValueError("mvmul shape mismatch")
  t = _current.get()
  return t.emit("FPU", (acc, b, a), (t.like(acc),), Matrix("mma", fidelity), MATH)

def _elwmul(acc: MemRef, b: MemRef, a: MemRef, fidelity: int | None) -> MemRef:
  """TRISC1 FPU: add the elementwise product SrcB * SrcA to a Dst accumulator, in fidelity phases."""
  if (acc.space, b.space, a.space) != ("Dst", "B", "A"): raise TypeError("elwmul expects a Dst accumulator, then SrcB, then SrcA")
  if not (acc.tiles == b.tiles == a.tiles) or not (acc.rows == b.rows == a.rows == 16): raise ValueError("elwmul expects matching full faces")
  t = _current.get()
  return t.emit("FPU", (acc, b, a), (t.like(acc),), Matrix("mul", fidelity), MATH)

def _map(fn, *xs) -> Dst:
  """The lane expression `fn` over Dst operands. Constants and lane-only expressions such as `lane()` pass through to `fn`."""
  t = _current.get()
  xs = tuple(map(_ref, xs))
  refs = [x for x in xs if isinstance(x, MemRef)]
  if not refs or any(x.space != "Dst" for x in refs): raise TypeError("expected Dst operands")
  like = max(refs, key=lambda x: x.faces)
  inputs, args = [], []
  for x in xs:
    if not isinstance(x, MemRef):
      args.append(x)
      continue
    if (x.faces != 1 and x.tiles != like.tiles) or (x.rows, x.valid) != (like.rows, like.valid):
      raise TypeError("expected matching Dst shapes")
    args.append(lr.LParam(len(inputs), x.dtype))
    inputs.append(x)
  expr = fn(*args)
  if not isinstance(expr, lr.LaneExpr) or expr.dtype not in (dtypes.f32, dtypes.i32, dtypes.bool):
    raise TypeError("expected an FP32, int32 or predicate lane expression")
  return Dst(t.emit("SFPU", inputs, (t.like(like, dtype=expr.dtype),), Lanes(expr), MATH))

def _lane(kind: str, x) -> Dst:
  x = _ref(x)
  if x.space != "Dst" or x.dtype is not dtypes.f32: raise TypeError("expected FP32 Dst")
  t = _current.get()
  return Dst(t.emit("SFPU", (x,), (t.like(x),), Lanes(kind), MATH))

def _reduce(x: MemRef, kind: str, over) -> Dst:
  if x.dtype is not dtypes.f32: raise TypeError("reduction requires FP32 Dst")
  t = _current.get()
  if over is None:
    if x.rows != 1: x = _reduce(x, kind, rows).ref
    out, name = t.new("Dst", (), x.dtype, 1), kind + "_all"
  elif over == cols: out, name = t.like(x), "row_" + kind
  elif over == rows and not x.valid:
    if x.rows == 1: return Dst(x)
    out, name = t.new("Dst", x.tiles, x.dtype, 1, block=(1, x.shape[-1])), "col_" + kind
  else: raise ValueError("expected over=bh.cols, over=bh.rows or no axis on supported faces")
  return Dst(t.emit("SFPU", (x,), (out,), Reduce(name), MATH))

# **** Control flow ****

def loop(n):
  """A device loop of `n` trips. Use Python `range` to unroll at trace time instead."""
  t = _current.get()
  r = t.begin("RANGE", n)
  yield r.index
  t.end_loop(r)

@dataclass(frozen=True, slots=True)
class BlockSpan:
  index: Val | int
  start: Val | int
  stop: Val | int
  length: int

def blocks(n: int, size: int):
  """A device loop over the full `size`-wide spans of `0..n`, then one static span for the remainder. Index a buffer with the span."""
  if type(n) is not int or type(size) is not int or n < 0 or size < 1:
    raise ValueError("blocks expects nonnegative int n and positive int size")
  full, rem = divmod(n, size)
  if full:
    for b in loop(full): yield BlockSpan(b, b * size, b * size + size, size)
  if rem: yield BlockSpan(full, full * size, n, rem)

def shard(n: int):
  """Split `0..n` evenly across the active workers. Each worker loops over its own contiguous share."""
  if type(n) is not int or n < 1: raise ValueError("shard expects a positive static size")
  q, r = divmod(n, _current.get().cores)
  if not r:
    for i in loop(q): yield core.id * q + i
    return
  start = core.id * q + where(core.id < r, core.id, r)
  for i in loop(q + (core.id < r)):
    x = start + i
    yield node(x.op, x.src, x.arg, 0, n - 1)

@contextmanager
def when(pred):
  """Run the block only where `pred` holds. Scalar ranges narrow inside, and accumulators keep their old value outside."""
  t = _current.get()
  r = t.begin("IF", pred)
  yield
  t.end_when(r)

@contextmanager
def otherwise():
  """The else branch of the `when` block directly above."""
  t = _current.get()
  b = t.begin_otherwise()
  yield
  t.end_otherwise(b)

# **** Topology ****

def _coord(x, y): return val(x), val(y)

def _physical(x, y): return ((y + 2) << 6) + x + where(x < 7, 1, 3)

def _core_only(v: Val) -> bool:
  return v.op in ("const", "special") or (v.op != "load_l1" and bool(v.src) and all(_core_only(s) for s in v.src))

def _core_envs(t: Trace):
  for cid in range(t.cores):
    cx, cy = divmod(cid, t.grid.rows)
    yield cx, cy, {("special", "id"): cid, ("special", "x"): cx, ("special", "y"): cy}

def _check_coord(t: Trace, tx: int, ty: int, label: str):
  if not (0 <= tx < t.grid.cols and 0 <= ty < t.grid.rows and tx * t.grid.rows + ty < t.cores):
    raise ValueError(f"{label} ({tx}, {ty}) outside active grid")

@dataclass(frozen=True)
class CoreGroup:
  """The workers one multicast reaches: all of them, or a rectangle with a root."""
  root: tuple[Val, Val]
  noc: int
  bounds: tuple

  @property
  def size(self):
    return self.bounds[2] * self.bounds[3] if self.bounds else _current.get().cores

  def with_root(self, root, noc: int | None = None) -> CoreGroup:
    return CoreGroup(_coord(*root), self.noc if noc is None else noc, self.bounds)

  def route(self, t: Trace) -> Multicast:
    if type(self.noc) is not int or self.noc not in (0, 1): raise ValueError("expected NoC 0 or 1")
    root = self.root
    if not all(_core_only(v) for v in (*root, *self.bounds)): raise ValueError("multicast topology must be fixed per worker")
    if all(v.op == "const" for v in root):
      x, y = (v.arg for v in root)
      if x < 0 or not 0 <= y < t.grid.rows or x * t.grid.rows + y >= t.cores: raise ValueError("multicast root outside active grid")
    rx, ry = root
    if self.bounds:
      x, y, w, h = self.bounds
      if w.vmin < 1 or h.vmin < 1 or x.vmin < 0 or y.vmin < 0 or (x + w).vmin > t.grid.cols or (y + h).vmin > t.grid.rows:
        raise ValueError("invalid multicast rectangle")
      for _, _, env in _core_envs(t):
        left, top, width, height, cx, cy = (v.evaluate(env) for v in (*self.bounds, *root))
        if not (left <= cx < left + width and top <= cy < top + height):
          raise ValueError("multicast root outside rectangle")
        _check_coord(t, left + width - 1, top + height - 1, "multicast rectangle")
      route, peers = _physical(x, y) | (_physical(x + w - 1, y + h - 1) << 12), w * h - 1
    else:
      for _, _, env in _core_envs(t): _check_coord(t, rx.evaluate(env), ry.evaluate(env), "multicast root")
      route, peers = val(RECT_ALL), val(t.cores - 1)
    niu = self.noc << 24
    return Multicast((core.x == rx) & (core.y == ry), _physical(rx, ry) | niu, route | niu, peers, self.noc, (rx, ry))

def _group(to: CoreGroup | None, root, noc: int | None) -> CoreGroup:
  grp = core.all if to is None else to
  if not isinstance(grp, CoreGroup): raise TypeError("expected a worker group")
  return grp.with_root(root if root is not None else grp.root, noc)

def rect(x, y, w, h, *, root=None, noc: int = 0) -> CoreGroup:
  """A custom group: the `w` by `h` rectangle of workers at `(x, y)`. Its root defaults to that corner."""
  return CoreGroup(_coord(*(root if root is not None else (x, y))), noc, tuple(map(val, (x, y, w, h))))

class Core:
  """This worker. `id` runs down columns, so id == x * grid.rows + y."""
  @property
  def count(self) -> int: return _current.get().cores
  @property
  def grid(self): return _current.get().grid
  @property
  def id(self) -> Val: return node("special", (), "id", 0, _current.get().cores - 1)  # noqa: A003
  @property
  def x(self) -> Val:
    t = _current.get()
    return node("special", (), "x", 0, (t.cores - 1) // t.grid.rows)
  @property
  def y(self) -> Val:
    t = _current.get()
    return node("special", (), "y", 0, min(t.grid.rows, t.cores) - 1)
  @property
  def all(self) -> CoreGroup: return CoreGroup(_coord(0, 0), 1, ())  # noqa: A003
  @property
  def row(self) -> CoreGroup:
    full, tail = divmod(self.count, self.grid.rows)
    width = full + (self.y < tail) if tail else full
    return rect(0, self.y, width, 1, root=(0, self.y), noc=0)
  @property
  def col(self) -> CoreGroup:
    full, tail = divmod(self.count, self.grid.rows)
    height = where(self.x < full, self.grid.rows, tail) if tail else self.grid.rows
    return rect(self.x, 0, 1, height, root=(self.x, 0), noc=1)

core = Core()
Int = Val

# **** Allocation and free functions ****

def _allocation(shape, dtype) -> Buffer:
  shape = _ref(shape)
  if isinstance(shape, MemRef): shape = shape.buffer()
  spec = shape if isinstance(shape, Buffer) else Buffer(shape, dtype or dtypes.f32)
  if spec.layout != TILED: raise TypeError("expected a tiled buffer")
  return spec if dtype is None or dtype is spec.dtype else spec.replace(dtype=dtype)

def _spec(shape, dtype, space: AddrSpace) -> Buffer:
  """A kernel argument's descriptor. `shape` may be an existing Buffer, which keeps its own dtype and layout."""
  return shape.replace(space=space) if isinstance(shape, Buffer) else Buffer(shape, dtype, space)

class L1Space:
  """`bh.l1(shape, dtype)` describes a worker-local kernel argument, `bh.l1.empty(shape, dtype)` allocates scratch inside a kernel."""
  def __call__(self, shape, dtype: DType | DTypeUnion = dtypes.f32) -> Buffer: return _spec(shape, dtype, AddrSpace.LOCAL)

  @staticmethod
  def empty(shape, dtype: DType | None = None) -> L1:
    """Uninitialized worker scratch. `shape` may be another value to copy its layout. Returning the whole buffer makes it persistent."""
    t, s = _current.get(), _allocation(shape, dtype)
    x = t.new("L1", s.tiles, s.dtype, s.face[0], valid=s.valid, block=s.block)
    t.scratch_l1[x.id] = x
    return L1(x)

class DramSpace:
  """`bh.dram(shape, dtype)` describes a shared kernel argument, `bh.dram.empty(shape, dtype)` declares an output inside a kernel."""
  def __call__(self, shape, dtype: DType | DTypeUnion = dtypes.f32) -> Buffer: return _spec(shape, dtype, AddrSpace.GLOBAL)

  @staticmethod
  def empty(shape, dtype: DType | None = None) -> DRAM:
    """A fresh DRAM output, allocated by the runtime. Declare it outside control flow and return it whole."""
    t = _current.get()
    if t.scope: raise ValueError("allocate outputs outside control flow")
    s = _allocation(shape, dtype)
    x = t.new("DRAM", s.tiles, s.dtype, s.face[0], valid=s.valid, block=s.block)
    t.outputs.append(x)
    t.unwritten.add(x.id)
    return DRAM(x)

l1, dram = L1Space(), DramSpace()

def zeros(shape, dtype: DType = dtypes.f32) -> Acc:
  """A zeroed accumulator. Feeding `mvmul` it costs one ZEROACC."""
  t = _current.get()
  shp, r, block = split_shape(shape)
  x = t.emit("SFPU", dst=(t.new("Dst", shp, dtype, r, block=block),), arg=Lanes("zero"), role=MATH)
  return Acc(x, x.signature, t)

def full(shape, value: float, dtype: DType = dtypes.f32) -> Acc:
  """An accumulator that starts at `value` in every lane."""
  return var(zeros(shape, dtype) + value)

def splat(v: int | Int, shape=(1, 16)) -> Dst:
  """Fill an i32 Dst value with one RV32 scalar on this worker."""
  t, v = _current.get(), val(v)
  t.scalar(v)
  for ref in load_refs(v): t.use(ref)
  shp, r, block = split_shape(shape)
  return Dst(t.emit("SFPU", dst=(t.new("Dst", shp, dtypes.i32, r, block=block),), arg=Scalar(v), role=MATH))

def var(x: Dst | None = None) -> Acc:
  """A Dst variable holding the value `x`. With no value it is unset until both a `when` and its `otherwise` set it."""
  t = _current.get()
  if x is None: return Acc(None, None, t)
  if not isinstance(x, Dst): raise TypeError("bh.var() takes a Dst value to start from, or nothing")
  return Acc(x.ref, x.ref.signature, t)

def where(p, x, y):
  """Select per lane when `p` is a lane predicate such as `x > 0.` or `lane() < 4`, or per worker when it is a scalar."""
  values = any(isinstance(v, Value) for v in (p, x, y))
  if isinstance(p, (Value, lr.LaneExpr)): return _map(lr.where, p, x, y) if values else lr.where(p, x, y)
  if values:
    raise TypeError("a scalar predicate cannot select Dst values: use `with bh.when(p): v.set(x)` on a bh.var, then `with bh.otherwise(): v.set(y)`")
  return alu("select", p, x, y)

def stack(*values) -> Dst:
  """Stack matching unpadded Dst values along a new leading axis."""
  t = _current.get()
  xs = tuple(map(_ref, values))
  if not xs or xs[0].space != "Dst" or xs[0].valid or any(x.signature != xs[0].signature for x in xs):
    raise ValueError("stack needs matching unpadded Dst values")
  x = xs[0]
  return Dst(t.emit("SFPU", xs, (t.new("Dst", (len(xs), *x.tiles), x.dtype, x.rows, block=x.block),), Stack(), MATH))

def elwadd(b: SrcB, a: SrcA) -> Dst:
  """TRISC1 FPU: the elementwise sum SrcB + SrcA as a fresh Dst value."""
  b, a = _ref(b), _ref(a)
  if (b.space, a.space) != ("B", "A") or b.tiles != a.tiles or b.rows != a.rows or a.rows != 16:
    raise TypeError("expected matching full B,A faces")
  t = _current.get()
  return Dst(t.emit("FPU", (b, a), (t.like(b, "Dst", dtype=dtypes.f32),), Matrix("add", 1), MATH))

def _elwsub(a: SrcA, b: SrcB) -> Dst:
  """TRISC1 FPU: the elementwise difference SrcA - SrcB as a fresh Dst value."""
  a, b = _ref(a), _ref(b)
  if (a.space, b.space) != ("A", "B") or a.tiles != b.tiles or a.rows != b.rows or a.rows != 16:
    raise TypeError("expected matching full A,B faces")
  t = _current.get()
  return Dst(t.emit("FPU", (a, b), (t.like(a, "Dst", dtype=dtypes.f32),), Matrix("sub", 1), MATH))

class Sfpu:
  """The raw SFPU intrinsics of `compiler/sfpu.py`, taking Dst values: `sfpu.exexp(x)`, `sfpu.setexp(x, 0)`, `sfpu.lut6(x, slopes, offsets)`."""
  def __getattr__(self, name: str):
    fn = getattr(lr, name)
    if not callable(fn) or isinstance(fn, type): return fn
    def intrinsic(*args, **kw):
      return _map(lambda *lanes: fn(*lanes, **kw), *args) if any(isinstance(x, Value) for x in args) else fn(*args, **kw)
    return intrinsic

sfpu = Sfpu()

def lane():
  """The element index within a four-row group, from 0 through 63."""
  return lr.lane()

def lane_row():
  """The zero-based row within each Dst face, as an i32 lane expression."""
  return lr.lane_row()

def lane_col():
  """The zero-based column within each Dst face, as an i32 lane expression."""
  return lr.lane_col()

def _function(name: str):
  def fn(x, *args, **kw): return getattr(x, name)(*args, **kw)
  fn.__name__, fn.__doc__ = name, f"`{name}(x)` is `x.{name}()`."
  return fn

# The Dst math methods are also free functions, so formulas can be written the way they read: log(1. + exp(x)).
recip, exp, exp2, rsqrt, sigmoid, silu, tanh, gelu, log2, sqrt, log, maximum, minimum = map(
  _function, (*MATH_APPROX, *MATH_EXACT, "log", "maximum", "minimum"))

# **** Kernel ****

_trace_hook: ContextVar = ContextVar("kernel_trace_hook", default=None)

class Kernel:
  def __init__(self, fn, cores):
    update_wrapper(self, fn)
    self.fn, self.cores = fn, cores
    self.sig = inspect.signature(fn, eval_str=True)
    self._cache: dict[tuple, KernelProgram] = {}

  def _symbolic_dims(self) -> set[str]:
    out: set[str] = set()
    for p in self.sig.parameters.values():
      if isinstance(p.annotation, Buffer): out.update(d for d in p.annotation.tiles if isinstance(d, str))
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
    grid, cores = launch_config(grid, self.cores)
    return grid, cores, min(card.l1_limits[:cores]) if card is not None else L1_END

  def _bind_args(self, t: Trace, bound, dims: dict[str, int], cores: int) -> set[str]:
    scalar_params = []
    for name, p in self.sig.parameters.items():
      ann, s = p.annotation, bound.arguments.get(name, p.annotation)
      if isinstance(ann, BoundedDType) or ann in (dtypes.i32, dtypes.u32, Param) or isinstance(s, Param):
        scalar_params.append((name, ann, s))
        continue
      if not isinstance(s, Buffer): continue
      if s is not ann and isinstance(ann, Buffer):
        if s.face != ann.face or s.space != ann.space or (s.block or s.face) != (ann.block or ann.face) or len(s.tiles) != len(ann.tiles):
          raise TypeError(f"{name}: layout mismatch, expected {ann.shape}, got {s.shape}")
        if s.dtype not in (ann.dtype.choices if isinstance(ann.dtype, DTypeUnion) else (ann.dtype,)): raise TypeError(f"{name}: dtype mismatch")
        for n, d in zip(s.tiles, ann.tiles):
          if n != (dims.setdefault(d, n) if isinstance(d, str) else d): raise ValueError(f"{name}: dimension {d} mismatch")
      s = s.concrete(dims)
      if s.layout != TILED: raise TypeError("expected tiled buffer")
      if s.core_mask is not None and s.core_mask & ((1 << cores) - 1) != (1 << cores) - 1: raise ValueError("missing L1 workers")
      x = t.new("L1" if s.space == AddrSpace.LOCAL else "DRAM", s.tiles, s.dtype, s.face[0], valid=s.valid, block=s.block)
      t.inputs.append(x)
      bound.arguments[name] = _wrap(x)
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
    result = () if raw_result is None else tuple(map(_ref, _tuple(raw_result)))
    returned = {x.id: x for x in result if isinstance(x, MemRef)}
    if len(returned) != len(result) or any(returned.get(x.id) is not x for x in t.outputs):
      raise ValueError("return each fresh output once, as a whole buffer")
    if t.unwritten:
      space = next(o.space for o in t.outputs if o.id in t.unwritten)
      raise ValueError(f"unwritten {space} output")
    used = {x.id for o in t.ops for x in o.src}
    terminal = {x.id: x for o in t.ops if not o.scope for x in o.dst if x.space == "L1" and x.id not in used}
    # `bh.l1.empty` declares storage, only a pack defines its contents. A slice never becomes the whole result.
    for k, scratch in t.scratch_l1.items():
      terminal.pop(k, None)
      if k in returned and k not in t.written_l1: raise ValueError("unwritten L1 output")
      if not scratch.scope and k in t.written_l1: terminal[k] = scratch
    allowed = {**terminal, **{x.id: x for x in (*t.outputs, *t.inputs)}}
    if any(allowed.get(x.id) is not x or (x.id in in_slot and x.id not in t.mutated_inputs) for x in result):
      raise ValueError("return each fresh output once (expected a whole L1 or DRAM buffer)")
    outputs = result + tuple(x for x in t.inputs if x.id in t.mutated_inputs and x.id not in returned)
    if not outputs: raise ValueError("return each fresh output once or mutate an input")
    return outputs, tuple((i, in_slot[x.id]) for i, x in enumerate(outputs) if x.id in in_slot)

  def lower(self, *args, grid=None, to: str = "emit", **kw) -> KernelProgram:
    t0 = time.perf_counter() if VIZ else 0.0
    sym = self._symbolic_dims()
    dims = {k: kw.pop(k) for k in list(kw) if k in sym and k not in self.sig.parameters}
    bound = self.sig.bind_partial(*args, **kw)
    bound.apply_defaults()
    grid, cores, limit = self._resolve_device(bound, grid)
    t = Trace(grid, cores)
    scalar_names = self._bind_args(t, bound, dims, cores)
    cache_key = None
    if TT_KERNEL_CACHE:
      static_args = tuple((k, v) for k, v in bound.arguments.items() if not isinstance(v, Value) and k not in scalar_names)
      if (static := specialization(self.fn, static_args)) is not None:
        cache_key = (grid, cores, limit, to, bool(VIZ), tuple(x.signature for x in t.inputs), tuple(t.params), static)
        if (hit := self._cache.get(cache_key)) is not None: return hit
    token = _current.set(t)
    try: raw_result = self.fn(*bound.args, **bound.kwargs)
    finally: _current.reset(token)
    if t.scope: raise ValueError("unclosed loop")
    outputs, updates = self._validate_outputs(t, raw_result)
    program = KernelProgram(self.fn.__name__, grid, cores, tuple(t.inputs), outputs, tuple(t.ops), params=tuple(t.params), updates=updates,
                            scratch=tuple(t.scratch_l1.values()), l1_limit=limit, return_count=0 if raw_result is None else len(_tuple(raw_result)))
    if TT_KERNEL_CACHE and to == "emit" and not VIZ: lowered = cached_emit(program)
    else: lowered = program.lower(to, _trace_ms=(time.perf_counter() - t0) * 1000.0 if VIZ else None)
    if cache_key is not None: self._cache[cache_key] = lowered
    return lowered

  def compile(self, *args, **kwargs): return self.lower(*args, **kwargs).binary  # noqa: A003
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
        Buffer.l1(x.buffer(), device=card, cores=(1 << p.cores) - 1) if x.space == "L1" else graph.empty(x.buffer(), device=card)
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
    return p.result(out)

def kernel(fn=None, *, cores=None):
  """Launch on all input-device workers, a worker count, or a specific device's .all."""
  return (lambda f: Kernel(f, cores)) if fn is None else Kernel(fn, cores)
