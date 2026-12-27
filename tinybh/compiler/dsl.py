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
from tinybh.runtime import CommandGraph, get_card
from tinybh.runtime.abi import RECT_ALL
from tinybh.runtime.buffer import ROW_MAJOR, TILED, Buffer
from tinybh.runtime.card import Workers
from tinybh.runtime.graph import Param, _capture

from . import lregs as lr
from . import TT_KERNEL_CACHE, cached_emit, specialization
from .emit import launch_config
from .uop import (
  BRISC,
  MATH,
  NCRISC,
  PACK,
  UNPACK,
  Gather,
  KernelProgram,
  MemRef,
  Multicast,
  Op,
  Region,
  Send,
  alu,
  has_param,
  node,
  param,
  val,
)

_current = ContextVar("kernel_trace")
_trace_hook = ContextVar("kernel_trace_hook", default=None)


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
    self.inputs, self.outputs, self.params = [], {}, []
    self.zero_init, self.updates = {}, {}
    self.unwritten = set()

  def new(self, space, shape, dtype, rows=16, **kw):
    if rows not in FACE_ROWS or any(type(n) is not int or n <= 0 for n in shape):
      raise ValueError("invalid tile shape")
    return MemRef(next(self.ids), space, tuple(shape), dtype, rows, owner=self.owner, scope=kw.pop("scope", self.scope), **kw)

  def like(self, x, space=None, **kw):
    return self.new(space or x.space, x.shape, kw.pop("dtype", x.dtype), x.rows, valid=x.valid, **kw)

  def use(self, x, *, write=False):
    if x.owner is not self.owner:
      raise ValueError("value belongs to another trace")
    if self.scope[: len(x.scope)] != x.scope:
      raise ValueError(f"{x} escapes its region: return it through fold or cond")
    self.scalar(x.offset)
    if write:
      if x.id not in self.outputs:
        raise ValueError("inputs are immutable")
      if x.id not in self.updates:
        if has_param(x.offset) or any(has_param(self.ops[max(k, ~k)].arg.bound) for k in self.scope):
          raise ValueError("dynamic output write requires dram.update")
        if x.space == "DRAM" and not self.scope and self.cores > 1 and x.offset.op == "const":
          raise ValueError("duplicate output write across workers")
      self.unwritten.discard(x.id)
    elif x.id in self.outputs:
      raise ValueError("allocated outputs are write-only")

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


def _blocks(t, r, prev, body):
  block = next(body, None)
  uses = [o for o in t.ops[r.opener + 1:] if any(x.id == prev.id for x in o.src)]
  if len(uses) != 1 or uses[0].kind != "PACK" or uses[0].dst[0] is not block or uses[0].scope != t.scope:
    raise ValueError("yield the matching pack(add=prev[...]) once")
  region = [t.ops[i] for i in t.scope[len(prev.scope):]]
  if any(o.kind != "RANGE" or o.arg.bound.op != "const" for o in region):
    raise ValueError("block yields require static loops")
  if prev.shape != (*[o.arg.bound.arg for o in region], *block.shape) or prev[tuple(o.arg.index for o in region)].offset is not block.offset:
    raise ValueError("yield each L1 block once in dense loop order")
  t.emit("YIELD", (block,), arg=r)
  done = object()
  if next(body, done) is not done or t.scope != prev.scope or any(x.id == prev.id for o in t.ops[uses[0].id + 1:] for x in o.src):
    raise ValueError("expected one symbolic block yield and no reuse of the carry")


def fold(n, init, fn):
  """Trace fn(index, *carry) once and return the final loop-carried value or tuple."""
  t, initial = _current.get(), _tuple(init)
  zero = isinstance(init, Buffer) and init.space == AddrSpace.LOCAL
  if zero:
    if val(n).vmin < 1 or init.layout != TILED or init.valid or init.mem is not None:
      raise ValueError("zero-initialized L1 fold needs a nonempty range and a tiled descriptor")
    initial = (t.emit("INIT", dst=(t.new("L1", init.shape, init.dtype, init.face[0]),)),)
  if not initial or any(not isinstance(x, MemRef) or x.space not in ("Dst", "L1") or x.row_major for x in initial):
    raise TypeError("fold expects Dst values or tiled L1 accumulators")
  r, args = t.begin("RANGE", n, initial)
  if zero:
    t.zero_init[args[0].id] = r.index
  result = fn(r.index, *args)
  if inspect.isgenerator(result) and not isinstance(init, tuple) and args[0].space == "L1":
    _blocks(t, r, args[0], result)
    return t.end(r, initial)[0]
  if zero:
    raise TypeError("a zero-initialized L1 fold must yield its packed blocks")
  if isinstance(result, tuple) != isinstance(init, tuple):
    raise TypeError("fold body must preserve tuple structure")
  _yield(r, _tuple(result), initial)
  out = t.end(r, initial)
  return out if isinstance(init, tuple) else out[0]


def loop(n):
  """Trace one symbolic iteration of a device loop with no carried state."""
  t = _current.get()
  r, _ = t.begin("RANGE", n)
  yield r.index
  t.end(r)


@contextmanager
def on(pred):
  """Run a region only on workers where the scalar predicate is true."""
  t = _current.get()
  r, _ = t.begin("IF", pred)
  yield
  t.end(r)


def cond(pred, then_fn, else_fn):
  """Select Dst results from two branches with matching shapes and types."""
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
  """Select between values using a worker predicate or a per-lane mask."""
  if isinstance(p, MemRef):
    return sfpu.map(lr.where, p, x, y)
  if isinstance(p, lr.LaneExpr):
    return lr.where(p, x, y)
  return alu("select", p, x, y)


def lane():
  return lr.lane()


def scalar(x, index=0, *, clamp=None):
  """Read one int32/uint32 element from an L1 tile into an RV32 scalar Val (with optional bounds clamp)."""
  if not isinstance(x, MemRef) or x.space != "L1" or x.dtype not in (dtypes.i32, dtypes.u32):
    raise TypeError("scalar expects an i32/u32 L1 tile")
  idx = val(index)
  t = _current.get()
  t.use(x)
  t.scalar(idx)
  limit = x.faces * x.rows * 16
  if idx.vmin < 0 or idx.vmax >= limit:
    raise IndexError(f"scalar index [{idx.vmin}, {idx.vmax}] outside [0, {limit})")
  v = node("load_l1", (idx,), x, -(1 << 31), (1 << 31) - 1)
  return v.clamp(*clamp) if clamp is not None else v


class _Core:
  @property
  def count(self):
    return _current.get().cores

  @property
  def grid(self):
    return _current.get().grid

  @property
  def id(self):
    return node("special", (), "id", 0, _current.get().cores - 1)

  @property
  def x(self):
    t = _current.get()
    return node("special", (), "x", 0, (t.cores - 1) // t.grid.rows)

  @property
  def y(self):
    t = _current.get()
    return node("special", (), "y", 0, min(t.grid.rows, t.cores) - 1)


core = _Core()


def shard(n):
  """Divide n indices across the active workers, giving early workers the remainder."""
  if type(n) is not int or n < 1:
    raise ValueError("shard expects a positive static size")
  q, r = divmod(n, _current.get().cores)
  if not r:
    for i in loop(q):
      yield core.id * q + i
    return
  start = core.id * q + where(core.id < r, core.id, r)
  for i in loop(q + (core.id < r)):
    # The shorter final shards cannot execute the extra iteration.
    x = start + i
    yield node(x.op, x.src, x.arg, 0, n - 1)


class _Spec:
  def __init__(self, rows):
    self.rows = rows

  def __getitem__(self, key):
    dt, *shape = _tuple(key)
    return Buffer(tuple(shape) or (1,), dt, face=self.rows)


Tile, Row = _Spec(16), _Spec(1)


class _L1:
  @staticmethod
  def alloc(shape, dtype=None, *, face=16):
    """Declare a tiled output in each worker's L1. Assign Dst tiles and return the buffer."""
    return _output("L1", shape, dtype, face)

  def __getitem__(self, spec):
    return spec.replace(space=AddrSpace.LOCAL)


L1 = _L1()


def _buffer(x):
  if x.row_major:
    return Buffer((x.rows, 16 * x.faces), x.dtype, layout=ROW_MAJOR, space=AddrSpace.LOCAL)
  return Buffer(x.shape or (1,), x.dtype, face=x.rows, valid=x.valid, space=AddrSpace.LOCAL if x.space == "L1" else AddrSpace.GLOBAL)


def _output(space, shape, dtype, face):
  t = _current.get()
  if t.scope:
    raise ValueError("allocate outputs outside control flow")
  if isinstance(shape, MemRef):
    shape = _buffer(shape)
  s = shape if isinstance(shape, Buffer) else Buffer(shape, dtype or dtypes.f32, face=face)
  if s.layout != TILED:
    raise TypeError("expected tiled output")
  x = t.new(space, s.shape, dtype or s.dtype, s.face[0], valid=s.valid)
  t.outputs[x.id] = x
  t.unwritten.add(x.id)
  return x


class dram:
  @staticmethod
  def alloc(shape, dtype=None, *, face=16):
    """Declare a shared DRAM output. Assign disjoint tiles across workers and return the buffer."""
    return _output("DRAM", shape, dtype, face)

  @staticmethod
  def update(base):
    """Functional sparse/in-place DRAM state update: unwritten tiles retain `base`."""
    t = _current.get()
    if t.scope:
      raise ValueError("allocate outputs outside control flow")
    if not any(base is x and x.space == "DRAM" for x in t.inputs):
      raise ValueError("dram.update requires a whole DRAM kernel input")
    x = t.new("DRAM", base.shape, base.dtype, base.rows, valid=base.valid)
    t.outputs[x.id] = x
    t.updates[x.id] = base.id
    return x


def coord(x, y):
  return val(x), val(y)


def _physical(x, y):
  return ((y + 2) << 6) + x + where(x < 7, 1, 3)


def rect(x, y, w, h, *, root, noc=0):
  """Select a logical worker rectangle for multicast from root."""
  return _Group(coord(*root), noc, tuple(map(val, (x, y, w, h))))


def all_cores(noc=1, *, root=(0, 0)):
  """Multicast from root to all workers participating in this launch."""
  return _Group(coord(*root), noc, ())


@dataclass(frozen=True)
class _Group:
  root: tuple
  noc: int
  bounds: tuple

  def route(self, t):
    if type(self.noc) is not int or self.noc not in (0, 1):
      raise ValueError("expected NoC 0 or 1")
    # Participants must agree on the source and trip count.
    if not all(_core_only(v) for v in (*self.root, *self.bounds)):
      raise ValueError("multicast topology must be fixed per worker")
    if all(v.op == "const" for v in self.root):
      x, y = (v.arg for v in self.root)
      if x < 0 or not 0 <= y < t.grid.rows or x * t.grid.rows + y >= t.cores:
        raise ValueError("multicast root outside active grid")
    rx, ry = self.root
    if self.bounds:
      x, y, w, h = self.bounds
      if w.vmin < 1 or h.vmin < 1 or x.vmin < 0 or y.vmin < 0 or (x+w).vmin > t.grid.cols or (y+h).vmin > t.grid.rows:
        raise ValueError("invalid multicast rectangle")
      route = _physical(x, y) | (_physical(x+w-1, y+h-1) << 12)
      peers = w*h - 1
    else:
      route, peers = val(RECT_ALL), val(t.cores-1)
    niu = self.noc << 24
    return Multicast((core.x == rx) & (core.y == ry), _physical(rx, ry) | niu, route | niu, peers, self.noc, (rx, ry))


def _core_only(v):
  return v.op in ("const", "special") or (v.op != "load_l1" and bool(v.src) and all(_core_only(s) for s in v.src))


class noc:
  @staticmethod
  def read(x, *, stages=None, multicast=None):
    """Transfer DRAM tiles to L1. Inside a loop, the default ring holds two stages."""
    t = _current.get()
    if x.space != "DRAM" or x.id in t.outputs:
      raise ValueError("expected immutable DRAM input")
    depth = stages if stages is not None else (2 if t.scope else 1)
    if type(depth) is not int or depth < 1:
      raise ValueError("invalid ring depth")
    if multicast is not None and not isinstance(multicast, _Group):
      raise TypeError("expected rect(...) or all_cores(...)")
    route = multicast.route(t) if multicast is not None else None
    return t.emit("COPY", (x,), (t.like(x, "L1", stages=depth),), route or "read", route.noc if route else BRISC)

  @staticmethod
  def write(x, *, to=None):
    """Copy L1 to DRAM, packing Dst first if needed. Omit to for a whole fresh output."""
    t = _current.get()
    if to is None:
      to = dram.alloc(x)
    if to.space != "DRAM":
      raise TypeError("noc.write requires a DRAM destination")
    t.use(to, write=True)
    if x.space == "Dst":
      x = pack(x, dtype=to.dtype)
    if x.row_major:
      raise ValueError("cannot write row-major data to tiled DRAM")
    if x.pitch != 1 or to.row_pitch:
      raise ValueError("expected contiguous DMA source")
    if x.space != "L1" or (x.faces, x.rows, x.dtype) != (to.faces, to.rows, to.dtype):
      raise TypeError("write shape or dtype mismatch")
    return t.emit("COPY", (x,), (to,), "write", NCRISC)

  @staticmethod
  def broadcast(x, *, group):
    """Distribute the root's L1 tiles to the workers in group."""
    t = _current.get()
    if x.space != "L1" or x.row_major or x.pitch != 1:
      raise TypeError("broadcast requires contiguous tiled L1")
    if not isinstance(group, _Group):
      raise TypeError("expected rect(...) or all_cores(...)")
    route = group.route(t)
    return t.emit("BCAST_L1", (x,), (t.like(x, "L1", stages=1),), route, route.noc)

  @staticmethod
  def send(x, *, peer, from_peer=None, where=None, recv_where=None):
    """Exchange an L1 block with a peer. Supply from_peer for asymmetric routes."""
    t = _current.get()
    if x.space != "L1" or x.row_major or x.pitch != 1:
      raise TypeError("send requires contiguous tiled L1")
    px, py = val(peer[0]), val(peer[1])
    sp = val(1) if where is None else val(where)
    rp = sp if recv_where is None else val(recv_where)
    if from_peer is None:
      fx, fy = px, py
    else:
      fx, fy = val(from_peer[0]), val(from_peer[1])
    # Validate static core-only routing to catch mismatched pairs or deadlocks at trace time.
    vals = (px, py, fx, fy, sp, rp)
    if all(_core_only(v) for v in vals):
      sent_map, recv_map = {}, {}
      for cid in range(t.cores):
        cx, cy = divmod(cid, t.grid.rows)
        env = {("special", "id"): cid, ("special", "x"): cx, ("special", "y"): cy}
        if sp.evaluate(env):
          tx, ty = px.evaluate(env), py.evaluate(env)
          if not (0 <= tx < t.grid.cols and 0 <= ty < t.grid.rows and tx * t.grid.rows + ty < t.cores):
            raise ValueError(f"send peer ({tx}, {ty}) outside active grid")
          if (tx, ty) in sent_map:
            raise ValueError(f"multiple senders target ({tx}, {ty}); use noc.gather instead")
          sent_map[(tx, ty)] = (cx, cy)
        if rp.evaluate(env):
          sx, sy = fx.evaluate(env), fy.evaluate(env)
          if not (0 <= sx < t.grid.cols and 0 <= sy < t.grid.rows and sx * t.grid.rows + sy < t.cores):
            raise ValueError(f"send from_peer ({sx}, {sy}) outside active grid")
          recv_map[(cx, cy)] = (sx, sy)
      if sent_map != recv_map:
        raise ValueError("send peer and from_peer do not match across active workers (pass from_peer=...)")
    elif from_peer is None:
      raise ValueError("pass from_peer=(fx, fy) when send routing is dynamic")
    return t.emit("SEND", (x,), (t.like(x, "L1", stages=1),), Send(_physical(px, py), _physical(fx, fy), (px, py), (fx, fy), sp, rp), NCRISC)

  @staticmethod
  def gather(x, *, root, at, count, where=None, root_where=None):
    """Collect one L1 block per sender into the root worker’s slot indexed by at."""
    t = _current.get()
    if x.space != "L1" or x.row_major or x.pitch != 1:
      raise TypeError("gather requires contiguous tiled L1")
    if type(count) is not int or count < 1:
      raise ValueError("gather count must be a positive int")
    rx, ry = val(root[0]), val(root[1])
    at_v = val(at)
    pred = val(1) if where is None else val(where)
    base_root = (core.x == rx) & (core.y == ry)
    rw = None if root_where is None else val(root_where)
    single_root = rx.op == "const" and ry.op == "const"
    if not single_root and any(t.ops[max(k, ~k)].kind == "RANGE" and t.ops[max(k, ~k)].arg.bound.vmax > 1 for k in t.scope):
      raise ValueError("multi-root gather inside a loop is not yet supported")
    if all(_core_only(v) for v in (rx, ry, at_v, pred) + (() if rw is None else (rw,))):
      targets = {}
      for cid in range(t.cores):
        cx, cy = divmod(cid, t.grid.rows)
        env = {("special", "id"): cid, ("special", "x"): cx, ("special", "y"): cy}
        if pred.evaluate(env):
          tx, ty = rx.evaluate(env), ry.evaluate(env)
          if not (0 <= tx < t.grid.cols and 0 <= ty < t.grid.rows and tx * t.grid.rows + ty < t.cores):
            raise ValueError(f"gather root ({tx}, {ty}) outside active grid")
          slot = at_v.evaluate(env)
          if not 0 <= slot < count:
            raise ValueError(f"gather slot {slot} outside [0, {count - 1}]")
          slots = targets.setdefault((tx, ty), set())
          if slot in slots:
            raise ValueError(f"duplicate gather slot {slot} at root ({tx}, {ty})")
          slots.add(slot)
      for tgt, slots in targets.items():
        if len(slots) != count:
          raise ValueError(f"gather root {tgt} received {len(slots)} slots, expected {count}")
      def _matches(expr):
        got = set()
        for cid in range(t.cores):
          cx, cy = divmod(cid, t.grid.rows)
          if expr.evaluate({("special", "id"): cid, ("special", "x"): cx, ("special", "y"): cy}):
            got.add((cx, cy))
        return got == set(targets)
      if rw is not None:
        is_root = base_root & rw
        if not _matches(is_root):
          raise ValueError("gather root_where does not match active target roots")
      elif _matches(base_root):
        is_root = base_root
      elif _matches(base_root & pred):
        is_root = base_root & pred
      else:
        raise ValueError("gather roots do not match active senders; pass root_where=...")
    else:
      if at_v.vmin < 0 or at_v.vmax >= count:
        raise ValueError(f"gather slot {at_v} outside [0, {count - 1}]")
      is_root = base_root if rw is None else (base_root & rw)
    out = t.new("L1", (count, *x.shape), x.dtype, x.rows, valid=x.valid)
    return t.emit("GATHER", (x,), (out,), Gather(_physical(rx, ry), (rx, ry), at_v, count, pred, is_root, single_root), NCRISC)

  @staticmethod
  def exchange(x):
    """Symmetric 2x400G Ethernet peer-card L1 exchange (TP=2 / DDP)."""
    t = _current.get()
    if x.space != "L1" or x.row_major or x.pitch != 1:
      raise TypeError("exchange requires contiguous tiled L1")
    return t.emit("EXCHANGE", (x,), (t.like(x, "L1", stages=1),), "exchange", NCRISC)


class dst:
  @staticmethod
  def stack(values):
    t, xs = _current.get(), tuple(values)
    if not xs or xs[0].space != "Dst" or xs[0].valid or any(x.signature != xs[0].signature for x in xs):
      raise ValueError("stack needs matching unpadded Dst values")
    x = xs[0]
    return t.emit("STACK", xs, (t.new("Dst", (len(xs), *x.shape), x.dtype, x.rows),), role=MATH)

  @staticmethod
  def zeros(shape, dtype=dtypes.f32, *, face=16):
    t = _current.get()
    if isinstance(shape, Buffer):
      shape, dtype, face = shape.shape, shape.dtype, shape.face[0]
    return t.emit("MAP", dst=(t.new("Dst", _tuple(shape), dtype, face),), arg="zero", role=MATH)


def load(x, *, stages=None, multicast=None, T=False):
  """Load tiled DRAM or L1 into Dst. DRAM reads may use a ring or multicast."""
  if x.space == "DRAM":
    x = noc.read(x, stages=stages, multicast=multicast)
  elif x.space != "L1" or stages is not None or multicast is not None:
    raise TypeError("load expects DRAM or L1, with stages and multicast only for DRAM")
  return unpack.dst(x, T=T)


def _move(space, x, T=False):
  t = _current.get()
  if x.space != "L1" or x.row_major:
    raise TypeError("unpack requires tiled L1")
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
  def dst(x, *, T=False, bcast=None, row=0):
    if T:
      x = unpack.a(x, T=True)
    if bcast is not None:
      return unpack.dst(x).bcast(bcast, row)
    if row:
      raise ValueError("row requires a broadcast")
    if x.space == "L1" and x.dtype in (dtypes.f32, dtypes.i32, dtypes.u32):
      return _move("Dst", x)
    if x.space == "L1":
      x = unpack.a(x)
    if x.space != "A":
      raise TypeError("expected L1 or SrcA")
    t = _current.get()
    v = t.emit("MOVE", (x,), (t.like(x, "Dst", dtype=dtypes.f32),), "widen", MATH)
    # MOVA2D copies the FP16 exponent field without changing its bias.
    # LF8 also reaches SrcA in FP16 representation. Fuse the correction with the next map.
    return v * (2.0 ** (127 - 15)) if x.dtype in (dtypes.f16, dtypes.fp8e4m3) else v


@dataclass(frozen=True)
class Matrix:
  kind: str
  fidelity: int | None


class fpu:
  @staticmethod
  def mvmul(acc, b, a, *, fidelity=None):
    """Accumulate the product of SrcB and SrcA faces into Dst."""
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


rows, cols = "rows", "cols"


class Broadcast:
  ROW, COL, SCALAR = rows, cols, "scalar"
  COLUMN = COL


def _broadcast(x, mode, row):
  if x.space != "Dst" or x.dtype is not dtypes.f32 or x.valid:
    raise TypeError("broadcast requires an unpadded FP32 Dst value")
  if type(row) is not int or not 0 <= row < x.rows:
    raise IndexError("broadcast row outside face")
  if mode == Broadcast.ROW:
    return _splat(x, row, None)
  if mode == Broadcast.SCALAR:
    return _splat(x, row, 0)
  if mode == Broadcast.COL and not row:
    return _splat(x, None, 0)
  raise ValueError("expected ROW, COL or SCALAR broadcast")


def _splat(x, row, col):
  t = _current.get()
  out = t.new("Dst", x.shape, x.dtype, x.rows if row is None else 16)
  return t.emit("BCAST", (x,), (out,), (row, col), MATH)


@dataclass(frozen=True)
class _Elements:
  x: MemRef

  def __getitem__(self, index):
    x = self.x
    if x.space not in ("L1", "Dst") or x.rows != 1 or x.faces != 1 or x.valid:
      raise TypeError("elem requires a single unpadded L1 or Dst row")
    if type(index) is not int or not 0 <= index < 16:
      raise IndexError("expected a static column in [0, 16)")
    return _splat(unpack.dst(x) if x.space == "L1" else x, None, index)


def lane_map(kind, x):
  if x.space != "Dst" or x.dtype is not dtypes.f32:
    raise TypeError("expected FP32 Dst")
  t = _current.get()
  return t.emit("MAP", (x,), (t.like(x),), kind, MATH)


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
    """Apply a lane expression to Dst values and scalar constants."""
    t = _current.get()
    refs = [x for x in xs if isinstance(x, MemRef)]
    if not refs or any(x.space != "Dst" for x in refs):
      raise TypeError("expected Dst operands")
    like = max(refs, key=lambda x: x.faces)
    inputs, args = [], []
    for x in xs:
      if isinstance(x, (int, float)):
        args.append(x)
        continue
      if not isinstance(x, MemRef):
        raise TypeError("expected a Dst operand or scalar constant")
      if (x.faces != 1 and x.shape != like.shape) or (x.rows, x.valid) != (like.rows, like.valid):
        raise TypeError("expected matching Dst shapes")
      args.append(lr.LParam(len(inputs), x.dtype))
      inputs.append(x)
    expr = fn(*args)
    if not isinstance(expr, lr.LaneExpr) or expr.dtype not in (dtypes.f32, dtypes.i32, dtypes.bool):
      raise TypeError("expected an FP32, int32 or predicate lane expression")
    return t.emit("MAP", inputs, (t.like(like, dtype=expr.dtype),), expr, MATH)

  @staticmethod
  def maximum(x, y):
    return sfpu.map(lr.maximum, x, y)

  @staticmethod
  def minimum(x, y):
    return sfpu.map(lr.minimum, x, y)

  @staticmethod
  def sum(x, *, over=all):
    return _reduce(x, "sum", over)

  @staticmethod
  def max(x, *, over=all):
    return _reduce(x, "max", over)

  @staticmethod
  def row_sum(x):
    return sfpu.sum(x, over=cols)

  @staticmethod
  def row_max(x):
    return sfpu.max(x, over=cols)


def _reduce(x, kind, over):
  if x.space != "Dst" or x.dtype is not dtypes.f32:
    raise TypeError("reduction requires FP32 Dst")
  t = _current.get()
  if over is all:
    if x.rows != 1:
      x = _reduce(x, kind, rows)
    out, name = t.new("Dst", (), x.dtype, 1), kind + "_all"
  elif over == cols:
    out, name = t.like(x), "row_" + kind
  elif over == rows and not x.valid:
    if x.rows == 1:
      return x
    out, name = t.new("Dst", x.shape, x.dtype, 1), "col_" + kind
  else:
    raise ValueError("expected cols, rows or all on supported faces")
  return t.emit("REDUCE", (x,), (out,), name, MATH)


def log(x):
  return sfpu.log2(x) * 0.6931471805599453


def pack(x, *, dtype=None, stages=1, relu=False, layout=TILED, add=None, to=None):
  """Pack Dst into L1. Use add for accumulation or to for an explicit L1 output."""
  if x.space != "Dst":
    raise TypeError("pack expects Dst")
  if type(stages) is not int or stages < 1:
    raise ValueError("invalid ring depth")
  t = _current.get()
  if layout not in (TILED, ROW_MAJOR):
    raise TypeError("expected TILED or ROW_MAJOR")
  if layout is ROW_MAJOR and len(x.shape) > 1 and x.faces != x.shape[-1]:
    raise ValueError("row-major pack expects a horizontal strip of faces")
  if to is not None:
    if to.space != "L1" or to.pitch != 1 or layout != TILED or stages != 1 or add is not None:
      raise TypeError("pack destination must be a contiguous tiled L1 output")
    t.use(to, write=True)
    if (x.faces, x.rows) != (to.faces, to.rows) or dtype not in (None, to.dtype):
      raise TypeError("L1 write shape or dtype mismatch")
    dtype = to.dtype
  accumulate, blocked = None, False
  if add is not None:
    add, pred = add if isinstance(add, tuple) else (add, True)
    accumulate = val(pred)
    t.scalar(accumulate)
    if accumulate.vmin < 0 or accumulate.vmax > 1:
      raise ValueError("expected an accumulation predicate")
    if not isinstance(add, MemRef) or add.space != "L1" or add.row_major or layout is not TILED or stages != 1:
      raise TypeError("pack(add=...) expects a tiled L1 accumulator")
    blocked = add.scope != t.scope or add.id in t.zero_init
    if add.id in t.zero_init:
      accumulate = accumulate & (t.zero_init[add.id] > 0)
    dtype = dtype or add.dtype
    if dtype not in (dtypes.f32, dtypes.bf16, dtypes.f16) or (x.shape, x.rows, dtype) != (add.shape, add.rows, add.dtype):
      raise TypeError("L1 accumulation requires matching FP32, BF16 or FP16 tiles")
  # Block accumulators use the hardware BF16 conversion at the L1 adder.
  if dtype is dtypes.bf16 and x.dtype is dtypes.f32 and not blocked:
    x = lane_map("round_bf16", x)
  elif dtype in (dtypes.i32, dtypes.u32) and x.dtype is dtypes.f32:
    x = sfpu.map(lambda v: v.cast(dtypes.i32), x)
  elif x.dtype in (dtypes.i32, dtypes.u32) and dtype is not None and dtype not in (dtypes.i32, dtypes.u32):
    raise TypeError("cast integer Dst to f32 before packing as float")
  out = to if to is not None else t.like(x, "L1", dtype=dtype or x.dtype, stages=stages, row_major=layout is ROW_MAJOR)
  if blocked:
    out = replace(out, offset=add.offset)
  return t.emit("PACK", (x,) if add is None else (x, add), (out,), (relu, accumulate), PACK)


class Kernel:
  def __init__(self, fn, cores):
    update_wrapper(self, fn)
    self.fn, self.cores = fn, cores
    self.sig = inspect.signature(fn, eval_str=True)
    self._cache: dict[tuple, KernelProgram] = {}

  def lower(self, *args, grid=None, to="emit", **kw):
    """Compile for the input device or an offline grid, stopping at the requested stage."""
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
    card = None
    for arg in bound.arguments.values():
      if isinstance(arg, Buffer) and arg.mem is not None:
        if card is not None and card is not arg.card:
          raise ValueError("kernel inputs and workers must share a device")
        card = arg.card
    grid, cores = launch_config(grid, self.cores, card)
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
    cache_key = None
    if TT_KERNEL_CACHE:
      scalar_names = {name for name, _, _ in scalar_params}
      static_args = tuple((k, v) for k, v in bound.arguments.items() if not isinstance(v, MemRef) and k not in scalar_names)
      if (static := specialization(self.fn, static_args)) is not None:
        cache_key = (grid, cores, to, bool(VIZ), tuple(x.signature for x in t.inputs), tuple(t.params), static)
        if (hit := self._cache.get(cache_key)) is not None:
          return hit
    token = _current.set(t)
    try:
      result = _tuple(self.fn(*bound.args, **bound.kwargs))
    finally:
      _current.reset(token)
    if t.scope:
      raise ValueError("unclosed loop")
    returned = {x.id: x for x in result if isinstance(x, MemRef)}
    if not result or len(returned) != len(result) or any(returned.get(i) is not x for i, x in t.outputs.items()):
      raise ValueError("return each fresh output once, as a whole buffer")
    if t.unwritten:
      space = t.outputs[next(iter(t.unwritten))].space
      raise ValueError(f"unwritten {space} output")
    # A terminal L1 producer can write directly into the caller's allocation.
    if local := returned.keys() - t.outputs.keys():
      used = {x.id for o in t.ops for x in o.src}
      terminal = {x.id: x for o in t.ops for x in o.dst if not x.scope and x.space == "L1" and x.id not in used}
      if any(terminal.get(i) is not returned[i] for i in local):
        raise ValueError("expected a whole L1 or DRAM output buffer")
    in_slot = {x.id: i for i, x in enumerate(t.inputs)}
    updates = tuple((oi, in_slot[t.updates[o.id]]) for oi, o in enumerate(result) if o.id in t.updates)
    program = KernelProgram(
      self.fn.__name__, grid, cores, tuple(t.inputs), result, tuple(t.ops), params=tuple(t.params), updates=updates
    )
    if TT_KERNEL_CACHE and to == "emit" and not VIZ:
      lowered = cached_emit(program)
    else:
      lowered = program.lower(to, _trace_ms=(time.perf_counter() - t0) * 1000.0 if VIZ else None)
    if cache_key is not None:
      self._cache[cache_key] = lowered
    return lowered

  def compile(self, *args, **kwargs):
    return self.lower(*args, **kwargs).binary

  def explain(self, *args, **kwargs):
    print(self.lower(*args, **kwargs).summary())

  def __call__(self, *args, **kwargs):
    if (hook := _trace_hook.get()) is not None:
      return hook(self, args, kwargs)
    graph = _capture.get()
    if graph is not None:
      return self._enqueue(graph, args, kwargs, False)
    graph = CommandGraph()
    result = self._enqueue(graph, args, kwargs, False)
    graph.compile().run(wait=True)
    return result

  def enqueue(self, graph, /, *args, timed=False, **kwargs):
    """Append a kernel launch to a CommandGraph and return its output buffers."""
    return self._enqueue(graph, args, kwargs, timed)

  def _enqueue(self, graph, args, kwargs, timed):
    bound = self.sig.bind(*args, **kwargs)
    bound.apply_defaults()
    ins = [s for s in bound.arguments.values() if isinstance(s, Buffer)]
    if ins:
      card = ins[0].card
    else:
      card = self.cores.card if isinstance(self.cores, Workers) else get_card()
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
      if isinstance(v, Param):
        scalars.append(replace(v, bounds=(lo, hi)))
      else:
        if not lo <= v <= hi:
          raise ValueError(f"param {name}={v} outside [{lo}, {hi}]")
        scalars.append(v)
    graph.exec(card, p.binary, reads + writes + scalars, reads=reads, writes=writes, timed=timed, _kernel=p)
    return out[0] if len(out) == 1 else out


def kernel(fn=None, *, cores=None):
  """Launch on all input-device workers, a worker count, or a specific device's .all."""
  return (lambda f: Kernel(f, cores)) if fn is None else Kernel(fn, cores)
