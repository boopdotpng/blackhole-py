"""Translate a worker graph to block-scoped IR. Only MemRefs and Ops cross this boundary."""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass, replace
from tinybh.arch import SRCA_MAX_FACES, SRCB_MAX_FACES
from tinybh.dtype import dtypes
from tinybh.runtime.abi import RECT_ALL
from tinybh.runtime.buffer import ROW_MAJOR, TILED
from . import sfpu
from .ir import (
  BRISC, MATH, NCRISC, PACK, UNPACK, Bcast, Gather, Lanes, Matrix, MemRef, Multicast, Op, Reduce, Region, Send, Val,
  Barrier, RemoteRead, Route, Store, has_param, has_state, load_refs, node, opener_of, val,
)


def _coord(x, y): return val(x), val(y)

def _physical(x, y): return ((y + 2) << 6) + x + (x < 7).where(1, 3)

def worker_rank(cid, ids):
  """Dense channel slot for a logical worker in a fixed role."""
  if ids == tuple(range(ids[0], ids[-1] + 1)):
    return (cid - ids[0]).clamp(0, len(ids) - 1)
  rank = val(0)
  for i, k in enumerate(ids[1:], 1): rank = (cid == k).where(i, rank)
  return rank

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
  count: int = 0

  @property
  def size(self):
    return self.bounds[2] * self.bounds[3] if self.bounds else self.count

  def with_root(self, root, noc: int | None = None) -> CoreGroup:
    return CoreGroup(_coord(*root), self.noc if noc is None else noc, self.bounds, self.count)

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
    return Multicast((t.core.x == rx) & (t.core.y == ry), _physical(rx, ry) | niu, route | niu, peers, self.noc, (rx, ry))

def rect(x, y, w, h, *, root=None, noc: int = 0) -> CoreGroup:
  """A custom group: the `w` by `h` rectangle of workers at `(x, y)`. Its root defaults to that corner."""
  return CoreGroup(_coord(*(root if root is not None else (x, y))), noc, tuple(map(val, (x, y, w, h))))

@dataclass(frozen=True)
class Core:
  count: int
  grid: object

  def __getitem__(self, key): return range(self.count)[key]

  def workers(self, ids):
    ids = (ids,) if type(ids) is int else tuple(ids)
    if not ids or any(type(i) is not int or not 0 <= i < self.count for i in ids) or len(set(ids)) != len(ids):
      raise ValueError("a role needs distinct active worker ids")
    return ids

  @property
  def id(self): return node("special", (), "id", 0, self.count - 1)  # noqa: A003
  @property
  def x(self): return node("special", (), "x", 0, (self.count - 1) // self.grid.rows)
  @property
  def y(self): return node("special", (), "y", 0, min(self.grid.rows, self.count) - 1)
  @property
  def all(self): return CoreGroup(_coord(0, 0), 1, (), self.count)  # noqa: A003
  @property
  def row(self) -> CoreGroup:
    full, tail = divmod(self.count, self.grid.rows)
    width = full + (self.y < tail) if tail else full
    return rect(0, self.y, width, 1, root=(0, self.y), noc=0)
  @property
  def col(self) -> CoreGroup:
    full, tail = divmod(self.count, self.grid.rows)
    height = (self.x < full).where(self.grid.rows, tail) if tail else self.grid.rows
    return rect(self.x, 0, 1, height, root=(self.x, 0), noc=1)

class Trace:
  def __init__(self, grid, cores):
    self.grid, self.cores, self.core = grid, cores, Core(cores, grid)
    self.ops, self.scope, self.next_id, self.origin = [], (), 0, ""
    self.inputs, self.outputs, self.scratch_l1 = [], [], {}
    self.written_l1, self.unwritten, self.mutated_inputs = set(), set(), set()
    self.shared, self.published = set(), {}

  def new(self, space, shape, dtype, rows=16, **kw):
    self.next_id += 1
    return MemRef(self.next_id - 1, space, tuple(shape), dtype, rows, scope=kw.pop("scope", self.scope), **kw)

  def like(self, x: MemRef, space: str | None = None, **kw) -> MemRef:
    return self.new(space or x.space, x.tiles, kw.pop("dtype", x.dtype), x.rows, valid=x.valid, block=x.block, **kw)

  def use(self, x, *, write: bool = False):
    if self.scope[:len(x.scope)] != x.scope:
      raise ValueError(f"{x} escapes its region: use a loop carry or scalar where")
    self.scalar(x.offset)
    if x.space in ("L1", "DRAM"):
      if write and x.id in self.published: raise ValueError("published L1 is read-only")
      is_output = any(o.id == x.id for o in self.outputs)
      if is_output and not write: raise ValueError("allocated outputs are write-only")
      if not write and x.id in self.scratch_l1 and x.id not in self.written_l1:
        raise ValueError("unwritten L1 scratch")
      if write and not is_output and x.id not in self.scratch_l1:
        if any(i.id == x.id for i in self.inputs): self.mutated_inputs.add(x.id)
        else: raise ValueError("cannot write to an anonymous read-only buffer")

  def scalar(self, v: Val):
    if v.op == "index" and v.arg not in self.scope: raise ValueError(f"{v} escapes its loop")
    if v.op == "state" and v.arg[0] not in self.scope: raise ValueError(f"{v} escapes its loop")
    if v.op == "result":
      scope = self.ops[v.arg[0]].scope
      if self.scope[:len(scope)] != scope: raise ValueError(f"{v} escapes its region")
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
    for x in src: self.use(x)
    if kind == "PACK": self.written_l1.add(dst[0].id)
    self.ops.append(Op(len(self.ops), kind, tuple(src), tuple(dst), arg, role, self.origin, self.scope))
    return dst[0] if len(dst) == 1 else tuple(dst)

  def begin(self, kind, bound, initial=()):
    bound, i = val(bound), len(self.ops)
    self.scalar(bound)
    if kind == "RANGE" and bound.vmin < 0: raise ValueError("negative trip count")
    r = Region(i, bound, node("index", (), i, 0, max(0, bound.vmax - 1)) if kind == "RANGE" else None)
    inner = self.scope + (i,)
    self.emit(kind, initial, tuple(self.like(x, scope=inner) for x in initial), r)
    self.scope = inner
    return r

  def close(self, r, values=(), *, other=False):
    for x in values: self.use(x)
    if r.test is not None:
      watched = {x.id for x in load_refs(r.test)}
      if any(x.id in watched for o in self.ops[r.opener+1:] for x in o.dst):
        raise ValueError("while condition reads a buffer written by its body. Carry the updated scalar instead")
    self.scope = self.scope[:-1]
    out = () if other else tuple(self.like(x) for x in values)
    self.ops.append(Op(len(self.ops), "ELSE" if other else "END", tuple(values), out, r, None, self.origin, self.scope))
    if other: self.scope += (~r.opener,)
    return out

  def allocate(self, x, shared=False):
    ref = self.like(x)
    if shared: self.shared.add(ref.id)
    if x.space == "DRAM":
      self.outputs.append(ref)
      self.unwritten.add(ref.id)
    else: self.scratch_l1[ref.id] = ref
    return ref

  def returns(self, result):
    in_slot = {x.id: i for i, x in enumerate(self.inputs)}
    returned = {x.id: x for x in result if isinstance(x, MemRef)}
    if len(returned) != len(result) or any(returned.get(x.id) is not x for x in self.outputs):
      raise ValueError("return each fresh output once, as a whole buffer")
    if self.unwritten:
      space = next(o.space for o in self.outputs if o.id in self.unwritten)
      raise ValueError(f"unwritten {space} output")
    used = {x.id for o in self.ops for x in o.src}
    terminal = {x.id: x for o in self.ops if not o.scope for x in o.dst if x.space == "L1" and x.id not in used}
    # `g.l1` declares storage, only a pack defines its contents. A slice never becomes the whole result.
    for k, scratch in self.scratch_l1.items():
      terminal.pop(k, None)
      if k in returned and k not in self.written_l1: raise ValueError("unwritten L1 output")
      if not scratch.scope and k in self.written_l1: terminal[k] = scratch
    allowed = {**terminal, **{x.id: x for x in (*self.outputs, *self.inputs)}}
    if any(allowed.get(x.id) is not x or (x.id in in_slot and x.id not in self.mutated_inputs) for x in result):
      raise ValueError("return each fresh output once (expected a whole L1 or DRAM buffer)")
    outputs = result + tuple(x for x in self.inputs if x.id in self.mutated_inputs and x.id not in returned)
    if not outputs: raise ValueError("return each fresh output once or mutate an input")
    return outputs, tuple((i, in_slot[x.id]) for i, x in enumerate(outputs) if x.id in in_slot)

  def group(self, group):
    """A barrier has exactly one root per disjoint group and equal visits on every participant."""
    def uniform(v): return v.op not in ("special", "load_l1", "state", "result") and all(map(uniform, v.src))
    for k in self.scope:
      r = self.ops[opener_of(k)].arg
      if r.test is not None or not uniform(r.bound): raise ValueError("collective requires uniform control flow")
    group = self.core.all if group is None else group
    if not isinstance(group, CoreGroup): raise TypeError("expected a worker group")
    m = group.with_root(group.root, 1).route(self)
    parts = Counter()
    for x, y, env in _core_envs(self):
      if group.bounds:
        left, top, w, h = (v.evaluate(env) for v in group.bounds)
        if not (left <= x < left + w and top <= y < top + h): raise ValueError("worker outside its collective group")
      parts[m.rect.evaluate(env), m.target.evaluate(env), m.peers.evaluate(env)] += 1
    if any(n != peers + 1 for (_, _, peers), n in parts.items()): raise ValueError("collective groups must partition the active workers")
    return m, group.bounds

  def barrier(self, group):
    m, bounds = self.group(group)
    shared = tuple(self.scratch_l1[i] for i in sorted(self.shared & self.written_l1) if i not in self.published)
    if shared and self.scope: raise ValueError("publish shared L1 outside control flow")
    self.published.update((x.id, bounds) for x in shared)
    self.emit("COPY", shared, (), Barrier(m.leader, m.target, m.rect, m.peers), NCRISC)

  def peer(self, dest, bounds):
    if isinstance(dest, tuple):
      x, y = map(val, dest)
      valid = (x >= 0) & (x < self.grid.cols) & (y >= 0) & (y < self.grid.rows)
      x, y = x.clamp(0, self.grid.cols - 1), y.clamp(0, self.grid.rows - 1)
      if self.cores < self.grid.cols * self.grid.rows: valid &= x * self.grid.rows + y < self.cores
    else:
      cid = val(dest)
      valid = (cid >= 0) & (cid < self.cores)
      cid = cid.clamp(0, self.cores - 1)
      x, y = cid // self.grid.rows, cid % self.grid.rows
    if bounds:
      left, top, w, h = bounds
      valid &= (x >= left) & (x < left + w) & (y >= top) & (y < top + h)
    self.scalar(valid)
    return _physical(x, y), valid

  def move(self, kind, x, *, depth=None, to=None, root=None, noc=None, **kw):
    if depth is not None and (type(depth) is not int or depth < 1): raise ValueError("invalid ring depth")
    if kind in ("send", "gather", "exchange", "multicast") and any(
        r.test is not None or has_state(r.bound) for r in (self.ops[opener_of(k)].arg for k in self.scope)):
      raise ValueError("inter-worker movement needs matching trips on all workers")
    if x.space == "L1":
      if x.row_major or x.pitch != 1: raise TypeError(f"{kind} requires contiguous tiled L1")
      if kind == "send": return self.send(x, to=to, **kw)
      if kind == "gather": return self.gather(x, root=root, **kw)
      if kind == "exchange": return self.emit("COPY", (x,), (self.like(x),), "exchange", NCRISC)
      if kind in ("l1_copy", "remote_read"):
        arg = kind
        if kind == "remote_read":
          if x.id not in self.published: raise ValueError("remote_read needs shared L1 published by a barrier")
          peer, valid = self.peer(kw["peer"], self.published[x.id])
          if not _core_only(valid) or any(not valid.evaluate(env) for _, _, env in _core_envs(self)):
            raise ValueError("remote peer must be inside the published group on every worker")
          arg = RemoteRead(peer)
        if to is None: to = self.like(x, depth=depth if self.scope else 1)
        else:
          if x.signature != to.signature or to.row_major or to.pitch != 1: raise TypeError("l1_copy needs matching contiguous blocks")
          if x.id == to.id and not (x.offset.vmax + x.faces <= to.offset.vmin or to.offset.vmax + to.faces <= x.offset.vmin):
            raise ValueError("l1_copy source and destination may overlap")
          self.use(to, write=True)
          self.written_l1.add(to.id)
        return self.emit("COPY", (x,), (to,), arg, NCRISC if kind == "l1_copy" else BRISC)
      if kind == "route":
        m, bounds = self.group(kw["group"])
        peer, valid = self.peer(kw["to_core"], bounds)
        cap, count = kw["capacity"], kw["counter"]
        out = self.new("L1", (cap, *x.tiles), x.dtype, x.rows, valid=x.valid, block=x.block)
        self.written_l1.add(count.id)
        route = Route(m.leader, m.target, m.rect, m.peers, peer, valid, cap)
        return self.emit("COPY", (x,), (out, count), route, NCRISC)[0]
    if kw: raise TypeError(f"unexpected {kind} arguments: {', '.join(kw)}")
    route, role = "read", BRISC
    if kind == "multicast":
      grp = self.core.all if to is None else to
      if not isinstance(grp, CoreGroup): raise TypeError("expected a worker group")
      route = grp.with_root(root if root is not None else grp.root, noc).route(self)
      role = route.noc
    dst = self.like(x, "L1", depth=depth if self.scope and x.space == "DRAM" else 1)
    return self.emit("COPY", (x,), (dst,), route, role)

  def send(self, x, *, to, source=None, when=None, recv_when=None):
    """NCRISC: point-to-point L1 -> L1 to the worker at `to=(x, y)`. `source` is who each receiver hears from, needed when routing is dynamic."""
    px, py = val(to[0]), val(to[1])
    sp = val(1) if when is None else val(when)
    rp = sp if recv_when is None else val(recv_when)
    fx, fy = (px, py) if source is None else (val(source[0]), val(source[1]))
    if all(_core_only(v) for v in (px, py, fx, fy, sp, rp)):
      sent_map, recv_map = {}, {}
      for cx, cy, env in _core_envs(self):
        if sp.evaluate(env):
          tx, ty = px.evaluate(env), py.evaluate(env)
          _check_coord(self, tx, ty, "send peer")
          if (tx, ty) in sent_map: raise ValueError(f"multiple senders target ({tx}, {ty}); use gather instead")
          sent_map[(tx, ty)] = (cx, cy)
        if rp.evaluate(env):
          sx, sy = fx.evaluate(env), fy.evaluate(env)
          _check_coord(self, sx, sy, "send source")
          recv_map[(cx, cy)] = (sx, sy)
      if sent_map != recv_map: raise ValueError("send `to` and `source` do not match across active workers (pass source=...)")
    elif source is None:
      raise ValueError("pass source=(fx, fy) when send routing is dynamic")
    return self.emit("COPY", (x,), (self.like(x, "L1"),), Send(_physical(px, py), _physical(fx, fy), (px, py), (fx, fy), sp, rp), NCRISC)

  def gather(self, x, *, root, at, count: int, when=None, root_when=None):
    """NCRISC: many workers send their block into slot `at` of a `count`-slot buffer on `root=(x, y)`."""
    if type(count) is not int or count < 1: raise ValueError("gather count must be a positive int")
    rx, ry, at_v = val(root[0]), val(root[1]), val(at)
    pred = val(1) if when is None else val(when)
    base_root = (self.core.x == rx) & (self.core.y == ry)
    rw = None if root_when is None else val(root_when)
    single_root = rx.op == "const" and ry.op == "const"
    if not single_root and any(self.ops[opener_of(k)].kind == "RANGE" and self.ops[opener_of(k)].arg.bound.vmax > 1 for k in self.scope):
      raise ValueError("multi-root gather inside a loop is not yet supported")
    if all(_core_only(v) for v in (rx, ry, at_v, pred) + (() if rw is None else (rw,))):
      targets: dict[tuple[int, int], set[int]] = {}
      for _, _, env in _core_envs(self):
        if pred.evaluate(env):
          tx, ty = rx.evaluate(env), ry.evaluate(env)
          _check_coord(self, tx, ty, "gather root")
          slot = at_v.evaluate(env)
          if not 0 <= slot < count: raise ValueError(f"gather slot {slot} outside [0, {count - 1}]")
          slots = targets.setdefault((tx, ty), set())
          if slot in slots: raise ValueError(f"duplicate gather slot {slot} at root ({tx}, {ty})")
          slots.add(slot)
      for tgt, slots in targets.items():
        if len(slots) != count: raise ValueError(f"gather root {tgt} received {len(slots)} slots, expected {count}")
      def matches(expr: Val) -> bool:
        return {(cx, cy) for cx, cy, env in _core_envs(self) if expr.evaluate(env)} == set(targets)
      if rw is not None:
        is_root = base_root & rw
        if not matches(is_root): raise ValueError("gather root_when does not match active target roots")
      elif matches(base_root): is_root = base_root
      elif matches(base_root & pred): is_root = base_root & pred
      else: raise ValueError("gather roots do not match active senders; pass root_when=...")
    else:
      if at_v.vmin < 0 or at_v.vmax >= count: raise ValueError(f"gather slot {at_v} outside [0, {count - 1}]")
      is_root = base_root if rw is None else (base_root & rw)
    out = self.new("L1", (count, *x.tiles), x.dtype, x.rows, valid=x.valid, block=x.block)
    return self.emit("COPY", (x,), (out,), Gather(_physical(rx, ry), (rx, ry), at_v, count, pred, is_root, single_root), NCRISC)

  def store(self, to, index, value):
    self.use(to, write=True)
    self.written_l1.add(to.id)
    self.emit("COPY", (), (to,), Store(index, value), BRISC)

  def write(self, x, to: MemRef):
    self.use(to, write=True)
    if x.row_major: raise ValueError("cannot write row-major data to tiled DRAM")
    if x.pitch != 1: raise ValueError("expected contiguous DMA source")
    if x.space != "L1" or (x.faces, x.rows, x.dtype) != (to.faces, to.rows, to.dtype): raise TypeError("write shape or dtype mismatch")
    if to.id not in self.mutated_inputs:
      if has_param(to.offset) or any(r.test is not None or has_param(r.bound) for r in (self.ops[opener_of(k)].arg for k in self.scope)):
        raise ValueError("dynamic output write requires an input buffer")
      if not self.scope and self.cores > 1 and to.offset.op == "const": raise ValueError("duplicate output write across workers")
    self.unwritten.discard(to.id)
    self.emit("COPY", (x,), (to,), "write", NCRISC)

  def unpack(self, x, space, T=False):
    if x.row_major: raise TypeError("unpack requires tiled L1")
    if T and (space != "A" or x.rows != 16): raise ValueError("transpose requires full SrcA faces")
    if space in ("A", "B") and x.faces > (SRCA_MAX_FACES if space == "A" else SRCB_MAX_FACES):
      raise ValueError(f"too many faces for Src{space}")
    return self.emit("UNPACK", (x,), (self.like(x, space),), "transpose" if T else "unpack", UNPACK)

  def load(self, x, transpose=False, via_srca=False):
    if not (transpose or via_srca) and x.dtype in (dtypes.f32, dtypes.i32, dtypes.u32): return self.unpack(x, "Dst")
    a = self.unpack(x, "A", transpose)
    v = self.emit("FPU", (a,), (self.like(x, "Dst", dtype=dtypes.f32),), Matrix("widen", None), MATH)
    return self.lane((v,), sfpu.LParam(0) * (2.0 ** (127 - 15))) if x.dtype in (dtypes.f16, dtypes.fp8e4m3) else v

  def lane(self, xs, expr):
    like = max(xs, key=lambda x: x.faces)
    if any((x.faces != 1 and x.tiles != like.tiles) or (x.rows, x.valid) != (like.rows, like.valid) for x in xs):
      raise TypeError("expected matching Dst shapes")
    dtype = expr.dtype if isinstance(expr, sfpu.LaneExpr) else dtypes.f32
    if dtype not in (dtypes.f32, dtypes.i32, dtypes.bool): raise TypeError("expected an FP32, int32 or predicate lane expression")
    return self.emit("SFPU", xs, (self.like(like, dtype=dtype),), Lanes(expr), MATH)

  def pack(self, x, *, dtype, to, add, round, relu, layout, depth):  # noqa: A002
    if type(depth) is not int or depth < 1: raise ValueError("invalid ring depth")
    if layout not in (TILED, ROW_MAJOR): raise TypeError("expected TILED or ROW_MAJOR")
    if layout is ROW_MAJOR and len(x.tiles) > 1 and x.faces != x.tiles[-1]:
      raise ValueError("row-major pack expects a horizontal strip of faces")
    accumulate = None
    if to is not None:
      if to.space != "L1" or to.pitch != 1 or layout != TILED or depth != 1:
        raise TypeError("pack destination must be a contiguous tiled L1 output or scratch buffer")
      self.use(to, write=True)
      if (x.faces, x.rows) != (to.faces, to.rows) or dtype not in (None, to.dtype): raise TypeError("L1 write shape or dtype mismatch")
      if to.nbytes % 64 and any(y.id == to.id and y.nbytes != to.nbytes for y in (*self.outputs, *self.inputs, *self.scratch_l1.values())):
        raise ValueError("pack short L1 rows together in 64-byte blocks")
      dtype = to.dtype
      if add is not None:
        accumulate = val(add)
        self.scalar(accumulate)
        if accumulate.vmin == 1: self.use(to)
        if accumulate.vmin < 0 or accumulate.vmax > 1: raise ValueError("expected an `add` predicate")
        if dtype not in (dtypes.f32, dtypes.bf16, dtypes.f16): raise TypeError("L1 accumulation requires FP32, BF16 or FP16")
    elif add is not None:
      raise ValueError("`add` requires an explicit `to=` L1 destination")
    if dtype is dtypes.bf16 and x.dtype is dtypes.f32 and (add is None if round is None else round): x = self.lane((x,), "round_bf16")
    elif dtype in (dtypes.i32, dtypes.u32) and x.dtype is dtypes.f32: x = self.lane((x,), sfpu.LParam(0).cast(dtypes.i32))
    elif x.dtype in (dtypes.i32, dtypes.u32) and dtype is not None and dtype not in (dtypes.i32, dtypes.u32):
      raise TypeError("cast integer Dst to f32 before packing as float")
    if to is not None: self.unwritten.discard(to.id)
    else: to = self.like(x, "L1", dtype=dtype or x.dtype, depth=depth, row_major=layout is ROW_MAJOR)
    return self.emit("PACK", (x,), (to,), (relu, accumulate), PACK)

  def reduce(self, x, kind, over):
    if x.dtype is not dtypes.f32: raise TypeError("reduction requires FP32 Dst")
    if over is None:
      if x.rows != 1: x = self.reduce(x, kind, "rows")
      out, name = self.new("Dst", (), x.dtype, 1), kind + "_all"
    elif over == "cols": out, name = self.like(x), "row_" + kind
    elif over == "rows" and not x.valid:
      if x.rows == 1: return x
      out, name = self.new("Dst", x.tiles, x.dtype, 1, block=(1, x.shape[-1])), "col_" + kind
    else: raise ValueError("expected over=bh.cols, over=bh.rows or no axis on supported faces")
    return self.emit("SFPU", (x,), (out,), Reduce(name), MATH)

  def broadcast(self, x, out, row, col):
    if x.dtype is not dtypes.f32 or x.valid: raise TypeError("broadcast requires an unpadded FP32 Dst value")
    if row is None and col is None: raise ValueError("bcast needs row=, col= or both")
    if row is not None and (type(row) is not int or not 0 <= row < x.rows): raise IndexError("broadcast row outside face")
    if col is not None and (type(col) is not int or not 0 <= col < 16): raise IndexError("expected a static column in [0, 16)")
    if col and (row is not None or x.rows != 1 or x.faces != 1): raise TypeError("a column other than 0 requires a single unpadded row")
    return self.emit("SFPU", (x,), (self.like(out, "Dst"),), Bcast(row, col), MATH)
