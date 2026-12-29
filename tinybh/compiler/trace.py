"""Translate a worker graph to block-scoped IR. Only MemRefs and Ops cross this boundary."""
from __future__ import annotations
import math, struct
from dataclasses import dataclass, replace
from itertools import count
from typing import Any, TYPE_CHECKING
from tinybh.runtime.abi import DST_F32_FACES, RECT_ALL, SRCA_MAX_FACES, SRCB_MAX_FACES
from tinygrad.dtype import dtypes
from tinybh.runtime.buffer import ROW_MAJOR, TILED
from . import sfpu
from .ir import (
  BRISC, MATH, NCRISC, PACK, UNPACK, Barrier, Bcast, Gather, KernelProgram, Lanes, LoopHint, Matrix, MemRef, Multicast, Op, Pack,
  Push, Reduce, Region, RemoteRead, Route, Scalar, Send, ShardHint, Stack, Store, Val, has_param, load_refs, node, opener_of,
  state as register, val,
)

if TYPE_CHECKING:
  from tinybh.runtime.grid import Grid

def _coord(x, y): return val(x), val(y)
def _physical(x, y): return ((y + 2) << 6) + x + (x < 7).where(1, 3)

def worker_rank(cid, ids):
  """Dense channel slot for a logical worker in a fixed role."""
  if ids == tuple(range(ids[0], ids[-1] + 1)): return (cid - ids[0]).clamp(0, len(ids) - 1)
  rank = val(0)
  for i, k in enumerate(ids[1:], 1): rank = (cid == k).where(i, rank)
  return rank

def _core_only(v: Val) -> bool:
  return v.op in ("const", "special") or (v.op != "load_l1" and bool(v.src) and all(map(_core_only, v.src)))

def _core_envs(t):
  for cid in range(t.cores):
    cx, cy = divmod(cid, t.grid.rows)
    yield cx, cy, {("special", "id"): cid, ("special", "x"): cx, ("special", "y"): cy}

def _check_coord(t, tx: int, ty: int, label: str):
  if not (0 <= tx < t.grid.cols and 0 <= ty < t.grid.rows and tx * t.grid.rows + ty < t.cores):
    raise ValueError(f"{label} ({tx}, {ty}) outside active grid")

def _check_depth(depth):
  if type(depth) is not int or depth < 1: raise ValueError("invalid ring depth")

@dataclass(frozen=True)
class CoreGroup:
  """The workers one multicast or barrier reaches: all of them, or a rectangle with a root."""
  root: tuple[Val, Val]
  noc: int
  bounds: tuple
  count: int = 0
  @property
  def size(self) -> Val | int:
    """Number of workers in this group."""
    return self.bounds[2] * self.bounds[3] if self.bounds else self.count
  def with_root(self, root: tuple[Val | int, Val | int], noc: int | None = None) -> CoreGroup:
    """Return a copy of this group with a new multicast root `(x, y)` (and optional `noc` 0 or 1)."""
    return CoreGroup(_coord(*root), self.noc if noc is None else noc, self.bounds, self.count)

  def route(self, t: Trace) -> Multicast:
    if type(self.noc) is not int or self.noc not in (0, 1): raise ValueError("expected NoC 0 or 1")
    rx, ry = self.root
    if not all(map(_core_only, (*self.root, *self.bounds))): raise ValueError("multicast topology must be fixed per worker")
    if self.bounds:
      x, y, w, h = self.bounds
      if w.vmin < 1 or h.vmin < 1 or x.vmin < 0 or y.vmin < 0: raise ValueError("invalid multicast rectangle")
      for _, _, env in _core_envs(t):
        left, top, width, height, cx, cy = (v.evaluate(env) for v in (*self.bounds, rx, ry))
        if not (left <= cx < left + width and top <= cy < top + height): raise ValueError("multicast root outside rectangle")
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
  """Per-worker coordinate and topology handle (`g.core`) inside a kernel `Graph`."""
  count: int
  grid: Grid
  def __getitem__(self, key):
    """Slice active worker IDs (e.g. `g.core[1:4]`) for `g.role(...)` or `g.channel(...)`."""
    return range(self.count)[key]
  def workers(self, ids) -> tuple[int, ...]:
    """Validate and normalize an int or iterable of distinct active worker IDs."""
    ids = (ids,) if type(ids) is int else tuple(ids)
    if not ids or any(type(i) is not int or not 0 <= i < self.count for i in ids) or len(set(ids)) != len(ids):
      raise ValueError("a role needs distinct active worker ids")
    return ids
  @property
  def id(self) -> Val:  # noqa: A003
    """Logical worker index `x * grid.rows + y` in `[0, cores)`."""
    return node("special", (), "id", 0, self.count - 1)
  @property
  def x(self) -> Val:
    """Logical column coordinate of this worker in `[0, grid.cols)`."""
    return node("special", (), "x", 0, (self.count - 1) // self.grid.rows)
  @property
  def y(self) -> Val:
    """Logical row coordinate of this worker in `[0, grid.rows)`."""
    return node("special", (), "y", 0, min(self.grid.rows, self.count) - 1)
  @property
  def all(self) -> CoreGroup:  # noqa: A003
    """Multicast/barrier group containing all active workers (root `(0, 0)`, NoC 1)."""
    return CoreGroup(_coord(0, 0), 1, (), self.count)
  @property
  def row(self) -> CoreGroup:
    """Multicast/barrier group for this worker's horizontal row (root `(0, y)`, NoC 0)."""
    full, tail = divmod(self.count, self.grid.rows)
    return rect(0, self.y, full + (self.y < tail) if tail else full, 1)
  @property
  def col(self) -> CoreGroup:
    """Multicast/barrier group for this worker's vertical column (root `(x, 0)`, NoC 1)."""
    full, tail = divmod(self.count, self.grid.rows)
    return rect(self.x, 0, 1, (self.x < full).where(self.grid.rows, tail) if tail else self.grid.rows, noc=1)

class Trace:
  def __init__(self, grid, cores):
    self.grid, self.cores, self.core = grid, cores, Core(cores, grid)
    self.ops, self.scope, self.next_id, self.origin = [], (), 0, ""
    self.inputs, self.outputs, self.scratch_l1 = [], [], {}
    self.written_l1, self.unwritten, self.mutated_inputs = set(), set(), set()
    self.shared, self.published = set(), {}

  def _regions(self): return (self.ops[opener_of(k)].arg for k in self.scope)

  def new(self, space, shape, dtype, rows=16, **kw):
    self.next_id += 1
    return MemRef(self.next_id - 1, space, tuple(shape), dtype, rows, scope=kw.pop("scope", self.scope), **kw)

  def like(self, x: MemRef, space: str | None = None, **kw) -> MemRef:
    return self.new(space or x.space, x.tiles, kw.pop("dtype", x.dtype), x.rows, valid=x.valid, block=x.block, **kw)

  def use(self, x, *, write: bool = False):
    if self.scope[:len(x.scope)] != x.scope: raise ValueError(f"{x} escapes its region: use a loop carry or scalar where")
    self.scalar(x.offset)
    if x.space not in ("L1", "DRAM"): return
    if write and x.id in self.published: raise ValueError("published L1 is read-only")
    is_output = any(o.id == x.id for o in self.outputs)
    if is_output and not write: raise ValueError("allocated outputs are write-only")
    if not write and x.id in self.scratch_l1 and x.id not in self.written_l1: raise ValueError("unwritten L1 scratch")
    if write and not is_output and x.id not in self.scratch_l1:
      if any(i.id == x.id for i in self.inputs): self.mutated_inputs.add(x.id)
      else: raise ValueError("cannot write to an anonymous read-only buffer")

  def scalar(self, v: Val):
    if (v.op == "index" and v.arg not in self.scope) or (v.op == "state" and v.arg[0] not in self.scope): raise ValueError(f"{v} escapes its loop")
    if v.op == "result" and self.scope[:len(s := self.ops[v.arg[0]].scope)] != s: raise ValueError(f"{v} escapes its region")
    for s in v.src: self.scalar(s)

  def pin(self, x: MemRef):
    """Keep the lane op that made `x` out of the pass that reads it."""
    self.use(x)
    for i in range(len(self.ops) - 1, -1, -1):
      if any(y.id == x.id for y in self.ops[i].dst):
        if isinstance(self.ops[i].arg, Lanes): self.ops[i] = replace(self.ops[i], arg=replace(self.ops[i].arg, pinned=True))
        return

  def emit(self, kind: str, src=(), dst=(), arg=None, role: int | None = None) -> Any:
    for x in src: self.use(x)
    if kind in ("PACK", "DMA", "COMM", "SCALAR"): self.written_l1.update(x.id for x in dst if x.space == "L1")
    self.ops.append(Op(len(self.ops), kind, tuple(src), tuple(dst), arg, role, self.origin, self.scope))
    return dst[0] if len(dst) == 1 else tuple(dst)

  def begin(self, kind, bound, initial=()):
    bound, i = val(bound), len(self.ops)
    self.scalar(bound)
    if kind == "RANGE" and bound.vmin < 0: raise ValueError("negative trip count")
    r, inner = Region(i, bound, node("index", (), i, 0, max(0, bound.vmax - 1)) if kind == "RANGE" else None), self.scope + (i,)
    self.emit(kind, initial, tuple(self.like(x, scope=inner) for x in initial), r)
    self.scope = inner
    return r

  def close(self, r, values=(), *, other=False) -> tuple[MemRef, ...]:
    for x in values: self.use(x)
    if r.test is not None and {x.id for x in load_refs(r.test)} & {x.id for o in self.ops[r.opener + 1:] for x in o.dst}:
      raise ValueError("while condition reads a buffer written by its body. Carry the updated scalar instead")
    self.scope = self.scope[:-1]
    out = () if other else tuple(self.like(x) for x in values)
    self.ops.append(Op(len(self.ops), "ELSE" if other else "END", tuple(values), out, r, None, self.origin, self.scope))
    if other: self.scope += (~r.opener,)
    return out

  def allocate(self, x, shared=False):
    ref = self.like(x, row_major=x.row_major)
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
    if self.unwritten: raise ValueError("unwritten DRAM output")
    used = {x.id for o in self.ops for x in o.src}
    terminal = {x.id: x for o in self.ops if not o.scope for x in o.dst if x.space == "L1" and x.id not in used and x.id not in self.scratch_l1}
    # `g.l1` declares storage, only a pack defines its contents. A slice never becomes the whole result.
    for k, scratch in self.scratch_l1.items():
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
    group = self.core.all if group is None else group
    if not isinstance(group, CoreGroup): raise TypeError("expected a worker group")
    return group.with_root(group.root, 1).route(self), group.bounds

  def barrier(self, group):
    m, bounds = self.group(group)
    shared = tuple(self.scratch_l1[i] for i in sorted(self.shared & self.written_l1) if i not in self.published)
    if shared and self.scope: raise ValueError("publish shared L1 outside control flow")
    self.published.update((x.id, bounds) for x in shared)
    self.emit("COMM", shared, (), Barrier(m.leader, m.target, m.rect, m.peers), NCRISC)

  def peer(self, dest, bounds):
    if isinstance(dest, tuple):
      x, y = _coord(*dest)
      valid = (x >= 0) & (x < self.grid.cols) & (y >= 0) & (y < self.grid.rows)
      x, y = x.clamp(0, self.grid.cols - 1), y.clamp(0, self.grid.rows - 1)
      if self.cores < self.grid.cols * self.grid.rows: valid &= x * self.grid.rows + y < self.cores
    else:
      cid = val(dest)
      valid, cid = (cid >= 0) & (cid < self.cores), cid.clamp(0, self.cores - 1)
      x, y = cid // self.grid.rows, cid % self.grid.rows
    if bounds:
      left, top, w, h = bounds
      valid &= (x >= left) & (x < left + w) & (y >= top) & (y < top + h)
    self.scalar(valid)
    return _physical(x, y), (x, y), valid

  def move(self, kind, x, *, depth=None, to=None, root=None, noc=None, **kw):
    if depth is not None: _check_depth(depth)
    if x.space == "L1":
      if x.pitch != 1: raise TypeError(f"{kind} requires contiguous L1")
      match kind:
        case "send": return self.send(x, to=to, **kw)
        case "gather": return self.gather(x, root=root, **kw)
        case "exchange": return self.emit("COMM", (x,), (self.like(x, row_major=x.row_major),), "exchange", NCRISC)
        case "l1_copy" | "remote_read":
          arg = kind
          if kind == "remote_read":
            if x.id not in self.published: raise ValueError("remote_read needs shared L1 published by a barrier")
            peer, peer_xy, valid = self.peer(kw["peer"], self.published[x.id])
            if not _core_only(valid) or any(not valid.evaluate(env) for _, _, env in _core_envs(self)):
              raise ValueError("remote peer must be inside the published group on every worker")
            arg = RemoteRead(peer, peer_xy)
          if to is None: to = self.like(x, depth=depth if self.scope else 1, row_major=x.row_major)
          else:
            if x.signature != to.signature or x.row_major != to.row_major or to.pitch != 1: raise TypeError("l1_copy needs matching contiguous blocks")
            if x.id == to.id and not (x.offset.vmax + x.faces <= to.offset.vmin or to.offset.vmax + to.faces <= x.offset.vmin):
              raise ValueError("l1_copy source and destination may overlap")
            self.use(to, write=True)
          return self.emit("DMA" if kind == "l1_copy" else "COMM", (x,), (to,), arg, NCRISC if kind == "l1_copy" else BRISC)
        case "route":
          m, bounds = self.group(kw["group"])
          peer, peer_xy, valid = self.peer(kw["to_core"], bounds)
          cap, out = kw["capacity"], self.new("L1", (kw["capacity"], *x.tiles), x.dtype, x.rows, valid=x.valid, block=x.block, row_major=x.row_major)
          return self.emit("COMM", (x,), (out, kw["counter"]), Route(m.leader, m.target, m.rect, m.peers, peer, valid, cap, peer_xy), NCRISC)[0]
    if kw: raise TypeError(f"unexpected {kind} arguments: {', '.join(kw)}")
    route, role = "read", BRISC
    if kind == "multicast":
      if not isinstance(grp := self.core.all if to is None else to, CoreGroup): raise TypeError("expected a worker group")
      grp = grp.with_root(grp.root if root is None else root, noc)
      route = grp.route(self)
      role = route.noc
    return self.emit("DMA" if x.space == "DRAM" else "COMM", (x,), (self.like(x, "L1", depth=depth if self.scope and x.space == "DRAM" else 1, row_major=x.row_major),), route, role)

  def send(self, x, *, to, source=None, when=None, recv_when=None):
    """NCRISC: point-to-point L1 -> L1 to the worker at `to=(x, y)`. `source` is who each receiver hears from, needed when routing is dynamic."""
    (px, py), sp = _coord(*to), val(1 if when is None else when)
    rp, (fx, fy) = sp if recv_when is None else val(recv_when), (px, py) if source is None else _coord(*source)
    if source is None and not all(map(_core_only, (px, py, fx, fy, sp, rp))):
      raise ValueError("pass source=(fx, fy) when send routing is dynamic")
    return self.emit("COMM", (x,), (self.like(x, "L1", row_major=x.row_major),), Send(_physical(px, py), _physical(fx, fy), (px, py), (fx, fy), sp, rp), NCRISC)

  def gather(self, x, *, root, at, count: int, when=None, root_when=None):
    """NCRISC: many workers send their block into slot `at` of a `count`-slot buffer on `root=(x, y)`."""
    if type(count) is not int or count < 1: raise ValueError("gather count must be a positive int")
    (rx, ry), at_v, pred = _coord(*root), val(at), val(1 if when is None else when)
    base_root, rw = (self.core.x == rx) & (self.core.y == ry), None if root_when is None else val(root_when)
    single_root = rx.op == "const" and ry.op == "const"
    if rw is not None: is_root = base_root & rw
    elif all(map(_core_only, (rx, ry, pred))):
      targets = {(rx.evaluate(env), ry.evaluate(env)) for _, _, env in _core_envs(self) if pred.evaluate(env)}
      is_root = base_root if {(cx, cy) for cx, cy, env in _core_envs(self) if base_root.evaluate(env)} == targets else (base_root & pred)
    else: is_root = base_root
    out = self.new("L1", (count, *x.tiles), x.dtype, x.rows, valid=x.valid, block=x.block, row_major=x.row_major)
    return self.emit("COMM", (x,), (out,), Gather(_physical(rx, ry), (rx, ry), at_v, count, pred, is_root, single_root), NCRISC)

  def store(self, to, index, value):
    self.use(to, write=True)
    self.emit("SCALAR", (), (to,), Store(index, value), BRISC)

  def write(self, x, to: MemRef):
    self.use(to, write=True)
    if x.row_major != to.row_major or x.pitch != 1:
      raise ValueError("cannot mix row-major and tiled DRAM writes" if x.row_major != to.row_major else "expected contiguous DMA source")
    if x.space != "L1" or (x.faces, x.rows, x.dtype) != (to.faces, to.rows, to.dtype): raise TypeError("write shape or dtype mismatch")
    if to.id not in self.mutated_inputs:
      if has_param(to.offset) or any(r.test is not None or has_param(r.bound) for r in self._regions()):
        raise ValueError("dynamic output write requires an input buffer")
      if not self.scope and self.cores > 1 and to.offset.op == "const": raise ValueError("duplicate output write across workers")
    self.unwritten.discard(to.id)
    self.emit("DMA", (x,), (to,), "write", NCRISC)

  def unpack(self, x, space, T=False):
    if x.row_major and x.pitch != 1: raise ValueError("row-major unpack requires contiguous L1")
    if x.row_major and x.dtype in dtypes.bfps: raise TypeError("BFP requires tiled L1")
    if T and (space != "A" or x.rows != 16): raise ValueError("transpose requires full SrcA faces")
    if space in ("A", "B") and x.faces > (SRCA_MAX_FACES if space == "A" else SRCB_MAX_FACES): raise ValueError(f"too many faces for Src{space}")
    return self.emit("UNPACK", (x,), (self.like(x, space),), "transpose" if T else "unpack", UNPACK)

  def to_src(self, x, space):
    if x.space != "Dst" or x.dtype is not dtypes.f32: raise TypeError("MOVD2A/MOVD2B requires FP32 Dst")
    if x.faces > (SRCA_MAX_FACES if space == "A" else SRCB_MAX_FACES): raise ValueError(f"too many faces for Src{space}")
    empty = self.emit("UNPACK", (), (self.new(space, x.tiles, dtypes.tf32, x.rows, block=x.block),), "empty", UNPACK)
    return self.emit("FPU", (x, empty), (self.like(empty),), Matrix("movd2b" if space == "B" else "movd2a"), MATH)

  def ones_srcb(self, ref_dtype):
    dt = dtypes.f16 if ref_dtype in (dtypes.f16, dtypes.fp8e4m3) else dtypes.bf16
    return self.emit("UNPACK", (), (self.new("B", (1,), dt, 16),), "ones", UNPACK)

  def load(self, x, transpose=False, via_srca=False, via_srcb=False):
    if not (transpose or via_srca or via_srcb) and x.dtype in (dtypes.f32, dtypes.i32, dtypes.u32): return self.unpack(x, "Dst")
    if via_srcb:
      if transpose: raise ValueError("SrcB cannot transpose on unpack")
      v = self.emit("FPU", (self.unpack(x, "B"),), (self.like(x, "Dst", dtype=dtypes.f32),), Matrix("widen_b"), MATH)
    else:
      v = self.emit("FPU", (self.unpack(x, "A", transpose),), (self.like(x, "Dst", dtype=dtypes.f32),), Matrix("widen"), MATH)
    return self.lane((v,), sfpu.LParam(0) * (2.0 ** (127 - 15))) if x.dtype in (dtypes.f16, dtypes.fp8e4m3) else v

  def bcast_fpu(self, x, out, *, row, col):
    if row is None and col is None: raise ValueError("bcast needs row=, col= or both")
    if row is not None and (type(row) is not int or not 0 <= row < x.rows): raise IndexError("broadcast row outside face")
    if col not in (None, 0): raise ValueError("MOVB2D only broadcasts col=0")
    bcast = (2 if row is not None else 0) | (1 if col == 0 else 0)
    v = self.emit("FPU", (self.unpack(x, "B"),), (self.like(out, "Dst", dtype=dtypes.f32),), Matrix("widen_b", None, bcast, row or 0), MATH)
    return self.lane((v,), sfpu.LParam(0) * (2.0 ** (127 - 15))) if x.dtype in (dtypes.f16, dtypes.fp8e4m3) else v

  def reduce_fpu(self, x, kind):
    out = self.new("Dst", x.tiles, dtypes.f32, 1, block=(1, x.shape[-1]))
    acc = self.emit("SFPU", dst=(self.like(out),), arg=Lanes("zero"), role=MATH)
    b = self.ones_srcb(x.dtype)
    a = self.unpack(x, "A")
    mk = "gmpool" if kind == "max" else "sum_rows"
    return self.emit("FPU", (acc, b, a), (out,), Matrix(mk), MATH)

  def lane(self, xs, expr):
    like = max(xs, key=lambda x: x.faces)
    if any((x.faces != 1 and x.tiles != like.tiles) or (x.rows, x.valid) != (like.rows, like.valid) for x in xs):
      raise TypeError("expected matching Dst shapes")
    dtype = expr.dtype if isinstance(expr, sfpu.LaneExpr) else dtypes.f32
    if dtype not in (dtypes.f32, dtypes.i32, dtypes.bool): raise TypeError("expected an FP32, int32 or predicate lane expression")
    return self.emit("SFPU", xs, (self.like(like, dtype=dtype),), Lanes(expr), MATH)

  def pack(self, x, *, dtype, to, add, round, relu, mask=None, fill=0, layout=None, depth=None):  # noqa: A002
    if depth is not None: _check_depth(depth)
    if type(relu) is not bool:
      if not isinstance(relu, (int, float)) or not math.isfinite(relu) or relu <= 0:
        raise ValueError("pack relu must be a bool or positive finite float threshold")
      bits = struct.unpack("<I", struct.pack("<f", float(relu)))[0]
      bf16_u16 = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
      relu = struct.unpack("<f", struct.pack("<I", bf16_u16 << 16))[0]
      if not math.isfinite(relu) or relu <= 0: raise ValueError("pack relu threshold overflows BF16")
    if type(fill) not in (int, float) or (fill != 0 and fill != float("-inf")):
      raise ValueError("pack edge mask fill must be 0 or -inf")
    fill = float(fill)
    if mask is not None:
      if not (isinstance(mask, tuple) and len(mask) == 2 and all(type(v) is int for v in mask)):
        raise TypeError("pack mask must be a (rows, cols) tuple of ints")
      nr, nc = x.face_grid[-2:]
      h, w = nr * x.rows, nc * 16
      if not (0 <= mask[0] <= h and 0 <= mask[1] <= w):
        raise ValueError(f"pack mask {mask} outside matrix extent {(h, w)}")
      if fill != 0.0 and relu: raise ValueError("cannot combine pack relu with fill=-inf")
      if x.valid is not None and (mask[0] > x.valid[0] or mask[1] > x.valid[1]):
        raise ValueError(f"pack mask {mask} exceeds valid region {x.valid}")
    elif fill != 0.0: raise ValueError("pack fill requires mask=(rows, cols)")
    layout = (ROW_MAJOR if to is not None and to.row_major else TILED) if layout is None else layout
    if layout not in (TILED, ROW_MAJOR): raise TypeError("expected TILED or ROW_MAJOR")
    accumulate = None
    if to is not None:
      if to.space != "L1" or to.pitch != 1 or to.row_major != (layout is ROW_MAJOR) or depth not in (None, 1):
        raise TypeError("pack destination must be a contiguous L1 output or scratch buffer with matching layout")
      self.use(to, write=True)
      if (x.faces, x.rows) != (to.faces, to.rows) or dtype not in (None, to.dtype): raise TypeError("L1 write shape or dtype mismatch")
      if to.nbytes % 64 and any(y.id == to.id and y.nbytes != to.nbytes for y in (*self.outputs, *self.inputs, *self.scratch_l1.values())):
        raise ValueError("pack short L1 rows together in 64-byte blocks")
      dtype = to.dtype
      if add is not None:
        self.scalar(accumulate := val(add))
        if accumulate.vmin == 1: self.use(to)
        if accumulate.vmin < 0 or accumulate.vmax > 1: raise ValueError("expected an `add` predicate")
        if dtype not in (dtypes.f32, dtypes.bf16, dtypes.f16): raise TypeError("L1 accumulation requires FP32, BF16 or FP16")
    elif add is not None: raise ValueError("`add` requires an explicit `to=` L1 destination")
    if dtype is dtypes.bf16 and x.dtype is dtypes.f32 and (add is None if round is None else round): x = self.lane((x,), "round_bf16")
    elif dtype in (dtypes.i32, dtypes.u32) and x.dtype is dtypes.f32: x = self.lane((x,), sfpu.LParam(0).cast(dtypes.i32))
    elif x.dtype in (dtypes.i32, dtypes.u32) and dtype not in (None, dtypes.i32, dtypes.u32):
      raise TypeError("cast integer Dst to f32 before packing as float")
    if to is None:
      rm_block = (x.rows, 16 * x.faces) if layout is ROW_MAJOR and len(x.tiles) == 1 and (x.block is None or x.block == (x.rows, 16)) else x.block
      to = self.new("L1", x.tiles, dtype or x.dtype, x.rows, valid=None if mask is not None else x.valid,
                    block=rm_block, depth=depth if self.scope else 1, row_major=layout is ROW_MAJOR)
    return self.emit("PACK", (x,), (to,), Pack(relu, accumulate, mask, fill), PACK)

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


# **** Lowering AuthoredProgram (dsl.py) -> KernelProgram (stage='trace') ****

def _effects(body):
  from .dsl import Branch, Loop
  for e in body:
    if isinstance(e, Branch): yield from _effects((*e.taken, *(e.other or ())))
    elif isinstance(e, Loop):
      yield e
      yield from _effects(e.body)
    else: yield e


def _l1_ids(x):
  from .dsl import L1, Value
  if isinstance(x, L1): yield from (x.id, *_l1_ids(x.offset))
  elif isinstance(x, Val): yield from (r.id for r in load_refs(x) if isinstance(r, Value))
  elif isinstance(x, (tuple, list)):
    for y in x: yield from _l1_ids(y)


class _Lower:
  def __init__(self, ap):
    from .dsl import Expr, Math, MathOps, _dtype
    self.ap, self.t = ap, Trace(ap.grid, ap.cores)
    self.values, self.indices, self.loads, self.held = {}, {}, {}, {}
    self.invariant_loads, self.views, self.notes, self.hints = {}, {}, [], []
    self.nodes, self.scopes = dict(ap.nodes), ap.scopes
    self.liveness()
    # acc + a @ b accumulates the product into acc on the FPU, where nothing else reads a @ b.
    for n in list(self.users):
      e = self.nodes.get(n)
      if e is None or e.op != "lane" or not (isinstance(ex := e.opts["expr"], sfpu.LBinary) and ex.op == "add") or len(e.src) != 2: continue
      for m, acc in (e.src, e.src[::-1]):
        product = self.nodes.get(m.id) if isinstance(m, Math) else None
        if product is None or product.op not in ("mma", "elwmul") or len(product.src) != 2 or m is not product.dst: continue
        if self.users[m.id] != {n}: continue
        if not isinstance(acc, MathOps) or (acc.faces, acc.rows, _dtype(acc)) != (m.faces, m.rows, dtypes.f32): continue
        self.nodes[n] = Expr(product.op, (acc, *product.src), e.dst, product.opts, e.origin, e.seq)
        break
    self.liveness()

  def liveness(self):
    roots = self.roots(*self.ap.body)
    self.users, live, stack = {}, set(), list(roots)
    while stack:
      if (n := stack.pop()) not in live:
        live.add(n)
        stack.extend(self.deps(n))
    for n in live:
      for d in self.deps(n): self.users.setdefault(d, set()).add(n)
    for r in roots: self.users.setdefault(r, set()).add(None)

  def deps(self, n):
    from .dsl import Math
    return [x.id for x in self.nodes[n].src if isinstance(x, Math) and x.id in self.nodes]

  def roots(self, *es):
    from .dsl import Loop, Math, Value
    out = []
    for e in _effects(es):
      xs = e.initial if isinstance(e, Loop) else (*e.src, *(v for v in e.opts.values() if isinstance(v, Value)))
      out.extend(x.id for x in xs if isinstance(x, Math) and x.id in self.nodes)
    return out

  def writes(self, *es):
    from .dsl import Expr, L1
    out = {}
    for e in _effects(es):
      if isinstance(e, Expr) and isinstance(to := e.opts.get("to"), L1): out[to.id] = min(e.seq, out.get(to.id, e.seq))
    return out

  def reads(self, n): return set(_l1_ids(self.nodes[n].src))
  def inputs(self, n): return self.deps(n)

  def pending(self, roots, scope):
    out, seen, stack = set(), set(), list(roots)
    while stack:
      n = stack.pop()
      if n in seen or n in self.values: continue
      seen.add(n)
      if self.scopes[n] == scope: out.add(n)
      stack.extend(self.deps(n))
    return out

  def available(self, n, writes):
    from .dsl import Value
    if any(b in writes and writes[b] < self.nodes[n].seq for b in self.reads(n)): return False
    def defined(x):
      if isinstance(x, Val): return all(defined(r) for r in load_refs(x))
      if isinstance(x, (tuple, list)): return all(map(defined, x))
      return not isinstance(x, Value) or x.id in self.values or x.id in self.nodes
    return defined(self.nodes[n].src)

  def operands(self, ns):
    from .dsl import L1, Value
    out = {}
    for n in ns:
      if self.nodes[n].op != "lane": continue
      for x in self.nodes[n].src:
        if isinstance(x, L1): out[_Lower.key(x, x.transpose)] = x.faces
        elif isinstance(x, Value) and not (x.id in ns and self.nodes[x.id].op == "lane"):
          out[x.id] = (self.nodes[x.id].dst if x.id in self.nodes else x).faces
    return out

  def companions(self, group, rest, scope):
    writes, wanted, extra = self.writes(*rest), self.pending(self.roots(*rest[1:]), scope) - group, set()
    kept = {r: self.nodes[r].dst.faces for r in self.roots(rest[0]) if r in group}
    def lane(n): return self.nodes[n].op == "lane"
    while True:
      start = len(extra)
      for n in sorted(wanted - extra):
        if not lane(n): continue
        need = self.pending([n], scope) - group - extra
        if not (all(lane(m) and self.available(m, writes) for m in need)
                and any(d in group or d in extra for m in need for d in self.deps(m) if lane(d))): continue
        before, after = self.operands(group | extra), self.operands(group | extra | need)
        outs = sum(kept.values()) + sum(self.nodes[m].dst.faces for m in (extra | need) if m in wanted)
        if not (after.keys() - before.keys() and sum(after.values()) + outs > DST_F32_FACES): extra |= need
      if len(extra) == start: return extra

  def arms(self, s, group):
    from .dsl import Math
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
    from .dsl import L1
    group, arms = set(group), {}
    for n in sorted(group, reverse=True):
      if n in group and self.nodes[n].op == "select": arms[n] = self.arms(n, group)
    def ready(n):
      inside = set().union(*arms[n]) if n in arms else set()
      return all(d in self.values or d in inside for m in (n, *inside) for d in self.inputs(m))
    def unpacks(n): return any(isinstance(x, L1) for x in self.nodes[n].src)
    def lanes(made):
      out = set()
      while add := {n for n in group - out if self.nodes[n].op == "lane"
                    and all(d in self.values or d in made or d in out for d in self.deps(n))}:
        out |= add
      return out
    while group:
      while early := sorted(sorted(n for n in group if self.nodes[n].op != "lane" and ready(n)), key=unpacks):
        for i, n in enumerate(early):
          if unpacks(n) and not (i and unpacks(early[i - 1])):
            self.need(tuple(x for m in (*early[i:], *lanes(set(early))) for x in self.nodes[m].src))
          group.discard(n)
          self.need(self.nodes[n].src, everything=self.nodes[n].op in ("fold", "select"))
          self.node(n, self.nodes[early[i + 1]] if i + 1 < len(early) else None, arms.get(n))
      if not group: return
      if not (run := lanes(set())): raise ValueError("pure math depends on a value no effect provides")
      group.difference_update(run)
      self.prepare_lanes(sorted(run))
      for n in sorted(run): self.node(n)

  def prepare_lanes(self, lanes):
    from .dsl import L1
    for n in lanes: self.need(self.nodes[n].src)
    ops, base = self.t.ops, len(self.t.ops)
    self.t.origin = self.nodes[lanes[0]].origin
    for n in lanes:
      for x in self.nodes[n].src:
        if isinstance(x, L1): self.math(x)
    ops[base:] = [replace(o, id=i) for i, o in enumerate(sorted(ops[base:], key=lambda o: o.kind == "SFPU"), base)]

  def node(self, n, following=None, arms=None):
    e = self.nodes[n]
    if e.op not in ("mma", "elwmul"): self.held.clear()
    self.t.origin = e.origin
    self.values[n] = self.select(e, arms) if e.op == "select" else self.expr(e, following)

  def scalar(self, v: Any) -> Any:
    from .dsl import Value
    if isinstance(v, tuple): return tuple(map(self.scalar, v))
    if isinstance(v, CoreGroup): return replace(v, root=self.scalar(v.root), bounds=self.scalar(v.bounds))
    if not isinstance(v, Val): return v
    if v.op in ("iter", "axis", "state", "result"):
      k = v.arg[0] if v.op == "axis" else v.arg
      if k not in self.indices: raise ValueError("index escapes its loop or lazy reduction")
      self.t.scalar(self.indices[k])
      return self.indices[k]
    if v.op == "load_l1" and isinstance(v.arg, Value):
      x, idx = self.value(v.arg), self.scalar(v.src[0])
      self.t.use(x)
      return node(v.op, (idx,), x, v.vmin, v.vmax)
    return node(v.op, tuple(map(self.scalar, v.src)), v.arg, v.vmin, v.vmax)

  def value(self, x):
    from .dsl import Value
    if not isinstance(x, Value): return self.scalar(x)
    if x.id not in self.values: raise ValueError("value escapes its region or has an unbound lazy axis")
    ref = self.values[x.id]
    if x.tiles == ref.tiles and x.shape == ref.shape and x.rows == ref.rows and x.offset is val(0) and x.pitch == 1 and not x.row_pitch:
      return ref
    offset = ref.offset + self.scalar(x.offset)
    key = ref.id, id(offset), x.signature, x.pitch, x.row_pitch
    if key not in self.views:
      self.views[key] = replace(ref, tiles=x.tiles, rows=x.rows, block=x.block, offset=offset, pitch=x.pitch, row_pitch=x.row_pitch)
    return self.views[key]

  @staticmethod
  def key(x, transpose): return x.id, id(x.offset), x.pitch, x.signature, transpose

  def math(self, x):
    from .dsl import L1
    v = self.value(x)
    if not isinstance(x, L1): return v
    key = self.key(v, x.transpose)
    if key in self.invariant_loads: return self.invariant_loads[key]
    if key not in self.loads: self.loads[key] = self.t.load(v, x.transpose)
    return self.loads[key]

  def zero(self, x, dtype=None):
    out = self.t.like(x, "Dst", dtype=dtype or x.dtype)
    return self.t.emit("SFPU", dst=(out,), arg=Lanes("zero"), role=MATH)

  def mma(self, e, acc=None, following=None):
    from .dsl import Expr
    b_src, a_src = e.src[-2:]
    b_dst, a_dst, bcast = e.opts.get("b_dst", False), e.opts.get("a_dst", False), e.opts.get("bcast", 0)
    left, right = self.math(b_src) if b_dst else self.value(b_src), self.math(a_src) if a_dst else self.value(a_src)
    if acc is None: acc = self.math(e.src[0]) if len(e.src) == 3 else self.zero(e.dst)
    if e.op == "mma":
      if left.shape[-1] != 16 or right.shape[-2] != 16: raise ValueError("matmul contracts groups of 16 elements")
      if acc.faces != left.faces * right.faces or acc.rows != left.rows: raise ValueError("matmul shape mismatch")
    elif bcast == 0 and not (acc.tiles == left.tiles == right.tiles): raise ValueError("elwmul expects matching full faces")
    elif bcast and (acc.tiles != right.tiles or left.faces not in (1, right.faces)): raise ValueError("elwmul broadcast shape mismatch")
    operands = (("B", left, False, b_dst), ("A", right, e.opts["T"], a_dst))
    if not (a_dst or b_dst) and isinstance(following, Expr) and following.op in ("mma", "elwmul"):
      if self.key(e.src[-1], e.opts["T"]) == self.key(following.src[-1], following.opts["T"]): operands = operands[::-1]
    decisions = []
    for bank, x, trans, from_dst in operands:
      if from_dst:
        self.held[bank] = None, self.t.to_src(x, bank)
        decisions.append(f"movd2{bank.lower()} from {x}")
        continue
      key = self.key(x, trans)
      if bank in self.held and self.held[bank][0] == key: action = "held"
      else:
        action = "re-unpacked" if bank in self.held else "unpacked"
        self.held[bank] = key, self.t.unpack(x, bank, trans)
      decisions.append(f"{action} Src{bank} from {x}")
    args = acc, self.held["B"][1], self.held["A"][1]
    result = self.t.emit("FPU", args, (self.t.like(acc),), Matrix("mma" if e.op == "mma" else "mul", e.opts["fidelity"], bcast), MATH)
    self.notes.append(f"{result} = {e.op}, {', '.join(decisions)}")
    return result

  def barrier(self):
    self.loads.clear()
    self.held.clear()

  def _outer_val(self, v):
    from .dsl import Value
    if not isinstance(v, Val): return True
    if v.op in ("iter", "state", "result"): return v.arg in self.indices
    if v.op == "load_l1" and isinstance(v.arg, Value): return v.arg.id in self.values and self._outer_val(v.src[0])
    return all(self._outer_val(s) for s in v.src)

  @staticmethod
  def _fpu_bcast(e) -> bool:
    from .dsl import L1
    s0, out, row, col = e.src[0], e.dst, e.opts["row"], e.opts["col"]
    return (isinstance(s0, L1) and not s0.transpose and not s0.valid and s0.faces <= 4 and col in (None, 0)
            and (out.rows == 16 or row is None) and s0.dtype in (dtypes.bf16, dtypes.f16, dtypes.fp8e4m3, dtypes.bfp8, dtypes.bfp4))

  @staticmethod
  def _fpu_reduce(e) -> bool:
    from .dsl import L1
    s0, kind, over = e.src[0], e.opts["kind"], e.opts["over"]
    if over not in ("rows", None) or not isinstance(s0, L1) or s0.transpose or s0.valid or s0.rows != 16 or s0.faces > 4: return False
    return s0.dtype in ((dtypes.bf16, dtypes.bfp8, dtypes.bfp4) if kind == "max" else (dtypes.bf16, dtypes.bfp8, dtypes.bfp4, dtypes.fp8e4m3))

  def _hoist_loads(self, loop):
    from .dsl import Branch, Expr, L1, Loop, Math, MathOps
    if loop.bound.vmax <= 1: return {}
    mutated = set(self.writes(loop))
    for e in _effects(loop.body):
      if isinstance(e, Expr) and e.op in ("store_l1", "l1_copy") and isinstance(to := e.opts.get("to"), L1): mutated.add(to.id)
    cands, seen_nodes, other_faces = {}, set(), sum(x.faces for x in loop.initial if isinstance(x, MathOps))
    def visit_node(nid):
      if nid in seen_nodes or nid not in self.nodes: return
      seen_nodes.add(nid)
      ne = self.nodes[nid]
      if ne.op in ("mma", "elwadd", "elwsub", "elwmul"): return
      if (ne.op == "bcast" and self._fpu_bcast(ne)) or (ne.op == "reduce" and self._fpu_reduce(ne)): return
      for x in ne.src:
        if isinstance(x, L1): add_cand(x)
        elif isinstance(x, Math) and x.id in self.nodes: visit_node(x.id)
    def add_cand(x):
      if x.id in self.values and x.id not in mutated and self._outer_val(x.offset):
        v = self.value(x)
        if (k := self.key(v, x.transpose)) not in self.invariant_loads: cands.setdefault(k, x)
    def scan(body, top=True):
      nonlocal other_faces
      for e in body:
        if isinstance(e, Branch):
          other_faces += 1
          continue
        if isinstance(e, Loop):
          other_faces += sum(x.faces for x in e.initial if isinstance(x, MathOps))
          scan(e.body, False)
          continue
        if e.op == "read": other_faces += 2 * e.dst.faces
        elif top and e.op in ("pack", "next"):
          for x in e.src:
            if isinstance(x, L1): add_cand(x)
            elif isinstance(x, Math) and x.id in self.nodes: visit_node(x.id)
    scan(loop.body)
    if not cands: return {}
    hoisted, used = {}, sum(r.faces for r in self.invariant_loads.values())
    for k, x in sorted(cands.items(), key=lambda kv: (kv[1].faces, kv[1].id)):
      if (other_faces == 0 and used + x.faces <= DST_F32_FACES) or (used + x.faces + other_faces <= DST_F32_FACES - 4):
        hoisted[k] = self.math(x)
        used += x.faces
    return hoisted

  def loop(self, loop):
    self.t.origin = loop.origin
    def scalars(xs): return tuple(self.scalar(x) for x in xs if isinstance(x, Val))
    def bind(xs, refs, kind):
      refs, slots = iter(refs), count()
      for x in xs:
        if isinstance(x, Val): self.indices[x.arg] = register(kind, (r.opener, next(slots)))
        else: self.values[x.id] = next(refs)
    hoisted = self._hoist_loads(loop)
    states, taken = [], set()
    for x in loop.initial:
      if isinstance(x, Val): continue
      v = self.math(x)
      if v.id in taken and x.id in self.nodes and self.nodes[x.id].op == "zero": v = self.zero(x)
      taken.add(v.id)
      states.append(v)
    initial = scalars(loop.initial)
    r = self.t.begin("RANGE", self.scalar(loop.bound), states)
    if loop.hint is not None:
      hk, hp = loop.hint
      self.hints.append(ShardHint(r.opener, hp, self.ap.cores) if hk == "shard" else LoopHint(r.opener, hk, hp))
    self.indices[loop.index.arg] = r.index
    bind(loop.arguments, self.t.ops[r.opener].dst, "state")
    if initial or loop.test is not None:
      r = replace(r, scalars=initial, test=self.scalar(loop.test))
      self.t.ops[r.opener] = replace(self.t.ops[r.opener], arg=r)
    self.invariant_loads.update(hoisted)
    self.block(loop.body, loop.scope)
    updates = tuple(self.math(x) for x in loop.backedge if not isinstance(x, Val))
    for k in hoisted: self.invariant_loads.pop(k, None)
    if any(x.signature != y.signature for x, y in zip(states, updates, strict=True)):
      raise TypeError("loop carry update must match shape, dtype, face and validity")
    self.t.origin = loop.origin
    results = self.t.close(replace(r, scalars=scalars(loop.backedge)) if initial else r, updates)
    del self.indices[loop.index.arg]
    for x in loop.arguments:
      if isinstance(x, Val): del self.indices[x.arg]
    bind(loop.results, results, "result")
    self.barrier()

  def branch(self, b):
    if (pred := self.scalar(b.pred)).vmin == pred.vmax:
      if pred.vmin: self.block(b.taken, b.scopes[0])
      elif b.other is not None: self.block(b.other, b.scopes[1])
      return
    r = self.t.begin("IF", pred)
    self.block(b.taken, b.scopes[0])
    if b.other is not None:
      self.t.close(r, other=True)
      self.block(b.other, b.scopes[1])
    self.t.close(r)
    self.barrier()

  def select(self, e, arms):
    pred, x, y = self.scalar(e.src[0]), e.src[1], e.src[2]
    def arm(i):
      self.barrier()
      self.emit(arms[i])
      return self.math((x, y)[i])
    if pred.vmin == pred.vmax: return arm(int(not pred.vmin))
    r = self.t.begin("IF", pred)
    self.t.close(r, (arm(0),), other=True)
    result, = self.t.close(r, (arm(1),))
    self.barrier()
    return result

  def expr(self, e, following):
    from .dsl import L1
    t, src, out, kw = self.t, e.src, e.dst, e.opts
    match e.op:
      case "dram" | "l1": return t.allocate(out, **kw)
      case "barrier": return t.barrier(self.scalar(kw["group"]))
      case "channel":
        port = replace(kw["port"], peer=self.scalar(kw["port"].peer))
        ring = self.value(src[0])
        t.written_l1.add(ring.id)
        if isinstance(port, Push):
          item = self.value(src[1])
          if (ring.space != "L1" or item.space != "L1" or ring.dtype is not item.dtype
              or ring.shape != (len(port.sources), port.depth, *item.shape) or item.pitch != 1 or item.row_major):
            raise TypeError("channel message does not match its declared L1 shape and dtype")
          return t.emit("COMM", (item,), (ring,), port, NCRISC)
        return t.emit("COMM", (ring,), (t.like(out, depth=None),), port, BRISC)
      case "read" | "multicast" | "send" | "gather" | "exchange" | "remote_read" | "route" | "l1_copy":
        if isinstance(kw.get("to"), L1): self.barrier()
        return t.move(e.op, self.value(src[0]), **{k: self.value(v) for k, v in kw.items()})
      case "write": t.write(*map(self.value, src))
      case "store_l1":
        t.store(self.value(kw["to"]), *map(self.scalar, src))
        self.barrier()
      case "dst":
        if kw.get("via_srca") or kw.get("via_srcb"): return t.load(self.value(src[0]), src[0].transpose, kw.get("via_srca", False), kw.get("via_srcb", False))
        return self.math(src[0])
      case "pack":
        result = t.pack(self.math(src[0]), **{k: self.value(v) for k, v in kw.items()})
        if kw["to"] is not None: self.barrier()
        return result
      case "stack": return t.emit("SFPU", tuple(map(self.math, src)), (t.like(out, "Dst"),), Stack(), MATH)
      case "elwadd" | "elwsub":
        b = t.to_src(self.math(src[0]), "B") if kw.get("b_dst") else t.unpack(self.value(src[0]), "B")
        a = t.to_src(self.math(src[1]), "A") if kw.get("a_dst") else t.unpack(self.value(src[1]), "A", kw["T"])
        args = (b, a) if e.op == "elwadd" else (a, b)
        return t.emit("FPU", args, (t.like(out, "Dst"),), Matrix(e.op[3:], 1, kw.get("bcast", 0)), MATH)
      case "zero": return self.zero(out)
      case "splat": return t.emit("SFPU", (), (t.like(out, "Dst"),), Scalar(self.scalar(src[0])), MATH)
      case "mma" | "elwmul": return self.mma(e, following=following)
      case "reduce":
        if self._fpu_reduce(e):
          r = t.reduce_fpu(self.value(src[0]), kw["kind"])
          return t.reduce(r, kw["kind"], None) if kw["over"] is None else r
        return t.reduce(self.math(src[0]), **kw)
      case "shuffle": return t.emit("SFPU", (self.math(src[0]),), (t.like(out, "Dst"),), kw["shuffle"], MATH)
      case "bcast":
        if self._fpu_bcast(e): return t.bcast_fpu(self.value(src[0]), out, **kw)
        return t.broadcast(self.math(src[0]), out, **kw)
      case "lane":
        xs = tuple(map(self.math, src))
        if not xs: return t.emit("SFPU", (), (t.like(out, "Dst"),), Lanes(kw["expr"]), MATH)
        if kw["expr"] is not None: return t.lane(xs, kw["expr"])
        t.pin(xs[0])
        return xs[0]
      case _: raise ValueError(f"unknown authored op {e.op}")

  def need(self, xs, everything=False):
    ids = set(_l1_ids(xs))
    last = len(self.deferred) if everything else max((i + 1 for i, e in enumerate(self.deferred) if e.dst.id in ids), default=0)
    reads, self.deferred[:last] = self.deferred[:last], []
    for e in reads: self.effect(e)

  def effect(self, e):
    self.t.origin = e.origin
    result = self.expr(e, None)
    if e.dst is not None and (e.op != "pack" or e.opts["to"] is None): self.values[e.dst.id] = result

  def block(self, body, scope):
    from .dsl import Branch, Expr, Loop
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
    from .lower import fit
    t, ap = self.t, self.ap
    for x in ap.inputs:
      self.values[x.id] = ref = t.like(x, row_major=x.row_major)
      t.inputs.append(ref)
    self.block(ap.body, 0)
    result = tuple(map(self.value, ap.outputs))
    outputs, updates = t.returns(result)
    p = KernelProgram(ap.name, ap.grid, ap.cores, tuple(t.inputs), outputs, tuple(t.ops), params=ap.params, updates=updates,
                      scratch=tuple(t.scratch_l1.values()), return_count=len(result), lowering_notes=tuple(self.notes), hints=tuple(self.hints))
    return fit(p, t)


def lower_authored(ap) -> KernelProgram: return _Lower(ap).run()
