"""Coalesce SSA values, allocate physical slots, then order conflicting accesses."""

from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import count

from tinybh.arch import DST_F32_FACES
from tinybh.helpers import round_up
from tinybh.runtime.abi import DATA_BASE, L1_END, L1Overflow

from .select import InstPlan, copy_plan, pack_plan
from .uop import MATH, PACK, ROLES, TX, DstCoord, Op, Row, Val, op_load_refs, val


@dataclass(frozen=True)
class Slot:
  at: int
  size: int
  index: Val | None = None
  depth: int = 1
  output: int | None = None
  ring: tuple[int, ...] = ()

  @property
  def end(self):
    return self.at + self.size


@dataclass(frozen=True)
class Sync:
  src: int
  dst: int
  reason: str
  credits: int = 0

  def __repr__(self):
    return f"{ROLES[self.src]} -> {ROLES[self.dst]} {self.reason} credits={self.credits}"


def _block_loops(p):
  """The tracer proves disjointness below the carrying fold for each block yield."""
  return {x.id: o.scope[o.scope.index(o.arg.opener) + 1:] for o in p.ops
          if o.kind == "YIELD" and o.arg.opener in o.scope and o.scope[-1] != o.arg.opener
          for x in o.src if x.space == "L1"}


def _coalesce(p):
  """Tie destructive operations only to dead inputs. Materialize parallel copies for cycles."""
  ends = {o.arg.opener: o for o in p.ops if o.kind == "END"}
  last = {x.id: o.id for o in p.ops for x in o.src}
  ids, groups, headers, ops = count(-1, -1), {}, {}, []

  def group(x):
    return groups.get(x.id, x.id)

  def copy(x, into=None):
    i = next(ids)
    y = replace(x, id=i, offset=val(0), scope=o.scope)
    if into is not None:
      groups[i] = group(into)
    ops.append(Op(i, "MAP", (x,), (y,), copy_plan(x, y), MATH, o.origin, o.scope))
    return y

  def remap_plan(plan, old_ref, new_ref):
    if not isinstance(plan, InstPlan) or old_ref is new_ref:
      return plan

    def sub(v):
      if isinstance(v, Row) and v.ref is old_ref:
        return Row(new_ref, v.off)
      if isinstance(v, DstCoord) and v.ref is old_ref:
        return DstCoord(new_ref, v.dim, v.off)
      return v

    body = tuple(TX(it.ctor, tuple((k, sub(v)) for k, v in it.kw)) if isinstance(it, TX) else it for it in plan.body)
    return replace(plan, body=body)

  def dies(x):
    return last[x.id] == o.id and x.scope == o.scope and x.offset is val(0)

  # An L1 carry owns a whole dead private pack or a virtual zero. Only
  # dense block yields may update disjoint slices of that private carry.
  packed = {o.dst[0].id: o.dst[0] for o in p.ops if o.kind in ("PACK", "INIT")}

  blocks = _block_loops(p)

  def accumulator(x):
    root = packed.get(group(x))
    if root is None or root.stages != 1 or root.signature != x.signature or not dies(x):
      raise ValueError("L1 accumulation requires a dead, whole, private pack")
    return x

  for o in p.ops:
    if o.kind == "RANGE":
      args = []
      for x, a, y in zip(o.src, o.dst, ends[o.id].dst):
        unique = sum(v.id == x.id for v in o.src) == 1
        if x.space == "L1":
          if not unique:
            raise ValueError("cannot carry the same L1 accumulator twice")
          init = accumulator(x)
        else:
          init = x if dies(x) and unique else copy(x)
        groups[a.id] = groups[y.id] = group(init)
        args.append(init)
      headers[o.id] = o.dst
      o = replace(o, src=tuple(args))
    elif o.kind == "IF":
      headers[o.id] = ends[o.id].dst
    elif o.kind == "YIELD":
      targets = headers[o.arg.opener]
      if any(x.space == "L1" and (group(x) != group(y) or (x.id not in blocks and x.offset is not val(0))) for x, y in zip(o.src, targets)):
        raise ValueError("yield the matching L1 accumulator updated by pack(add=...)")
      changed = {group(y) for x, y in zip(o.src, targets) if group(x) != group(y)}
      saved = [copy(x) if group(x) in changed else x for x in o.src]
      o = replace(o, src=tuple(copy(x, y) if group(x) != group(y) else x for x, y in zip(saved, targets)))
    elif o.kind == "PACK" and len(o.src) == 2:
      # Dense block yields already proved a bijection and exclusive use of the carry.
      prev = o.src[1]
      groups[o.dst[0].id] = group(prev if o.dst[0].id in blocks else accumulator(prev))
    elif isinstance(o.arg, InstPlan) and o.arg.inplace and o.src and o.src[0].space == "Dst":
      x, *rest = o.src
      acc = x if dies(x) else copy(x)
      groups[o.dst[0].id] = group(acc)
      o = replace(o, src=(acc, *rest), arg=remap_plan(o.arg, x, acc))
    elif o.kind == "BCAST_L1":
      # fw_bcast writes into the identical L1 offset on every worker in the group.
      # Coalesce only when src is dead here so non-leader cores never lose a live value.
      x = o.src[0]
      if dies(x) and x.stages == 1 and x.pitch == 1:
        groups[o.dst[0].id] = group(x)
    elif o.kind in ("MAP", "BCAST") or (o.kind == "REDUCE" and not o.arg.kind.endswith("_all")):
      out = o.dst[0]
      for x in o.src:
        # In v * v[0] the first face must survive all later stores.
        if dies(x) and all(v.faces == out.faces for v in o.src if v.id == x.id):
          groups[out.id] = group(x)
          break
    ops.append(o)
  return ops, groups


def _allocate(p, ops, groups):
  """Lifetimes of captured values extend through the enclosing loop backedge."""
  ends = {o.arg.opener: i for i, o in enumerate(ops) if o.kind == "END"}
  loops = {o.id: o.arg for o in ops if o.kind == "RANGE"}
  args = {x.id for x in p.inputs + p.outputs if x.id not in groups}
  outputs = {groups[x.id]: x.id for x in p.outputs if x.id in groups}
  spans, values = {}, {}
  for i, o in enumerate(ops):
    for x in (*o.dst, *o.src, *op_load_refs(o)):
      if x.space not in ("L1", "Dst") or x.id in args:
        continue
      k = groups.get(x.id, x.id)
      values[x.id] = k
      a = spans.setdefault(k, [i, i, x, o.scope])
      a[1] = max(i, a[1], *(ends[l] for l in o.scope if l in loops and l not in a[3]))
  # Only rotate entire halves with a private ZEROACC -> MMA -> PACK lifetime.
  # Everything else (including SFPU and overlapping views) stays in half zero.
  users = defaultdict(list)
  for o in ops:
    if o.role is not None:
      for k in {values[x.id] for x in (*o.src, *o.dst) if x.space == "Dst"}:
        users[k].append(o)
  slots, active = {}, []
  l1_high = DATA_BASE
  for k, (i, end, x, scope) in spans.items():
    if k in outputs:
      slots[k] = Slot(0, x.nbytes, output=outputs[k])
      continue
    # Keep independent DMA rings disjoint for the whole loop if space allows.
    owner = next((l for l in reversed(scope) if l in loops), None)
    if x.space == "L1" and x.stages > 1 and owner is not None:
      end = max(end, ends[owner])
    active = [a for a in active if a[0] >= i]
    busy = sorted((s.at, s.end) for _, space, s in active if space == x.space)
    if x.space == "Dst":
      at, size, idx = 0, x.faces * 16, None
      uses = users[k]
      if (owner is not None and scope[-1] == owner and x.faces == DST_F32_FACES and len(uses) >= 3
          and uses[0].arg.kind == "zeroacc" and uses[-1].kind == "PACK" and uses[-1].scope == scope
          and not uses[-1].dst[0].row_major and all(u.arg.kind == "mma" for u in uses[1:-1])):
        idx = loops[owner].index
    else:
      idx = loops[owner].index if owner is not None else None
      # Blackhole PACR(FLOAT32->BF16/F16) writes 64-byte L1 beats; pad each stage to 64B so odd rows never spill into adjacent slots.
      stage_bytes = round_up(x.nbytes, 64) if x.nbytes % 64 else x.nbytes
      size = stage_bytes * (x.stages if idx is not None else 1)
      # Bump-allocate disjoint L1 first to eliminate alias SYNCs; recycle dead L1 only when bump hits L1_END.
      at = l1_high if l1_high + size <= L1_END else DATA_BASE
    for lo, hi in busy:
      if at < hi and lo < at + size:
        at = round_up(hi, 16)
    if x.space == "Dst" and at + size > DST_F32_FACES * 16:
      raise ValueError("Dst half exhausted")
    if x.space == "L1" and at + size > L1_END:
      raise L1Overflow("L1 scratch exhausted")
    depth = 2 if x.space == "Dst" else x.stages
    ring = ()
    if idx is not None and depth > 1:
      ring = (owner,)
      # One stream of credits and one physical rotation across a static nest.
      if scope[-1] == owner and idx.vmax and all(l in loops and loops[l].bound.op == "const" for l in scope):
        ring, idx = scope, val(0)
        for l in ring:
          idx = idx * loops[l].bound.arg + loops[l].index
    slots[k] = Slot(at, size, idx, depth if idx is not None else 1, ring=ring)
    if x.space == "L1":
      l1_high = max(l1_high, round_up(at + size, 16))
    active.append((end, x.space, slots[k]))
  return {i: slots[k] for i, k in values.items()}


@dataclass(frozen=True)
class Access:
  op: Op
  space: str
  start: int
  end: int
  write: bool
  value: int


def _accesses(p):
  for op in p.ops:
    if op.role is None:
      continue
    for write, refs in enumerate(((*op.src, *op_load_refs(op)), op.dst)):
      for x in refs:
        if (s := p.placement.get(x.id)) is None:
          continue
        yield Access(op, x.space if s.output is None else f"output {s.output}", s.at, s.end, bool(write), x.id)
        if write and x.space == "Dst":
          yield Access(op, "Dst ports", 0, 1, True, x.id)


def _conflict(a, b):
  return a.op.role != b.op.role and a.space == b.space and (a.write or b.write) and a.start < b.end and b.start < a.end


def _common(a, b):
  i = 0
  while i < min(len(a), len(b)) and a[i] == b[i]:
    i += 1
  # Mutually exclusive arms can still alternate on successive iterations.
  opposite = i < min(len(a), len(b)) and a[i] == ~b[i]
  return a[:i], opposite


def _obligations(p):
  """Yield (a, b, scope, opposite, loop_or_none, dist) for every cross-stream storage conflict."""
  loops = {o.id: o.arg.bound.vmax for o in p.ops if o.kind == "RANGE"}
  packed = {o.dst[0].id: o for o in p.ops if o.kind == "PACK"}
  blocks = _block_loops(p)
  prior = []
  for b in _accesses(p):
    for a in prior:
      if not _conflict(a, b):
        continue
      scope, opposite = _common(a.op.scope, b.op.scope)
      # The producer of a whole block already follows all earlier PACKs
      # on its stream. Its own handoff to the writer orders them as well.
      producer = packed.get(b.value)
      if (not b.write and b.op.kind == "COPY" and a.op.role == PACK and producer is not None
          and producer.scope == b.op.scope and a.op.id < producer.id and len(scope) < len(b.op.scope)
          and not any(loops.get(l, 0) > 1 for l in scope)):
        continue
      if not opposite:
        yield a, b, scope, False, None, 1
      for l in scope:
        if loops.get(l, 0) > 1:
          if a.value == b.value and l in blocks.get(a.value, ()):
            continue
          slot = p.placement[a.value]
          ring = slot.ring if slot is p.placement[b.value] and not opposite else ()
          # One handoff covers the whole flattened ring. No release is needed
          # when every iteration owns a distinct slot.
          if l in ring and (l != ring[-1] or slot.index.vmax < slot.depth):
            continue
          sc = scope[: scope.index(l) + 1]
          if opposite:
            yield a, b, sc, True, l, 1
          yield b, a, sc, False, l, slot.depth if l in ring else 1
    prior.append(b)


def place(p):
  ops, groups = _coalesce(p)
  slots = _allocate(p, ops, groups)
  for i, o in enumerate(ops):
    if o.kind == "PACK" and o.dst[0].row_major:
      x = o.src[0]
      if x.offset.op != "const":
        raise ValueError("dynamic Dst indexing")
      start = (slots[x.id].at // 16 + x.offset.arg) % 4
      if start and start + x.faces > 4:
        ops[i] = replace(o, arg=pack_plan(x, o.dst[0], o.arg.relu, start=start))
  p = replace(p, stage="place", ops=tuple(ops), placement=slots)
  ends = {o.arg.opener: o.id for o in ops if o.kind == "END"}
  pending = defaultdict(dict)

  def order(before, src, dst, why, credits=0):
    edges = pending[before]
    key = src, dst
    if key not in edges or credits < edges[key].credits:
      edges[key] = Sync(src, dst, why, credits)

  for a, b, scope, opposite, loop, dist in _obligations(p):
    src, dst = a.op.role, b.op.role
    if loop is None:
      before = b.op.id if scope == b.op.scope else max(b.op.scope[len(scope)], ~b.op.scope[len(scope)])
      reason = "dataflow" if a.value == b.value else "alias" if b.space == "L1" else "Dst"
      order(before, src, dst, reason)
    elif opposite:
      order(ends[loop], src, dst, "branch reuse")
    else:
      order(ends[loop], src, dst, "ring_credit" if b.space == "L1" else "Dst release", dist - 1)

  ordered, serial = [], count(min(o.id for o in ops) - 1, -1)
  # A stream which has issued no more work since its last handoff needs no new signal.
  sent = set()
  for o in ops:
    for sync in pending[o.id].values():
      key = sync.src, sync.dst
      if key in sent and not sync.credits:
        continue
      if not sync.credits:
        sent.add(key)
      scope = o.scope + (o.arg.opener,) if o.kind == "END" else o.scope
      ordered.append(Op(next(serial), "SYNC", arg=sync, scope=scope, origin=o.origin))
    if o.kind in ("RANGE", "IF", "END", "ELSE"):
      sent.clear()
    elif o.role is not None:
      sent = {s for s in sent if s[0] != o.role}
    ordered.append(o)
  # Prune transitively implied same-scope SYNCs (verified by the independent KPN prover).
  p = _prune_syncs(replace(p, ops=tuple(ordered)))
  check_schedule(p)
  return p


def _prune_syncs(p):
  ops = list(p.ops)
  sync_idxs = [i for i, o in enumerate(ops) if o.kind == "SYNC"]
  if len(sync_idxs) <= 1:
    return p
  positions = {o.id: i for i, o in enumerate(ops)}
  ends = {o.arg.opener: positions[o.id] for o in ops if o.kind == "END"}
  events = defaultdict(list)
  for i in sync_idxs:
    events[ops[i].scope].append((i, ops[i].arg))
  by_scope = defaultdict(list)
  for a, b, scope, _, loop, dist in _obligations(p):
    stop = positions[b.op.id] if loop is None else ends[loop]
    by_scope[scope].append((positions[a.op.id], a.op.role, b.op.role, stop, dist))

  def holds(scope, skip):
    evs = [e for e in events[scope] if e[0] != skip]
    for start, src, dst, stop, dist in by_scope[scope]:
      lag = {src: 0}
      for idx, s in evs:
        if start < idx < stop and s.src in lag:
          lag[s.dst] = min(lag.get(s.dst, dist), lag[s.src] + s.credits)
      if lag.get(dst, dist) >= dist:
        return False
    return True

  dropped = set()
  for i in reversed(sync_idxs):
    sc = ops[i].scope
    if holds(sc, i):
      dropped.add(i)
      events[sc] = [e for e in events[sc] if e[0] != i]
  return replace(p, ops=tuple(o for i, o in enumerate(ops) if i not in dropped)) if dropped else p


def check_schedule(p):
  """Prove happens-before from the actual timeline, including edits. Ignore SYNC reasons."""
  events = defaultdict(list)
  positions = {o.id: i for i, o in enumerate(p.ops)}
  loops = {o.id: o.arg.bound.vmax for o in p.ops if o.kind == "RANGE"}
  scope = ()
  if len(positions) != len(p.ops):
    raise ValueError("duplicate operation ID")
  for i, o in enumerate(p.ops):
    if o.kind in ("END", "ELSE"):
      if not scope or max(scope[-1], ~scope[-1]) != o.arg.opener:
        raise ValueError("unmatched region")
      scope = scope[:-1]
    if o.scope != scope:
      raise ValueError(f"wrong scope for {o.kind}")
    if o.kind in ("IF", "RANGE"):
      scope += (o.id,)
    if o.kind == "ELSE":
      scope += (~o.arg.opener,)
    if o.kind == "SYNC":
      s = o.arg
      if s.src == s.dst or min(s.src, s.dst) < 0 or max(s.src, s.dst) >= 5 or s.credits < 0:
        raise ValueError("invalid SYNC")
      if s.credits and (not scope or scope[-1] not in loops):
        raise ValueError("credits outside loop")
      events[o.scope].append((i, s))
  if scope:
    raise ValueError("unclosed region")

  ends = {o.arg.opener: positions[o.id] for o in p.ops if o.kind == "END"}
  for a, b, scope, _, loop, dist in _obligations(p):
    stop = positions[b.op.id] if loop is None else ends[loop]
    lag = {a.op.role: 0}
    for i, s in events[scope]:
      if positions[a.op.id] < i < stop and s.src in lag:
        lag[s.dst] = min(lag.get(s.dst, dist), lag[s.src] + s.credits)
    if lag.get(b.op.role, dist) >= dist:
      raise ValueError(
        f"missing SYNC {ROLES[a.op.role]} -> {ROLES[b.op.role]} on {a.space} between #{a.op.id} and #{b.op.id} at {b.op.origin}"
      )
