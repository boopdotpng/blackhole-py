"""Coalesce SSA values, allocate physical slots, then order conflicting accesses."""

from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import count

from tinybh.arch import DST_F32_FACES
from tinybh.helpers import round_up
from tinybh.runtime.abi import DATA_BASE, L1_END, L1Overflow

from .uop import MATH, ROLES, Op, Val, val


@dataclass(frozen=True)
class Slot:
  at: int
  size: int
  index: Val | None = None
  depth: int = 1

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
    ops.append(Op(i, "MAP", (x,), (y,), "copy", MATH, o.origin, o.scope))
    return y

  def dies(x):
    return last[x.id] == o.id and x.scope == o.scope and x.offset is val(0)

  for o in p.ops:
    if o.kind == "RANGE":
      args = []
      for x, a, y in zip(o.src, o.dst, ends[o.id].dst):
        init = x if dies(x) and sum(y.id == x.id for y in o.src) == 1 else copy(x)
        groups[a.id] = groups[y.id] = group(init)
        args.append(init)
      headers[o.id] = o.dst
      o = replace(o, src=tuple(args))
    elif o.kind == "IF":
      headers[o.id] = ends[o.id].dst
    elif o.kind == "YIELD":
      targets = headers[o.arg.opener]
      changed = {group(y) for x, y in zip(o.src, targets) if group(x) != group(y)}
      saved = [copy(x) if group(x) in changed else x for x in o.src]
      o = replace(o, src=tuple(copy(x, y) if group(x) != group(y) else x for x, y in zip(saved, targets)))
    elif (o.kind == "FPU" and o.arg.kind == "mma") or (o.kind == "RAW_TX" and o.arg.inplace and o.src and o.src[0].space == "Dst"):
      x, *rest = o.src
      acc = x if dies(x) else copy(x)
      groups[o.dst[0].id] = group(acc)
      o = replace(o, src=(acc, *rest))
    elif o.kind == "MAP" and o.src and dies(o.src[0]):
      groups[o.dst[0].id] = group(o.src[0])
    ops.append(o)
  return ops, groups


def _allocate(p, ops, groups):
  """Lifetimes of captured values extend through the enclosing loop backedge."""
  ends = {o.arg.opener: i for i, o in enumerate(ops) if o.kind == "END"}
  loops = {o.id: o.arg.index for o in ops if o.kind == "RANGE"}
  args = {x.id for x in p.inputs + p.outputs}
  spans, values = {}, {}
  for i, o in enumerate(ops):
    for x in (*o.dst, *o.src):
      if x.space not in ("L1", "Dst") or x.id in args:
        continue
      k = groups.get(x.id, x.id)
      values[x.id] = k
      a = spans.setdefault(k, [i, i, x, o.scope])
      a[1] = max(i, a[1], *(ends[l] for l in o.scope if l in loops and l not in a[3]))
  slots, active = {}, []
  for k, (i, end, x, scope) in spans.items():
    # Keep independent DMA rings disjoint for the whole loop if space allows.
    owner = next((l for l in reversed(scope) if l in loops), None)
    if x.space == "L1" and x.stages > 1 and owner is not None:
      end = max(end, ends[owner])
    active = [a for a in active if a[0] >= i]
    busy = sorted((s.at, s.end) for _, space, s in active if space == x.space)
    if x.space == "Dst":
      base, size, idx = 0, x.faces * 16, None
    else:
      idx = loops.get(owner)
      base, size = DATA_BASE, x.nbytes * (x.stages if idx is not None else 1)
    if x.space == "L1" and x.stages > 1 and x.pin is None:
      # Prefer fresh space for a pipelined read. Leave earlier scratch available for pack.
      high = max((s.end for s in slots.values()), default=base)
      if high + size <= L1_END:
        base = max(base, high)
    at = x.pin if x.pin is not None else base
    if at < base or at % 16:
      raise ValueError(f"bad {x.space} pin {at:#x}")
    for lo, hi in busy:
      if at < hi and lo < at + size:
        if x.pin is not None:
          raise ValueError(f"pin overlaps live {x.space} storage")
        at = round_up(hi, 16)
    if x.space == "Dst" and at + size > DST_F32_FACES * 16:
      raise ValueError("Dst half exhausted")
    if x.space == "L1" and at + size > L1_END:
      raise L1Overflow("L1 scratch exhausted")
    slots[k] = Slot(at, size, idx, x.stages if idx is not None else 1)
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
    for write, refs in enumerate((op.src, op.dst)):
      for x in refs:
        if (s := p.placement.get(x.id)) is None:
          continue
        yield Access(op, x.space, s.at, s.end, bool(write), x.id)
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


def _distance(p, a, b, loop):
  slot = p.placement[a.value]
  if a.space == "L1" and a.value == b.value and slot.index is not None and slot.index.arg == loop:
    return slot.depth
  return 1


def place(p):
  ops, groups = _coalesce(p)
  p = replace(p, stage="place", ops=tuple(ops), placement=_allocate(p, ops, groups))
  loops = {o.id: o for o in ops if o.kind == "RANGE"}
  ends = {o.arg.opener: o.id for o in ops if o.kind == "END"}
  pending, prior = defaultdict(dict), []

  def order(before, src, dst, why, credits=0):
    edges = pending[before]
    key = src, dst
    if key not in edges or credits < edges[key].credits:
      edges[key] = Sync(src, dst, why, credits)

  for b in _accesses(p):
    for a in prior:
      if not _conflict(a, b):
        continue
      scope, opposite = _common(a.op.scope, b.op.scope)
      src, dst = a.op.role, b.op.role
      before = b.op.id if scope == b.op.scope else max(b.op.scope[len(scope)], ~b.op.scope[len(scope)])
      reason = "dataflow" if a.value == b.value else "alias" if b.space == "L1" else "Dst"
      if not opposite:
        order(before, src, dst, reason)
      for l in scope:
        if l in loops and loops[l].arg.bound.vmax > 1:
          if opposite:
            order(ends[l], src, dst, "branch reuse")
          d = _distance(p, a, b, l)
          order(ends[l], dst, src, "ring_credit" if b.space == "L1" else "Dst release", d - 1)
    prior.append(b)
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
  loops = {o.id: o.arg.bound.vmax for o in ops if o.kind == "RANGE"}
  ends = {o.arg.opener: positions[o.id] for o in ops if o.kind == "END"}
  events = defaultdict(list)
  for i in sync_idxs:
    events[ops[i].scope].append((i, ops[i].arg))
  # Precompute all KPN happens-before obligations once so pruning is O(obligations * syncs_in_scope).
  obligations, prior = [], []
  for b in _accesses(p):
    for a in prior:
      if not _conflict(a, b):
        continue
      scope, opposite = _common(a.op.scope, b.op.scope)
      pa, pb, ra, rb = positions[a.op.id], positions[b.op.id], a.op.role, b.op.role
      if not opposite:
        obligations.append((pa, ra, rb, scope, pb, 1))
      for l in scope:
        if loops.get(l, 0) > 1:
          sc = scope[: scope.index(l) + 1]
          if opposite:
            obligations.append((pa, ra, rb, sc, ends[l], 1))
          obligations.append((pb, rb, ra, sc, ends[l], _distance(p, a, b, l)))
    prior.append(b)
  by_scope = defaultdict(list)
  for ob in obligations:
    by_scope[ob[3]].append(ob)

  def holds(scope, skip):
    evs = [e for e in events[scope] if e[0] != skip]
    for start, src, dst, _, stop, dist in by_scope[scope]:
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
  events, prior = defaultdict(list), []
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

  def prove(a, b, scope, stop, distance=1):
    # At a cut, each reachable role has witnessed the source event at most 'lag' iterations ago.
    lag = {a.op.role: 0}
    for i, s in events[scope]:
      if positions[a.op.id] < i < stop and s.src in lag:
        lag[s.dst] = min(lag.get(s.dst, distance), lag[s.src] + s.credits)
    if lag.get(b.op.role, distance) >= distance:
      raise ValueError(
        f"missing SYNC {ROLES[a.op.role]} -> {ROLES[b.op.role]} on {a.space} between #{a.op.id} and #{b.op.id} at {b.op.origin}"
      )

  ends = {o.arg.opener: positions[o.id] for o in p.ops if o.kind == "END"}
  for b in _accesses(p):
    for a in prior:
      if not _conflict(a, b):
        continue
      scope, opposite = _common(a.op.scope, b.op.scope)
      if not opposite:
        prove(a, b, scope, positions[b.op.id])
      for l in scope:
        if loops.get(l, 0) > 1:
          if opposite:
            prove(a, b, scope[: scope.index(l) + 1], ends[l])
          prove(b, a, scope[: scope.index(l) + 1], ends[l], _distance(p, a, b, l))
    prior.append(b)
