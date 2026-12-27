from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import count
from math import prod
from tinybh.arch import DST_F32_FACES
from tinybh.helpers import round_up
from tinybh.runtime.abi import DATA_BASE, L1_END, L1Overflow
from .select import InstPlan, MatrixPlan, PackPlan, ZeroAccPlan, copy_plan, pack_plan
from .uop import MATH, PACK, ROLES, TX, UNPACK, Op, ProgramIndex, Val, op_load_refs, opener_of, val

@dataclass(frozen=True)
class Slot:
  at: int
  size: int
  index: Val | None = None
  depth: int = 1
  output: int | None = None
  ring: tuple[int, ...] = ()
  @property
  def end(self) -> int: return self.at + self.size

@dataclass(frozen=True)
class Sync:
  src: int
  dst: int
  reason: str
  credits: int = 0
  def __repr__(self) -> str: return f"{ROLES[self.src]} -> {ROLES[self.dst]} {self.reason} credits={self.credits}"

def _block_loops(p) -> dict[int, tuple[int, ...]]:
  out = {
    x.id: o.scope[o.scope.index(o.arg.opener) + 1:]
    for o in p.ops if o.kind == "YIELD" and o.arg.opener in o.scope and o.scope[-1] != o.arg.opener
    for x in o.src if x.space == "L1"
  }
  # Also detect dense disjoint slice writes into mutable L1.empty() scratch buffers.
  inits = {o.dst[0].id: o.dst[0] for o in p.ops if o.kind == "INIT"}
  loops = {o.id: o.arg for o in p.ops if o.kind == "RANGE"}
  for o in p.ops:
    if o.kind != "PACK" or not o.dst or o.dst[0].id not in inits: continue
    buf, dst_ref = inits[o.dst[0].id], o.dst[0]
    inner = [l for l in o.scope[len(buf.scope):] if l in loops and loops[l].bound.op == "const"]
    if not inner: continue
    # Find deepest suffix of static loops whose product matches buf's leading dims.
    for cut in range(len(inner)):
      tail = tuple(inner[cut:])
      dims = tuple(loops[l].bound.arg for l in tail)
      if buf.shape == (*dims, *dst_ref.shape):
        expected = val(0)
        for i, l in enumerate(tail): expected += loops[l].index * prod(buf.shape[i + 1:])
        if expected is dst_ref.offset:
          out[buf.id] = tail
          break
  return out

def _can_rotate_dst(k: int, owner: int | None, scope: tuple[int, ...], busy: list, loop_dst: dict, uses: list[Op]) -> bool:
  if owner is None or scope[-1] != owner or busy or loop_dst[owner] != {k} or len(uses) < 3: return False
  compute = uses[1:-1]
  if compute and compute[-1].kind == "MAP":
    ep = compute[-1]
    if ep.scope == scope and len(ep.src) == 1 and ep.arg.repeat is not None and ep.arg.repeat[1:] == (0, None) and not ep.arg.setup:
      compute = compute[:-1]
  return bool(
    compute and isinstance(uses[0].arg, ZeroAccPlan) and uses[-1].kind == "PACK" and uses[-1].scope == scope
    and not uses[-1].dst[0].row_major and all(isinstance(u.arg, MatrixPlan) and u.arg.kind == "mma" for u in compute)
  )

def _coalesce(p):
  idx = ProgramIndex(p.ops)
  last = {x.id: o.id for o in p.ops for x in o.src}
  ids, groups, headers, ops = count(-1, -1), {}, {}, []
  packed = {o.dst[0].id: o.dst[0] for o in p.ops if o.kind in ("PACK", "INIT")}
  blocks = _block_loops(p)

  def group(x): return groups.get(x.id, x.id)

  def copy(x, o: Op, into=None):
    i = next(ids)
    y = replace(x, id=i, offset=val(0), scope=o.scope)
    if into is not None: groups[i] = group(into)
    ops.append(Op(i, "MAP", (x,), (y,), copy_plan(x, y), MATH, o.origin, o.scope))
    return y

  def remap_plan(plan, old_ref, new_ref):
    if not isinstance(plan, InstPlan) or old_ref is new_ref: return plan
    body = tuple(
      replace(it, operand=replace(it.operand, ref=new_ref)) if isinstance(it, TX) and it.operand.ref is old_ref else it
      for it in plan.body
    )
    return replace(plan, body=body)

  def dies(x, o: Op) -> bool:
    return last[x.id] == o.id and x.scope == o.scope and x.offset is val(0)

  def accumulator(x, o: Op):
    root = packed.get(group(x))
    if root is None or root.stages != 1 or root.signature != x.signature or not dies(x, o):
      raise ValueError("L1 accumulation requires a dead, whole, private pack")
    return x

  for o in p.ops:
    match o.kind:
      case "RANGE":
        args = []
        for x, a, y in zip(o.src, o.dst, idx.end_ops[o.id].dst):
          unique = sum(v.id == x.id for v in o.src) == 1
          if x.space == "L1":
            if not unique: raise ValueError("cannot carry the same L1 accumulator twice")
            init = accumulator(x, o)
          else:
            init = x if dies(x, o) and unique else copy(x, o)
          groups[a.id] = groups[y.id] = group(init)
          args.append(init)
        headers[o.id] = o.dst
        o = replace(o, src=tuple(args))
      case "IF": headers[o.id] = idx.end_ops[o.id].dst
      case "YIELD":
        targets = headers[o.arg.opener]
        if any(x.space == "L1" and (group(x) != group(y) or (x.id not in blocks and x.offset is not val(0))) for x, y in zip(o.src, targets)):
          raise ValueError("yield the matching L1 accumulator updated by pack(add=...)")
        if (len(targets) == 1 and targets[0].space == "Dst" and ops[-1].kind == "MOVE"
            and ops[-1].role == UNPACK and ops[-1].dst[0] is o.src[0] and ops[-1].scope == o.scope):
          groups[o.src[0].id] = group(targets[0])
        changed = {group(y) for x, y in zip(o.src, targets) if group(x) != group(y)}
        saved = [copy(x, o) if group(x) in changed else x for x in o.src]
        o = replace(o, src=tuple(copy(x, o, y) if group(x) != group(y) else x for x, y in zip(saved, targets)))
      case "PACK" if len(o.src) == 2:
        prev = o.src[1]
        groups[o.dst[0].id] = group(prev if o.dst[0].id in blocks else accumulator(prev, o))
      case _ if isinstance(o.arg, InstPlan) and o.arg.inplace and o.src and o.src[0].space == "Dst":
        x, *rest = o.src
        acc = x if dies(x, o) else copy(x, o)
        groups[o.dst[0].id] = group(acc)
        o = replace(o, src=(acc, *rest), arg=remap_plan(o.arg, x, acc))
      case "BCAST_L1":
        x = o.src[0]
        if dies(x, o) and x.stages == 1 and x.pitch == 1: groups[o.dst[0].id] = group(x)
      case "MAP" | "BCAST" | "REDUCE" if not (o.kind == "REDUCE" and o.arg.kind.endswith("_all")):
        out = o.dst[0]
        for x in o.src:
          if dies(x, o) and all(v.faces == out.faces for v in o.src if v.id == x.id):
            groups[out.id] = group(x)
            break
    ops.append(o)
  return ops, groups

def _stage_bytes(x) -> int:
  return round_up(x.nbytes, 64) if x.nbytes % 64 else x.nbytes

def _plan_auto_depths(spans: dict, outputs: dict, loops: dict) -> dict[int, int]:
  """Size automatic (`stages == 0`) L1 ring buffers from remaining per-worker L1 budget."""
  budget = L1_END - DATA_BASE
  fixed = 0
  auto: list[tuple[int, int, int]] = []  # (key, stage_bytes, max_trips)
  for k, (_, _, x, scope) in spans.items():
    if x.space != "L1" or k in outputs: continue
    sb = _stage_bytes(x)
    owner = next((l for l in reversed(scope) if l in loops), None)
    if x.stages == 0 and owner is not None:
      max_d = max(1, min(4, loops[owner].bound.vmax))
      auto.append((k, sb, max_d))
    else:
      fixed += round_up(sb * (x.stages if owner is not None and x.stages > 0 else 1), 16)
  if not auto: return {}
  depths = {k: max_d for k, _, max_d in auto}
  # Shrink largest auto rings until everything comfortably fits in L1.
  while fixed + sum(round_up(sb * depths[k], 16) for k, sb, _ in auto) > budget:
    candidates = [(sb * depths[k], k) for k, sb, _ in auto if depths[k] > 1]
    if not candidates: break
    _, victim = max(candidates)
    depths[victim] -= 1
  return depths

def _allocate(p, ops, groups):
  idx = ProgramIndex(ops)
  args = {x.id for x in p.inputs}
  outputs = {groups.get(x.id, x.id): x for x in p.outputs if x.space == "L1"}
  spans, values = {}, {}
  for i, o in enumerate(ops):
    for x in (*o.dst, *o.src, *op_load_refs(o)):
      if x.space not in ("L1", "Dst") or x.id in args: continue
      k = groups.get(x.id, x.id)
      values[x.id] = k
      a = spans.setdefault(k, [i, i, x, o.scope])
      a[1] = max(i, a[1], *(idx.ends[l] for l in o.scope if l in idx.loops and l not in a[3]))
  auto_depths = _plan_auto_depths(spans, outputs, idx.loops)
  users, loop_dst = defaultdict(list), defaultdict(set)
  for o in ops:
    if o.role is not None:
      for k in {values[x.id] for x in (*o.src, *o.dst) if x.space == "Dst"}:
        users[k].append(o)
        for l in o.scope: loop_dst[l].add(k)
  slots, active, l1_high = {}, [], DATA_BASE
  for k, (i, end, x, scope) in spans.items():
    if k in outputs:
      slots[k] = Slot(0, outputs[k].nbytes, output=outputs[k].id)
      continue
    owner = next((l for l in reversed(scope) if l in idx.loops), None)
    stages = auto_depths.get(k, x.stages or 1)
    if x.space == "L1" and stages > 1 and owner is not None: end = max(end, idx.ends[owner])
    active = [a for a in active if a[0] >= i]
    busy = sorted((s.at, s.end) for _, space, s in active if space == x.space)
    if x.space == "Dst":
      at, size, loop_idx = 0, x.faces * 16, None
      if _can_rotate_dst(k, owner, scope, busy, loop_dst, users[k]):
        size, loop_idx = DST_F32_FACES * 16, idx.loops[owner].index
    else:
      loop_idx = idx.loops[owner].index if owner is not None else None
      size = _stage_bytes(x) * (stages if loop_idx is not None else 1)
      at = l1_high if l1_high + size <= L1_END else DATA_BASE
    for lo, hi in busy:
      if at < hi and lo < at + size: at = round_up(hi, 16)
    if x.space == "Dst" and at + size > DST_F32_FACES * 16: raise ValueError("Dst half exhausted")
    if x.space == "L1" and at + size > L1_END: raise L1Overflow("L1 scratch exhausted")
    depth = 2 if x.space == "Dst" else stages
    ring: tuple[int, ...] = ()
    if loop_idx is not None and depth > 1:
      ring = (owner,)  # type: ignore[assignment]
      if scope[-1] == owner and loop_idx.vmax and all(l in idx.loops and idx.loops[l].bound.op == "const" for l in scope):
        ring, loop_idx = scope, val(0)
        for l in ring: loop_idx = loop_idx * idx.loops[l].bound.arg + idx.loops[l].index
    slots[k] = Slot(at, size, loop_idx, depth if loop_idx is not None else 1, ring=ring)
    if x.space == "L1": l1_high = max(l1_high, round_up(at + size, 16))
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

def _accesses(p, idx: ProgramIndex):
  participants = None
  for op in p.ops:
    if op.role is None:
      if op.kind in ("RANGE", "IF") and (refs := op_load_refs(op)):
        if participants is None: participants = idx.region_participants()
        for role in sorted(participants[op.id]):
          for x in refs:
            if (s := p.placement.get(x.id)) is not None:
              yield Access(replace(op, role=role), x.space, s.at, s.end, False, x.id)
      continue
    for write, refs in enumerate(((*op.src, *op_load_refs(op)), op.dst)):
      for x in refs:
        if (s := p.placement.get(x.id)) is None: continue
        yield Access(op, x.space if s.output is None else f"output {s.output}", s.at, s.end, bool(write), x.id)
        if write and x.space == "Dst": yield Access(op, "Dst ports", 0, 1, True, x.id)

def _common(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[tuple[int, ...], bool]:
  i = 0
  while i < min(len(a), len(b)) and a[i] == b[i]: i += 1
  return a[:i], i < min(len(a), len(b)) and a[i] == ~b[i]

def _channels(p):
  idx = ProgramIndex(p.ops)
  loops = {lid for lid, r in idx.loops.items() if r.bound.vmax > 1}
  end_ids = {opener: o.id for opener, o in idx.end_ops.items()}
  packed = {o.dst[0].id: o for o in p.ops if o.kind == "PACK"}
  blocks = _block_loops(p)
  pending: dict[int, dict[tuple[int, int], tuple[int, Sync]]] = defaultdict(dict)

  def request(before: int, a: Access, b: Access, reason: str, cred: int = 0):
    edges, key, start = pending[before], (a.op.role, b.op.role), idx.pos[a.op.id]
    if key in edges:
      prev, sync = edges[key]
      if start <= prev and cred >= sync.credits: return
      start, cred = max(prev, start), min(sync.credits, cred)
    edges[key] = start, Sync(*key, reason, cred)  # type: ignore[arg-type]

  accesses = list(_accesses(p, idx))
  cuts: dict[str, set[int]] = defaultdict(set)
  for a in accesses: cuts[a.space].update((a.start, a.end))
  indices = {space: {x: i for i, x in enumerate(sorted(xs))} for space, xs in cuts.items()}

  def key_of(a: Access, scope: tuple[int, ...]):
    slot = p.placement[a.value]
    tag = a.value if a.value in blocks or any(l in scope for l in slot.ring) else None
    return scope, a.op.role, a.write, tag

  def merge(last: dict, k, first: int, seq: int, a: Access):
    if k in last:
      old, s_idx, prev = last[k]
      if s_idx > seq: seq, a = s_idx, prev
      first = min(first, old)
    last[k] = first, seq, a

  history: dict = {}
  for seq, b in enumerate(accesses):
    slot, ix, sources = p.placement[b.value], indices[b.space], {}
    for part in range(ix[b.start], ix[b.end]):
      scope, last = history.get((b.space, part), (b.op.scope, {}))
      if scope != b.op.scope:
        closed, last = last, {}
        for first, s_idx, a in closed.values():
          shared, opposite = _common(a.op.scope, b.op.scope)
          merge(last, key_of(a, a.op.scope[:len(shared) + 1] if opposite else shared), first, s_idx, a)
      for first, s_idx, a in last.values():
        if a.op.role != b.op.role and (a.write or b.write): sources[first, s_idx] = a
      merge(last, key_of(b, b.op.scope), seq, seq, b)
      history[b.space, part] = b.op.scope, last
    for k in sorted(sources):
      a = sources[k]
      scope, opposite = _common(a.op.scope, b.op.scope)
      producer = packed.get(b.value)
      if (not b.write and b.op.kind == "COPY" and a.op.role == PACK and producer is not None
          and producer.scope == b.op.scope and a.op.id < producer.id and len(scope) < len(b.op.scope) and loops.isdisjoint(scope)):
        continue
      if not opposite:
        before = b.op.id if scope == b.op.scope else opener_of(b.op.scope[len(scope)])
        request(before, a, b, "dataflow" if a.value == b.value else "alias" if b.space == "L1" else "Dst")
      for l in scope:
        if l not in loops or (a.value == b.value and l in blocks.get(a.value, ())): continue
        if opposite: request(end_ids[l], a, b, "branch reuse")
        ring = slot.ring if slot is p.placement[a.value] and not opposite else ()
        if l in ring and (l != ring[-1] or slot.index.vmax < slot.depth): continue
        request(end_ids[l], b, a, "ring_credit" if b.space == "L1" else "Dst release", slot.depth - 1 if l in ring else 0)
  return pending

def _schedule(p):
  pending = _channels(p)
  clocks = defaultdict(lambda: [[-1] * len(ROLES) for _ in ROLES])
  timeline, sent = [], set()
  for i, o in enumerate(p.ops):
    if edges := pending.get(o.id):
      scope = o.scope + (o.arg.opener,) if o.kind == "END" else o.scope
      clock, batch = clocks[scope], []
      for (src, dst), (start, sync) in edges.items():
        if (src, dst) in sent and not sync.credits: continue
        if not sync.credits: sent.add((src, dst))
        sender = clock[src].copy()
        sender[src] = i - 1
        batch.append((sender, clock[dst], sync))
        if not sync.credits: clock[dst] = list(map(max, clock[dst], sender))
      timeline.append((o, scope, batch, edges))
    if o.kind in ("RANGE", "IF", "END", "ELSE"): sent.clear()
    elif o.role is not None: sent = {s for s in sent if s[0] != o.role}
  live = defaultdict(lambda: [{} for _ in ROLES])
  keep = defaultdict(list)
  for o, scope, batch, edges in reversed(timeline):
    inputs = live[scope]
    for (src, dst), (start, sync) in edges.items():
      key = src, sync.credits
      inputs[dst][key] = max(inputs[dst].get(key, -1), start)
    for sender, prior, sync in reversed(batch):
      wants = inputs[sync.dst]
      if not any(prior[r] < start <= sender[r] and cred >= sync.credits for (r, cred), start in wants.items()): continue
      keep[o.id].append((scope, sync))
      for (r, cred), start in list(wants.items()):
        if sender[r] >= start and cred >= sync.credits:
          del wants[r, cred]
          if r != sync.src:
            key = r, cred - sync.credits
            inputs[sync.src][key] = max(inputs[sync.src].get(key, -1), start)
  serial = count(min(o.id for o in p.ops) - 1, -1)
  for o in p.ops:
    for scope, sync in reversed(keep.get(o.id, ())): yield Op(next(serial), "SYNC", arg=sync, scope=scope, origin=o.origin)
    yield o

def place(p):
  ops, groups = _coalesce(p)
  slots = _allocate(p, ops, groups)
  for i, o in enumerate(ops):
    if isinstance(o.arg, PackPlan) and o.dst[0].row_major:
      x = o.src[0]
      if x.offset.op != "const": raise ValueError("dynamic Dst indexing")
      start = (slots[x.id].at // 16 + x.offset.arg) % 4
      if start and start + x.faces > 4: ops[i] = replace(o, arg=pack_plan(x, o.dst[0], o.arg.relu, start=start))
  p = replace(p, stage="place", ops=tuple(ops), placement=slots)
  return replace(p, ops=tuple(_schedule(p)))
