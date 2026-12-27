from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import count

from tinybh.arch import DST_F32_FACES
from tinybh.helpers import round_up
from tinybh.runtime.abi import DATA_BASE, L1_END, L1Overflow

from .select import InstPlan, copy_plan, pack_plan
from .uop import (
  MATH,
  PACK,
  ROLES,
  TX,
  UNPACK,
  Op,
  Val,
  op_load_refs,
  val,
)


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
  # The tracer proves disjointness below the carrying fold for each block yield.
  return {x.id: o.scope[o.scope.index(o.arg.opener) + 1:] for o in p.ops
          if o.kind == "YIELD" and o.arg.opener in o.scope and o.scope[-1] != o.arg.opener
          for x in o.src if x.space == "L1"}


def _coalesce(p):
  # Tie destructive operations only to dead inputs. Materialize parallel copies for cycles.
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

    body = tuple(replace(it, operand=replace(it.operand, ref=new_ref))
                 if isinstance(it, TX) and it.operand.ref is old_ref else it for it in plan.body)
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
      # A final direct reload can write the sole carry in place. PACK's
      # release orders the old Dst read before the new Dst write.
      if (len(targets) == 1 and targets[0].space == "Dst" and ops[-1].kind == "MOVE"
          and ops[-1].role == UNPACK and ops[-1].dst[0] is o.src[0] and ops[-1].scope == o.scope):
        groups[o.src[0].id] = group(targets[0])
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
  # Lifetimes of captured values extend through the enclosing loop backedge.
  ends = {o.arg.opener: i for i, o in enumerate(ops) if o.kind == "END"}
  loops = {o.id: o.arg for o in ops if o.kind == "RANGE"}
  args = {x.id for x in p.inputs}
  outputs = {groups.get(x.id, x.id): x for x in p.outputs if x.space == "L1"}
  spans, values = {}, {}
  for i, o in enumerate(ops):
    for x in (*o.dst, *o.src, *op_load_refs(o)):
      if x.space not in ("L1", "Dst") or x.id in args:
        continue
      k = groups.get(x.id, x.id)
      values[x.id] = k
      a = spans.setdefault(k, [i, i, x, o.scope])
      a[1] = max(i, a[1], *(ends[l] for l in o.scope if l in loops and l not in a[3]))
  # ZEROACC clears a whole half and dst_offset applies to all math in
  # the loop. A smaller product may rotate only if it owns Dst alone.
  users, loop_dst = defaultdict(list), defaultdict(set)
  for o in ops:
    if o.role is not None:
      for k in {values[x.id] for x in (*o.src, *o.dst) if x.space == "Dst"}:
        users[k].append(o)
        for l in o.scope:
          loop_dst[l].add(k)
  slots, active = {}, []
  l1_high = DATA_BASE
  for k, (i, end, x, scope) in spans.items():
    if k in outputs:
      slots[k] = Slot(0, outputs[k].nbytes, output=outputs[k].id)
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
      # A final in-place unary map uses the same Dst base as the MMA.
      compute = uses[1:-1]
      if compute and compute[-1].kind == "MAP":
        epilogue = compute[-1]
        if (epilogue.scope == scope and len(epilogue.src) == 1 and epilogue.arg.repeat is not None
            and epilogue.arg.repeat[1:] == (0, None) and not epilogue.arg.setup):
          compute = compute[:-1]
      if (owner is not None and scope[-1] == owner and not busy and loop_dst[owner] == {k} and compute
          and uses[0].arg.kind == "zeroacc" and uses[-1].kind == "PACK" and uses[-1].scope == scope
          and not uses[-1].dst[0].row_major and all(u.arg.kind == "mma" for u in compute)):
        size, idx = DST_F32_FACES * 16, loops[owner].index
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
  participants = None
  for op in p.ops:
    if op.role is None:
      # Each stream entering a region evaluates its own copy of the bound.
      if op.kind in ("RANGE", "IF") and (refs := op_load_refs(op)):
        if participants is None:
          participants = defaultdict(set)
          for o in p.ops:
            if o.role is not None:
              for k in o.scope:
                participants[max(k, ~k)].add(o.role)
        for role in sorted(participants[op.id]):
          for x in refs:
            if (s := p.placement.get(x.id)) is not None:
              yield Access(replace(op, role=role), x.space, s.at, s.end, False, x.id)
      continue
    for write, refs in enumerate(((*op.src, *op_load_refs(op)), op.dst)):
      for x in refs:
        if (s := p.placement.get(x.id)) is None:
          continue
        yield Access(op, x.space if s.output is None else f"output {s.output}", s.at, s.end, bool(write), x.id)
        if write and x.space == "Dst":
          yield Access(op, "Dst ports", 0, 1, True, x.id)


def _common(a, b):
  i = 0
  while i < min(len(a), len(b)) and a[i] == b[i]:
    i += 1
  # Mutually exclusive arms can still alternate on successive iterations.
  opposite = i < min(len(a), len(b)) and a[i] == ~b[i]
  return a[:i], opposite


def _channels(p):
  # Collect input and release channels at each process boundary.
  #
  # Split physical storage at allocation boundaries. All views of a ring
  # share one queue. Each interval remembers the last read and write on each
  # process in a region, irrespective of how many ops touched it.
  loops = {o.id for o in p.ops if o.kind == "RANGE" and o.arg.bound.vmax > 1}
  ends = {o.arg.opener: o.id for o in p.ops if o.kind == "END"}
  packed = {o.dst[0].id: o for o in p.ops if o.kind == "PACK"}
  blocks = _block_loops(p)
  positions = {o.id: i for i, o in enumerate(p.ops)}
  pending = defaultdict(dict)

  def request(before, a, b, reason, credits=0):
    edges = pending[before]
    key = a.op.role, b.op.role
    start = positions[a.op.id]
    if key in edges:
      prev, sync = edges[key]
      if start <= prev and credits >= sync.credits:
        return
      start, credits = max(prev, start), min(sync.credits, credits)
    edges[key] = start, Sync(*key, reason, credits)

  accesses = list(_accesses(p))
  cuts = defaultdict(set)
  for a in accesses:
    cuts[a.space].update((a.start, a.end))
  indices = {space: {x: i for i, x in enumerate(sorted(xs))} for space, xs in cuts.items()}

  def key(a, scope):
    # Distinguish aliases with different rotation policies while their loops are live.
    slot = p.placement[a.value]
    tag = a.value if a.value in blocks or any(l in scope for l in slot.ring) else None
    return scope, a.op.role, a.write, tag

  def merge(last, k, first, seq, a):
    # First encounter orders simultaneous channels. Only the latest access
    # on this stream can raise the required clock.
    if k in last:
      old, idx, prev = last[k]
      if idx > seq:
        seq, a = idx, prev
      first = min(first, old)
    last[k] = first, seq, a

  history = {}
  for seq, b in enumerate(accesses):
    slot = p.placement[b.value]
    ix = indices[b.space]
    sources = {}
    for part in range(ix[b.start], ix[b.end]):
      scope, last = history.get((b.space, part), (b.op.scope, {}))
      if scope != b.op.scope:
        # Collapse completed sibling regions on the next use. Keep the
        # opposite arm separate until both arms of the IF have closed.
        closed = last
        last = {}
        for first, idx, a in closed.values():
          shared, opposite = _common(a.op.scope, b.op.scope)
          visible = a.op.scope[:len(shared)+1] if opposite else shared
          merge(last, key(a, visible), first, idx, a)
      for first, idx, a in last.values():
        if a.op.role != b.op.role and (a.write or b.write):
          sources[first, idx] = a
      merge(last, key(b, b.op.scope), seq, seq, b)
      history[b.space, part] = b.op.scope, last
    for k in sorted(sources):
      a = sources[k]
      scope, opposite = _common(a.op.scope, b.op.scope)
      producer = packed.get(b.value)
      if (not b.write and b.op.kind == "COPY" and a.op.role == PACK and producer is not None
          and producer.scope == b.op.scope and a.op.id < producer.id and len(scope) < len(b.op.scope)
          and loops.isdisjoint(scope)):
        continue
      if not opposite:
        before = b.op.id if scope == b.op.scope else max(b.op.scope[len(scope)], ~b.op.scope[len(scope)])
        request(before, a, b, "dataflow" if a.value == b.value else "alias" if b.space == "L1" else "Dst")
      for l in scope:
        if l not in loops or (a.value == b.value and l in blocks.get(a.value, ())):
          continue
        if opposite:
          request(ends[l], a, b, "branch reuse")
        ring = slot.ring if slot is p.placement[a.value] and not opposite else ()
        if l in ring and (l != ring[-1] or slot.index.vmax < slot.depth):
          continue
        request(ends[l], b, a, "ring_credit" if b.space == "L1" else "Dst release", slot.depth - 1 if l in ring else 0)
  return pending


def _schedule(p):
  # Propagate five process clocks forward, then pull live inputs backward.
  #
  # An input is live until the first signal that can deliver it. A retained
  # signal also carries any other live inputs available on its sender. Each
  # candidate is visited once in each direction. Loop credits can satisfy
  # releases at the backedge but never publish this iteration's work.
  pending = _channels(p)
  clocks = defaultdict(lambda: [[-1] * len(ROLES) for _ in ROLES])
  timeline, sent = [], set()
  for i, o in enumerate(p.ops):
    if edges := pending.get(o.id):
      scope = o.scope + (o.arg.opener,) if o.kind == "END" else o.scope
      clock = clocks[scope]
      batch = []
      for (src, dst), (start, sync) in edges.items():
        if (src, dst) in sent and not sync.credits:
          continue
        if not sync.credits:
          sent.add((src, dst))
        sender = clock[src].copy()
        sender[src] = i - 1
        batch.append((sender, clock[dst], sync))
        if not sync.credits:
          clock[dst] = list(map(max, clock[dst], sender))
      timeline.append((o, scope, batch, edges))
    if o.kind in ("RANGE", "IF", "END", "ELSE"):
      sent.clear()
    elif o.role is not None:
      sent = {s for s in sent if s[0] != o.role}

  # Separate current values from future ring releases. A receiver can
  # need an older write now and a newer write after several iterations.
  live = defaultdict(lambda: [{} for _ in ROLES])
  keep = defaultdict(list)
  for o, scope, batch, edges in reversed(timeline):
    inputs = live[scope]
    for (src, dst), (start, sync) in edges.items():
      key = src, sync.credits
      inputs[dst][key] = max(inputs[dst].get(key, -1), start)
    for sender, prior, sync in reversed(batch):
      wants = inputs[sync.dst]
      if not any(prior[r] < start <= sender[r] and credits >= sync.credits for (r, credits), start in wants.items()):
        continue
      keep[o.id].append((scope, sync))
      for (r, credits), start in list(wants.items()):
        if sender[r] >= start and credits >= sync.credits:
          del wants[r, credits]
          if r != sync.src:
            key = r, credits - sync.credits
            inputs[sync.src][key] = max(inputs[sync.src].get(key, -1), start)

  serial = count(min(o.id for o in p.ops) - 1, -1)
  for o in p.ops:
    for scope, sync in reversed(keep.get(o.id, ())):
      yield Op(next(serial), "SYNC", arg=sync, scope=scope, origin=o.origin)
    yield o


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
  return replace(p, ops=tuple(_schedule(p)))
