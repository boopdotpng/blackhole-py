"""Project matched regions and split each ordered SYNC into two endpoints."""

from dataclasses import dataclass, replace
from math import prod

from tinybh.autogen import tensix as tt
from tinybh.runtime.abi import CTRL_MAX, KERNEL_CTRL, L1Overflow

from .hazard import check_words
from .place import check_schedule
from .uop import MATH, ROLES, UNPACK

# Two private StreamDesc records followed by pairs of producer/consumer counters.
COUNTERS = KERNEL_CTRL + 160


@dataclass(frozen=True)
class Channel:
  kind: str
  slot: int
  credits: int = 0


def _sem_bound(p, target):
  """Upper bound on (posts - waits) for a TRISC<->TRISC SYNC so 4-bit HW semaphores (max=15) never overflow."""
  s = target.arg
  if min(s.src, s.dst) < UNPACK or s.credits:
    return 16
  if not target.scope:
    return 1
  loops = {o.id: o.arg.bound.vmax for o in p.ops if o.kind == "RANGE"}
  trips = prod(loops[k] for k in target.scope if k in loops)
  if trips <= 15:
    return trips
  # Check for a reverse happens-before cycle dst -> src in the same scope (including HW DValid).
  edges = []
  for o in p.ops:
    if o.scope != target.scope:
      continue
    if o.kind == "SYNC":
      edges.append((o.arg.src, o.arg.dst, o.arg.credits))
    elif o.kind == "MOVE" and o.dst and o.dst[0].space in ("A", "B"):
      edges.append((UNPACK, MATH, 0))
      edges.append((MATH, UNPACK, 1))
  dist = {s.dst: 0}
  for _ in range(5):
    for u, v, w in edges:
      if u in dist and dist[u] + w < dist.get(v, 16):
        dist[v] = dist[u] + w
  rev = dist.get(s.src, 16)
  return min(trips, s.credits + rev + 1)


def split(p):
  check_schedule(p)
  streams = [[] for _ in ROLES]
  sem, addr = 0, COUNTERS
  active = {o.id: set() for o in p.ops if o.kind in ("RANGE", "IF")}
  channels = {}
  for o in p.ops:
    roles = () if o.role is None else (o.role,)
    if o.kind == "SYNC":
      s = o.arg
      roles = s.src, s.dst
      if min(roles) >= UNPACK and sem < 8 and not s.credits and _sem_bound(p, o) <= 15:
        channels[o.id] = Channel("sem", sem)
        sem += 1
      else:
        channels[o.id] = Channel("counter", addr, s.credits)
        addr += 16
    for key in o.scope:
      active[max(key, ~key)].update(roles)
  if addr > KERNEL_CTRL + CTRL_MAX:
    raise L1Overflow("SYNC counters exceed control region")
  for o in p.ops:
    if o.kind == "SYNC":
      for role, kind in ((o.arg.src, "SIGNAL"), (o.arg.dst, "WAIT")):
        streams[role].append(replace(o, role=role, kind=kind, arg=channels[o.id]))
    elif o.kind in ("RANGE", "IF", "ELSE", "END"):
      for role in active[o.arg.opener]:
        streams[role].append(o)
    elif o.role is not None:
      streams[o.role].append(o)
  return replace(p, stage="streams", streams=tuple(map(tuple, streams)))


def semaphore(o):
  mask = 1 << o.arg.slot
  if o.kind == "SIGNAL":
    return (tt.SEMPOST(sems=mask),)
  return (tt.SEMWAIT(stall=tt.Stall.THREAD, sems=mask, cond=tt.SemWait.STALL_ON_ZERO), tt.SEMGET(sems=mask))


def check_streams(p):
  """Reject lost, reordered or mismatched endpoints, including moved control boundaries."""
  if len(p.streams) != 5:
    raise ValueError("expected five streams")
  links, used = {}, set()
  original = {o.id: o for o in p.ops}
  if len(original) != len(p.ops):
    raise ValueError("duplicate operation ID")
  for role, stream in enumerate(p.streams):
    scope, order = (), []
    for o in stream:
      if o.kind not in ("SIGNAL", "WAIT"):
        orig = original.get(o.id)
        same = orig is o or (
          o.exact is not None
          and role >= UNPACK
          and orig is not None
          and (o.kind, o.src, o.dst, o.arg, o.role, o.scope) == (orig.kind, orig.src, orig.dst, orig.arg, orig.role, orig.scope)
        )
        if not same:
          raise ValueError("unexpected stream edit")
        if o.exact is not None:
          check_words(o.exact)
      if o.kind in ("END", "ELSE"):
        if not scope or max(scope[-1], ~scope[-1]) != o.arg.opener:
          raise ValueError("unmatched control boundary")
        scope = scope[:-1]
      if o.scope != scope:
        raise ValueError("moved operation across control boundary")
      if o.kind in ("IF", "RANGE"):
        scope += (o.id,)
      if o.kind == "ELSE":
        scope += (~o.arg.opener,)
      if o.kind in ("SIGNAL", "WAIT"):
        if o.role != role or o.id not in original or original[o.id].scope != scope:
          raise ValueError("moved endpoint across control boundary")
        if o.exact is not None:
          check_words(o.exact)
          mask = 1 << o.arg.slot
          if o.arg.kind != "sem":
            raise ValueError(f"exact {o.kind} requires a hardware semaphore channel")
          sem_ops = [w for w in o.exact if w.sem_mask]
          if o.kind == "SIGNAL":
            if len(sem_ops) != 1 or sem_ops[0].op is not tt.TensixOp.SEMPOST or sem_ops[0].sem_mask != mask:
              raise ValueError("exact SIGNAL must SEMPOST the selected semaphore")
          elif (
            len(sem_ops) != 2
            or sem_ops[0].op is not tt.TensixOp.SEMWAIT
            or sem_ops[1].op is not tt.TensixOp.SEMGET
            or sem_ops[0].sem_mask != mask
            or sem_ops[1].sem_mask != mask
          ):
            raise ValueError("exact WAIT must SEMWAIT then SEMGET the selected semaphore")
        if links.setdefault(o.id, o.arg) != o.arg:
          raise ValueError("channel mismatch")
        order.append((o.id, o.kind, o.arg.credits))
      elif o.role is not None:
        order.append((o.id, o.kind, 0))
    if scope:
      raise ValueError("unterminated control region")
    expected = []
    for o in p.ops:
      if o.kind == "SYNC" and role in (o.arg.src, o.arg.dst):
        expected.append((o.id, "SIGNAL" if role == o.arg.src else "WAIT", o.arg.credits))
      elif o.role == role:
        expected.append((o.id, o.kind, 0))
    if order != expected:
      raise ValueError(f"{ROLES[role]}: missing or reordered operation, SIGNAL or WAIT")
  for o in p.ops:
    if o.kind != "SYNC":
      continue
    ch = links[o.id]
    if ch.kind == "sem":
      if ch.credits or min(o.arg.src, o.arg.dst) < UNPACK or not 0 <= ch.slot < 8 or _sem_bound(p, o) > 15:
        raise ValueError("invalid semaphore")
    elif ch.kind != "counter" or not COUNTERS <= ch.slot <= KERNEL_CTRL + CTRL_MAX - 16 or ch.slot % 16:
      raise ValueError("invalid counter")
    key = ch.kind, ch.slot
    if key in used:
      raise ValueError("channel alias")
    used.add(key)
