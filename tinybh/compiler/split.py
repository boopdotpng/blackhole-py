from dataclasses import dataclass, replace
from math import prod

from tinybh.autogen import tensix as tt
from tinybh.runtime.abi import CTRL_MAX, KERNEL_CTRL, L1Overflow

from .uop import MATH, ROLES, UNPACK

# Two private StreamDesc records followed by pairs of producer/consumer counters.
COUNTERS = KERNEL_CTRL + 160


@dataclass(frozen=True)
class Channel:
  kind: str
  slot: int
  credits: int = 0


def _sem_bound(p, target):
  # Upper bound on (posts - waits) for a TRISC<->TRISC SYNC so 4-bit HW semaphores (max=15) never overflow.
  s = target.arg
  if min(s.src, s.dst) < UNPACK:
    return 16
  if not target.scope:
    return 1
  loops = {o.id: o.arg.bound.vmax for o in p.ops if o.kind == "RANGE"}
  trips = prod(loops[k] for k in target.scope if k in loops)
  trips += s.credits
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
  streams = [[] for _ in ROLES]
  sem, addr = 0, COUNTERS
  active = {o.id: set() for o in p.ops if o.kind in ("RANGE", "IF")}
  channels = {}
  for o in p.ops:
    roles = () if o.role is None else (o.role,)
    if o.kind == "SYNC":
      s = o.arg
      roles = s.src, s.dst
      if min(roles) >= UNPACK and sem < 8 and _sem_bound(p, o) <= 15:
        channels[o.id] = Channel("sem", sem, s.credits)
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
