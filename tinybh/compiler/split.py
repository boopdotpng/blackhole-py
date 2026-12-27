from __future__ import annotations
from dataclasses import dataclass, replace
from tinybh.autogen import tensix as tt
from tinybh.runtime.abi import CTRL_MAX, KERNEL_CTRL, L1Overflow
from .uop import MATH, ROLES, UNPACK, ProgramIndex, opener_of

# Two private StreamDesc records followed by pairs of producer/consumer counters.
COUNTERS = KERNEL_CTRL + 160

@dataclass(frozen=True, slots=True)
class Channel:
  kind: str
  slot: int
  credits: int = 0

def _sem_bound(p, target, idx: ProgramIndex | None = None) -> int:
  # Upper bound on (posts - waits) for a TRISC<->TRISC SYNC so 4-bit HW semaphores (max=15) never overflow.
  s = target.arg
  if min(s.src, s.dst) < UNPACK: return 16
  if not target.scope: return 1
  idx = ProgramIndex(p.ops) if idx is None else idx
  trips = idx.trips(target.scope) + s.credits
  if trips <= 15: return trips
  edges = []
  for o in p.ops:
    if o.scope != target.scope: continue
    match o.kind:
      case "SYNC": edges.append((o.arg.src, o.arg.dst, o.arg.credits))
      case "MOVE" if o.dst and o.dst[0].space in ("A", "B"):
        edges.extend(((UNPACK, MATH, 0), (MATH, UNPACK, 1)))
  dist = {s.dst: 0}
  for _ in range(5):
    for u, v, w in edges:
      if u in dist and dist[u] + w < dist.get(v, 16): dist[v] = dist[u] + w
  return min(trips, s.credits + dist.get(s.src, 16) + 1)

def split(p):
  idx = ProgramIndex(p.ops)
  streams = [[] for _ in ROLES]
  sem, addr = 0, COUNTERS
  active = {o.id: set() for o in p.ops if o.kind in ("RANGE", "IF")}
  channels = {}
  for o in p.ops:
    roles = () if o.role is None else (o.role,)
    if o.kind == "SYNC":
      s = o.arg
      roles = s.src, s.dst
      if min(roles) >= UNPACK and sem < 8 and _sem_bound(p, o, idx) <= 15:
        channels[o.id] = Channel("sem", sem, s.credits)
        sem += 1
      else:
        channels[o.id] = Channel("counter", addr, s.credits)
        addr += 16
    for key in o.scope: active[opener_of(key)].update(roles)
  if addr > KERNEL_CTRL + CTRL_MAX: raise L1Overflow("SYNC counters exceed control region")
  for o in p.ops:
    match o.kind:
      case "SYNC":
        for role, kind in ((o.arg.src, "SIGNAL"), (o.arg.dst, "WAIT")):
          streams[role].append(replace(o, role=role, kind=kind, arg=channels[o.id]))
      case "RANGE" | "IF" | "ELSE" | "END":
        for role in active[o.arg.opener]: streams[role].append(o)
      case _ if o.role is not None: streams[o.role].append(o)
  return replace(p, stage="streams", streams=tuple(map(tuple, streams)))

def semaphore(o) -> tuple:
  mask = 1 << o.arg.slot
  if o.kind == "SIGNAL": return (tt.SEMPOST(sems=mask),)
  return (tt.SEMWAIT(stall=tt.Stall.THREAD, sems=mask, cond=tt.SemWait.STALL_ON_ZERO), tt.SEMGET(sems=mask))
