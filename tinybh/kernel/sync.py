"""Inter-RISC sync edges, Dst write-port arbitration, and 5-RISC static deadlock verifier."""
from __future__ import annotations
from collections import defaultdict
from functools import cache, reduce
from heapq import heappop, heappush
from itertools import product
from dataclasses import dataclass, field, replace
from typing import Any
from tinybh.helpers import prod
from tinybh.hw.program import CTRL_MAX, KERNEL_CTRL
from tinybh.kernel.ir import BRISC, Copy, RISC_NAMES, Scope, SfpMacro, Sfpu, Stmt, ZeroDst, effect, iter_stmts, node_stmts, walk_nodes
from tinybh.kernel.place import (ALL_PORTS, CompileError, PlacedBuf, around, check, interleaved,
                                 stmt_bufs, touched, write_ports)
from tinybh.kernel.sym import Const, Sym, Var, core_mask_upper, is_core_only
from tinybh.kernel.view import Buf

def stmt_riscs(s:Stmt) -> tuple[int, ...]:
  """RISCs that execute for statement `s`."""
  return effect(s).riscs

# **** Logical Channels vs Physical Transports ****

@dataclass(frozen=True, slots=True)
class SemTransport: slot: int

@dataclass(frozen=True, slots=True)
class CounterTransport: addr: int; progress: tuple[int, int] | None = None

@dataclass(frozen=True, slots=True)
class BankTransport:
  bank: int; source: Stmt|None = None; target: Stmt|None = None

Transport = SemTransport | CounterTransport | BankTransport

@dataclass(frozen=True, eq=False, slots=True)
class Channel:
  """Logical inter-stream protocol (`p -> c`, `storage`, `lag`), with physical `transport` attached separately."""
  name: str
  p: int
  c: int
  at_p: int
  at_c: int
  path: tuple[Scope, ...]
  lag: int = 0
  sem: bool = False                 # prefers hardware semaphore before transport allocation
  ring: PlacedBuf | int | None = None
  transport: Transport | None = None

  producer = property(lambda self: self.p)
  consumer = property(lambda self: self.c)
  scope = property(lambda self: self.path)
  storage = property(lambda self: self.ring)

  @property
  def nodes(self):
    if isinstance(self.transport,BankTransport): return self.transport.source, self.transport.target
    body = self.path[-1].body
    return body[self.at_p], body[self.at_c]

  @property
  def kind(self) -> str:
    if isinstance(self.transport, BankTransport) or isinstance(self.ring, int): return "bank"
    if self.ring is None: return "mutex" if (self.sem or isinstance(self.transport, SemTransport)) else "dram"
    return "ring" if self.ring.l1 else "dst"

  def fmt(self) -> str:
    match self.transport:
      case SemTransport(slot): via = f"sem{slot}"
      case CounterTransport(addr, prog): via = f"ctr@{addr:#x}" + (f" ({prog[1]}/{prog[0]})" if prog else "")
      case BankTransport(): via = "hw_valid"
      case _: via = "-"
    lag = f" lag={self.lag}" if self.lag else ""
    return f"{self.kind:<5s} {RISC_NAMES[self.p]:<6s} -> {RISC_NAMES[self.c]:<6s} [{via}{lag}]  {self.name}"

@dataclass(frozen=True, slots=True)
class Counter: addr: int; target: Sym

@dataclass(frozen=True, slots=True)
class Semaphore: slot: int

Signal = Counter | Semaphore

@dataclass(eq=False, slots=True)
class Touch:
  """One RISC using some storage or unit at body index `at`. `write` means it conflicts with every other use.

  `knows` lists the RISCs that have waited for this use, and the index where they did. NoC transfers are issued in order
  but land later, so a data mover knows about its own transfer only once it has waited. Its next post still covers
  the transfer, because posts retire in order. The exception is `remote` data, which another core sends.
  """
  who: Any
  risc: int
  write: bool
  at: int
  stmt: Stmt
  knows: dict[int, int] = field(default_factory=dict)
  told: set[int] = field(default_factory=set)  # waits placed in this very block, which run even if a child block doesn't
  maybe: bool = False            # in a child block that can be skipped

  @property
  def late(self) -> bool:
    return isinstance(self.stmt, Copy) and self.stmt.asynchronous(getattr(self.who, "buf", self.who))
  @property
  def remote(self) -> bool:
    return isinstance(self.stmt, Copy) and self.stmt.remote_write(getattr(self.who, "buf", self.who))
  def moved(self, i:int, maybe:bool=False) -> Touch:
    return Touch(self.who, self.risc, self.write, i, self.stmt, {r:i for r in self.knows}, maybe=self.maybe or maybe)
  def sliced(self, b:Touch) -> bool:
    """The two may touch different slices, so waiting for one says nothing about who overlaps the other."""
    return isinstance(self.who, Buf) or self.risc == b.risc and self.late and b.late
  def reaches(self, b:Touch) -> bool:
    """Whoever waits for `b` is also behind this use."""
    return b.risc == self.risc and b.at >= self.at and not self.remote or self.knows.get(b.risc, b.at+1) <= b.at

def _apart(a:Stmt, c:Stmt, loop:Scope|None, buf:Buf|None=None) -> bool:
  """Whether two transfers never share a byte of `buf`, within an iteration or between any two of `loop`."""
  ends = [(v,w) for v in (*a.read_views, *a.write_views) for w in (*c.read_views, *c.write_views)
          if v.buf is w.buf and (v.buf is buf if buf else not v.buf.dram)]
  if loop is not None:
    if not loop.is_loop: return False
    step = loop.var + Var("later", 1, max(1, loop.trips-1), "loop")
  for v,w in ends:
    if v.dtype.itemsize != w.dtype.itemsize: return False
    there = w.offset
    if loop is not None:
      # Inner indices are unrelated between the two iterations.
      there = there.substitute({x:replace(x, name=x.name+"'") for x in there.vars() if x.kind == "loop" and x != loop.var and x in _inner(loop)} | {loop.var:step})
    gap, size = there - v.offset, v.dtype.itemsize
    if gap.vmin * size >= v.extent_bytes() or gap.vmax * size <= -w.extent_bytes(): continue
    # Interleaved columns share an extent but no bytes. Try each distance if there are only a few.
    free = sorted(gap.vars(), key=str)
    if any(x.kind != "loop" for x in free) or prod(x.hi-x.lo+1 for x in free) > 64: return False
    def rows(v):
      runs = v.runs()
      n = runs.pop()[0] if runs and runs[-1][1] == 1 else 1
      return {sum(i)+j for i in product(*(range(0, c*s, s) for c,s in runs)) for j in range(0, n, 16)}, n
    (a,n), (b,m) = rows(v), rows(w)
    if n % 16 or m % 16 or len(a)*len(b) > 1 << 16: return False
    for pick in product(*(range(x.lo, x.hi+1) for x in free)):
      g = gap.eval(dict(zip(free, pick)))
      if g % 16 or any(i+g in a for i in b): return False
  return True

def _inner(l:Scope) -> set[Var]:
  return {v for x in l.body if isinstance(x, Scope) for v in (_inner(x) | ({x.var} if x.is_loop else set()))}

def handoffs(path:tuple[Scope, ...], touches, edge, *, lag:int=1, settled=lambda a,c: False) -> list[Channel]:
  """Every wait needed to order conflicting uses in `path[-1]`, for any trip count and any skipped block.

  touches(stmt) yields (who, write). Waits precede a child block and posts follow it whether or not it runs, so a wait
  at this level always holds. What a child learned internally only counts for the uses inside that child.
  settled(a, c) marks pairs that another call already orders.
  """
  ret: list[Channel] = []
  def link(old:list[Touch], c:Touch, i:int, path, lag:int, wrap:Scope|None=None):
    """Let `c` wait for each earlier rival, unless a wait on a later one already implies it."""
    against = sorted((a for a in old if (a.write or c.write) and c.risc not in a.knows
                      and not (a.who is c.who and a.sliced(c)
                               and _apart(a.stmt, c.stmt, wrap, a.who if isinstance(a.who, Buf) else None))), key=lambda a:-a.at)
    for a in against:
      if settled(a.who, c.who): a.told.add(c.risc)
      elif not any(b is not a and c.risc in b.told and a.reaches(b) for b in against):
        ret.append(edge(a, c, i, path, lag))
        a.told.add(c.risc)
      a.knows[c.risc] = i
  def block(l:Scope, path, lag:int, again:bool):
    first, last = [], []         # uses exposed to whatever runs before and after this block
    heard: dict[Touch, dict[int, int]] = {}
    must = set()                 # storage certainly rewritten by one pass over the body
    for i,x in enumerate(l.body):
      if isinstance(x, Scope):
        early, final, sure = block(x, (*path, x), 1, x.trips > 1)
        if x.may_skip: sure = set()
      else:
        early = [Touch(w, x.risc, wr, i, x) for w,wr in touches(x)]
        for t in early:
          if not t.late: t.knows[t.risc] = i
        final, sure = early, {t.who for t in early if t.write}
      for c in early:
        link(last, c, i, path, 0)
        for a in last:
          if c.risc not in a.told: continue
          for h in heard.values():
            if h.get(a.risc, i+1) <= a.at: h.setdefault(c.risc, i)
        if not any(e.who is c.who and (e.write or not c.write) and c.risc in h and not e.sliced(c) for e,h in heard.items()):
          first.append(e := c.moved(i))
          heard[e] = {c.risc:i}
      new, old = [z.moved(i, isinstance(x, Scope) and x.may_skip) for z in final], last
      last = []
      for a in old:
        if a.who in sure and not a.late: continue
        if (z := next((z for z in new if z.who is a.who and (z.write or not a.write) and a.reaches(z) and not a.sliced(z)), None)) is None: last.append(a)
        # The later use now stands for both. If it can be skipped, seeing it is no proof of having seen this one.
        elif z.maybe: z.knows = {r:j for r,j in z.knows.items() if r in a.knows}
      last += new
      must |= sure
    if again:
      # The last iteration has no successor, so nothing learned here leaves the loop.
      done = [replace(a, knows=dict(a.knows), told=set(a.told)) for a in last]
      for c in first: link(done, c, c.at, path, lag, l)
    return first, last, must
  block(path[-1], path, lag, prod(x.trips for x in path) > lag)
  # Two uses in one child can need the same wait.
  return list({(e.p,e.c,e.at_p,e.at_c,e.path,e.lag):e for e in ret}.values())

def _uses(b:PlacedBuf):
  """A Dst handoff also passes its valid bits, so even two readers take turns."""
  return lambda s: [(b, exclusive(b.buf, s))] if b.buf in stmt_bufs(s) else []

def exclusive(buf:Buf, s:Stmt) -> bool:
  return buf.dst or any(v.buf is buf for v in s.write_views)

def compute_edges(root:Scope, bufs:dict[Buf, PlacedBuf]) -> list[Channel]:
  ret: list[Channel] = []
  for u, b in bufs.items():
    ret += handoffs(b.path, _uses(b), lambda a,c,i,path,lag: Channel(u.label, a.risc, c.risc, a.at, i, path, lag, not b.l1, b), lag=b.depth)

  # Overlapping buffers (reused L1 or Dst storage)
  prog = iter_stmts(root.body)
  start = {b:i for i,s in reversed(list(enumerate(prog))) for b in stmt_bufs(s)}
  bs = sorted((p for p in bufs.values() if not p.is_param), key=lambda p: start[p.buf])
  for j, y in enumerate(bs):
    for x in reversed(bs[:j]):
      if not x.overlaps(y): continue
      path = around(root, x.buf, y.buf)
      same = x.path == y.path == path and x.depth == y.depth
      mixed = interleaved(root, x.buf, y.buf)
      if mixed:
        slots = [min(p.depth, prod(l.trips for l in p.path)) for p in (x, y)]
        check(not x.l1 and (slots == [1, 1] or x.path == y.path and x.depth == y.depth),
              f"{x.buf.label} and {y.buf.label} overlap while interleaved")
      ux, uy = _uses(x), _uses(y)
      ret += handoffs(path, lambda s: ux(s)+uy(s),
                      lambda a,c,i,path,lag: Channel(f"{x.buf.label} / {y.buf.label}", a.risc, c.risc, a.at, i, path, lag, not x.l1 and (same or mixed)),
                      lag=x.depth if same else 1, settled=lambda a,c: a is c)

  # DRAM that a kernel updates in place. Reads and writes use different movers, and one stream may reorder two stores.
  for u in updated_dram(prog):
    ret += handoffs((root,), lambda s: [(u, exclusive(u,s))] if any(v.buf is u for v in (*s.read_views, *s.write_views)) else [],
                    lambda a,c,i,path,lag: Channel(u.label, a.risc, c.risc, a.at, i, path, lag))
  return ret

def updated_dram(prog:list[Stmt]) -> list[Buf]:
  uses = [(v.buf, s) for s in prog if isinstance(s, Copy) for v in (s.src, s.dst) if v.buf.dram]
  return [b for b in dict.fromkeys(s.dst.buf for _,s in uses if s.dst.buf.dram) if not b.output]

def implied(e:Channel, o:Channel) -> bool:
  return (o.p, o.c) == (e.p, e.c) and o.path[-1] is e.path[-1] and o.at_p >= e.at_p and (o.lag < e.lag or o.lag == e.lag and o.at_c <= e.at_c)

def ordered(e, edges):
  """Prove a handoff through other edges in the same structured scope."""
  scope = [o for o in edges if o.path == e.path and o is not e]
  if any(implied(e,o) for o in scope): return True
  if e.lag: return False
  earliest = {e.p:e.at_p}
  for o in sorted(scope, key=lambda x:x.at_p):
    if not o.lag and o.p < 3 and o.c < 3 and earliest.get(o.p,e.at_c) <= o.at_p < o.at_c <= e.at_c:
      earliest[o.c] = min(earliest.get(o.c,e.at_c),o.at_c)
  return e.c in earliest

def reduce_edges(es):
  # DMA counters also encode which staging slot can be filled. Only
  # remove redundant Tensix handoffs, retaining the ring protocol.
  keep = es.copy()
  for e in es:
    # A scalar L1 load runs on RV32 ahead of its queued Tensix words.
    # It must retain its own RV32 wait, even if a SEMWAIT orders the math.
    if e.p < 3 and e.c < 3 and (e.ring is None or not e.ring.l1) and ordered(e,keep): keep.remove(e)
  return keep

def _resource_edges(root, es, name, users) -> list[Channel]:
  """Order successive clients of one execution unit or port, including loop backedges."""
  ret: list[Channel] = []
  for e in handoffs((root,), lambda s: [(name, True)] if s in users else [],
                    lambda a,c,i,path,lag: Channel(name, a.risc, c.risc, a.at, i, path, lag, True)):
    if not ordered(e, (*es, *ret)): ret.append(e)
  return ret

def dst_ports(s:Stmt, v, bufs=None) -> int:
  """What a Dst write occupies. Writers on two threads may overlap only if these are disjoint.

  Bits 0..31 are valid-bit ports. Bit 32 is the data path shared by the FPU and unpacks to Dst: if both write in one
  cycle, even to different halves, the card ORs their row numbers and their data. The SFPU has a path of its own.
  """
  if bufs is None or isinstance(s, ZeroDst): return ALL_PORTS | 1 << 32
  return write_ports(touched(bufs[v.buf], v, effect(s).rows)) | (not isinstance(s, (Sfpu, SfpMacro))) << 32

def write_port_edges(root:Scope, es:list[Channel], bufs=None) -> list[Channel]:
  port = defaultdict(set)
  prog = iter_stmts(root.body)
  for s in prog:
    for v in s.write_views:
      if not v.buf.dst: continue
      mask = dst_ports(s, v, bufs)
      for i in range(mask.bit_length()):
        if mask >> i & 1: port[i].add(s)
  ret = []
  for users in dict.fromkeys(map(frozenset,port.values())):
    if len({s.risc for s in users}) > 1: ret.extend(_resource_edges(root, es + ret, "Dst write port", users))
  return ret + _resource_edges(root, es + ret, "shared SFPU", {s for s in prog if isinstance(s, (Sfpu, SfpMacro))})

def semaphore_limits(es:list[Channel]) -> dict[Channel, int]:
  """Prove a bound on posts minus waits in *every prefix*, including loop wrap."""
  scopes = defaultdict(list)
  for e in es:
    if e.p < 3 and e.c < 3: scopes[e.path].append(e)
  limits = {}
  for path, edges in scopes.items():
    if not any(e.sem for e in edges): continue
    trips = prod(x.trips for x in path)
    arcs, events, points = defaultdict(list), defaultdict(list), {}
    for j,e in enumerate(edges):
      w, p = (e.c, e.at_c, 0, j), (e.p, e.at_p, 1 if e.sem else 2, j)
      events[e.p].append(p)
      events[e.c].append(w)
      arcs[p].append((w, e.lag))
      points[e] = w,p
    for seq in events.values():
      seq.sort()
      for a,b in zip(seq, seq[1:]): arcs[a].append((b,0))
      arcs[seq[-1]].append((seq[0],1))
    def distance(a, b):
      todo, seen = [(0,a)], set()
      while todo:
        n,x = heappop(todo)
        if x == b: return n
        if x in seen: continue
        seen.add(x)
        for y,w in arcs[x]: heappush(todo, (n+w,y))
      return trips
    for e,(w,p) in points.items():
      if not e.sem: continue
      init = not e.lag or not distance(events[e.c][0], p)
      limits[e] = e.lag + min(trips, distance(w,p)) if init else 16
  return limits

def assign_semaphores(root:Scope, es:list[Channel], limits=None) -> list[list[Channel]]:
  """A FIFO can multiplex edges with the same iteration domain, order and lag."""
  if limits is None: limits = semaphore_limits(es)
  groups: list[list[Channel]] = []
  for e in sorted(es, key=lambda e:(e.at_p, e.at_c)):
    for g in groups:
      prev = g[-1]
      if ((prev.p,prev.c,prev.path,prev.lag) == (e.p,e.c,e.path,e.lag) and prev.at_c <= e.at_c
          and sum(limits[x] for x in g) + limits[e] <= 15):
        g.append(e)
        break
    else: groups.append([e])
  return groups

@dataclass(frozen=True)
class _SemGroup:
  edges: tuple[Channel, ...]
  mask: int
  guard: Any
  peak: int
  init = property(lambda self: sum(e.lag for e in self.edges))
  traffic = property(lambda self: len(self.edges)*prod(l.trips for l in self.edges[0].path))

def _sem_group(edges, cores, limits):
  guard = Const(True)
  for l in edges[0].path:
    if l.is_guard and is_core_only(l.cond): guard &= l.cond
  return _SemGroup(tuple(edges), core_mask_upper(guard, cores), guard, sum(limits[e] for e in edges))

def _position(e, post):
  return (*(3*a.body.index(b)+1 for a,b in zip(e.path,e.path[1:])), 3*(e.at_p if post else e.at_c)+2*post)

def _compatible(a, b):
  if not a.mask & b.mask: return True
  x,y = a.edges[0],b.edges[0]
  if (x.p,x.c,a.init) != (y.p,y.c,b.init) or x.path == y.path: return False
  if a.init:
    def interval(g):
      pts = [_position(e,p) for e in g.edges for p in (True,False)]
      return min(pts),max(pts)
    (lo,hi),(l,r) = interval(a),interval(b)
    return hi < l or r < lo
  return all((_position(e,True) < _position(f,True)) == (_position(e,False) < _position(f,False))
             for e in a.edges for f in b.edges)

def _fits(slot, g):
  return (all(_compatible(g, h) for h in slot)
          and g.peak + sum(h.peak-h.init for h in slot if h.mask & g.mask) <= 15)

def _initializers(slots):
  result = {}
  for i,slot in enumerate(slots):
    guards = {}
    for g in sorted(slot, key=lambda g:g.mask):
      key = g.edges[0].c, g.init
      guards[key] = guards.get(key, Const(False)) | g.guard
    for (t,n), guard in guards.items():
      if n: result[i,t,n] = Const(True) if len(guards) == 1 else guard
  return result

def color_semaphores(root, es, cores):
  limits = semaphore_limits(es)
  groups = assign_semaphores(root, [e for e in es if e.sem and limits[e] <= 15], limits)
  sem_groups = [_sem_group(g,cores,limits) for g in groups]
  slots = [[] for _ in range(8)]
  for g in sorted(sem_groups, key=lambda g:-g.traffic):
    for slot in slots:
      if _fits(slot, g):
        slot.append(g)
        break
  sem = {e:i for i,slot in enumerate(slots) for g in slot for e in g.edges}
  return sem, _initializers(slots)

def allocate_channels(root:Scope, es:list[Channel], cores:int, at:int) -> tuple[list[Channel], dict, int, int]:
  """Bind physical transports (hardware semaphores or L1 counters) onto logical Channels."""
  sem, sem_init = color_semaphores(root, es, cores)
  demoted = sum(e.sem and e not in sem for e in es)
  es = [replace(e, sem=False) if e.sem and e not in sem else e for e in es]
  groups = defaultdict(list)
  for e in es:
    if not e.sem and e.p < BRISC and not e.lag and e.path[-1].is_loop and (len(e.path) == 1 or e.c < BRISC):
      groups[e.p,e.path].append(e)
  progress = {}
  for edges in groups.values():
    ranks = {pos:i for i,pos in enumerate(sorted({e.at_p for e in edges}),1)}
    progress.update((e,(len(ranks),ranks[e.at_p])) for e in edges)
  counters, bound = {}, []
  for e in es:
    if e.sem: via = SemTransport(sem[e])
    else:
      key = (e.p,e.path) if e in progress else (e.ring,e.p,e.at_p,e.path[-1]) if e.ring is not None else e
      via = CounterTransport(counters.setdefault(key, at+16*len(counters)), progress.get(e))
    bound.append(replace(e, transport=via))
  at += 16*len(counters)
  return bound, sem_init, at, demoted

def verify_sync(root:Scope, channels:list[Channel], sem_init:dict, name:str="", cores:int=1):
  """Verify that every channel's physical transport is legal, ordered, and overflow-free."""
  es = [ch for ch in channels if not isinstance(ch.transport, BankTransport)]
  groups, counters, ranks = defaultdict(list), {}, defaultdict(set)
  for e in es:
    check(bool(e.path) and 0 <= e.p < 5 and 0 <= e.c < 5, "invalid sync endpoint")
    scope = e.path[-1]
    check(e.path[0] is root and all(b in a.body for a,b in zip(e.path,e.path[1:])), "invalid sync scope")
    check(type(e.lag) is int and 0 <= e.lag <= 8, "invalid initial credit")
    check((e.p != e.c or e.p >= BRISC) and (e.lag > 0 or e.at_p < e.at_c), f"backward wait without credit: {e.name}")
    for r,i in ((e.p,e.at_p),(e.c,e.at_c)):
      check(0 <= i < len(scope.body) and any(r in stmt_riscs(s) for s in node_stmts(scope.body[i])), "missing sync endpoint")
    if isinstance(e.transport, SemTransport):
      check(e.sem and e.p < 3 and e.c < 3, "hardware semaphore needs Tensix endpoints")
      groups[e.transport.slot,e.p,e.c,e.path,e.lag].append(e)
    elif isinstance(e.transport, CounterTransport):
      check(not e.sem, "invalid channel assignment")
      addr, prog = e.transport.addr, e.transport.progress
      step, rank = prog or (1, 1)
      check(KERNEL_CTRL <= addr < KERNEL_CTRL + CTRL_MAX and addr % 16 == 0, "invalid counter address")
      check(not e.lag or prog is None, "a credit cannot share a ranked progress counter")
      check(1 <= rank <= step and step*prod(x.trips for x in e.path) < 2**31, "L1 counter overflow")
      key = (e.p, e.path, step)
      check(counters.setdefault(addr, key) == key, "aliased progress counters")
      ranks[addr].add((e.at_p,rank))
    else:
      check(False, "unassigned channel transport")
  for addr, events in ranks.items():
    check(len(dict(events)) == len(events) == counters[addr][2] and
          all(rank == i for i,(_,rank) in enumerate(sorted(events),1)), "nonmonotonic producer ranks")
  limits = semaphore_limits(es)
  slots = [[] for _ in range(8)]
  for (i,*_),g in groups.items():
    g.sort(key=lambda e:(e.at_p,e.at_c))
    check(0 <= i < 8 and all(a.at_c <= b.at_c for a,b in zip(g,g[1:])), "incompatible semaphore order")
    sg = _sem_group(g,cores,limits)
    check(all(_compatible(sg, other) for other in slots[i]), f"{name}: sem{i} incompatible users")
    slots[i].append(sg)
  for i,slot in enumerate(slots):
    for c in range(cores):
      active = [g for g in slot if g.mask >> c & 1]
      if active: check(active[0].init + sum(g.peak-g.init for g in active) <= 15, f"{name}: sem{i} may overflow")
  def masks(inits):
    check(all(is_core_only(cond) for cond in inits.values()), "dynamic semaphore initializer")
    return {k:core_mask_upper(cond, cores) for k,cond in inits.items()}
  check(masks(sem_init) == masks(_initializers(slots)), "invalid initial semaphore credits")

# **** Independent race check ****

def verify_order(root:Scope, bufs:dict, channels:list[Channel], name:str=""):
  """Prove that no two RISCs can race. Independent of how we chose its waits.

  The schedule is executed abstractly, in program order. Each use of some storage becomes a token. For every RISC we keep
  the tokens it cannot be sure have finished. A post carries its sender's view, and a wait removes what the matching post
  had seen. Touching storage with an unseen conflicting token is a race, whatever the timing on the card.

  Loops repeat until the state stops changing, which covers every trip count. Skippable blocks join both outcomes.
  Together with verify_sync (every wait has an earlier post or a credit) this rules out stale data and deadlock on a core.
  """
  es = [ch for ch in channels if not isinstance(ch.transport, BankTransport)]
  prog = iter_stmts(root.body)
  items = [p for p in bufs.values() if any(p.buf in stmt_bufs(s) for s in prog)] + [PlacedBuf(b, (root,)) for b in updated_dram(prog)]
  touches = {s:[p for p in items if p.buf in stmt_bufs(s) or p.buf.dram and isinstance(s, Copy) and p.buf in (s.src.buf, s.dst.buf)] for s in prog}
  loops = {s:tuple(l for l in path if l.is_loop and l.trips > 1) if isinstance(s,Copy) and s.dma else ()
           for s,path in walk_nodes(root.body) if not isinstance(s,Scope)}

  # One token per (storage, ring age, statement, level). A ring slot comes back after `depth` steps, so ages run
  # 0..depth. For a NoC transfer the level is the outermost enclosing loop that has moved on since, or the last level if
  # none has. It tells which slices the transfer can still touch.
  tokens, at, ring = [], {}, {}
  for p in items:
    start, ages = len(tokens), p.depth+1 if p.depth > 1 else 1
    for age in range(ages):
      for s in prog:
        if p not in touches[s]: continue
        at[p,s,age] = len(tokens)
        tokens += [(p,s,age,level) for level in range(len(loops[s])+1)]
    ring[p] = start, (len(tokens)-start) // ages
  def bits(pred): return sum(1 << i for i,t in enumerate(tokens) if pred(*t[:2]))

  # NoC transfers finish on their own time. Data sent by another core isn't covered by this core's queue.
  def remote(p, s): return isinstance(s, Copy) and s.remote_write(p.buf)
  # A post covers the sender's own transfers, since they retire in order.
  own = [bits(lambda p,s: s.risc == r and not remote(p, s)) for r in range(5)]

  # Which tokens must each use have seen?
  ports = {s:sum(dst_ports(s, v, bufs) for v in s.write_views if v.buf.dst) | isinstance(s, (Sfpu, SfpMacro)) << 33 for s in prog}
  overlap = cache(lambda p,o: o is p or not p.buf.dram and not o.buf.dram and p.overlaps(o))
  @cache
  def separate(u, s, p, l):
    """Same buffer, but provably different bytes, within an iteration of `l` or between two."""
    return l is None and u is s or _apart(u, s, l, p.buf if p.buf.dram else None)
  def rivals(p, s):
    for (o,u,age),i in at.items():
      if u.risc == s.risc < BRISC: continue
      width = len(loops[u])+1
      if p.buf.dst and o.buf.dst and ports[s] & ports[u] and s.risc != u.risc: yield (1 << width)-1 << i
      if not (exclusive(p.buf, s) or exclusive(o.buf, u)) or not overlap(p, o): continue
      if age not in (0, o.depth) and (o is p or o.path == p.path and o.depth == p.depth): continue
      sliced = o is p and isinstance(u, Copy) and u.dma and isinstance(s, Copy) and s.dma and (u.risc == s.risc or p.buf.dram)
      for level,l in enumerate((*loops[u], None)):
        # A loop around only one of the two varies its slices freely.
        if not (sliced and separate(u, s, p, l if l in loops[s] else None)): yield 1 << i+level
  must = {}
  for s in prog:
    for p in touches[s]:
      must[p,s] = 0
      for m in rivals(p, s): must[p,s] |= m

  # The whole state is one integer: a field of tokens per RISC, then the views in flight on each edge, newest first.
  W, field, n = len(tokens), {}, 5
  for e in es:
    field[e] = n
    n += max(1, e.lag)
  FULL, EVERY = (1 << W)-1, sum(1 << W*i for i in range(n))
  def get(st, i): return st >> W*i & FULL
  waits, posts = defaultdict(list), defaultdict(list)
  for e in es:
    waits[e.path[-1], e.at_c].append(e)
    posts[e.path[-1], e.at_p].append(e)
  # A mover waits for remote data itself before it posts a statement that received any.
  landed = {(l,i):bits(lambda p,s: remote(p, s) and s in body) for l,i in posts for body in [set(iter_stmts([l.body[i]]))]}
  new = {(p,s):(1 << at[p,s,0]+len(loops[s])) for s in prog for p in touches[s]}

  @cache
  def advance(l):
    """Marks for transfers that `l` leaves behind: (clear, target, distance), one per nesting depth."""
    groups = defaultdict(int)
    for (p,s,age),i in at.items():
      if l in loops[s]: groups[len(loops[s])-loops[s].index(l)] |= 1 << i+loops[s].index(l)
    return [(~(sum(to << d for d in range(1, far+1))*EVERY), to*EVERY, far) for far,to in groups.items()]
  turning = defaultdict(list)
  for p in items:
    if p.depth > 1: turning[p.path[-1]].append(p)

  def visit(l, st):
    for keep,to,far in advance(l):
      st = st & keep | reduce(int.__or__, (st >> d & to for d in range(1, far+1)), 0)
    for p in turning[l]:
      # The next iteration moves on to another slot.
      start, size = ring[p]
      whole, first = ((1 << size*(p.depth+1))-1 << start)*EVERY, ((1 << size)-1 << start)*EVERY
      old = st & whole
      st = st & ~whole | old << size & whole | (old >> size*p.depth & first) << size
    for i,x in enumerate(l.body):
      for e in waits.get((l,i), ()): st &= ~((FULL & ~get(st, field[e]+max(0, e.lag-1))) << W*e.c)
      if isinstance(x, Scope): st = block(x, st)
      else:
        for p in touches[x]:
          if bad := get(st, x.risc) & must[p,x]:
            o, u, *_ = tokens[bad.bit_length()-1]
            raise CompileError(f"TT race ({name}): {RISC_NAMES[x.risc]} {type(x).__name__} uses {p.buf.label} "
                               f"while {RISC_NAMES[u.risc]} {type(u).__name__} may still be using {o.buf.label}")
        for p in touches[x]:
          st |= new[p,x]*EVERY
          if not isinstance(x, Copy) or not x.asynchronous(p.buf): st &= ~(new[p,x] << W*x.risc)
      for e in posts.get((l,i), ()):
        queue = (1 << W*max(1, e.lag))-1
        view = get(st, e.p) & ~own[e.p] & ~landed[l,i]
        st = st & ~(queue << W*field[e]) | ((st >> W*field[e] & queue) << W & queue | view) << W*field[e]
    return st

  def block(l:Scope, st):
    total = l.trips
    least = 0 if l.may_skip else 1 if l.is_guard or not isinstance(l.n, int) else l.n
    done, seen = 0 if least else st, st
    for n in range(1, total+1):
      before = st
      if n > 40: st |= seen  # iterations settle quickly. If not, widen until they must
      seen = st
      st = visit(l, st)
      if n >= least or st == before: done |= st
      if st == before: break
    return done

  # An initial credit is a post from before anything happened.
  visit(root, 0)
