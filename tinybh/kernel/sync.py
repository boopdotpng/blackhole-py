"""Inter-RISC sync edges, Dst write-port arbitration, and 5-RISC static deadlock verifier."""
from __future__ import annotations
from collections import defaultdict
from heapq import heappop, heappush
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any
from tinybh.helpers import prod
from tinybh.kernel.ir import Loop, Node, SfpMacro, Sfpu, Stmt, When, ZeroDst, effect, iter_stmts
from tinybh.kernel.place import (ALL_PORTS, CompileError, PlacedBuf, around, check, interleaved, may_skip,
                                 node_trips, stmt_bufs, touched, write_ports)
from tinybh.kernel.sym import Const, core_mask_upper, is_core_only
from tinybh.kernel.view import Buf

RISC_NAMES = ("TRISC0 unpack", "TRISC1 math", "TRISC2 pack", "BRISC", "NCRISC")

def stmt_riscs(s:Stmt) -> tuple[int, ...]:
  """RISCs that execute for statement `s`."""
  return effect(s).riscs

def stmt_buf_riscs(s:Stmt, b:Buf) -> list[int]:
  """RISCs that touch buffer `b` inside statement `s`, in execution order."""
  return [s.risc] if b in stmt_bufs(s) else []

@dataclass(frozen=True, eq=False)
class Edge:
  name: str
  p: int
  c: int
  at_p: int
  at_c: int
  path: tuple[Loop|When, ...]
  lag: int = 0
  sem: bool = False
  ring: PlacedBuf|None = None

@dataclass(frozen=True)
class Use:
  first: tuple[tuple[int, int], ...]
  last: tuple[tuple[int, int], ...]
  whose: tuple[Any, Any] = (None, None)
  through: bool = False

def pass_on(uses:list[Use], again:bool) -> Iterator[tuple[int, int, int, int, bool]]:
  for n, a in enumerate(uses):
    for m, z in enumerate(uses[n+1:] + (uses[:n+1] if again else [])):
      if a.whose[1] is None or a.whose[1] is not z.whose[0]:
        yield from ((p, c, at_p, at_c, n+1+m >= len(uses)) for p, at_p in a.last for c, at_c in z.first if p != c)
      if not z.through: break

def child_use(i:int, first:tuple[int, ...], last:tuple[int, ...], skip:bool) -> Use:
  # Waits and posts surround the whole child, so a RISC in both first and last
  # still hands over when the child is skipped. Otherwise its neighbors must.
  return Use(tuple((r, i) for r in first), tuple((r, i) for r in last), through=skip and not set(first) & set(last))

def region_ends(uses:list[Use]) -> tuple[tuple[int, ...], tuple[int, ...], bool]:
  """RISCs that can be first and last in a region, and whether all of its uses can be skipped."""
  def reach(us:list[Use], side:str) -> tuple[int, ...]:
    ret:dict[int, None] = {}
    for u in us:
      ret.update((r, None) for r, _ in getattr(u, side))
      if not u.through: break
    return tuple(ret)
  return reach(uses, "first"), reach(uses[::-1], "last"), all(u.through for u in uses)

def _node_stmts(x:Node) -> list[Stmt]: return iter_stmts(x.body) if isinstance(x, (Loop, When)) else [x]

def compute_edges(root:Loop, bufs:dict[Buf, PlacedBuf]) -> list[Edge]:
  ret: list[Edge] = []
  for u, b in bufs.items():
    scope = b.path[-1]
    def chain(l:Loop|When, path:tuple[Loop|When, ...], lag:int) -> tuple[tuple[int, ...], tuple[int, ...], bool]:
      uses, r_first, r_last = list[Use](), dict[int, int](), dict[int, int]()
      def flush_reads():
        if r_first:
          uses.append(Use(tuple(r_first.items()), tuple(r_last.items())))
          r_first.clear(); r_last.clear()
      for i, x in enumerate(l.body):
        riscs = list(dict.fromkeys(r for s in _node_stmts(x) for r in stmt_buf_riscs(s, u)))
        if not riscs: continue
        if b.l1 and not any(u in s.writes for s in _node_stmts(x)):
          for r in riscs:
            r_first.setdefault(r, i); r_last[r] = i
          continue
        flush_reads()
        skip = False
        if len(riscs) == 1: first, last = (riscs[0],), (riscs[0],)
        elif isinstance(x, (Loop, When)): first, last, skip = chain(x, (*path, x), 1)
        else: first, last = (riscs[0],), (riscs[-1],)
        uses.append(child_use(i, first, last, skip or may_skip(x)))
      flush_reads()
      again = node_trips(l) > 1 if l is not scope else prod(node_trips(x) for x in b.path) > b.depth
      ret.extend(Edge(u.label, p, c, at_p, at_c, path, lag if nxt else 0, not b.l1, b) for p, c, at_p, at_c, nxt in pass_on(uses, again))
      return region_ends(uses)
    chain(scope, b.path, b.depth)

  # Overlapping buffers (reused L1 or Dst storage)
  prog = iter_stmts(root.body)
  seen: list[tuple[PlacedBuf, PlacedBuf]] = []
  bs = sorted(bufs.values(), key=lambda p: min(i for i, s in enumerate(prog) if p.buf in stmt_bufs(s)))
  for j, y in enumerate(bs):
    for x in reversed(bs[:j]):
      if not x.overlaps(y): continue
      transitive = not x.l1 and any(a is x and any(c is z and d is y for c, d in seen) for a, z in seen)
      path = around(root, x.buf, y.buf)
      if interleaved(root, x.buf, y.buf):
        if transitive: continue
        slots = [min(p.depth, prod(node_trips(l) for l in p.path)) for p in (x, y)]
        check(not x.l1 and (slots == [1, 1] or x.path == y.path and x.depth == y.depth),
              f"{x.buf.label} and {y.buf.label} overlap while interleaved")
        def turns(l:Loop|When, path:tuple[Loop|When, ...], x:PlacedBuf=x, y:PlacedBuf=y) -> Use:
          uses: list[Use] = []
          for i, z in enumerate(l.body):
            mine = [(p.buf, r) for s in _node_stmts(z) for p in (x, y) for r in stmt_buf_riscs(s, p.buf)]
            if not mine: continue
            if len({b for b, _ in mine}) > 1 and isinstance(z, (Loop, When)):
              inner = turns(z, (*path, z))
              uses.append(Use(((inner.first[0][0], i),), ((inner.last[0][0], i),), inner.whose, may_skip(z)))
            else: uses.append(Use(((mine[0][1], i),), ((mine[-1][1], i),), (mine[0][0], mine[-1][0])))
          lag = x.depth if x.path == y.path == path else 1
          ret.extend(Edge(f"{x.buf.label} / {y.buf.label}", p, c, at_p, at_c, path, lag if nxt else 0, True)
                     for p, c, at_p, at_c, nxt in pass_on(uses, prod(node_trips(q) for q in (path if lag > 1 else path[-1:])) > lag))
          return Use(uses[0].first, uses[-1].last, (uses[0].whose[0], uses[-1].whose[1]))
        turns(path[-1], path)
        continue
      if not transitive: seen.append((x, y))
      def ends(p:PlacedBuf, last:bool) -> list[tuple[int, int]]:
        acc = [(i, r, p.buf in s.writes) for i, z in enumerate(path[-1].body) for s in _node_stmts(z) for r in stmt_buf_riscs(s, p.buf)]
        if last: acc.reverse()
        written = next((n for n, (_, _, w) in enumerate(acc) if w), len(acc))
        end_uses = sorted({r for _, r, _ in acc[:written]}) if p.l1 and written else [r for _, r, _ in acc][:1]
        return [(r, next(i for i, rr, _ in acc if rr == r)) for r in dict.fromkeys(end_uses)]
      same = x.path == y.path == path and x.depth == y.depth
      pairs = ((y, x, x.depth if same else 1),) if transitive else ((x, y, 0), (y, x, x.depth if same else 1))
      for a, z, lag in pairs:
        if prod(node_trips(l) for l in path) <= lag: continue
        ret += [Edge(f"{x.buf.label} / {y.buf.label}", p, c, at_p, at_c, path, lag, same and not x.l1)
                for p, at_p in ends(a, True) for c, at_c in ends(z, False) if p != c]
  return ret

def implied(e:Edge, o:Edge) -> bool:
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

def _resource_edges(root, es, name, users) -> list[Edge]:
  """Order successive clients at their common scope, including loop backedges."""
  ret: list[Edge] = []
  def go(l:Loop|When, path:tuple[Loop|When, ...]) -> tuple[tuple[int, ...], tuple[int, ...], bool]|None:
    uses: list[Use] = []
    for i, x in enumerate(l.body):
      u = go(x, (*path, x)) if isinstance(x, (Loop, When)) else ((x.risc,), (x.risc,), False) if x in users else None
      if u is not None: uses.append(child_use(i, u[0], u[1], u[2] or may_skip(x)))
    for p, c, at_p, at_c, nxt in pass_on(uses, node_trips(l) > 1):
      e = Edge(name, p, c, at_p, at_c, path, int(nxt), True)
      if not ordered(e, (*es, *ret)): ret.append(e)
    return region_ends(uses) if uses else None
  go(root, (root,))
  return ret

def _sfpu_users(root):
  return {s for s in iter_stmts(root.body) if isinstance(s, (Sfpu,SfpMacro))}

def write_port_edges(root:Loop, es:list[Edge], bufs=None) -> list[Edge]:
  port = defaultdict(set)
  for s in iter_stmts(root.body):
    for v in s.write_views:
      if not v.buf.dst: continue
      mask = ALL_PORTS if bufs is None or isinstance(s,ZeroDst) else write_ports(touched(bufs[v.buf],v,effect(s).rows))
      for i in range(mask.bit_length()):
        if mask >> i & 1: port[i].add(s)
  ret = []
  for users in dict.fromkeys(map(frozenset,port.values())):
    if len({s.risc for s in users}) > 1: ret.extend(_resource_edges(root, es + ret, "Dst write port", users))
  return ret + _resource_edges(root, es + ret, "shared SFPU", _sfpu_users(root))

def semaphore_limits(es:list[Edge]) -> dict[Edge, int]:
  """Prove a bound on posts minus waits in *every prefix*, including loop wrap.

  Each arc a -> b of weight w means count(b) <= count(a) + w. Events on
  one RISC happen in order, with one extra credit to enter the next visit.
  A handoff adds the same inequality with its lag. A return path from wait
  to post bounds the unconsumed messages. No path? Use the full trip bound.
  """
  scopes = defaultdict(list)
  # FW_STREAM may complete independent DMA descriptors out of issue
  # order. Only serial TRISC events establish a credit bound here.
  for e in es:
    if e.p < 3 and e.c < 3: scopes[e.path].append(e)
  limits = {}
  for path, edges in scopes.items():
    if not any(e.sem for e in edges): continue
    trips = prod(node_trips(x) for x in path)
    arcs, events, points = defaultdict(list), defaultdict(list), {}
    for j,e in enumerate(edges):
      # At an instruction, all waits precede posts. Semaphore posts precede
      # counter stores, including stores coalesced at the same instruction.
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
      # SEMINIT runs on the consumer. Before the first credited post there
      # must be a causal path from that RISC or a late init could erase it.
      init = not e.lag or not distance(events[e.c][0], p)
      limits[e] = e.lag + min(trips, distance(w,p)) if init else 16
  return limits

def assign_semaphores(root:Loop, es:list[Edge], limits=None) -> list[list[Edge]]:
  """A FIFO can multiplex edges with the same iteration domain, order and lag."""
  if limits is None: limits = semaphore_limits(es)
  groups: list[list[Edge]] = []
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
class Channel:
  """A balanced, ordered producer/consumer stream, before physical coloring."""
  edges: tuple[Edge, ...]
  mask: int
  guard: Any
  peak: int
  @property
  def init(self): return sum(e.lag for e in self.edges)
  @property
  def traffic(self): return len(self.edges)*prod(node_trips(l) for l in self.edges[0].path)

def _channel(edges, cores, limits):
  guard = Const(True)
  for l in edges[0].path:
    if isinstance(l, When) and is_core_only(l.cond): guard &= l.cond
  return Channel(tuple(edges), core_mask_upper(guard, cores), guard, sum(limits[e] for e in edges))

def _position(e, post):
  # Waits precede the entire child, posts follow it, even when the child skips.
  return (*(3*a.body.index(b)+1 for a,b in zip(e.path,e.path[1:])), 3*(e.at_p if post else e.at_c)+2*post)

def _compatible(a, b):
  if not a.mask & b.mask: return True
  x,y = a.edges[0],b.edges[0]
  if (x.p,x.c,a.init) != (y.p,y.c,b.init) or x.path == y.path: return False
  # Projecting the same FIFO order onto either channel cannot increase
  # the consumer's lead. Credited phases must also be serial in the
  # sequential schedule, so one initial credit suffices across the boundary.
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
  channels = [_channel(g,cores,limits) for g in groups]
  slots = [[] for _ in range(8)]
  for g in sorted(channels, key=lambda g:-g.traffic):
    for slot in slots:
      if _fits(slot, g):
        slot.append(g)
        break
  sem = {e:i for i,slot in enumerate(slots) for g in slot for e in g.edges}
  return sem, _initializers(slots)

def verify_sync(root:Loop, es:list[Edge], sem:dict[Edge, int], ctr:dict[Edge, int],
                progress:dict[Edge, tuple[int, int]], sem_init:dict, name:str="", cores:int=1):
  """Each wait targets an earlier event in the sequential schedule or an initial credit.

  Both endpoints belong to the same structured region, so they execute the
  same number of times, even across a skipped branch or a zero-trip loop.
  """
  groups, counters, ranks = defaultdict(list), {}, defaultdict(set)
  for e in es:
    scope = e.path[-1]
    check(e.path[0] is root and all(b in a.body for a,b in zip(e.path,e.path[1:])), "invalid sync scope")
    check(e.p != e.c and (e.lag > 0 or e.lag == 0 and e.at_p < e.at_c), f"backward wait without credit: {e.name}")
    for r,i in ((e.p,e.at_p),(e.c,e.at_c)):
      check(0 <= i < len(scope.body) and any(r in stmt_riscs(s) for s in _node_stmts(scope.body[i])), "missing sync endpoint")
    check((e in sem) == e.sem and (e in ctr) != e.sem, "unassigned or multiply assigned edge")
    if e.sem:
      check(e.p < 3 and e.c < 3, "hardware semaphore needs Tensix endpoints")
      groups[sem[e],e.p,e.c,e.path,e.lag].append(e)
    else:
      step, rank = progress.get(e,(1,1))
      check(1 <= rank <= step and step*prod(node_trips(x) for x in e.path) < 2**31, "L1 counter overflow")
      key = (e.p, e.path, step)
      check(counters.setdefault(ctr[e], key) == key, "aliased progress counters")
      ranks[ctr[e]].add((e.at_p,rank))
  for addr, events in ranks.items():
    check([r for _,r in sorted(events)] == list(range(1,counters[addr][2]+1)), "nonmonotonic producer ranks")
  limits = semaphore_limits(es)
  slots = [[] for _ in range(8)]
  for (i,*_),g in groups.items():
    g.sort(key=lambda e:(e.at_p,e.at_c))
    check(0 <= i < 8 and all(a.at_c <= b.at_c for a,b in zip(g,g[1:])), "incompatible semaphore order")
    channel = _channel(g,cores,limits)
    check(all(_compatible(channel, other) for other in slots[i]), f"{name}: sem{i} incompatible users")
    slots[i].append(channel)
  for i,slot in enumerate(slots):
    for c in range(cores):
      active = [g for g in slot if g.mask >> c & 1]
      if active: check(active[0].init + sum(g.peak-g.init for g in active) <= 15, f"{name}: sem{i} may overflow")
  def masks(inits):
    check(all(is_core_only(cond) for cond in inits.values()), "dynamic semaphore initializer")
    return {k:core_mask_upper(cond, cores) for k,cond in inits.items()}
  check(masks(sem_init) == masks(_initializers(slots)), "invalid initial semaphore credits")

def verify_sfpu_overlap(root:Loop, es:list[Edge], name:str=""):
  """Every handoff, including the backedge, must survive edge coalescing."""
  if missing := _resource_edges(root, es, "shared SFPU", _sfpu_users(root)):
    e = missing[0]
    raise CompileError(f"TT SFPU ({name}): unordered {RISC_NAMES[e.p]} -> {RISC_NAMES[e.c]} (lag={e.lag})")
