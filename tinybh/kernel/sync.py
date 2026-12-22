"""Zero-UOp inter-RISC sync edges, Dst write-port arbitration, semaphore grouping, and 5-RISC static deadlock verifier."""
from __future__ import annotations
import itertools
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any
from tinybh.dtype import dtypes
from tinybh.helpers import prod
from tinybh.kernel.ir import (BRISC, DstBcast, Elw, Loop, MATH, Mvmul, NCRISC, Node, PACK, RawTensix, Stmt, UNPACK,
                              UnpackToDst, When, ZeroDst, iter_stmts)
from tinybh.kernel.place import CompileError, PlacedBuf, around, check, interleaved, may_skip, max_trips, node_trips, stmt_bufs
from tinybh.kernel.sym import Sym, sided
from tinybh.kernel.view import Buf

RISC_NAMES = ("TRISC0 unpack", "TRISC1 math", "TRISC2 pack", "BRISC", "NCRISC")

def _unpack_uses_math(s:UnpackToDst) -> bool:
  return s.dst.dtype is dtypes.float32 and s.src.dtype is not dtypes.float32

def stmt_riscs(s:Stmt) -> tuple[int, ...]:
  """RISCs that execute for statement `s`."""
  if isinstance(s, (Mvmul, Elw, DstBcast)): return (UNPACK, MATH)
  if isinstance(s, UnpackToDst) and _unpack_uses_math(s): return (UNPACK, MATH)
  return (s.risc,)

def stmt_buf_riscs(s:Stmt, b:Buf) -> list[int]:
  """RISCs that touch buffer `b` inside statement `s`, in execution order."""
  if isinstance(s, (Mvmul, Elw)):
    out = []
    if b.l1 and any(v.buf is b for v in (s.a, s.b)): out.append(UNPACK)
    if b.dst and (b in s.reads or b in s.writes): out.append(MATH)
    return out
  if isinstance(s, UnpackToDst) and _unpack_uses_math(s):
    out = []
    if b is s.src.buf: out.append(UNPACK)
    if b is s.dst.buf: out.append(MATH)
    return out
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

def _node_stmts(x:Node) -> list[Stmt]: return iter_stmts(x.body) if isinstance(x, (Loop, When)) else [x]

def compute_edges(root:Loop, bufs:dict[Buf, PlacedBuf]) -> list[Edge]:
  ret: list[Edge] = []
  for u, b in bufs.items():
    scope = b.path[-1]
    def chain(l:Loop|When, path:tuple[Loop|When, ...], lag:int) -> tuple[tuple[int, ...], tuple[int, ...]]:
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
        if len(riscs) == 1: first, last = (riscs[0],), (riscs[0],)
        elif isinstance(x, (Loop, When)): first, last = chain(x, (*path, x), 1)
        else: first, last = (riscs[0],), (riscs[-1],)
        uses.append(Use(tuple((r, i) for r in first), tuple((r, i) for r in last), through=first != last and may_skip(x)))
      flush_reads()
      again = node_trips(l) > 1 if l is not scope else prod(node_trips(x) for x in b.path) > b.depth
      ret.extend(Edge(u.label, p, c, at_p, at_c, path, lag if nxt else 0, not b.l1, b) for p, c, at_p, at_c, nxt in pass_on(uses, again))
      return (tuple(dict.fromkeys(r for r, _ in uses[0].first)), tuple(dict.fromkeys(r for r, _ in uses[-1].last))) if uses else ((), ())
    chain(scope, b.path, b.depth)

  # Overlapping buffers (reused L1 or Dst storage)
  prog = iter_stmts(root.body)
  seen: list[tuple[PlacedBuf, PlacedBuf]] = []
  bs = sorted(bufs.values(), key=lambda p: min(i for i, s in enumerate(prog) if p.buf in stmt_bufs(s)))
  for j, y in enumerate(bs):
    for x in reversed(bs[:j]):
      if not x.overlaps(y): continue
      transitive = any(a is x and any(c is z and d is y for c, d in seen) for a, z in seen)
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

def write_port_edges(root:Loop, es:list[Edge]) -> list[Edge]:
  """Arbitrate Dst's shared write port between UNPACK->Dst and FPU/MATH writes."""
  ret: list[Edge] = []
  def user(s:Stmt) -> int|None:
    if isinstance(s, (Mvmul, Elw, ZeroDst, DstBcast)): return MATH
    if isinstance(s, UnpackToDst): return MATH if _unpack_uses_math(s) else UNPACK
    return None
  def go(l:Loop|When, path:tuple[Loop|When, ...]) -> tuple[int, int]|None:
    uses: list[Use] = []
    for i, x in enumerate(l.body):
      u = go(x, (*path, x)) if isinstance(x, (Loop, When)) else None if (r := user(x)) is None else (r, r)
      if u is not None: uses.append(Use(((u[0], i),), ((u[1], i),), through=u[0] != u[1] and may_skip(x)))
    for p, c, at_p, at_c, nxt in pass_on(uses, node_trips(l) > 1):
      e = Edge("Dst write port", p, c, at_p, at_c, path, int(nxt), True)
      if not any(implied(e, o) for o in (*es, *ret)): ret.append(e)
    return (uses[0].first[0][0], uses[-1].last[0][0]) if uses else None
  go(root, (root,))
  return ret

def assign_semaphores(root:Loop, es:list[Edge]) -> list[list[Edge]]:
  """Coalesce semaphore edges to <=8 hardware semaphores without merging unequal-count lag>0 loops."""
  if len(es) <= 8: return [[e] for e in es]
  for e in list(es):
    if any(implied(e, o) for o in es if o is not e): es.remove(e)
  def at(e:Edge, post:bool) -> tuple[float, ...]:
    return (*(p.body.index(l) for p, l in zip(e.path, e.path[1:])), e.at_p + .5 if post else e.at_c - .5)
  def events(r:int, l:Loop|When) -> list[tuple[Edge, bool]]:
    once = [ev for i, x in enumerate(l.body) for ev in (
      *((e, False) for e in es if e.c == r and e.path[-1] is l and e.at_c == i),
      *(events(r, x) if isinstance(x, (Loop, When)) else ()),
      *((e, True) for e in es if e.p == r and e.path[-1] is l and e.at_p == i))]
    return once * min(node_trips(l), 3)
  held: dict[Edge, list[int]] = {}
  for p, c in {(e.p, e.c) for e in es}:
    ahead, behind, x = events(p, root), events(c, root), 0
    posted, waited, held_ = dict.fromkeys(es, 0), dict.fromkeys(es, 0), {e: [0] for e in es if (e.p, e.c) == (p, c)}
    for y in range(len(behind) + 1):
      while x < len(ahead) and (ahead[x][1] or ahead[x][0].p != c or waited[ahead[x][0]] - ahead[x][0].lag < posted[ahead[x][0]]):
        if (e := ahead[x][0]) in held_ and ahead[x][1]: held_[e][-1] += 1
        elif not ahead[x][1]: waited[e] += 1
        x += 1
      if y == len(behind): break
      e, post = behind[y]
      for v in held_.values(): v.append(v[-1])
      if post: posted[e] += 1
      elif e in held_: held_[e][-1] -= 1
    held.update(held_)
  groups: list[list[Edge]] = []
  for e in sorted(es, key=lambda e: (at(e, True), at(e, False))):
    for g in groups:
      if (g[0].p, g[0].c, g[0].lag) == (e.p, e.c, e.lag) and g[0].path[-1] is e.path[-1] and \
         all(at(o, False) <= at(e, False) for o in g) and max(map(sum, zip(*(held[o] for o in (*g, e))))) + e.lag * (len(g) + 1) <= 15:
        g.append(e); break
    else: groups.append([e])
  if len(groups) <= 8: return groups
  merged: list[tuple[list[Edge], int]] = []
  for g in groups:
    k = len(g)
    for m, mk in merged:
      if (m[0].p, m[0].c, m[0].lag) != (g[0].p, g[0].c, g[0].lag): continue
      if g[0].lag > 0 and mk != k: continue
      if any(a.path[-1] in b.path or b.path[-1] in a.path for a in m for b in g): continue
      if not all(at(a, True) <= at(b, True) and at(a, False) <= at(b, False) for a in m for b in g): continue
      if max(map(sum, zip(*(held[o] for o in (*m, *g))))) + g[0].lag * mk <= 15:
        m.extend(g); break
    else: merged.append((list(g), k))
  return [m for m, _ in merged]

def verify_sync(root:Loop, es:list[Edge], sem:dict[Edge, int], ctr:dict[Edge, int],
                progress:dict[Edge, tuple[int, int]], sem_init:dict[int, int], name:str=""):
  """Static 5-RISC deadlock, 4-bit semaphore overflow, and credit-balance verifier."""
  if not es: return
  max_lag = max((e.lag for e in es), default=0)
  by_wait: dict[tuple[Loop|When, int, int], list[Edge]] = {}
  by_post: dict[tuple[Loop|When, int, int], list[Edge]] = {}
  for e in es:
    by_wait.setdefault((e.path[-1], e.at_c, e.c), []).append(e)
    by_post.setdefault((e.path[-1], e.at_p, e.p), []).append(e)
  conds: list[Sym] = []
  dyn_zero: list[Loop] = []
  def scan(l:Loop|When):
    for x in l.body:
      if isinstance(x, When):
        if not isinstance(x.cond, Const):
          bc, _ = sided(x.cond)
          if bc not in conds: conds.append(bc)
        scan(x)
      elif isinstance(x, Loop):
        if not isinstance(x.n, int) and x.n.vmin == 0: dyn_zero.append(x)
        scan(x)
  scan(root)
  scenarios: list[tuple[str, dict[Sym, bool], set[Loop]]] = []
  if not conds: scenarios.append(("all loops active", {}, set()))
  elif len(conds) <= 4:
    for bits in itertools.product((True, False), repeat=len(conds)):
      asgn = dict(zip(conds, bits))
      scenarios.append((", ".join(f"{c.render()}={v}" for c, v in asgn.items()), asgn, set()))
  else:
    scenarios.append(("all when=True", {c: True for c in conds}, set()))
    scenarios.append(("all when=False", {c: False for c in conds}, set()))
    for c in conds: scenarios.append((f"{c.render()}=False", {k: k is not c for k in conds}, set()))
  if dyn_zero: scenarios.append(("0-trip dynamic loops", {c: True for c in conds}, set(dyn_zero)))

  def trips_for(x:Loop|When, asgn:dict[Sym, bool], zset:set[Loop]) -> int:
    if isinstance(x, When):
      if isinstance(x.cond, Const): return 1 if x.cond.val else 0
      bc, pol = sided(x.cond)
      return 1 if asgn.get(bc, True) is pol else 0
    if isinstance(x.n, int): return min(x.n, max_lag + 2)
    return 0 if x in zset else min(max_trips(x.n), max_lag + 2)

  has_r: dict[tuple[int, int], bool] = {}
  def risc_in(t:int, x:Node) -> bool:
    k = (t, id(x))
    if k not in has_r: has_r[k] = any(t in stmt_riscs(s) for s in _node_stmts(x))
    return has_r[k]

  for label, asgn, zset in scenarios:
    streams: list[list[tuple[str, str, int, int, Edge]]] = [[] for _ in range(5)]
    for t in range(5):
      ev, loop_done = streams[t], {}
      def walk(l:Loop|When, ep:int):
        for i, x in enumerate(l.body):
          if not risc_in(t, x): continue
          for e in by_wait.get((l, i, t), ()):
            if e in sem: ev.append(("w", "s", sem[e], 1, e))
            elif e in progress:
              st_, rk = progress[e]; ev.append(("w", "c", ctr[e], ep * st_ + rk, e))
            else: ev.append(("w", "c", ctr[e], ep + 1 - e.lag, e))
          if isinstance(x, (Loop, When)):
            n = trips_for(x, asgn, zset)
            bep = loop_done.get(x, 0)
            for it in range(n): walk(x, bep + it)
            loop_done[x] = bep + n
          seen_c: set[int] = set()
          for e in by_post.get((l, i, t), ()):
            if e in sem: ev.append(("p", "s", sem[e], 1, e))
            elif (addr := ctr[e]) not in seen_c:
              seen_c.add(addr)
              if e in progress:
                st_, rk = progress[e]; ev.append(("p", "c", addr, ep * st_ + rk, e))
              else: ev.append(("p", "c", addr, ep + 1, e))
      walk(root, 0)

    sem_v = {s: sem_init.get(s, 0) for s in set(sem.values())}
    ctr_v: dict[int, int] = {}
    pc = [0] * 5
    while True:
      progressed = False
      for t in range(5):
        st = streams[t]
        while pc[t] < len(st):
          kind, res, rid, val, e = st[pc[t]]
          if kind == "p":
            if res == "s":
              sem_v[rid] = sem_v.get(rid, 0) + 1
              if sem_v[rid] > 15: raise CompileError(f"TT sync overflow in {name} ({label}): sem{rid} > 15 on {e.name}")
            else: ctr_v[rid] = max(ctr_v.get(rid, 0), val)
            pc[t] += 1; progressed = True
          else:
            ready = sem_v.get(rid, 0) >= val if res == "s" else ctr_v.get(rid, 0) >= val
            if not ready: break
            if res == "s": sem_v[rid] -= val
            pc[t] += 1; progressed = True
      if not progressed: break
    if any(pc[t] < len(streams[t]) for t in range(5)):
      stuck = [f"  {RISC_NAMES[t]} blocked on {'sem'+str(rid) if res=='s' else hex(rid)} from {RISC_NAMES[e.p]} ({e.name}, lag={e.lag})"
               for t in range(5) if pc[t] < len(streams[t]) for _, res, rid, _, e in (streams[t][pc[t]],)]
      raise CompileError(f"TT sync deadlock in {name} ({label}):\n" + "\n".join(stuck))
    for s, v in sem_v.items():
      if v != sem_init.get(s, 0):
        raise CompileError(f"TT sync semaphore imbalance in {name} ({label}): sem{s} ended at {v}, expected {sem_init.get(s, 0)}")
