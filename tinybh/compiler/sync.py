"""Inter-RISC dependencies, Dst write-port arbitration and semaphore allocation."""
from __future__ import annotations
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Callable, cast
from tinybh.dtype import AddrSpace
from tinybh.helpers import prod
from tinybh.compiler import MATH, UNPACK
from tinybh.compiler.tensix import code
from tinybh.hw import tensix as tt
from tinybh.ir.ops import UOp
from tinybh.compiler.tile import check, max_trips, Op, Loop, ops, statements, Buf, around, may_skip, interleaved, base, offset, Affine, runs, extent

def check_dram(path:dict[Op,tuple[Loop,...]], edges:list[Edge], name:str):
  """Warn about loop-carried dependencies between independent DMA queues."""
  def layout(view, loops):
    # Ignore the names of inner loops when the load and store tile the same region.
    a = Affine.of(offset(view))
    axes = [(max_trips(l.n), a.pop(l.r, 0)) for l in loops if max_trips(l.n) > 1]
    if any(t is not None and t.ranges for t in a): return None
    span = 1
    for n,step in sorted(axes + runs(view), key=lambda item: abs(item[1])):
      if n > 1 and abs(step) < span: return None
      span += (n-1)*abs(step)
    return a, axes, runs(view)
  writes = [(o,loops) for o,loops in path.items() if o.kind == "write"]
  if not writes: return
  for op,loops in path.items():
    if op.kind != "read": continue
    src = op.args[0]
    for w,other in writes:
      if base(w.out) is not base(src): continue
      if not any(l in other and max_trips(l.n) > 1 for l in loops): continue
      # A depth-one ring can already tie the next DMA read to write completion.
      if any(e.lag == 1 and e.path[-1].body[e.at_p] is w and e.path[-1].body[e.at_c] is op for e in edges): continue
      x,y = offset(src),offset(w.out)
      if (x.vmax-y.vmin)*src.dtype.itemsize + extent(src) <= 0 or (y.vmax-x.vmin)*src.dtype.itemsize + extent(w.out) <= 0: continue
      if (read:=layout(src,loops)) is not None and read == layout(w.out,other): continue
      warnings.warn(f"{name}: BRISC reads and NCRISC writes DRAM parameter {base(src).arg.slot} "
                    "in one loop. Use disjoint ranges or separate launches to order overlapping accesses.", RuntimeWarning, stacklevel=2)
      break

# ***** sync *****

@dataclass(frozen=True, eq=False)
class Edge:
  """`post` by p after item `at_p` of the last loop of path, `wait` by c before item `at_c`. The nth wait takes post n - lag. sem: a semaphore,
  not a counter in L1"""
  name: str
  p: int
  c: int
  at_p: int
  at_c: int
  path: tuple[Loop, ...]
  lag: int = 0
  sem: bool = False
  ring: Buf|None = None

@dataclass(frozen=True)
class Use:
  """An item of a loop, or a run of them, as whoever needs the same thing before or after sees it: the RISCs that have it first and last, each with
  the item where it does. whose: the first and the last buffer in it. through: it may not run, and then nobody in it passes on what came before"""
  first: tuple[tuple[int, int], ...]
  last: tuple[tuple[int, int], ...]
  whose: tuple[Any, Any] = (None, None)
  through: bool = False
def pass_on(uses:list[Use], again:bool) -> Iterator[tuple[int, int, int, int, bool]]:
  """The hand-overs from each use to the next, and past one that may not run to those after it: who posts after which item, who waits before which,
  and whether that is in the next iteration, of a loop that has one"""
  for n,a in enumerate(uses):
    for m,z in enumerate(uses[n+1:] + (uses[:n+1] if again else [])):
      if a.whose[1] is None or a.whose[1] is not z.whose[0]:
        yield from ((p, c, at_p, at_c, n+1+m >= len(uses)) for p,at_p in a.last for c,at_c in z.first if p != c)
      if not z.through: break

def edges(root:Loop, bufs:dict[UOp, Buf], apart:Callable[[tuple[Loop, ...], Buf, Buf], bool]) -> list[Edge]:
  ret:list[Edge] = []
  for u,b in bufs.items():
    loop = b.path[-1]
    def chain(l:Loop, path:tuple[Loop, ...], lag:int) -> tuple[tuple[int, ...], tuple[int, ...]]:
      """Hands b on along its uses in l, and in the loops in there. Returns the RISCs that have it first and last"""
      uses, r_first, r_last = list[Use](), dict[int, int](), dict[int, int]()
      def flush_reads():
        if r_first:
          uses.append(Use(tuple(r_first.items()), tuple(r_last.items())))
          r_first.clear(); r_last.clear()
      for i,x in enumerate(l.body):
        if not (riscs:=list(dict.fromkeys(o.risc for o in ops(x) if u in o.uses))): continue
        # Concurrent pure readers of an L1 buffer all wait on the write, never on each other.
        if b.l1 and not any(u in o.writes for o in ops(x)):
          for r in riscs:
            r_first.setdefault(r, i)
            r_last[r] = i
          continue
        flush_reads()
        # one RISC waits before the loop it uses b in and posts after it, whether that runs or not
        first, last = ((riscs[0],), (riscs[0],)) if len(riscs) == 1 else chain(cast(Loop, x), (*path, cast(Loop, x)), 1)
        uses.append(Use(tuple((r, i) for r in first), tuple((r, i) for r in last), through=first != last and may_skip(x)))
      flush_reads()
      # in the loops further in b keeps its slot, so there the first waits for the last of the iteration before
      again = max_trips(l.n) > 1 if l is not loop else prod(max_trips(x.n) for x in b.path) > b.depth
      ret.extend(Edge(b.name, p, c, at_p, at_c, path, lag if nxt else 0, not b.l1, b) for p,c,at_p,at_c,nxt in pass_on(uses, again))
      return (tuple(dict.fromkeys(r for r,_ in uses[0].first)), tuple(dict.fromkeys(r for r,_ in uses[-1].last))) if uses else ((), ())
    chain(loop, b.path, b.depth)
    # by item the RISC that writes, by RISC the items where it uses the buffer, and where it loads scalars from it
    writes, used, loads = dict[int, int](), dict[int, list[int]](), dict[int, list[int]]()
    for i,x in enumerate(loop.body):
      riscs = list(dict.fromkeys(o.risc for o in ops(x) if u in o.uses))
      writes.update((i, o.risc) for o in ops(x) if u in o.writes)
      for r in riscs: used.setdefault(r, []).append(i)
      for r in sorted({o.risc for o in ops(x) if u in o.loads}): loads.setdefault(r, []).append(i)
      check(not (i in writes and any(i in at for at in loads.values())),
            f"{b.name} is written and its scalars are loaded in an inner loop, and it's also used outside that: use a second buffer there, at the "
            "same place if it holds the same data")
    # RISCs that load scalars do so at the same time: each waits for the write, and the next write for each. No edge where the chain has one
    for r,at in sorted(loads.items()):
      check(b.is_param or not writes or min(at) > min(writes), f"a scalar of {b.name} is loaded before it's written")
      if b.is_param and writes and (early:=[i for i in at if i < min(writes)]):
        first_w = min(writes)
        if writes[first_w] != r and not any(early[-1] <= i < first_w for i in used.get(r, ())):
          ret.append(Edge(b.name, r, writes[first_w], early[-1], first_w, b.path, 0, False, b))
      for w,nxt in zip(sorted(writes), [*sorted(writes)[1:], None]):
        if not (mine:=[i for i in at if w < i and (nxt is None or i < nxt)]): continue
        if writes[w] == r or not any(w < i <= mine[0] for i in used.get(r, ())):
          ret.append(Edge(b.name, writes[w], r, w, mine[0], b.path, 0, False, b))
        to = min(writes) if nxt is None else nxt
        if writes[to] == r or any(mine[-1] <= i and (nxt is None or i < nxt) for i in used.get(r, ())): continue
        if nxt is not None or prod(max_trips(l.n) for l in b.path) > b.depth:
          ret.append(Edge(b.name, r, writes[to], mine[-1], to, b.path, 0 if nxt is not None else b.depth, False, b))
  # buffers in the same place: all of the earlier one's use, then the later one's. Those in Dst may also take turns, see check_dst
  seen:list[tuple[Buf, Buf]] = []
  bs = sorted(bufs.values(), key=lambda b: min(i for i,o in enumerate(ops(root)) if b.u in o.bufs))
  for j,y in enumerate(bs):
    for x in reversed(bs[:j]):
      if not x.overlaps(y): continue
      transitive = any(a is x and any(c is z and d is y for c,d in seen) for a,z in seen)
      path = around(root, x.u, y.u)
      if interleaved(root, x.u, y.u):
        if transitive: continue
        slots = [min(b.depth, prod(max_trips(l.n) for l in b.path)) for b in (x, y)]  # that are ever used
        check(not x.l1 and (slots == [1, 1] or x.path == y.path and x.depth == y.depth),
              f"{x.name} and {y.name} overlap and are in use at the same time" + ("" if x.l1 else ": to take turns both need a depth of 1"))
        def turns(l:Loop, path:tuple[Loop, ...], x:Buf=x, y:Buf=y) -> Use:
          """Hands the place on wherever its user changes in l, and in the loops in there. Returns l as a use of it"""
          uses = list[Use]()
          for i,z in enumerate(l.body):
            if not (mine:=[(b.u, o.risc) for o in ops(z) for b in (x, y) if b.u in o.uses]): continue
            if len({b for b,_ in mine}) > 1 and isinstance(z, Loop):
              inner = turns(z, (*path, z))
              use = Use(((inner.first[0][0], i),), ((inner.last[0][0], i),), inner.whose, may_skip(z))
            else: use = Use(((mine[0][1], i),), ((mine[-1][1], i),), (mine[0][0], mine[-1][0]))
            uses.append(use)
          lag = x.depth if x.path == y.path == path else 1
          ret.extend(Edge(f"{x.name} / {y.name}", p, c, at_p, at_c, path, lag if nxt else 0, True)
                     for p,c,at_p,at_c,nxt in pass_on(uses, prod(max_trips(q.n) for q in (path if lag > 1 else path[-1:])) > lag))
          return Use(uses[0].first, uses[-1].last, (uses[0].whose[0], uses[-1].whose[1]))
        turns(path[-1], path)
        continue
      if not transitive: seen.append((x, y))
      def ends(b:Buf, last:bool) -> list[tuple[int, int]]:
        """The RISCs at that end of the buffer's chain, and those that load scalars there, each with its item"""
        acc = [(i, o) for i,z in enumerate(path[-1].body) for o in ops(z) if b.u in o.bufs][::-1 if last else 1]
        written = next((n for n,(_,o) in enumerate(acc) if b.u in o.writes), len(acc))
        end_uses = sorted({o.risc for _,o in acc[:written] if b.u in o.uses}) if b.l1 and written else [o.risc for _,o in acc if b.u in o.uses][:1]
        riscs = dict.fromkeys(end_uses + sorted({o.risc for _,o in acc[:written] if b.u in o.loads}))
        return [(r, next(i for i,o in acc if o.risc == r)) for r in riscs]
      same = x.path == y.path == path and x.depth == y.depth
      # Forward (lag=0) chains transitively through an intermediate buffer z, but the wrap-around return edge
      # (y -> x, lag>0) must still reach the earliest overlapping buffer x before the next iteration overwrites y.
      pairs = ((y, x, x.depth if same else 1),) if transitive else ((x, y, 0), (y, x, x.depth if same else 1))
      for a,z,lag in pairs:
        if lag and apart(path, x, y) or prod(max_trips(l.n) for l in path) <= lag: continue
        ret += [Edge(f"{x.name} / {y.name}", p, c, at_p, at_c, path, lag, same and not x.l1)
                for p,at_p in ends(a, True) for c,at_c in ends(z, False) if p != c]
  return ret

def implied(e:Edge, o:Edge) -> bool:
  """Whether c, once it's through with o, knows that what e stands for is done: o is a later post, for an earlier wait"""
  return (o.p, o.c) == (e.p, e.c) and o.path[-1] is e.path[-1] and o.at_p >= e.at_p and (o.lag < e.lag or o.lag == e.lag and o.at_c <= e.at_c)
def write_port(root:Loop, es:list[Edge]) -> list[Edge]:
  """What keeps the unpacks to Dst and the FPU's writes, ZEROACC too, apart: they share a path into it, and two in the same cycle corrupt each
  other whichever rows or half they are for (Dst.md)"""
  ret:list[Edge] = []
  def user(o:Op) -> int|None:
    fpu = o.kind in ("mvmul", "elw", "zero", "bcast", "srca") or o.kind == "raw" and o.risc == MATH and any(
      isinstance(w, tt.Tensix) and w.unit & tt.Wait.MATH for w in (*map(tt.decode, o.code.words), *map(code, statements(o.args))))
    to_dst = o.kind == "todst" or o.kind == "raw" and o.risc == UNPACK and any(w.addrspace is AddrSpace.REG for w in o.writes)
    return MATH if fpu else UNPACK if to_dst else None
  def go(l:Loop, path:tuple[Loop, ...]) -> tuple[int, int]|None:
    """The first and the last to use it in l"""
    uses = list[Use]()
    for i,x in enumerate(l.body):
      if (u:=go(x, (*path, x)) if isinstance(x, Loop) else None if (r:=user(x)) is None else (r, r)) is not None:
        uses.append(Use(((u[0], i),), ((u[1], i),), through=u[0] != u[1] and may_skip(x)))
    for p,c,at_p,at_c,nxt in pass_on(uses, max_trips(l.n) > 1):
      e = Edge("Dst's write port", p, c, at_p, at_c, path, int(nxt), True)
      if not any(implied(e, o) for o in (*es, *ret)): ret.append(e)
    return (uses[0].first[0][0], uses[-1].last[0][0]) if uses else None
  go(root, (root,))
  return ret
def semaphores(root:Loop, es:list[Edge]) -> list[list[Edge]]:
  """The hand-overs each semaphore counts: one each if there are enough. Else those from one RISC to another take turns on one where both see them
  in the same order, as the nth wait is then for the nth post, and where it never has to hold more than its 15. Leaves out what others imply"""
  if len(es) <= 8: return [[e] for e in es]
  for e in list(es):
    if any(implied(e, o) for o in es if o is not e): es.remove(e)
  groups = [[e] for e in es]
  def at(e:Edge, post:bool) -> tuple[float, ...]:
    return (*(p.body.index(l) for p,l in zip(e.path, e.path[1:])), e.at_p + .5 if post else e.at_c - .5)
  def events(r:int, l:Loop) -> list[tuple[Edge, bool]]:
    """r's posts and waits in order. As a hand-over lags by at most 2, three times around a loop show all there is"""
    once = [ev for i,x in enumerate(l.body) for ev in (*((e, False) for e in es if e.c == r and e.path[-1] is l and e.at_c == i),
                                                       *(events(r, x) if isinstance(x, Loop) else ()),
                                                       *((e, True) for e in es if e.p == r and e.path[-1] is l and e.at_p == i))]
    return once * min(max_trips(l.n), 3)
  held = dict[Edge, list[int]]()  # the most posts of each that are waiting, for every place its consumer can be in
  for p,c in {(e.p, e.c) for e in es}:
    ahead, behind, x = events(p, root), events(c, root), 0
    posted, waited, held_ = dict.fromkeys(es, 0), dict.fromkeys(es, 0), {e:[0] for e in es if (e.p, e.c) == (p, c)}
    for y in range(len(behind)+1):
      # as far as p gets without c
      while x < len(ahead) and (ahead[x][1] or ahead[x][0].p != c or waited[ahead[x][0]] - ahead[x][0].lag < posted[ahead[x][0]]):
        if (e:=ahead[x][0]) in held_ and ahead[x][1]: held_[e][-1] += 1
        elif not ahead[x][1]: waited[e] += 1
        x += 1
      if y == len(behind): break
      e, post = behind[y]
      for v in held_.values(): v.append(v[-1])
      if post: posted[e] += 1
      elif e in held_: held_[e][-1] -= 1
    held.update(held_)
  for across in (False, True):  # hand-overs of one loop first: of several, the credits are those of the loop with the fewest
    if len(groups) <= 8: break
    groups = []
    for e in sorted(es, key=lambda e: (at(e, True), at(e, False))):
      for g in groups:
        if (g[0].p, g[0].c, g[0].lag) == (e.p, e.c, e.lag) and (across or g[0].path[-1] is e.path[-1]) and \
           all(at(o, False) <= at(e, False) for o in g) and max(map(sum, zip(*(held[o] for o in (*g, e))))) + e.lag*(len(g)+1) <= 15:
          g.append(e)
          break
      else: groups.append([e])
  return groups
