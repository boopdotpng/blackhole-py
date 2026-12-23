"""Prove that no two RISCs can race. Independent of how sync.py chose its waits.

The schedule is executed abstractly, in program order. Each use of some storage becomes a token. For every RISC we keep
the tokens it cannot be sure have finished. A post carries its sender's view, and a wait removes what the matching post
had seen. Touching storage with an unseen conflicting token is a race, whatever the timing on the card.

Loops repeat until the state stops changing, which covers every trip count. Skippable blocks join both outcomes.
Together with verify_sync (every wait has an earlier post or a credit) this rules out stale data and deadlock on a core.
"""
from __future__ import annotations
from collections import defaultdict
from functools import cache
from tinybh.kernel.ir import BRISC, Copy, RISC_NAMES, Scope, SfpMacro, Sfpu, iter_stmts
from tinybh.kernel.place import CompileError, PlacedBuf, stmt_bufs
from tinybh.kernel.sync import BankTransport, Channel, _apart, dst_ports, exclusive, updated_dram

def verify_order(root:Scope, bufs:dict, channels:list[Channel], name:str=""):
  es = [ch for ch in channels if not isinstance(ch.transport, BankTransport)]
  prog = iter_stmts(root.body)
  items = [p for p in bufs.values() if any(p.buf in stmt_bufs(s) for s in prog)] + [PlacedBuf(b, (root,)) for b in updated_dram(prog)]
  touches = {s:[p for p in items if p.buf in stmt_bufs(s) or p.buf.dram and isinstance(s, Copy) and p.buf in (s.src.buf, s.dst.buf)] for s in prog}
  loops:dict = {}
  def nest(body, path):
    for s in body:
      if isinstance(s, Scope): nest(s.body, (*path, s) if s.is_loop and s.trips > 1 else path)
      else: loops[s] = path if isinstance(s, Copy) and s.dma else ()
  nest(root.body, ())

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

  def visit(l, st, path):
    for keep,to,far in advance(l):
      st = st & keep | sum_or(st >> d & to for d in range(1, far+1))
    for p in turning[l]:
      # The next iteration moves on to another slot.
      start, size = ring[p]
      whole, first = ((1 << size*(p.depth+1))-1 << start)*EVERY, ((1 << size)-1 << start)*EVERY
      old = st & whole
      st = st & ~whole | old << size & whole | (old >> size*p.depth & first) << size
    for i,x in enumerate(l.body):
      for e in waits.get((l,i), ()): st &= ~((FULL & ~get(st, field[e]+max(0, e.lag-1))) << W*e.c)
      if isinstance(x, Scope): st = block(x, st, (*path, x))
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

  def sum_or(masks):
    out = 0
    for m in masks: out |= m
    return out

  def block(l:Scope, st, path):
    total = l.trips
    least = 0 if l.may_skip else 1 if l.is_guard or not isinstance(l.n, int) else l.n
    done, seen = 0 if least else st, st
    for n in range(1, total+1):
      before = st
      if n > 40: st |= seen  # iterations settle quickly. If not, widen until they must
      seen = st
      st = visit(l, st, path)
      if n >= least or st == before: done |= st
      if st == before: break
    return done

  # An initial credit is a post from before anything happened.
  visit(root, 0, (root,))
