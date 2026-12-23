"""Placement, synchronization and firmware control storage shared by the five RISCs."""
from __future__ import annotations
from collections import Counter
from dataclasses import replace
from typing import Any, cast
from tinybh.dtype import AddrSpace
from tinybh.helpers import prod, round_up
from tinybh.hw.program import CTRL_MAX, KERNEL_CTRL, L1_END
from tinybh.kernel.ir import (Atomic, Barrier, BRISC, Copy, Gather, Group, Kernel, LINK, Loop, MATH, NCRISC, PACK,
                              Pack, Send, SfpMacro, Sfpu, Stmt, UNPACK, Unpack, When)
from tinybh.kernel.lregs import lregs_of
from tinybh.kernel.place import (CompileError, PlacedBuf, around, check, check_dst, collect_bufs, node_trips, normalize_core_whens,
                                 place_dst, place_l1, reuse_dst, seed_dst_validity)
from tinybh.kernel.stream import STREAM_BYTES, STREAM_MAX_DIMS, Stream, loop_streams
from tinybh.kernel.sym import Const, Sym, Var, sym
from tinybh.kernel.sync import (Edge, color_semaphores, compute_edges, reduce_edges, stmt_riscs, verify_sfpu_overlap, verify_sync,
                                write_port_edges)
from tinybh.kernel.view import Buf, View

NAMES = {UNPACK: "TRISC0 unpack", MATH: "TRISC1 math", PACK: "TRISC2 pack", BRISC: "BRISC", NCRISC: "NCRISC"}

def _kernarg_offsets(params:tuple[Buf|Var, ...]) -> dict[int, int]:
  offs, off = {}, 0
  for p in sorted(params, key=lambda x: x.slot):
    sz = 8 if isinstance(p, Buf) else 4
    offs[p.slot] = off = round_up(off, sz)
    off += sz
  return offs

class KernelPlan:
  """Verify the schedule once. Only L1 placement and its sync edges depend on image size."""
  def __init__(self, kernel:Kernel, *, l1_limit:int|tuple[int,...]=L1_END):
    self.kernel = kernel
    self.name = kernel.name
    self.cores_sym = sym(kernel.cores)
    self.cores = int(self.cores_sym.vmax)
    self.kernargs = _kernarg_offsets(kernel.params)
    self.warnings: list[str] = []
    self.arrivals: dict[Copy, Sym] = {}
    nodes = normalize_core_whens(kernel.schedule(arrivals=self.arrivals), self.cores)
    self.root = Loop(Var("__kernel__", 0, 0, "loop"), 1, reuse_dst(nodes))

    # ZEROACC invalidates rows. Only materialized rows can feed the SFPU.
    self.seeded = seed_dst_validity(self.root)
    self.bufs = collect_bufs(self.root, self.cores)
    place_dst(self.root, self.bufs)
    if bad_zeros := check_dst(self.root, self.bufs):
      z = next(iter(bad_zeros))
      raise CompileError(f"TT: empty({z.dst.render()}) is ZEROACC. Materialize it with D(0.0, ...) before SFPU use")
    self.l1_limit = l1_limit
    self._index_schedule()
    self._place(l1_limit)

  def _index_schedule(self):
    # Paths & varying-bound loop counters
    self.path: dict[Stmt, tuple[Loop|When, ...]] = {}
    self.count_bounds, self.riscs = {}, {}
    def walk(l, path):
      for x in l.body:
        if isinstance(x, (Loop, When)):
          expr = sym(x.n) if isinstance(x, Loop) else x.cond
          if any(v.kind == "loop" for v in expr.vars()):
            visits = prod(node_trips(p) for p in path)
            check(visits * node_trips(x) < 2**31, "loop progress counter overflow")
            self.count_bounds[x] = max(0, visits-1) * node_trips(x)
          walk(x, (*path, x))
        else:
          self.path[x] = path
          self.riscs[x] = set(stmt_riscs(x))
      self.riscs[l] = set().union(*(self.riscs[x] for x in l.body))
    walk(self.root, (self.root,))
    self.counts = {l: KERNEL_CTRL + 32*i for i,l in enumerate(self.count_bounds)}
    self.count_vars: dict[tuple[Loop|When, int], Var] = {}

    self.shared_sfpu = len({s.risc for s in self.path if isinstance(s, (Sfpu, SfpMacro))}) > 1
    self._pinned_lregs: dict[int, set[int]] = {}
    for st in self.path:
      if isinstance(st, Sfpu) and (ls := lregs_of(st.expr)):
        check(not self.shared_sfpu, "explicit LRegs cannot survive an SFPU thread handoff")
        self._pinned_lregs.setdefault(st.thread, set()).update(ls)

    # A direct short unpack leaves the rest of its vector undefined.
    # Do not issue a strided PACR that consumes those rows.
    last = {}
    self.short_unpacks = set()
    for s in self.path:
      if isinstance(s, Pack) and isinstance(last.get(s.src.buf), Unpack): self.short_unpacks.add(s)
      for b in s.writes: last[b] = s

  def _place(self, l1_limit):
    self.warnings.clear()
    for p in self.bufs.values():
      if p.l1 and not p.is_param: p.at, p.depth = -1, p.buf.depth or 0
    self.l1_end = place_l1(self.root, self.bufs, l1_limit=l1_limit, cores=self.cores)
    for pb in self.bufs.values():
      if pb.l1 and not pb.is_param and pb.depth == 1 and pb.buf.depth is not None and (trips := prod(node_trips(l) for l in pb.path)) > 1:
        self._warn(f"{pb.buf.label} has d=1 inside {trips}-trip loop (serializes DMA and Tensix). Omit d or use d=2..8")

    at = self._sync()
    at = self._collectives(at)
    at = self._streams(at)
    self._exchange(at)
    verify_sync(self.root, self.es, self.sem, self.ctr, self.progress, self.sem_init, self.name, self.cores)
    verify_sfpu_overlap(self.root, self.es, self.name)

  def _sync(self):
    # Sync edges & semaphore allocation
    self.es = compute_edges(self.root, self.bufs)
    self.es = reduce_edges(self.es + write_port_edges(self.root, self.es, self.bufs))
    self.sem, self.sem_init = color_semaphores(self.root, self.es, self.cores)
    self.demoted = sum(e.sem and e not in self.sem for e in self.es)
    self.es = [replace(e,sem=False) if e.sem and e not in self.sem else e for e in self.es]

    # L1 counter & progress counter allocation
    self.ctr: dict[Edge, int] = {}
    at = KERNEL_CTRL + 32 * len(self.counts)
    counters: dict[Any, int] = {}
    self.progress: dict[Edge, tuple[int, int]] = {}
    prog_groups: dict[tuple, list[Edge]] = {}
    for e in self.es:
      if e.sem: continue
      if e.p < BRISC and not e.lag and isinstance(e.path[-1], Loop) and (len(e.path) == 1 or e.c < BRISC):
        prog_groups.setdefault((e.p, e.path), []).append(e)
    for grp in prog_groups.values():
      ranks = {at_p: r + 1 for r, at_p in enumerate(sorted({e.at_p for e in grp}))}
      for e in grp: self.progress[e] = (len(ranks), ranks[e.at_p])
    for e in self.es:
      if e.sem: continue
      key = (e.p, e.path) if e in self.progress else ((e.ring, e.p, e.at_p, e.path[-1]) if e.ring is not None else e)
      if key not in counters: counters[key], at = at, at + 16
      self.ctr[e] = counters[key]
    self.zero, at = at, at + 16
    if any(isinstance(s, Copy) and isinstance(s.route, Atomic) for s in self.path): self.atomic, at = at, at + 16

    return at

  def _collectives(self, at):
    self.credits: dict[Stmt, int] = {}
    self.prior = {}
    self.ready: dict[Copy, int] = {}
    self.posts_itself: set[Stmt] = set()
    self.sent: dict[Stmt, int] = {}
    self.sync_send: set[Stmt] = set()
    self.round_credits: set[Stmt] = set()
    writers = Counter(b for s in self.path for b in s.writes)
    def publishes(s, b):
      return self.path[s] == b.path and writers[b.buf] == 1 and any(
        e.ring is b and e.p == s.risc and e.path[-1].body[e.at_p] is s for e in self.ctr)

    for s, path in self.path.items():
      if isinstance(s, Copy) and isinstance(s.route, Group) and s.src.space is AddrSpace.GLOBAL:
        b = self.bufs[s.dst.buf]
        if publishes(s, b): self.posts_itself.add(s)
        # Word 0 of each 16-byte line is a remote atomic counter. Word 1
        # of line 0 is the completion flag when no consumer counter is available.
        self.credits[s], at = at, at + 16*b.depth
        prior = self.prior[s] = self._prior(s)
        if prior and all(u is not b.buf and prod(node_trips(l) for l in around(self.root, u, b.buf)) == 1 for u in prior):
          self.ready[s], at = at, at + 16
        check(((prod(node_trips(l) for l in path)+b.depth-1)//b.depth) * (s.route.n.vmax-1) < 2**31, "multicast credit overflow")

    for s, path in self.path.items():
      if isinstance(s, Barrier) or isinstance(s, Copy) and isinstance(s.route, Group) and s.src.buf.l1:
        check(prod(node_trips(l) for l in path) * max(1, s.route.n.vmax-1) < 2**31, "group counter overflow")
        self.sent[s], at = at, at + (48 if isinstance(s, Barrier) else 32)
      elif isinstance(s, Copy) and isinstance(s.route, Gather):
        self.sent[s], at = at, at + 16
      elif isinstance(s, Copy) and isinstance(s.route, Send):
        b = self.bufs[s.dst.buf]
        rounds = 1
        if any(vr.kind == "loop" for vr in (s.route.to.vars() | s.route.frm.vars())):
          self.round_credits.add(s)
          rounds = prod(node_trips(l) for l in path)
        overlaps = any(x is not b and x.overlaps(b) for x in self.bufs.values())
        if not publishes(s, b) or overlaps or s in self.round_credits: self.sync_send.add(s)
        self.sent[s], at = at, at + 16 * (rounds + int(s in self.sync_send))

    return at

  def _streams(self, at):
    # Size the control area from the same stream descriptors that will be emitted.
    self.streams: dict[tuple[Loop, int], list[Stream]] = {}
    self.stream_args, self.stream_dims = {}, {}
    for t in (BRISC, NCRISC):
      def scan(body, path):
        for x in body:
          if t not in self.riscs[x]: continue
          if isinstance(x, Loop) and (streams := loop_streams(self, x, t, path)):
            self.streams[x,t] = streams
            yield len(streams), any(len(s.merged) > 1 and any(not isinstance(n, Const) for n,_ in s.merged) for s in streams)
          elif isinstance(x, (Loop,When)): yield from scan(x.body, (*path,x))
          elif isinstance(x, Copy) and x.dma: yield 1, False
      sizes = list(scan(self.root.body, (self.root,)))
      if not sizes: continue
      n = max(count for count,_ in sizes)
      self.stream_args[t] = round_up(at,16)
      at = self.stream_args[t] + n * STREAM_BYTES
      if any(dynamic for _,dynamic in sizes):
        self.stream_dims[t] = at
        at += n * STREAM_MAX_DIMS * 8
    return at

  def _exchange(self, at):
    self.exchange_bytes = self.rounds = 0
    for s, path in self.path.items():
      if isinstance(s, Copy) and s.route is LINK:
        check(isinstance(self.cores_sym, Const) and all(isinstance(l, Loop) and isinstance(l.n, int) for l in path),
              "exchange needs fixed cores and unconditional fixed-trip loops")
        n = int(s.dst.nbytes)
        check(n > 0 and n % 64 == 0 and self.exchange_bytes in (0, n), "exchange needs one 64B-multiple size per kernel")
        self.exchange_bytes = n
        self.rounds += prod(int(cast(Loop, l).n) for l in path)
    self.exchange_ctrl = round_up(at, 16)
    self.ctrl = self.exchange_ctrl + (32 if self.exchange_bytes else 0) - KERNEL_CTRL
    check(self.ctrl <= CTRL_MAX, f"too many L1 hand-overs: {self.ctrl}/{CTRL_MAX} bytes")

  def _warn(self, msg:str):
    full = f"WARN {self.name}: {msg}"
    if full not in self.warnings: self.warnings.append(full)

  # A slot and its synchronization counters use the same logical iteration.

  def _count_var(self, l:Loop|When, t:int) -> Var:
    key = (l, t)
    if key not in self.count_vars:
      self.count_vars[key] = Var(f"__cnt_{id(l)}_{t}", 0, self.count_bounds[l], "count", ref=self.counts[l] + 4 * t)
    return self.count_vars[key]

  def epoch(self, path:tuple[Loop|When, ...], t:int) -> Sym:
    n: Sym = Const(0)
    for l in path[1:]:
      if isinstance(l, Loop):
        if l in self.counts: n = self._count_var(l, t) + l.var
        else: n = n * sym(l.n) + l.var
      elif isinstance(l, When) and l in self.counts:
        n = self._count_var(l, t)
    return n

  def slot(self, b:PlacedBuf, t:int) -> Sym:
    n, d = self.epoch(b.path, t), b.depth
    if d == 1 or n == Const(0): return Const(0)
    if n.vmax < d: return n
    return (n & (d - 1)) if (d & (d - 1)) == 0 else (n % d)

  def l1_base(self, b:PlacedBuf) -> Sym:
    if b.is_param: return Var(f"__l1p{b.buf.slot}", 0, L1_END, "param", slot=b.buf.slot)
    return Const(b.at)

  def l1_rel(self, v:View, t:int) -> Sym:
    b = self.bufs[v.buf]
    return v.offset * v.dtype.itemsize + self.slot(b, t) * b.slot_bytes

  def l1_addr(self, v:View, t:int) -> Sym:
    b = self.bufs[v.buf]
    return self.l1_base(b) + self.l1_rel(v, t)

  def _ctr_target(self, e:Edge, t:int, wait:bool=False) -> Sym:
    ep = self.epoch(e.path, t)
    if e in self.progress:
      st_, rk = self.progress[e]
      return ep * st_ + rk
    return ep + (1 - (e.lag if wait else 0))

  def _sync_at(self, scope, i, t):
    # A monotonic producer counter subsumes earlier ranks at the same wait.
    waits, posts = {}, []
    for e in self.es:
      if e.path[-1] is not scope: continue
      if e.p == t and e.at_p == i: posts.append(e)
      if e.c != t or e.at_c != i: continue
      key = self.ctr.get(e, e)
      rank = self.progress.get(e, (1, 1))[1] - e.lag
      if key not in waits or rank > waits[key][0]: waits[key] = rank, e
    return [e for _, e in waits.values()], posts

  def _prior(self, s:Copy):
    buf = self.bufs[s.dst.buf]
    prior = set()
    for op in self.path:
      if op is s: break
      prior.update(u for u in (*op.reads, *op.writes) if u is buf.buf or u.l1 and buf.overlaps(self.bufs[u]))
    return prior
