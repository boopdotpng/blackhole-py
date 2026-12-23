"""Placement, synchronization and firmware control storage shared by the five RISCs."""
from __future__ import annotations
from collections import Counter as Counts
from dataclasses import replace
from typing import Any, cast
from tinybh.helpers import prod, round_up
from tinybh.hw.program import CTRL_MAX, KERNEL_CTRL, L1_END
from tinybh.kernel.ir import (Atomic, Barrier, BRISC, Copy, Gather, Group, Kernel, LINK, Loop, MATH, NCRISC, PACK,
                              Pack, Send, SfpMacro, Sfpu, Stmt, UNPACK, Unpack, When, bind_ssa, resolve_lowering)
from tinybh.kernel.lregs import lregs_of
from tinybh.kernel.place import (CompileError, PlacedBuf, around, check, check_dst, collect_bufs, lower_fills, node_trips, normalize_core_whens,
                                 place_dst, place_l1, reuse_dst, seed_dst_validity)
from tinybh.kernel.order import verify_order
from tinybh.kernel.protocol import SendPlan, lower_schedule, verify_lowering
from tinybh.kernel.stream import STREAM_BYTES, STREAM_MAX_DIMS, Share
from tinybh.kernel.sym import Const, Sym, Var, sym
from tinybh.kernel.sync import (Counter, Edge, color_semaphores, compute_edges, reduce_edges, stmt_riscs, verify_sync,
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
    lower_fills(self.root)
    self.seeded = seed_dst_validity(self.root)
    self.resolved = resolve_lowering(self.name, self.root.body)
    # Aliasing and synthesized writes change the SSA graph. Project this
    # graph onto the five programs so every step retains its exact values.
    self.bindings = bind_ssa(self.root.body, retain_regions=True)
    self.bufs = collect_bufs(self.root, self.cores)
    place_dst(self.root, self.bufs)
    if bad_zeros := check_dst(self.root, self.bufs):
      z = next(iter(bad_zeros))
      raise CompileError(f"TT: SFPU reads unmaterialized ZEROACC rows in {z.dst.render()}")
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
            # Remote completion and credit retirement also read this word
            # *after* its final increment, including on zero-trip exits.
            self.count_bounds[x] = visits * node_trips(x)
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
        self._warn(f"{pb.buf.label} has stages=1 inside {trips}-trip loop (serializes DMA and Tensix). Omit stages or use stages=2..8")

    at = self._sync()
    at = self._collectives(at)
    verify_sync(self.root, self.es, self.sem, self.ctr, self.progress, self.sem_init, self.name, self.cores)
    self.schedules = lower_schedule(self)
    verify_lowering(self, self.schedules)
    verify_order(self.root, self.bufs, self.es, self.name)
    self._exchange(self._streams(at))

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
    self.shares: dict[Copy, Share] = {}
    self.sends: dict[Copy, SendPlan] = {}
    self.sent: dict[Stmt, int] = {}
    self.publish: dict[Copy, int] = {}
    writers = Counts(b for s in self.path for b in s.writes)
    for e,addr in self.ctr.items():
      s = e.path[-1].body[e.at_p]
      if isinstance(s,Copy) and e.ring is self.bufs[s.local.buf if s.dma else s.dst.buf] and e not in self.progress:
        if s.route is None or self.path[s] == e.ring.path and writers[s.dst.buf] == 1:
          self.publish[s] = addr

    for s, path in self.path.items():
      if not isinstance(s,(Copy,Barrier)): continue
      trips = prod(node_trips(l) for l in path)
      if isinstance(s,Copy) and isinstance(s.route,Group) and s.src.buf.dram:
        b = self.bufs[s.dst.buf]
        check(trips < 2**31 and ((trips+b.depth-1)//b.depth) * (s.route.n.vmax-1) < 2**31, "multicast credit overflow")
        prior = self._prior(s)
        credits, at = at, at + 16*b.depth
        ready = None
        if prior and all(u is not b.buf and prod(node_trips(l) for l in around(self.root, u, b.buf)) == 1 for u in prior):
          ready, at = at, at + 16
        self.shares[s] = Share(credits, self.publish.get(s), bool(prior), ready, trips > 1 or bool(prior))
      elif isinstance(s.route,Group):
        check(trips * max(1, s.route.n.vmax-1) < 2**31, "group counter overflow")
        self.sent[s], at = at, at + (48 if isinstance(s,Barrier) else 32)
      elif isinstance(s.route,Gather):
        self.sent[s], at = at, at + 16
      elif isinstance(s.route,Send):
        check(trips < 2**31, "Send counter overflow")
        b, epoch = self.bufs[s.dst.buf], self.epoch(path,NCRISC)
        varying = any(v.kind == "loop" for v in (s.route.to.vars() | s.route.frm.vars()))
        publish = s in self.publish and not varying and not any(x is not b and x.overlaps(b) for x in self.bufs.values())
        if publish: arrival = self.publish[s]
        else: arrival, at = at, at + 16
        # A changing peer may have missed earlier rounds. Give each round a fresh line.
        self.sends[s] = SendPlan(Counter(arrival,epoch+1), at, varying, publish)
        at += 16 * (trips if varying else 1)
    return at

  def _streams(self, at):
    # Allocate exactly the largest descriptor array on each mover.
    self.streams, self.stream_args, self.stream_dims = {}, {}, {}
    def batches(steps):
      for k in steps:
        if k.streams:
          if isinstance(k.node,Loop): self.streams[k.node,t] = k.streams
          yield k.streams
        yield from batches(k.body)
    for t in (BRISC,NCRISC):
      arrays = list(batches(self.schedules[t].body))
      if not arrays: continue
      n = max(map(len,arrays))
      self.stream_args[t] = round_up(at,16)
      at = self.stream_args[t] + n * STREAM_BYTES
      if any(len(s.merged) > 1 and any(not isinstance(d,Const) for d,_ in s.merged) for a in arrays for s in a):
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
        check(self.rounds < 2**31, "exchange round counter overflow")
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

  def _prior(self, s:Copy):
    buf = self.bufs[s.dst.buf]
    prior = set()
    for op in self.path:
      if op is s: break
      prior.update(u for u in (*op.reads, *op.writes) if u is buf.buf or u.l1 and buf.overlaps(self.bufs[u]))
    return prior
