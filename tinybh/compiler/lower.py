"""Stage A: a kernel (see __init__.py) to one stream of instruction UOps per RISC. Linearize, place, sync, then the instructions of each op.

Sync is one rule. Every buffer is a ring of `depth` slots, Dst halves included. Its epoch is one iteration of the innermost loop around all
its accesses. In an epoch a slot passes along a chain of RISCs, and the last hands it back to the first for the epoch `depth` later. Two
buffers in the same place are a second chain: the later one waits for the earlier. Each hand-over is an Edge, a counted post and wait:
Tensix semaphores between uses of Dst, counters in L1 for the rest. SrcA and SrcB have the hardware's data valid bits. The RISCs that load a
buffer's scalars do so side by side, not in the chain. And whatever they are for, the FPU's writes to Dst and the unpacker's take turns."""
from __future__ import annotations
import itertools, struct
from dataclasses import dataclass, replace
from typing import Any, Callable, cast
from tinybh.dtype import AddrSpace, dtypes
from tinybh.helpers import VIZ, prod, profiling, round_up
from tinybh.hw.debug import debug_enabled
from tinybh.compiler.linearizer import add_control_flow, linearize
from tinybh.compiler.base import Estimates
from tinybh.compiler import rv32
from tinybh.compiler.rv32 import FENCE, RV32Renderer, RVOps, fw_call, mem_ld, mem_st, rodata
from tinybh.compiler import BRISC, GATHER, L2, MATH, NCRISC, PACK, RAW, SCALAR, SEND, SFPMACRO, SHARE, UNPACK, Role, Seq, dstrows as D, load_lreg
from tinybh.compiler.lregs import FMT as SFPU_FMT, Compiled, SFPUError, compile_sfpu, lreg, lregs_of, written as lregs_written
from tinybh.compiler.tensix import SETTLE, code, config, config_dyn, consumed, dyn, lower_trisc, tx
from tinybh.hw import cfg, tensix as tt
from tinybh.hw.program import L1Overflow as L1Overflow, CTRL_MAX, GRID_ROWS, KERNEL_CTRL, PROG_EXCHANGE, PROG_READ_PORTS, Image, kernarg_offsets
from tinybh.ir.ops import AxisType, GroupOp, Ops, PatternMatcher, UOp, graph_rewrite, sint, smin, tracing
from tinybh.ir.uir import render_uir
from tinybh.compiler.tile import (Unsupported, check, written, base, runs, offset, extent, l1_ref, stripped, refs, num, const, mul, plus, nbytes, evaluate,
                                  max_trips, prod_n, Affine, Op, Loop, raw_words, ops, operand, fill, statements, build, Buf, around, may_skip, passed_in, FMT_NAME, VIEWS)
from tinybh.compiler.sync import check_dram, edges, Edge, write_port, semaphores
from tinybh.compiler.place import place_dst, check_dst, place_l1
from tinybh.hw.disasm import print_program, listing

NAMES = {BRISC: "BRISC", NCRISC: "NCRISC", UNPACK: "TRISC0 unpack", MATH: "TRISC1 math", PACK: "TRISC2 pack"}
FW_SHARE, FW_STREAM = cfg.FW_SHARE, cfg.FW_STREAM
S = tt.Stall

# ***** instructions *****

class Loops:
  """Makes the loops of a program that its author didn't write, numbered apart from theirs"""
  def __init__(self): self.ids = itertools.count(1 << 20)
  def gate(self, cond:UOp, body:list[UOp]) -> list[UOp]:
    if (c:=const(cond)) is not None: return body if c else []
    r = UOp.range(cond.cast(dtypes.int), next(self.ids), AxisType.IF, dtype=dtypes.int)
    return [r, *body, UOp(Ops.NOOP).end(r)]
  def loop(self, n:int|UOp, body:Callable[[UOp], list[UOp]]) -> list[UOp]:
    if isinstance(n, int) and n <= 0: return []
    r = UOp.range(n, next(self.ids), dtype=dtypes.int)
    return [r, *body(r), UOp(Ops.NOOP).end(r)]
def ptr(slot:int) -> UOp: return UOp.ins(RVOps.ADDI, (rv32.S0, UOp.cconst(slot, dtypes.int32)), dtypes.uint32)

class Lower(Loops):
  def __init__(self, sink:UOp, params:tuple[UOp, ...]):
    super().__init__()
    self.name = sink.arg.name
    self.cores_uop = next(u.src[0] for u in sink.src if u.op is Ops.SPECIAL and u.arg == "cores")
    self.cores = int(self.cores_uop.vmax)
    self.structured = sink.src[0].op is Ops.LINEAR
    self.ordered = list(sink.src[0].src) if self.structured else linearize(add_control_flow(sink))
    self.stores = dict[Op,UOp]()
    stores = [u for u in self.ordered if u.op is Ops.STORE]
    lines = dict(zip(stores, sink.arg.lines)) if len(stores) == len(sink.arg.lines) else {}
    self.root, self.kernargs = build(self.ordered, self.stores, lines, self.structured), kernarg_offsets(params)
    self.lines = {o:lines.get(u) for o,u in self.stores.items()}
    self.bufs:dict[UOp, Buf] = {}
    for o in ops(self.root):
      for u in (*o.reads, *o.writes, *(base(x.src[1]) for x in o.scalars)):
        if u not in self.bufs: self.bufs[u] = Buf(u, around(self.root, u))
    place_dst(self.root, self.bufs)
    while more:=check_dst(self.root, self.bufs, self.lines):
      for o in more: o.__dict__.update(fill(o.out, 0).__dict__)
    self.l1_end = place_l1(self.root, self.bufs)
    self.path:dict[Op, tuple[Loop, ...]] = {}
    self.counts, self.lds = dict[Loop, int](), dict[UOp, UOp]()
    self.t = 0  # the RISC whose stream is being made
    self.has_refs = any(l1_ref(u) for u in sink.toposort())
    varying = list[Loop]()  # loops around a buffer's epoch whose trip count isn't the same each time they run
    def walk(l:Loop, path:tuple[Loop, ...]):
      for x in l.body:
        if isinstance(x, Loop):
          if isinstance(x.n, UOp) and (x.n.ranges or any(len(self.bufs[s.src[1]].path) > 1 for s in refs(x.n))): varying.append(x)
          walk(x, (*path, x))
        else: self.path[x] = path
    walk(self.root, (self.root,))
    self.check_loads()
    # each RISC counts their iterations in a word of its own, 32 bytes a loop
    self.counts = {l:KERNEL_CTRL + 32*i for i,l in enumerate(l for l in varying if any(l in path for path in
                   (*(b.path for b in self.bufs.values()), *(passed_in(b.path[-1], b.u) for b in self.bufs.values() if b.l1),
                    *(self.path[o] for o in self.path if isinstance(o.code, (SHARE, SEND, GATHER))))))}
    self.es = edges(self.root, self.bufs, self.apart)
    check_dram(self.path, self.es, self.name)
    self.es += write_port(self.root, self.es)
    self.check_lregs()
    self.check_groups()
    # L1 counters 16 B apart, then a line that stays 0, each multicast's count of what landed and its credits, and the argument of a FW_STREAM
    # for BRISC and NCRISC
    groups = semaphores(self.root, [e for e in self.es if e.sem])
    self.es = [e for e in self.es if not e.sem or any(e in g for g in groups)]
    # there are 8 semaphores. The rarest of more hand-overs take a counter in L1, for which the RISCs wait themselves, if they can tell its epoch
    def often(g:list[Edge]) -> int: return sum(prod(max_trips(l.n) for l in e.path) for e in g)
    able = sorted((g for g in groups if not any(l in varying and l not in self.counts for e in g for l in e.path)), key=often)
    for g in able[:max(0, len(groups) - 8)]:
      groups.remove(g)
      self.es = [replace(e, sem=False) if e in g else e for e in self.es]
    check(len(groups) <= 8, f"{sum(map(len, groups))} Dst hand-overs in {len(groups)} different orders, the hardware has 8 semaphores")
    self.sem = {e:i for i,g in enumerate(groups) for e in g}
    self.ctr, at = dict[Edge, int](), KERNEL_CTRL + 32*len(self.counts)
    # Each TRISC producer publishes non-lag handovers in statement order within an unconditional loop (and at root).
    # Keep DMA consumer edges in loops on their own counters so FW_STREAM sees +1/slot.
    counters = {}
    self.progress:dict[Edge, tuple[int, int]] = {}  # edge -> (stride M per epoch, rank 1..M)
    prog_groups:dict[tuple, list[Edge]] = {}
    for e in self.es:
      if e.sem: continue
      if e.p < BRISC and not e.lag and e.path[-1].cond is None and (len(e.path) == 1 or e.c < BRISC):
        prog_groups.setdefault((e.p, e.path), []).append(e)
    for key, grp in prog_groups.items():
      ranks = {at_p: r + 1 for r, at_p in enumerate(sorted({e.at_p for e in grp}))}
      for e in grp: self.progress[e] = (len(ranks), ranks[e.at_p])
    for e in self.es:
      if e.sem: continue
      # A send posts local completion and remote arrival independently.
      key = (e.p, e.path) if e in self.progress else ((e.ring, e.p, e.at_p, e.path[-1]) if e.ring is not None else e)
      if key not in counters: counters[key], at = at, at + 16
      self.ctr[e] = counters[key]
    self.zero = at
    at += 16
    self.credits, self.posts_itself, self.sent = {}, set(), {}
    self.credit_step, self.credit_mul = {}, {}
    self.sync_send, self.round_credits = set(), set()
    writers = {}
    for o in self.path:
      for b in o.writes: writers[b] = writers.get(b, 0) + 1
    share_groups:dict[tuple, list[Op]] = {}
    for o,path in self.path.items():
      if isinstance(o.code, SHARE) and o.kind == "read":
        # Same unconditional loop nest and multicast group: every member reaches these in lockstep, so one credit table suffices.
        key = (path, o.args[1:]) if all(l.cond is None for l in path[1:]) else (o,)
        share_groups.setdefault(key, []).append(o)
    for grp in share_groups.values():
      table = at
      at += 16*(1 + int(grp[0].args[1].vmax))
      for idx,o in enumerate(grp):
        b = self.bufs[o.writes[0]]
        sole = self.path[o] == b.path and writers[b.u] == 1
        posts = any(e.ring is b and e.p == o.risc and e.path[-1].body[e.at_p] is o for e in self.ctr)
        if sole and posts: self.posts_itself.add(o)
        self.credits[o], self.credit_step[o], self.credit_mul[o] = table, idx, len(grp)
    for o,path in self.path.items():
      if o.kind == "bcast_l1":
        self.sent[o], at = at, at + 32  # [0]: arrival flag, [16]: peer credit counter
        continue
      if o.kind == "gather":
        check(prod(max_trips(l.n) for l in path) == 1, "gather() runs once per launch (outside multi-trip loops)")
        self.sent[o], at = at, at + 16
        continue
      if not isinstance(o.code, SEND): continue
      b = self.bufs[o.writes[0]]
      sole = path == b.path and writers[b.u] == 1
      posts = any(e.ring is b and e.p == o.risc and e.path[-1].body[e.at_p] is o for e in self.ctr)
      # A changing partner can skip rounds or grant a future round early.
      # Give each such round its own credit and retire it before reusing the slot.
      rounds = 1
      if any(a.ranges for a in o.args[1:]):
        self.round_credits.add(o)
        rounds = prod(max_trips(l.n) for l in path)
      overlaps = any(x is not b and x.overlaps(b) for x in self.bufs.values())
      if not sole or not posts or overlaps or o in self.round_credits: self.sync_send.add(o)
      self.sent[o], at = at, at + 16*(rounds + int(o in self.sync_send))
    self.stream_args = round_up(at, 64)
    self.exchange_bytes = self.rounds = 0
    for o,path in self.path.items():
      if o.kind != "exchange": continue
      check(self.cores > 0 and const(self.cores_uop) is not None and all(isinstance(l.n, int) and l.cond is None for l in path),
            "exchange needs fixed cores and unconditional, fixed-trip loops")
      n = nbytes(o.out)
      check(n > 0 and n % 64 == 0 and self.exchange_bytes in (0, n), "exchange needs one size per kernel, in multiples of 64 bytes")
      self.exchange_bytes = n
      self.rounds += prod(int(l.n) for l in path)
    self.exchange_ctrl = self.stream_args + 128
    self.ctrl = self.exchange_ctrl + (32 if self.exchange_bytes else 0) - KERNEL_CTRL
    check(self.ctrl <= CTRL_MAX, f"too many L1 hand-overs: {self.ctrl}/{CTRL_MAX} bytes "
          f"(loops {32*len(self.counts)}, counters {16*len(counters)}, credits {at-self.zero-16}, other {self.ctrl-at+KERNEL_CTRL+16})")

  def check_loads(self):
    """A scalar is loaded where it's used, so that has to be before anything else is written there"""
    after = dict[UOp, dict]()
    for i,o in enumerate(prog:=ops(self.root)):
      for s in o.scalars:
        b, w = self.bufs[base(s.src[1])], next((w for w in reversed(prog[:i]) if base(s.src[1]) in w.writes), None)
        if s not in after: after[s] = s.toposort()
        if w is not None: check(self.structured or self.stores[w] in after[s], f"a scalar of {b.name} is used after it has been overwritten")
        elif not b.is_param: check(b.ring is not None and b.ring.at is not None and any(b.overlaps(x) for x in self.bufs.values() if x is not b),
                                   f"nothing wrote {b.name}, whose scalar is used")

  def check_groups(self):
    """A multicast waits for all of its rectangle, so every core of that has to be in the launch and reach it the same number of times"""
    if (cores:=const(self.cores_uop)) is None: return
    for o in ops(self.root):
      if not isinstance(o.code, SHARE) or o.kind != "read": continue
      n, _, _, coord, rect = o.args[1:]
      if any(u.op not in GroupOp.ALU and u.op not in (Ops.CONST, Ops.CAST, Ops.SPECIAL) for u in UOp.sink(n, coord, rect).toposort() if u.op is not Ops.SINK):
        continue  # groups that change from one time to the next
      groups = dict[tuple[int, int], tuple[int, list[int]]]()  # by leader and rectangle: (want, [core_ids])
      for c in range(cores):
        at = {"core_id": c, "core_x": c // GRID_ROWS, "core_y": c % GRID_ROWS}
        want, *key = (evaluate(x, at) for x in (n, coord, rect))
        groups.setdefault(tuple(key), (want, []))[1].append(c)
      with written(self.lines[o]):
        for want, members in groups.values():
          check(len(members) >= want, f"share() to groups of {want} cores, but only {len(members)} of one are among the {cores} this runs on: it would wait for the rest "
                                      "for ever. mcast_rows(n) makes groups of the first n cores")
          if want <= 1: continue
          for l in self.path[o][1:]:
            expr = l.cond if l.cond is not None else l.n
            if not isinstance(expr, UOp): continue
            if any(u.op is Ops.SPECIAL for u in expr.toposort()):
              vals = {evaluate(expr, {"core_id": c, "core_x": c // GRID_ROWS, "core_y": c % GRID_ROWS})
                      for c in members} if all(u.op in GroupOp.ALU or u.op in (Ops.CONST, Ops.CAST, Ops.SPECIAL) for u in expr.toposort()) else None
              check(vals is not None and len(vals) == 1,
                    "share() inside a when() or loop whose condition/bound varies across cores of its multicast group would hang waiting for credits")

  def check_lregs(self):
    """What an lreg() reads is what raw words left there, with no other SFPU op since that writes that LReg"""
    sf = [o for o in ops(self.root) if o.kind == "sfpu" or o.kind == "raw" and o.risc < BRISC and any(w.is_sfpu for w in raw_words(o))]
    if not any(o.expr is not None and lregs_of(o.expr) for o in sf): return
    check(len({o.risc for o in sf}) == 1, "lreg() in a kernel where two threads use the SFPU: they share the LRegs, in no order")
    last:dict[int, Op] = {}
    def walk(l:Loop):
      for x in l.body:
        if isinstance(x, Loop):
          # twice, for what the end of an iteration leaves to the next
          before = set(last)
          for _ in range(1 if x.cond is not None or x.n == 1 else 2): walk(x)
          if may_skip(x):  # what is only filled in there may not be
            for r in set(last) - before: del last[r]
        elif x in sf:
          with written(self.lines[x]):
            for r in sorted(lregs_of(x.expr)) if x.expr is not None else ():
              if 8 <= r <= 11 or r == 15: continue
              check(r in last, f"an sfpu() reads LReg {r}, which nothing wrote: fill it with raw_tensix on the same thread")
              check(last[r].kind == "raw", f"an sfpu() reads LReg {r}, but the {last[r].kind} op into {self.bufs[last[r].writes[0]].name} used it "
                                           "since your raw words: fill it again, or name another")
            if x.kind == "raw": ws, lane = raw_words(x), None
            else:
              load, sf_, tail = self.sfpu_words(x)
              ws, lane = [*load, *sf_.setup, *sf_.body, *tail], sf_.lane
          for r in lregs_written(ws) | ({lane} if lane is not None else set()): last[r] = x
    walk(self.root)

  def l1_base(self, b:Buf) -> UOp:
    """32-bit L1 byte address of slot 0 (const for kernel-local ALLOC, kernarg load for persistent L1 PARAM)."""
    return mem_ld(rv32.S0, self.kernargs[b.u.arg.slot], dt=dtypes.int32) if b.is_param else UOp.const(b.at, dtypes.int)
  def l1_base16(self, b:Buf) -> UOp:
    """16-byte unit L1 base address (persistent L1 tensors are 64-byte aligned)."""
    return UOp.ins(RVOps.SRLI, (self.l1_base(b), rv32._cc(4)), dtypes.int32) if b.is_param else UOp.const(b.at // 16, dtypes.int)

  def epoch(self, path:tuple[Loop, ...]) -> UOp:
    """The iterations of the path's loops so far, as one number"""
    n = UOp.const(0, dtypes.int)
    for l in path[1:]:
      if l in self.counts: n = plus(self.count(l), 0 if l.cond is not None else l.r)
      elif l.cond is None: n = plus(mul(n, l.n), l.r)
    return n
  def count(self, l:Loop) -> UOp:
    """The iterations of a loop in all the times it ran before, as this RISC counts them"""
    return mem_ld(self.counts[l] + 4*self.t, dt=dtypes.int32)
  def resolve(self, us:list[UOp]) -> list[UOp]:
    """addr() and scalar() as what the RISC runs. Here and not when it's assembled, as the loops around it are gone by then"""
    if not self.has_refs or not (rs:=refs(*(a for u in us for a in u.src_without_body))): return us
    for r in reversed(rs):
      buf, off = r.src[1:]
      b = self.bufs[buf]
      rel = Affine.of(off, buf.dtype.itemsize) + Affine.of(self.slot(b), b.slot_size)
      at = (plus(self.l1_base(b), rel.uop) if b.is_param else plus((rel + {None: b.at}).uop, 0)).substitute(self.lds)
      self.lds[r] = mem_ld(at, dt=r.dtype) if isinstance(r.body.arg.code, SCALAR) else at.cast(dtypes.int32)
    return list(UOp(Ops.LINEAR, src=tuple(us)).substitute(self.lds).src)
  def slot(self, b:Buf) -> UOp:
    n, d = self.epoch(b.path), b.depth
    if d == 1 or const(n) == 0: return UOp.const(0, dtypes.int)
    if n.vmax < d: return n
    return num(n & (d-1) if d & (d-1) == 0 else n.alu(Ops.TRUNCMOD, UOp.const(d, dtypes.int)))
  def l1_addr(self, u:UOp) -> Affine:
    """From the start of the buffer"""
    b = self.bufs[base(u)]
    return Affine.of(offset(u), u.dtype.itemsize) + Affine.of(self.slot(b), b.slot_size)
  def addr(self, u:UOp) -> UOp:
    b = self.bufs[base(u)]
    return plus(self.l1_base(b), self.l1_addr(u).uop) if b.is_param else (self.l1_addr(u) + {None: b.at}).uop
  def apart(self, path:tuple[Loop, ...], *bufs:Buf) -> bool:
    """Whether each iteration of the path's last loop has its own stretch of L1 for all it does with bufs"""
    if not all(b.l1 for b in bufs) or (r:=path[-1].r) is None: return False
    steps, lo, hi = set[int](), list[int](), list[int]()
    for b in bufs:
      for o in ops(path[-1]):
        if b.u not in o.bufs: continue
        for v in (o.out, *o.args):
          if not isinstance(v, UOp) or v.op not in VIEWS or base(v) is not b.u: continue
          a = self.l1_addr(v)
          rest = a.without(r).uop
          if r in rest.ranges or not isinstance(rest.vmin, int) or not isinstance(rest.vmax, int): return False
          steps.add(a.get(r, 0))
          lo.append(b.at + rest.vmin)
          hi.append(b.at + rest.vmax + extent(v))
    return len(steps) == 1 and max(hi) - min(lo) <= next(iter(steps))
  def row(self, u:UOp) -> int:
    """The first row of a view in its half of Dst"""
    b, o = self.bufs[base(u)], const(offset(u))
    if o is None or o % (b.shape[-2]*16): raise Unsupported("TT: a view of Dst is whole tiles at a fixed place")
    return b.at + 16 * (o // (b.shape[-2]*16))
  def bank(self, u:UOp) -> UOp:
    """Point the thread's FPU and SFPU at the half the buffer's slot is in"""
    b = self.bufs[base(u)]
    return config_dyn(cfg.THREAD.dst_offset, mul(self.slot(b), D.half_rows(b.u.dtype)))

  # ***** hand-overs *****

  def _ctr_target(self, e:Edge, wait:bool=False) -> UOp:
    if e in self.progress:
      stride, rank = self.progress[e]
      return plus(mul(self.epoch(e.path), stride), rank)
    return plus(self.epoch(e.path), 1 - (e.lag if wait else 0))
  def wait(self, e:Edge) -> list[UOp]:
    if e in self.sem:
      stall = S.MATH|S.SFPU|S.PACK|S.UNPACK|S.SYNC|S.CFG
      return tx(tt.SEMWAIT(stall=stall, sems=1 << self.sem[e], cond=tt.SemWait.STALL_ON_ZERO), tt.SEMGET(sems=1 << self.sem[e]))
    target = self._ctr_target(e, wait=True)
    # The library publishes a finished transfer's post only while it runs: a bare poll here could wait on what this RISC itself holds back
    if e.c in (BRISC, NCRISC): return [fw_call(cfg.FW_WAIT, self.ctr[e], target)]
    r = UOp.range(UOp(Ops.NOOP), next(self.ids), dtype=dtypes.void)
    return [r, FENCE, UOp(Ops.NOOP).backedge(r, mem_ld(self.ctr[e], dt=dtypes.int32) < target), FENCE]
  def post(self, es:list[Edge], risc:int) -> list[UOp]:
    # the stalls before these are stage B's: it knows what may still be running
    out = tx(*(tt.SEMPOST(sems=1 << self.sem[e]) for e in es if e in self.sem))
    if ctrs:=list({self.ctr[e]:e for e in es if e in self.ctr}.values()):
      out += [SETTLE] if risc < BRISC else [fw_call(cfg.FW_WAIT, 0, 0), FENCE]
      out += [mem_st(self.ctr[e], self._ctr_target(e)) for e in ctrs] + [FENCE]
    return out

  # ***** TRISCs *****

  def unpack(self, op:Op, l:Loop) -> tuple[list[UOp], list[UOp]]:
    """What runs before the loop it steps over, and in it"""
    a, to_dst = (op.args[0], True) if op.kind == "todst" else (op.out, False)
    unit, fmt, transposed, by_row = (0, *op.args[1:]) if to_dst else op.args
    f, size, b, up = cfg.DTYPE_FMT[fmt], nbytes(a), self.bufs[base(a)], cfg.UNPACK[unit]
    n = size // f.bfp_face_bytes * 256 if f.bfp_face_bytes else size // f.itemsize
    # A tile starts at a multiple of 16 rows, so whole ones go together, up to 4 at once, and shorter ones each on their own
    rows = int(a.shape[0] if by_row else op.out.shape[-2] if to_dst else 16 if f.bfp_face_bytes else a.shape[-2])
    tiles, short = divmod(n, rows*16)
    check(rows in (1, 2, 4, 8, 16) and a.shape[-1] == 16 and not short and 0 < tiles <= (D.tiles_per_half(op.out.dtype) if to_dst else 4),
          f"can't unpack {a.shape} at once: {D.tiles_per_half(op.out.dtype) if to_dst else 4} tiles at most, of 1, 2, 4, 8 or 16 rows")
    at_once = max(k for k in (4, 3, 2, 1) if tiles % k == 0) if rows == 16 else 1
    pieces, n = tiles // at_once, at_once * rows * 16
    check(pieces == 1 or not f.bfp_face_bytes, f"{tiles} faces of block floats unpack 4 at a time")
    pitch = runs(a)[1][1] if len(runs(a)) == 2 else n*pieces//rows  # by_row: from a row to the next
    if by_row:
      check(len(a.shape) == 4 and a.shape[2] == 1 and (runs(a) == [(tiles*16, 1), (rows, pitch)] or pitch == tiles*16) and pitch % 16 == 0 and
            pitch <= 255*16 and rows <= 16, f"tileize takes up to 16 rows [r, c, 1, 16] of a row-major buffer up to 4080 wide, not {a.shape}")
      n, size = 16, rows*pitch*f.itemsize  # an UNPACR is 16 datums, and W steps over what they span
    src_fmt, out_sz = f.src_fmt, 2 if f.src_fmt in (cfg.DataFormat.FLOAT16, cfg.DataFormat.FLOAT16_B) else f.itemsize
    if to_dst:
      check(tiles*rows*16 == prod(op.out.shape) and op.out.shape[-2] == rows and (op.out.dtype is a.dtype or f.bfp_face_bytes),
            f"an unpack to Dst can't convert {a.dtype} {a.shape} to {op.out.dtype} {op.out.shape}")
      src_fmt, out_sz = f.l1_fmt, f.itemsize
    # The Z counter steps along the innermost loop if that reads consecutive tiles, W selects a window of them, both from base_addr. They count
    # datums, which puts the exponents of all the tiles first: not so in L1, where each tile of block floats needs its own base_addr
    addr = self.l1_addr(a)
    alone = sum(o.risc == UNPACK and (o.kind == "todst" or o.args[0] == 0) == (unit == 0) for o in ops(l)) == 1
    fixed = alone and l.r is not None and not any(l.r in t.ranges for t in addr if t not in (None, l.r))
    step = int(fixed and not to_dst and not f.bfp_face_bytes and isinstance(l.n, int) and l.n <= 255 and addr.get(l.r) == size and
               pieces == 1 and not by_row)
    if step: addr = addr.without(l.r)
    span = size * (cast(int, l.n) if step else 1)
    cfgs = [up.in_fmt(f.l1_fmt), up.out_fmt(src_fmt), up.context_in_fmt[0](f.l1_fmt), up.context_out_fmt[0](src_fmt), up.lf8_e4m3(f.lf8_e4m3),
            up.x_dim(n),
            up.y_dim(pitch//16 if by_row else 1), up.z_dim(cast(int, l.n) if step else rows if by_row else pieces), up.w_dim(0),
            up.transpose(int(transposed)), up.row_stride(16*out_sz),
            up.face_stride((256 if by_row else n if pieces == 1 else at_once*256)*out_sz), up.unpack_to_dst[0](int(to_dst))]
    adc, base_word = (tt.Adc.UNPACK0, tt.Adc.UNPACK1)[unit], up.base_addr[0]
    pre:list[UOp] = []
    if unit == 0:
      cfgs += [up.tile_x_dim[0](n), up.tileize_mode(0), up.tileize_row_pitch(0), up.dst_addr[0](64 + (16*self.row(op.out) if to_dst else 0)),
               cfg.THREAD.srca_override_addr(int(not to_dst))]
      if to_dst: cfgs.append(up.w_stride(16*D.half_rows(op.out.dtype)*out_sz))
    zw = tx(tt.SETADCZW(counters=adc, mask=15))
    if b.is_param:
      if (w:=addr.over(span)) is not None and not addr.without(None):
        pre.append(config_dyn(base_word, plus(self.l1_base16(b), addr.get(None, 0) // 16 - 1)))
      elif w is not None and not f.bfp_face_bytes and w.uop.vmax < 256 and (int(w.uop.vmax) + 1)*span <= 1 << 18:
        pre.append(config_dyn(base_word, plus(self.l1_base16(b), -1)))
        zw.append(dyn(tt.SETADC(counters=adc, channel=0, dim=3), w.uop))
      else:
        if (v:=addr.over(16)) is None: raise Unsupported("TT: an unpacked tile starts on 16 bytes")
        pre.append(config_dyn(base_word, plus(self.l1_base16(b), plus(v.uop, -1))))
    elif (w:=addr.over(span)) is not None and not addr.without(None): cfgs.append(base_word((b.at + addr.get(None, 0)) // 16 - 1))
    elif w is not None and not f.bfp_face_bytes and w.uop.vmax < 256 and (int(w.uop.vmax) + 1)*span <= 1 << 18:
      cfgs.append(base_word(b.at // 16 - 1))
      zw.append(dyn(tt.SETADC(counters=adc, channel=0, dim=3), w.uop))
    else:
      if (v:=(addr + {None: b.at - 16}).over(16)) is None: raise Unsupported("TT: an unpacked tile starts on 16 bytes")
      pre.append(config_dyn(base_word, v.uop))
    if to_dst: zw.append(dyn(tt.SETADC(counters=adc, channel=1, dim=3), self.slot(self.bufs[base(op.out)])))
    pre += [config(*cfgs), *zw, *tx(tt.SETADCXY(counters=adc, mask=11), tt.SETADCXX(counters=adc, x_end=n-1))]
    word = tx(tt.UNPACR(unpacker=unit, steps=step, per_ctx=1, set_dvalid=int(not to_dst), last=1))
    # Z steps over the pieces on both sides, and the FPU gets the bank with the last
    word = [*self.loop(pieces-1, lambda _: tx(tt.UNPACR(unpacker=unit, steps=0x11, per_ctx=1, last=1))), *word]
    if by_row:
      # in L1 Y is a tile's place in the row and Z the row, in Src or Dst Y is the row and Z the tile
      def row(last:bool) -> tt.Tensix: return tt.UNPACR(unpacker=unit, steps=0x41, per_ctx=1, set_dvalid=int(last and not to_dst), last=1)
      word = [w for t in range(tiles) for w in (*(tx(tt.SETADCXY(counters=adc, mask=8), tt.SETADCZW(counters=adc, mask=1),
                tt.SETADC(counters=adc, channel=0, dim=1, value=t), tt.SETADC(counters=adc, channel=1, dim=2, value=t)) if t else []),
                *self.loop(rows-1, lambda _: tx(row(False))), *tx(row(t == tiles-1)))]
    return (pre, word) if step else ([], pre + word)

  def math_config(self, op:Op) -> list[UOp]:
    """The operands that are in Dst are moved to the bank `fill` gave, then the FPU is set up for its result"""
    out:list[UOp] = []
    for i,x in enumerate(op.args[:2]):
      if base(x).addrspace is not AddrSpace.REG: continue
      row, r, mov = self.row(x), int(x.shape[-2]), (tt.MOVD2A, tt.MOVD2B)[i]
      out += [self.bank(x), config(cfg.MATH.fp32_dst_acc(int(D.wide(x.dtype))), *cfg.addr_mod_sets(0)), self.bank_valid(i),
              *tx(*(mov(src=16*t + j, rows=2, dst=row + 16*t + j) for t in range(int(prod(x.shape[:-2]))) for j in range(0, r, 4)))]
    return [*out, self.bank(op.out), config(cfg.MATH.fp32_dst_acc(int(D.wide(op.out.dtype))))]
  def bank_valid(self, unit:int) -> UOp:
    """MOVD2A and MOVD2B don't wait for a bank as the other FPU instructions do, and would write one that the unpacker has"""
    return tx(tt.STALLWAIT(stall=S.MATH, wait=(tt.Wait.SRCA_VLD, tt.Wait.SRCB_VLD)[unit]))[0]
  def fidelity(self, op:Op, exact:bool=False) -> tuple[int, int]:
    a, b = (operand(x)[1] for x in op.args[:2])
    check(cfg.DTYPE_FMT[a].exp_bits == cfg.DTYPE_FMT[b].exp_bits, f"SrcA {a} and SrcB {b}: their exponents differ in width")
    auto, incr = cfg.fidelity_plan(a, b, exact)
    return (op.code.phases, 1) if op.code.phases else (auto, incr)
  # both leave the counters at 0, so an op's rows are the ones in its words
  def mvmul(self, op:Op) -> list[UOp]:
    acc, row = op.args[2], self.row(op.args[2])
    (m, n, r) = (1, *acc.shape[:2]) if len(acc.shape) == 3 else acc.shape[:3]
    check(m <= 4 and n <= 4 and (r == 16 or r <= 8), f"MVMUL takes up to 4 faces of SrcA and of SrcB, of 16 or up to 8 rows, not {acc.shape}")
    for x,want in ((op.args[0], n), (op.args[1], m)): check(prod(x.shape) in (want*256, want*16*r), f"MVMUL of {x.shape} into {acc.shape}")
    (phases, incr), halves = self.fidelity(op), 2 if r > 8 else 1
    body = [tt.MVMUL(dst=row, addr_mod=6 if (i, j, h) == (m-1, n-1, halves-1) else 3 if (j, h) == (n-1, halves-1) else 5 if h == halves-1 else 4)
            for i in range(m) for j in range(n) for h in range(halves)]
    sets = cfg.mvmul_addr_sets(max(phases, 2), halves, incr) + (cfg.MATH.srca_unsigned(1), cfg.MATH.srcb_unsigned(1))
    return [*self.math_config(op), config(*sets), *self.phases(body, phases, tt.MVMUL(dst=row, addr_mod=2, release=3))]
  def phases(self, body:list, phases:int, last:tt.Tensix) -> list[UOp]:
    """The fidelity phases are the outer loop: the same rows again right away would stall (Dst.md)"""
    if len(body)*phases <= tt.REPLAY_LEN + 1: return tx(*(body*phases)[:-1], last)
    return [*self.loop(phases-1, lambda _: tx(*body)), *tx(*body[:-1], last)]
  def elw(self, op:Op) -> list[UOp]:
    c, (n, r, _), row = op.code, op.out.shape[-3:] if len(op.out.shape) > 2 else (1, *op.out.shape), self.row(op.out)
    check(r == 16 and len(op.out.shape) <= 3 and n <= 4, f"an elementwise op takes 1 to 4 whole tiles, not {op.out.shape}")
    (phases, incr), B = self.fidelity(op, exact=True), tt.Broadcast
    if c.op is not Ops.MUL: phases, incr = 1, 1
    check(prod(op.args[0].shape) == n*256, f"SrcA {op.args[0].shape} for {op.out.shape}")
    word = {Ops.ADD: tt.ELWADD, Ops.SUB: tt.ELWSUB, Ops.MUL: tt.ELWMUL}[c.op]
    def make(am:int, rel:int=0) -> tt.Tensix: return word(dst=row, addr_mod=am, release=rel, broadcast=c.bcast,
                                                          accumulate=int(c.acc and c.op is not Ops.MUL))
    sets = (*cfg.addr_mod_sets(1, srca_incr=8, srcb_incr=8 if c.bcast in (B.NONE, B.COLUMN) else 0, dst_incr=8),
            *cfg.mvmul_addr_sets(max(phases, 2), 2, incr),
            cfg.MATH.srca_unsigned(1), cfg.MATH.srcb_unsigned(1))
    return [*self.math_config(op), config(*sets), *self.phases([make(1)]*(2*n-1) + [make(6)], phases, make(2, 3))]
  def zero_dst(self, op:Op) -> list[UOp]:
    b = self.bufs[base(op.out)]
    row, tiles, wide = self.row(op.out), int(prod(op.out.shape[:-2])), D.wide(b.u.dtype)
    if row == 0 and tiles == D.tiles_per_half(b.u.dtype): return [dyn(tt.ZEROACC(mode=2, fp32=int(wide)), self.slot(b))]
    return [self.bank(op.out), *tx(*(tt.ZEROACC(mode=1, fp32=int(wide), where=row//16 + t) for t in range(tiles)))]

  def sfpu_runs(self, op:Op) -> tuple[list[int], list[int]]:
    """How many rows on from the start of its operands each run of its body is, and how many from there each of its stores"""
    n, r = int(prod(op.out.shape[:-2])), int(op.out.shape[-2])
    check(r <= 4 or r in (8, 16), f"an SFPU op takes tiles of 16, 8 or up to 4 rows, not {r}")
    # a lane vector is 4 rows of every other column: the address's bit 1 is the column half. The tiles are 16 rows apart
    at, span = [16*t + v for t in range(n) for v in range(0, max(4, r), 2)], getattr(op.code, "span", 1)
    span = span or len(at)
    check(span in (1, 2, len(at)//n, len(at)), f"an SFPU op's span is 1, 2, {len(at)//n} (a tile) or 0 (all), not {span}")
    return at[::span], at[:span]
  def repeated(self, op:Op) -> set[int]:
    """The operands of an SFPU op that are one tile, read for each of the result's"""
    if op.expr is None or prod(op.out.shape[:-2]) == 1 or len(self.sfpu_runs(op)[0]) == 1: return set()
    return {i for i,a in enumerate(op.args) if a.shape != () and prod(a.shape[:-2]) == 1}
  def sfpu_words(self, op:Op, tile:int=0) -> tuple[list[tt.Tensix], Compiled, list[tt.Tensix]]:
    """The words that load its scalars (their values are operands of the UOps in sfpu), its expression, a tail. tile: of the result, which only
    makes a difference to where its repeated() operands are from there"""
    xs, out, (runs, stores) = [a for a in op.args if a.shape != ()], self.row(op.out), self.sfpu_runs(op)
    to = self.bufs[base(op.out)]
    check(all(D.wide(a.dtype) == D.wide(op.out.dtype) and (b:=self.bufs[base(a)]).depth == to.depth and self.slot(b) is self.slot(to)
              for a in xs), "an SFPU op's operands are in the half of its result, of one width")
    if op.expr is None:
      check([self.row(a) for a in xs] == [out], "a macro works in place")
      check(all(a.shape == op.out.shape for a in xs), "an SFPU op's operands have the shape of its result")
      setup, body, tail = macro(op.code, out)
      return [], Compiled(setup, body), tail
    regs = self.scalar_lregs(op)
    expr = op.expr.substitute({UOp.param(i, a.dtype, (), addrspace=AddrSpace.ALU):lreg(n, a.dtype) for i,(a,n) in regs.items()})
    again = self.repeated(op)
    try: sf = compile_sfpu(expr, [-1 if i in regs else (self.row(a) - 16*tile*(i in again)) & 1023 for i,a in enumerate(op.args)],
                           [SFPU_FMT[a.dtype] for a in op.args], [out + d for d in stores], SFPU_FMT[op.out.dtype])
    except SFPUError as e: raise Unsupported(f"TT: {e}") from e
    check(sf.lane is None or len(stores) == 1, "lane() is one place, and this op's results go to more: read lreg(15)")
    for i,by in sf.loads:
      check(op.args[i].shape == op.out.shape and not by or
            all((e:=d % 16 if i in again else d)//16 + by//16 < prod(op.args[i].shape[:-2]) and (e+by) % 16 // 4 * 4 < op.args[i].shape[-2] and
                (e % 16 + by % 16 < 16) for d in runs),
            f"an SFPU op reads operand {i}, {op.args[i].shape}, past its end: it has the result's shape, {op.out.shape}, or is read at() places")
    return [w for a,n in regs.values() for u in load_lreg(n, a) if isinstance(w:=code(u), tt.Tensix)], sf, []
  def scalar_lregs(self, op:Op) -> dict[int, tuple[UOp, int]]:
    """The operands the RISC computes, by position, and the LReg each is held in"""
    vals = {i:a for i,a in enumerate(op.args) if a.shape == ()} if op.expr is not None else {}
    for a in vals.values():
      check(a.dtype in (dtypes.int32, dtypes.float32), f"a scalar of an SFPU op is an int32 or a float32, not {a.dtype}")
      check(all(not dtypes.is_float(u.dtype) or u.op not in GroupOp.ALU and (u.op is not Ops.CAST or u.src[0].op is Ops.CONST) for u in a.toposort()),
            "the RISCs have no float instructions: give the ints to sfpu() and cast them in its function")
    free = [r for r in range(7, -1, -1) if op.expr is not None and r not in lregs_of(op.expr)]
    check(len(vals) <= len(free), f"{len(vals)} scalars in {len(free)} LRegs")
    return {i:(a, r) for (i,a),r in zip(vals.items(), free)}

  def sfpu(self, op:Op) -> list[UOp]:
    n, r, (_, sf, tail) = int(prod(op.out.shape[:-2])), int(op.out.shape[-2]), self.sfpu_words(op)
    setup, body, lane, runs = sf.setup, sf.body, sf.lane, self.sfpu_runs(op)[0]
    load = [u for a,reg in self.scalar_lregs(op).values() for u in load_lreg(reg, a)]
    if VIZ:
      if op.expr is not None: graph_rewrite(op.expr, PatternMatcher([]), name=f"{NAMES[op.risc]} SFPU expression")
      stage = "allocate SFPU LRegs" if op.expr is not None else "expand SFPMACRO"
      graph_rewrite(UOp(Ops.LINEAR, src=tuple(tx(*setup, *body, *tail))), PatternMatcher([]), name=f"{NAMES[op.risc]} {stage}")
    if self.repeated(op):
      # each tile has words of its own, as the operand that stays is elsewhere from there
      check(lane is None, "lane() in an sfpu() that repeats an operand of one tile: give it as many as the result")
      per = len(runs)//n
      bodies = [self.sfpu_words(op, t)[1].body for t in range(n)]
      if per == 1: stream = tx(*(w.replace(addr=(w.addr + 16*t) & 1023) if isinstance(w, tt.SfpuMem) else w for t,b in enumerate(bodies) for w in b))
      else:
        stream = [config(*cfg.addr_mod_sets(7, dst_incr=runs[1]))]
        for b in bodies:
          b[-1] = cast(tt.SfpuMem, b[-1]).replace(addr_mod=7)
          stream += self.loop(per, lambda _, b=b: tx(*b)) + (tx(tt.INCRWC(dst=16 - per*runs[1])) if per*runs[1] < 16 else [])
        stream += tx(tt.SETRWC(mask=4))
    elif r > 4 and len(runs) > 1:
      # each run's addresses are the last one's + by, except from one tile of 8 rows to the next
      by, whole = runs[1], r == 16 or n == 1 or runs[1] == 16
      body[-1] = cast(tt.SfpuMem, body[-1]).replace(addr_mod=7)
      if lane is None and whole: stream = self.loop(len(runs), lambda _: tx(*body))
      else:
        # the column halves of 4 rows are 1 apart in lane(), the next 4 rows 64 on
        vecs = self.loop(len(runs)//n, lambda _: tx(*body)) if lane is None else [
          *tx(tt.SFPMOV(src=tt.LReg.LANE_X2, dest=lane)), *self.loop(r//4, lambda _: tx(*body, step(lane, 1), *body, step(lane, 63)))]
        vecs += [] if whole else tx(tt.INCRWC(dst=8))
        stream = self.loop(n, lambda _: vecs) if n > 1 else vecs
      stream = [config(*cfg.addr_mod_sets(7, dst_incr=by)), *stream, *tx(tt.SETRWC(mask=4))]
    else:
      def at(d:int) -> list[tt.Tensix]:
        first = [] if lane is None else [step(lane, 1) if d & 2 else tt.SFPMOV(src=tt.LReg.LANE_X2, dest=lane)]
        return [*first, *(w.replace(addr=w.addr + d) if isinstance(w, tt.SfpuMem) else w for w in body)]
      stream = tx(*(w for d in runs for w in at(d)))
    return [self.bank(op.out), *load, *tx(*setup), *stream, *tx(*tail)]

  def fill(self, op:Op) -> list[UOp]:
    """Give math a bank of zeros, in the format of the Dst rows it moves there: MOVD2A, MOVD2B and the FPU go by the format of the bank"""
    unit, dt = op.args
    up, f = cfg.UNPACK[unit], cfg.DTYPE_FMT[FMT_NAME[dt]]
    return [config(up.in_fmt(f.l1_fmt), up.out_fmt(f.src_fmt)), *tx(tt.UNPACR_NOP(unpacker=unit, set_dvalid=1, stall_own_bank=1, mode=1))]
  def from_srca(self, op:Op) -> list[UOp]:
    """What unpack gave SrcA, bf16 or block floats, to the rows of a 32 bit Dst"""
    n, r, row = int(prod(op.out.shape[:-2])), int(op.out.shape[-2]), self.row(op.out)
    moves = [tt.MOVA2D(src=16*t + i, rows=2, dst=row + 16*t + i) for t in range(n) for i in range(0, r, 8)]
    return [self.bank(op.out), config(cfg.MATH.fp32_dst_acc(int(D.wide(op.out.dtype))), *cfg.addr_mod_sets(0)), *tx(*moves, tt.SETRWC(release=1))]
  def bcast(self, op:Op) -> list[UOp]:
    x, out, kind, wide, B, M, T = op.args[0], op.out, op.code.kind, D.wide(op.out.dtype), tt.Broadcast, cfg.MATH, cfg.THREAD
    (nx, rx), (n, r) = ((int(prod(a.shape[:-2])), int(a.shape[-2])) for a in (x, out))
    check(nx in (1, n) and nx <= 4, f"a broadcast in Dst takes 1 tile, or up to 4 to as many, not {x.shape} to {out.shape}")
    check(x.dtype is out.dtype and kind is not B.NONE and op.code.row < rx, f"can't broadcast {kind.name} {op.code.row} of {x.shape} {x.dtype}")
    check(kind is not B.COLUMN or rx == r and not op.code.row, f"a column of {rx} rows to {r} rows")
    # row i of tile t of x in SrcB row 16*t + i
    rows = [(16*t + i, 2) for t in range(nx) for i in range(0, rx, 4)] if kind is B.COLUMN else [(16*t + op.code.row, 0) for t in range(nx)]
    to = [(16*t + i, 16*(t % nx) + (i if kind is B.COLUMN else op.code.row)) for t in range(n) for i in range(0, r, 4 if kind is B.COLUMN else 8)]
    def move(lo:int) -> list[UOp]:
      return [self.bank(x), *tx(*(tt.MOVD2B(lo16=lo, src=s, rows=m, dst=self.row(x) + s) for s,m in rows)), self.bank(out),
              *tx(*(tt.MOVB2D(lo16=lo, src=s, mode=int(kind) | 4*(kind is B.COLUMN), dst=self.row(out) + d) for d,s in to))]
    pre, post = [config(*cfg.addr_mod_sets(0)), self.bank_valid(1)], tx(tt.SETRWC(release=2))
    if not wide: return [config(M.fp32_dst_acc(0)), *pre, *move(0), *post]
    # SrcB has 19 bits: the high half goes as TF32, then the low one as if it were a bf16 (MOVB2D writes only that with INT8 math on)
    def mode(on:int) -> UOp: return config(M.fp32_dst_acc(1 - on), M.int8_math_enabled(on), T.disable_implied_srca(on), M.zero_flag_disabled_src(on))
    return [*pre, mode(1), config(M.srca_fmt(cfg.DataFormat.TF32)), *move(0), config(M.srca_fmt(cfg.DataFormat.FLOAT16_B)), *move(1), *post, mode(0)]

  def pack(self, op:Op) -> list[UOp]:
    val, out, m = op.args[0], op.out, op.code
    b, d, pk, pc, A = self.bufs[base(out)], self.bufs[base(val)], cfg.PACK, cfg.PACK.ctx[0], tt.Adc.PACK
    n, r, wide, src, to = int(prod(val.shape[:-2])), val.shape[-2], D.wide(val.dtype), val.dtype, out.dtype
    check(prod(out.shape) == n*r*16 and r in (1, 2, 4, 8, 16), f"can't pack {val.shape} into {out.shape}: tiles have 1, 2, 4, 8 or 16 rows")
    check(r == d.shape[-2] or (n == 1 and r <= d.shape[-2]), f"can't pack {val.shape} from {d.name}: reshape the L1 view instead of Dst tile rows")
    check(to is src or (src is dtypes.float32 and to in (dtypes.bfloat16, dtypes.float16)), f"the packer can't convert {src} to {to}")
    # it narrows as it reads Dst, except to add to L1, where the sum is rounded once
    f, narrow = cfg.DTYPE_FMT[FMT_NAME[to]], wide and to is dtypes.bfloat16 and len(op.args) == 1
    ds, in_fmt = (2 if narrow or not wide else 4), cfg.DataFormat.FLOAT16_B if narrow else cfg.DTYPE_FMT[FMT_NAME[src]].l1_fmt
    row, addr, size, flat = self.row(val), self.l1_addr(out), nbytes(out), runs(out)
    # to rows: what goes to consecutive bytes ends with a row if the next is further on, as the packer takes a new address only after its last PACR
    pitch = flat[1][1] * to.itemsize if m.untileize and len(flat) == 2 else 0
    if m.untileize:
      check(out.shape == (r, n, 1, 16) and (not pitch or flat == [(n*16, 1), (r, flat[1][1])]) and pitch < 1 << 16 and pitch*r < 1 << 18,
            f"{n} tiles of {r} rows go to rows [{r}, {n}, 1, 16], less than 64 KiB apart and 256 KiB in all, not {out.shape}")
    once = 1 if pitch else r
    check(cfg.pack_write_bytes(n*once*16, FMT_NAME[src], FMT_NAME[to], accumulates=len(op.args) > 1)*(r//once) <= size,
          "the packer would write past the slot")
    # the W counter selects a slot of up to 256 KiB, past that the address itself is set
    w = addr.over(size)
    near = w is not None and w.uop.vmax < 256 and b.size < 1 << 18 and size < 1 << 16
    slot = w.uop if near else UOp.const(0, dtypes.int)
    dest_dyn:list[UOp] = []
    if b.is_param:
      if near: dest_dyn = [config_dyn(pc.l1_dest_addr, plus(self.l1_base16(b), -1))]
      else:
        if (at:=addr.over(16)) is None: raise Unsupported("TT: a pack goes to a multiple of 16 bytes")
        dest_dyn = [config_dyn(pc.l1_dest_addr, plus(self.l1_base16(b), plus(at.uop, -1)))]
    elif not near:
      if (at:=(addr + {None: b.at - 16}).over(16)) is None: raise Unsupported("TT: a pack goes to a multiple of 16 bytes")
      dest_dyn = [config_dyn(pc.l1_dest_addr, at.uop)]
    sel = int(m.cols < 16)
    check(m.fill in (0.0, float("-inf")) and 1 <= m.cols <= 16, "the packer fills with 0 or -inf")
    check(not (m.relu and sel and m.fill), "relu with a -inf fill: which one the packer does first is unmeasured")
    # A strided read takes a row from each of up to 4 tiles, in slots 4k to 4k+3. The one in slot 4k+i counts as written if row i of its group of
    # 4 is, whichever it reads: the FPU and the SFPU always write that many, an unpack only the rows it's given
    last = [o for o in ops(self.root)[:ops(self.root).index(op)] if base(val) in o.writes][-1:]
    filled = r >= 4 or not any(o.kind in ("todst", "raw") for o in last)
    strided = filled and (row % 64 == 0 or m.untileize and row//16 % 4 + n <= 4) and (m.untileize or r == 1 and n <= 4)
    # every row takes edge mask 1 through row set 1 if columns are cut, else mask 0, which keeps them all
    cfgs = [pk.edge_mode(int(m.fill != 0)), pk.edge_mask[1]((1 << m.cols) - 1), pk.row_set_mapping[1](0x55555555), pk.row_set_select(sel),
            pc.in_fmt(in_fmt), pc.out_fmt(f.l1_fmt), pk.lf8_e4m3(0), pk.round_10b(0), pk.read_unsigned(0), pc.exp_section_size(0),
            pc.disable_pack_zero_flags(len(op.args) - 1), pk.read_32b(int(wide)), pk.y_stride(16*ds),
            pk.z_stride(256*ds*(n if strided and not m.untileize else 4 if strided and n > 4 else 1)), pk.w_stride(1024*ds),
            cfg.MATH.relu_mode(int(m.relu)), pk.l1_z_stride(pitch),
            *([pk.l1_w_stride(size), *([] if b.is_param else [pc.l1_dest_addr(b.at//16 - 1)])] if near else []),
            cfg.PACK_ADDR_MOD[0].ysrc_incr(1 if strided else 4), cfg.PACK_ADDR_MOD[0].ydst_incr(4)]
    half = plus(mul(self.slot(d), D.half_rows(src)//64), row // 64)
    def step(i:int, **kw:int) -> list[cfg.Set]:
      return [getattr(cfg.PACK_ADDR_MOD[i], f)(kw.get(f, 0)) for f in ("ysrc_incr", "ysrc_clear", "zsrc_incr", "zsrc_clear", "zdst_incr")]
    # tiles shorter than 16 rows: the first row of the next one is 16 further on
    if (gaps:=r < 16 and not strided and not m.untileize and n > 1): cfgs += step(2, ysrc_clear=1, zsrc_incr=1)
    out_ = [config(*cfgs), *dest_dyn,
            config_dyn(pc.l1_acc, op.args[1] if len(op.args) > 1 else 0),
            *tx(tt.SETADCXX(counters=A, x_end=15), tt.SETADCXY(counters=A, mask=11), tt.SETADCZW(counters=A, mask=5, ch0_z=row//16 % 4)),
            dyn(tt.SETADC(counters=A, channel=0, dim=3), half), dyn(tt.SETADC(counters=A, channel=1, dim=3), slot)]
    if m.untileize:
      # along the row 4 tiles or 1 at a time, then to the next one
      out_.append(config(*step(3, zsrc_incr=1), *step(2, ysrc_incr=int(strided), zsrc_clear=int(strided and n > 4), zdst_incr=int(pitch > 0))))
      if not strided:
        return [*out_, *(w for y in range(r) for w in (*(tx(tt.SETADC(counters=A, channel=0, dim=1, value=y),
                  tt.SETADC(counters=A, channel=0, dim=2, value=row//16 % 4)) if y else []),
                *self.loop(n-1, lambda _: tx(tt.PACR(rows=1, addr_mod=3))), *tx(tt.PACR(rows=1, addr_mod=2, last=int(pitch > 0 or y == r-1)))))]
      line, few = [tt.PACR(strided=1, addr_mod=3, rows=15)]*((n-1)//4), (1 << (n-1) % 4 + 1) - 1
      return [*out_, *self.loop(r-1, lambda _: tx(*line, tt.PACR(strided=1, addr_mod=2, rows=few, last=int(pitch > 0)))),
              *tx(*line, tt.PACR(strided=1, addr_mod=1, rows=few, last=1))]
    if strided: return [*out_, *tx(tt.PACR(strided=1, addr_mod=1, last=1, rows=(1 << n) - 1))]
    if r == 16: return [*out_, *self.loop(4*n-1, lambda _: tx(tt.PACR(rows=15))), *tx(tt.PACR(rows=15, addr_mod=1, last=1))]
    tile, few = [tt.PACR(rows=15)]*(r//4 - 1), (1 << min(r, 4)) - 1
    return [*out_, *(self.loop(n-1, lambda _: tx(*tile, tt.PACR(rows=few, addr_mod=2))) if gaps else []),
            *tx(*tile, tt.PACR(rows=few, addr_mod=1, last=1))]

  def raw(self, op:Op) -> list[UOp]:
    seen:dict[UOp, UOp] = {}
    def folded(u:UOp) -> UOp: return u.replace(src=tuple(s.simplify() if s.op in GroupOp.ALU else s for s in stripped(u, seen).src))
    check(all(not w.writes_shared_cfg for w in raw_words(op)), "raw words are Tensix instructions, and config goes in config=")
    return [*([] if base(op.out).addrspace is not AddrSpace.REG or op.risc != MATH else [self.bank(op.out)]),
            *([config(*op.code.config)] if op.code.config else []), *(map(folded, statements(op.args)) if op.args else tx(*raw_words(op))),
            # its own NoC reads L1 past these stores: the last word read back is there, and so are the ones before it (MemoryOrdering.md)
            *(consumed(mem_ld(self.addr(op.out) + (nbytes(op.out) - 4))) if op.risc == NCRISC and base(op.out).addrspace is AddrSpace.LOCAL else [])]

  def trisc_op(self, op:Op, l:Loop) -> tuple[list[UOp], list[UOp]]:
    if op.kind in ("unpack", "todst"): return self.unpack(op, l)
    return [], {"zero": self.zero_dst, "mvmul": self.mvmul, "elw": self.elw, "sfpu": self.sfpu, "pack": self.pack, "raw": self.raw,
                "fill": self.fill, "bcast": self.bcast, "srca": self.from_srca}[op.kind](op)

  # ***** BRISC and NCRISC *****

  def dma(self, op:Op, wait:Edge|None, post:Edge|None) -> list[UOp]:
    """One slot, waits included"""
    src, out = op.args[0], op.out
    dram, local = (src, out) if op.kind == "read" else (out, src)
    p, off, n = ptr(self.kernargs[base(dram).arg.slot]), mul(offset(dram), dram.dtype.itemsize), nbytes(local)
    at = self.addr(local)
    pre = self.wait(wait) if wait is not None else []
    done = (0, 0) if post is None else (self.ctr[post], plus(self.epoch(post.path), 1))
    if not isinstance(op.code, SHARE):
      # contiguous on both sides, or rows of one size, each side's its own pitch apart
      size, sides = local.dtype.itemsize, (runs(dram), runs(local))
      row = min(s[0][0] for s in sides)
      rows = n // size // row
      check(all(s[0][1] == 1 and (len(s) == 1 or len(s) == 2 and s[0][0] == row) for s in sides),
            f"a DRAM transfer is rows of one size, a pitch apart on each side: not {dram.shape} of {base(dram).shape} and {local.shape} of a buffer")
      if rows == 1 or all(len(s) == 1 for s in sides):
        return [*pre, fw_call(cfg.FW_DMA, p, off, at, n, *done)]
      pitch, stride = ((s[1][1] if len(s) == 2 else row) * size for s in sides)
      desc = rodata(struct.pack("<4I", row*size, rows, pitch, stride))
      return [*pre, fw_call(cfg.FW_DMA2D, p, off, at, desc, *done)]
    # each time every peer credits the leader once the slot is free there. The leader waits for all of them, and its own
    cores, me, lead, coord, rect = op.args[1:]
    line = self.credits[op] + 16
    target = plus(mul(self.epoch(self.path[op]), self.credit_mul[op]), 1 + self.credit_step[op])
    # a part of a slot: landed() waits for all of them before the slot is handed over
    if post is None: done = (self.credits[op], target)
    transfer = fw_call(FW_SHARE, p, off, at, n, *done, rect)
    if len(layout:=runs(dram)) != 1:
      check(len(layout) == 2 and layout[0][1] == 1, "share needs contiguous rows at a fixed pitch")
      (width,_), (rows,pitch) = layout
      width *= dram.dtype.itemsize
      desc = rodata(struct.pack("<4I", width, rows, pitch*dram.dtype.itemsize, width | (1<<31)))
      transfer = fw_call(cfg.FW_DMA2D, p, off, at, desc, *done, rect)
    wait_all = fw_call(cfg.FW_WAIT, UOp.const(line - (1 << 31), dtypes.int), target, num(cores + lead*65536))
    return [*pre, *self.gate(num(me.ne(lead)), [fw_call(cfg.FW_BCAST, plus(mul(me, 16), line), 0, coord, 0, 0)]),
            *self.gate(num(me.eq(lead)), [wait_all, transfer])]

  def exchange(self, op:Op) -> list[UOp]:
    src, dst, desc = op.args[0], op.out, self.exchange_ctrl
    check(all(v % 64 == 0 for u in (src, dst) for v in self.l1_addr(u).values()), "exchange requires 64-byte aligned L1 views")
    a,b = self.bufs[base(src)], self.bufs[base(dst)]
    check((a is not b and (a.is_param or b.is_param)) or (not a.is_param and not b.is_param and (a.at + a.size <= b.at or b.at + b.size <= a.at))
          or self.addr(src) is self.addr(dst), "exchange needs separate source and destination buffers or the same in-place view")
    # One atomic 16-byte request. ERISC writes the completion behind the
    # last incoming payload. Wait before releasing either local CB slot.
    vals = (self.addr(src), self.addr(dst) + (mem_ld(cfg.CORE_NOC, dt=dtypes.int) << 21), nbytes(src), self.cores << 16 | (desc + 16))
    return [fw_call(cfg.FW_WAIT, 0, 0), mem_st(desc + 16, 0), *(mem_st(desc + 4*i, v) for i,v in enumerate(vals)), FENCE,
            fw_call(cfg.FW_WRITE, cfg.LINK_WORK + mem_ld(cfg.CORE_ID)*16, mem_ld(cfg.LINK_NOC), desc, 16),
            fw_call(cfg.FW_WAIT, desc + 16, 1), FENCE]

  def send(self, op:Op, posts:list[Edge]) -> list[UOp]:
    """Each core tells the one that sends to it that its slot is free, then waits for the same from the one it sends to. The data brings with it
    the post of the slot's counter there: only a core that gets nothing posts that itself"""
    (src, to, frm), line, noc1 = op.args, self.sent[op], 1 << 24
    if op in self.sync_send:
      # A slice may be overwritten by the next send. Retire the local
      # transfer and wait for this peer's own flag before releasing any use.
      epoch, arrival = self.epoch(self.path[op]), line
      target = credit = plus(epoch, 1)
      line += 16
      if op in self.round_credits:
        line, credit = plus(line, mul(epoch, 16)), 1
      return [*self.gate(num(frm.ne(0)), [fw_call(cfg.FW_BCAST, line, 0, plus(frm, noc1), 0, 0)]),
              *self.gate(num(to.ne(0)), [fw_call(cfg.FW_WAIT, line, credit),
                fw_call(cfg.FW_SEND, to, self.addr(op.out), self.addr(src), nbytes(src), arrival, target, 0, 0)]),
              fw_call(cfg.FW_WAIT, 0, 0), *self.gate(num(frm.ne(0)), [fw_call(cfg.FW_WAIT, arrival, target)]), *self.post(posts, NCRISC)]
    there, here = [e for e in posts if e.ring is self.bufs[op.writes[0]]], [e for e in posts if e.ring is not self.bufs[op.writes[0]]]
    flag, done = ((0, 0) if e is None else (self.ctr[e], plus(self.epoch(e.path), 1)) for e in (next(iter(there), None), next(iter(here), None)))
    return [*self.gate(num(frm.ne(0)), [fw_call(cfg.FW_BCAST, line, 0, plus(frm, noc1), 0, 0)]),
            *self.gate(num(to.ne(0)), [fw_call(cfg.FW_WAIT, line, plus(self.epoch(self.path[op]), 1)),
                                  fw_call(cfg.FW_SEND, to, self.addr(op.out), self.addr(src), nbytes(src), *flag, *done)]),
            *self.gate(num(to.eq(0)), self.post(here[:1], NCRISC)), *self.post(here[1:], NCRISC), *self.gate(num(frm.eq(0)), self.post(there, NCRISC))]

  def gather(self, op:Op, posts:list[Edge]) -> list[UOp]:
    """All-to-one L1 gather over NoC1: senders write their slice to leader's L1 and atomically increment arrival; leaders wait for count."""
    (src, to, count), arrival, noc1 = op.args, self.sent[op], 1 << 24
    return [*self.gate(num(to.ne(0)), [
              fw_call(cfg.FW_SEND, to, self.addr(op.out), self.addr(src), nbytes(src), 0, 0, 0, 0),
              fw_call(cfg.FW_WAIT, 0, 0),
              fw_call(cfg.FW_BCAST, arrival, 0, plus(to, noc1), 0, 0)]),
            *self.gate(num(count.ne(0)), [fw_call(cfg.FW_WAIT, arrival, count)]),
            *self.post(posts, NCRISC)]

  def bcast_l1(self, op:Op, posts:list[Edge]) -> list[UOp]:
    """One-to-all in-place L1 multicast over NoC1: peers credit leader, leader calls FW_BCAST with trailing arrival flag."""
    (_, cores, me, lead, coord, rect), arrival, noc1 = op.args, self.sent[op], 1 << 24
    cred, target = arrival + 16, plus(self.epoch(self.path[op]), 1)
    return [*self.gate(num(me.ne(lead)), [
              fw_call(cfg.FW_BCAST, cred, 0, plus(coord, noc1), 0, 0),
              fw_call(cfg.FW_WAIT, arrival, target)]),
            *self.gate(num(me.eq(lead)), [
              *self.gate(num(cores > 1), [fw_call(cfg.FW_WAIT, cred, mul(target, plus(cores, -1)))]),
              fw_call(cfg.FW_BCAST, self.addr(op.out), nbytes(op.out), rect, arrival, target)]),
            *self.post(posts, NCRISC)]

  def stream(self, op:Op, nest:tuple[Loop, ...], wait:Edge|None, post:Edge|None) -> list[UOp]|None:
    """A loop nest that only moves one ring's slots is one FW_STREAM call, if its DRAM address advances evenly. None: it isn't"""
    src, out = op.args[0], op.out
    local, dram = (out, src) if op.kind == "read" else (src, out)
    b, off = self.bufs[base(local)], Affine.of(offset(dram), dram.dtype.itemsize)
    inner, outer = nest, [l for l in b.path[1:len(b.path)-len(nest)] if l.cond is None or l in self.counts]
    if b.path[-len(nest):] != nest or nbytes(local)*b.depth != b.size or len(op.args) > 1 and op.code is None: return None
    if len(runs(dram)) > 1 or len(runs(local)) > 1: return None
    counters = {l.r for l in inner}
    if any(r in t.ranges for t in off if t is not None and t not in counters for r in counters): return None
    if any(l in self.counts for l in inner): return None
    total, loops, step = prod_n(l.n for l in inner), [l for l in inner if not isinstance(l.n, int) or l.n != 1], off.get(inner[-1].r, 0)
    if any(not isinstance(l.n, int) for l in loops[1:]): return None
    if step < 0 or any(off.get(l.r, 0) != step * prod(cast(int, x.n) for x in loops[i+1:]) for i,l in enumerate(loops)): return None
    first = mul(self.epoch(b.path[:len(b.path)-len(nest)]), total)
    # with nobody to free the slots it would wait for room for ever (including on later outer-loop trips when first > 0)
    if wait is None and (op.kind == "write" or prod(max_trips(l.n) for l in b.path) > b.depth): return None
    shared = isinstance(op.code, SHARE)
    if shared and (outer or post is None or op not in self.posts_itself or self.credit_mul[op] > 1): return None
    args = self.stream_args + 64*(op.kind == "write")
    def call(rect:UOp|int=0, cred:int=0, peers:UOp|int=0, me:UOp|int=0) -> list[UOp]:
      vals = (ptr(self.kernargs[base(dram).arg.slot]), off.without(*(l.r for l in inner)).uop, step, self.l1_base(b), nbytes(local), b.depth, total,
              self.zero if wait is None else self.ctr[wait], self.zero + 4 if post is None else self.ctr[post], first, rect, cred, peers, me)
      return [*(mem_st(args + 4*i, v) for i,v in enumerate(vals)), FENCE, fw_call(FW_STREAM, args)]
    if not shared: return call()
    cores, me, lead, coord, rect = op.args[1:]
    peer = self.loop(num(total - b.depth) if isinstance(total, UOp) else total - b.depth,
                lambda i: [fw_call(cfg.FW_WAIT, self.ctr[cast(Edge, wait)], i+1),
                           fw_call(cfg.FW_BCAST, plus(mul(me, 16), self.credits[op] + 16), 0, coord, 0, 0)])
    return [*self.gate(num(me.eq(lead)), call(rect, self.credits[op] + 16, cores, lead)), *self.gate(num(me.ne(lead)), peer)]

  def landed(self, x:Loop|Op, path:tuple[Loop, ...], waited:set[Op]) -> list[UOp]:
    """A peer sees a multicast only by its flag: before what x read is handed over, wait for those that don't post it themselves."""
    by_addr:dict[int, tuple[Op, UOp]] = {}
    for o in ops(x):
      if o not in self.credits or o in self.posts_itself: continue
      waited.add(o)
      if self.path[o] == path:
        target = plus(mul(self.epoch(path), self.credit_mul[o]), 1 + self.credit_step[o])
      else:
        n = plus(self.epoch(path), 1)
        for l in self.path[o][len(path):]: n = self.count(l) if l in self.counts else mul(n, l.n)
        target = mul(n, self.credit_mul[o])
      by_addr[self.credits[o]] = (o, target)
    return [fw_call(cfg.FW_WAIT, addr, target) for addr,(_,target) in by_addr.items()]

  # ***** streams *****

  def risc(self, t:int) -> list[UOp]:
    self.t, self.lds = t, {}
    waited_shares:set[Op] = set()
    brisc_reads = {u for o in ops(self.root) if o.risc == BRISC for u in (*o.reads, *o.loads)} if t == BRISC else set()
    def body(l:Loop, path:tuple[Loop, ...]) -> tuple[list[UOp], list[UOp]]:
      """What runs before the loop, and in it"""
      pre, out = list[UOp](), list[UOp]()
      for i,x in enumerate(l.body):
        mine = [o for o in ops(x) if o.risc == t]
        waits = [e for e in self.es if e.path[-1] is l and e.c == t and e.at_c == i]
        posts = [e for e in self.es if e.path[-1] is l and e.p == t and e.at_p == i]
        if not mine: continue
        if isinstance(x, Loop):
          for e in waits: out += self.wait(e)
          nest, y = list[Loop](), cast("Loop|Op", x)
          while isinstance(y, Loop) and y.cond is None and len(b:=[z for z in y.body if any(o.risc == t for o in ops(z))]) == 1:
            nest, y = [*nest, y], b[0]
          if nest and t >= BRISC and isinstance(y, Op) and y.kind in ("read", "write"):
            on = [e for e in self.es if any(e.path[-1] is n for n in nest)]
            ins, outs = [e for e in on if e.c == t and e.path[-1].body[e.at_c] is y], [e for e in on if e.p == t and e.path[-1].body[e.at_p] is y]
            alone = len(ins) + len(outs) == sum((e.c == t) + (e.p == t) for e in on) and len(ins) < 2 and len({self.ctr[e] for e in outs}) < 2
            if alone and (s:=self.stream(y, tuple(nest), next(iter(ins), None), next(iter(outs), None))) is not None:
              out += [*s, *self.post(posts, t)]
              continue
            if debug_enabled("warn", self.name):
              moved = self.bufs[(y.writes or y.reads)[0]].name
              print(f"TT: {self.name} {NAMES[t]} runs a {y.kind} of {moved} a slot at a time, not as a FW_STREAM")
          p, b_ = body(x, (*path, x))
          out += p
          r = cast(UOp, x.r)
          none = {q:r.const_like(0) for q in (r, *self.resolve([r]))}
          if isinstance(x.n, int) and x.n == 0: pass
          elif x.cond is not None and not isinstance(x.n, int): out += self.gate(x.cond, [u.substitute(none) for u in b_])
          elif isinstance(x.n, int) and x.n == 1: out += [u.substitute(none) for u in b_]
          else: out += [r, *b_, UOp(Ops.NOOP).end(r)]
          if x in self.counts: out += [mem_st(self.counts[x] + 4*t, plus(self.count(x), x.n)), FENCE]
        elif x.kind == "exchange":
          for e in waits: out += self.wait(e)
          out += self.exchange(x)
        elif x.kind == "send":
          for e in waits: out += self.wait(e)
          out += self.send(x, posts)
          posts = []
        elif x.kind == "gather":
          for e in waits: out += self.wait(e)
          out += self.gather(x, posts)
          posts = []
        elif x.kind == "bcast_l1":
          for e in waits: out += self.wait(e)
          out += self.bcast_l1(x, posts)
          posts = []
        elif t >= BRISC and x.kind != "raw":
          # a transfer posts its own buffer's counter when it lands
          own = self.bufs[(x.writes or x.reads)[0]]
          w = next((e for e in waits if e.ring is own and e.lag), None) if x.kind == "read" else None
          p_ = next((e for e in posts if e.ring is own), None) if x not in self.credits or x in self.posts_itself else None
          for e in waits:
            if e is not w: out += self.wait(e)
          with written(self.lines[x]): out += self.dma(x, w, p_)
          posts = [e for e in posts if p_ is None or self.ctr[e] != self.ctr[p_]]
        else:
          for e in waits: out += self.wait(e)
          # statements don't wait for the NoC or the thread, which may still be moving what an op of this same RISC was given
          if x.kind == "raw" and x.args and any(o is not x and o.risc == t and any(self.bufs[u].l1 for u in o.uses & x.uses) for o in ops(self.root)):
            out += [SETTLE] if t < BRISC else [fw_call(cfg.FW_WAIT, 0, 0), FENCE]
          if t >= BRISC: out += self.raw(x)
          else:
            with written(self.lines[x]): p, b_ = self.trisc_op(x, l)
            pre += p
            out += b_
        if t == BRISC and (posts or isinstance(x, Op) and x in self.credits and x.writes[0] in brisc_reads):
          out += self.landed(x, path, waited_shares)
        out += self.post(posts, t)
      return self.resolve(pre), self.resolve(out)
    pre, out = body(self.root, (self.root,))
    if t == BRISC:
      # Any multicast into a persistent L1 tensor with no consumer in this kernel must finish landing before BRISC exits.
      unwaited:dict[int, UOp] = {}
      for o in ops(self.root):
        if o not in self.credits or o in self.posts_itself or o in waited_shares: continue
        if len(self.path[o]) == 1:
          target = UOp.const(1 + self.credit_step[o], dtypes.int)
        else:
          n:UOp|int = UOp.const(1, dtypes.int)
          for l in self.path[o][1:]: n = self.count(l) if l in self.counts else mul(n, l.n)
          target = mul(n, self.credit_mul[o])
        unwaited[self.credits[o]] = target
      if unwaited: out += self.resolve([fw_call(cfg.FW_WAIT, addr, target) for addr,target in unwaited.items()])
    # a free slot is a credit: the semaphore of a ring's return edge starts at its depth
    back = dict[int, list[Edge]]()
    for e,s in self.sem.items():
      if e.c == t and e.lag: back.setdefault(s, []).append(e)
    start = tx(*(tt.SEMINIT(max=15, init=g[0].lag * min(sum(o.path[-1] is e.path[-1] for o in g) for e in g), sems=1 << s)
                 for s,g in back.items()))
    work = [*start, *pre, *out, *([fw_call(cfg.FW_WAIT, 0, 0)] if t >= BRISC else [])]
    if const(self.cores_uop) is None: work = self.gate(num(UOp.special(self.cores, "core_id").cast(dtypes.int) < self.cores_uop), work)
    return work

  def estimates(self) -> Estimates:
    # Logical arithmetic (one 16-wide dot per output, independent of fidelity). As in Estimates.from_uops,
    # cap DRAM traffic at the parameter size per direction. L1 counts every transfer, including multicast recipients.
    def trips(n:sint) -> sint:
      if isinstance(n, int): return n
      if refs(n): return 1  # what L1 holds isn't known here
      if n.ranges or any(u.op is Ops.SPECIAL for u in n.toposort()): return int(n.vmax)
      return int(n.vmin) if n.vmin == n.vmax else n.cast(dtypes.weakint)
    flops:sint = 0
    l1:sint = 0
    traffic:dict[tuple[int, str], sint] = {}
    cores = trips(self.cores_uop)
    for o,path in self.path.items():
      count = cores * prod(trips(l.n) for l in path)
      elems = count * int(prod(o.out.shape))
      if o.kind == "mvmul": flops += elems * 2 * 16
      elif o.kind == "elw": flops += elems * (1 + int(o.code.acc or o.code.op is Ops.MUL))
      elif o.expr is not None:
        flops += elems * sum(2 if u.op is Ops.MULACC else 1 for u in o.expr.toposort() if u.op in GroupOp.ALU) // len(self.sfpu_runs(o)[1])
      elif isinstance(o.code, SFPMACRO):
        # Count arithmetic issued by a load, not the instructions captured during template setup.
        for w in map(tt.decode, o.code.words):
          if w is None: continue
          work = [w]
          if w.op is tt.TensixOp.SFPLOADMACRO and (idx:=int(w.fields()["lreg"])>>2) < len(o.code.seqs):
            seq = o.code.seqs[idx]
            work = [v for field in (seq.simple, seq.mad, seq.round) if field and field[0] < len(o.code.templates)
                    and (v:=tt.decode(o.code.templates[field[0]])) is not None]
          units = (tt.SfpuSubunit.MAD, tt.SfpuSubunit.SIMPLE, tt.SfpuSubunit.ROUND)
          flops += elems * sum(2 if v.op is tt.TensixOp.SFPMAD else 1 for v in work if v.sfpu_subunit in units)
      if o.kind in ("read", "write"):
        buf = base(o.args[0] if o.kind == "read" else o.out)
        key = (buf.arg.slot, o.kind)
        size = count * nbytes(o.out)
        l1 += size
        if isinstance(o.code, SHARE): size //= max(1, int(o.args[1].vmin))
        traffic[key] = smin(traffic.get(key, 0) + size, buf.max_numel() * buf.dtype.itemsize)
      elif o.kind in ("unpack", "pack", "send", "gather", "bcast_l1", "exchange"): l1 += count * nbytes(o.out)
      elif o.kind == "todst": l1 += count * nbytes(o.args[0])
    return Estimates(flops, l1, sum(traffic.values())).simplify()

  def reads_more(self) -> bool:
    moved = {"read": 0, "write": 0}
    def go(l:Loop, n:int):
      for x in l.body:
        if isinstance(x, Loop): go(x, n*max_trips(x.n))
        elif x.kind in moved: moved[x.kind] += n*nbytes(x.out)
    go(self.root, 1)
    return moved["read"] > 2*moved["write"]

def step(lreg:int, by:int) -> tt.Tensix: return tt.SFPIADD(imm=by, src=lreg, dest=lreg, mode=5)
def macro(c:SFPMACRO, row:int) -> tuple[list[tt.Tensix], list[tt.Tensix], list[tt.Tensix]]:
  """SFPLOADMACRO's state, the body, and the NOPs that let the last scheduled instructions finish"""
  ws, tmpl, U = [tt.decode(w) for w in c.words], [tt.decode(w) for w in c.templates], tt.SfpuSubunit
  check(all(w is not None and w.is_sfpu for w in (*ws, *tmpl)), "sfpmacro takes SFPU words")
  check(len(tmpl) <= 4 and len(c.seqs) <= 4, "SFPLOADMACRO has 4 templates and 4 sequences")
  check(ws and isinstance(ws[-1], tt.SfpuMem), "the last word is a load, store or macro: it steps to the next rows")
  # an instruction whose VD is 12 + i is captured as template i
  setup, late = [cast(tt.Tensix, cast(Any, w).replace(dest=12+i)) for i,w in enumerate(tmpl)], 0
  def field(unit, x:tuple[int, ...]|None) -> int:
    if x is None: return 0
    t, delay, flags = (*x, 0)[:3]
    check(0 <= t < len(tmpl) and 0 <= delay < 8 and flags & 0x3f == 0, f"macro sequence {x}")
    check(cast(tt.Tensix, tmpl[t]).sfpu_subunit is unit or cast(tt.Tensix, tmpl[t]).op is tt.TensixOp.SFPNOP,
          f"{cast(tt.Tensix, tmpl[t]).name} doesn't run on {unit.name}")
    return flags | delay << 3 | (4+t)
  for i,s in enumerate(c.seqs):
    check(isinstance(s, Seq), "seqs are Seq")
    if s.simple and s.round and s.simple[1] == s.round[1]:
      check(bool((*s.simple, 0)[2] & 0x40) != bool((*s.round, 0)[2] & 0x40), "Simple and Round in one cycle: one of them, not both, writes LReg[16]")
    if s.simple and s.mad and cast(tt.Tensix, tmpl[s.simple[0]]).op is tt.TensixOp.SFPSWAP:
      check(s.mad[1] != s.simple[1], "MAD can't run in SFPSWAP's cycle")
    v = field(U.SIMPLE, s.simple) | field(U.MAD, s.mad) << 8 | field(U.ROUND, s.round) << 16
    if s.store is not None:
      delay, flags = (*s.store, 0)[:2]
      # past that the store lands after Dst has been let go to the FPU, the unpacker or the packer
      check(0 <= delay <= 4 and flags & 0x3f == 0, "a store's delay is at most 4")
      v |= (flags | delay << 3 | 3) << 24
    late = max([late, *(x[1] for x in (s.simple, s.mad, s.round) if x), *(s.store[:1] if s.store else ())])
    setup += [tt.SFPLOADI(lreg=0, mode=tt.LoadImm.UPPER, imm=v >> 16), tt.SFPLOADI(lreg=0, mode=tt.LoadImm.LOWER, imm=v & 0xffff),
              tt.SFPCONFIG(target=4+i)]
  if c.seqs: setup += [tt.SFPCONFIG(imm=int(c.store_format), target=8, mode=1), tt.SFPNOP()]
  setup += [cast(tt.Tensix, tt.decode(w)) for w in c.setup]  # after the sequences, which go through LReg 0
  body = [w.replace(addr=w.addr + row) if isinstance(w, tt.SfpuMem) else cast(tt.Tensix, w) for w in ws]
  return setup, body, [tt.SFPNOP()]*(late+2 if c.seqs else 0)

def _assemble_streams(streams:dict[int, list[UOp]], reserved:dict[int, int], img:Image, kernargs:dict[int, int],
                      name:str, info:TTStreamsInfo|None=None) -> bytes:
  passes = debug_enabled("passes", name)
  entry = {}
  special = {"core_id": cfg.CORE_ID, "core_x": cfg.CORE_X, "core_y": cfg.CORE_Y}
  for t in (BRISC, NCRISC, UNPACK, MATH, PACK):
    def show(what:str, s:list[UOp], t=t):
      if VIZ: graph_rewrite(UOp(Ops.LINEAR, src=tuple(s)), PatternMatcher([]), name=f"{NAMES[t]} {what}")
      if passes: print(f"--- {NAMES[t]} {what} ({name})\n" + listing(s, info))
    stream = streams[t]
    show("instructions", stream)
    if t < BRISC and stream: stream = lower_trisc(stream, t, reserved.get(t, 0), show, trace=bool(VIZ or passes), name=name)
    asm = RV32Renderer().assemble(stream, base=lambda size: img.location(size), gp_base=img.gp_base(), tp_base=cfg.INSTRN_BUF,
                                  put_rodata=img.put_rodata, special=special, kernargs=kernargs, name=NAMES[t], show=show)
    entry[t] = img.put(asm)
  image = img.binary((entry[BRISC], entry[NCRISC], entry[UNPACK], entry[MATH], entry[PACK]))
  print_program(image, name, info)
  return image

@dataclass(frozen=True)
class TTStreamsInfo:
  """What the disassembler names addresses, arguments and semaphores by"""
  name:str
  estimates:Estimates
  params:tuple[tuple[int, str], ...]
  buffers:tuple[tuple[int, int, int, str], ...]
  counters:tuple[tuple[int, str], ...]
  sems:tuple[tuple[int, str], ...]
  def __str__(self): return f"{self.name}  {len(self.buffers)} buffers  {len(self.counters)} counters  {len(self.sems)} semaphores"
  def ctrl_name(self, addr:int) -> str|None: return dict(self.counters).get(addr)
def unordered(l:Loop, stores:dict[Op, UOp]) -> list[tuple[Op, Op]]:
  """The neighbours whose order was the linearizer's to choose"""
  sides = [(ops(x), x) for x in l.body if ops(x)]
  return [*((a[-1], b[0]) for (a,_),(b,_) in zip(sides, sides[1:]) if stores[a[-1]] is not stores[b[0]] and
            not {stores[o] for o in a} & set(UOp.sink(*(stores[o] for o in b)).toposort())),
          *(p for x in l.body if isinstance(x, Loop) for p in unordered(x, stores))]
def handoff(e:Edge) -> str: return f"{NAMES[e.p]} -> {NAMES[e.c]}  {e.name}" + (f"  lag {e.lag}" if e.lag else "")
def streams_info(k:Lower, sink:UOp, estimates:Estimates) -> TTStreamsInfo:
  params = {p.arg.slot:p for p in sink.toposort() if p.op is Ops.PARAM and p.arg.slot in k.kernargs}
  return TTStreamsInfo(sink.arg.name, estimates,
    tuple((off, f"p{i} {params[i].dtype.name}{params[i].shape}") for i,off in k.kernargs.items()),
    tuple((b.at, b.size if b.l1 and not b.is_param else 0, b.u.arg.slot, b.name) for b in k.bufs.values()),
    tuple((a, handoff(e)) for e,a in k.ctr.items()), tuple((s, handoff(e)) for e,s in k.sem.items()))

def compile_kernel(sink:UOp) -> bytes: return assemble(sink)[0]

def assemble(sink:UOp) -> tuple[bytes, Estimates|None]:
  with written(None, sink.arg.name): return _assemble(sink)
def _assemble(sink:UOp) -> tuple[bytes, Estimates|None]:
  name = sink.arg.name
  if VIZ: graph_rewrite(sink, PatternMatcher([]), name="kernel UOps")
  params = tuple(sorted((u for u in sink.toposort() if u.op is Ops.PARAM and u.addrspace in (AddrSpace.GLOBAL, AddrSpace.LOCAL, AddrSpace.ALU)),
                        key=lambda p: p.arg.slot))
  if (l2:=next((u.arg.code for u in sink.src if u.op is Ops.NATIVE and isinstance(u.arg.code, L2)), None)) is not None:
    cores_uop = next(u.src[0] for u in sink.src if u.op is Ops.SPECIAL and u.arg == "cores")
    cores = int(cores_uop.vmax)
    img = Image()
    img.active, img.flags = cores, l2.flags
    if l2.ctrl: img.bss = (KERNEL_CTRL, KERNEL_CTRL + l2.ctrl)
    roles = {u.arg.risc: (list(u.src), u.arg.replay) for u in sink.src if u.op is Ops.LINEAR and isinstance(u.arg, Role)}
    streams = {t: (Loops().gate(num(UOp.special(cores, "core_id").cast(dtypes.int) < cores_uop), s) if const(cores_uop) is None and s else s)
               for t in range(5) for s in (roles.get(t, ([], 0))[0],)}
    if debug_enabled("uir", name): print(render_uir(sink))
    image = _assemble_streams(streams, {t: roles.get(t, ([], 0))[1] for t in range(5)}, img, kernarg_offsets(params), name)
    return image, None
  k, img = Lower(sink, params), Image()
  estimates = sink.arg.estimates or k.estimates()
  info = None
  if profiling() or debug_enabled("passes", name) or debug_enabled("asm", name): info = streams_info(k, sink, estimates)
  if info is not None and tracing: tracing[-1].info = info
  if VIZ:
    from tinybh.hw.viz import trace_schedule
    trace_schedule(k, info)
  img.active, img.flags, img.l1_end = k.cores, PROG_READ_PORTS if k.reads_more() else 0, k.l1_end
  if k.exchange_bytes:
    img.flags |= PROG_EXCHANGE
    img.exchange = (k.exchange_bytes, k.rounds)
  img.bss = (KERNEL_CTRL, KERNEL_CTRL + k.ctrl)
  if debug_enabled("place", name):
    print(f"TT: {name} on {k.cores} cores")
    for b in k.bufs.values(): print(f"  {(f'p{b.u.arg.slot}' if b.is_param else hex(b.at)) if b.l1 else f'row {b.at}':>8}  {b.name}")
  if debug_enabled("sync", name):
    print(f"TT: {name} synchronization")
    for e in k.es: print(f"  {f'sem{k.sem[e]}' if e.sem else hex(k.ctr[e]):>8}  {handoff(e)}")
  if not k.structured and debug_enabled("warn", name):
    for a,b in unordered(k.root, k.stores): print(f"TT: {name}: nothing says that the {a.kind} into {a.out.shape} is before the {b.kind} into {b.out.shape}: "
                                                  "tie them with .after() if it matters, or write the kernel in tinybh.dsl, which runs as written")
  if debug_enabled("uir", name): print(render_uir(sink))
  reserved = {t:max([0, *(o.code.replay for o in ops(k.root) if o.risc == t and isinstance(o.code, RAW))]) for t in range(5)}
  image = _assemble_streams({t: k.risc(t) for t in range(5)}, reserved, img, k.kernargs, name, info)
  return image, estimates
