"""Zero-UOp 5-RISC Blackhole compiler backend: memory SSA -> Program binary + editable RV32/Tensix assembly."""
from __future__ import annotations
import functools, itertools, struct, sys
from dataclasses import replace
from typing import Any, Callable, cast
from tinybh.dtype import AddrSpace, DType, dtypes
from tinybh.helpers import VIZ, getenv, prod, round_up
from tinybh.hw import cfg, tensix as tt
from tinybh.hw.program import (CTRL_MAX, DATA_BASE, GRID_ROWS, Image, KERNEL_CTRL, L1_END, PROG_EXCHANGE, PROG_READ_PORTS,
                               L1Overflow, PROG_WARN_BYTES, worker_x)
from tinybh.kernel.asm import RInst, RV32Builder, S0, ZERO, assemble_rv32, _s32
from tinybh.kernel.ir import (Atomic, Barrier, BRISC, Copy, Elw, Gather, Group, Kernel, LINK, LParam, LUnary, Loop, MATH, Mov, Mvmul,
                              NCRISC, Node, PACK, Pack, Release, SRCA, SRCB, Send, SfpMacro, Sfpu, Stmt, Transpose, UNPACK, Unpack, When, ZeroDst,
                              bind_lane, dtype_fmt_name as _fmt_name, effect, iter_stmts)
from tinybh.kernel.lregs import (Compiled, FMT as SFPU_FMT, SFPUError, SFPU_MACRO_OPS, at as lreg_at, compile_sfpu,
                                 fold_cols, fold_rows, interleave2, iter_lane, lreg, lregs_of, sfpu_macro_for, subst_lane)
from tinybh.kernel.place import (CompileError, PlacedBuf, around, check, check_dst, collect_bufs, dst_row, half_rows,
                                 node_trips, normalize_core_whens, place_dst, place_l1, reuse_dst, seed_dst_validity, tiles_per_half, touched, wide, write_ports, ALL_PORTS)
from tinybh.kernel.sym import Const, Sym, Var, _split_add, _term_coeff, is_core_only, sym
from tinybh.kernel.sync import (Edge, color_semaphores, compute_edges, reduce_edges, stmt_riscs, verify_sfpu_overlap, verify_sync,
                                write_port_edges)
from tinybh.kernel.tensix import (TxItem, TxLoop, TxSettle, TxSfpuDrain, TxSfpuSetup, TxStoreCtr, TxWaitCtr, TxWhen,
                                  lower_trisc, tx, tx_config, tx_config_dyn, tx_dyn)
from tinybh.kernel.view import Buf, View
from tinybh.queue import Program

NAMES = {UNPACK: "TRISC0 unpack", MATH: "TRISC1 math", PACK: "TRISC2 pack", BRISC: "BRISC", NCRISC: "NCRISC"}
S = tt.Stall
STREAM_MAX_DIMS, STREAM_MAX_STREAMS, STREAM_PEER, STREAM_BYTES = 6, 8, 1, 80

@functools.lru_cache(maxsize=512)
def _warn_once(msg): print(msg, file=sys.stderr)

def _inner_runs(v:View) -> list[tuple[int, int]]:
  rs = list(reversed(v.runs()))
  if not rs: return [(1, 1)]
  out: list[tuple[int, int]] = []
  for cnt, st in rs:
    check(isinstance(cnt, int) and isinstance(st, int), f"dynamic stride/shape run in {v.render()}")
    out.append((int(cnt), int(st)))
  return out

def _exact_div(s:Sym, d:int) -> Sym|None:
  if d == 1: return s
  const, terms = 0, dict[Sym, int]()
  for p in _split_add(s):
    if isinstance(p, Const): const += int(p.val)
    else:
      t, k = _term_coeff(p)
      terms[t] = terms.get(t, 0) + k
  if const % d != 0 or any(k % d != 0 for k in terms.values()): return None
  acc: Sym = Const(const // d)
  for t, k in terms.items():
    if k: acc = acc + t * (k // d)
  return acc

def _linear_coeff(s:Sym, v:Var) -> tuple[int, Sym]|None:
  const, k_v, rest = 0, 0, cast(Sym, Const(0))
  for p in _split_add(s):
    if isinstance(p, Const): const += int(p.val)
    else:
      t, k = _term_coeff(p)
      if t == v: k_v += k
      elif v in t.vars(): return None
      else: rest = rest + t * k
  return k_v, rest + const

def _kernarg_offsets(params:tuple[Buf|Var, ...]) -> dict[int, int]:
  offs, off = {}, 0
  for p in sorted(params, key=lambda x: x.slot):
    sz = 8 if isinstance(p, Buf) else 4
    offs[p.slot] = off = round_up(off, sz)
    off += sz
  return offs

def _step_lreg(reg:int, by:int) -> tt.Tensix:
  return tt.SFPIADD(imm=by & 0xfff, src=reg, dest=reg, mode=5)

def _load_lreg(reg:int, v:Sym) -> list[TxItem]:
  return [tx_dyn(tt.SFPLOADI(lreg=reg, mode=tt.LoadImm.UPPER), (v >> 16) & 0xffff, dst_mask=0),
          tx_dyn(tt.SFPLOADI(lreg=reg, mode=tt.LoadImm.LOWER), v & 0xffff, dst_mask=0)]

def _macro(s:SfpMacro, row:int, offsets:list[int]) -> tuple[list[tt.Tensix], list[tt.Tensix], int]:
  O, U = tt.TensixOp, tt.SfpuSubunit
  def decode(word, setup=False):
    w = tt.decode(word) if 0 <= word < 2**32 else None
    check(w is not None and w.is_sfpu and not w.check_hw(), "sfpmacro takes valid SFPU words only")
    if isinstance(w, tt.SfpuConfig):
      check(setup and w.target in (12,13,14), "SFPCONFIG may only set macro constants in setup")
    elif not isinstance(w, tt.SfpuMem):
      check(w.op not in tt._SFPU_NO_LREG_WRITE, "raw SFPU condition-code control is not a pure compute operation")
    return w
  ws, tmpl = list(map(decode,s.words)), list(map(decode,s.templates))
  check(len(tmpl) <= 4 and len(s.seqs) <= 4, "SFPLOADMACRO has 4 templates and 4 sequences")
  check(all(hasattr(w, "dest") and w.sfpu_subunit in (U.SIMPLE,U.MAD,U.ROUND) for w in tmpl), "invalid macro template")
  formats = (SFPU_FMT[s.dst.dtype], 0) if s.dst.dtype is dtypes.f32 else (SFPU_FMT[s.dst.dtype],)
  check(any(isinstance(w, tt.SfpuMem) for w in ws), "sfpmacro needs at least one memory instruction")
  for w in ws:
    if isinstance(w, tt.SfpuMem):
      macro = w.op is O.SFPLOADMACRO
      check(not w.addr_mod and (w.addr & ~int(macro)) in offsets, "macro memory address escapes its Dst span")
      check(w.format in formats, "macro format does not match Dst")
      if macro: check(int(w.lreg) >> 2 < len(s.seqs), "missing macro sequence")
      else: check(w.lreg < 8, "macro memory operation needs a writable LReg")
    else: check(not w.lreg_writes & ~255, "macro writes a reserved LReg")
  if s.seqs: check(s.store_format in formats, "macro store format does not match Dst")
  setup: list[tt.Tensix] = []
  for i, w in enumerate(tmpl):
    if isinstance(w, tt.SfpuLutFp32):
      setup.append(w.replace(dest=(w.dest & ~15) | (12 + i)))
    elif hasattr(w, "dest") and int(cast(Any, w).dest) >= 12:
      setup += [tt.SFPLOADI(lreg=0, mode=tt.LoadImm.UPPER, imm=int(w) >> 16),
                tt.SFPLOADI(lreg=0, mode=tt.LoadImm.LOWER, imm=int(w) & 0xffff),
                tt.SFPCONFIG(target=i), tt.SFPNOP()]
    else:
      setup.append(cast(tt.Tensix, cast(Any, w).replace(dest=12 + i)))
  late = 0
  def field(unit, x:tuple[int, ...]|None) -> int:
    if x is None: return 0
    t, delay, flags = (*x, 0)[:3]
    check(0 <= t < len(tmpl) and 0 <= delay < 8 and flags in (0,64,128,192), f"macro sequence {x}")
    check(cast(tt.Tensix, tmpl[t]).sfpu_subunit is unit or cast(tt.Tensix, tmpl[t]).op is tt.TensixOp.SFPNOP,
          f"{cast(tt.Tensix, tmpl[t]).name} doesn't run on {unit.name}")
    return flags | (delay << 3) | (4 + t)
  for i, sq in enumerate(s.seqs):
    v = field(U.SIMPLE, sq.simple) | (field(U.MAD, sq.mad) << 8) | (field(U.ROUND, sq.round) << 16)
    if sq.store is not None:
      delay, flags = (*sq.store, 0)[:2]
      check(0 <= delay <= 4 and flags in (0,64,128,192), "a store's delay is at most 4")
      v |= (flags | (delay << 3) | 3) << 24
    late = max([late, *(x[1] for x in (sq.simple, sq.mad, sq.round) if x), *(sq.store[:1] if sq.store else ())])
    setup += [tt.SFPLOADI(lreg=0, mode=tt.LoadImm.UPPER, imm=v >> 16),
              tt.SFPLOADI(lreg=0, mode=tt.LoadImm.LOWER, imm=v & 0xffff),
              tt.SFPCONFIG(target=4 + i)]
  if s.seqs: setup += [tt.SFPCONFIG(imm=int(s.store_format), target=8, mode=1), tt.SFPNOP()]
  for word in s.setup:
    w = decode(word, setup=True)
    check(not isinstance(w, tt.SfpuMem) and not w.lreg_writes & ~255, "macro setup must be non-memory SFPU")
    setup.append(w)
  body = [w.replace(addr=w.addr + row) if isinstance(w, tt.SfpuMem) else cast(tt.Tensix, w) for w in ws]
  return setup, body, (late + 2 if s.seqs else 0)

# **** TileIR -> 5-RISC Lowering ****

def _gather_count(s:Copy, path:tuple[Loop|When, ...], cores:Sym) -> Sym:
  """Enumerate the static route once. A receiver waits for exactly its incoming writes."""
  assert isinstance(s.route, Gather)
  guards = [l.cond for l in path if isinstance(l, When)]
  check(isinstance(cores, Const) and all(is_core_only(x) for x in (s.route.to, s.src.offset, s.dst.offset, *guards))
        and all(l.n == 1 for l in path if isinstance(l, Loop)), "Gather requires one static transfer per participating core")
  n = int(cores.val)
  active = {}
  for c in range(n):
    x, y = divmod(c, GRID_ROWS)
    env = dict(core_id=c, core_x=x, core_y=y)
    if all(g.eval(env) for g in guards): active[64 * (y + 2) + worker_x(x)] = env
  counts, size = [0] * n, int(s.src.nbytes)
  writes: dict[int, list[int]] = {}
  for env in active.values():
    to = s.route.to.eval(env)
    if not to: continue
    check(to in active, f"Gather targets inactive worker {to}")
    for v in (s.src, s.dst):
      off = v.offset.eval(env) * v.dtype.itemsize
      check(0 <= off <= v.buf.slot_bytes - size, f"Gather outside {v.render()} on core {env['core_id']}")
    writes.setdefault(to, []).append(off)
    counts[active[to]['core_id']] += 1
  for to, offsets in writes.items():
    offsets.sort()
    check(all(b - a >= size for a,b in zip(offsets, offsets[1:])), f"Gather writes overlap on worker {to}")
  # Fold contiguous receivers with the same fan-in into a single test.
  cid, count, start = Var("core_id", 0, n-1, "special"), Const(0), 0
  for fan, group in itertools.groupby(counts):
    stop = start + len(list(group))
    if fan:
      cond = cid.eq(start) if stop == start+1 else (cid >= start) & (cid < stop)
      count = cond.where(fan, count)
    start = stop
  return count

class TileEmitter:
  def __init__(self, kernel:Kernel, *, l1_limit:int|tuple[int,...]=L1_END):
    self.kernel = kernel
    self.name = kernel.name
    self.cores_sym = sym(kernel.cores)
    self.cores = int(self.cores_sym.vmax)
    self.kernargs = _kernarg_offsets(kernel.params)
    self._lid = itertools.count(1 << 20)
    self.warnings: list[str] = []
    self.root = Loop(Var("__kernel__", 0, 0, "loop"), 1, reuse_dst(normalize_core_whens(kernel.schedule(), self.cores)))

    # ZEROACC invalidates rows. Only materialized rows can feed the SFPU.
    seeds = seed_dst_validity(self.root)
    self.seeded = {s.dst.buf for s in seeds}
    self.bufs = collect_bufs(self.root, self.cores)
    place_dst(self.root, self.bufs)
    if bad_zeros := check_dst(self.root, self.bufs, seeds):
      z = next(iter(bad_zeros))
      raise CompileError(f"TT: empty({z.dst.render()}) is ZEROACC. Materialize it with D(0.0, ...) before SFPU use")
    self.l1_limit = l1_limit
    self.l1_end = place_l1(self.root, self.bufs, l1_limit=l1_limit, cores=self.cores)
    for pb in self.bufs.values():
      if pb.l1 and not pb.is_param and pb.depth == 1 and pb.buf.depth is not None and (trips := prod(node_trips(l) for l in pb.path)) > 1:
        self._warn(f"{pb.buf.label} has d=1 inside {trips}-trip loop (serializes DMA and Tensix). Omit d or use d=2..8")

    # Paths & varying-bound loop counters
    self.path: dict[Stmt, tuple[Loop|When, ...]] = {}
    self.count_bounds = {}
    def walk(l, path):
      for x in l.body:
        if isinstance(x, (Loop, When)):
          expr = sym(x.n) if isinstance(x, Loop) else x.cond
          if any(v.kind == "loop" for v in expr.vars()):
            visits = prod(node_trips(p) for p in path)
            check(visits * node_trips(x) < 2**31, "loop progress counter overflow")
            self.count_bounds[x] = max(0, visits-1) * node_trips(x)
          walk(x, (*path, x))
        else: self.path[x] = path
    walk(self.root, (self.root,))
    self.counts = {l: KERNEL_CTRL + 32*i for i,l in enumerate(self.count_bounds)}
    self.count_vars: dict[tuple[Loop|When, int], Var] = {}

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

    # Multicast credits, send/gather/bcast_l1 arrival flags, FW_STREAM args, exchange desc
    self.arrivals: dict[Copy, Sym] = {}
    self.credits: dict[Stmt, int] = {}
    self.ready: dict[Copy, int] = {}
    self.posts_itself: set[Stmt] = set()
    self.sent: dict[Stmt, int] = {}
    self.sync_send: set[Stmt] = set()
    self.round_credits: set[Stmt] = set()
    writers: dict[Buf, int] = {}
    for s in self.path:
      for b in s.writes: writers[b] = writers.get(b, 0) + 1

    for s, path in self.path.items():
      if isinstance(s, Copy) and isinstance(s.route, Group) and s.src.space is AddrSpace.GLOBAL:
        b = self.bufs[s.dst.buf]
        sole = path == b.path and writers[b.buf] == 1
        posts = any(e.ring is b and e.p == s.risc and e.path[-1].body[e.at_p] is s for e in self.ctr)
        if sole and posts: self.posts_itself.add(s)
        # Word 0 of each 16-byte line is a remote atomic counter. Word 1
        # of line 0 is the completion flag when no consumer counter is available.
        self.credits[s], at = at, at + 16*b.depth
        prior = self._prior(s)
        if prior and all(u is not b.buf and prod(node_trips(l) for l in around(self.root, u, b.buf)) == 1 for u in prior):
          self.ready[s], at = at, at + 16
        check(((prod(node_trips(l) for l in path)+b.depth-1)//b.depth) * (s.route.n.vmax-1) < 2**31, "multicast credit overflow")

    for s, path in self.path.items():
      if isinstance(s, Barrier) or isinstance(s, Copy) and isinstance(s.route, Group) and s.src.buf.l1:
        check(prod(node_trips(l) for l in path) * max(1, s.route.n.vmax-1) < 2**31, "group counter overflow")
        self.sent[s], at = at, at + (48 if isinstance(s, Barrier) else 32)
      elif isinstance(s, Copy) and isinstance(s.route, Gather):
        self.arrivals[s] = _gather_count(s, path, self.cores_sym)
        self.sent[s], at = at, at + 16
      elif isinstance(s, Copy) and isinstance(s.route, Send):
        b = self.bufs[s.dst.buf]
        sole = path == b.path and writers[b.buf] == 1
        posts = any(e.ring is b and e.p == s.risc and e.path[-1].body[e.at_p] is s for e in self.ctr)
        rounds = 1
        if any(vr.kind == "loop" for vr in (s.route.to.vars() | s.route.frm.vars())):
          self.round_credits.add(s)
          rounds = prod(node_trips(l) for l in path)
        overlaps = any(x is not b and x.overlaps(b) for x in self.bufs.values())
        if not sole or not posts or overlaps or s in self.round_credits: self.sync_send.add(s)
        self.sent[s], at = at, at + 16 * (rounds + int(s in self.sync_send))

    # Size per-RISC FW_STREAM descriptor arrays (+ dynamic N-D dims scratch if needed)
    max_streams = {BRISC: 0, NCRISC: 0}
    need_dyn_dims = {BRISC: False, NCRISC: False}
    def scan_streams(l:Loop|When, depth:int, has_dyn:bool):
      for t_ in (BRISC, NCRISC):
        dmas = [z for z in l.body if isinstance(z, Copy) and z.dma and t_ in stmt_riscs(z)]
        if dmas:
          max_streams[t_] = min(STREAM_MAX_STREAMS, max(max_streams[t_], len(dmas) if depth else 1))
          if depth > 1 and has_dyn: need_dyn_dims[t_] = True
      for z in l.body:
        if isinstance(z, Loop): scan_streams(z, depth + 1, has_dyn or not isinstance(sym(z.n), Const))
        elif isinstance(z, When): scan_streams(z, depth, has_dyn)
    scan_streams(self.root, 0, False)
    self.stream_args: dict[int, int] = {}
    self.stream_dims: dict[int, int] = {}
    at = round_up(at, 16)
    for t_ in (BRISC, NCRISC):
      if max_streams[t_]:
        self.stream_args[t_] = at
        at = round_up(at + max_streams[t_] * STREAM_BYTES, 16)
        if need_dyn_dims[t_]:
          self.stream_dims[t_] = at
          at = round_up(at + max_streams[t_] * STREAM_MAX_DIMS * 8, 16)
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

    verify_sync(self.root, self.es, self.sem, self.ctr, self.progress, self.sem_init, self.name, self.cores)
    verify_sfpu_overlap(self.root, self.es, self.name)
    self.shared_sfpu = len({s.risc for s in self.path if isinstance(s, (Sfpu, SfpMacro))}) > 1
    self._pinned_lregs: dict[int, set[int]] = {}
    for st in iter_stmts(self.root.body):
      if isinstance(st, Sfpu) and (ls := lregs_of(st.expr)):
        check(not self.shared_sfpu, "explicit LRegs cannot survive an SFPU thread handoff")
        self._pinned_lregs.setdefault(st.thread, set()).update(ls)

  def _warn_unrolled(self, block):
    # Distinguish lane arithmetic from reductions. A softmax chain can
    # contain twelve different operations, all represented by Sfpu nodes.
    def kind(x):
      if isinstance(x,Sfpu): return "reduce_"+x.reduce if x.reduce else getattr(x.expr,"op", type(x.expr).__name__)
      return type(x).__name__
    kinds = [kind(x) for x in block]
    for period in range(1, min(8, len(block)//12)+1):
      run = 0
      for i in range(period, len(kinds)):
        run = run+1 if kinds[i] == kinds[i-period] else 0
        if run == period*11:
          motif = ", ".join(kinds[i-period+1:i+1])
          self._warn(f"repeated {motif} (12+ times). Use loop(...) for a hardware loop instead of Python range(...)")
          break
      else: continue
      break
    for x in block:
      if isinstance(x,(Loop,When)): self._warn_unrolled(x.body)

  def _warn(self, msg:str):
    full = f"WARN {self.name}: {msg}"
    if full not in self.warnings: self.warnings.append(full)

  # **** Address, slot, epoch, Dst-slot mask helpers ****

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

  def dst_row(self, v:View) -> int:
    return dst_row(self.bufs[v.buf], v)

  def _dst_mask(self, *views:View, granularity:int=1, write=True) -> int:
    """Data, valid bits and the first operand's valid-bit write ports."""
    mask = 0
    for i,v in enumerate(views):
      rows = touched(self.bufs[v.buf], v, granularity)
      mask |= sum(1 << row for row in rows)
      if not i and write: mask |= write_ports(rows) << 2048
    return mask

  def dst_bank(self, v:View, t:int) -> TxItem:
    b = self.bufs[v.buf]
    return tx_config_dyn(cfg.THREAD.dst_offset, self.slot(b, t) * half_rows(v.dtype))

  def _ctr_target(self, e:Edge, t:int, wait:bool=False) -> Sym:
    ep = self.epoch(e.path, t)
    if e in self.progress:
      st_, rk = self.progress[e]
      return ep * st_ + rk
    return ep + (1 - (e.lag if wait else 0))

  def _tx_loop(self, n:int, body_fn:Callable[[Var], list[TxItem]]) -> list[TxItem]:
    if n <= 0: return []
    v = Var(f"__tl{next(self._lid)}", 0, max(0, n - 1), "loop")
    return [TxLoop(v, n, body_fn(v))]

  # **** TRISC emitters (return list[TxItem]) ****

  def _emit_unpack(self, v:View, unit:int, *, to_dst:View|None=None, transposed:bool=False,
                   by_row:bool=False, base:int=0, loop:Loop|When|None=None) -> tuple[list[TxItem], list[TxItem]]:
    fmt = _fmt_name(v.dtype)
    f, size, b, up = cfg.DTYPE_FMT[fmt], int(v.nbytes), self.bufs[v.buf], cfg.UNPACK[unit]
    n = size // f.bfp_face_bytes * 256 if f.bfp_face_bytes else size // f.itemsize
    rows = int(v.shape[0] if by_row else to_dst.shape[-2] if to_dst is not None else 16 if f.bfp_face_bytes else v.shape[-2])
    tiles, short = divmod(n, rows * 16)
    max_t = tiles_per_half(to_dst.dtype) if to_dst is not None else 4
    check(rows in (1, 2, 4, 8, 16) and v.shape[-1] == 16 and not short and 0 < tiles <= max_t,
          f"can't unpack {v.shape}: up to {max_t} tiles of 1, 2, 4, 8 or 16 rows")
    at_once = max(k for k in (4, 3, 2, 1) if tiles % k == 0) if rows == 16 else 1
    pieces, n = tiles // at_once, at_once * rows * 16
    check(pieces == 1 or not f.bfp_face_bytes, f"{tiles} BFP faces unpack 4 at a time")
    rs = _inner_runs(v)
    check(v.is_contiguous() or by_row and len(rs) == 2 and rs[0] == (tiles*16, 1), f"unpack needs a contiguous face: {v.render()}")
    pitch = rs[1][1] if len(rs) == 2 else n * pieces // rows
    if by_row:
      check(len(v.shape) == 4 and v.shape[2] == 1 and pitch % 16 == 0 and pitch <= 255 * 16 and rows <= 16,
            f"tileize requires [r, c, 1, 16] with pitch <= 4080, not {v.shape}")
      n, size = 16, rows * pitch * f.itemsize
    src_fmt, out_sz = f.src_fmt, (2 if f.src_fmt in (cfg.DataFormat.FLOAT16, cfg.DataFormat.FLOAT16_B) else f.itemsize)
    if to_dst is not None:
      check(tiles * rows * 16 == int(to_dst.numel) and int(to_dst.shape[-2]) == rows and (to_dst.dtype is v.dtype or bool(f.bfp_face_bytes)),
            f"direct unpack cannot convert {v.dtype} {v.shape} to {to_dst.dtype} {to_dst.shape}; use unpack(SRCA, ...) + mov(..., SRCA) for widening")
      src_fmt, out_sz = f.l1_fmt, f.itemsize

    rel = self.l1_rel(v, UNPACK)
    check(_exact_div(rel, 16) is not None, f"unaligned unpack: {v.render()}")
    # UNPACR increments Z once. YDim scales this increment in units of
    # XDim, so a column of interleaved faces still fits a fixed-word MOP.
    step, stride, span = 0, 1, size
    if isinstance(loop, Loop) and isinstance(loop.n, int) and 1 < loop.n <= 255 and to_dst is None and not (f.bfp_face_bytes or by_row) and pieces == 1:
      ops = [z for z in iter_stmts(loop.body) if isinstance(z, Unpack) and z.unit == unit]
      lc = _linear_coeff(rel, loop.var)
      if len(ops) == 1 and lc and 0 < lc[0] <= (1 << 18)//loop.n and lc[0] % size == 0:
        step, stride, span, rel = 1, lc[0]//size, lc[0]*loop.n, lc[1]
    cfgs = [up.in_fmt(f.l1_fmt), up.out_fmt(src_fmt), up.context_in_fmt[0](f.l1_fmt), up.context_out_fmt[0](src_fmt),
            up.lf8_e4m3(f.lf8_e4m3), up.x_dim(n), up.y_dim(pitch // 16 if by_row else stride),
            up.z_dim(int(cast(Loop, loop).n) if step else rows if by_row else pieces), up.w_dim(0),
            up.transpose(int(transposed)), up.row_stride(16 * out_sz),
            up.face_stride((256 if by_row else n if pieces == 1 else at_once * 256) * out_sz),
            up.unpack_to_dst[0](int(to_dst is not None))]
    adc, base_word = (tt.Adc.UNPACK0, tt.Adc.UNPACK1)[unit], up.base_addr[0]
    pre: list[TxItem] = []
    if unit == 0:
      cfgs += [up.tile_x_dim[0](n), up.tileize_mode(0), up.tileize_row_pitch(0),
               up.dst_addr[0](64 + (16 * self.dst_row(to_dst) if to_dst is not None else 0)),
               cfg.THREAD.srca_override_addr(int(to_dst is None))]
      if to_dst is not None: cfgs.append(up.w_stride(16 * half_rows(to_dst.dtype) * out_sz))
    zw: list[TxItem] = tx(tt.SETADCZW(counters=adc, mask=15, ch1_z=base // 16))
    w = _exact_div(rel, span)
    if b.is_param:
      base16 = self.l1_base(b) >> 4
      if isinstance(rel, Const): pre.append(tx_config_dyn(base_word, base16 + (int(rel.val) // 16 - 1)))
      elif w is not None and not f.bfp_face_bytes and w.vmax < 256 and (w.vmax + 1) * span <= (1 << 18):
        pre.append(tx_config_dyn(base_word, base16 - 1))
        zw.append(tx_dyn(tt.SETADC(counters=adc, channel=0, dim=3), w))
      else:
        v16 = _exact_div(rel, 16)
        check(v16 is not None, f"unpacked tile must start on 16-byte boundary: {v.render()}")
        pre.append(tx_config_dyn(base_word, base16 + v16 - 1))
    elif isinstance(rel, Const):
      cfgs.append(base_word((b.at + int(rel.val)) // 16 - 1))
    elif w is not None and not f.bfp_face_bytes and w.vmax < 256 and (w.vmax + 1) * span <= (1 << 18):
      cfgs.append(base_word(b.at // 16 - 1))
      zw.append(tx_dyn(tt.SETADC(counters=adc, channel=0, dim=3), w))
    else:
      v16 = _exact_div(rel + (b.at - 16), 16)
      check(v16 is not None, f"unpacked tile must start on 16-byte boundary: {v.render()}")
      pre.append(tx_config_dyn(base_word, v16))
    if to_dst is not None:
      zw.append(tx_dyn(tt.SETADC(counters=adc, channel=1, dim=3), self.slot(self.bufs[to_dst.buf], UNPACK)))
    pre += [tx_config(*cfgs), *zw, *tx(tt.SETADCXY(counters=adc, mask=11), tt.SETADCXX(counters=adc, x_end=n - 1))]
    word: list[TxItem] = [*self._tx_loop(pieces - 1, lambda _: tx(tt.UNPACR(unpacker=unit, steps=0x11, per_ctx=1, last=1))),
                          *tx(tt.UNPACR(unpacker=unit, steps=step, per_ctx=1, set_dvalid=int(to_dst is None), last=1))]
    if by_row:
      def row_w(last:bool) -> tt.Tensix:
        return tt.UNPACR(unpacker=unit, steps=0x41, per_ctx=1, set_dvalid=int(last and to_dst is None), last=1)
      word = [w_ for t_i in range(tiles) for w_ in (
        *(tx(tt.SETADCXY(counters=adc, mask=8), tt.SETADCZW(counters=adc, mask=1),
             tt.SETADC(counters=adc, channel=0, dim=1, value=t_i),
             tt.SETADC(counters=adc, channel=1, dim=2, value=t_i)) if t_i else []),
        *self._tx_loop(rows - 1, lambda _: tx(row_w(False))), *tx(row_w(t_i == tiles - 1)))]
    return (pre, word) if step else ([], pre + word)

  def _emit_fill_bank(self, unit:int, dt:DType) -> list[TxItem]:
    up, f = cfg.UNPACK[unit], cfg.DTYPE_FMT[_fmt_name(dt)]
    return [tx_config(up.in_fmt(f.l1_fmt), up.out_fmt(f.src_fmt)),
            *tx(tt.UNPACR_NOP(unpacker=unit, set_dvalid=1, stall_own_bank=1, mode=1))]

  def _emit_movd2(self, x:View, unit:int, base:int) -> list[TxItem]:
    row, r, mov = self.dst_row(x), int(x.shape[-2]), (tt.MOVD2A, tt.MOVD2B)[unit]
    dm = self._dst_mask(x, granularity=4, write=False)
    return [self.dst_bank(x, MATH), tx_config(cfg.MATH.fp32_dst_acc(int(wide(x.dtype))), *cfg.addr_mod_sets(0)),
            *tx(tt.STALLWAIT(stall=S.MATH, wait=(tt.Wait.SRCA_VLD, tt.Wait.SRCB_VLD)[unit]), dst_mask=0),
            *tx(*(mov(src=base + 16 * t_i + j, rows=2, dst=row + 16 * t_i + j)
                  for t_i in range(int(prod(x.shape[:-2]))) for j in range(0, r, 4)), dst_mask=dm)]

  def _phases(self, s:Mvmul|Elw, body:list[tt.Tensix], last:tt.Tensix, dm:int) -> list[TxItem]:
    phases = s.phases
    if s.base: body = [tt.INCRWC(cr=2, srcb=8)] * 2 + body
    if len(body) * phases <= tt.REPLAY_LEN + 1: return tx(*(body * phases)[:-1], last, dst_mask=dm)
    return [*self._tx_loop(phases - 1, lambda _: tx(*body, dst_mask=dm)), *tx(*body[:-1], last, dst_mask=dm)]

  def _emit_zero_dst(self, dst:View) -> list[TxItem]:
    b = self.bufs[dst.buf]
    row, tiles, w = self.dst_row(dst), int(prod(dst.shape[:-2])), wide(b.buf.dtype)
    dm = self._dst_mask(dst, granularity=16) | (ALL_PORTS << 2048)
    if row == 0 and tiles == tiles_per_half(b.buf.dtype) and b.buf not in self.seeded:
      return [tx_dyn(tt.ZEROACC(mode=2, fp32=int(w)), self.slot(b, MATH), dst_mask=dm)]
    return [self.dst_bank(dst, MATH), *tx(*(tt.ZEROACC(mode=1, fp32=int(w), where=row // 16 + t_i) for t_i in range(tiles)), dst_mask=dm)]

  def _emit_mvmul(self, s:Mvmul) -> list[TxItem]:
    acc, row, dm = s.dst, self.dst_row(s.dst), self._dst_mask(s.dst, granularity=effect(s).rows)
    m, n, r = s.nb, s.na, int(acc.shape[-2])
    check(m <= 4 and n <= 4 and (r == 16 or r <= 8), f"MVMUL takes up to 4x4 faces of 16 or <=8 rows, not {acc.shape}")
    phases, incr, halves = s.phases, s.fidelity_incr, (2 if r > 8 else 1)
    blocks = m * n * halves
    if blocks < 6 and (phases > 1 or prod(node_trips(l) for l in self.path.get(s, ())) > 1):
      self._warn(f"mvmul({acc.render()}) uses {blocks} 8x16 Dst blocks (<6 stalls 5-cycle FPU Dst writeback; use >=3 full tiles)")
    # GAPOOL is a four-row multiply. GMPOOL writes four rows but only row zero holds the maximum.
    def word(am, rel=0):
      if s.pool or (r == 4 and not s.bcast):
        return (tt.GMPOOL if s.pool else tt.GAPOOL)(dst=row, mode=1, addr_mod=am, release=rel)
      return tt.MVMUL(dst=row, single_row=int(s.bcast), addr_mod=am, release=rel)
    body = [word(6 if (i, j, h) == (m - 1, n - 1, halves - 1) else 3 if (j, h) == (n - 1, halves - 1) else 5 if h == halves - 1 else 4)
            for i in range(m) for j in range(n) for h in range(halves)]
    sets = cfg.mvmul_addr_sets(max(phases, 2), halves, incr) + (cfg.MATH.srca_unsigned(1), cfg.MATH.srcb_unsigned(1))
    return [self.dst_bank(acc, MATH), tx_config(cfg.MATH.fp32_dst_acc(int(wide(acc.dtype))), *sets),
            *self._phases(s, body, word(2, s.release), dm)]

  def _emit_elw(self, s:Elw) -> list[TxItem]:
    shp, dm = s.dst.shape, self._dst_mask(s.dst)
    n, r = (int(shp[-3]), int(shp[-2])) if len(shp) > 2 else (1, int(shp[-2]))
    row = self.dst_row(s.dst)
    check(r == 16 and len(shp) <= 3 and n <= 4, f"ELW takes 1..4 whole 16x16 tiles, not {shp}")
    phases, incr = s.phases, s.fidelity_incr
    word = {"add": tt.ELWADD, "sub": tt.ELWSUB, "mul": tt.ELWMUL}[s.op]
    B, bc = tt.Broadcast, tt.Broadcast(s.bcast)
    def make(am:int, rel:int=0) -> tt.Tensix:
      return word(dst=row, addr_mod=am, release=rel, broadcast=bc, accumulate=int(s.acc and s.op != "mul"))
    sets = (*cfg.addr_mod_sets(1, srca_incr=8, srcb_incr=8 if bc in (B.NONE, B.COLUMN) else 0, dst_incr=8),
            *cfg.mvmul_addr_sets(max(phases, 2), 2, incr), cfg.MATH.srca_unsigned(1), cfg.MATH.srcb_unsigned(1))
    return [self.dst_bank(s.dst, MATH), tx_config(cfg.MATH.fp32_dst_acc(int(wide(s.dst.dtype))), *sets),
            *self._phases(s, [make(1)] * (2 * n - 1) + [make(6)], make(2, s.release), dm)]

  def _emit_from_bank(self, s:Mov) -> list[TxItem]:
    dst, nt, rows = s.dst, *s.shape[:2]
    tail = tx(tt.SETRWC(release=s.release), dst_mask=0) if s.release else []
    if dst == SRCA:
      moves = [tt.MOVB2A(srca=i, srcb=s.base+i, rows=2 if rows >= 4 else 0)
               for t in range(nt) for i in range(16*t, 16*t+rows, 4 if rows >= 4 else 1)]
      return [tx_config(*cfg.addr_mod_sets(0)), *tx(tt.STALLWAIT(stall=S.MATH, wait=tt.Wait.SRCA_VLD), *moves, dst_mask=0), *tail]
    n, r, row = prod(dst.shape[:-2]), dst.shape[-2], self.dst_row(dst)
    step = 8 if s.bcast & 2 or s.src == SRCA else 4 if r >= 4 and s.row % 4 == 0 and r % 4 == 0 else 1
    def move(t, i):
      src, dest = s.base + 16*(t%nt) + s.row + (0 if s.bcast & 2 else i), row + 16*t + i
      if s.src == SRCA: return tt.MOVA2D(src=src, rows=2, dst=dest)
      return tt.MOVB2D(src=src, mode=s.bcast | (4 if step == 4 else 0), dst=dest)
    return [self.dst_bank(dst, MATH), tx_config(cfg.MATH.fp32_dst_acc(int(wide(dst.dtype))), *cfg.addr_mod_sets(0)),
            *tx(*(move(t, i) for t in range(n) for i in range(0, r, step)), dst_mask=self._dst_mask(dst, granularity=effect(s).rows)), *tail]

  def _emit_bcast(self, s:Mov) -> list[TxItem]:
    x, out, B, M, T = s.src, s.dst, tt.Broadcast, cfg.MATH, cfg.THREAD
    kind = B(s.bcast)
    w, dm = wide(out.dtype), self._dst_mask(out, x, granularity=effect(s).rows)
    (nx, rx), (n, r) = (int(prod(x.shape[:-2])), int(x.shape[-2])), (int(prod(out.shape[:-2])), int(out.shape[-2]))
    check(nx in (1, n) and nx <= 4 and x.dtype is out.dtype and kind is not B.NONE and s.row < rx,
          f"invalid DstBcast {kind.name} row={s.row} of {x.shape} -> {out.shape}")
    rows = [(16 * t_i + i, 2) for t_i in range(nx) for i in range(0, rx, 4)] if kind is B.COLUMN else [(16 * t_i + s.row, 0) for t_i in range(nx)]
    to = [(16 * t_i + i, 16 * (t_i % nx) + (i if kind is B.COLUMN else s.row))
          for t_i in range(n) for i in range(0, r, 4 if kind is B.COLUMN else 8)]
    def move(lo:int) -> list[TxItem]:
      return [self.dst_bank(x, MATH), *tx(*(tt.MOVD2B(lo16=lo, src=sr, rows=m, dst=self.dst_row(x) + sr) for sr, m in rows), dst_mask=dm),
              self.dst_bank(out, MATH),
              *tx(*(tt.MOVB2D(lo16=lo, src=sr, mode=int(kind) | (4 * (kind is B.COLUMN)), dst=self.dst_row(out) + dr) for dr, sr in to), dst_mask=dm)]
    pre = [tx_config(*cfg.addr_mod_sets(0)), *tx(tt.STALLWAIT(stall=S.MATH, wait=tt.Wait.SRCB_VLD), dst_mask=0)]
    post = tx(tt.SETRWC(release=2), dst_mask=0)
    if not w: return [tx_config(M.fp32_dst_acc(0)), *pre, *move(0), *post]
    def mode(on:int) -> TxItem:
      return tx_config(M.fp32_dst_acc(1 - on), M.int8_math_enabled(on), T.disable_implied_srca(on), M.zero_flag_disabled_src(on))
    return [*pre, mode(1), tx_config(M.srca_fmt(cfg.DataFormat.TF32)), *move(0),
            tx_config(M.srca_fmt(cfg.DataFormat.FLOAT16_B)), *move(1), *post, mode(0)]

  def _sfpu_runs(self, dst:View, span:int) -> tuple[list[int], list[int]]:
    n, r = int(prod(dst.shape[:-2])), int(dst.shape[-2])
    check(r <= 4 or r in (8, 16), f"SFPU takes tiles of 16, 8, or <=4 rows, not {r}")
    at = [16 * t_i + v for t_i in range(n) for v in range(0, max(4, r), 2)]
    sp = span or len(at)
    check(sp in (1, 2, 4, len(at) // n, len(at)) and len(at) % sp == 0, f"invalid SFPU span {sp}")
    return at[::sp], at[:sp]

  def _sfpu_repeat(self, body, runs, n, rows, mask, lane=None, ilv=None, drain=()):
    """Walk vector pairs inside a face, stepping over unused rows between faces."""
    def at(d):
      start = [] if lane is None else [_step_lreg(lane, 1) if d & 2 else tt.SFPMOV(src=tt.LReg.LANE_X2, dest=lane)]
      return [*start, *(w.replace(addr=w.addr+d) if isinstance(w, tt.SfpuMem) else w for w in body)]
    if len(runs) == 1 or rows <= 4 and n == 1:
      return [*tx(*(w for d in runs for w in at(d)), dst_mask=mask), *drain]
    if rows <= 4:
      # Two column halves, one destination address increment per face.
      pair = len(runs) == 2*n
      words = ilv or (at(0) + at(2) if pair else at(0))
      step, count = (16, n) if pair else (runs[1], len(runs))
    else:
      words = ilv or body
      step, count = (runs[1]*2, len(runs)//2) if ilv else (runs[1], len(runs))
    last = max(i for i,w in enumerate(words) if isinstance(w, tt.SfpuMem))
    words[last] = words[last].replace(addr_mod=7)
    def repeat(k): return self._tx_loop(k, lambda _: tx(*words, dst_mask=mask))
    gap = rows == 8 and n > 1 and step < 16
    if rows > 4 and lane is not None:
      face = [*tx(tt.SFPMOV(src=tt.LReg.LANE_X2, dest=lane), dst_mask=0),
              *self._tx_loop(rows//4, lambda _: tx(*words, _step_lreg(lane, 1), *words, _step_lreg(lane, 63), dst_mask=mask))]
    elif gap: face = repeat(count//n)
    else: face = None
    if gap: face += tx(tt.INCRWC(dst=8), dst_mask=0)
    stream = repeat(count) if face is None else self._tx_loop(n, lambda _: face)
    return [tx_config(*cfg.addr_mod_sets(7, dst_incr=step)), *stream, *drain, *tx(tt.SETRWC(mask=4), dst_mask=0)]

  def _emit_sfpu(self, s:Sfpu, slots=None) -> list[TxItem]:
    t, dst = s.thread, s.dst
    n, r = int(prod(dst.shape[:-2])), int(dst.shape[-2])
    runs, stores = self._sfpu_runs(dst, s.span)
    expr, args = bind_lane(s.expr, s.args)
    # A shared offset is free. For different rotations specialize just the
    # affected issue stream and put the selected halves in SFPLOAD/STORE.
    halves = {a:self.slot(self.bufs[a.buf], t) for a in (*args, dst) if isinstance(a, View)}
    mixed = len({v * half_rows(a.dtype) for a, v in halves.items()}) > 1
    if mixed:
      slots = slots or {}
      for v in halves.values():
        if not isinstance(v, Const) and v not in slots:
          return [TxWhen(v.eq(i), self._emit_sfpu(s, {**slots, v:i})) for i in range(2)]
    def row(a): return self.dst_row(a) + (slots.get(halves[a], 0) * half_rows(a.dtype) if mixed else 0)
    out_row = row(dst)
    used_lregs = lregs_of(expr)
    avoid = frozenset(self._pinned_lregs.get(t, set()) - used_lregs)

    # Fast path: standalone in-place *_fast unary op -> relocatable 100%-roofline SFPLOADMACRO
    if isinstance(expr, LUnary) and isinstance(expr.x, LParam) and expr.x.slot == 0 and len(args) == 1 and s.span == 1:
      if args[0] == dst and not used_lregs:
        if (mac := sfpu_macro_for(expr.op, dst, avoid, t)) is not None:
          return self._emit_sfpmacro(mac)
      elif expr.op in SFPU_MACRO_OPS and dst.dtype is dtypes.float32:
        self._warn(f"out-of-place {expr.op}({args[0].render()} -> {dst.render()}) misses 1-3c/32 SFPLOADMACRO (run in-place for roofline)")

    param_dts = {u.slot: u.dtype for u in iter_lane(expr) if isinstance(u, LParam)}
    scalar_args: dict[int, tuple[Sym, int, DType]] = {}
    free_lregs = [rg for rg in range(7, -1, -1) if rg not in used_lregs and rg not in avoid]
    view_args: list[View] = []
    for i, a in enumerate(args):
      if isinstance(a, Sym):
        check(bool(free_lregs), "too many scalar args for SFPU LRegs")
        scalar_args[i] = (a, free_lregs.pop(0), param_dts.get(i, dtypes.int32))
      else:
        view_args.append(a)
        check(prod(a.shape[:-2]) in (1, n) or s.span != 1 or n == 1, "incompatible SFPU face counts")
        check(a.shape[-2] >= r or s.span != 1, "SFPU rows do not broadcast, use D(B(x), bcast=Broadcast.ROW)")

    dm = self._dst_mask(dst, *view_args, granularity=4)
    expr = subst_lane(expr, {i: lreg(rg, dt) for i, (_, rg, dt) in scalar_args.items()})
    again = set[int]() if (n == 1 or len(runs) == 1) else {i for i, a in enumerate(args) if isinstance(a, View) and int(prod(a.shape[:-2])) == 1}
    can_ilv = len(runs) > 1 and (len(runs) // n) % 2 == 0 and not again and s.span == 1
    def comp(tile:int=0) -> Compiled:
      addrs = [-1 if i in scalar_args else (row(a) - 16 * tile * (i in again)) & 1023 for i, a in enumerate(args)]
      fmts = [tt.SfpuFormat.INT32 if i in scalar_args else SFPU_FMT[cast(View, a).dtype] for i, a in enumerate(args)]
      try: return compile_sfpu(expr, addrs, fmts, [out_row + d for d in stores], SFPU_FMT[dst.dtype],
                               avoid=avoid, prefer_interleave=can_ilv)
      except SFPUError as e: raise CompileError(f"TT: {e}") from e

    sf = comp(0)
    for i,off in sf.loads:
      a = args[i]
      limit, rows = 16 * prod(a.shape[:-2]), max(4,a.shape[-2])
      for start in runs:
        addr = off + (start % 16 if i in again else start)
        check(0 <= addr < limit and addr % 16 < rows, f"SFPU load escapes {a.render()} at Dst offset {addr}")
        if a.buf is dst.buf and len(runs) > 1:
          check(a.dtype is dst.dtype and row(a)+addr >= out_row+start, "in-place SFPU would overwrite a later load")
    load_items = [it for v, rg, _ in scalar_args.values() for it in _load_lreg(rg, v)]
    setup, body, ln = sf.setup, sf.body, sf.lane
    if again:
      check(ln is None, "lane() cannot be used with repeated single-tile SFPU operand")
      per = len(runs) // n
      bodies = [comp(t_i).body for t_i in range(n)]
      if per == 1:
        stream: list[TxItem] = tx(*(w.replace(addr=(w.addr + 16 * t_i) & 1023) if isinstance(w, tt.SfpuMem) else w
                                    for t_i, b_ in enumerate(bodies) for w in b_), dst_mask=dm)
      else:
        stream = [tx_config(*cfg.addr_mod_sets(7, dst_incr=runs[1]))]
        for b_ in bodies:
          b_[-1] = cast(tt.SfpuMem, b_[-1]).replace(addr_mod=7)
          stream += self._tx_loop(per, lambda _, b_=b_: tx(*b_, dst_mask=dm))
          if per * runs[1] < 16: stream += tx(tt.INCRWC(dst=16 - per * runs[1]), dst_mask=0)
        stream += tx(tt.SETRWC(mask=4), dst_mask=0)
    else:
      ilv = interleave2(sf, avoid=avoid | used_lregs, d_addr=runs[1]) if can_ilv else None
      stream = self._sfpu_repeat(body, runs, n, r, dm, ln, ilv)
    keeps = sf.resident | (frozenset({0, 1, 2, 4, 5, 6}) if any(w.op is tt.TensixOp.SFPLUTFP32 for w in body) else frozenset())
    su = [TxSfpuSetup(tuple(setup), keeps)] if setup else []
    bank = tx_config(cfg.THREAD.dst_offset(0)) if mixed else self.dst_bank(dst, t)
    return [bank, *load_items, *su, *stream]

  def _emit_dst_reduce(self, s:Sfpu) -> list[TxItem]:
    src, = s.read_views
    n, rows = int(prod(src.shape[:-2])), int(src.shape[-2])
    over = [a in s.axis for a in range(3)]
    v = LParam(0, src.dtype, "x")
    def combine(a, b): return a + b if s.reduce == "add" else a.maximum(b)
    y = functools.reduce(combine, [lreg_at(v, t_i, r_i, bool(h))
                                   for t_i in range(n if over[0] else 1)
                                   for r_i in range(0, rows if over[1] else 1, 4)
                                   for h in range(1 + over[2])])
    if over[1]: y = fold_rows(y, s.reduce, min(4, rows))
    if over[2]: y = fold_cols(y, s.reduce)
    span = 1 if not over[2] else 2 if not over[1] else 0 if over[0] else max(2, int(s.dst.shape[-2]) // 2)
    return self._emit_sfpu(Sfpu(s.dst, y, (src,), s.thread, span, s.line))

  def _emit_sfpmacro(self, s:SfpMacro) -> list[TxItem]:
    dst, t, dm = s.dst, s.thread, self._dst_mask(s.dst, *s.args, granularity=4)
    n, r = int(prod(dst.shape[:-2])), int(dst.shape[-2])
    runs, offsets = self._sfpu_runs(dst, s.span)
    setup, body, drain = _macro(s, self.dst_row(dst), offsets)
    dr = [TxSfpuDrain(drain)] if drain else []
    stream = self._sfpu_repeat(body, runs, n, r, dm, drain=dr)
    keeps = frozenset({0, 1, 2, 4, 5, 6}) if any(w.op is tt.TensixOp.SFPLUTFP32 for w in (*setup, *body)) else frozenset()
    su = [TxSfpuSetup(tuple(setup), keeps)] if setup else []
    return [self.dst_bank(dst, t), *su, *stream]

  def _emit_pack(self, s:Pack) -> list[TxItem]:
    val, out = s.src, s.dst
    b, d, dm = self.bufs[out.buf], self.bufs[val.buf], self._dst_mask(val, write=False)
    pk, pc, A = cfg.PACK, cfg.PACK.ctx[0], tt.Adc.PACK
    n, r, w, src_dt, to_dt = int(prod(val.shape[:-2])), int(val.shape[-2]), wide(val.dtype), val.dtype, out.dtype
    bfp = to_dt in dtypes.bfps
    size = cfg.bfp_bytes(n * r * 16, _fmt_name(to_dt)) if bfp else n * r * 16 * to_dt.itemsize
    check(int(out.nbytes) == size and r in (1, 2, 4, 8, 16), f"can't pack {val.shape} into {out.shape}")
    check(r == int(d.buf.shape[-2]) or (n == 1 and r <= int(d.buf.shape[-2])), f"can't pack {val.shape} from {d.buf.label}")
    acc_on = s.l1_acc is not False
    check(not bfp or (r == 16 and not s.untileize and not acc_on and not s.fill), "BFP requires full tiled faces, no accumulation or -inf")
    check(to_dt is src_dt or dtypes.is_float(src_dt) and (to_dt in (dtypes.f32, dtypes.bf16, dtypes.f16, dtypes.fp8e4m3) or bfp)
          or src_dt is dtypes.i32 and to_dt in (dtypes.i8, dtypes.u8), f"packer can't convert {src_dt} -> {to_dt}")
    check(to_dt is not dtypes.fp8e4m3 or src_dt is dtypes.f16, "FP8 needs an FP16 source")
    check(not acc_on or (s.dst.dtype in (dtypes.bf16, dtypes.f16, dtypes.f32) and not s.fill), "invalid L1 accumulation format")
    in_fmt, out_fmt = cfg.DataFormat[s.in_fmt], cfg.DataFormat[s.out_fmt]
    ds = 4 if in_fmt in (cfg.DataFormat.FLOAT32, cfg.DataFormat.INT32) else 1 if in_fmt == cfg.DataFormat.INT8 else 2
    row, rel, flat = self.dst_row(val), self.l1_rel(out, PACK), _inner_runs(out)
    check(out.is_contiguous() or s.untileize and len(flat) == 2 and flat[0] == (n*16, 1), f"invalid pack strides: {out.render()}")
    pitch = flat[1][1] * to_dt.itemsize if (s.untileize and len(flat) == 2) else 0
    if s.untileize:
      check(out.shape == (r, n, 1, 16) and pitch < (1 << 16) and pitch * r < (1 << 18), f"invalid untileize pack shape {out.shape}")
    once = 1 if pitch else r
    check(cfg.pack_write_bytes(n * once * 16, _fmt_name(src_dt), _fmt_name(to_dt), accumulates=acc_on) * (r // once) <= size,
          "packer would write past slot")
    w_slot = _exact_div(rel, size)
    near = w_slot is not None and w_slot.vmax < 256 and b.size < (1 << 18) and size < (1 << 16)
    slot_sym: Sym = w_slot if near and w_slot is not None else Const(0)
    dest_dyn: list[TxItem] = []
    if b.is_param:
      base16 = self.l1_base(b) >> 4
      if near: dest_dyn = [tx_config_dyn(pc.l1_dest_addr, base16 - 1)]
      else:
        at16 = _exact_div(rel, 16)
        check(at16 is not None, "pack requires 16-byte aligned L1 destination")
        dest_dyn = [tx_config_dyn(pc.l1_dest_addr, base16 + at16 - 1)]
    elif not near:
      at16 = _exact_div(rel + (b.at - 16), 16)
      check(at16 is not None, "pack requires 16-byte aligned L1 destination")
      if b.size >= (1 << 18): self._warn(f"pack({out.render()}) L1 ring {b.size // 1024} KiB >= 256 KiB falls off fast SETADC into dynamic WRCFG")
      dest_dyn = [tx_config_dyn(pc.l1_dest_addr, at16)]
    cols, rows = s.cols, s.rows
    sel = int(cols < 16 or rows < r)
    check(s.fill in (0.0, float("-inf")) and 1 <= min(cols, rows) <= max(cols, rows) <= 16, "invalid pack mask or fill")
    check(not (s.relu and sel and s.fill), "relu with -inf fill is unsupported")
    if isinstance(s.relu, tuple):
      check(dtypes.is_float(src_dt), "ReLU thresholds require floating point")
      kind, threshold = s.relu
      mode = 2 if kind == "min" else 3
      threshold = struct.unpack("<H", struct.pack("<e" if src_dt is dtypes.f16 else "<f", threshold or 0.)[-2:])[0]
    else: mode, threshold = int(s.relu), 0
    prog = iter_stmts(self.root.body)
    last_w = [o for o in prog[:prog.index(s)] if val.buf in o.writes][-1:]
    filled = r >= 4 or not any(isinstance(o, Unpack) and o.dst is not None for o in last_w)
    strided = filled and (row % 64 == 0 or (s.untileize and row // 16 % 4 + n <= 4)) and (s.untileize or (r == 1 and n <= 4))
    if r == 1 and n <= 4 and filled and not strided:
      self._warn(f"pack({val.render()}) at Dst slot {row // 16} (not 4-tile aligned) misses 1-insn strided PACR")
    # The position generator advances once per group of 16 datums. In
    # row-major order Y walks columns of faces, so use Z for the row mask.
    faces = s.untileize and rows < r and not pitch and n <= 16
    split = s.untileize and rows < r and not faces
    cfgs = [pk.row_set_select(sel), pk.face_set_en(int(faces))]
    if sel:
      prefix, zero = 0x55555555, 0xAAAAAAAA
      mapping = zero - ((1 << (2 * rows)) - 1) // 3
      cfgs += [pk.edge_mode(int(s.fill != 0.0)), pk.edge_mask[1]((1 << cols)-1), pk.edge_mask[2](0),
               pk.reads_per_plane(n if faces else r), pk.row_set_mapping[1](prefix if s.untileize else mapping)]
      if s.untileize: cfgs.append(pk.row_set_mapping[2](zero))
      if faces: cfgs += [pk.face_set_select(1), pk.face_set_mapping[1](mapping)]
    cfgs += [pc.in_fmt(in_fmt), pc.out_fmt(out_fmt), pk.lf8_e4m3(int(to_dt is dtypes.fp8e4m3)), pk.round_10b(s.round_10b),
            pk.read_unsigned(int(to_dt is dtypes.u8)), pc.exp_section_size(n if bfp else 0), pc.disable_pack_zero_flags(int(acc_on)),
            pk.read_32b(int(w)), pk.y_stride(16 * ds),
            pk.z_stride(256 * ds * (n if (strided and not s.untileize) else 4 if (strided and n > 4) else 1)),
            pk.w_stride(1024 * ds), cfg.MATH.relu_mode(mode), cfg.MATH.relu_threshold(threshold), pk.l1_z_stride(pitch),
            *([pk.l1_w_stride(size), *([] if b.is_param else [pc.l1_dest_addr(b.at // 16 - 1)])] if near else []),
            cfg.PACK_ADDR_MOD[0].ysrc_incr(1 if strided else 4), cfg.PACK_ADDR_MOD[0].ydst_incr(4)]
    half = self.slot(d, PACK) * (half_rows(src_dt) // 64) + (row // 64)
    def step_cfg(i:int, **kw:int) -> list[cfg.Set]:
      return [getattr(cfg.PACK_ADDR_MOD[i], fn)(kw.get(fn, 0)) for fn in ("ysrc_incr", "ysrc_clear", "zsrc_incr", "zsrc_clear", "zdst_incr")]
    gaps = r < 16 and not strided and not s.untileize and n > 1
    if gaps: cfgs += step_cfg(2, ysrc_clear=1, zsrc_incr=1)
    l1_acc_val: Sym|int = 1 if s.l1_acc is True else 0 if s.l1_acc is False else s.l1_acc
    out_ = [tx_config(*cfgs), *dest_dyn, tx_config_dyn(pc.l1_acc, l1_acc_val),
            *tx(tt.SETADCXX(counters=A, x_end=15), tt.SETADCXY(counters=A, mask=11), tt.SETADCZW(counters=A, mask=5, ch0_z=row // 16 % 4), dst_mask=0),
            tx_dyn(tt.SETADC(counters=A, channel=0, dim=3), half, dst_mask=0),
            tx_dyn(tt.SETADC(counters=A, channel=1, dim=3), slot_sym, dst_mask=0)]
    if s.untileize:
      out_.append(tx_config(*step_cfg(3, zsrc_incr=1), *step_cfg(2, ysrc_incr=int(strided), zsrc_clear=int(strided and n > 4), zdst_incr=int(pitch > 0))))
      if not strided:
        return [*out_, *(it for y in range(r) for it in (
          *([tx_config(pk.row_set_select(2))] if split and y == rows else []),
          *(tx(tt.SETADC(counters=A, channel=0, dim=1, value=y), tt.SETADC(counters=A, channel=0, dim=2, value=row // 16 % 4), dst_mask=0) if y else []),
          *self._tx_loop(n - 1, lambda _: tx(tt.PACR(rows=1, addr_mod=3), dst_mask=dm)),
          *tx(tt.PACR(rows=1, addr_mod=2, last=int(pitch > 0 or y == r - 1)), dst_mask=dm)))]
      line, few = [tt.PACR(strided=1, addr_mod=3, rows=15)] * ((n - 1) // 4), (1 << ((n - 1) % 4 + 1)) - 1
      def lines(k): return self._tx_loop(k, lambda _: tx(*line, tt.PACR(strided=1, addr_mod=2, rows=few, last=int(pitch > 0)), dst_mask=dm))
      if split: out_ += [*lines(rows), tx_config(pk.row_set_select(2))]
      return [*out_, *lines(r - 1 - (rows if split else 0)), *tx(*line, tt.PACR(strided=1, addr_mod=1, rows=few, last=1), dst_mask=dm)]
    if strided: return [*out_, *tx(tt.PACR(strided=1, addr_mod=1, last=1, rows=(1 << n) - 1), dst_mask=dm)]
    if r == 16: return [*out_, *self._tx_loop(4 * n - 1, lambda _: tx(tt.PACR(rows=15), dst_mask=dm)), *tx(tt.PACR(rows=15, addr_mod=1, last=1), dst_mask=dm)]
    tile_w, few = [tt.PACR(rows=15)] * (r // 4 - 1), (1 << min(r, 4)) - 1
    return [*out_, *(self._tx_loop(n - 1, lambda _: tx(*tile_w, tt.PACR(rows=few, addr_mod=2), dst_mask=dm)) if gaps else []),
            *tx(*tile_w, tt.PACR(rows=few, addr_mod=1, last=1), dst_mask=dm)]

  def _emit_trisc_stmt(self, s:Stmt, t:int, loop:Loop|When) -> tuple[list[TxItem], list[TxItem]]:
    if isinstance(s, Barrier):
      target, line = self.epoch(self.path[s], t)+1, self.sent[s]
      return [], [TxSettle(), TxStoreCtr(line+32+4*t, target), TxWaitCtr(line, target)]
    if isinstance(s, Unpack):
      return self._emit_unpack(s.src, s.unit, to_dst=s.dst, transposed=s.transpose, by_row=s.tileize, base=s.base, loop=loop)
    if isinstance(s, Transpose): return [], tx(tt.TRNSPSRCB(), dst_mask=0)
    if isinstance(s, Release):
      # The loop may have skipped every read. CLEARDVALID by itself doesn't wait for UNPACK.
      return [], tx(tt.STALLWAIT(stall=S.MATH, wait=s.release * tt.Wait.SRCA_VLD), tt.CLEARDVALID(release=s.release), dst_mask=0)
    if isinstance(s, Mov):
      if isinstance(s.src, int): return [], self._emit_fill_bank(0, s.dtype) if t == UNPACK else self._emit_from_bank(s)
      unit = int(s.dst == SRCB or bool(s.bcast))
      if t == UNPACK: return [], self._emit_fill_bank(unit, s.src.dtype)
      return [], self._emit_bcast(s) if s.bcast else self._emit_movd2(s.src, unit, s.base)
    if isinstance(s, Mvmul): return [], self._emit_mvmul(s)
    if isinstance(s, Elw): return [], self._emit_elw(s)
    if isinstance(s, ZeroDst): return [], self._emit_zero_dst(s.dst)
    if isinstance(s, Sfpu): return [], self._emit_dst_reduce(s) if s.reduce else self._emit_sfpu(s)
    if isinstance(s, SfpMacro): return [], self._emit_sfpmacro(s)
    if isinstance(s, Pack): return [], self._emit_pack(s)
    raise CompileError(f"unsupported TRISC statement {type(s).__name__} on {NAMES[t]}")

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

  def _tx_wait(self, e:Edge, t:int) -> list[TxItem]:
    if e in self.sem:
      stall = S.MATH | S.SFPU | S.PACK | S.UNPACK | S.SYNC | S.CFG
      return tx(tt.SEMWAIT(stall=stall, sems=1 << self.sem[e], cond=tt.SemWait.STALL_ON_ZERO), tt.SEMGET(sems=1 << self.sem[e]), dst_mask=0)
    return [TxWaitCtr(self.ctr[e], self._ctr_target(e, t, wait=True))]

  def _tx_post(self, es:list[Edge], t:int) -> list[TxItem]:
    out: list[TxItem] = tx(*(tt.SEMPOST(sems=1 << self.sem[e]) for e in es if e in self.sem))
    if ctrs := list({self.ctr[e]: e for e in es if e in self.ctr}.values()):
      out.append(TxSettle())
      for e in ctrs: out.append(TxStoreCtr(self.ctr[e], self._ctr_target(e, t)))
    return out

  def _build_trisc(self, t:int) -> list[TxItem]:
    def walk(l:Loop|When, path:tuple[Loop|When, ...]) -> tuple[list[TxItem], list[TxItem]]:
      pre, out = list[TxItem](), list[TxItem]()
      for i, x in enumerate(l.body):
        mine = [s for s in (iter_stmts(x.body) if isinstance(x, (Loop, When)) else [x]) if t in stmt_riscs(s)]
        if not mine: continue
        waits, posts = self._sync_at(l, i, t)
        for e in waits: out.extend(self._tx_wait(e, t))
        if isinstance(x, Loop):
          p_, b_ = walk(x, (*path, x))
          out.extend(p_)
          out.append(TxLoop(x.var, x.n, b_))
          if x in self.counts:
            caddr = self.counts[x] + 4 * t
            out.append(TxStoreCtr(caddr, self._count_var(x, t) + sym(x.n)))
        elif isinstance(x, When):
          p_, b_ = walk(x, (*path, x))
          out.extend(p_)
          if x in self.counts: b_.append(TxStoreCtr(self.counts[x]+4*t, self._count_var(x, t)+1))
          out.append(TxWhen(x.cond, b_))
        else:
          p_, b_ = self._emit_trisc_stmt(x, t, l)
          pre.extend(p_)
          # Shared LRegs and macro configuration may change at every handoff.
          # Keep setup inside the wait/post pair and disable per-thread reuse.
          for item in b_:
            if self.shared_sfpu and isinstance(item, TxSfpuSetup): out.extend(tx(*item.words, dst_mask=0))
            else: out.append(item)
        out.extend(self._tx_post(posts, t))
      return pre, out
    pre, out = walk(self.root, (self.root,))
    start = [TxWhen(cond, tx(tt.SEMINIT(max=15, init=n, sems=1 << i), dst_mask=0))
             for (i,c,n),cond in self.sem_init.items() if c == t]
    work = [*start, *pre, *out]
    if not isinstance(self.cores_sym, Const) and work:
      cid = Var("core_id", 0, max(0, self.cores - 1), "special")
      work = [TxWhen(cid < self.cores_sym, work)]
    return work

  # **** BRISC & NCRISC emitters (directly into RV32Builder) ****

  def _var_resolver(self, t:int) -> Callable[[RV32Builder, Var], Any]:
    def resolve(b:RV32Builder, v:Var):
      if v.kind == "count": return b.ld(ZERO, int(v.ref))
      if v.kind == "scalar": return b.ld(b.eval_sym(self.l1_addr(v.ref, t)), 0)
      if v.kind == "addr": return b.eval_sym(self.l1_addr(v.ref, t))
      raise KeyError(f"unbound Var {v} on {NAMES[t]}")
    return resolve

  def _noc_ptr(self, b:RV32Builder, buf:Buf):
    rd = b.vreg()
    b.emit(RInst("addi", rd=rd, rs1=S0, imm=self.kernargs[buf.slot]))
    return rd

  def _noc_wait(self, b:RV32Builder, e:Edge, t:int):
    b.call(cfg.FW_WAIT, b.li(self.ctr[e]), b.eval_sym(self._ctr_target(e, t, wait=True)))

  def _noc_post(self, b:RV32Builder, es:list[Edge], t:int):
    if not (ctrs := list({self.ctr[e]: e for e in es if e in self.ctr}.values())): return
    b.call(cfg.FW_WAIT, ZERO, ZERO)
    b.emit(RInst("fence"))
    for e in ctrs: b.st(ZERO, b.eval_sym(self._ctr_target(e, t)), self.ctr[e])
    b.emit(RInst("fence"))

  def _prior(self, s:Copy):
    buf = self.bufs[s.dst.buf]
    prior = set()
    for op in self.path:
      if op is s: break
      prior.update(u for u in (*op.reads, *op.writes) if u is buf.buf or u.l1 and buf.overlaps(self.bufs[u]))
    return prior

  def _single_stream(self, b, s, t, post):
    spec, error = self._analyze_stream_item(s, (), None, post, t, ())
    if spec is None: raise CompileError(f"invalid DMA: {error}")
    if any(v.kind == "scalar" for v in spec["rem"].vars()): b.call(cfg.FW_WAIT, ZERO, ZERO)
    if not isinstance(g := s.route, Group):
      self._emit_stream_multi(b, [spec], t, [])
      return
    first, depth, cred = spec["first"], self.bufs[s.dst.buf].depth, self.credits[s]
    ready = self._prior(s) or any(node_trips(l) > 1 for l in self.path[s])
    if ready:
      line = b.eval_sym(cred + (first % depth)*16)
      b.gate(g.me.ne(g.lead), lambda: b.call(cfg.FW_BCAST, line, ZERO, b.eval_sym(g.coord), ZERO, ZERO))
    def lead():
      if ready: b.call(cfg.FW_WAIT, line, b.eval_sym((first // depth + 1) * (g.n-1)))
      if spec["rows"] == 1:
        b.call(cfg.FW_SHARE, self._noc_ptr(b, spec["dram"].buf), b.eval_sym(spec["rem"]), b.eval_sym(spec["l1_addr"]),
               b.li(spec["row_bytes"]), b.li(self.ctr[post] if post else cred+4), b.eval_sym(first+1), b.eval_sym(g.rect))
      else: self._emit_stream_multi(b, [spec], t, [])
    b.gate(g.me.eq(g.lead), lead)

  def _drain_credits(self, b, s, count):
    # A completed kernel clears control words. Retire the last partial wave too.
    depth, g = self.bufs[s.dst.buf].depth, s.route
    def lead():
      b.call(cfg.FW_WAIT, ZERO, ZERO)
      for i in range(depth):
        target = ((count + depth-1-i) // depth) * (g.n-1)
        if target.vmax: b.call(cfg.FW_WAIT, b.li(self.credits[s] + 16*i), b.eval_sym(target))
    b.gate(g.me.eq(g.lead), lead)

  def _analyze_stream_item(self, s:Copy, nest:tuple[Loop, ...], wait:Edge|None, post:Edge|None,
                           t:int, outer_before:tuple[Loop|When, ...]) -> tuple[dict[str, Any]|None, str|None]:
    is_read = s.src.buf.dram
    local, dram = (s.dst, s.src) if is_read else (s.src, s.dst)
    pb, sz, n = self.bufs[local.buf], local.dtype.itemsize, int(local.nbytes)
    sides = (_inner_runs(dram), _inner_runs(local))
    row = min(sd[0][0] for sd in sides)
    rows = n // sz // row
    if not all(sd[0][1] == 1 and (len(sd) == 1 or (len(sd) == 2 and sd[0][0] == row)) for sd in sides):
      return None, "3D+ non-contiguous DMA view"
    if rows == 1 or all(len(sd) == 1 for sd in sides):
      rows_out, row_bytes, pitch, l1_stride = 1, n, 0, 0
    else:
      pitch, l1_stride = ((sd[1][1] if len(sd) == 2 else row) * sz for sd in sides)
      rows_out, row_bytes = rows, row * sz
      if isinstance(s, Copy) and isinstance(s.route, Group) and l1_stride != row_bytes: return None, "2D Share with strided L1"

    if nest:
      if wait and wait.lag != (pb.depth if is_read else 0): return None, "non-ring wait"
      if any(v.kind == "scalar" and any(l.var in v.ref.offset.vars() for l in nest) for v in dram.offset.vars()):
        return None, "indirect index varies within the stream"
      if isinstance(s.route, Group) and s not in self.ready and self._prior(s): return None, "reused multicast destination"
    rem = dram.offset * dram.dtype.itemsize
    dims_steps: list[tuple[Sym, int]] = []
    for l in reversed(nest):
      lc = _linear_coeff(rem, l.var)
      if lc is None: return None, "non-linear DRAM offset"
      coeff, rem = lc
      ln = sym(l.n)
      if isinstance(ln, Const) and ln.val == 1: continue
      dims_steps.append((ln, coeff))
    merged: list[tuple[Sym, int]] = []
    for dm, stp in dims_steps:
      if merged and isinstance(merged[-1][0], Const) and stp == int(merged[-1][0].val) * merged[-1][1]:
        merged[-1] = (merged[-1][0] * dm, merged[-1][1])
      else: merged.append((dm, stp))
    if not merged: merged = [(Const(1), 0)]
    if len(merged) > STREAM_MAX_DIMS: return None, f">{STREAM_MAX_DIMS} non-contiguous loop dims"

    total: Sym = Const(1)
    for l in nest: total = total * sym(l.n)

    if not nest:
      path = self.path[s] if isinstance(s.route, Group) else post.path if post else ()
      first, outer_path = self.epoch(path, t), ()
      l1_addr, depth_sym, slot_step = self.l1_addr(local, t), Const(1), 0
    elif pb.path[-len(nest):] == nest and n * pb.depth == pb.size:
      outer_path = pb.path[:len(pb.path) - len(nest)]
      if wait is None and (not is_read or prod(node_trips(l) for l in pb.path) > pb.depth):
        return None, "missing back-pressure edge"
      if nest[0] in self.counts:
        inner_prod: Sym = Const(1)
        for l in nest[1:]: inner_prod = inner_prod * sym(l.n)
        first = self._count_var(nest[0], t) * inner_prod
      else: first = self.epoch(outer_path, t) * total
      l1_addr, depth_sym, slot_step = self.l1_base(pb), cast(Sym, Const(pb.depth)), pb.slot_bytes
    elif not isinstance(s.route, Group) and pb.path == outer_before and wait is None and post is None:
      l1_rem, l1_coeffs = local.offset * sz, dict[Loop, int]()
      for l in reversed(nest):
        lc = _linear_coeff(l1_rem, l.var)
        if lc is None: return None, "partial/outer-scoped L1 buffer"
        l1_coeffs[l], l1_rem = lc
      nz = [l for l in nest if not (isinstance(l.n, int) and l.n == 1)]
      l1_step = l1_coeffs[nz[-1]] if nz else 0
      if not (l1_step >= 0 and all(isinstance(x.n, int) for x in nz[1:]) and all(
          l1_coeffs[l] == l1_step * prod(int(x.n) for x in nz[i + 1:]) for i, l in enumerate(nz))):
        return None, "partial/outer-scoped L1 buffer"
      outer_path = outer_before
      l1_addr = self.l1_base(pb) + self.slot(pb, t) * pb.slot_bytes + l1_rem
      depth_sym = Const(1) if l1_step == 0 else total
      slot_step, first = l1_step, Const(0)
    else:
      return None, "partial/outer-scoped L1 buffer"

    return {
      "s": s, "dram": dram, "pb": pb, "rem": rem, "merged": merged, "total": total, "first": first,
      "l1_addr": l1_addr, "depth_sym": depth_sym, "slot_step": slot_step,
      "rows": rows_out, "row_bytes": row_bytes, "pitch": pitch, "l1_stride": l1_stride,
      "wait": wait, "post": post, "outer_path": outer_path,
    }, None

  def _emit_stream_multi(self, b:RV32Builder, specs:list[dict[str, Any]], t:int, outer_shares:list[Copy]) -> None:
    args_base, in_when_drain = self.stream_args[t], list[tuple[Copy, Sym]]()
    for k, sp in enumerate(specs):
      s, dram, pb = sp["s"], sp["dram"], sp["pb"]
      merged, total, first, wait, post, outer_path = sp["merged"], sp["total"], sp["first"], sp["wait"], sp["post"], sp["outer_path"]
      ndims, desc_addr = len(merged), args_base + k * STREAM_BYTES

      def fill_dma(rect:Sym=Const(0), cred:int=0, peers:Sym=Const(0), me:Sym=Const(0), out_addr:int|None=None):
        step0 = merged[0][1]
        if ndims == 1: dims_ptr = ZERO
        elif all(isinstance(dm, Const) for dm, _ in merged):
          dims_ptr = b.rodata(struct.pack(f"<{ndims * 2}I", *(v for dm, stp in merged for v in (int(cast(Const, dm).val), stp & 0xffffffff))))
        else:
          db = b.li(self.stream_dims[t] + k * STREAM_MAX_DIMS * 8)
          for d_i, (dm, stp) in enumerate(merged):
            b.st(db, b.eval_sym(dm), 8 * d_i); b.st(db, b.li(_s32(stp)), 8 * d_i + 4)
          dims_ptr = db
        oa = out_addr if out_addr is not None else (self.zero + 4 if post is None else self.ctr[post])
        fields = (sp["rem"], _s32(step0), sp["l1_addr"], sp["row_bytes"], sp["depth_sym"], total,
                  self.ctr[wait] if wait else 0, oa, first, rect, cred, peers, me,
                  sp["rows"] if sp["rows"] > 1 else 0, sp["pitch"], sp["l1_stride"], sp["slot_step"], (ndims-1) << 8)
        base = b.li(desc_addr)
        b.st(base, self._noc_ptr(b, dram.buf), 0)
        for i,v in enumerate(fields, 1): b.st(base, b.eval_sym(v), 4*i)
        b.st(base, dims_ptr, 76)

      if not isinstance(s.route, Group): fill_dma(); continue
      g, need_credits = s.route, wait is not None
      has_outer_loop = any(isinstance(l, Loop) for l in outer_path[1:])
      has_outer_when = any(isinstance(l, When) for l in outer_path[1:])
      out_addr = self.ctr[post] if (post is not None and s in self.posts_itself) else self.credits[s] + 4
      if not outer_path:
        fill_dma(g.rect, out_addr=out_addr)
        continue
      if s in self.ready:
        # The local alias edge protects this core. Before slot zero, prove
        # all other cores have also retired their previous consumers.
        def ready():
          line = b.li(self.ready[s])
          b.call(cfg.FW_WAIT, ZERO, ZERO)
          b.gate(g.me.ne(g.lead), lambda: b.call(cfg.FW_BCAST, line, ZERO, b.eval_sym(g.coord), ZERO, ZERO))
          b.gate(g.me.eq(g.lead), lambda: b.call(cfg.FW_WAIT, line, b.eval_sym(g.n-1)))
        b.gate(first.eq(0) & (total > 0), ready)
      def fill_lead(): fill_dma(g.rect, self.credits[s], g.n-1 if need_credits else Const(0), out_addr=out_addr)
      def fill_peer():
        ptot: Sym = (total if has_outer_loop else (total > pb.depth).where(total - pb.depth, 0)) if need_credits else Const(0)
        base = b.li(desc_addr)
        b.st(base, b.eval_sym(ptot), 4 * 6); b.st(base, ZERO if wait is None else b.li(self.ctr[wait]), 4 * 7)
        b.st(base, b.eval_sym(first), 4 * 9); b.st(base, b.eval_sym(g.coord), 4 * 10)
        b.st(base, b.li(pb.depth), 4 * 5)
        b.st(base, b.li(self.credits[s]), 4 * 11)
        b.st(base, b.li(1), 4 * 12)
        b.st(base, b.li(STREAM_PEER), 4 * 18)
      b.gate(g.me.eq(g.lead), fill_lead)
      b.gate(g.me.ne(g.lead), fill_peer)
      if has_outer_loop and need_credits:
        if has_outer_when: in_when_drain.append((s, first + total))
        elif s not in outer_shares: outer_shares.append(s)

    b.emit(RInst("fence"))
    b.call(cfg.FW_STREAM, b.li(args_base), b.li(len(specs)))
    for s, tgt in in_when_drain: self._drain_credits(b, s, tgt)

  def _emit_send(self, b:RV32Builder, s:Copy, posts:list[Edge]):
    line, noc1 = self.sent[s], 1 << 24
    if s in self.sync_send:
      ep = self.epoch(self.path[s], NCRISC)
      arrival, target = line, ep + 1
      cred_addr, cred_val = cast(Sym, Const(line + 16)), target
      if s in self.round_credits: cred_addr, cred_val = ep * 16 + (line + 16), Const(1)
      b.gate(s.route.frm.ne(0), lambda: b.call(cfg.FW_BCAST, b.eval_sym(cred_addr), ZERO, b.eval_sym(s.route.frm + noc1), ZERO, ZERO))
      b.gate(s.route.to.ne(0), lambda: (
        b.call(cfg.FW_WAIT, b.eval_sym(cred_addr), b.eval_sym(cred_val)),
        b.call(cfg.FW_SEND, b.eval_sym(s.route.to), b.eval_sym(self.l1_addr(s.dst, NCRISC)),
               b.eval_sym(self.l1_addr(s.src, NCRISC)), b.li(int(s.src.nbytes)), b.li(arrival), b.eval_sym(target), ZERO, ZERO)))
      b.call(cfg.FW_WAIT, ZERO, ZERO)
      b.gate(s.route.frm.ne(0), lambda: b.call(cfg.FW_WAIT, b.li(arrival), b.eval_sym(target)))
      self._noc_post(b, posts, NCRISC)
      return
    dst_b = self.bufs[s.dst.buf]
    there, here = [e for e in posts if e.ring is dst_b], [e for e in posts if e.ring is not dst_b]
    t_e, h_e = next(iter(there), None), next(iter(here), None)
    f_a, f_v = (ZERO, ZERO) if t_e is None else (b.li(self.ctr[t_e]), b.eval_sym(self.epoch(t_e.path, NCRISC) + 1))
    d_a, d_v = (ZERO, ZERO) if h_e is None else (b.li(self.ctr[h_e]), b.eval_sym(self.epoch(h_e.path, NCRISC) + 1))
    b.gate(s.route.frm.ne(0), lambda: b.call(cfg.FW_BCAST, b.li(line), ZERO, b.eval_sym(s.route.frm + noc1), ZERO, ZERO))
    b.gate(s.route.to.ne(0), lambda: (
      b.call(cfg.FW_WAIT, b.li(line), b.eval_sym(self.epoch(self.path[s], NCRISC) + 1)),
      b.call(cfg.FW_SEND, b.eval_sym(s.route.to), b.eval_sym(self.l1_addr(s.dst, NCRISC)),
             b.eval_sym(self.l1_addr(s.src, NCRISC)), b.li(int(s.src.nbytes)), f_a, f_v, d_a, d_v)))
    if here[:1]: b.gate(s.route.to.eq(0), lambda: self._noc_post(b, here[:1], NCRISC))
    if here[1:]: self._noc_post(b, here[1:], NCRISC)
    if there: b.gate(s.route.frm.eq(0), lambda: self._noc_post(b, there, NCRISC))

  def _emit_gather(self, b:RV32Builder, s:Copy, posts:list[Edge]):
    arrival, noc1 = self.sent[s], 1 << 24
    b.gate(s.route.to.ne(0), lambda: (
      b.call(cfg.FW_SEND, b.eval_sym(s.route.to), b.eval_sym(self.l1_addr(s.dst, NCRISC)),
             b.eval_sym(self.l1_addr(s.src, NCRISC)), b.li(int(s.src.nbytes)), ZERO, ZERO, ZERO, ZERO),
      b.call(cfg.FW_WAIT, ZERO, ZERO),
      b.call(cfg.FW_BCAST, b.li(arrival), ZERO, b.eval_sym(s.route.to + noc1), ZERO, ZERO)))
    b.gate(self.arrivals[s].ne(0), lambda: b.call(cfg.FW_WAIT, b.li(arrival), b.eval_sym(self.arrivals[s])))
    self._noc_post(b, posts, NCRISC)

  def _emit_bcast_l1(self, b:RV32Builder, s:Copy|Barrier, t:int):
    # Rendezvous on the local worker first, then the group's leader. Every
    # arrival and release is monotonic, including repeated barriers in loops.
    g, line, target = s.route, self.sent[s], self.epoch(self.path[s], t)+1
    b.call(cfg.FW_WAIT, ZERO, ZERO)
    if isinstance(s, Barrier):
      if t == BRISC:
        b.st(ZERO, b.eval_sym(target), line+32+4*t)
        b.emit(RInst("fence"))
        b.call(cfg.FW_WAIT, b.li(line), b.eval_sym(target))
        return
      for r in range(4): b.call(cfg.FW_WAIT, b.li(line+32+4*r), b.eval_sym(target))
    def leader():
      b.gate(g.n > 1, lambda: b.call(cfg.FW_WAIT, b.li(line+16), b.eval_sym(target * (g.n-1))))
      addr, size = (ZERO, ZERO) if isinstance(s, Barrier) else (b.eval_sym(self.l1_addr(s.dst, t)), b.li(int(s.dst.nbytes)))
      b.call(cfg.FW_BCAST, addr, size, b.eval_sym(g.rect | noc), b.li(line), b.eval_sym(target))
    noc = int(t == NCRISC) << 24
    b.gate(g.me.ne(g.lead), lambda: (
      b.call(cfg.FW_BCAST, b.li(line+16), ZERO, b.eval_sym(g.coord + noc), ZERO, ZERO),
      b.call(cfg.FW_WAIT, b.li(line), b.eval_sym(target))))
    b.gate(g.me.eq(g.lead), leader)

  def _emit_exchange(self, b:RV32Builder, s:Copy):
    b.call(cfg.FW_EXCHANGE, b.eval_sym(self.l1_addr(s.src, BRISC)), b.eval_sym(self.l1_addr(s.dst, BRISC)),
           b.li(int(s.src.nbytes)), b.li(self.cores), b.li(self.exchange_ctrl))
    b.emit(RInst("fence"))

  def _emit_landed(self, b:RV32Builder, x:Node, path:tuple[Loop|When, ...], waited:set[Stmt]):
    for s in (iter_stmts(x.body) if isinstance(x, (Loop, When)) else [x]):
      if s not in self.credits or s in self.posts_itself or s in waited: continue
      waited.add(s)
      target, active = self.epoch(path, BRISC) + 1, Const(True)
      for l in self.path[s][len(path):]:
        if isinstance(l, When): active = active & l.cond
        else: target = self._count_var(l, BRISC) if l in self.counts else target * sym(l.n)
      b.gate(active, lambda: b.call(cfg.FW_WAIT, b.li(self.credits[s]+4), b.eval_sym(target)))

  def _build_noc(self, t:int, b:RV32Builder):
    waited_shares: set[Stmt] = set()
    outer_shares: list[Copy] = []
    def _is_dma(z:Node) -> bool:
      return isinstance(z, Copy) and z.dma
    def walk(l:Loop|When, path:tuple[Loop|When, ...]):
      for i, x in enumerate(l.body):
        mine = [s for s in (iter_stmts(x.body) if isinstance(x, (Loop, When)) else [x]) if t in stmt_riscs(s)]
        if not mine: continue
        waits, posts = self._sync_at(l, i, t)
        for e in waits: self._noc_wait(b, e, t)
        if isinstance(x, Loop):
          nest: list[Loop] = [x]
          while True:
            cur = nest[-1]
            mb = [z for z in cur.body if any(t in stmt_riscs(s) for s in (iter_stmts(z.body) if isinstance(z, (Loop, When)) else [z]))]
            if (len(mb) == 1 and isinstance(mb[0], Loop) and mb[0] not in self.counts
                and not any(e.path[-1] is cur and (e.c == t or e.p == t) for e in self.es)):
              nest.append(mb[0])
            else: break
          if mb and all(_is_dma(z) for z in mb):
            inner, dmas = nest[-1], cast(list[Copy], mb)
            on = [e for e in self.es if any(e.path[-1] is nl for nl in nest)]
            why: str|None = None
            specs: list[dict[str, Any]] = []
            if len(dmas) > STREAM_MAX_STREAMS: why = f">{STREAM_MAX_STREAMS} concurrent DMAs in loop"
            elif len({self.bufs[s.local.buf] for s in dmas}) != len(dmas):
              why = "multiple DMAs share one L1 buffer"
            else:
              edge_hits = 0
              for s in dmas:
                ins_s = [e for e in on if e.path[-1] is inner and e.c == t and inner.body[e.at_c] is s]
                outs_s = [e for e in on if e.path[-1] is inner and e.p == t and inner.body[e.at_p] is s]
                edge_hits += len(ins_s) + len(outs_s)
                if len(ins_s) > 1 or len({self.ctr[e] for e in outs_s}) > 1: why = "multiple sync edges"; break
                sp, err = self._analyze_stream_item(s, tuple(nest), next(iter(ins_s), None), next(iter(outs_s), None), t, path)
                if sp is None: why = err; break
                specs.append(sp)
              if why is None and edge_hits != sum((e.c == t) + (e.p == t) for e in on): why = "multiple sync edges"
            if why is None:
              if any(v.kind == "scalar" for sp in specs for v in sp["rem"].vars()): b.call(cfg.FW_WAIT, ZERO, ZERO)
              self._emit_stream_multi(b, specs, t, outer_shares)
              if x in self.counts:
                caddr = self.counts[x] + 4 * t
                b.st(ZERO, b.eval_sym(self._count_var(x, t) + sym(x.n)), caddr)
                b.emit(RInst("fence"))
              if t == BRISC:
                self._emit_landed(b, x, path, waited_shares)
              self._noc_post(b, posts, t)
              continue
            if len(nest) == 1 and prod(node_trips(nl) for nl in nest) > 1:
              self._warn(f"{NAMES[t]} loop missed FW_STREAM ({why}); using one stream per iteration")
          b.loop(x.var, x.n, lambda _: walk(x, (*path, x)))
          if x in self.counts:
            caddr = self.counts[x] + 4 * t
            b.st(ZERO, b.eval_sym(self._count_var(x, t) + sym(x.n)), caddr)
            b.emit(RInst("fence"))
        elif isinstance(x, When):
          def gated():
            walk(x, (*path, x))
            if x in self.counts:
              b.st(ZERO, b.eval_sym(self._count_var(x, t)+1), self.counts[x]+4*t)
              b.emit(RInst("fence"))
          b.gate(x.cond, gated)
        elif isinstance(x, Barrier) or isinstance(x.route, Group) and x.src.buf.l1:
          self._emit_bcast_l1(b, x, t)
        elif isinstance(x.route, Atomic):
          b.call(cfg.FW_WAIT, ZERO, ZERO)
          b.call(cfg.FW_ATOMIC, b.eval_sym(self.l1_addr(x.dst,t)), b.eval_sym(x.src._scalar()), b.li(self.atomic))
        elif x.route is LINK: self._emit_exchange(b, x)
        elif isinstance(x.route, Send):
          self._emit_send(b, x, posts); posts = []
        elif isinstance(x.route, Gather):
          self._emit_gather(b, x, posts); posts = []
        elif isinstance(x, Copy) and x.dma:
          own = self.bufs[x.local.buf]
          p_e = next((e for e in posts if e.ring is own), None) if (x not in self.credits or x in self.posts_itself) else None
          self._single_stream(b, x, t, p_e)
          posts = [e for e in posts if p_e is None or self.ctr[e] != self.ctr[p_e]]
        else: raise CompileError(f"unsupported NoC statement {type(x).__name__} on {NAMES[t]}")
        if t == BRISC and x in self.credits:
          self._emit_landed(b, x, path, waited_shares)
        self._noc_post(b, posts, t)

    def run_all():
      walk(self.root, (self.root,))
      if b.insts: b.call(cfg.FW_WAIT, ZERO, ZERO)
      if t == BRISC:
        for s in outer_shares:
          g, n_ever = s.route, cast(Sym, Const(1))
          for l in self.path[s][1:]:
            if isinstance(l, Loop): n_ever = self._count_var(l, BRISC) if l in self.counts else n_ever * sym(l.n)
          self._drain_credits(b, s, n_ever)

    if not isinstance(self.cores_sym, Const):
      b.gate(Var("core_id", 0, max(0, self.cores - 1), "special") < self.cores_sym, run_all)
    else: run_all()

  def _reads_more(self) -> bool:
    moved = {"r": 0, "w": 0}
    def go(l:Loop|When, n:int):
      for x in l.body:
        if isinstance(x, (Loop, When)): go(x, n * node_trips(x))
        elif isinstance(x, Copy) and x.src.buf.dram: moved["r"] += n * int(x.dst.nbytes)
        elif isinstance(x, Copy) and x.dst.buf.dram: moved["w"] += n * int(x.src.nbytes)
    go(self.root, 1)
    return moved["r"] > 2 * moved["w"]

  def _assemble(self):
    special = {"core_id": cfg.CORE_ID, "core_x": cfg.CORE_X, "core_y": cfg.CORE_Y}
    img, sizes = Image(), {}
    img.active = self.cores
    img.flags = PROG_READ_PORTS if self._reads_more() else 0
    img.l1_end = self.l1_end
    if self.exchange_bytes:
      img.flags |= PROG_EXCHANGE
      img.exchange = (self.exchange_bytes, self.rounds)
    img.bss = (KERNEL_CTRL, KERNEL_CTRL + self.ctrl)
    entries: dict[int, int] = {}
    asms: dict[int, list[RInst]] = {}
    for t in (BRISC, NCRISC, UNPACK, MATH, PACK):
      b = RV32Builder(special=special, kernargs=self.kernargs, var_resolver=self._var_resolver(t))
      if t < BRISC:
        stream = self._build_trisc(t)
        if stream: lower_trisc(stream, t, b, name=self.name, warnings=self.warnings)
      else: self._build_noc(t, b)
      code, alloc = assemble_rv32(b.insts, base=lambda sz: img.location(sz), gp_base=img.gp_base(),
                                  tp_base=cfg.INSTRN_BUF, put_rodata=img.put_rodata)
      sizes[t] = len(code)
      entries[t] = img.put(code)
      asms[t] = alloc
    binary = img.binary((entries[BRISC], entries[NCRISC], entries[UNPACK], entries[MATH], entries[PACK]))
    return binary, asms, sizes

  def compile(self) -> tuple[Program, dict[int, list[RInst]]]:
    limits = self.l1_limit
    ceiling = (limits if isinstance(limits,int) else min(limits[:self.cores])) & ~63
    binary, asms, sizes = self._assemble()
    # A single multicast code address has to fit every worker. Re-place
    # only if the measured image needs a smaller scratch budget. Each retry
    # strictly lowers the budget, even when changing depth changes code size.
    while self.l1_end + (span := round_up(len(binary),64)) > ceiling:
      if ceiling - span < DATA_BASE: raise L1Overflow(f"{self.name} code exceeds free worker L1")
      self.__init__(self.kernel, l1_limit=ceiling-span)
      binary, asms, sizes = self._assemble()
    self.l1_limit = limits
    self._warn_unrolled(self.root.body)
    if len(binary) > PROG_WARN_BYTES:
      detail = ", ".join(f"{NAMES[t]} {size} B" for t,size in sizes.items())
      self._warn(f"image {len(binary)} B exceeds 32 KiB ({detail}). Use loop(...) for unrolled code")
    if self.warnings and not getenv("TT_QUIET", 0):
      for w in self.warnings: _warn_once(w)
    scratch = tuple(max((p.at+p.size for p in self.bufs.values() if p.l1 and not p.is_param and p.core_mask >> c & 1),
                        default=DATA_BASE) for c in range(self.cores))
    prog = Program(binary, self.name, scratch, ceiling)
    if VIZ:
      from tinybh.viz import record_kernel
      record_kernel(prog, self, asms)
    return prog, asms

def assemble_tile_kernel(k:Kernel, *, l1_limit:int=L1_END) -> tuple[Program, dict[int, list[RInst]]]:
  return TileEmitter(k, l1_limit=l1_limit).compile()

def compile_tile_kernel(k:Kernel, *, l1_limit:int=L1_END) -> Program:
  return TileEmitter(k, l1_limit=l1_limit).compile()[0]
