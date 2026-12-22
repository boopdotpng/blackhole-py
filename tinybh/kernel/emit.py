"""Zero-UOp 5-RISC Blackhole compiler backend: TileIR -> Program binary + editable RV32/Tensix assembly."""
from __future__ import annotations
import functools, itertools, struct
from dataclasses import replace
from typing import Any, Callable, cast
from tinybh.dtype import AddrSpace, DType, dtypes
from tinybh.helpers import prod, round_up
from tinybh.hw import cfg, tensix as tt
from tinybh.hw.debug import debug_enabled
from tinybh.hw.program import (CTRL_MAX, DATA_BASE, GRID_ROWS, Image, KERNEL_CTRL, L1_END, PROG_EXCHANGE, PROG_READ_PORTS)
from tinybh.kernel.asm import RInst, RV32Builder, S0, ZERO, assemble_rv32, _s32
from tinybh.kernel.ir import (BRISC, DstBcast, DstReduce, DmaRead, DmaWrite, Elw, Exchange, FillDst, Gather, Group, Kernel,
                              LConst, LParam, Loop, MATH, Mvmul, NCRISC, Node, PACK, Pack, RawRV32, RawTensix, Send, SfpMacro,
                              Sfpu, Share, Stmt, UNPACK, UnpackToDst, When, ZeroDst, iter_stmts)
from tinybh.kernel.lregs import (Compiled, FMT as SFPU_FMT, SFPUError, at as lreg_at, compile_sfpu, fold_cols, fold_rows,
                                 lreg, lregs_of, lregs_written, subst_lane)
from tinybh.kernel.place import (CompileError, PlacedBuf, check, check_dst, collect_bufs, half_rows, max_trips, may_skip,
                                 node_trips, place_dst, place_l1, stmt_bufs, tiles_per_half, wide)
from tinybh.kernel.sym import Const, Sym, Var, _split_add, _term_coeff, sym
from tinybh.kernel.sync import Edge, assign_semaphores, compute_edges, stmt_riscs, verify_sync, write_port_edges
from tinybh.kernel.tensix import (TxItem, TxLoop, TxRawRV32, TxSettle, TxStoreCtr, TxWaitCtr, TxWhen, TxWord, lower_trisc,
                                  tx, tx_config, tx_config_dyn, tx_dyn)
from tinybh.kernel.view import Buf, View
from tinybh.queue import Program

NAMES = {UNPACK: "TRISC0 unpack", MATH: "TRISC1 math", PACK: "TRISC2 pack", BRISC: "BRISC", NCRISC: "NCRISC"}
S = tt.Stall

def _fmt_name(dt:DType) -> str:
  if dt is dtypes.float32: return "float"
  if dt is dtypes.bfloat16: return "bfloat16"
  if dt is dtypes.float16: return "half"
  if dt is dtypes.int32: return "int"
  if dt is dtypes.uint32: return "uint"
  if dt is dtypes.int16: return "short"
  if dt is dtypes.uint16: return "ushort"
  if dt is dtypes.int8: return "char"
  if dt is dtypes.uint8: return "uchar"
  if dt is dtypes.bool: return "bool"
  if dt is dtypes.bfp8: return "bfp8"
  if dt is dtypes.bfp4: return "bfp4"
  if dt is dtypes.fp8e4m3: return "fp8e4m3"
  return dt.name

def _inner_runs(v:View) -> list[tuple[int, int]]:
  """Coalesced (count, element_stride) runs from innermost to outermost."""
  rs = list(reversed(v.runs()))
  if not rs: return [(1, 1)]
  out: list[tuple[int, int]] = []
  for cnt, st in rs:
    check(isinstance(cnt, int) and isinstance(st, int), f"dynamic stride/shape run in {v.render()}")
    out.append((int(cnt), int(st)))
  return out

def _exact_div(s:Sym, d:int) -> Sym|None:
  """Return s // d if every additive term and constant of s is an exact multiple of d, else None."""
  if d == 1: return s
  const = 0
  terms: dict[Sym, int] = {}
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
  """If s == k*v + rest where rest doesn't mention v, return (k, rest); else None."""
  const = 0
  k_v = 0
  rest: Sym = Const(0)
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

def _sym_vars_of_stmt(s:Stmt) -> set[Var]:
  out: set[Var] = set()
  def add_v(v:View):
    out.update(v.offset.vars())
  for fld in ("dst", "src", "a", "b"):
    val = getattr(s, fld, None)
    if isinstance(val, View): add_v(val)
  if isinstance(s, Share):
    for f in (s.group.n, s.group.me, s.group.lead, s.group.coord, s.group.rect): out.update(f.vars())
  elif isinstance(s, Send):
    out.update(s.to.vars()); out.update(s.frm.vars())
  elif isinstance(s, Gather):
    out.update(s.to.vars()); out.update(s.count.vars())
  elif isinstance(s, Sfpu):
    for a in s.args:
      if isinstance(a, View): add_v(a)
      elif isinstance(a, Sym): out.update(a.vars())
  elif isinstance(s, FillDst) and isinstance(s.val, Sym):
    out.update(s.val.vars())
  elif isinstance(s, Pack) and isinstance(s.l1_acc, Sym):
    out.update(s.l1_acc.vars())
  return out

def _step_lreg(reg:int, by:int) -> tt.Tensix:
  return tt.SFPIADD(imm=by & 0xfff, src=reg, dest=reg, mode=5)

def _load_lreg(reg:int, v:Sym) -> list[TxItem]:
  return [tx_dyn(tt.SFPLOADI(lreg=reg, mode=tt.LoadImm.UPPER), (v >> 16) & 0xffff),
          tx_dyn(tt.SFPLOADI(lreg=reg, mode=tt.LoadImm.LOWER), v & 0xffff)]

def _macro(s:SfpMacro, row:int) -> tuple[list[tt.Tensix], list[tt.Tensix], list[tt.Tensix]]:
  ws = [tt.decode(w) for w in s.words]
  tmpl = [tt.decode(w) for w in s.templates]
  U = tt.SfpuSubunit
  check(all(w is not None and w.is_sfpu for w in (*ws, *tmpl)), "sfpmacro takes SFPU words")
  check(len(tmpl) <= 4 and len(s.seqs) <= 4, "SFPLOADMACRO has 4 templates and 4 sequences")
  check(ws and isinstance(ws[-1], tt.SfpuMem), "sfpmacro last word must be SFPLOAD/SFPSTORE/SFPLOADMACRO")
  setup = [cast(tt.Tensix, cast(Any, w).replace(dest=12 + i)) for i, w in enumerate(tmpl)]
  late = 0
  def field(unit, x:tuple[int, ...]|None) -> int:
    if x is None: return 0
    t, delay, flags = (*x, 0)[:3]
    check(0 <= t < len(tmpl) and 0 <= delay < 8 and flags & 0x3f == 0, f"macro sequence {x}")
    check(cast(tt.Tensix, tmpl[t]).sfpu_subunit is unit or cast(tt.Tensix, tmpl[t]).op is tt.TensixOp.SFPNOP,
          f"{cast(tt.Tensix, tmpl[t]).name} doesn't run on {unit.name}")
    return flags | (delay << 3) | (4 + t)
  for i, sq in enumerate(s.seqs):
    v = field(U.SIMPLE, sq.simple) | (field(U.MAD, sq.mad) << 8) | (field(U.ROUND, sq.round) << 16)
    if sq.store is not None:
      delay, flags = (*sq.store, 0)[:2]
      check(0 <= delay <= 4 and flags & 0x3f == 0, "a store's delay is at most 4")
      v |= (flags | (delay << 3) | 3) << 24
    late = max([late, *(x[1] for x in (sq.simple, sq.mad, sq.round) if x), *(sq.store[:1] if sq.store else ())])
    setup += [tt.SFPLOADI(lreg=0, mode=tt.LoadImm.UPPER, imm=v >> 16),
              tt.SFPLOADI(lreg=0, mode=tt.LoadImm.LOWER, imm=v & 0xffff),
              tt.SFPCONFIG(target=4 + i)]
  if s.seqs: setup += [tt.SFPCONFIG(imm=int(s.store_format), target=8, mode=1), tt.SFPNOP()]
  setup += [cast(tt.Tensix, tt.decode(w)) for w in s.setup]
  body = [w.replace(addr=w.addr + row) if isinstance(w, tt.SfpuMem) else cast(tt.Tensix, w) for w in ws]
  return setup, body, [tt.SFPNOP()] * (late + 2 if s.seqs else 0)

def _replace_nodes(nodes:list[Node], mapping:dict[int, Stmt]) -> list[Node]:
  out: list[Node] = []
  for n in nodes:
    if isinstance(n, Loop): out.append(Loop(n.var, n.n, _replace_nodes(n.body, mapping)))
    elif isinstance(n, When): out.append(When(n.cond, _replace_nodes(n.body, mapping)))
    else: out.append(mapping.get(id(n), n))
  return out

# **** TileIR -> 5-RISC Lowering ****

class TileEmitter:
  def __init__(self, kernel:Kernel, *, l1_limit:int=L1_END):
    self.kernel = kernel
    self.name = kernel.name
    self.cores_sym = sym(kernel.cores)
    self.cores = int(self.cores_sym.vmax)
    self.kernargs = _kernarg_offsets(kernel.params)
    self._lid = itertools.count(1 << 20)
    self.root = Loop(Var("__kernel__", 0, 0, "loop"), 1, list(kernel.body))

    # Placement & Dst format verification
    self.bufs = collect_bufs(self.root)
    place_dst(self.root, self.bufs)
    while bad_zeros := check_dst(self.root, self.bufs):
      repl = {id(z): FillDst(z.dst, 0.0, z.line) for z in bad_zeros}
      self.root = Loop(self.root.var, 1, _replace_nodes(self.root.body, repl))
    self.l1_end = place_l1(self.root, self.bufs, l1_limit=l1_limit)

    # Paths & varying-bound loop counters
    self.path: dict[Stmt, tuple[Loop|When, ...]] = {}
    varying: list[Loop] = []
    def walk(l:Loop|When, path:tuple[Loop|When, ...]):
      for x in l.body:
        if isinstance(x, Loop):
          if isinstance(x.n, Sym) and not isinstance(x.n, Const):
            if any(vr.kind in ("loop", "scalar") for vr in x.n.vars()): varying.append(x)
          walk(x, (*path, x))
        elif isinstance(x, When): walk(x, (*path, x))
        else: self.path[x] = path
    walk(self.root, (self.root,))

    need_cnt = {l for l in varying if any(l in p for p in (*(b.path for b in self.bufs.values()),
                *(self.path[s] for s in self.path if isinstance(s, (Share, Send, Gather)))))}
    self.counts: dict[Loop, int] = {l: KERNEL_CTRL + 32 * i for i, l in enumerate(l for l in varying if l in need_cnt)}
    self.count_vars: dict[tuple[Loop, int], Var] = {}

    # Sync edges & semaphore allocation
    self.es = compute_edges(self.root, self.bufs)
    self.es += write_port_edges(self.root, self.es)
    groups = assign_semaphores(self.root, [e for e in self.es if e.sem])
    self.es = [e for e in self.es if not e.sem or any(e in g for g in groups)]
    def often(g:list[Edge]) -> int: return sum(prod(node_trips(l) for l in e.path) for e in g)
    able = sorted((g for g in groups if not any(l in varying and l not in self.counts for e in g for l in e.path)), key=often)
    for g in able[:max(0, len(groups) - 8)]:
      groups.remove(g)
      self.es = [replace(e, sem=False) if e in g else e for e in self.es]
    check(len(groups) <= 8, f"{sum(map(len, groups))} Dst hand-overs in {len(groups)} orders > 8 hardware semaphores")
    self.sem = {e: i for i, g in enumerate(groups) for e in g}
    self.sem_init = {i: g[0].lag * sum(o.path[-1] is g[0].path[-1] for o in g) for i, g in enumerate(groups) if g[0].lag}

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
    self.zero = at
    at += 16

    # Multicast credits, send/gather/bcast_l1 arrival flags, FW_STREAM args, exchange desc
    self.credits: dict[Stmt, int] = {}
    self.posts_itself: set[Stmt] = set()
    self.credit_step: dict[Stmt, int] = {}
    self.credit_mul: dict[Stmt, int] = {}
    self.sent: dict[Stmt, int] = {}
    self.sync_send: set[Stmt] = set()
    self.round_credits: set[Stmt] = set()
    writers: dict[Buf, int] = {}
    for s in self.path:
      for b in s.writes: writers[b] = writers.get(b, 0) + 1

    share_groups: dict[tuple, list[Share]] = {}
    for s, path in self.path.items():
      if isinstance(s, Share) and s.src.space is AddrSpace.GLOBAL:
        key = (path, s.group) if all(isinstance(l, Loop) for l in path[1:]) else (s,)
        share_groups.setdefault(key, []).append(s)
    for grp in share_groups.values():
      table = at
      at += 16 * (1 + int(grp[0].group.n.vmax))
      for idx, s in enumerate(grp):
        b = self.bufs[s.dst.buf]
        sole = self.path[s] == b.path and writers[b.buf] == 1
        posts = any(e.ring is b and e.p == s.risc and e.path[-1].body[e.at_p] is s for e in self.ctr)
        if sole and posts: self.posts_itself.add(s)
        self.credits[s], self.credit_step[s], self.credit_mul[s] = table, idx, len(grp)

    for s, path in self.path.items():
      if isinstance(s, Share) and s.src.space is AddrSpace.LOCAL:
        self.sent[s], at = at, at + 32
      elif isinstance(s, Gather):
        check(prod(node_trips(l) for l in path) == 1, "gather() runs once per launch")
        self.sent[s], at = at, at + 16
      elif isinstance(s, Send):
        b = self.bufs[s.dst.buf]
        sole = path == b.path and writers[b.buf] == 1
        posts = any(e.ring is b and e.p == s.risc and e.path[-1].body[e.at_p] is s for e in self.ctr)
        rounds = 1
        if any(vr.kind == "loop" for vr in (s.to.vars() | s.frm.vars())):
          self.round_credits.add(s)
          rounds = prod(node_trips(l) for l in path)
        overlaps = any(x is not b and x.overlaps(b) for x in self.bufs.values())
        if not sole or not posts or overlaps or s in self.round_credits: self.sync_send.add(s)
        self.sent[s], at = at, at + 16 * (rounds + int(s in self.sync_send))

    self.stream_args = round_up(at, 64)
    self.exchange_bytes = self.rounds = 0
    for s, path in self.path.items():
      if isinstance(s, Exchange):
        check(isinstance(self.cores_sym, Const) and all(isinstance(l, Loop) and isinstance(l.n, int) for l in path),
              "exchange needs fixed cores and unconditional fixed-trip loops")
        n = int(s.dst.nbytes)
        check(n > 0 and n % 64 == 0 and self.exchange_bytes in (0, n), "exchange needs one 64B-multiple size per kernel")
        self.exchange_bytes = n
        self.rounds += prod(int(cast(Loop, l).n) for l in path)
    self.exchange_ctrl = self.stream_args + 128
    self.ctrl = self.exchange_ctrl + (32 if self.exchange_bytes else 0) - KERNEL_CTRL
    check(self.ctrl <= CTRL_MAX, f"too many L1 hand-overs: {self.ctrl}/{CTRL_MAX} bytes")

    verify_sync(self.root, self.es, self.sem, self.ctr, self.progress, self.sem_init, self.name)

  # **** Address, slot, epoch helpers ****

  def _count_var(self, l:Loop, t:int) -> Var:
    key = (l, t)
    if key not in self.count_vars:
      self.count_vars[key] = Var(f"__cnt_{id(l)}_{t}", 0, 1 << 30, "count", ref=self.counts[l] + 4 * t)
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
    b = self.bufs[v.buf]
    check(isinstance(v.offset, Const), f"Dst view offset must be constant: {v.render()}")
    off = int(cast(Const, v.offset).val)
    face_elems = int(b.buf.shape[-2]) * 16
    check(off % face_elems == 0, f"Dst view must start on whole tile: {v.render()}")
    return b.at + 16 * (off // face_elems)

  def dst_bank(self, v:View, t:int) -> TxItem:
    b = self.bufs[v.buf]
    return tx_config_dyn(cfg.THREAD.dst_offset, self.slot(b, t) * half_rows(b.buf.dtype))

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
                   by_row:bool=False, bfp_fmt:DType|None=None, loop:Loop|When|None=None) -> tuple[list[TxItem], list[TxItem]]:
    fmt = _fmt_name(bfp_fmt or v.dtype)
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
    pitch = rs[1][1] if len(rs) == 2 else n * pieces // rows
    if by_row:
      check(len(v.shape) == 4 and v.shape[2] == 1 and pitch % 16 == 0 and pitch <= 255 * 16 and rows <= 16,
            f"tileize requires [r, c, 1, 16] with pitch <= 4080, not {v.shape}")
      n, size = 16, rows * pitch * f.itemsize
    src_fmt, out_sz = f.src_fmt, (2 if f.src_fmt in (cfg.DataFormat.FLOAT16, cfg.DataFormat.FLOAT16_B) else f.itemsize)
    if to_dst is not None:
      check(tiles * rows * 16 == int(to_dst.numel) and int(to_dst.shape[-2]) == rows and (to_dst.dtype is v.dtype or bool(f.bfp_face_bytes)),
            f"unpack to Dst can't convert {v.dtype} {v.shape} to {to_dst.dtype} {to_dst.shape}")
      src_fmt, out_sz = f.l1_fmt, f.itemsize

    rel = self.l1_rel(v, UNPACK)
    # Check if Z counter can step over an enclosing constant loop
    step = 0
    if isinstance(loop, Loop) and isinstance(loop.n, int) and 1 < loop.n <= 255 and to_dst is None and not f.bfp_face_bytes and pieces == 1 and not by_row:
      u_ops = [s for s in iter_stmts(loop.body) if UNPACK in stmt_riscs(s)]
      if len(u_ops) == 1:
        lc = _linear_coeff(rel, loop.var)
        if lc is not None and lc[0] == size:
          step = 1
          rel = lc[1]
    span = size * (int(cast(Loop, loop).n) if step else 1)
    cfgs = [up.in_fmt(f.l1_fmt), up.out_fmt(src_fmt), up.context_in_fmt[0](f.l1_fmt), up.context_out_fmt[0](src_fmt),
            up.lf8_e4m3(f.lf8_e4m3), up.x_dim(n), up.y_dim(pitch // 16 if by_row else 1),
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
    zw: list[TxItem] = tx(tt.SETADCZW(counters=adc, mask=15))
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

  def _emit_math_config(self, dst:View, a:View, b:View) -> list[TxItem]:
    out: list[TxItem] = []
    for i, x in enumerate((a, b)):
      if not x.buf.dst: continue
      row, r, mov = self.dst_row(x), int(x.shape[-2]), (tt.MOVD2A, tt.MOVD2B)[i]
      out += [self.dst_bank(x, MATH), tx_config(cfg.MATH.fp32_dst_acc(int(wide(x.dtype))), *cfg.addr_mod_sets(0)),
              *tx(tt.STALLWAIT(stall=S.MATH, wait=(tt.Wait.SRCA_VLD, tt.Wait.SRCB_VLD)[i])),
              *tx(*(mov(src=16 * t_i + j, rows=2, dst=row + 16 * t_i + j)
                    for t_i in range(int(prod(x.shape[:-2]))) for j in range(0, r, 4)))]
    return [*out, self.dst_bank(dst, MATH), tx_config(cfg.MATH.fp32_dst_acc(int(wide(dst.dtype))))]

  def _fidelity(self, a_dt:DType, b_dt:DType, phases:int, exact:bool=False) -> tuple[int, int]:
    na, nb = _fmt_name(a_dt), _fmt_name(b_dt)
    check(cfg.DTYPE_FMT[na].exp_bits == cfg.DTYPE_FMT[nb].exp_bits, f"SrcA {na} and SrcB {nb} have different exponent widths")
    auto, incr = cfg.fidelity_plan(na, nb, exact)
    return (phases, 1) if phases else (auto, incr)

  def _phases(self, body:list[tt.Tensix], phases:int, last:tt.Tensix) -> list[TxItem]:
    if len(body) * phases <= tt.REPLAY_LEN + 1: return tx(*(body * phases)[:-1], last)
    return [*self._tx_loop(phases - 1, lambda _: tx(*body)), *tx(*body[:-1], last)]

  def _emit_zero_dst(self, dst:View) -> list[TxItem]:
    b = self.bufs[dst.buf]
    row, tiles, w = self.dst_row(dst), int(prod(dst.shape[:-2])), wide(b.buf.dtype)
    if row == 0 and tiles == tiles_per_half(b.buf.dtype):
      return [tx_dyn(tt.ZEROACC(mode=2, fp32=int(w)), self.slot(b, MATH))]
    return [self.dst_bank(dst, MATH), *tx(*(tt.ZEROACC(mode=1, fp32=int(w), where=row // 16 + t_i) for t_i in range(tiles)))]

  def _emit_mvmul(self, s:Mvmul) -> list[TxItem]:
    acc, row = s.dst, self.dst_row(s.dst)
    m, n, r = (1, int(acc.shape[0]), int(acc.shape[1])) if len(acc.shape) == 3 else (int(acc.shape[0]), int(acc.shape[1]), int(acc.shape[2]))
    check(m <= 4 and n <= 4 and (r == 16 or r <= 8), f"MVMUL takes up to 4x4 faces of 16 or <=8 rows, not {acc.shape}")
    (phases, incr), halves = self._fidelity(s.a.dtype, s.b.dtype, s.phases), (2 if r > 8 else 1)
    body = [tt.MVMUL(dst=row, addr_mod=6 if (i, j, h) == (m - 1, n - 1, halves - 1) else 3 if (j, h) == (n - 1, halves - 1) else 5 if h == halves - 1 else 4)
            for i in range(m) for j in range(n) for h in range(halves)]
    sets = cfg.mvmul_addr_sets(max(phases, 2), halves, incr) + (cfg.MATH.srca_unsigned(1), cfg.MATH.srcb_unsigned(1))
    pre = [] if s.acc else self._emit_zero_dst(s.dst)
    return [*pre, *self._emit_math_config(s.dst, s.a, s.b), tx_config(*sets), *self._phases(body, phases, tt.MVMUL(dst=row, addr_mod=2, release=3))]

  def _emit_elw(self, s:Elw) -> list[TxItem]:
    shp = s.dst.shape
    n, r = (int(shp[-3]), int(shp[-2])) if len(shp) > 2 else (1, int(shp[-2]))
    row = self.dst_row(s.dst)
    check(r == 16 and len(shp) <= 3 and n <= 4, f"ELW takes 1..4 whole 16x16 tiles, not {shp}")
    phases, incr = (1, 1) if s.op != "mul" else self._fidelity(s.a.dtype, s.b.dtype, s.phases, exact=True)
    word = {"add": tt.ELWADD, "sub": tt.ELWSUB, "mul": tt.ELWMUL}[s.op]
    B = tt.Broadcast
    bc = tt.Broadcast(s.bcast)
    def make(am:int, rel:int=0) -> tt.Tensix:
      return word(dst=row, addr_mod=am, release=rel, broadcast=bc, accumulate=int(s.acc and s.op != "mul"))
    sets = (*cfg.addr_mod_sets(1, srca_incr=8, srcb_incr=8 if bc in (B.NONE, B.COLUMN) else 0, dst_incr=8),
            *cfg.mvmul_addr_sets(max(phases, 2), 2, incr), cfg.MATH.srca_unsigned(1), cfg.MATH.srcb_unsigned(1))
    return [*self._emit_math_config(s.dst, s.a, s.b), tx_config(*sets), *self._phases([make(1)] * (2 * n - 1) + [make(6)], phases, make(2, 3))]

  def _emit_from_srca(self, dst:View) -> list[TxItem]:
    n, r, row = int(prod(dst.shape[:-2])), int(dst.shape[-2]), self.dst_row(dst)
    moves = [tt.MOVA2D(src=16 * t_i + i, rows=2, dst=row + 16 * t_i + i) for t_i in range(n) for i in range(0, r, 8)]
    return [self.dst_bank(dst, MATH), tx_config(cfg.MATH.fp32_dst_acc(int(wide(dst.dtype))), *cfg.addr_mod_sets(0)),
            *tx(*moves, tt.SETRWC(release=1))]

  def _emit_bcast(self, s:DstBcast) -> list[TxItem]:
    x, out, B, M, T = s.src, s.dst, tt.Broadcast, cfg.MATH, cfg.THREAD
    kind = B[s.kind] if isinstance(s.kind, str) else tt.Broadcast(s.kind)
    w = wide(out.dtype)
    (nx, rx), (n, r) = (int(prod(x.shape[:-2])), int(x.shape[-2])), (int(prod(out.shape[:-2])), int(out.shape[-2]))
    check(nx in (1, n) and nx <= 4 and x.dtype is out.dtype and kind is not B.NONE and s.row < rx,
          f"invalid DstBcast {kind.name} row={s.row} of {x.shape} -> {out.shape}")
    rows = [(16 * t_i + i, 2) for t_i in range(nx) for i in range(0, rx, 4)] if kind is B.COLUMN else [(16 * t_i + s.row, 0) for t_i in range(nx)]
    to = [(16 * t_i + i, 16 * (t_i % nx) + (i if kind is B.COLUMN else s.row))
          for t_i in range(n) for i in range(0, r, 4 if kind is B.COLUMN else 8)]
    def move(lo:int) -> list[TxItem]:
      return [self.dst_bank(x, MATH), *tx(*(tt.MOVD2B(lo16=lo, src=sr, rows=m, dst=self.dst_row(x) + sr) for sr, m in rows)),
              self.dst_bank(out, MATH),
              *tx(*(tt.MOVB2D(lo16=lo, src=sr, mode=int(kind) | (4 * (kind is B.COLUMN)), dst=self.dst_row(out) + dr) for dr, sr in to))]
    pre = [tx_config(*cfg.addr_mod_sets(0)), *tx(tt.STALLWAIT(stall=S.MATH, wait=tt.Wait.SRCB_VLD))]
    post = tx(tt.SETRWC(release=2))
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
    check(sp in (1, 2, len(at) // n, len(at)), f"invalid SFPU span {sp}")
    return at[::sp], at[:sp]

  def _emit_sfpu(self, s:Sfpu) -> list[TxItem]:
    t = s.thread
    dst = s.dst
    n, r = int(prod(dst.shape[:-2])), int(dst.shape[-2])
    runs, stores = self._sfpu_runs(dst, s.span)
    out_row = self.dst_row(dst)
    to_buf = self.bufs[dst.buf]
    # Separate tile View args from scalar Sym args
    scalar_args: dict[int, tuple[Sym, int]] = {}
    used_lregs = lregs_of(s.expr)
    free_lregs = [rg for rg in range(7, -1, -1) if rg not in used_lregs]
    for i, a in enumerate(s.args):
      if isinstance(a, Sym):
        check(bool(free_lregs), "too many scalar args for SFPU LRegs")
        scalar_args[i] = (a, free_lregs.pop(0))
      else:
        ab = self.bufs[a.buf]
        check(wide(a.dtype) == wide(dst.dtype) and ab.depth == to_buf.depth and self.slot(ab, t) == self.slot(to_buf, t),
              f"SFPU operand {a.render()} must be in the same Dst half & width as {dst.render()}")

    expr = subst_lane(s.expr, {i: lreg(rg, dtypes.int32) for i, (_, rg) in scalar_args.items()})
    again = set[int]() if (n == 1 or len(runs) == 1) else {i for i, a in enumerate(s.args) if isinstance(a, View) and int(prod(a.shape[:-2])) == 1}
    def comp(tile:int=0) -> Compiled:
      addrs = [-1 if i in scalar_args else (self.dst_row(cast(View, a)) - 16 * tile * (i in again)) & 1023 for i, a in enumerate(s.args)]
      fmts = [tt.SfpuFormat.INT32 if i in scalar_args else SFPU_FMT[cast(View, a).dtype] for i, a in enumerate(s.args)]
      try: return compile_sfpu(expr, addrs, fmts, [out_row + d for d in stores], SFPU_FMT[dst.dtype])
      except SFPUError as e: raise CompileError(f"TT: {e}") from e

    sf = comp(0)
    load_items = [it for v, rg in scalar_args.values() for it in _load_lreg(rg, v)]
    setup, body, ln = sf.setup, sf.body, sf.lane
    if again:
      check(ln is None, "lane() cannot be used with repeated single-tile SFPU operand")
      per = len(runs) // n
      bodies = [comp(t_i).body for t_i in range(n)]
      if per == 1:
        stream: list[TxItem] = tx(*(w.replace(addr=(w.addr + 16 * t_i) & 1023) if isinstance(w, tt.SfpuMem) else w
                                    for t_i, b_ in enumerate(bodies) for w in b_))
      else:
        stream = [tx_config(*cfg.addr_mod_sets(7, dst_incr=runs[1]))]
        for b_ in bodies:
          b_[-1] = cast(tt.SfpuMem, b_[-1]).replace(addr_mod=7)
          stream += self._tx_loop(per, lambda _, b_=b_: tx(*b_))
          if per * runs[1] < 16: stream += tx(tt.INCRWC(dst=16 - per * runs[1]))
        stream += tx(tt.SETRWC(mask=4))
    elif r > 4 and len(runs) > 1:
      by, whole = runs[1], (r == 16 or n == 1 or runs[1] == 16)
      body[-1] = cast(tt.SfpuMem, body[-1]).replace(addr_mod=7)
      if ln is None and whole:
        stream = self._tx_loop(len(runs), lambda _: tx(*body))
      else:
        vecs = self._tx_loop(len(runs) // n, lambda _: tx(*body)) if ln is None else [
          *tx(tt.SFPMOV(src=tt.LReg.LANE_X2, dest=ln)),
          *self._tx_loop(r // 4, lambda _: tx(*body, _step_lreg(ln, 1), *body, _step_lreg(ln, 63)))]
        if not whole: vecs += tx(tt.INCRWC(dst=8))
        stream = self._tx_loop(n, lambda _: vecs) if n > 1 else vecs
      stream = [tx_config(*cfg.addr_mod_sets(7, dst_incr=by)), *stream, *tx(tt.SETRWC(mask=4))]
    else:
      def at_d(d:int) -> list[tt.Tensix]:
        first = [] if ln is None else [_step_lreg(ln, 1) if d & 2 else tt.SFPMOV(src=tt.LReg.LANE_X2, dest=ln)]
        return [*first, *(w.replace(addr=w.addr + d) if isinstance(w, tt.SfpuMem) else w for w in body)]
      stream = tx(*(w for d in runs for w in at_d(d)))
    return [self.dst_bank(dst, t), *load_items, *tx(*setup), *stream]

  def _emit_dst_reduce(self, s:DstReduce) -> list[TxItem]:
    n, rows = int(prod(s.src.shape[:-2])), int(s.src.shape[-2])
    over = [a in s.axis for a in range(3)]
    check(not (over[1] and not over[2]), "dst_reduce over rows alone is unsupported (reduce both rows and cols)")
    v = LParam(0, s.src.dtype, "x")
    def combine(a, b): return a + b if s.op == "add" else a.maximum(b)
    y = functools.reduce(combine, [lreg_at(v, t_i, r_i, bool(h))
                                   for t_i in range(n if over[0] else 1)
                                   for r_i in range(0, rows if over[1] else 1, 4)
                                   for h in range(1 + over[2])])
    if over[1]: y = fold_rows(y, s.op, min(4, rows))
    if over[2]: y = fold_cols(y, s.op)
    span = 1 if not over[2] else 2 if not over[1] else 0 if over[0] else max(2, int(s.dst.shape[-2]) // 2)
    return self._emit_sfpu(Sfpu(s.dst, y, (s.src,), s.thread, span, s.line))

  def _emit_sfpmacro(self, s:SfpMacro) -> list[TxItem]:
    dst, t = s.dst, s.thread
    n, r = int(prod(dst.shape[:-2])), int(dst.shape[-2])
    runs, _ = self._sfpu_runs(dst, 1)
    setup, body, tail = _macro(s, self.dst_row(dst))
    if r > 4 and len(runs) > 1:
      by, whole = runs[1], (r == 16 or n == 1 or runs[1] == 16)
      body[-1] = cast(tt.SfpuMem, body[-1]).replace(addr_mod=7)
      vecs = self._tx_loop(len(runs), lambda _: tx(*body)) if whole else self._tx_loop(n, lambda _: [*self._tx_loop(len(runs) // n, lambda _: tx(*body)), *tx(tt.INCRWC(dst=8))])
      stream: list[TxItem] = [tx_config(*cfg.addr_mod_sets(7, dst_incr=by)), *vecs, *tx(tt.SETRWC(mask=4))]
    else:
      stream = tx(*(w.replace(addr=w.addr + d) if isinstance(w, tt.SfpuMem) else w for d in runs for w in body))
    return [self.dst_bank(dst, t), *tx(*setup), *stream, *tx(*tail)]

  def _emit_pack(self, s:Pack) -> list[TxItem]:
    val, out = s.src, s.dst
    b, d = self.bufs[out.buf], self.bufs[val.buf]
    pk, pc, A = cfg.PACK, cfg.PACK.ctx[0], tt.Adc.PACK
    n, r, w, src_dt, to_dt = int(prod(val.shape[:-2])), int(val.shape[-2]), wide(val.dtype), val.dtype, out.dtype
    check(int(out.numel) == n * r * 16 and r in (1, 2, 4, 8, 16), f"can't pack {val.shape} into {out.shape}")
    check(r == int(d.buf.shape[-2]) or (n == 1 and r <= int(d.buf.shape[-2])), f"can't pack {val.shape} from {d.buf.label}")
    check(to_dt is src_dt or (src_dt is dtypes.float32 and to_dt in (dtypes.bfloat16, dtypes.float16)), f"packer can't convert {src_dt} -> {to_dt}")
    acc_on = s.l1_acc is not False
    f = cfg.DTYPE_FMT[_fmt_name(to_dt)]
    narrow = w and to_dt is dtypes.bfloat16 and not acc_on
    ds = 2 if (narrow or not w) else 4
    in_fmt = cfg.DataFormat.FLOAT16_B if narrow else cfg.DTYPE_FMT[_fmt_name(src_dt)].l1_fmt
    row, rel, size, flat = self.dst_row(val), self.l1_rel(out, PACK), int(out.nbytes), _inner_runs(out)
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
      dest_dyn = [tx_config_dyn(pc.l1_dest_addr, at16)]
    cols = s.cols or 16
    sel = int(cols < 16)
    check(s.fill in (0.0, float("-inf")) and 1 <= cols <= 16, "packer fill must be 0.0 or -inf")
    check(not (s.relu and sel and s.fill), "relu with -inf fill is unsupported")
    prog = iter_stmts(self.root.body)
    last_w = [o for o in prog[:prog.index(s)] if val.buf in o.writes][-1:]
    filled = r >= 4 or not any(isinstance(o, (UnpackToDst, RawTensix)) for o in last_w)
    strided = filled and (row % 64 == 0 or (s.untileize and row // 16 % 4 + n <= 4)) and (s.untileize or (r == 1 and n <= 4))
    cfgs = [pk.edge_mode(int(s.fill != 0.0)), pk.edge_mask[1]((1 << cols) - 1), pk.row_set_mapping[1](0x55555555),
            pk.row_set_select(sel), pc.in_fmt(in_fmt), pc.out_fmt(f.l1_fmt), pk.lf8_e4m3(0), pk.round_10b(0),
            pk.read_unsigned(0), pc.exp_section_size(0), pc.disable_pack_zero_flags(int(acc_on)),
            pk.read_32b(int(w)), pk.y_stride(16 * ds),
            pk.z_stride(256 * ds * (n if (strided and not s.untileize) else 4 if (strided and n > 4) else 1)),
            pk.w_stride(1024 * ds), cfg.MATH.relu_mode(int(s.relu)), pk.l1_z_stride(pitch),
            *([pk.l1_w_stride(size), *([] if b.is_param else [pc.l1_dest_addr(b.at // 16 - 1)])] if near else []),
            cfg.PACK_ADDR_MOD[0].ysrc_incr(1 if strided else 4), cfg.PACK_ADDR_MOD[0].ydst_incr(4)]
    half = self.slot(d, PACK) * (half_rows(src_dt) // 64) + (row // 64)
    def step_cfg(i:int, **kw:int) -> list[cfg.Set]:
      return [getattr(cfg.PACK_ADDR_MOD[i], fn)(kw.get(fn, 0)) for fn in ("ysrc_incr", "ysrc_clear", "zsrc_incr", "zsrc_clear", "zdst_incr")]
    gaps = r < 16 and not strided and not s.untileize and n > 1
    if gaps: cfgs += step_cfg(2, ysrc_clear=1, zsrc_incr=1)
    l1_acc_val: Sym|int = 1 if s.l1_acc is True else 0 if s.l1_acc is False else s.l1_acc
    out_ = [tx_config(*cfgs), *dest_dyn, tx_config_dyn(pc.l1_acc, l1_acc_val),
            *tx(tt.SETADCXX(counters=A, x_end=15), tt.SETADCXY(counters=A, mask=11), tt.SETADCZW(counters=A, mask=5, ch0_z=row // 16 % 4)),
            tx_dyn(tt.SETADC(counters=A, channel=0, dim=3), half),
            tx_dyn(tt.SETADC(counters=A, channel=1, dim=3), slot_sym)]
    if s.untileize:
      out_.append(tx_config(*step_cfg(3, zsrc_incr=1), *step_cfg(2, ysrc_incr=int(strided), zsrc_clear=int(strided and n > 4), zdst_incr=int(pitch > 0))))
      if not strided:
        return [*out_, *(it for y in range(r) for it in (
          *(tx(tt.SETADC(counters=A, channel=0, dim=1, value=y), tt.SETADC(counters=A, channel=0, dim=2, value=row // 16 % 4)) if y else []),
          *self._tx_loop(n - 1, lambda _: tx(tt.PACR(rows=1, addr_mod=3))),
          *tx(tt.PACR(rows=1, addr_mod=2, last=int(pitch > 0 or y == r - 1)))))]
      line, few = [tt.PACR(strided=1, addr_mod=3, rows=15)] * ((n - 1) // 4), (1 << ((n - 1) % 4 + 1)) - 1
      return [*out_, *self._tx_loop(r - 1, lambda _: tx(*line, tt.PACR(strided=1, addr_mod=2, rows=few, last=int(pitch > 0)))),
              *tx(*line, tt.PACR(strided=1, addr_mod=1, rows=few, last=1))]
    if strided: return [*out_, *tx(tt.PACR(strided=1, addr_mod=1, last=1, rows=(1 << n) - 1))]
    if r == 16: return [*out_, *self._tx_loop(4 * n - 1, lambda _: tx(tt.PACR(rows=15))), *tx(tt.PACR(rows=15, addr_mod=1, last=1))]
    tile_w, few = [tt.PACR(rows=15)] * (r // 4 - 1), (1 << min(r, 4)) - 1
    return [*out_, *(self._tx_loop(n - 1, lambda _: tx(*tile_w, tt.PACR(rows=few, addr_mod=2))) if gaps else []),
            *tx(*tile_w, tt.PACR(rows=few, addr_mod=1, last=1))]

  def _emit_trisc_stmt(self, s:Stmt, t:int, loop:Loop|When) -> tuple[list[TxItem], list[TxItem]]:
    if isinstance(s, UnpackToDst):
      to_srca = s.dst.dtype is dtypes.float32 and s.src.dtype is not dtypes.float32
      if t == UNPACK:
        return self._emit_unpack(s.src, 0, to_dst=None if to_srca else s.dst, transposed=s.transpose, by_row=s.tileize, bfp_fmt=s.bfp_fmt, loop=loop)
      return [], self._emit_from_srca(s.dst)
    if isinstance(s, (Mvmul, Elw)):
      if t == UNPACK:
        pre: list[TxItem] = []
        body: list[TxItem] = []
        for unit, (v, tr, tl) in enumerate(((s.a, s.transpose_a, s.tileize_a), (s.b, s.transpose_b, s.tileize_b))):
          if v.buf.dst:
            body.extend(self._emit_fill_bank(unit, v.dtype))
          else:
            p_, b_ = self._emit_unpack(v, unit, transposed=tr, by_row=tl, loop=loop)
            pre.extend(p_); body.extend(b_)
        return pre, body
      return [], self._emit_mvmul(s) if isinstance(s, Mvmul) else self._emit_elw(s)
    if isinstance(s, DstBcast):
      if t == UNPACK: return [], self._emit_fill_bank(1, s.src.dtype)
      return [], self._emit_bcast(s)
    if isinstance(s, ZeroDst): return [], self._emit_zero_dst(s.dst)
    if isinstance(s, FillDst):
      ex = LConst(s.val, s.dst.dtype) if not isinstance(s.val, Sym) else LParam(0, s.dst.dtype)
      args = () if not isinstance(s.val, Sym) else (s.val,)
      return [], self._emit_sfpu(Sfpu(s.dst, ex, args, MATH, 1, s.line))
    if isinstance(s, Sfpu): return [], self._emit_sfpu(s)
    if isinstance(s, DstReduce): return [], self._emit_dst_reduce(s)
    if isinstance(s, SfpMacro): return [], self._emit_sfpmacro(s)
    if isinstance(s, Pack): return [], self._emit_pack(s)
    if isinstance(s, RawTensix):
      ws = [cast(tt.Tensix, tt.decode(w)) for w in s.words]
      pre = [tx_config(*s.cfg)] if s.cfg else []
      if s.writes_v and s.writes_v[0].buf.dst and t == MATH: pre = [self.dst_bank(s.writes_v[0], t), *pre]
      return [], [*pre, *tx(*ws)]
    if isinstance(s, RawRV32):
      return [], [TxRawRV32(lambda b, ops=s.ops: [b.emit(op) for op in ops])]
    raise CompileError(f"unsupported TRISC statement {type(s).__name__} on {NAMES[t]}")

  def _tx_wait(self, e:Edge, t:int) -> list[TxItem]:
    if e in self.sem:
      stall = S.MATH | S.SFPU | S.PACK | S.UNPACK | S.SYNC | S.CFG
      return tx(tt.SEMWAIT(stall=stall, sems=1 << self.sem[e], cond=tt.SemWait.STALL_ON_ZERO), tt.SEMGET(sems=1 << self.sem[e]))
    return [TxWaitCtr(self.ctr[e], self._ctr_target(e, t, wait=True))]

  def _tx_post(self, es:list[Edge], t:int) -> list[TxItem]:
    out: list[TxItem] = tx(*(tt.SEMPOST(sems=1 << self.sem[e]) for e in es if e in self.sem))
    if ctrs := list({self.ctr[e]: e for e in es if e in self.ctr}.values()):
      out.append(TxSettle())
      for e in ctrs: out.append(TxStoreCtr(self.ctr[e], self._ctr_target(e, t)))
    return out

  def _build_trisc(self, t:int) -> list[TxItem]:
    def walk(l:Loop|When, path:tuple[Loop|When, ...]) -> tuple[list[TxItem], list[TxItem]]:
      pre: list[TxItem] = []
      out: list[TxItem] = []
      for i, x in enumerate(l.body):
        mine = [s for s in (iter_stmts(x.body) if isinstance(x, (Loop, When)) else [x]) if t in stmt_riscs(s)]
        if not mine: continue
        waits = [e for e in self.es if e.path[-1] is l and e.c == t and e.at_c == i]
        posts = [e for e in self.es if e.path[-1] is l and e.p == t and e.at_p == i]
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
          out.append(TxWhen(x.cond, b_))
        else:
          p_, b_ = self._emit_trisc_stmt(x, t, l)
          pre.extend(p_); out.extend(b_)
        out.extend(self._tx_post(posts, t))
      return pre, out
    pre, out = walk(self.root, (self.root,))
    back = sorted({s for e, s in self.sem.items() if e.c == t and e.lag})
    start: list[TxItem] = tx(*(tt.SEMINIT(max=15, init=self.sem_init[s], sems=1 << s) for s in back))
    work = [*start, *pre, *out]
    if not isinstance(self.cores_sym, Const) and work:
      cid = Var("core_id", 0, max(0, self.cores - 1), "special")
      work = [TxWhen(cid < self.cores_sym, work)]
    return work

  # **** BRISC & NCRISC emitters (directly into RV32Builder) ****

  def _var_resolver(self, t:int) -> Callable[[RV32Builder, Var], Any]:
    def resolve(b:RV32Builder, v:Var):
      if v.kind == "count": return b.ld(ZERO, int(v.ref))
      if v.kind == "scalar":
        view: View = v.ref
        addr_r = b.eval_sym(self.l1_addr(view, t))
        return b.ld(addr_r, 0)
      if v.kind == "addr":
        view = v.ref
        return b.eval_sym(self.l1_addr(view, t))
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

  def _emit_dma(self, b:RV32Builder, s:DmaRead|DmaWrite|Share, t:int, wait:Edge|None, post:Edge|None):
    dram, local = (s.src, s.dst) if isinstance(s, (DmaRead, Share)) else (s.dst, s.src)
    p = self._noc_ptr(b, dram.buf)
    off = b.eval_sym(dram.offset * dram.dtype.itemsize)
    at = b.eval_sym(self.l1_addr(local, t))
    n = int(local.nbytes)
    if wait is not None: self._noc_wait(b, wait, t)
    d_addr, d_val = (ZERO, ZERO) if post is None else (b.li(self.ctr[post]), b.eval_sym(self.epoch(post.path, t) + 1))
    if not isinstance(s, Share):
      sz, sides = local.dtype.itemsize, (_inner_runs(dram), _inner_runs(local))
      row = min(sd[0][0] for sd in sides)
      rows = n // sz // row
      check(all(sd[0][1] == 1 and (len(sd) == 1 or (len(sd) == 2 and sd[0][0] == row)) for sd in sides),
            f"DMA requires contiguous or 2D rows: {dram.render()} <-> {local.render()}")
      if rows == 1 or all(len(sd) == 1 for sd in sides):
        b.call(cfg.FW_DMA, p, off, at, b.li(n), d_addr, d_val)
      else:
        pitch, stride = ((sd[1][1] if len(sd) == 2 else row) * sz for sd in sides)
        desc = b.rodata(struct.pack("<4I", row * sz, rows, pitch, stride))
        b.call(cfg.FW_DMA2D, p, off, at, desc, d_addr, d_val)
      return
    # BRISC DRAM -> L1 multicast Share
    g = s.group
    line = self.credits[s] + 16
    target = self.epoch(self.path[s], t) * self.credit_mul[s] + (1 + self.credit_step[s])
    if post is None: d_addr, d_val = b.li(self.credits[s]), b.eval_sym(target)
    layout = _inner_runs(dram)
    def do_peer():
      b.call(cfg.FW_BCAST, b.eval_sym(g.me * 16 + line), ZERO, b.eval_sym(g.coord), ZERO, ZERO)
    def do_lead():
      b.call(cfg.FW_WAIT, b.li(_s32(line - (1 << 31))), b.eval_sym(target), b.eval_sym(g.n + g.lead * 65536))
      if len(layout) == 1:
        b.call(cfg.FW_SHARE, p, off, at, b.li(n), d_addr, d_val, b.eval_sym(g.rect))
      else:
        check(len(layout) == 2 and layout[0][1] == 1, "share needs contiguous rows at fixed pitch")
        (width, _), (rows, pitch) = layout
        wbytes = width * dram.dtype.itemsize
        desc = b.rodata(struct.pack("<4I", wbytes, rows, pitch * dram.dtype.itemsize, wbytes | (1 << 31)))
        b.call(cfg.FW_DMA2D, p, off, at, desc, d_addr, d_val, b.eval_sym(g.rect))
    b.gate(g.me.ne(g.lead), do_peer)
    b.gate(g.me.eq(g.lead), do_lead)

  def _emit_stream(self, b:RV32Builder, s:DmaRead|DmaWrite|Share, nest:tuple[Loop, ...],
                   wait:Edge|None, post:Edge|None, t:int) -> bool:
    is_read = isinstance(s, (DmaRead, Share))
    local, dram = (s.dst, s.src) if is_read else (s.src, s.dst)
    pb = self.bufs[local.buf]
    if pb.path[-len(nest):] != nest or int(local.nbytes) * pb.depth != pb.size: return False
    if len(_inner_runs(dram)) > 1 or len(_inner_runs(local)) > 1: return False
    if any(l in self.counts for l in nest): return False
    off_bytes = dram.offset * dram.dtype.itemsize
    loops = [l for l in nest if not (isinstance(l.n, int) and l.n == 1)]
    if not loops or any(not isinstance(l.n, int) for l in loops[1:]): return False
    # Check uniform step across nest
    rem = off_bytes
    coeffs: dict[Loop, int] = {}
    for l in reversed(nest):
      lc = _linear_coeff(rem, l.var)
      if lc is None: return False
      coeffs[l], rem = lc
    step = coeffs[nest[-1]]
    if step < 0: return False
    for i, l in enumerate(loops):
      expected = step * prod(int(x.n) for x in loops[i + 1:])
      if coeffs[l] != expected: return False
    total: Sym = Const(1)
    for l in nest: total = total * sym(l.n)
    outer_path = pb.path[:len(pb.path) - len(nest)]
    first = self.epoch(outer_path, t) * total
    if wait is None and (not is_read or prod(node_trips(l) for l in pb.path) > pb.depth): return False
    shared = isinstance(s, Share)
    outer_loops = [l for l in outer_path[1:] if isinstance(l, Loop) or l in self.counts]
    if shared and (outer_loops or post is None or s not in self.posts_itself or self.credit_mul[s] > 1): return False
    args_addr = self.stream_args + (64 if not is_read else 0)
    def emit_call(rect:Sym=Const(0), cred:int=0, peers:Sym=Const(0), me:Sym=Const(0)):
      vals = (self._noc_ptr(b, dram.buf), b.eval_sym(rem), b.li(step), b.eval_sym(self.l1_base(pb)),
              b.li(int(local.nbytes)), b.li(pb.depth), b.eval_sym(total),
              b.li(self.zero if wait is None else self.ctr[wait]),
              b.li(self.zero + 4 if post is None else self.ctr[post]),
              b.eval_sym(first), b.eval_sym(rect), b.li(cred), b.eval_sym(peers), b.eval_sym(me))
      for i, r in enumerate(vals): b.st(ZERO, r, args_addr + 4 * i)
      b.emit(RInst("fence"))
      b.call(cfg.FW_STREAM, b.li(args_addr))
    if not shared:
      emit_call()
      return True
    assert isinstance(s, Share) and wait is not None
    g = s.group
    b.gate(g.me.eq(g.lead), lambda: emit_call(g.rect, self.credits[s] + 16, g.n, g.lead))
    def peer_loop():
      iv = Var(f"__st{next(self._lid)}", 0, max(0, total.vmax), "loop")
      b.loop(iv, total - pb.depth, lambda _: (
        b.call(cfg.FW_WAIT, b.li(self.ctr[wait]), b.eval_sym(iv + 1)),
        b.call(cfg.FW_BCAST, b.eval_sym(g.me * 16 + (self.credits[s] + 16)), ZERO, b.eval_sym(g.coord), ZERO, ZERO)))
    b.gate(g.me.ne(g.lead), peer_loop)
    return True

  def _emit_send(self, b:RV32Builder, s:Send, posts:list[Edge]):
    line, noc1 = self.sent[s], 1 << 24
    if s in self.sync_send:
      ep = self.epoch(self.path[s], NCRISC)
      arrival, target = line, ep + 1
      cred_addr: Sym = Const(line + 16)
      cred_val: Sym = target
      if s in self.round_credits: cred_addr, cred_val = ep * 16 + (line + 16), Const(1)
      b.gate(s.frm.ne(0), lambda: b.call(cfg.FW_BCAST, b.eval_sym(cred_addr), ZERO, b.eval_sym(s.frm + noc1), ZERO, ZERO))
      b.gate(s.to.ne(0), lambda: (
        b.call(cfg.FW_WAIT, b.eval_sym(cred_addr), b.eval_sym(cred_val)),
        b.call(cfg.FW_SEND, b.eval_sym(s.to), b.eval_sym(self.l1_addr(s.dst, NCRISC)),
               b.eval_sym(self.l1_addr(s.src, NCRISC)), b.li(int(s.src.nbytes)), b.li(arrival), b.eval_sym(target), ZERO, ZERO)))
      b.call(cfg.FW_WAIT, ZERO, ZERO)
      b.gate(s.frm.ne(0), lambda: b.call(cfg.FW_WAIT, b.li(arrival), b.eval_sym(target)))
      self._noc_post(b, posts, NCRISC)
      return
    dst_b = self.bufs[s.dst.buf]
    there = [e for e in posts if e.ring is dst_b]
    here = [e for e in posts if e.ring is not dst_b]
    t_e, h_e = next(iter(there), None), next(iter(here), None)
    f_a, f_v = (ZERO, ZERO) if t_e is None else (b.li(self.ctr[t_e]), b.eval_sym(self.epoch(t_e.path, NCRISC) + 1))
    d_a, d_v = (ZERO, ZERO) if h_e is None else (b.li(self.ctr[h_e]), b.eval_sym(self.epoch(h_e.path, NCRISC) + 1))
    b.gate(s.frm.ne(0), lambda: b.call(cfg.FW_BCAST, b.li(line), ZERO, b.eval_sym(s.frm + noc1), ZERO, ZERO))
    b.gate(s.to.ne(0), lambda: (
      b.call(cfg.FW_WAIT, b.li(line), b.eval_sym(self.epoch(self.path[s], NCRISC) + 1)),
      b.call(cfg.FW_SEND, b.eval_sym(s.to), b.eval_sym(self.l1_addr(s.dst, NCRISC)),
             b.eval_sym(self.l1_addr(s.src, NCRISC)), b.li(int(s.src.nbytes)), f_a, f_v, d_a, d_v)))
    if here[:1]: b.gate(s.to.eq(0), lambda: self._noc_post(b, here[:1], NCRISC))
    if here[1:]: self._noc_post(b, here[1:], NCRISC)
    if there: b.gate(s.frm.eq(0), lambda: self._noc_post(b, there, NCRISC))

  def _emit_gather(self, b:RV32Builder, s:Gather, posts:list[Edge]):
    arrival, noc1 = self.sent[s], 1 << 24
    b.gate(s.to.ne(0), lambda: (
      b.call(cfg.FW_SEND, b.eval_sym(s.to), b.eval_sym(self.l1_addr(s.dst, NCRISC)),
             b.eval_sym(self.l1_addr(s.src, NCRISC)), b.li(int(s.src.nbytes)), ZERO, ZERO, ZERO, ZERO),
      b.call(cfg.FW_WAIT, ZERO, ZERO),
      b.call(cfg.FW_BCAST, b.li(arrival), ZERO, b.eval_sym(s.to + noc1), ZERO, ZERO)))
    b.gate(s.count.ne(0), lambda: b.call(cfg.FW_WAIT, b.li(arrival), b.eval_sym(s.count)))
    self._noc_post(b, posts, NCRISC)

  def _emit_bcast_l1(self, b:RV32Builder, s:Share, posts:list[Edge]):
    g = s.group
    arrival, cred, noc1 = self.sent[s], self.sent[s] + 16, 1 << 24
    target = self.epoch(self.path[s], NCRISC) + 1
    b.gate(g.me.ne(g.lead), lambda: (
      b.call(cfg.FW_BCAST, b.li(cred), ZERO, b.eval_sym(g.coord + noc1), ZERO, ZERO),
      b.call(cfg.FW_WAIT, b.li(arrival), b.eval_sym(target))))
    b.gate(g.me.eq(g.lead), lambda: (
      b.gate(g.n > 1, lambda: b.call(cfg.FW_WAIT, b.li(cred), b.eval_sym(target * (g.n - 1)))),
      b.call(cfg.FW_BCAST, b.eval_sym(self.l1_addr(s.dst, NCRISC)), b.li(int(s.dst.nbytes)),
             b.eval_sym(g.rect), b.li(arrival), b.eval_sym(target))))
    self._noc_post(b, posts, NCRISC)

  def _emit_exchange(self, b:RV32Builder, s:Exchange):
    b.call(cfg.FW_EXCHANGE, b.eval_sym(self.l1_addr(s.src, BRISC)), b.eval_sym(self.l1_addr(s.dst, BRISC)),
           b.li(int(s.src.nbytes)), b.li(self.cores), b.li(self.exchange_ctrl))
    b.emit(RInst("fence"))

  def _emit_landed(self, b:RV32Builder, x:Node, path:tuple[Loop|When, ...], waited:set[Stmt]):
    by_addr: dict[int, Sym] = {}
    for s in (iter_stmts(x.body) if isinstance(x, (Loop, When)) else [x]):
      if s not in self.credits or s in self.posts_itself: continue
      waited.add(s)
      if self.path[s] == path:
        target = self.epoch(path, BRISC) * self.credit_mul[s] + (1 + self.credit_step[s])
      else:
        n: Sym = self.epoch(path, BRISC) + 1
        for l in self.path[s][len(path):]:
          if isinstance(l, Loop): n = self._count_var(l, BRISC) if l in self.counts else n * sym(l.n)
        target = n * self.credit_mul[s]
      by_addr[self.credits[s]] = target
    for addr, tgt in by_addr.items(): b.call(cfg.FW_WAIT, b.li(addr), b.eval_sym(tgt))

  def _build_noc(self, t:int, b:RV32Builder):
    waited_shares: set[Stmt] = set()
    brisc_reads = {u for s in iter_stmts(self.root.body) if s.risc == BRISC for u in s.reads} if t == BRISC else set()
    def walk(l:Loop|When, path:tuple[Loop|When, ...]):
      for i, x in enumerate(l.body):
        mine = [s for s in (iter_stmts(x.body) if isinstance(x, (Loop, When)) else [x]) if t in stmt_riscs(s)]
        if not mine: continue
        waits = [e for e in self.es if e.path[-1] is l and e.c == t and e.at_c == i]
        posts = [e for e in self.es if e.path[-1] is l and e.p == t and e.at_p == i]
        if isinstance(x, Loop):
          for e in waits: self._noc_wait(b, e, t)
          # Try FW_STREAM fusion for single-DMA loop nests
          nest: list[Loop] = []
          y: Node = x
          while isinstance(y, Loop) and len(mb := [z for z in y.body if any(t in stmt_riscs(s) for s in (iter_stmts(z.body) if isinstance(z, (Loop, When)) else [z]))]) == 1:
            nest.append(y); y = mb[0]
          if nest and isinstance(y, (DmaRead, DmaWrite, Share)) and (not isinstance(y, Share) or y.src.space is AddrSpace.GLOBAL):
            on = [e for e in self.es if any(e.path[-1] is nl for nl in nest)]
            ins = [e for e in on if e.c == t and e.path[-1].body[e.at_c] is y]
            outs = [e for e in on if e.p == t and e.path[-1].body[e.at_p] is y]
            alone = len(ins) + len(outs) == sum((e.c == t) + (e.p == t) for e in on) and len(ins) < 2 and len({self.ctr[e] for e in outs}) < 2
            if alone and self._emit_stream(b, y, tuple(nest), next(iter(ins), None), next(iter(outs), None), t):
              self._noc_post(b, posts, t)
              continue
          n = x.n.val if isinstance(x.n, Const) else x.n
          if isinstance(n, int) and n <= 0: pass
          elif isinstance(n, int) and n == 1:
            prev = dict(b._var_reg); b._var_reg[x.var] = ZERO
            walk(x, (*path, x))
            b._var_reg = prev
          else:
            b.loop(x.var, x.n, lambda _, x=x, p=(*path, x): walk(x, p))
          if x in self.counts:
            caddr = self.counts[x] + 4 * t
            b.st(ZERO, b.eval_sym(self._count_var(x, t) + sym(x.n)), caddr)
            b.emit(RInst("fence"))
        elif isinstance(x, When):
          for e in waits: self._noc_wait(b, e, t)
          if isinstance(x.cond, Const):
            if x.cond.val: walk(x, (*path, x))
          else:
            b.gate(x.cond, lambda x=x, p=(*path, x): walk(x, p))
        elif isinstance(x, Exchange):
          for e in waits: self._noc_wait(b, e, t)
          self._emit_exchange(b, x)
        elif isinstance(x, Send):
          for e in waits: self._noc_wait(b, e, t)
          self._emit_send(b, x, posts)
          posts = []
        elif isinstance(x, Gather):
          for e in waits: self._noc_wait(b, e, t)
          self._emit_gather(b, x, posts)
          posts = []
        elif isinstance(x, Share) and x.src.space is AddrSpace.LOCAL:
          for e in waits: self._noc_wait(b, e, t)
          self._emit_bcast_l1(b, x, posts)
          posts = []
        elif isinstance(x, (DmaRead, DmaWrite, Share)):
          own = self.bufs[x.dst.buf if isinstance(x, (DmaRead, Share)) else x.src.buf]
          w_e = next((e for e in waits if e.ring is own and e.lag), None) if isinstance(x, (DmaRead, Share)) else None
          p_e = next((e for e in posts if e.ring is own), None) if (x not in self.credits or x in self.posts_itself) else None
          for e in waits:
            if e is not w_e: self._noc_wait(b, e, t)
          self._emit_dma(b, x, t, w_e, p_e)
          posts = [e for e in posts if p_e is None or self.ctr[e] != self.ctr[p_e]]
        elif isinstance(x, RawRV32):
          for e in waits: self._noc_wait(b, e, t)
          for op in x.ops: b.emit(op)
        else:
          raise CompileError(f"unsupported NoC statement {type(x).__name__} on {NAMES[t]}")
        if t == BRISC and (posts or (isinstance(x, Share) and x in self.credits and x.dst.buf in brisc_reads)):
          self._emit_landed(b, x, path, waited_shares)
        self._noc_post(b, posts, t)

    def run_all():
      walk(self.root, (self.root,))
      if t == BRISC:
        unwaited: dict[int, Sym] = {}
        for s in iter_stmts(self.root.body):
          if s not in self.credits or s in self.posts_itself or s in waited_shares: continue
          if len(self.path[s]) == 1: tgt: Sym = Const(1 + self.credit_step[s])
          else:
            n: Sym = Const(1)
            for l in self.path[s][1:]:
              if isinstance(l, Loop): n = self._count_var(l, BRISC) if l in self.counts else n * sym(l.n)
            tgt = n * self.credit_mul[s]
          unwaited[self.credits[s]] = tgt
        for addr, tgt in unwaited.items(): b.call(cfg.FW_WAIT, b.li(addr), b.eval_sym(tgt))
      if b.insts: b.call(cfg.FW_WAIT, ZERO, ZERO)

    if not isinstance(self.cores_sym, Const):
      cid = Var("core_id", 0, max(0, self.cores - 1), "special")
      b.gate(cid < self.cores_sym, run_all)
    else:
      run_all()

  def _reads_more(self) -> bool:
    moved = {"r": 0, "w": 0}
    def go(l:Loop|When, n:int):
      for x in l.body:
        if isinstance(x, (Loop, When)): go(x, n * node_trips(x))
        elif isinstance(x, (DmaRead, Share)) and x.src.space is AddrSpace.GLOBAL: moved["r"] += n * int(x.dst.nbytes)
        elif isinstance(x, DmaWrite): moved["w"] += n * int(x.src.nbytes)
    go(self.root, 1)
    return moved["r"] > 2 * moved["w"]

  def compile(self) -> tuple[Program, dict[int, list[RInst]]]:
    img = Image()
    img.active = self.cores
    img.flags = PROG_READ_PORTS if self._reads_more() else 0
    img.l1_end = self.l1_end
    if self.exchange_bytes:
      img.flags |= PROG_EXCHANGE
      img.exchange = (self.exchange_bytes, self.rounds)
    img.bss = (KERNEL_CTRL, KERNEL_CTRL + self.ctrl)
    special = {"core_id": cfg.CORE_ID, "core_x": cfg.CORE_X, "core_y": cfg.CORE_Y}

    entries: dict[int, int] = {}
    asms: dict[int, list[RInst]] = {}
    for t in (BRISC, NCRISC, UNPACK, MATH, PACK):
      b = RV32Builder(special=special, kernargs=self.kernargs, var_resolver=self._var_resolver(t))
      if t < BRISC:
        stream = self._build_trisc(t)
        if stream: lower_trisc(stream, t, b, name=self.name)
      else:
        self._build_noc(t, b)
      code, alloc = assemble_rv32(b.insts, base=lambda sz: img.location(sz), gp_base=img.gp_base(),
                                  tp_base=cfg.INSTRN_BUF, put_rodata=img.put_rodata)
      entries[t] = img.put(code)
      asms[t] = alloc
    binary = img.binary((entries[BRISC], entries[NCRISC], entries[UNPACK], entries[MATH], entries[PACK]))
    if debug_enabled("place", self.name):
      print(f"TT: {self.name} on {self.cores} cores (L1 end {self.l1_end:#x})")
      for pb in self.bufs.values():
        loc = (f"p{pb.buf.slot}" if pb.is_param else hex(pb.at)) if pb.l1 else f"row {pb.at}"
        print(f"  {loc:>8}  {pb.buf.label}")
    return Program(binary, self.name), asms

def assemble_tile_kernel(k:Kernel, *, l1_limit:int=L1_END) -> tuple[Program, dict[int, list[RInst]]]:
  """Compile a TileIR Kernel into a Blackhole Program and per-RISC editable RV32/Tensix assembly."""
  return TileEmitter(k, l1_limit=l1_limit).compile()

def compile_tile_kernel(k:Kernel, *, l1_limit:int=L1_END) -> Program:
  """Compile a TileIR Kernel directly into a Blackhole Program."""
  return TileEmitter(k, l1_limit=l1_limit).compile()[0]
