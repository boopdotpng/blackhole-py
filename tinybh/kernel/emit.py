"""Emit Tensix and NoC RV32 instructions from a verified StreamProgram into a 5-entry worker image."""
from __future__ import annotations
import functools, itertools, struct, sys
from dataclasses import replace
from typing import Any, Callable, cast
from tinybh.dtype import DType, dtypes
from tinybh.helpers import VIZ, getenv, prod
from tinybh.hw import cfg, tensix as tt
from tinybh.hw.program import (DATA_BASE, Image, KERNEL_CTRL, L1_END, PROG_EXCHANGE, PROG_READ_PORTS)
from tinybh.kernel.asm import RInst, RV32Builder, ZERO, assemble_rv32
from tinybh.kernel.fusion import order_key, prepare_lane
from tinybh.kernel.ir import (Barrier, BRISC, Copy, Elw, Group, Kernel, LParam, LUnary, MATH, Mov, Mvmul,
                              NCRISC, PACK, Pack, Release, SRCA, SRCB, Scope, SfpMacro, Sfpu, Stmt, Transpose, UNPACK,
                              Unpack, ZeroDst, bind_lane, dtype_fmt_name as _fmt_name, effect, iter_stmts, maximum)
from tinybh.kernel.lregs import (Compiled, FMT as SFPU_FMT, SFPUError, SFPU_MACRO_OPS, at as lreg_at, compile_sfpu,
                                 fold_cols, fold_rows, interleave2, loadi, lregs_of, sfpu_macro_for, _word_lregs)
from tinybh.kernel.place import (CompileError, check, dst_row, dst_rows, half_rows,
                                 tiles_per_half, touched, wide, write_ports, ALL_PORTS, PORT_SHIFT)
from tinybh.kernel.sym import Const, Sym, Var, _exact_div, _linear_coeff, sym
from tinybh.kernel.noc import emit_noc, _inner_runs
from tinybh.kernel.sync import Counter, Semaphore, Signal
from tinybh.kernel.tensix import (TxItem, TxLoop, TxSettle, TxSfpuDrain, TxSfpuSetup, TxStoreCtr, TxWaitCtr, TxWhen,
                                  lower_trisc, tx, tx_config, tx_config_dyn, tx_dyn)
from tinybh.kernel.view import View, source_line
from tinybh.queue import Program

from tinybh.kernel.streams import NAMES, StreamProgram, lower_kernel

S = tt.Stall

@functools.lru_cache(maxsize=512)
def _warn_once(msg): print(msg, file=sys.stderr)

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
    elif w.dest >= 12: setup += [*loadi(0,int(w)), tt.SFPCONFIG(target=i), tt.SFPNOP()]
    else: setup.append(w.replace(dest=12+i))
  late = 0
  def field(unit, x:tuple[int, ...]|None) -> int:
    if x is None: return 0
    t, delay, flags = (*x, 0)[:3]
    check(0 <= t < len(tmpl) and 0 <= delay < 8 and flags in (0,64,128,192), f"macro sequence {x}")
    w = tmpl[t]
    check(w.sfpu_subunit is unit or w.op is O.SFPNOP, f"{w.name} doesn't run on {unit.name}")
    return flags | (delay << 3) | (4 + t)
  for i, sq in enumerate(s.seqs):
    v = field(U.SIMPLE, sq.simple) | (field(U.MAD, sq.mad) << 8) | (field(U.ROUND, sq.round) << 16)
    if sq.store is not None:
      delay, flags = (*sq.store, 0)[:2]
      check(0 <= delay <= 4 and flags in (0,64,128,192), "a store's delay is at most 4")
      v |= (flags | (delay << 3) | 3) << 24
    late = max([late, *(x[1] for x in (sq.simple, sq.mad, sq.round) if x), *(sq.store[:1] if sq.store else ())])
    setup += [*loadi(0,v), tt.SFPCONFIG(target=4+i)]
  if s.seqs: setup += [tt.SFPCONFIG(imm=int(s.store_format), target=8, mode=1), tt.SFPNOP()]
  for word in s.setup:
    w = decode(word, setup=True)
    check(not isinstance(w, tt.SfpuMem) and not w.lreg_writes & ~255, "macro setup must be non-memory SFPU")
    setup.append(w)
  body = [w.replace(addr=w.addr + row) if isinstance(w, tt.SfpuMem) else w for w in ws]
  return setup, body, (late + 2 if s.seqs else 0)

class ProgramEmitter:
  """Pure backend codegen from a verified Layer 2 StreamProgram to a 5-RISC binary image."""
  def __init__(self, prog:StreamProgram):
    self.prog = prog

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
          # SFPLOAD and SFPSTORE have static Dst offsets. In that case
          # replacing a Python loop by a hardware loop is not legal.
          if any(v.buf.dst and v.nbytes < v.buf.slot_bytes for s in iter_stmts(block[i-period+1:i+1])
                 for v in (*s.read_views,*s.write_views)):
            run = 0
            continue
          motif = ", ".join(kinds[i-period+1:i+1])
          self.prog._warn(f"repeated {motif} (12+ times). Use loop(...) for a hardware loop instead of Python range(...)")
          break
      else: continue
      break
    for x in block:
      if isinstance(x, Scope): self._warn_unrolled(x.body)

  def dst_row(self, v:View) -> int:
    return dst_row(self.prog.bufs[v.buf], v)

  def _dst_mask(self, *views:View, granularity:int=1, write=True) -> int:
    """Data, valid bits and the first operand's valid-bit write ports."""
    mask = 0
    for i,v in enumerate(views):
      rows = touched(self.prog.bufs[v.buf], v, granularity)
      mask |= sum(1 << row for row in rows)
      if not i and write: mask |= write_ports(rows) << PORT_SHIFT
    return mask

  def dst_bank(self, v:View, t:int) -> TxItem:
    b = self.prog.bufs[v.buf]
    return tx_config_dyn(cfg.THREAD.dst_offset, self.prog.slot(b, t) * half_rows(v.dtype))

  def _tx_loop(self, n:int, body:list[TxItem]) -> list[TxItem]:
    return [TxLoop(Var(f"__tl{next(self._lid)}",0,n-1,"loop"),n,body)] if n>0 else []

  def _emit_unpack(self, s:Unpack, loop:Scope, setup:list[TxItem]) -> list[TxItem]:
    p, v, unit, to_dst, by_row = self.prog, s.src, s.unit, s.dst, s.tileize
    base = p.resolved[s].base
    fmt = _fmt_name(v.dtype)
    f, size, b, up = cfg.DTYPE_FMT[fmt], int(v.nbytes), p.bufs[v.buf], cfg.UNPACK[unit]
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
    strided = not by_row and not v.is_contiguous()
    if strided:
      # One UNPACR per face. Channel 0 walks L1 planes, channel 1
      # advances by exactly one face in the same source bank.
      check(to_dst is None and not f.bfp_face_bytes and rows == 16 and len(rs) == 2 and rs[0] == (256, 1)
            and pitch % 256 == 0 and 1 <= pitch // 256 <= 255, f"invalid tiled face stride: {v.render()}")
      at_once, pieces, n = 1, tiles, 256
    if by_row and not v.is_contiguous():
      check(len(rs) == 2 and rs[0] == (tiles*16, 1), f"invalid row pitch: {v.render()}")
    if by_row:
      check(len(v.shape) == 4 and v.shape[2] == 1 and pitch % 16 == 0 and pitch <= 255 * 16 and rows <= 16,
            f"tileize requires [r, c, 1, 16] with pitch <= 4080, not {v.shape}")
      n, size = 16, rows * pitch * f.itemsize
    src_fmt, out_sz = f.src_fmt, (2 if f.src_fmt in (cfg.DataFormat.FLOAT16, cfg.DataFormat.FLOAT16_B) else f.itemsize)
    if to_dst is not None:
      check(tiles * rows * 16 == int(to_dst.numel) and to_dst.rows == rows and (to_dst.dtype is v.dtype or bool(f.bfp_face_bytes)),
            f"direct unpack cannot convert {v.dtype} {v.shape} to {to_dst.dtype} {to_dst.shape}; use unpack(SRCA, ...) + mov(..., SRCA) for widening")
      src_fmt, out_sz = f.l1_fmt, f.itemsize

    rel = p.l1_rel(v, UNPACK)
    check(_exact_div(rel, 16) is not None, f"unaligned unpack: {v.render()}")
    # UNPACR increments Z once. YDim scales this increment in units of
    # XDim, so a column of interleaved faces still fits a fixed-word MOP.
    # For BFP, Z-stepping doesn't advance per-tile exponents; step base_addr in-stream with CFGSHIFTMASK.
    step, bfp_step, stride = 0, 0, pitch // 256 if strided else 1
    span = size * stride
    if isinstance(loop, Scope) and loop.is_loop and isinstance(loop.n, int) and 1 < loop.n <= 255 and to_dst is None and not by_row and (pieces == 1 or strided):
      ops = [z for z in iter_stmts(loop.body) if isinstance(z, Unpack) and z.unit == unit]
      lc = _linear_coeff(rel, loop.var)
      if len(ops) == 1 and lc:
        if f.bfp_face_bytes:
          if not strided and 0 < lc[0] < DATA_BASE and lc[0] % 16 == 0:
            bfp_step, rel = lc[0] // 16, lc[1]
        elif strided and lc[0] == n*f.itemsize and loop.n <= stride:
          step, rel = 4, lc[1]  # Y indexes the column. Reset both Z counters per iteration.
        elif not strided and 0 < lc[0] <= min(255*size, (1 << 18)//loop.n) and lc[0] % size == 0:
          step, stride, span, rel = 1, lc[0]//size, lc[0]*loop.n, lc[1]
    cfgs = [up.in_fmt(f.l1_fmt), up.out_fmt(src_fmt), up.context_in_fmt[0](f.l1_fmt), up.context_out_fmt[0](src_fmt),
            up.lf8_e4m3(f.lf8_e4m3), up.x_dim(n), up.y_dim(pitch // 16 if by_row else stride),
            up.z_dim(int(loop.n) if step == 1 else rows if by_row else pieces), up.w_dim(0),
            up.transpose(int(s.transpose)), up.row_stride(16 * out_sz),
            up.face_stride((256 if by_row else n if pieces == 1 else at_once * 256) * out_sz),
            up.unpack_to_dst[0](int(to_dst is not None)),
            *([cfg.SCRATCH[unit](bfp_step)] if bfp_step else [])]
    adc, base_word = (tt.Adc.UNPACK0, tt.Adc.UNPACK1)[unit], up.base_addr[0]
    pre: list[TxItem] = []
    if unit == 0:
      cfgs += [up.tile_x_dim[0](n), up.tileize_mode(0), up.tileize_row_pitch(0),
               up.dst_addr[0](64 + (16 * self.dst_row(to_dst) if to_dst is not None else 0)),
               cfg.THREAD.srca_override_addr(int(to_dst is None))]
      if to_dst is not None: cfgs.append(up.w_stride(16 * half_rows(to_dst.dtype) * out_sz))
    zw: list[TxItem] = tx(tt.SETADCZW(counters=adc, mask=15, ch1_z=base // 16))
    w = _exact_div(rel, span)
    near = w is not None and not f.bfp_face_bytes and w.vmax < 256 and (w.vmax + 1) * span <= (1 << 18)
    use_w = near and not isinstance(rel,Const)
    addr = (p.l1_base(b) >> 4) - 1
    if not use_w: addr += _exact_div(rel,16)
    if bfp_step:
      addr = addr - bfp_step
    if not b.is_param and (use_w or isinstance(rel,Const)): cfgs.append(base_word(int(addr)))
    else: pre.append(tx_config_dyn(base_word,addr))
    if use_w: zw.append(tx_dyn(tt.SETADC(counters=adc,channel=0,dim=3),w))
    if to_dst is not None:
      zw.append(tx_dyn(tt.SETADC(counters=adc, channel=1, dim=3), p.slot(p.bufs[to_dst.buf], UNPACK)))
    pre += [tx_config(*cfgs), *zw, *tx(tt.SETADCXY(counters=adc, mask=11), tt.SETADCXX(counters=adc, x_end=n - 1))]
    def unpack(steps, last=False):
      return tx(tt.UNPACR(unpacker=unit, steps=steps, per_ctx=1, set_dvalid=int(last and to_dst is None), last=1))
    if by_row:
      for i in range(tiles):
        if i: pre += tx(tt.SETADCXY(counters=adc,mask=8), tt.SETADCZW(counters=adc,mask=1),
                        tt.SETADC(counters=adc,channel=0,dim=1,value=i), tt.SETADC(counters=adc,channel=1,dim=2,value=i))
        pre += self._tx_loop(rows-1,unpack(0x41)) + unpack(0x41,i==tiles-1)
      return pre
    word = self._tx_loop(pieces-1,unpack(0x11)) + unpack(step,True)
    if bfp_step:
      setup.extend(pre)
      wait = (tt.Wait.UNPACK0, tt.Wait.UNPACK1)[unit]
      return [*tx(tt.STALLWAIT(stall=S.CFG, wait=wait),
                  tt.CFGSHIFTMASK(keep_old=1, operation=3, mask_width=31, rotate=0, scratch=unit, word=base_word.word),
                  tt.NOP(), dst_mask=0), *word]
    if not step: return pre + word
    setup.extend(pre)
    return tx(tt.SETADCZW(counters=adc,mask=5)) + word if step == 4 else word

  def _emit_fill_bank(self, unit:int, dt:DType) -> list[TxItem]:
    up, f = cfg.UNPACK[unit], cfg.DTYPE_FMT[_fmt_name(dt)]
    return [tx_config(up.in_fmt(f.l1_fmt), up.out_fmt(f.src_fmt)),
            *tx(tt.UNPACR_NOP(unpacker=unit, set_dvalid=1, stall_own_bank=1, mode=1))]

  def _emit_movd2(self, x:View, unit:int, base:int) -> list[TxItem]:
    row, r, mov = self.dst_row(x), x.rows, (tt.MOVD2A, tt.MOVD2B)[unit]
    dm = self._dst_mask(x, granularity=4, write=False)
    return [self.dst_bank(x, MATH), tx_config(cfg.MATH.fp32_dst_acc(int(wide(x.dtype))), *cfg.addr_mod_sets(0)),
            *tx(tt.STALLWAIT(stall=S.MATH, wait=(tt.Wait.SRCA_VLD, tt.Wait.SRCB_VLD)[unit]), dst_mask=0),
            *tx(*(mov(src=base + 16 * t_i + j, rows=2, dst=row + 16 * t_i + j)
                  for t_i in range(x.faces) for j in range(0, r, 4)), dst_mask=dm)]

  def _emit_zero_dst(self, dst:View) -> list[TxItem]:
    p = self.prog
    b = p.bufs[dst.buf]
    row, tiles, w = self.dst_row(dst), dst.faces, wide(b.buf.dtype)
    dm = self._dst_mask(dst, granularity=16) | (ALL_PORTS << PORT_SHIFT)
    if row == 0 and tiles == tiles_per_half(b.buf.dtype) and b.buf not in p.seeded:
      return [tx_dyn(tt.ZEROACC(mode=2, fp32=int(w)), p.slot(b, MATH), dst_mask=dm)]
    return [self.dst_bank(dst, MATH), *tx(*(tt.ZEROACC(mode=1, fp32=int(w), where=row // 16 + t_i) for t_i in range(tiles)), dst_mask=dm)]

  def _emit_fpu(self, s:Mvmul|Elw) -> list[TxItem]:
    p, dst, phases = self.prog, s.dst, s.phases
    res, r, row = p.resolved[s], dst.rows, self.dst_row(dst)
    sets = ()
    if isinstance(s,Elw):
      check(r == 16 and dst.faces <= 4, f"ELW takes 1..4 whole 16x16 tiles, got {dst.shape}")
      op, bc = {"add":tt.ELWADD, "sub":tt.ELWSUB, "mul":tt.ELWMUL}[s.op], tt.Broadcast(s.bcast)
      sets = cfg.addr_mod_sets(1, srca_incr=8, srcb_incr=8 if bc in (tt.Broadcast.NONE,tt.Broadcast.COLUMN) else 0, dst_incr=8)
      def word(am,rel=0):
        return op(dst=row,addr_mod=am,release=rel,broadcast=bc,accumulate=int(s.acc and s.op != "mul"))
      halves, body = 2, [word(1)] * (2*dst.faces-1) + [word(6)]
    else:
      m,n,halves = res.nb,res.na,2 if r>8 else 1
      check(m <= 4 and n <= 4 and (r == 16 or r <= 8), f"MVMUL takes up to 4x4 faces of 16 or <=8 rows, not {dst.shape}")
      blocks = m*n*halves
      if blocks < 6 and (phases > 1 or prod(l.trips for l in p.path[s]) > 1):
        p._warn(f"mvmul({dst.render()}) uses {blocks} 8x16 Dst blocks (<6 stalls 5-cycle FPU Dst writeback; use >=3 full tiles)")
      def word(am,rel=0):
        if s.pool or r == 4 and not s.bcast: return (tt.GMPOOL if s.pool else tt.GAPOOL)(dst=row,mode=1,addr_mod=am,release=rel)
        return tt.MVMUL(dst=row,single_row=int(s.bcast),addr_mod=am,release=rel)
      # Increment the half, face, row or fidelity phase at each boundary.
      body = [word(4 if i%halves else 5 if i%(n*halves) else 3 if i<blocks else 6) for i in range(1,blocks+1)]

    dm = self._dst_mask(dst,granularity=effect(s).rows)
    if res.base: body = [tt.INCRWC(cr=2,srcb=8)] * 2 + body
    setup = tx_config(cfg.MATH.fp32_dst_acc(int(wide(dst.dtype))), *sets, *cfg.mvmul_addr_sets(max(phases,2),halves,res.fidelity_incr),
                      cfg.MATH.srca_unsigned(1), cfg.MATH.srcb_unsigned(1))
    if len(body)*phases <= tt.REPLAY_LEN+1: body, phases = body*phases, 1
    return [self.dst_bank(dst,MATH), setup, *self._tx_loop(phases-1,tx(*body,dst_mask=dm)), *tx(*body[:-1],word(2,s.release),dst_mask=dm)]

  def _emit_from_bank(self, s:Mov) -> list[TxItem]:
    res = self.prog.resolved[s]
    dst, nt, rows = s.dst, *res.shape[:2]
    tail = tx(tt.SETRWC(release=s.release), dst_mask=0) if s.release else []
    if dst == SRCA:
      moves = [tt.MOVB2A(srca=i, srcb=res.base+i, rows=2 if rows >= 4 else 0)
               for t in range(nt) for i in range(16*t, 16*t+rows, 4 if rows >= 4 else 1)]
      return [tx_config(*cfg.addr_mod_sets(0)), *tx(tt.STALLWAIT(stall=S.MATH, wait=tt.Wait.SRCA_VLD), *moves, dst_mask=0), *tail]
    n, r, row = dst.faces, dst.shape[-2], self.dst_row(dst)
    step = 8 if s.bcast & 2 or s.src == SRCA else 4 if r >= 4 and s.row % 4 == 0 and r % 4 == 0 else 1
    def move(t, i):
      src, dest = res.base + 16*(t%nt) + s.row + (0 if s.bcast & 2 else i), row + 16*t + i
      if s.src == SRCA: return tt.MOVA2D(src=src, rows=2, dst=dest)
      return tt.MOVB2D(src=src, mode=s.bcast | (4 if step == 4 else 0), dst=dest)
    return [self.dst_bank(dst, MATH), tx_config(cfg.MATH.fp32_dst_acc(int(wide(dst.dtype))), *cfg.addr_mod_sets(0)),
            *tx(*(move(t, i) for t in range(n) for i in range(0, r, step)), dst_mask=self._dst_mask(dst, granularity=effect(s).rows)), *tail]

  def _emit_dst_move(self, s:Mov) -> list[TxItem]:
    x, out, B, M, T = s.src, s.dst, tt.Broadcast, cfg.MATH, cfg.THREAD
    kind = B(s.bcast)
    w, dm = wide(out.dtype), self._dst_mask(out, x, granularity=effect(s).rows)
    (nx, rx), (n, r) = (x.faces, x.rows), (out.faces, out.rows)
    check(x.dtype is out.dtype, "a Dst move cannot convert data formats")
    if s.regroup:
      src,dest = (dst_rows(self.prog.bufs[v.buf],v) for v in (x,out))
      check(len(src) == len(dest), "Dst row move changes element count")
      # A temporary SrcB holds at most 64 rows. Match arbitrary row strides
      # in either direction, including writes through a sliced row handle.
      batches = [([(a,j,0) for j,a in enumerate(src[i:i+64])],[(b,j,0) for j,b in enumerate(dest[i:i+64])])
                 for i in range(0,len(src),64)]
    else:
      check(nx in (1,n) and nx <= 4 and s.row < rx, f"invalid Dst broadcast {kind.name} row={s.row} of {x.shape} -> {out.shape}")
      col = kind is B.COLUMN
      load = [(self.dst_row(x)+16*t+i,16*t+i,2 if col else 0) for t in range(nx) for i in (range(0,rx,4) if col else (s.row,))]
      store = [(self.dst_row(out)+16*t+i,16*(t%nx)+(i if col else s.row),int(kind) | (4*col))
               for t in range(n) for i in range(0,r,4 if col else 8)]
      batches = [(load,store)]
    def move(lo):
      words = []
      for load,store in batches:
        words += [self.dst_bank(x,MATH), *tx(*(tt.MOVD2B(lo16=lo,src=sr,rows=m,dst=d) for d,sr,m in load),dst_mask=dm),
                  self.dst_bank(out,MATH), *tx(*(tt.MOVB2D(lo16=lo,src=sr,mode=m,dst=d) for d,sr,m in store),dst_mask=dm)]
      return words
    pre = [tx_config(*cfg.addr_mod_sets(0)), *tx(tt.STALLWAIT(stall=S.MATH, wait=tt.Wait.SRCB_VLD), dst_mask=0)]
    post = tx(tt.SETRWC(release=2), dst_mask=0)
    if not w: return [tx_config(M.fp32_dst_acc(0)), *pre, *move(0), *post]
    def mode(on:int) -> TxItem:
      return tx_config(M.fp32_dst_acc(1 - on), M.int8_math_enabled(on), T.disable_implied_srca(on), M.zero_flag_disabled_src(on))
    return [*pre, mode(1), tx_config(M.srca_fmt(cfg.DataFormat.TF32)), *move(0),
            tx_config(M.srca_fmt(cfg.DataFormat.FLOAT16_B)), *move(1), *post, mode(0)]

  def _sfpu_runs(self, dst:View, span:int) -> tuple[list[int], list[int]]:
    n, r = dst.faces, dst.rows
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
    def repeat(k): return self._tx_loop(k, tx(*words, dst_mask=mask))
    gap = rows == 8 and n > 1 and step < 16
    if rows > 4 and lane is not None:
      face = [*tx(tt.SFPMOV(src=tt.LReg.LANE_X2, dest=lane), dst_mask=0),
              *self._tx_loop(rows//4, tx(*words, _step_lreg(lane, 1), *words, _step_lreg(lane, 63), dst_mask=mask))]
    elif gap: face = repeat(count//n)
    else: face = None
    if gap: face += tx(tt.INCRWC(dst=8), dst_mask=0)
    stream = repeat(count) if face is None else self._tx_loop(n,face)
    return [tx_config(*cfg.addr_mod_sets(7, dst_incr=step)), *stream, *drain, *tx(tt.SETRWC(mask=4), dst_mask=0)]

  def _emit_sfpu(self, s:Sfpu, slots=None, owner=None) -> list[TxItem]:
    owner = owner or s
    p = self.prog
    t, dst = s.thread, s.dst
    n, r = dst.faces, dst.rows
    runs, stores = self._sfpu_runs(dst, s.span)
    expr, args = bind_lane(s.expr, s.args)
    # A shared offset is free. For different rotations specialize just the
    # affected issue stream and put the selected halves in SFPLOAD/STORE.
    halves = {a:p.slot(p.bufs[a.buf], t) for a in (*args, dst) if isinstance(a, View)}
    mixed = len({v * half_rows(a.dtype) for a, v in halves.items()}) > 1
    if mixed:
      slots = slots or {}
      for v in halves.values():
        if not isinstance(v, Const) and v not in slots:
          return [TxWhen(v.eq(i), self._emit_sfpu(s, {**slots, v:i}, owner)) for i in range(2)]
    def row(a): return self.dst_row(a) + (slots.get(halves[a], 0) * half_rows(a.dtype) if mixed else 0)
    out_row = row(dst)
    used_lregs = lregs_of(expr)
    avoid = frozenset(p._pinned_lregs.get(t, set()) - used_lregs)

    # Fast path: standalone in-place *_fast unary op -> relocatable 100%-roofline SFPLOADMACRO
    if isinstance(expr, LUnary) and isinstance(expr.x, LParam) and expr.x.slot == 0 and len(args) == 1 and s.span == 1:
      if args[0] == dst and not used_lregs:
        if (mac := sfpu_macro_for(expr.op, dst, avoid, t)) is not None:
          return self._emit_sfpmacro(replace(mac,origin=s.origin),owner)
      elif expr.op in SFPU_MACRO_OPS and dst.dtype is dtypes.float32:
        p._warn(f"out-of-place {expr.op}({args[0].render()} -> {dst.render()}) misses 1-3c/32 SFPLOADMACRO (run in-place for roofline)")

    views = [a for a in args if isinstance(a,View)]
    if s.span == 1:
      for a in views:
        check(n == 1 or a.faces in (1,n), "incompatible SFPU face counts")
        check(a.rows >= r, "incompatible SFPU row counts")
    dm = self._dst_mask(dst,*views,granularity=4)
    def fail(err):
      names = ", ".join(a.buf.diagnostic if isinstance(a,View) else a.render() for a in args)
      loc = s.origin or dst.buf.origin
      issue = str(err).split(". Nothing")[0]
      raise CompileError(f"TT: {loc}  {source_line(loc)}: {issue} (inputs: {names})") from err
    try: expr,fmts,regs,avoid = prepare_lane(expr,args,p._pinned_lregs.get(t,set()))
    except SFPUError as err: fail(err)
    load_items = [it for i,rg in regs.items() for it in _load_lreg(rg,args[i])]
    again = {i for i,a in enumerate(args) if n > 1 and len(runs)>1 and isinstance(a,View) and a.faces == 1}
    can_ilv = len(runs)>1 and (len(runs)//n)%2 == 0 and not again and s.span == 1
    def comp(tile:int=0) -> Compiled:
      addrs = [-1 if i in regs else (row(a) - 16 * tile * (i in again)) & 1023 for i, a in enumerate(args)]
      try: return compile_sfpu(expr, addrs, fmts, [out_row + d for d in stores], SFPU_FMT[dst.dtype],
                               avoid=avoid, prefer_interleave=can_ilv)
      except SFPUError as e: fail(e)

    sf = comp(0)
    for i,off in sf.loads:
      a = args[i]
      limit, rows = 16 * a.faces, max(4,a.rows)
      inplace, written = a.buf is dst.buf and len(runs) > 1, set()
      for start in runs:
        addr = off + (start % 16 if i in again else start)
        check(0 <= addr < limit and addr % 16 < rows, f"SFPU load escapes {a.render()} at Dst offset {addr}")
        if inplace:
          check(a.dtype is dst.dtype and row(a)+addr not in written, "in-place SFPU would overwrite a later load")
          written.update(out_row+start+d for d in stores)
    setup, body, ln = sf.setup, sf.body, sf.lane
    ilv = None
    if again:
      per = len(runs) // n
      bodies = [body, *(comp(i).body for i in range(1,n))]
      if ln is not None or per == 1:
        stream = []
        for i,ws in enumerate(bodies):
          face = [w.replace(addr=(w.addr+16*i)&1023) if isinstance(w,tt.SfpuMem) else w for w in ws]
          stream.extend(self._sfpu_repeat(face,runs[:per],1,r,dm,ln))
      else:
        stream = [tx_config(*cfg.addr_mod_sets(7, dst_incr=runs[1]))]
        for b_ in bodies:
          b_[-1] = cast(tt.SfpuMem, b_[-1]).replace(addr_mod=7)
          stream += self._tx_loop(per, tx(*b_, dst_mask=dm))
          if per * runs[1] < 16: stream += tx(tt.INCRWC(dst=16 - per * runs[1]), dst_mask=0)
        stream += tx(tt.SETRWC(mask=4), dst_mask=0)
    else:
      ilv = interleave2(sf, avoid=avoid | used_lregs, d_addr=runs[1]) if can_ilv else None
      stream = self._sfpu_repeat(body, runs, n, r, dm, ln, ilv)
    active = set().union(*(_word_lregs(w) for w in (ilv or body)))
    prev = p.sfpu_stats.get(owner,(0,False,False))
    p.sfpu_stats[owner] = (max(prev[0],len(active)),prev[1] or bool(ilv),False)
    bank = tx_config(cfg.THREAD.dst_offset(0)) if mixed else self.dst_bank(dst,t)
    return [bank,*load_items,*self._setup(setup,body,sf.resident),*stream]

  @staticmethod
  def _setup(setup,body,keeps=frozenset()):
    if not setup: return []
    if any(w.op is tt.TensixOp.SFPLUTFP32 for w in (*setup,*body)): keeps |= {0,1,2,4,5,6}
    return [TxSfpuSetup(tuple(setup),keeps)]

  def _emit_dst_reduce(self, s:Sfpu) -> list[TxItem]:
    src, = s.read_views
    shape, rows = src.shape[:-2], src.rows
    row, col = src.ndim-2 in s.axis, src.ndim-1 in s.axis
    v = LParam(0, src.dtype, "x")
    signed_max = s.reduce == "max" and src.dtype is dtypes.i32
    def combine(a, b): return a + b if s.reduce == "add" else maximum(a,b)
    def fold(dst, tiles):
      inputs = (lreg_at(v,t,r,bool(h)) for t in tiles for r in range(0,rows if row else 1,4) for h in range(1+col))
      if signed_max: inputs = (order_key(x).bitcast(dtypes.f32) for x in inputs)
      y = functools.reduce(combine, inputs)
      if row: y = fold_rows(y,s.reduce,min(4,rows))
      if col: y = fold_cols(y,s.reduce)
      if signed_max: y = order_key(y.bitcast(dtypes.i32))
      span = 2 if col else 1
      return self._emit_sfpu(Sfpu(dst,y,(src,),s.thread,span,origin=s.origin),owner=s)

    # Untouched tile axes use the hardware repeat. When only some tile
    # axes are folded, each output selects a different set of source faces.
    if not any(i in s.axis and n > 1 for i,n in enumerate(shape)): return fold(s.dst,(0,))
    groups = {}
    for t,index in enumerate(itertools.product(*map(range,shape))):
      key = tuple(x for i,x in enumerate(index) if i not in s.axis)
      groups.setdefault(key,[]).append(t)
    dst = s.dst.reshape(-1,*s.dst.shape[-2:])
    return [word for i,tiles in enumerate(groups.values()) for word in fold(dst[i],tiles)]

  def _emit_sfpmacro(self, s:SfpMacro, owner=None) -> list[TxItem]:
    dst, t, dm = s.dst, s.thread, self._dst_mask(s.dst, *s.args, granularity=4)
    n, r = dst.faces, dst.rows
    runs, offsets = self._sfpu_runs(dst, s.span)
    setup, body, drain = _macro(s, self.dst_row(dst), offsets)
    self.prog.sfpu_stats[owner or s] = (len(set().union(*map(_word_lregs,body))),False,bool(s.seqs))
    dr = [TxSfpuDrain(drain)] if drain else []
    stream = self._sfpu_repeat(body, runs, n, r, dm, drain=dr)
    return [self.dst_bank(dst,t), *self._setup(setup,body), *stream]

  def _emit_pack(self, s:Pack) -> list[TxItem]:
    p = self.prog
    val, out = s.src, s.dst
    b, d, dm = p.bufs[out.buf], p.bufs[val.buf], self._dst_mask(val, write=False)
    pk, pc, A = cfg.PACK, cfg.PACK.ctx[0], tt.Adc.PACK
    n, r, w, src_dt, to_dt = val.faces, val.rows, wide(val.dtype), val.dtype, out.dtype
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
    res = p.resolved[s]
    in_fmt, out_fmt = cfg.DataFormat[res.in_fmt], cfg.DataFormat[res.out_fmt]
    ds = 4 if in_fmt in (cfg.DataFormat.FLOAT32, cfg.DataFormat.INT32) else 1 if in_fmt == cfg.DataFormat.INT8 else 2
    row, rel, flat = self.dst_row(val), p.l1_rel(out, PACK), _inner_runs(out)
    check(out.is_contiguous() or s.untileize and len(flat) == 2 and flat[0] == (n*16, 1), f"invalid pack strides: {out.render()}")
    pitch = flat[1][1] * to_dt.itemsize if (s.untileize and len(flat) == 2) else 0
    if s.untileize:
      check(out.shape == (r, n, 1, 16) and pitch < (1 << 16) and pitch * r < (1 << 18), f"invalid untileize pack shape {out.shape}")
    once = 1 if pitch else r
    check(cfg.pack_write_bytes(n * once * 16, _fmt_name(src_dt), _fmt_name(to_dt), accumulates=acc_on) * (r // once) <= size,
          "packer would write past slot")
    w_slot = _exact_div(rel, size)
    # W is 8 bits, its stride is 16 bits, and the last byte offset is 18 bits.
    near = (w_slot is not None and 0 <= w_slot.vmin <= w_slot.vmax < 256
            and size < 1 << 16 and (w_slot.vmax + 1) * size <= 1 << 18)
    slot_sym: Sym = w_slot if near and w_slot is not None else Const(0)
    dest_dyn: list[TxItem] = []
    if b.is_param and near: dest_dyn = [tx_config_dyn(pc.l1_dest_addr, (p.l1_base(b) >> 4) - 1)]
    elif not near:
      at16 = _exact_div(rel if b.is_param else rel + (b.at - 16), 16)
      check(at16 is not None, "pack requires 16-byte aligned L1 destination")
      if not b.is_param and b.size > (1 << 18):
        p._warn(f"pack({out.render()}) L1 ring {b.size // 1024} KiB > 256 KiB falls off fast SETADC into dynamic WRCFG")
      dest_dyn = [tx_config_dyn(pc.l1_dest_addr, ((p.l1_base(b) >> 4) + at16 - 1) if b.is_param else at16)]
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
    filled = r >= 4 or s not in p.short_unpacks
    strided = filled and (row % 64 == 0 or (s.untileize and row // 16 % 4 + n <= 4)) and (s.untileize or (r == 1 and n <= 4))
    if r == 1 and n <= 4 and filled and not strided:
      p._warn(f"pack({val.render()}) at Dst slot {row // 16} (not 4-tile aligned) misses 1-insn strided PACR")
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
    cfgs += [pc.in_fmt(in_fmt), pc.out_fmt(out_fmt), pk.lf8_e4m3(int(to_dt is dtypes.fp8e4m3)), pk.round_10b(0),
            pk.read_unsigned(int(to_dt is dtypes.u8)), pc.exp_section_size(n if bfp else 0), pc.disable_pack_zero_flags(int(acc_on)),
            pk.read_32b(int(w)), pk.y_stride(16 * ds),
            pk.z_stride(256 * ds * (n if (strided and not s.untileize) else 4 if (strided and n > 4) else 1)),
            pk.w_stride(1024 * ds), cfg.MATH.relu_mode(mode), cfg.MATH.relu_threshold(threshold), pk.l1_z_stride(pitch),
            *([pk.l1_w_stride(size), *([] if b.is_param else [pc.l1_dest_addr(b.at // 16 - 1)])] if near else []),
            cfg.PACK_ADDR_MOD[0].ysrc_incr(1 if strided else 4), cfg.PACK_ADDR_MOD[0].ydst_incr(4)]
    half = p.slot(d, PACK) * (half_rows(src_dt) // 64) + (row // 64)
    def step_cfg(i:int, **kw:int) -> list[cfg.Set]:
      return [getattr(cfg.PACK_ADDR_MOD[i], fn)(kw.get(fn, 0)) for fn in ("ysrc_incr", "ysrc_clear", "zsrc_incr", "zsrc_clear", "zdst_incr")]
    gaps = r < 16 and not strided and not s.untileize and n > 1
    if gaps: cfgs += step_cfg(2, ysrc_clear=1, zsrc_incr=1)
    out_ = [tx_config(*cfgs), *dest_dyn, tx_config_dyn(pc.l1_acc,s.l1_acc),
            *tx(tt.SETADCXX(counters=A, x_end=15), tt.SETADCXY(counters=A, mask=11), tt.SETADCZW(counters=A, mask=5, ch0_z=row // 16 % 4), dst_mask=0),
            tx_dyn(tt.SETADC(counters=A, channel=0, dim=3), half, dst_mask=0),
            tx_dyn(tt.SETADC(counters=A, channel=1, dim=3), slot_sym, dst_mask=0)]
    if s.untileize:
      out_.append(tx_config(*step_cfg(3, zsrc_incr=1), *step_cfg(2, ysrc_incr=int(strided), zsrc_clear=int(strided and n > 4), zdst_incr=int(pitch > 0))))
      if not strided:
        return [*out_, *(it for y in range(r) for it in (
          *([tx_config(pk.row_set_select(2))] if split and y == rows else []),
          *(tx(tt.SETADC(counters=A, channel=0, dim=1, value=y), tt.SETADC(counters=A, channel=0, dim=2, value=row // 16 % 4), dst_mask=0) if y else []),
          *self._tx_loop(n - 1, tx(tt.PACR(rows=1, addr_mod=3), dst_mask=dm)),
          *tx(tt.PACR(rows=1, addr_mod=2, last=int(pitch > 0 or y == r - 1)), dst_mask=dm)))]
      line, few = [tt.PACR(strided=1, addr_mod=3, rows=15)] * ((n - 1) // 4), (1 << ((n - 1) % 4 + 1)) - 1
      def lines(k): return self._tx_loop(k, tx(*line, tt.PACR(strided=1, addr_mod=2, rows=few, last=int(pitch > 0)), dst_mask=dm))
      if split: out_ += [*lines(rows), tx_config(pk.row_set_select(2))]
      return [*out_, *lines(r - 1 - (rows if split else 0)), *tx(*line, tt.PACR(strided=1, addr_mod=1, rows=few, last=1), dst_mask=dm)]
    if strided: return [*out_, *tx(tt.PACR(strided=1, addr_mod=1, last=1, rows=(1 << n) - 1), dst_mask=dm)]
    if r == 16: return [*out_, *self._tx_loop(4 * n - 1, tx(tt.PACR(rows=15), dst_mask=dm)), *tx(tt.PACR(rows=15, addr_mod=1, last=1), dst_mask=dm)]
    tile_w, few = [tt.PACR(rows=15)] * (r // 4 - 1), (1 << min(r, 4)) - 1
    return [*out_, *(self._tx_loop(n - 1, tx(*tile_w, tt.PACR(rows=few, addr_mod=2), dst_mask=dm)) if gaps else []),
            *tx(*tile_w, tt.PACR(rows=few, addr_mod=1, last=1), dst_mask=dm)]

  def _emit_trisc_stmt(self, s:Stmt, t:int, loop:Scope, setup:list[TxItem]) -> list[TxItem]:
    p = self.prog
    if isinstance(s, Barrier):
      target, line = p.epoch(p.path[s], t)+1, p.sent[s]
      return [TxSettle(), TxStoreCtr(line+32+4*t, target), TxWaitCtr(line, target)]
    if isinstance(s,Unpack): return self._emit_unpack(s,loop,setup)
    if isinstance(s, Transpose): return tx(tt.TRNSPSRCB(), dst_mask=0)
    if isinstance(s, Release):
      # The loop may have skipped every read. CLEARDVALID by itself doesn't wait for UNPACK.
      return tx(tt.STALLWAIT(stall=S.MATH, wait=s.release * tt.Wait.SRCA_VLD), tt.CLEARDVALID(release=s.release), dst_mask=0)
    if isinstance(s, Mov):
      if isinstance(s.src, int): return self._emit_fill_bank(0, p.resolved[s].dtype) if t == UNPACK else self._emit_from_bank(s)
      unit = int(s.dst == SRCB or isinstance(s.dst,View))
      if t == UNPACK: return self._emit_fill_bank(unit, s.src.dtype)
      return self._emit_dst_move(s) if isinstance(s.dst,View) else self._emit_movd2(s.src, unit, p.resolved[s].base)
    if isinstance(s,(Mvmul,Elw)): return self._emit_fpu(s)
    if isinstance(s, ZeroDst): return self._emit_zero_dst(s.dst)
    if isinstance(s, Sfpu): return self._emit_dst_reduce(s) if s.reduce else self._emit_sfpu(s)
    if isinstance(s, SfpMacro): return self._emit_sfpmacro(s)
    if isinstance(s, Pack): return self._emit_pack(s)
    raise CompileError(f"unsupported TRISC statement {type(s).__name__} on {NAMES[t]}")

  def _tx_wait(self, event:Signal) -> list[TxItem]:
    if isinstance(event,Semaphore):
      stall = S.MATH | S.SFPU | S.PACK | S.UNPACK | S.SYNC | S.CFG
      return tx(tt.SEMWAIT(stall=stall, sems=1 << event.slot, cond=tt.SemWait.STALL_ON_ZERO),
                tt.SEMGET(sems=1 << event.slot), dst_mask=0)
    return [TxWaitCtr(event.addr,event.target)]

  def _tx_post(self, events:tuple[Signal,...]) -> list[TxItem]:
    out: list[TxItem] = tx(*(tt.SEMPOST(sems=1 << e.slot) for e in events if isinstance(e,Semaphore)))
    if stores := [TxStoreCtr(e.addr,e.target) for e in events if isinstance(e,Counter)]:
      out.extend([TxSettle(), *stores])
    return out

  def _build_trisc(self, t:int) -> list[TxItem]:
    p, st = self.prog, self.prog.streams[t]
    def walk(l:Scope, steps) -> tuple[list[TxItem], list[TxItem]]:
      pre, out = list[TxItem](), list[TxItem]()
      for k in steps:
        x = k.op
        for e in k.waits: out.extend(self._tx_wait(e))
        if isinstance(x, Scope):
          setup, body = walk(x, k.body)
          out.extend(setup)
          out.append(TxLoop(x.var,x.n,body) if x.is_loop else TxWhen(x.cond,body))
          if x in p.counts:
            count = p.counts[x][t]
            (out if x.is_loop else body).append(TxStoreCtr(count.ref, count+sym(x.n)))
        else:
          # Shared LRegs and macro configuration may change at every handoff.
          # Keep setup inside the wait/post pair and disable per-thread reuse.
          for item in self._emit_trisc_stmt(x,t,l,pre):
            if p.shared_sfpu and isinstance(item, TxSfpuSetup): out.extend(tx(*item.words, dst_mask=0))
            else: out.append(item)
        out.extend(self._tx_post(k.posts))
      return pre, out
    pre, out = walk(p.lowered, st.body)
    start = [TxWhen(cond, tx(tt.SEMINIT(max=15, init=n, sems=1 << i), dst_mask=0)) for i, n, cond in st.sem_inits]
    work = [*start, *pre, *out]
    if not isinstance(p.cores_sym, Const) and work:
      cid = Var("core_id", 0, max(0, p.cores - 1), "special")
      work = [TxWhen(cid < p.cores_sym, work)]
    return work

  def _var_resolver(self, t:int) -> Callable[[RV32Builder, Var], Any]:
    p = self.prog
    def resolve(b:RV32Builder, v:Var):
      if v.kind == "count": return b.ld(ZERO, int(v.ref))
      if v.kind == "scalar": return b.ld(b.eval_sym(p.l1_addr(v.ref, t)), 0)
      if v.kind == "addr": return b.eval_sym(p.l1_addr(v.ref, t))
      raise KeyError(f"unbound Var {v} on {NAMES[t]}")
    return resolve

  def _reads_more(self) -> bool:
    p, moved = self.prog, [0,0]
    for x,path in p.path.items():
      if not isinstance(x,Copy) or not x.dma: continue
      size = prod(l.trips for l in path) * int(x.local.nbytes) * p.bufs[x.local.buf].core_mask.bit_count()
      if isinstance(x.route,Group): moved[x.route.noc] += size // max(1,x.route.n.vmax)
      elif x.src.buf.dram: moved[0] += size
      else: moved[1] += 2*size
    return moved[0] > moved[1]

  def _assemble(self):
    p = self.prog
    self._lid = itertools.count(1 << 20)
    special = {"core_id": cfg.CORE_ID, "core_x": cfg.CORE_X, "core_y": cfg.CORE_Y}
    img = Image()
    img.active = p.cores
    img.flags = PROG_READ_PORTS if self._reads_more() else 0
    if p.exchange_bytes:
      img.flags |= PROG_EXCHANGE
      img.exchange = (p.exchange_bytes, p.rounds)
    img.bss = (KERNEL_CTRL, KERNEL_CTRL + p.ctrl)
    entries, asms = [], {}
    for t in (BRISC, NCRISC, UNPACK, MATH, PACK):
      b = RV32Builder(special=special, kernargs=p.kernargs, var_resolver=self._var_resolver(t))
      if t < BRISC:
        stream = self._build_trisc(t)
        if stream: lower_trisc(stream, t, b, name=p.name, warnings=p.warnings)
      else: emit_noc(p, t, b)
      code, alloc = assemble_rv32(b.insts, base=img.location, gp_base=img.gp_base(),
                                  tp_base=cfg.INSTRN_BUF, put_rodata=img.put_rodata)
      entries.append(img.put(code))
      asms[t] = alloc
    return img.binary(tuple(entries)), asms

  def compile(self) -> tuple[Program, dict[int, list[RInst]]]:
    p = self.prog
    binary, asms = self._assemble()
    self._warn_unrolled(p.lowered.body)
    if p.warnings and not getenv("TT_QUIET", 0):
      for w in p.warnings: _warn_once(w)
    scratch = tuple(max((pb.at+pb.size for pb in p.bufs.values() if pb.l1 and not pb.is_param and pb.core_mask >> c & 1),
                        default=DATA_BASE) for c in range(p.cores))
    prog = Program(binary, p.name, scratch)
    if VIZ:
      from tinybh.viz import record_kernel
      record_kernel(prog, p, asms)
    return prog, asms

def emit_program(prog:StreamProgram) -> tuple[Program, dict[int, list[RInst]]]:
  return ProgramEmitter(prog).compile()

def assemble_tile_kernel(k:Kernel, *, l1_limit:int|tuple[int,...]=L1_END) -> tuple[Program, dict[int, list[RInst]]]:
  return emit_program(lower_kernel(k, l1_limit=l1_limit))

def compile_tile_kernel(k:Kernel, *, l1_limit:int|tuple[int,...]=L1_END) -> Program:
  return assemble_tile_kernel(k, l1_limit=l1_limit)[0]
