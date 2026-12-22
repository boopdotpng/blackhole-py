# flake8: noqa: E702
from __future__ import annotations
import itertools, struct
from bisect import bisect_left, bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from tinybh.dtype import AddrSpace, DType, dtypes
from tinybh.helpers import get_single_element, round_up
from tinybh.ir import FastEnum, Ops, auto
from tinybh.ir.match import line_rewrite
from tinybh.ir.ops import AxisType, PatternMatcher, UOp, UPat, graph_rewrite

# ---- Virtual / physical register helpers ----

def vreg(slot:int, dtype:DType, choices:tuple[UOp, ...]) -> UOp:
  return UOp(Ops.STACK, src=choices).after(UOp.param(slot, dtype, addrspace=AddrSpace.REG))

def regs(u:UOp, ren=None) -> tuple[UOp, ...]:
  if u.op is Ops.BUFFER and u.addrspace is AddrSpace.REG: return (r,) if (r:=ren.regbuf_reg(u)) is not None else ()
  if u.op is not Ops.CALL: return ()
  src = u.body.src[0]
  ret = src.src if src.op is Ops.AFTER and src.src[1].op is not Ops.PARAM else (src,)
  return tuple(r.src[0] if r.op is Ops.CAST else r for r in ret)

def vdef(u:UOp, ren=None) -> UOp|None:
  if u.op in {Ops.AFTER, Ops.BITCAST, Ops.CAST}: return vdef(u.src[0], ren)
  if not (operands:=regs(u, ren)): return None
  return operands[0].src[1] if operands[0].op is Ops.AFTER else operands[0] if operands[0].addrspace is AddrSpace.REG else None

def rdef(u:UOp, ren=None) -> UOp|None:
  return p if (p:=vdef(u, ren)) in _PHYS else None

def register_choices(u:UOp, ren) -> dict[UOp, tuple[UOp, ...]]:
  return {p.src[1] if p.op is Ops.AFTER else p:(p.src[0].src if p.op is Ops.AFTER else (p,))
          for p in regs(u, ren) if p.op is Ops.AFTER or p in _PHYS}

# ---- RV32IM bit encoders (pure ints, usable standalone e.g. boot jumps in ops_tt.py) ----

def _r(op:int, f3:int, f7:int, rd:int=0, rs1:int=0, rs2:int=0) -> int:
  return op | (rd << 7) | (f3 << 12) | (rs1 << 15) | (rs2 << 20) | (f7 << 25)
def _i(op:int, f3:int, rd:int=0, rs1:int=0, imm:int=0) -> int:
  return op | (rd << 7) | (f3 << 12) | (rs1 << 15) | ((imm & 0xFFF) << 20)
def _s(f3:int, rs1:int=0, rs2:int=0, imm:int=0) -> int:
  return 0x23 | ((imm & 0x1F) << 7) | (f3 << 12) | (rs1 << 15) | (rs2 << 20) | (((imm >> 5) & 0x7F) << 25)
def _b(f3:int, rs1:int=0, rs2:int=0, imm:int=0) -> int:
  return 0x63 | (((imm >> 11) & 1) << 7) | (((imm >> 1) & 0xF) << 8) | (f3 << 12) | (rs1 << 15) | (rs2 << 20) | \
         (((imm >> 5) & 0x3F) << 25) | (((imm >> 12) & 1) << 31)
def _u(op:int, rd:int=0, imm:int=0) -> int: return op | (rd << 7) | ((imm & 0xFFFFF) << 12)
def jal(rd:int=0, imm:int=0) -> int:
  return 0x6F | (rd << 7) | (((imm >> 12) & 0xFF) << 12) | (((imm >> 11) & 1) << 20) | (((imm >> 1) & 0x3FF) << 21) | (((imm >> 20) & 1) << 31)
def jalr(rd:int=0, rs1:int=0, imm:int=0) -> int: return _i(0x67, 0, rd, rs1, imm)
def lui(rd:int=0, imm:int=0) -> int: return _u(0x37, rd, imm)
def auipc(rd:int=0, imm:int=0) -> int: return _u(0x17, rd, imm)
def fence(imm:int=0xFF) -> int: return _i(0x0F, 0, 0, 0, imm)

# ---- Registers (ILP32 ABI; CALL_SAFE = t1..t6, s1..s11 survive firmware calls) ----

_NAMES = ("zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1",
          *(f"a{i}" for i in range(8)), *(f"s{i}" for i in range(2, 12)), *(f"t{i}" for i in range(3, 7)))
GPR = tuple(UOp.placeholder((1,), dtypes.uint32, i, AddrSpace.REG, name=n) for i, n in enumerate(_NAMES))
ZERO, RA, SP, GP, TP, T0, T1, T2, S0, S1 = GPR[:10]
A0, A1, A2, A3, A4, A5, A6, A7 = GPR[10:18]
S2, S3, S4, S5, S6, S7, S8, S9, S10, S11 = GPR[18:28]
T3, T4, T5, T6 = GPR[28:32]
SAVED = (S1, S2, S3, S4, S5, S6, S7, S8, S9, S10, S11)
CALL_SAFE = (T1, T2, T3, T4, T5, T6, *SAVED)
ARGS = (A0, A1, A2, A3, A4, A5, A6, A7)
ALLOC_GPR = (T1, T2, T3, T4, T5, T6, *ARGS, *SAVED)
_PHYS = frozenset(GPR)
_RA, _SP, _GP, _TP, _T0, _S0 = (r.arg.slot for r in (RA, SP, GP, TP, T0, S0))

class RVOps(FastEnum):
  def __reduce_ex__(self, protocol): return getattr, (type(self), self.name)
  LABEL = auto(); LI = auto(); MOV = auto()
  ADD = auto(); ADDI = auto(); SUB = auto(); MUL = auto(); MULHU = auto(); DIV = auto(); DIVU = auto(); REM = auto(); REMU = auto()
  AND = auto(); ANDI = auto(); OR = auto(); ORI = auto(); XOR = auto(); XORI = auto()
  SLL = auto(); SLLI = auto(); SRL = auto(); SRLI = auto(); SRA = auto(); SRAI = auto()
  SLT = auto(); SLTI = auto(); SLTU = auto(); SLTIU = auto()
  LB = auto(); LBU = auto(); LH = auto(); LHU = auto(); LW = auto(); SB = auto(); SH = auto(); SW = auto()
  BEQ = auto(); BNE = auto(); BLT = auto(); BGE = auto(); BLTU = auto(); BGEU = auto(); J = auto()
  CALL = auto(); RET = auto(); FENCE = auto(); PUSH_WORD = auto()

@dataclass(frozen=True)
class InlineWords: words: tuple[int, ...]  # opaque pre-encoded 32-bit words (zero GPRs)
@dataclass(frozen=True)
class Rodata: data: bytes                  # placed via put_rodata, loaded via auipc+addi

_R_TBL = {RVOps.ADD:(0,0), RVOps.SUB:(0,0x20), RVOps.SLL:(1,0), RVOps.SLT:(2,0), RVOps.SLTU:(3,0), RVOps.XOR:(4,0),
          RVOps.SRL:(5,0), RVOps.SRA:(5,0x20), RVOps.OR:(6,0), RVOps.AND:(7,0), RVOps.MUL:(0,1), RVOps.MULHU:(3,1),
          RVOps.DIV:(4,1), RVOps.DIVU:(5,1), RVOps.REM:(6,1), RVOps.REMU:(7,1)}
_I_TBL = {RVOps.ADDI:0, RVOps.SLTI:2, RVOps.SLTIU:3, RVOps.XORI:4, RVOps.ORI:6, RVOps.ANDI:7}
_SH_TBL = {RVOps.SLLI:(1,0), RVOps.SRLI:(5,0), RVOps.SRAI:(5,0x20)}
_LD_TBL = {RVOps.LB:0, RVOps.LH:1, RVOps.LW:2, RVOps.LBU:4, RVOps.LHU:5}
_ST_TBL = {RVOps.SB:0, RVOps.SH:1, RVOps.SW:2}
_BR_TBL = {RVOps.BEQ:0, RVOps.BNE:1, RVOps.BLT:4, RVOps.BGE:5, RVOps.BLTU:6, RVOps.BGEU:7}
_IMM_OPS = {RVOps.LI, RVOps.CALL, *_I_TBL, *_SH_TBL, *_LD_TBL, *_ST_TBL}

def _s32(v:int) -> int: return (v & 0xFFFFFFFF) - (0x100000000 if (v & 0x80000000) else 0)
def _fits12(v:int) -> bool: return -2048 <= _s32(v) <= 2047
def _split_addr(v:int) -> tuple[int, int]:
  v &= 0xFFFFFFFF
  hi = ((v + 0x800) >> 12) & 0xFFFFF
  return hi, _s32(v - (hi << 12))
def _abs_call(tgt:int) -> bool: return 0 <= tgt < 0x800
def _cc(v:int) -> UOp: return UOp.cconst(_s32(v), dtypes.int32)
def _dt(x:UOp) -> DType: return dtypes.int32 if x.dtype in dtypes.weaks else x.dtype
def _unwrap(u:UOp) -> UOp:
  while u.op in (Ops.AFTER, Ops.CAST, Ops.BITCAST): u = u.src[0]
  return u
def _is_imm(u:UOp) -> bool: return _unwrap(u).op is Ops.CONST
def _imm_val(u:UOp) -> int: return int(_unwrap(u).arg)
def _label(x:UOp) -> UOp: return UOp.ins(RVOps.LABEL, (x,), dtypes.void)
def _code(u:UOp): return u.body.arg.code if u.op is Ops.CALL and u.body.op is Ops.NATIVE else None
def is_gate(r:UOp) -> bool: return r.op is Ops.RANGE and r.axis_type is AxisType.IF
def _li_words(rd:int, val:int) -> list[int]:
  s = _s32(val)
  if _fits12(s): return [_i(0x13, 0, rd, 0, s)]
  hi, lo = _split_addr(val)
  return [lui(rd, hi)] + ([_i(0x13, 0, rd, rd, lo)] if lo else [])

# ---- Public constructors for callers (isel.py) ----

def inline_words(words:tuple[int, ...]|list[int]) -> UOp: return UOp.ins(InlineWords(tuple(words)), (), dtypes.void)
def push_word(v:UOp) -> UOp: return UOp.ins(RVOps.PUSH_WORD, (v,), dtypes.void)
def rodata(data:bytes) -> UOp: return UOp.ins(Rodata(data), (), dtypes.uint32)
def fw_call(pc:int, *args:UOp|int) -> UOp:
  return UOp.ins(RVOps.CALL, tuple(_cc(a) if isinstance(a, int) else a for a in (*args, pc)), dtypes.void)
def mem_ld(base:UOp|int, off:int=0, op:RVOps=RVOps.LW, dt:DType=dtypes.uint32) -> UOp:
  return UOp.ins(op, (ZERO if isinstance(base, int) else base, _cc((base if isinstance(base, int) else 0) + off)), dt)
def mem_st(base:UOp|int, val:UOp|int, off:int=0, op:RVOps=RVOps.SW) -> UOp:
  return UOp.ins(op, (ZERO if isinstance(base, int) else base, _cc(val) if isinstance(val, int) else val,
                      _cc((base if isinstance(base, int) else 0) + off)), dtypes.void)
FENCE = UOp.ins(RVOps.FENCE, (), dtypes.void)

# ---- Scalar instruction selection (RV32IM) ----

_INTS, _SINTS = dtypes.ints + (dtypes.bool, dtypes.weakint), dtypes.sints + (dtypes.weakint,)
_ALU = [
  (Ops.ADD, _INTS, RVOps.ADD, RVOps.ADDI, False), (Ops.SUB, _INTS, RVOps.SUB, None, False),
  (Ops.MUL, _INTS, RVOps.MUL, None, False),
  (Ops.TRUNCDIV, _SINTS, RVOps.DIV, None, False), (Ops.TRUNCDIV, dtypes.uints, RVOps.DIVU, None, False),
  (Ops.DIV, _SINTS, RVOps.DIV, None, False), (Ops.DIV, dtypes.uints, RVOps.DIVU, None, False),
  (Ops.TRUNCMOD, _SINTS, RVOps.REM, None, False), (Ops.TRUNCMOD, dtypes.uints, RVOps.REMU, None, False),
  (Ops.MOD, _SINTS, RVOps.REM, None, False), (Ops.MOD, dtypes.uints, RVOps.REMU, None, False),
  (Ops.AND, _INTS, RVOps.AND, RVOps.ANDI, False), (Ops.OR, _INTS, RVOps.OR, RVOps.ORI, False),
  (Ops.XOR, _INTS, RVOps.XOR, RVOps.XORI, False), (Ops.SHL, _INTS, RVOps.SLL, RVOps.SLLI, True),
  (Ops.SHR, _SINTS, RVOps.SRA, RVOps.SRAI, True), (Ops.SHR, dtypes.uints + (dtypes.bool,), RVOps.SRL, RVOps.SRLI, True),
]
def _mov_imm(u:UOp) -> UOp:
  if not _is_imm(u): return u
  return ZERO if (v := _imm_val(u)) == 0 else UOp.ins(RVOps.LI, (_cc(v),), _dt(u))
def _bin_imm(a:UOp, b:UOp, rop:RVOps, iop:RVOps, sh:bool=False) -> UOp:
  v = _imm_val(b)
  if sh: return UOp.ins(iop, (a, _cc(v & 31)), _dt(a))
  return UOp.ins(iop, (a, _cc(v)), _dt(a)) if _fits12(v) else UOp.ins(rop, (a, _mov_imm(b)), _dt(a))
def _eq_diff(a:UOp, b:UOp) -> UOp:
  if _is_imm(b): return a if _imm_val(b) == 0 else _bin_imm(a, b, RVOps.XOR, RVOps.XORI)
  return UOp.ins(RVOps.XOR, (a, b), dtypes.uint32)
def _load_consts(x:UOp) -> UOp|None:
  op = _code(x)
  if op is None or isinstance(op, (InlineWords, Rodata)): return None
  src = x.src_without_body
  keep = {len(src) - 1} if op in _IMM_OPS else set()
  nsrc = tuple(s if i in keep else _mov_imm(s) for i, s in enumerate(src))
  return None if nsrc == src else x.replace(src=(x.body, *nsrc))

_ISEL = PatternMatcher([
  (UPat(Ops.SPECIAL, name="x"), lambda ctx, x: UOp.ins(RVOps.LW, (ZERO, _cc(ctx["special"][x.arg])), _dt(x)) if x.arg in ctx["special"] else None),
  (UPat(Ops.PARAM, name="p"), lambda ctx, p: UOp.ins(RVOps.LW, (S0, _cc(ctx["kernargs"][p.arg.slot])), _dt(p))
   if p.addrspace is AddrSpace.ALU and p.arg.slot in ctx["kernargs"] else
   UOp.ins(RVOps.ADDI, (S0, _cc(ctx["kernargs"][p.arg.slot])), dtypes.uint32)
   if p.addrspace is AddrSpace.GLOBAL and p.arg.slot in ctx["kernargs"] else None),
  (UPat(Ops.BITCAST, src=(UPat.var("a"),), name="x"), lambda a, x: a if a.dtype.itemsize == x.dtype.itemsize == 4 else None),
  (UPat(Ops.CAST, dtypes.bool, (UPat.var("a"),)), lambda a: UOp.ins(RVOps.SLTU, (ZERO, a), dtypes.bool)),
  (UPat(Ops.CAST, dtypes.ints, (UPat.var("a"),), name="x"), lambda a, x:
   UOp.ins(RVOps.SRAI if x.dtype in dtypes.sints else RVOps.SRLI,
           (UOp.ins(RVOps.SLLI, (a, _cc(32 - x.dtype.bitsize)), x.dtype), _cc(32 - x.dtype.bitsize)), x.dtype)
   if x.dtype.itemsize < 4 and not _is_imm(x) else None),
  *[(UPat(op, dts, (UPat.var("a"), UPat.var("b"))), lambda a, b, rop=rop, iop=iop, sh=sh: _bin_imm(a, b, rop, iop, sh) if _is_imm(b) else None)
    for op, dts, rop, iop, sh in _ALU if iop],
  (UPat(Ops.SUB, _INTS, (UPat.var("a"), UPat.var("c"))),
   lambda a, c: _bin_imm(a, _cc(-_imm_val(c)), RVOps.ADD, RVOps.ADDI) if _is_imm(c) and _fits12(-_imm_val(c)) else None),
  *[(UPat(op, dts, (UPat.var("a"), UPat.var("b"))), lambda a, b, rop=rop: UOp.ins(rop, (a, b), _dt(a))) for op, dts, rop, _, _ in _ALU],
  (UPat(Ops.CMPLT, src=(UPat.var("a", dtypes.uints), UPat.var("c"))), lambda a, c: _bin_imm(a, c, RVOps.SLTU, RVOps.SLTIU) if _is_imm(c) else None),
  (UPat(Ops.CMPLT, src=(UPat.var("a", _SINTS), UPat.var("c"))), lambda a, c: _bin_imm(a, c, RVOps.SLT, RVOps.SLTI) if _is_imm(c) else None),
  (UPat(Ops.CMPLT, src=(UPat.var("a", dtypes.uints + (dtypes.bool,)), UPat.var("b"))), lambda a, b: UOp.ins(RVOps.SLTU, (a, b), dtypes.bool)),
  (UPat(Ops.CMPLT, src=(UPat.var("a", _SINTS), UPat.var("b"))), lambda a, b: UOp.ins(RVOps.SLT, (a, b), dtypes.bool)),
  (UPat(Ops.CMPNE, src=(UPat.var("a"), UPat.var("b"))), lambda a, b: UOp.ins(RVOps.SLTU, (ZERO, _eq_diff(a, b)), dtypes.bool)),
  (UPat(Ops.CMPEQ, src=(UPat.var("a"), UPat.var("b"))), lambda a, b: UOp.ins(RVOps.SLTIU, (_eq_diff(a, b), _cc(1)), dtypes.bool)),
  (UPat.var("m", dtypes.bool).where(UPat.var("t"), UPat.var("f")), lambda m, t, f:
   UOp.ins(RVOps.XOR, (f, UOp.ins(RVOps.AND, (UOp.ins(RVOps.XOR, (t, f), _dt(t)), UOp.ins(RVOps.SUB, (ZERO, m), dtypes.int32)), _dt(t))), _dt(t))),
  (UPat(Ops.MAX, _INTS, (UPat.var("a"), UPat.var("b"))), lambda a, b: (a < b).where(b, a)),
  (UPat(Ops.NEG, _INTS, src=(UPat.var("a"),)), lambda a: UOp.ins(RVOps.SUB, (ZERO, a), _dt(a))),
  (UPat(Ops.CALL, name="x"), _load_consts),
])

# ---- Linear-scan register allocator + prologue/epilogue ----

_REGALLOC_OPS = {Ops.CALL, Ops.BUFFER, Ops.RANGE, Ops.END}

class RV32LinearContext:
  def __init__(self, ren:RV32Renderer, uops:list[UOp]):
    self.ren, self.stack_size = ren, 0
    self.vregs = itertools.count(min([0]+[p.arg.slot for u in uops for p in register_choices(u, ren)])-1, -1)

  def assign_spill_slot(self, r:UOp) -> int:
    off = self.stack_size
    self.stack_size += 4
    return off

  def insert_linearized(self, uops:list[UOp]) -> list[UOp]:
    ren: RV32Renderer = self.ren  # type: ignore[assignment]
    used, has_call, uses_s0, uses_gp, uses_tp = set(), False, False, False, False
    for u in uops:
      op = _code(u)
      if op is None: continue
      if (d := rdef(u, ren)) is not None: used.add(d)
      if op is RVOps.CALL: has_call = True
      if op is RVOps.PUSH_WORD: uses_tp = True
      if op in _LD_TBL or op in _ST_TBL:
        b = u.src_without_body[0]
        if b is S0: uses_s0 = True
        elif b is ZERO and ren.gp_base is not None and ren.gp_base - 0x800 <= _imm_val(u.src_without_body[-1]) < ren.gp_base + 0x800: uses_gp = True
      for s in u.src_without_body:
        if s is S0: uses_s0 = True
    save = ([RA] if has_call else []) + [r for r in SAVED if r in used] + ([S0] if uses_s0 else [])
    save_slots = [(r, self.assign_spill_slot(r)) for r in save]
    frame = round_up(self.stack_size, 16) if self.stack_size else 0
    pro, epi = [], []
    if frame: pro.append(UOp.ins(RVOps.ADDI, (SP, _cc(-frame)), dtypes.uint32, SP))
    for r, off in save_slots: pro.append(UOp.ins(RVOps.SW, (SP, r, _cc(off)), dtypes.void))
    if uses_s0: pro.append(UOp.ins(RVOps.MOV, (A0,), dtypes.uint32, S0))
    if uses_gp and ren.gp_base is not None: pro.append(UOp.ins(RVOps.LI, (_cc(ren.gp_base),), dtypes.uint32, GP))
    if uses_tp and ren.tp_base is not None: pro.append(UOp.ins(RVOps.LI, (_cc(ren.tp_base),), dtypes.uint32, TP))
    for r, off in reversed(save_slots): epi.append(UOp.ins(RVOps.LW, (SP, _cc(off)), dtypes.uint32, r))
    if frame: epi.append(UOp.ins(RVOps.ADDI, (SP, _cc(frame)), dtypes.uint32, SP))
    epi.append(UOp.ins(RVOps.RET, (), dtypes.void))
    return pro + uops + epi

def _in_reg(ctx:RV32LinearContext, v:UOp) -> tuple[UOp, list[UOp]]:
  v = _mov_imm(v.without_after)
  if v.op is not Ops.CALL or vdef(v, ctx.ren) is not None: return v, []
  nv = UOp.ins(v.body.arg.code, v.src_without_body, v.dtype, vreg(next(ctx.vregs), v.dtype, ctx.ren.alloc_gpr))
  return nv, [nv]

def _alloc_vregs(ctx:RV32LinearContext, x:UOp):
  op = _code(x)
  if op is None: return None
  if op is RVOps.CALL:
    args = x.src_without_body[:-1]
    if len(args) > 8: raise ValueError(f"RV32 firmware call takes at most 8 args, got {len(args)}")
    moves = [UOp.ins(RVOps.MOV, (a,), _dt(a), GPR[10 + i]) for i, a in enumerate(args)]
    nx = x.replace(src=(x.body, *moves, x.src_without_body[-1]))
    return nx, [*moves, nx]
  if x.dtype is dtypes.void or vdef(x, ctx.ren) is not None: return None
  nx = UOp.ins(op, x.src_without_body, x.dtype, vreg(next(ctx.vregs), x.dtype, ctx.ren.alloc_gpr))
  return nx, [nx]

def _lower_range(ctx:RV32LinearContext, x:UOp):
  if is_gate(x):
    cond, pre = _in_reg(ctx, x.src[0])
    return x, pre + [x, UOp.ins(RVOps.BEQ, (_label(x), cond, ZERO), dtypes.void)]
  if x.dtype is dtypes.void: return x, [x, _label(x)]
  dt, (bound, pre) = _dt(x), _in_reg(ctx, x.src[0])
  idx = UOp.ins(RVOps.ADDI, (ZERO, _cc(0)), dt, vreg(next(ctx.vregs), dt, ctx.ren.alloc_gpr))
  return idx.after(x), pre + [idx, x, start := _label(x), UOp.ins(RVOps.BGE, (start, idx, bound), dtypes.void)]

def _lower_end(ctx:RV32LinearContext, x:UOp, c:UOp):
  inc = UOp.ins(RVOps.ADDI, (c, _cc(1)), c.dtype, *regs(c.src[0], ctx.ren))
  return (end := x.replace(src=(x.src[0], c.src[1]))), [inc, end]

def _lower_backedge(ctx:RV32LinearContext, x:UOp):
  ra, pa = _in_reg(ctx, x.src[2])
  rb, pb = _in_reg(ctx, x.src[3] if len(x.src) > 3 else ZERO)
  br = x.arg if isinstance(x.arg, RVOps) else RVOps.BNE
  return x, pa + pb + [UOp.ins(br, (x.src[1], ra, rb), dtypes.void)]

_PRE_REGALLOC = PatternMatcher([
  (UPat(Ops.BACKEDGE, name="x"), _lower_backedge),
  (UPat(Ops.CALL, name="x"), _alloc_vregs),
  (UPat(Ops.RANGE, name="x"), _lower_range),
  (UPat(Ops.END, src=(UPat(), UPat(Ops.AFTER, name="c")), name="x"), _lower_end),
])
_POST_REGALLOC = PatternMatcher([
  (UPat(Ops.END, name="x"), lambda x: (x, [_label(_label(x.src[1]))]) if is_gate(x.src[1]) else
   (x, [UOp.ins(RVOps.J, (x.src[1],), dtypes.void), _label(_label(x.src[1]))])),
])

class _RegallocCtx:
  def __init__(self, ctx:RV32LinearContext, uops:list[UOp], ren:RV32Renderer):
    self.uops = uops = [u for u in uops if u.op in _REGALLOC_OPS]
    self.ren, self.idx = ren, itertools.count()
    self.live_range: dict[UOp, list[int]] = {}
    self.defs = [register_choices(u, ren) for u in uops]
    self.uses = [tuple(vdef(s, ren) for s in u.src) for u in uops]
    choices = {p:rs for defs in self.defs for p,rs in defs.items()}
    lr, loops = self.live_range, {}
    last_reader = {s:i for i,u in enumerate(uops) for s in u.src if s.op is Ops.RANGE}
    for idx in range(len(uops)):
      for v in self.defs[idx]:
        if not (lv:=lr.setdefault(v, [])) or lv[-1] != idx: lv.append(idx)
      for v in self.uses[idx]:
        if v is not None and (not (lv:=lr.setdefault(v, [])) or lv[-1] != idx): lv.append(idx)
    if last_reader:
      neg_s, span_e = [], []
      for idx in range(len(uops) - 1, -1, -1):
        if neg_s:
          for v in self.defs[idx]:
            x = lr[v][-1]
            if (j:=bisect_left(neg_s, -x)) < len(neg_s) and x < span_e[j]: lr[v].append(span_e[j])
        if uops[idx].op is Ops.RANGE:
          e = loops[idx] = last_reader[uops[idx]]
          if e > idx:
            while span_e and span_e[-1] <= e: neg_s.pop(); span_e.pop()
            neg_s.append(-idx); span_e.append(e)
    loop_ends = set(loops.values())
    choices = ren.choices_in(choices, lr, uops)

    self.spills: dict[UOp, int] = {}
    spill_regs: dict[UOp, UOp] = {}
    self.reals: dict[int, dict[UOp, UOp]] = {}
    self.insert_before: dict[int, list[tuple[UOp, UOp]]] = {}
    live: dict[UOp, UOp] = {}
    live_inv: dict[UOp, UOp] = {}
    live_ins: list[dict[UOp, UOp]] = []

    def set_live(v:UOp, r:UOp):
      if (old:=live.get(v)) is not None: live_inv.pop(old, None)
      if (prev:=live_inv.get(r)) is not None: live.pop(prev, None)
      live[v], live_inv[r] = r, v
    def pop_live(v:UOp) -> UOp:
      r = live.pop(v); live_inv.pop(r, None); return r
    def alloc(cons:tuple[UOp, ...], i:int) -> UOp:
      assert cons, "no register choices"
      furthest = -1
      for r in cons:
        if (v:=live_inv.get(r)) is None: return r
        if (j:=bisect_left(lr[v], i)) == len(lr[v]): return pop_live(v)
        if lr[v][j] > furthest: furthest, victim = lr[v][j], v
      return pop_live(victim)
    def fill(v:UOp, i:int, cons:tuple[UOp, ...]|None=None) -> UOp:
      r = alloc(cons if cons is not None else choices[v], i)
      spill_regs.setdefault(v, r)
      self.insert_before.setdefault(i, []).append((v, r))
      return r

    for i, u in enumerate(uops):
      restore = live_ins.pop() if i in loop_ends else {}
      for v, r in restore.items():
        if live.get(v) is not r: set_live(v, fill(v, i, (r,)))
      for v in self.uses[i]:
        if v is None: continue
        if v not in live: set_live(v, fill(v, i, tuple(r for r in choices[v] if r not in restore.values()) if restore else None))
        self.reals.setdefault(i, {})[v] = live[v]
      for v in self.defs[i]:
        if v not in live: set_live(v, alloc(choices[v], i+1))
        self.reals.setdefault(i, {})[v] = live[v]
      if u.op is Ops.RANGE:
        loop_end, used_in_loop = loops[i], []
        for v in live.keys() | spill_regs.keys():
          lv = lr[v]
          if (j:=bisect_left(lv, i)) < len(lv) and lv[j] < loop_end: used_in_loop.append((lv[j] - i, lv[0], v))
        used_in_loop.sort(key=lambda t: (t[0], t[1], t[2].key))
        live_in, live_in_regs = {}, set()
        for v in sorted(dict.fromkeys(v for v in self.uses[loop_end] if v is not None), key=lambda v: len(choices[v])):
          live_in_regs.add(next(r for r in reversed(choices[v]) if r not in live_in_regs))
        for _, _, v in used_in_loop:
          if v in live and live[v] in live_in_regs and len(choices[v]) > 1: pop_live(v)
          if v not in live:
            if not (avail := tuple(r for r in choices[v] if r not in live_in_regs)): continue
            set_live(v, fill(v, i, avail))
          live_in[v] = r = live[v]; live_in_regs.add(r)
        live_ins.append(live_in)
      if i in loop_ends:
        for v in list(live.keys()):
          if v in spill_regs and v not in restore: pop_live(v)

    free_slots: list[tuple[int, int]] = []
    for v in sorted(spill_regs, key=lambda v: lr[v][0]):
      start, end = lr[v][0], lr[v][-1]
      if (hit := next((k for k, (e, _) in enumerate(free_slots) if e < start), None)) is not None:
        _, slot = free_slots[hit]; free_slots[hit] = (end, slot)
      else:
        slot = ctx.assign_spill_slot(spill_regs[v]); free_slots.append((end, slot))
      self.spills[v] = slot

def _regalloc_rewrite(ctx:_RegallocCtx, x:UOp):
  i, nx = next(ctx.idx), x
  if (reals:=ctx.reals.get(i)):
    nx = x.replace(src=tuple(reals[v].cast(s.dtype) if v in reals else s for v,s in zip(ctx.uses[i], x.src, strict=True)))
  if (defs:=ctx.defs[i]):
    r = tuple(ctx.reals[i][v] for v in defs)
    nx = get_single_element(r).cast(nx.dtype) if nx.op is Ops.BUFFER else UOp.ins(nx.body.arg.code, nx.src_without_body, nx.dtype, *r)
  before = [ctx.ren.fill(ctx.spills[v], ctx.uops[ctx.live_range[v][0]], r) for v,r in ctx.insert_before.get(i, [])]
  after = [ctx.ren.spill(ctx.spills[v], nx) for v in defs if v in ctx.spills]
  return nx, before + [nx] + after

_PM_REGALLOC = PatternMatcher([(UPat(_REGALLOC_OPS, name="x"), _regalloc_rewrite)])

# ---- RV32IM Assembler ----

class RV32Renderer:
  physical_regs = _PHYS
  alloc_gpr: tuple[UOp, ...] = ALLOC_GPR
  gp_base: int|None = None
  tp_base: int|None = None

  def __init__(self, target:str="RV32"): self.name = target
  def regbuf_reg(self, x:UOp) -> UOp: return x if x in _PHYS else vreg(x.arg.slot, x.dtype, self.alloc_gpr)

  def choices_in(self, choices:dict[UOp, tuple[UOp, ...]], live:dict[UOp, list[int]], uops:list[UOp]) -> dict[UOp, tuple[UOp, ...]]:
    """a0 to a7 hold no value from where a firmware call's arguments are put in place until it returns"""
    calls = [(i - len(u.src_without_body) + 1, i) for i,u in enumerate(uops) if _code(u) is RVOps.CALL]
    starts, args = [a for a,_ in calls], set(ARGS)
    def across(v:UOp) -> bool: return (k:=bisect_right(starts, live[v][-1])) > 0 and calls[k-1][1] >= live[v][0]
    return {v:tuple(r for r in rs if r not in args) if len(rs) > 1 and across(v) else rs for v,rs in choices.items()} if calls else choices

  def spill(self, spill_slot:int, x:UOp) -> UOp:
    if _code(x) is RVOps.LI or isinstance(_code(x), Rodata): return UOp.ins(RVOps.MOV, (x,), x.dtype, *regs(x, self))
    return UOp.ins(RVOps.SW, (SP, x, _cc(spill_slot)), dtypes.void)

  def fill(self, spill_slot:int, x:UOp, reg:UOp) -> UOp:
    if _code(x) is RVOps.LI or isinstance(_code(x), Rodata): return UOp.ins(x.body.arg.code, x.src_without_body, x.dtype, reg)
    return UOp.ins(RVOps.LW, (SP, _cc(spill_slot)), x.dtype, reg)

  def _flatten_ordered(self, stream:list[UOp], ctx:dict) -> list[UOp]:
    """Select scalar expressions and emit dependencies immediately before each ordered statement."""
    out: list[UOp] = []
    emitted: set[UOp] = set()
    # equal loads are one UOp, but memory changes: a load, and what is computed from it, runs again for each statement that uses it
    fixed, once = {*ctx["special"].values()}, set[UOp]()
    def varies(u:UOp) -> bool:
      """A load of what isn't the same all the time, as kernargs and the core's place are"""
      if _code(u) not in _LD_TBL: return False
      at, off = u.src_without_body
      return at is not S0 and not (at is ZERO and _imm_val(off) in fixed)
    def emit_expr(u:UOp) -> bool:
      """Whether u depends on a load"""
      if u in once: return True
      if u in emitted or u.op in (Ops.CONST, Ops.RANGE, Ops.PARAM, Ops.BUFFER, Ops.NOOP): return False
      if u.op is Ops.AFTER: return emit_expr(u.src[0])
      loaded = any([*(emit_expr(s) for s in (u.src_without_body if u.op is Ops.CALL else u.src)), varies(u)])
      (once if loaded else emitted).add(u); out.append(u)
      return loaded
    sel = graph_rewrite(UOp(Ops.LINEAR, src=tuple(stream)), _ISEL, ctx=ctx, bottom_up=True, name=ctx.get("name", "RV32 instruction selection")).src
    def args(u:UOp) -> tuple[UOp, ...]: return u.src_without_body if u.op is Ops.CALL else () if u.op in (Ops.END, Ops.RANGE) else u.src
    def may_skip(r:UOp) -> bool: return r.dtype is not dtypes.void and not (_is_imm(r.src[0]) and _imm_val(r.src[0]) > 0)
    def after_skip(i:int) -> list[UOp]:
      """What the body of a gate, or of a loop that may run 0 times, computes that is used after it too: who skips the body still needs it"""
      end = next(j for j in range(i, len(sel)) if sel[j].op is Ops.END and sel[j].src[1] is sel[i])
      later = {x for u in sel[end+1:] for s in (*args(u),
                                                *(u.src[2:] if u.op is Ops.END else u.src if u.op is Ops.RANGE else ())) for x in s.toposort()}
      inside = {u for u in sel[i:end] if u.op is Ops.RANGE}
      return [x for u in sel[i+1:end] for s in args(u) for x in s.toposort() if x in later and _code(x) is not None and not inside & set(x.ranges)
              and not any(varies(l) for l in x.toposort())]
    for i,u in enumerate(sel):
      once.clear()
      if u.op is Ops.NOOP: continue
      if u.op is Ops.RANGE:
        if may_skip(u):
          for x in after_skip(i): emit_expr(x)
        for s in u.src: emit_expr(s)
        emitted.add(u); out.append(u)
      elif u.op in (Ops.END, Ops.BACKEDGE):
        for s in u.src[2:]: emit_expr(s)
        out.append(u)
      else:
        for s in (u.src_without_body if u.op is Ops.CALL else u.src): emit_expr(s)
        emitted.add(u); out.append(u)
    return out

  def assemble(self, stream:list[UOp], *, base:int|Callable[[int], int]=0, gp_base:int|None=None, tp_base:int|None=None,
               put_rodata:Callable[[bytes], int]|None=None, special:dict[str, int]|None=None, kernargs:dict[int, int]|None=None,
               name:str="RV32", show:Callable[[str, list[UOp]], None]=lambda *_: None) -> bytes:
    """Lower an ordered per-RISC statement stream (RV32 scalar ops + InlineWords + control flow) to RV32IM machine code."""
    self.gp_base, self.tp_base = gp_base, tp_base
    flat = self._flatten_ordered(stream, {"special": special or {}, "kernargs": kernargs or {}, "name":f"{name} instruction selection"})
    show("linearize RV32", flat)
    lst = [ZERO, SP, S0, *flat]
    self.alloc_gpr = (*CALL_SAFE, *ARGS) if any(_code(u) is RVOps.CALL for u in lst) else ALLOC_GPR
    ctx = RV32LinearContext(self, lst)
    lst = line_rewrite(lst, _PRE_REGALLOC, ctx)
    show("virtual registers", lst)
    lst = line_rewrite(lst, _PM_REGALLOC, _RegallocCtx(ctx, lst, self))
    lst = line_rewrite(ctx.insert_linearized(lst), _POST_REGALLOC, ctx)
    show("register allocation", lst)
    words = self._relax(self._encode_items([u for u in lst if u.op is Ops.CALL], put_rodata), base)
    return struct.pack(f"<{len(words)}I", *words)

  def _encode_items(self, uops:list[UOp], put_rodata:Callable[[bytes], int]|None) -> list[tuple]:
    def reg(u:UOp) -> int:
      u = _unwrap(u)
      if u in _PHYS: return u.arg.slot
      if (r := rdef(u, self)) is not None: return r.arg.slot
      raise RuntimeError(f"unallocated RV32 operand: {u}")
    def lkey(u:UOp):
      if _code(u) is RVOps.LABEL: return ("label", lkey(u.src_without_body[0]))
      return ("range", u.arg) if u.op is Ops.RANGE else u
    items: list[tuple] = []
    for u in uops:
      op, srcs = _code(u), u.src_without_body
      if isinstance(op, InlineWords): items.append(("words", list(op.words))); continue
      if isinstance(op, Rodata):
        if put_rodata is None: raise RuntimeError("Rodata requires put_rodata callback")
        items.append(("pcrel", reg(u), put_rodata(op.data))); continue
      match op:
        case RVOps.LABEL: items.append(("label", lkey(srcs[0])))
        case RVOps.LI: items.append(("words", _li_words(reg(u), _imm_val(srcs[0]))))
        case RVOps.MOV:
          rd, rs = reg(u), reg(srcs[0])
          if rd != rs: items.append(("words", [_i(0x13, 0, rd, rs, 0)]))
        case RVOps.FENCE: items.append(("words", [fence()]))
        case RVOps.RET: items.append(("words", [jalr(0, _RA, 0)]))
        case RVOps.PUSH_WORD: items.append(("words", [_s(2, _TP, reg(srcs[0]), 0)]))
        case RVOps.CALL: items.append(("call", _imm_val(srcs[-1])))
        case RVOps.J: items.append(("j", lkey(srcs[0])))
        case _ if op in _R_TBL:
          f3, f7 = _R_TBL[op]
          items.append(("words", [_r(0x33, f3, f7, reg(u), reg(srcs[0]), reg(srcs[1]))]))
        case _ if op in _I_TBL: items.append(("words", [_i(0x13, _I_TBL[op], reg(u), reg(srcs[0]), _s32(_imm_val(srcs[1])))]))
        case _ if op in _SH_TBL:
          f3, f7 = _SH_TBL[op]
          items.append(("words", [_r(0x13, f3, f7, reg(u), reg(srcs[0]), _imm_val(srcs[1]) & 31)]))
        case _ if op in _LD_TBL or op in _ST_TBL:
          is_ld = op in _LD_TBL
          base_r, imm = reg(srcs[0]), _imm_val(srcs[-1])
          enc = (lambda rs1, off: _i(0x03, _LD_TBL[op], reg(u), rs1, off)) if is_ld else (lambda rs1, off: _s(_ST_TBL[op], rs1, reg(srcs[1]), off))
          if base_r == 0 and self.gp_base is not None and self.gp_base - 0x800 <= imm < self.gp_base + 0x800:
            items.append(("words", [enc(_GP, imm - self.gp_base)]))
          elif _fits12(imm): items.append(("words", [enc(base_r, _s32(imm))]))
          else:
            hi, lo = _split_addr(imm)
            pre = [lui(_T0, hi)] + ([_r(0x33, 0, 0, _T0, _T0, base_r)] if base_r else [])
            items.append(("words", [*pre, enc(_T0, lo)]))
        case _ if op in _BR_TBL: items.append(("br", _BR_TBL[op], reg(srcs[1]), reg(srcs[2]), lkey(srcs[0])))
        case _: raise NotImplementedError(f"RV32 encode {op}")
    return items

  @staticmethod
  def _relax(items:list[tuple], base:int|Callable[[int], int]=0) -> list[int]:
    relaxed: set[int] = set()
    def sz(idx:int, it:tuple) -> int:
      return 0 if it[0] == "label" else 4 * len(it[1]) if it[0] == "words" else 8 if it[0] == "pcrel" or idx in relaxed else 4
    while True:
      pos: dict = {}
      pc, changed = 0, False
      for idx, it in enumerate(items):
        if it[0] == "label": pos[it[1]] = pc
        pc += sz(idx, it)
      origin = base(pc) if callable(base) else base
      pc = 0
      for idx, it in enumerate(items):
        if idx not in relaxed and ((it[0] == "br" and not -4096 <= pos[it[4]] - pc <= 4094) or
                                   (it[0] == "call" and not _abs_call(it[1]) and not -(1 << 20) <= it[1] - origin - pc < (1 << 20))):
          relaxed.add(idx); changed = True
        pc += sz(idx, it)
      if not changed: break
    words: list[int] = []
    for idx, it in enumerate(items):
      pc = 4 * len(words)
      match it:
        case ("words", ws): words.extend(ws)
        case ("call", tgt) if _abs_call(tgt): words.append(jalr(_RA, 0, tgt))
        case ("call", tgt) if idx in relaxed:
          hi, lo = _split_addr(tgt)
          words.extend((lui(_RA, hi), jalr(_RA, _RA, lo)))
        case ("call", tgt): words.append(jal(_RA, tgt - origin - pc))
        case ("pcrel", rd, tgt):
          hi, lo = _split_addr(tgt - origin - pc)
          words.extend((auipc(rd, hi), _i(0x13, 0, rd, rd, lo)))
        case ("j", tgt): words.append(jal(0, pos[tgt] - pc))
        case ("br", f3, rs1, rs2, tgt) if idx in relaxed:
          words.extend((_b(f3 ^ 1, rs1, rs2, 8), jal(0, pos[tgt] - pc - 4)))
        case ("br", f3, rs1, rs2, tgt): words.append(_b(f3, rs1, rs2, pos[tgt] - pc))
    return words
