"""Standalone zero-UOp RV32IM instruction IR, Sym->RV32 selector, linear-scan regalloc, relaxer & encoder.

Replaces UOp-encoded RV32 instruction selection & regalloc with plain @dataclass(slots=True) instructions
and integer virtual registers — ~10x faster to compile, zero UOp allocation, and clean text assembly."""
from __future__ import annotations
import struct
from bisect import bisect_left, bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from tinybh.helpers import round_up
from tinybh.kernel.sym import Bin, Const, Sym, Var, Where

# ---- RV32IM bit encoders ----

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

def _s32(v:int) -> int: return ((v + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)
def _fits12(v:int) -> bool: return -2048 <= _s32(v) <= 2047
def _split_addr(v:int) -> tuple[int, int]:
  s = _s32(v)
  lo = ((s + 2048) & 4095) - 2048
  return ((s - lo) >> 12) & 0xFFFFF, lo
def _li_words(rd:int, val:int) -> list[int]:
  if rd == 0: return []
  v = _s32(val)
  if -2048 <= v <= 2047: return [_i(0x13, 0, rd, 0, v)]
  hi, lo = _split_addr(v)
  return [lui(rd, hi)] + ([_i(0x13, 0, rd, rd, lo)] if lo else [])
def _abs_call(tgt:int) -> bool: return 0 <= tgt < 2048

# ---- Physical & Virtual Registers ----

REG_NAMES = ("zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2", "s0", "s1",
             *(f"a{i}" for i in range(8)), *(f"s{i}" for i in range(2, 12)), *(f"t{i}" for i in range(3, 7)))

@dataclass(frozen=True, slots=True)
class PReg:
  idx: int
  def __str__(self) -> str: return REG_NAMES[self.idx]

@dataclass(frozen=True, slots=True)
class VReg:
  idx: int
  def __str__(self) -> str: return f"v{self.idx}"

Reg = PReg | VReg

GPR = tuple(PReg(i) for i in range(32))
ZERO, RA, SP, GP, TP, T0, T1, T2, S0, S1 = GPR[:10]
A0, A1, A2, A3, A4, A5, A6, A7 = GPR[10:18]
SAVED = (S1, *GPR[18:28])
ARGS = (A0, A1, A2, A3, A4, A5, A6, A7)
CALL_SAFE = (T1, T2, *GPR[28:32], *SAVED)
ALLOC_GPR = (T1, T2, *GPR[28:32], *ARGS, *SAVED)

_R_TBL = {"add": (0, 0), "sub": (0, 0x20), "sll": (1, 0), "slt": (2, 0), "sltu": (3, 0), "xor": (4, 0),
          "srl": (5, 0), "sra": (5, 0x20), "or": (6, 0), "and": (7, 0),
          "mul": (0, 1), "mulhu": (3, 1), "div": (4, 1), "divu": (5, 1), "rem": (6, 1), "remu": (7, 1)}
_I_TBL = {"addi": 0, "slti": 2, "sltiu": 3, "xori": 4, "ori": 6, "andi": 7}
_SH_TBL = {"slli": (1, 0), "srli": (5, 0), "srai": (5, 0x20)}
_LD_TBL = {"lb": 0, "lh": 1, "lw": 2, "lbu": 4, "lhu": 5}
_ST_TBL = {"sb": 0, "sh": 1, "sw": 2}
_BR_TBL = {"beq": 0, "bne": 1, "blt": 4, "bge": 5, "bltu": 6, "bgeu": 7}

@dataclass(slots=True)
class RInst:
  """One plain RV32IM instruction (or label / inline Tensix words / rodata load)."""
  op: str
  rd: Reg|None = None
  rs1: Reg|None = None
  rs2: Reg|None = None
  imm: int = 0
  label: str = ""
  words: tuple[int, ...] = ()
  data: bytes = b""
  args: tuple[Reg, ...] = ()   # for fw call (clobbers a0..a7)

  def uses(self) -> tuple[Reg, ...]:
    out = []
    if self.rs1 is not None: out.append(self.rs1)
    if self.rs2 is not None: out.append(self.rs2)
    if self.args: out.extend(self.args)
    return tuple(out)

  def render(self) -> str:
    if self.op == "label": return f"{self.label}:"
    if self.op == "words": return f".word {', '.join(f'{w:#010x}' for w in self.words)}"
    if self.op == "rodata": return f"la {self.rd}, rodata[{len(self.data)}B]"
    if self.op == "li": return f"li {self.rd}, {self.imm}"
    if self.op == "mv": return f"mv {self.rd}, {self.rs1}"
    if self.op in ("fence", "ret"): return self.op
    if self.op == "push_word": return f"push_word {self.rs1}"
    if self.op == "call": return f"call {self.imm:#x}({', '.join(map(str, self.args))})"
    if self.op == "j": return f"j {self.label}"
    if self.op in _BR_TBL: return f"{self.op} {self.rs1}, {self.rs2}, {self.label}"
    if self.op in _LD_TBL: return f"{self.op} {self.rd}, {self.imm}({self.rs1})"
    if self.op in _ST_TBL: return f"{self.op} {self.rs2}, {self.imm}({self.rs1})"
    if self.op in _I_TBL or self.op in _SH_TBL: return f"{self.op} {self.rd}, {self.rs1}, {self.imm}"
    if self.op in _R_TBL: return f"{self.op} {self.rd}, {self.rs1}, {self.rs2}"
    return f"{self.op} rd={self.rd} rs1={self.rs1} rs2={self.rs2} imm={self.imm}"

def render_asm(insts:list[RInst]) -> str:
  return "\n".join(i.render() if i.op == "label" else "  " + i.render() for i in insts)

# ---- Direct Sym -> RV32 Builder (zero UOp / PatternMatcher) ----

class RV32Builder:
  """Emits flat RInsts directly from Sym expressions, loops, gates, loads/stores, and firmware calls."""
  def __init__(self, *, special:dict[str, int]|None=None, kernargs:dict[int, int]|None=None,
               var_resolver:Callable[[RV32Builder, Var], Reg]|None=None):
    self.insts: list[RInst] = []
    self.special = special or {}
    self.kernargs = kernargs or {}
    self.var_resolver = var_resolver
    self._v = 0
    self._l = 0
    self._var_reg: dict[Var, Reg] = {}
    self._expr_cache: dict[Sym, Reg] = {}

  def vreg(self) -> VReg:
    r = VReg(self._v); self._v += 1; return r

  def label(self, prefix:str="L") -> str:
    s = f"{prefix}{self._l}"; self._l += 1; return s

  def emit(self, inst:RInst) -> Reg|None:
    self.insts.append(inst)
    return inst.rd

  def li(self, val:int) -> Reg:
    if val == 0: return ZERO
    rd = self.vreg()
    self.insts.append(RInst("li", rd=rd, imm=val))
    return rd

  def ld(self, base:Reg, off:int, op:str="lw") -> Reg:
    rd = self.vreg()
    self.insts.append(RInst(op, rd=rd, rs1=base, imm=off))
    return rd

  def st(self, base:Reg, val:Reg, off:int, op:str="sw"):
    self.insts.append(RInst(op, rs1=base, rs2=val, imm=off))

  def call(self, addr:int, *args:Reg):
    if len(args) > 8: raise ValueError(f"RV32 call takes at most 8 args, got {len(args)}")
    self.insts.append(RInst("call", imm=addr, args=tuple(args)))

  def words(self, *ws:int):
    if ws: self.insts.append(RInst("words", words=ws))

  def rodata(self, data:bytes) -> Reg:
    rd = self.vreg()
    self.insts.append(RInst("rodata", rd=rd, data=data))
    return rd

  def eval_sym(self, s:Sym|int) -> Reg:
    if isinstance(s, int): return self.li(s)
    if isinstance(s, Const): return self.li(int(s.val))
    if isinstance(s, Var):
      if s in self._var_reg: return self._var_reg[s]
      if s.kind == "special" and s.name in self.special:
        r = self.ld(ZERO, self.special[s.name])
        self._var_reg[s] = r
        return r
      if s.kind == "param" and s.slot in self.kernargs:
        r = self.ld(S0, self.kernargs[s.slot])
        self._var_reg[s] = r
        return r
      if self.var_resolver is not None:
        return self.var_resolver(self, s)
      raise KeyError(f"unbound RV32 Var {s}")
    if isinstance(s, Where):
      c, t, f = self.eval_sym(s.cond), self.eval_sym(s.t), self.eval_sym(s.f)
      # branchless select: f ^ ((t ^ f) & -c)
      d = self.vreg(); self.insts.append(RInst("xor", rd=d, rs1=t, rs2=f))
      m = self.vreg(); self.insts.append(RInst("sub", rd=m, rs1=ZERO, rs2=c))
      a = self.vreg(); self.insts.append(RInst("and", rd=a, rs1=d, rs2=m))
      rd = self.vreg(); self.insts.append(RInst("xor", rd=rd, rs1=f, rs2=a))
      return rd
    assert isinstance(s, Bin)
    # Fast immediate & power-of-2 specializations
    ra: Reg|None = None
    if isinstance(s.b, Const):
      c = int(s.b.val)
      ra = self.eval_sym(s.a)
      if s.op == "+" and _fits12(c):
        rd = self.vreg(); self.insts.append(RInst("addi", rd=rd, rs1=ra, imm=c)); return rd
      if s.op == "-" and _fits12(-c):
        rd = self.vreg(); self.insts.append(RInst("addi", rd=rd, rs1=ra, imm=-c)); return rd
      if s.op == "*" and c > 0 and (c & (c - 1)) == 0:
        rd = self.vreg(); self.insts.append(RInst("slli", rd=rd, rs1=ra, imm=c.bit_length() - 1)); return rd
      if s.op == "//" and c > 0 and (c & (c - 1)) == 0 and s.a.vmin >= 0:
        rd = self.vreg(); self.insts.append(RInst("srli", rd=rd, rs1=ra, imm=c.bit_length() - 1)); return rd
      if s.op == "%" and c > 0 and (c & (c - 1)) == 0 and s.a.vmin >= 0 and _fits12(c - 1):
        rd = self.vreg(); self.insts.append(RInst("andi", rd=rd, rs1=ra, imm=c - 1)); return rd
      if s.op in ("&", "|", "^") and _fits12(c):
        iop = {"&": "andi", "|": "ori", "^": "xori"}[s.op]
        rd = self.vreg(); self.insts.append(RInst(iop, rd=rd, rs1=ra, imm=c)); return rd
      if s.op in ("<<", ">>"):
        shop = "slli" if s.op == "<<" else ("srli" if s.a.vmin >= 0 else "srai")
        rd = self.vreg(); self.insts.append(RInst(shop, rd=rd, rs1=ra, imm=c & 31)); return rd
      if s.op == "<" and _fits12(c):
        rd = self.vreg(); self.insts.append(RInst("slti", rd=rd, rs1=ra, imm=c)); return rd
      if s.op in ("==", "!=") and c == 0:
        rd = self.vreg(); self.insts.append(RInst("sltiu" if s.op == "==" else "sltu", rd=rd, rs1=ra if s.op == "==" else ZERO, rs2=ra if s.op == "!=" else None, imm=1 if s.op == "==" else 0)); return rd
    if ra is None: ra = self.eval_sym(s.a)
    rb = self.eval_sym(s.b)
    if s.op in ("+", "-", "*", "&", "|", "^", "<<", ">>", "<", "cdiv", "cmod"):
      rop = {"+": "add", "-": "sub", "*": "mul", "&": "and", "|": "or", "^": "xor", "<<": "sll",
             ">>": "srl" if s.a.vmin >= 0 else "sra", "<": "slt", "cdiv": "div", "cmod": "rem"}[s.op]
      rd = self.vreg(); self.insts.append(RInst(rop, rd=rd, rs1=ra, rs2=rb)); return rd
    if s.op in ("//", "%"):
      if s.a.vmin >= 0 and s.b.vmin > 0:
        rd = self.vreg(); self.insts.append(RInst("divu" if s.op == "//" else "remu", rd=rd, rs1=ra, rs2=rb)); return rd
      # Signed floor div/mod from truncating RV32 div/rem
      q = self.vreg(); self.insts.append(RInst("div", rd=q, rs1=ra, rs2=rb))
      r = self.vreg(); self.insts.append(RInst("rem", rd=r, rs1=ra, rs2=rb))
      # adj = (r != 0) & ((r ^ b) < 0)
      nz = self.vreg(); self.insts.append(RInst("sltu", rd=nz, rs1=ZERO, rs2=r))
      xr = self.vreg(); self.insts.append(RInst("xor", rd=xr, rs1=r, rs2=rb))
      neg = self.vreg(); self.insts.append(RInst("slt", rd=neg, rs1=xr, rs2=ZERO))
      adj = self.vreg(); self.insts.append(RInst("and", rd=adj, rs1=nz, rs2=neg))
      if s.op == "//":
        rd = self.vreg(); self.insts.append(RInst("sub", rd=rd, rs1=q, rs2=adj)); return rd
      m = self.vreg(); self.insts.append(RInst("sub", rd=m, rs1=ZERO, rs2=adj))
      addb = self.vreg(); self.insts.append(RInst("and", rd=addb, rs1=rb, rs2=m))
      rd = self.vreg(); self.insts.append(RInst("add", rd=rd, rs1=r, rs2=addb)); return rd
    if s.op in ("==", "!="):
      df = self.vreg(); self.insts.append(RInst("xor", rd=df, rs1=ra, rs2=rb))
      rd = self.vreg()
      if s.op == "==": self.insts.append(RInst("sltiu", rd=rd, rs1=df, imm=1))
      else: self.insts.append(RInst("sltu", rd=rd, rs1=ZERO, rs2=df))
      return rd
    if s.op in ("min", "max"):
      cond = self.vreg(); self.insts.append(RInst("slt", rd=cond, rs1=ra if s.op == "min" else rb, rs2=rb if s.op == "min" else ra))
      d = self.vreg(); self.insts.append(RInst("xor", rd=d, rs1=ra, rs2=rb))
      m = self.vreg(); self.insts.append(RInst("sub", rd=m, rs1=ZERO, rs2=cond))
      a = self.vreg(); self.insts.append(RInst("and", rd=a, rs1=d, rs2=m))
      rd = self.vreg(); self.insts.append(RInst("xor", rd=rd, rs1=rb, rs2=a))
      return rd
    raise NotImplementedError(f"RV32Builder.eval_sym: {s.op}")

  def loop(self, var:Var, bound:Sym|int, body_fn:Callable[[Reg], None]):
    """Emit a structured counted loop: var = 0; while var < bound: body; var += 1."""
    breg = self.eval_sym(bound)
    iv = self.vreg()
    self.insts.append(RInst("addi", rd=iv, rs1=ZERO, imm=0))
    l_top, l_end = self.label("loop_"), self.label("end_")
    self.insts.append(RInst("label", label=l_top))
    self.insts.append(RInst("bge", rs1=iv, rs2=breg, label=l_end))
    prev_vars = dict(self._var_reg)
    self._var_reg[var] = iv
    body_fn(iv)
    self._var_reg = prev_vars
    self.insts.append(RInst("addi", rd=iv, rs1=iv, imm=1))
    self.insts.append(RInst("j", label=l_top))
    self.insts.append(RInst("label", label=l_end))

  def gate(self, cond:Sym, body_fn:Callable[[], None]):
    creg = self.eval_sym(cond)
    l_end = self.label("endif_")
    self.insts.append(RInst("beq", rs1=creg, rs2=ZERO, label=l_end))
    prev_vars = dict(self._var_reg)
    body_fn()
    self._var_reg = prev_vars
    self.insts.append(RInst("label", label=l_end))

# ---- Linear-Scan Register Allocation + Prologue/Epilogue + Relax + Encode ----

def _regalloc(insts:list[RInst], gp_base:int|None=None, tp_base:int|None=None) -> list[RInst]:
  # Lower call arguments into a0..a7 moves right before each call
  expanded: list[RInst] = []
  call_spans: list[tuple[int, int]] = []  # (first arg-move index, call index)
  for ins in insts:
    if ins.op == "call":
      start = len(expanded)
      for i, a in enumerate(ins.args): expanded.append(RInst("mv", rd=GPR[10 + i], rs1=a))
      expanded.append(RInst("call", imm=ins.imm))
      call_spans.append((start, len(expanded) - 1))
    else:
      expanded.append(ins)

  # Compute exact liveness intervals (extending across backedges!)
  label_pos = {ins.label: i for i, ins in enumerate(expanded) if ins.op == "label"}
  backedges = [(label_pos[ins.label], i) for i, ins in enumerate(expanded)
               if ins.op in ("j", *_BR_TBL) and ins.label in label_pos and label_pos[ins.label] < i]
  call_starts = [s for s, _ in call_spans]

  first_def: dict[VReg, int] = {}
  last_use: dict[VReg, int] = {}
  for i, ins in enumerate(expanded):
    if isinstance(ins.rd, VReg):
      first_def.setdefault(ins.rd, i)
      last_use[ins.rd] = max(last_use.get(ins.rd, i), i)
    for u in ins.uses():
      if isinstance(u, VReg):
        last_use[u] = max(last_use.get(u, i), i)
  for lo, hi in backedges:
    for v, d in first_def.items():
      if d < lo and last_use[v] > lo:
        last_use[v] = max(last_use[v], hi)

  def crosses_call(s:int, e:int) -> bool:
    if not call_spans: return False
    j = bisect_right(call_starts, e)
    return j > 0 and call_spans[j - 1][1] >= s

  def run_alloc(exclude:set[PReg]) -> tuple[dict[VReg, PReg], dict[VReg, int], int]:
    pool_all = tuple(r for r in ((*CALL_SAFE, *ARGS) if call_spans else ALLOC_GPR) if r not in exclude)
    pool_safe = tuple(r for r in CALL_SAFE if r not in exclude)
    safe_set = set(pool_safe)
    active: list[tuple[int, VReg, PReg]] = []
    free: set[PReg] = set(pool_all)
    assigned: dict[VReg, PReg] = {}
    spills: dict[VReg, int] = {}
    stk = 0
    for v in sorted(first_def, key=lambda v: (first_def[v], -last_use[v])):
      s, e = first_def[v], last_use[v]
      still = []
      for ae, av, ar in active:
        if ae < s: free.add(ar)
        else: still.append((ae, av, ar))
      active = still
      need_safe = crosses_call(s, e)
      pool = pool_safe if need_safe else pool_all
      cand = next((r for r in pool if r in free), None)
      if cand is not None:
        free.discard(cand); assigned[v] = cand; active.append((e, v, cand))
      else:
        cands = [(ae, av, ar) for ae, av, ar in active if not need_safe or ar in safe_set]
        if cands and max(cands, key=lambda t: t[0])[0] > e:
          ve, vv, vr = max(cands, key=lambda t: t[0])
          active.remove((ve, vv, vr))
          spills[vv] = stk; stk += 4
          assigned.pop(vv); assigned[v] = vr; active.append((e, v, vr))
        else:
          spills[v] = stk; stk += 4
    return assigned, spills, stk

  assigned, spills, stack_size = run_alloc(set())
  if spills:
    # Reserve T1, T2 exclusively as spill/reload scratch registers.
    assigned, spills, stack_size = run_alloc({T1, T2})

  # Rewrite VRegs -> PRegs, using T0 / S11 (reserved scratch if spilling) for spilled operands
  # If any spills exist, keep T1, T2 as reload/store scratch if needed; T0 is reserved by encoder.
  def map_r(r:Reg|None) -> PReg|None:
    if r is None or isinstance(r, PReg): return r
    return assigned[r]

  out: list[RInst] = []
  scratch = (T1, T2)
  for ins in expanded:
    if not spills:
      out.append(RInst(ins.op, map_r(ins.rd), map_r(ins.rs1), map_r(ins.rs2), ins.imm, ins.label, ins.words, ins.data))
      continue
    pre, post = [], []
    rs1, rs2, rd = ins.rs1, ins.rs2, ins.rd
    sc_i = 0
    if isinstance(rs1, VReg):
      if rs1 in assigned: rs1 = assigned[rs1]
      else:
        tmp = scratch[sc_i]; sc_i += 1
        pre.append(RInst("lw", rd=tmp, rs1=SP, imm=spills[rs1]))
        rs1 = tmp
    if isinstance(rs2, VReg):
      if rs2 in assigned: rs2 = assigned[rs2]
      else:
        tmp = scratch[sc_i]; sc_i += 1
        pre.append(RInst("lw", rd=tmp, rs1=SP, imm=spills[rs2]))
        rs2 = tmp
    if isinstance(rd, VReg):
      if rd in assigned: rd = assigned[rd]
      else:
        tmp = scratch[0]
        post.append(RInst("sw", rs1=SP, rs2=tmp, imm=spills[rd]))
        rd = tmp
    out.extend(pre)
    out.append(RInst(ins.op, rd, rs1, rs2, ins.imm, ins.label, ins.words, ins.data))
    out.extend(post)

  # Prologue & epilogue (save RA, callee-saved regs used, S0 if used, init GP/TP if needed)
  used_p = {r for ins in out for r in (ins.rd, ins.rs1, ins.rs2) if isinstance(r, PReg)}
  has_call = any(ins.op == "call" for ins in out)
  uses_s0 = S0 in used_p
  uses_tp = any(ins.op == "push_word" for ins in out) or TP in used_p
  uses_gp = gp_base is not None and any(
    (ins.op in _LD_TBL or ins.op in _ST_TBL) and ins.rs1 is ZERO and gp_base - 0x800 <= ins.imm < gp_base + 0x800 for ins in out)
  save = ([RA] if has_call else []) + [r for r in SAVED if r in used_p] + ([S0] if uses_s0 else [])
  save_slots = []
  for r in save:
    save_slots.append((r, stack_size)); stack_size += 4
  frame = round_up(stack_size, 16) if stack_size else 0
  pro, epi = [], []
  if frame: pro.append(RInst("addi", rd=SP, rs1=SP, imm=-frame))
  for r, off in save_slots: pro.append(RInst("sw", rs1=SP, rs2=r, imm=off))
  if uses_s0: pro.append(RInst("mv", rd=S0, rs1=A0))
  if uses_gp and gp_base is not None: pro.append(RInst("li", rd=GP, imm=gp_base))
  if uses_tp and tp_base is not None: pro.append(RInst("li", rd=TP, imm=tp_base))
  for r, off in reversed(save_slots): epi.append(RInst("lw", rd=r, rs1=SP, imm=off))
  if frame: epi.append(RInst("addi", rd=SP, rs1=SP, imm=frame))
  epi.append(RInst("ret"))
  return pro + out + epi

def _encode_and_relax(insts:list[RInst], *, base:int|Callable[[int], int]=0, gp_base:int|None=None,
                      put_rodata:Callable[[bytes], int]|None=None) -> bytes:
  items: list[tuple] = []
  for ins in insts:
    op = ins.op
    if op == "label": items.append(("label", ins.label)); continue
    if op == "words": items.append(("words", list(ins.words))); continue
    if op == "rodata":
      if put_rodata is None: raise RuntimeError("rodata requires put_rodata callback")
      items.append(("pcrel", ins.rd.idx, put_rodata(ins.data))); continue
    if op == "li": items.append(("words", _li_words(ins.rd.idx, ins.imm))); continue
    if op == "mv":
      if ins.rd.idx != ins.rs1.idx: items.append(("words", [_i(0x13, 0, ins.rd.idx, ins.rs1.idx, 0)]))
      continue
    if op == "fence": items.append(("words", [fence()])); continue
    if op == "ret": items.append(("words", [jalr(0, RA.idx, 0)])); continue
    if op == "push_word": items.append(("words", [_s(2, TP.idx, ins.rs1.idx, 0)])); continue
    if op == "call": items.append(("call", ins.imm)); continue
    if op == "j": items.append(("j", ins.label)); continue
    if op in _R_TBL:
      f3, f7 = _R_TBL[op]
      items.append(("words", [_r(0x33, f3, f7, ins.rd.idx, ins.rs1.idx, ins.rs2.idx)])); continue
    if op in _I_TBL:
      items.append(("words", [_i(0x13, _I_TBL[op], ins.rd.idx, ins.rs1.idx, _s32(ins.imm))])); continue
    if op in _SH_TBL:
      f3, f7 = _SH_TBL[op]
      items.append(("words", [_r(0x13, f3, f7, ins.rd.idx, ins.rs1.idx, ins.imm & 31)])); continue
    if op in _LD_TBL or op in _ST_TBL:
      is_ld = op in _LD_TBL
      base_r, imm = ins.rs1.idx, ins.imm
      enc = (lambda rs1, off: _i(0x03, _LD_TBL[op], ins.rd.idx, rs1, off)) if is_ld else (lambda rs1, off: _s(_ST_TBL[op], rs1, ins.rs2.idx, off))
      if base_r == 0 and gp_base is not None and gp_base - 0x800 <= imm < gp_base + 0x800:
        items.append(("words", [enc(GP.idx, imm - gp_base)]))
      elif _fits12(imm): items.append(("words", [enc(base_r, _s32(imm))]))
      else:
        hi, lo = _split_addr(imm)
        pre = [lui(T0.idx, hi)] + ([_r(0x33, 0, 0, T0.idx, T0.idx, base_r)] if base_r else [])
        items.append(("words", [*pre, enc(T0.idx, lo)]))
      continue
    if op in _BR_TBL:
      items.append(("br", _BR_TBL[op], ins.rs1.idx, ins.rs2.idx, ins.label)); continue
    raise NotImplementedError(f"RV32 encode {op}")

  relaxed: set[int] = set()
  def sz(idx:int, it:tuple) -> int:
    return 0 if it[0] == "label" else 4 * len(it[1]) if it[0] == "words" else 8 if it[0] == "pcrel" or idx in relaxed else 4
  while True:
    pos: dict[str, int] = {}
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
      case ("call", tgt) if _abs_call(tgt): words.append(jalr(RA.idx, 0, tgt))
      case ("call", tgt) if idx in relaxed:
        hi, lo = _split_addr(tgt)
        words.extend((lui(RA.idx, hi), jalr(RA.idx, RA.idx, lo)))
      case ("call", tgt): words.append(jal(RA.idx, tgt - origin - pc))
      case ("pcrel", rd, tgt):
        hi, lo = _split_addr(tgt - origin - pc)
        words.extend((auipc(rd, hi), _i(0x13, 0, rd, rd, lo)))
      case ("j", tgt): words.append(jal(0, pos[tgt] - pc))
      case ("br", f3, rs1, rs2, tgt) if idx in relaxed:
        words.extend((_b(f3 ^ 1, rs1, rs2, 8), jal(0, pos[tgt] - pc - 4)))
      case ("br", f3, rs1, rs2, tgt): words.append(_b(f3, rs1, rs2, pos[tgt] - pc))
  return struct.pack(f"<{len(words)}I", *words)

def assemble_rv32(insts:list[RInst], *, base:int|Callable[[int], int]=0, gp_base:int|None=None, tp_base:int|None=None,
                  put_rodata:Callable[[bytes], int]|None=None) -> tuple[bytes, list[RInst]]:
  """Allocate registers, add prologue/epilogue, relax branches, and encode RV32IM machine code."""
  alloc = _regalloc(insts, gp_base=gp_base, tp_base=tp_base)
  return _encode_and_relax(alloc, base=base, gp_base=gp_base, put_rodata=put_rodata), alloc
