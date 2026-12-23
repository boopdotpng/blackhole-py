"""RV32IM instruction selection, linear scan register allocation, branch relaxation and encoding."""
from __future__ import annotations
import struct
from contextlib import contextmanager
from bisect import bisect_right
from collections.abc import Callable
from dataclasses import dataclass
from tinybh.helpers import round_up
from tinybh.hw.cfg import CORE_ID, CORE_X, CORE_Y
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

# ---- Direct Sym -> RV32 Builder ----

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
    self._blocks: list[tuple[Var|None, list[RInst], dict[Sym, Reg]]] = [(None, self.insts, {})]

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
    # A pure expression belongs in the outermost dominating block that
    # defines all its indices. Never move L1 reads or visit counters.
    deps = s.vars()
    if any(v.kind not in ("loop", "param", "special") for v in deps): return self._compute(s)
    for _, _, cache in reversed(self._blocks):
      if s in cache: return cache[s]
    var, code, cache = next(b for b in reversed(self._blocks) if b[0] is None or b[0] in deps)
    current, self.insts = self.insts, code
    try: cache[s] = self._compute(s)
    finally: self.insts = current
    return cache[s]

  def _compute(self, s:Sym) -> Reg:
    if isinstance(s, Var):
      if s.kind == "special" and s.name in self.special: return self.ld(ZERO, self.special[s.name])
      if s.kind == "param" and s.slot in self.kernargs: return self.ld(S0, self.kernargs[s.slot])
      if self.var_resolver is not None: return self.var_resolver(self, s)
      raise KeyError(f"unbound RV32 Var {s}")
    def op(name, a, b=None, imm=0):
      rd = self.vreg()
      self.insts.append(RInst(name, rd=rd, rs1=a, rs2=b, imm=imm))
      return rd
    if isinstance(s, Where):
      if isinstance(s.t, Const) and isinstance(s.f, Const) and s.t.val == s.f.val + 1:
        return self.eval_sym(s.cond + s.f.val)
      # Visit the deeper arm first so a chain needs only one running value.
      if isinstance(s.t, Where): t, f = self.eval_sym(s.t), self.eval_sym(s.f)
      else: f, t = self.eval_sym(s.f), self.eval_sym(s.t)
      c = self.eval_sym(s.cond)
      if t == ZERO: return op("and", f, op("addi", c, imm=-1))
      mask = op("sub", ZERO, c)
      if f == ZERO: return op("and", t, mask)
      return op("xor", f, op("and", op("xor", t, f), mask))
    assert isinstance(s, Bin)
    # Addition and multiplication preserve low bits. Ordering, division
    # and right shift must see the actual operands, including their sign.
    unsigned = min(s.a.vmin,s.b.vmin) >= 0
    if s.op in ("<","==","!=","min","max","//","%",">>") and (
        min(s.a.vmin,s.b.vmin) < -2**31 or max(s.a.vmax,s.b.vmax) >= 1 << (32 if unsigned else 31)):
      raise ValueError(f"index expression overflows RV32 before {s.op}: {s.render()}")
    lt = "sltu" if unsigned else "slt"
    # Fast immediate & power-of-2 specializations
    ra: Reg|None = None
    if isinstance(s.b, Const):
      c = int(s.b.val)
      ra = self.eval_sym(s.a)
      if s.op == "+" and _fits12(c):
        return op("addi", ra, imm=c)
      if s.op == "-" and _fits12(-c):
        return op("addi", ra, imm=-c)
      if s.op == "*" and c > 0 and (c & (c - 1)) == 0:
        return op("slli", ra, imm=c.bit_length() - 1)
      if s.op == "//" and c > 0 and (c & (c - 1)) == 0 and s.a.vmin >= 0:
        return op("srli", ra, imm=c.bit_length() - 1)
      if s.op == "%" and c > 0 and (c & (c - 1)) == 0 and s.a.vmin >= 0 and _fits12(c - 1):
        return op("andi", ra, imm=c - 1)
      if s.op in ("&", "|", "^") and _fits12(c):
        iop = {"&": "andi", "|": "ori", "^": "xori"}[s.op]
        return op(iop, ra, imm=c)
      if s.op in ("<<", ">>"):
        shop = "slli" if s.op == "<<" else ("srli" if s.a.vmin >= 0 else "srai")
        return op(shop, ra, imm=c & 31)
      if s.op == "<" and _fits12(c):
        return op("sltiu" if unsigned else "slti", ra, imm=c)
      if s.op in ("==", "!=") and c == 0:
        return op("sltiu", ra, imm=1) if s.op == "==" else op("sltu", ZERO, ra)
    if ra is None: ra = self.eval_sym(s.a)
    rb = self.eval_sym(s.b)
    if s.op in ("+", "-", "*", "&", "|", "^", "<<", ">>", "<"):
      rop = {"+": "add", "-": "sub", "*": "mul", "&": "and", "|": "or", "^": "xor", "<<": "sll",
             ">>": "srl" if s.a.vmin >= 0 else "sra", "<": lt}[s.op]
      return op(rop, ra, rb)
    if s.op in ("//", "%"):
      if s.a.vmin >= 0 and s.b.vmin > 0:
        return op("divu" if s.op == "//" else "remu", ra, rb)
      # Signed floor div/mod from truncating RV32 div/rem
      r = op("rem", ra, rb)
      neg = op("slt", op("xor", r, rb), ZERO)
      adj = op("and", op("sltu", ZERO, r), neg)
      if s.op == "//": return op("sub", op("div", ra, rb), adj)
      return op("add", r, op("and", rb, op("sub", ZERO, adj)))
    if s.op in ("==", "!="):
      df = op("xor", ra, rb)
      return op("sltiu", df, imm=1) if s.op == "==" else op("sltu", ZERO, df)
    if s.op in ("min", "max"):
      cond = op(lt, ra, rb) if s.op == "min" else op(lt, rb, ra)
      return op("xor", rb, op("and", op("xor", ra, rb), op("sub", ZERO, cond)))
    raise NotImplementedError(f"RV32Builder.eval_sym: {s.op}")

  @contextmanager
  def _scope(self, var=None, reg=None):
    outer, self.insts = self.insts, []
    self._blocks.append((var, self.insts, {} if var is None else {var:reg}))
    try: yield
    finally:
      self._blocks.pop()
      outer.extend(self.insts)
      self.insts = outer

  def loop(self, var:Var, bound:Sym|int, body_fn:Callable[[Reg], None]):
    if isinstance(bound, (int, Const)) and int(bound) <= 1:
      if int(bound) == 1:
        with self._scope(var, ZERO): body_fn(ZERO)
      return
    breg, iv = self.eval_sym(bound), self.vreg()
    top, end = self.label("loop_"), self.label("end_")
    with self._scope(var, iv):
      self.emit(RInst("addi", rd=iv, rs1=ZERO))
      self.emit(RInst("label", label=top))
      self.emit(RInst("bge", rs1=iv, rs2=breg, label=end))
      body_fn(iv)
      self.emit(RInst("addi", rd=iv, rs1=iv, imm=1))
      self.emit(RInst("j", label=top))
      self.emit(RInst("label", label=end))

  def gate(self, cond:Sym, body_fn:Callable[[], None]):
    if isinstance(cond, Const):
      if cond.val: body_fn()
      return
    end = self.label("endif_")
    self.emit(RInst("beq", rs1=self.eval_sym(cond), rs2=ZERO, label=end))
    with self._scope(): body_fn()
    self.emit(RInst("label", label=end))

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

  def run_alloc(exclude:set[PReg]) -> tuple[dict[VReg, PReg], set[VReg]]:
    pool_all = tuple(r for r in ((*CALL_SAFE, *ARGS) if call_spans else ALLOC_GPR) if r not in exclude)
    pool_safe = tuple(r for r in CALL_SAFE if r not in exclude)
    safe_set = set(pool_safe)
    active: list[tuple[int, VReg, PReg]] = []
    free: set[PReg] = set(pool_all)
    assigned: dict[VReg, PReg] = {}
    spills: set[VReg] = set()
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
          spills.add(vv)
          assigned.pop(vv); assigned[v] = vr; active.append((e, v, vr))
        else:
          spills.add(v)
    return assigned, spills

  assigned, spills = run_alloc(set())
  if spills:
    # Reserve T1, T2 exclusively as spill/reload scratch registers.
    assigned, spills = run_alloc({T1, T2})

  # A worker coordinate is immutable for the whole launch. Reissue its
  # single load at each spilled use instead of copying it through the stack.
  remat = {}
  if spills:
    for i,ins in enumerate(expanded):
      if ins.rd not in spills: continue
      if i != first_def[ins.rd]: remat.pop(ins.rd, None)
      elif ins.op == "li" or (ins.op == "lw" and ins.rs1 == ZERO and ins.imm in (CORE_ID,CORE_X,CORE_Y)):
        remat[ins.rd] = ins
  stack = {v:4*i for i,v in enumerate(v for v in first_def if v in spills and v not in remat)}
  stack_size = 4 * len(stack)

  def reload(v, tmp):
    if v in remat:
      ins = remat[v]
      return RInst(ins.op, rd=tmp, rs1=ins.rs1, imm=ins.imm)
    return RInst("lw", rd=tmp, rs1=SP, imm=stack[v])

  def map_r(r:Reg|None) -> PReg|None:
    if r is None or isinstance(r, PReg): return r
    return assigned[r]

  out: list[RInst] = []
  scratch = (T1, T2)
  for ins in expanded:
    if not spills:
      out.append(RInst(ins.op, map_r(ins.rd), map_r(ins.rs1), map_r(ins.rs2), ins.imm, ins.label, ins.words, ins.data))
      continue
    if ins.rd in remat: continue
    pre, post = [], []
    rs1, rs2, rd = ins.rs1, ins.rs2, ins.rd
    sc_i = 0
    if isinstance(rs1, VReg):
      if rs1 in assigned: rs1 = assigned[rs1]
      else:
        tmp = scratch[sc_i]; sc_i += 1
        pre.append(reload(rs1, tmp))
        rs1 = tmp
    if isinstance(rs2, VReg):
      if rs2 in assigned: rs2 = assigned[rs2]
      else:
        tmp = scratch[sc_i]; sc_i += 1
        pre.append(reload(rs2, tmp))
        rs2 = tmp
    if isinstance(rd, VReg):
      if rd in assigned: rd = assigned[rd]
      else:
        tmp = scratch[0]
        post.append(RInst("sw", rs1=SP, rs2=tmp, imm=stack[rd]))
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
