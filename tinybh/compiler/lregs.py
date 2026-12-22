# flake8: noqa: E702
"""An SFPU expression to Tensix words: one instruction or a fixed short sequence per op, and the LRegs.

The allocator never costs an instruction it doesn't have to and never spills: more than 8 live values is an error that names them. It knows
which operands an instruction overwrites, which registers SFPTRANSP pins, and keeps constants out of the loop: 0, 1 and -1 are registers
already, three more fit in LReg[12..14], the rest take LRegs while there are any to spare.

Where a lane isn't what it is elsewhere in tinygrad: floats are ordered by sign and magnitude, so -0.0 < 0.0 and a NaN lies past the infinity of
its sign and equals itself (== takes -0.0 for 0.0), denormals are 0, and of two ints that may both be negative -2^31 is ordered as if it were 0."""
from __future__ import annotations
import functools, struct
from dataclasses import dataclass, field
from typing import Callable, Sequence
from tinybh.dtype import DType, dtypes
from tinybh.hw import tensix as tt
from tinybh.ir import FastEnum, Ops, auto
from tinybh.ir.ops import UOp

class SF(FastEnum):
  """SFPU instructions tinygrad has no op for"""
  def __reduce_ex__(self, protocol): return getattr, (type(self), self.name)
  ARECIP = auto(); EXEXP = auto(); EXMAN = auto(); SETEXP = auto(); ABS = auto(); TRANSPOSE = auto(); LREG = auto(); LANE = auto()
  AT = auto(); ROR8 = auto(); LUT = auto()

class SFPUError(NotImplementedError): pass

def _sf(op, *srcs:UOp, dtype:DType) -> UOp: return UOp.ins(op, srcs, dtype)
def arecip(x:UOp) -> UOp:
  """1/x to about 7 bits"""
  return _sf(SF.ARECIP, x, dtype=dtypes.float32)
def exexp(x:UOp) -> UOp: return _sf(SF.EXEXP, x, dtype=dtypes.int32)
def exman(x:UOp) -> UOp: return _sf(SF.EXMAN, x, dtype=dtypes.int32)
def setexp(x:UOp, e:int) -> UOp: return _sf(SF.SETEXP, x, UOp.const(e, dtypes.int32), dtype=dtypes.float32)
def fabs(x:UOp) -> UOp: return _sf(SF.ABS, x, dtype=dtypes.float32)
def transpose4(*xs:UOp) -> tuple[UOp, ...]:
  """Swap row i of LReg j with row j of LReg i, for 4 values, or two sets of 4 at the cost of one. A value given twice is moved first"""
  if len(xs) not in (4, 8): raise SFPUError("transpose4 takes 4 or 8 values")
  return tuple(_sf(SF.TRANSPOSE, *xs, UOp.const(i, dtypes.int32), dtype=x.dtype) for i,x in enumerate(xs))

def at(x:UOp, tile:int=0, row:int=0, odd:bool=False) -> UOp:
  """An operand of sfpu() from another place of its buffer: so many tiles, rows (by 4) and maybe a column half on from where it is"""
  if x.op is not Ops.PARAM or row % 4: raise SFPUError("at() reads an operand of sfpu() a multiple of 4 rows on")
  return _sf(SF.AT, x, UOp.const(16*tile + row + 2*odd, dtypes.int32), dtype=x.dtype) if tile or row or odd else x
def ror8(x:UOp) -> UOp:
  """Each of the 4 rows of 8 lanes rotated right by one lane"""
  return _sf(SF.ROR8, x, dtype=x.dtype)
def fold_cols(x:UOp, op:Ops) -> UOp:
  """op of the 8 lanes of each row, in all of them: 7 rotations of 2 cycles, 3 ops"""
  for n in (1, 2, 4): x = x.alu(op, functools.reduce(lambda y,_: ror8(y), range(n), x))
  return x
def fold_rows(x:UOp, op:Ops, rows:int=4) -> UOp:
  """op of the first `rows` of the 4 rows in each lane, in all of them. Its transpose4 uses all 8 LRegs"""
  a, b, *cd = transpose4(x, x, x, x)[:rows] if rows > 1 else (transpose4(x, x, x, x)[0], None)
  if b is None: return a
  return a.alu(op, b).alu(op, cd[0] if len(cd) == 1 else cd[0].alu(op, cd[1])) if cd else a.alu(op, b)

def lreg(n:int, dtype:DType=dtypes.float32) -> UOp:
  """LReg n as you left it with raw_tensix, or one of the hardware's own: 8 is 0.8373, 9 to 11 are 0, 1 and -1, 15 is 2*lane.
  The op this is in keeps off LReg 0 to 7 and 12 to 14 when you name them, for its constants too, and is refused if it can't. It reads n in all
  its iterations. Between your words and this op n is lost to: another sfpu() or sfpmacro (their LRegs, their constants in 12 to 14, and LReg 0,
  which SFPCONFIG reads), a transpose4 or SFPTRANSP (0 to 7), and any SFPU op of another thread, for they share the LRegs. The FPU, the packer
  and the unpackers don't touch it. The compiler checks the order of the ops on the thread, not what your own later raw words do to n"""
  if not 0 <= n <= 15: raise SFPUError(f"there is no LReg {n}")
  return _sf(SF.LREG, UOp.const(n, dtypes.int32), dtype=dtype)
def lane() -> UOp:
  """The lane's place in its tile, 0 to 16*rows - 1, as an int32. It costs an LReg, two words per tile and one per 32 lanes. In 4 rows
  lreg(15, int32) is 2*lane for nothing: 16*row + column in the even columns, one less than that in the odd ones"""
  return _sf(SF.LANE, dtype=dtypes.int32)
def lregs_of(body:UOp) -> set[int]:
  """The LRegs an expression names"""
  return {imm(u.src_without_body[0]) for u in body.toposort() if u.op is Ops.CALL and u.body.arg.code is SF.LREG}
def written(ws:Sequence[tt.Tensix]) -> set[int]:
  """The LRegs that hold something else after these words. A word with a VD of 12 or more is a macro template and writes none"""
  # SFPLOADMACRO's field is the sequence and LReg 0 to 3
  regs = [1 << (w.lreg & 3) if isinstance(w, tt.SfpuMem) and w.op is tt.TensixOp.SFPLOADMACRO else w.lreg_writes for w in ws]
  return {r for m in regs for r in range(8) if m >> r & 1} | {w.target for w in ws if isinstance(w, tt.SfpuConfig) and 11 <= w.target <= 14}

def lut6_regs(slopes:Sequence[float], offsets:Sequence[float]) -> dict[int, int]:
  """LReg 0 to 2 and 4 to 6 for lut6: two 16 bit floats each, in which a zero exponent isn't 0 but the largest one is"""
  def half(v:float) -> int:
    h = struct.unpack("<H", struct.pack("<e", v))[0]
    if v and not 0 < h >> 10 & 31 < 31: raise SFPUError(f"lut6 has no {v}: its numbers are 0 or 2^-14 to 65504")
    return h if v else 0x7c00
  if len(slopes) != 6 or len(offsets) != 6: raise SFPUError("lut6 has 6 pieces")
  return {at+i:half(xs[2*i]) | half(xs[2*i+1]) << 16 for at,xs in ((0, slopes), (4, offsets)) for i in range(3)}
def lut6(x:UOp, slopes:Sequence[float], offsets:Sequence[float], cut:int=3, odd:bool=False) -> UOp:
  """slope*|x| + offset, by which of 0 to 0.5, 1, 1.5, 2, cut (3 or 4) and on |x| is in, with the sign of x if odd. One SFPLUTFP32, x in LReg 3.
  The table, rounded to 10 bit mantissas, holds LReg 0 to 2 and 4 to 6 for the whole op: two are left, and one table fits"""
  if cut not in (3, 4): raise SFPUError(f"lut6 cuts at 3 or 4, not {cut}")
  regs = lut6_regs(slopes, offsets)
  return _sf(SF.LUT, x, *(UOp.const(v, dtypes.int32) for v in (*regs.values(), cut - 1 + 4*odd)), dtype=dtypes.float32)

# ***** instructions on virtual registers *****

@dataclass(eq=False)
class Val:
  """A value. const: the 32 bits it always holds. reg: fixed, for the constant registers"""
  name: str
  const: int|None = None
  reg: int|None = None

@dataclass(eq=False)
class Ins:
  """emit(registers of outs, then src) -> words. An out after the first is scratch: then none of them shares a register with a src.
  tied: out starts as src[0], so they share a register if src[0] dies here.
  pins: the registers src must be in, which is also where a transpose leaves outs. clobbers: registers it destroys besides outs.
  swap: one SFPSWAP of this mode does it if src[1] may be destroyed. vd: the src that are encoded as VD, where 12 to 14 would mean a macro template"""
  emit: Callable[..., Sequence[tt.Tensix]]
  outs: list[Val]
  src: list[Val]
  tied: bool = False
  pins: tuple[int, ...]|None = None
  clobbers: frozenset[int] = frozenset()
  swap: int = 0
  vd: tuple[int, ...] = ()

FIXED = {0: tt.LReg.ZERO, 0x3f800000: tt.LReg.ONE, 0xbf800000: tt.LReg.NEG_ONE}
FMT = {dtypes.float32: tt.SfpuFormat.FP32, dtypes.bfloat16: tt.SfpuFormat.BF16, dtypes.float16: tt.SfpuFormat.FP16, dtypes.int32: tt.SfpuFormat.INT32}
def bits(v, dtype:DType) -> int: return struct.unpack("<I", struct.pack("<f", v))[0] if dtypes.is_float(dtype) else int(v) & 0xffffffff
def loadi(reg:int, v:int) -> list[tt.Tensix]:
  M = tt.LoadImm
  if v & 0xffff == 0: return [tt.SFPLOADI(lreg=reg, mode=M.FLOATB, imm=v >> 16)]
  if v <= 0xffff: return [tt.SFPLOADI(lreg=reg, mode=M.USHORT, imm=v)]
  if v >= 0xffff8000: return [tt.SFPLOADI(lreg=reg, mode=M.SHORT, imm=v & 0xffff)]
  return [tt.SFPLOADI(lreg=reg, mode=M.UPPER, imm=v >> 16), tt.SFPLOADI(lreg=reg, mode=M.LOWER, imm=v & 0xffff)]
def imm(u:UOp) -> int:
  """The value of an integer CONST"""
  while u.op is Ops.CAST: u = u.src[0]
  return int(u.arg)
def known(u:UOp) -> float|None:
  """What an expression without lanes in it comes to"""
  if any(x.op in (Ops.PARAM, Ops.CALL) for x in u.toposort()): return None
  while (u:=u.simplify()).op is Ops.CAST: u = u.src[0]
  return u.arg if u.op is Ops.CONST else None
def is_const(u:UOp, v:float) -> bool:
  while u.op is Ops.CAST: u = u.src[0]
  return u.op is Ops.CONST and u.arg == v
def mov(d:int, s:int, neg:bool=False) -> list[tt.Tensix]: return [] if d == s and not neg else [tt.SFPMOV(src=s, dest=d, mode=int(neg))]

class Select:
  """The expression's nodes to Ins, each once, operands first"""
  def __init__(self, addrs:Sequence[int], formats:Sequence[tt.SfpuFormat]):
    self.addrs, self.formats, self.code, self.memo, self.consts = addrs, formats, list[Ins](), dict[UOp, Val](), dict[int, Val]()
    self.held:dict[int, Val] = {}  # the LRegs the expression names
    self.lane:Val|None = None
    self.table:dict[int, int] = {}  # lut6's LRegs
    self.loads:set[tuple[int, int]] = set()  # operands, and how many rows on they are read
  def const(self, v:int) -> Val:
    if v not in self.consts: self.consts[v] = Val(f"{v:#x}", v, int(FIXED[v]) if v in FIXED else None)
    return self.consts[v]
  def add(self, name:str, emit, *src:Val, **kw) -> Val:
    self.code.append(Ins(emit, [out:=Val(name)], list(src), **kw))
    return out
  def mad(self, a:Val, b:Val, c:Val, mode:int=0) -> Val:
    return self.add("mad", lambda d,x,y,z: [tt.SFPMAD(a=x, b=y, c=z, dest=d, mode=mode)], a, b, c)
  def copy(self, v:Val) -> Val: return self.add(v.name, lambda d,s: mov(d, s), v)
  def two(self, name:str, word:Callable[[int, int], tt.Tensix], a:Val, b:Val) -> Val:
    return self.add(name, lambda d,x,y: [word(d, y)], a, b, tied=True)
  def cond(self, c:UOp, neg:bool=False) -> list[list[tuple[UOp, bool]]]:
    """A condition as an OR of ANDs of comparisons, each with whether it is negated"""
    if c.op is Ops.CONST: return [[]] if bool(c.arg) != neg else []
    if c.op in (Ops.AND, Ops.OR):
      x, y = self.cond(c.src[0], neg), self.cond(c.src[1], neg)
      return x + y if (c.op is Ops.OR) != neg else [p+q for p in x for q in y]
    if c.op is Ops.WHERE:
      (m, a, b) = c.src
      return [p+q for n,x in ((False, a), (True, b)) for p in self.cond(m, n) for q in self.cond(x, neg)]
    if c.op in (Ops.CMPNE, Ops.CMPEQ, Ops.XOR) and c.src[0].dtype is dtypes.bool:
      (a, b), same = c.src, (c.op is Ops.CMPEQ) != neg
      return [p+q for n in (False, True) for p in self.cond(a, n) for q in self.cond(b, n if same else not n)]
    if c.op is Ops.CAST and c.src[0].dtype is not dtypes.bool: return self.cond(c.src[0].ne(0), neg)
    if c.op not in (Ops.CMPNE, Ops.CMPEQ, Ops.CMPLT): raise SFPUError(f"no SFPU condition for {c.op}")
    return [[(c, neg)]]
  def test(self, c:UOp, neg:bool) -> tuple[Callable[..., tt.Tensix], list[Val], int|None]:
    """The word that keeps the lanes where a comparison holds (or doesn't) among those enabled, its operands, and which of them is its VD"""
    a, b = c.src
    if c.op is Ops.CMPLT:
      if dtypes.is_float(a.dtype): x, y = self(a), self(b)
      else: x, y, _ = self.ordered(a, b)
      return (lambda x,y: (tt.SFPLE if neg else tt.SFPGT)(src=x, dest=y, mode=1)), [x, y], 1
    x, y, flt = self(a), self(b), dtypes.is_float(a.dtype)
    if x.const is not None: x, y = y, x
    # -0.0 is not 0 to SFPSETCC, a float's sign goes first
    if y.const == 0: x = self.add("abs", lambda d,s: [tt.SFPSETSGN(src=s, dest=d, mode=1)], x) if flt else x
    else:
      # 1*x + 0 makes -0.0 the 0.0 that it equals, where the other one can be 0
      if flt and y.const is None: x, y = (self.mad(self.const(0x3f800000), v, self.const(0)) for v in (x, y))
      x = self.two("xor", lambda d,y: tt.SFPXOR(src=y, dest=d), x, y)
    return (lambda x: tt.SFPSETCC(src=x, mode=2 if (c.op is Ops.CMPNE) != neg else 6)), [x], None
  def where(self, c:UOp, t:Val, f:Val) -> Val:
    """The false value is in place, the true one moves over it where the condition holds"""
    for terms in self.cond(c):
      src, words, vd = [f, t], list[tuple[Callable[..., tt.Tensix], slice]](), list[int]()
      for x in terms:
        word, xs, i = self.test(*x)
        if i is not None:
          if (xs[i].reg or 0) >= 12: xs[i] = self.copy(xs[i])
          vd.append(len(src) + i)
        words.append((word, slice(len(src), len(src) + len(xs))))
        src += xs
      def emit(d:int, *r:int, words=words) -> list[tt.Tensix]:
        return [tt.SFPENCC(imm=1, mode=2), *(w(*r[at]) for w,at in words), *mov(d, r[1]), tt.SFPENCC(imm=0, mode=2)]
      f = self.add("where", emit, *src, tied=True, vd=tuple(vd)) if terms else t
    return f
  def ordered(self, a:UOp, b:UOp) -> tuple[Val, Val, bool]:
    """Two ints as the SFPU orders them, by sign and magnitude, and whether that took a conversion. As they are, only two negative ones are in
    the wrong order"""
    def signmag(x:UOp) -> Val:
      if (v:=self(x)).const is not None: return self.const(v.const if v.const < 1 << 31 else (1 << 31) | -v.const & 0x7fffffff)
      return self.add("signmag", lambda d,s: [tt.SFPCAST(src=s, dest=d, mode=3)], v)
    if any(x.vmin >= 0 or x.op is Ops.CALL and x.body.arg.code is SF.LANE for x in (a, b)): return self(a), self(b), False
    return signmag(a), signmag(b), True
  def minmax(self, a:UOp, b:UOp, big:bool) -> Val:
    x, y, conv = (self(a), self(b), False) if dtypes.is_float(a.dtype) else self.ordered(a, b)
    if x.const is not None: x, y = y, x
    def emit(d:int, _:int, y:int) -> list[tt.Tensix]:
      return [tt.SFPENCC(imm=1, mode=2), tt.SFPGT(src=d, dest=y, mode=1) if big else tt.SFPGT(src=y, dest=d, mode=1), *mov(d, y),
              tt.SFPENCC(imm=0, mode=2)]
    r = self.add("max" if big else "min", emit, x, y, tied=True, swap=9 if big else 1)
    return self.add("int", lambda d,s: [tt.SFPCAST(src=s, dest=d, mode=3)], r) if conv else r
  def least(self, u:UOp) -> tuple[UOp, UOp]|None:
    """The operands of a min, which tinygrad writes as -max(-a, -b) and, of ints, ~max(~a, ~b)"""
    flt = dtypes.is_float(u.dtype)
    def inv(x:UOp) -> UOp|None:
      if x.op is Ops.NEG and flt: return x.src[0]
      if x.op is (Ops.MUL if flt else Ops.XOR) and is_const(x.src[1], -1): return x.src[0]
      return None if (v:=known(x)) is None else UOp.const(-v if flt else ~int(v), u.dtype)
    if u.op not in (Ops.MUL, Ops.NEG, Ops.XOR) or (m:=inv(u)) is None or m.op is not Ops.MAX or self.uses.get(m) != 1: return None
    return (a, b) if (a:=inv(m.src[0])) is not None and (b:=inv(m.src[1])) is not None else None
  def __call__(self, u:UOp) -> Val:
    if u not in self.memo: self.memo[u] = self.select(u)
    return self.memo[u]
  def select(self, u:UOp) -> Val:
    s, flt = u.src, dtypes.is_float(u.dtype)
    def is_code(op): return u.op is Ops.CALL and u.body.arg.code is op
    if u.op is Ops.CONST: return self.const(bits(u.arg, u.dtype))
    # only what has no lane in it: (x + big) - big is how a float is rounded, so the rest stays as written
    if u.op is not Ops.CAST and all(x.op not in (Ops.PARAM, Ops.CALL) for x in u.toposort()):
      if (c:=u.simplify()).op in (Ops.CONST, Ops.CAST) and c is not u: return self(c)
    if u.op is Ops.CAST and s[0].op is Ops.CONST: return self.const(bits(s[0].arg, u.dtype))
    if u.op is Ops.CAST and flt and dtypes.is_float(s[0].dtype): return self(s[0])  # a lane is always FP32
    if u.op is Ops.CAST and flt and s[0].dtype is dtypes.int32:
      return self.add("float", lambda d,a: [tt.SFPCAST(src=a, dest=d, mode=3), tt.SFPCAST(src=d, dest=d, mode=0)], self(s[0]))
    if u.op is Ops.CAST and s[0].dtype is dtypes.bool: return self.where(s[0], self.const(bits(1, u.dtype)), self.const(0))
    if u.op is Ops.CAST and u.dtype is dtypes.int32 and s[0].dtype is dtypes.weakint: return self(s[0])
    if u.op is Ops.CAST and u.dtype is dtypes.int32 and dtypes.is_float(s[0].dtype):
      # toward 0: where |x| >= 1 the mantissa shifted by the exponent, then the sign. e is scratch
      def trunc(d:int, e:int, x:int) -> list[tt.Tensix]:
        return [tt.SFPMOV(src=tt.LReg.ZERO, dest=d), tt.SFPENCC(imm=1, mode=2), tt.SFPEXEXP(src=x, dest=e, mode=10), tt.SFPEXMAN(src=x, dest=d),
                tt.SFPIADD(imm=-23 & 0xfff, src=e, dest=e, mode=5), tt.SFPSHFT(src=e, dest=d), tt.SFPSETCC(src=x),
                tt.SFPIADD(src=tt.LReg.ZERO, dest=d, mode=6), tt.SFPENCC(imm=0, mode=2)]
      self.code.append(Ins(trunc, [out:=Val("int"), Val("exponent")], [self(s[0])]))
      return out
    if u.op is Ops.BITCAST: return self(s[0])
    if (ab:=self.least(u)) is not None: return self.minmax(*ab, False)
    if u.op is Ops.MAX: return self.minmax(s[0], s[1], True)
    if u.op is Ops.PARAM or is_code(SF.AT):
      i, on = (u.arg.slot, 0) if u.op is Ops.PARAM else (u.src_without_body[0].arg.slot, imm(u.src_without_body[1]))
      self.loads.add((i, on))
      return self.add(f"x{i}", lambda d: [tt.SFPLOAD(lreg=d, format=self.formats[i], addr=self.addrs[i] + on)])
    if u.op is Ops.MULACC and flt: return self.mad(self(s[0]), self(s[1]), self(s[2]))
    if u.op in (Ops.ADD, Ops.SUB) and flt:
      # a*b + c, a*b - c, c - a*b are one instruction, if nothing else wants the product. tinygrad writes -y as y*-1
      def product(m:UOp, neg:int=0) -> tuple[UOp, UOp, int]|None:
        if m.op is not Ops.MUL or m in self.memo or self.uses.get(m) != 1 or self.least(m) is not None: return None
        if is_const(m.src[1], -1.0) and (inner:=product(m.src[0], neg ^ 1)) is not None: return inner
        return m.src[0], m.src[1], neg
      sub = 2 if u.op is Ops.SUB else 0
      for m,c,mode in ((s[0], s[1], sub), (s[1], s[0], sub//2)):
        if (p:=product(m)) is None: continue
        if c.op is Ops.MUL and is_const(c.src[1], -1.0) and self.least(c) is None: c, mode = c.src[0], mode ^ 2
        # the rest of a sum before the loads of its last product: a dot product then holds 3 LRegs, not 2 for each of its terms
        if c.op is Ops.ADD and all(x.op is Ops.PARAM or x.op is Ops.CALL and x.body.arg.code is SF.AT for x in p[:2]): self(c)
        return self.mad(self(p[0]), self(p[1]), self(c), mode ^ p[2])
      return self.mad(self.const(0x3f800000), self(s[0]), self(s[1]), sub)
    if u.op is Ops.MUL and flt: return self.mad(self(s[0]), self(s[1]), self.const(0))
    if u.op is Ops.NEG and flt: return self.add("neg", lambda d,a: mov(d, a, True), self(s[0]))
    if u.op is Ops.WHERE: return self.where(s[0], self(s[1]), self(s[2]))
    if flt and u.op in (Ops.RECIP, Ops.EXP2, Ops.LOG2, Ops.SQRT):
      from tinybh.compiler import math as M  # which is made of this file's functions
      return self({Ops.RECIP: M.recip, Ops.EXP2: M.exp2, Ops.LOG2: M.log2, Ops.SQRT: M.sqrt}[u.op](s[0]))
    if u.dtype is dtypes.int32:
      if u.op is Ops.NEG or u.op is Ops.MUL and is_const(s[1], -1):
        return self.two("neg", lambda d,y: tt.SFPIADD(src=y, dest=d, mode=6), self(s[0]), self.const(0))
      by = known(s[1]) if u.op in (Ops.ADD, Ops.SUB, Ops.MUL) else None
      if u.op is Ops.MUL and by is not None and by > 0 and int(by).bit_count() == 1: return self(s[0] << int(by).bit_length() - 1)
      if by is not None and u.op is not Ops.MUL and -2048 <= (n:=int(by) if u.op is Ops.ADD else -int(by)) < 2048:
        return self.add("iadd", lambda d,a: [tt.SFPIADD(imm=n & 0xfff, src=a, dest=d, mode=5)], self(s[0]))
      if u.op is Ops.ADD: return self.two("iadd", lambda d,y: tt.SFPIADD(src=y, dest=d, mode=4), self(s[0]), self(s[1]))
      if u.op is Ops.SUB: return self.two("isub", lambda d,y: tt.SFPIADD(src=y, dest=d, mode=6), self(s[1]), self(s[0]))
      if u.op in (word:={Ops.AND: tt.SFPAND, Ops.OR: tt.SFPOR, Ops.XOR: tt.SFPXOR}):
        return self.two(u.op.name.lower(), lambda d,y: word[u.op](src=y, dest=d), self(s[0]), self(s[1]))
      if u.op in (Ops.SHL, Ops.SHR) and (sh:=self(s[1])).const is not None:
        n12 = (sh.const if u.op is Ops.SHL else -sh.const) & 0xfff
        return self.add("shift", lambda d,a: [tt.SFPSHFT(imm=n12, src=a, dest=d, mode=5 if u.op is Ops.SHL else 7)], self(s[0]))
    if u.op is Ops.CALL:
      s = u.src_without_body
      if is_code(SF.LREG): return self.held.setdefault(n:=imm(s[0]), Val(f"lreg({n})", reg=n))
      if is_code(SF.LANE):
        if self.lane is None: self.lane = Val("lane")
        return self.lane
      if is_code(SF.ROR8): return self.add("ror8", lambda d,a: [tt.SFPSHFT2(src=a, dest=d, mode=3)], self(s[0]))
      if is_code(SF.ARECIP): return self.add("arecip", lambda d,a: [tt.SFPARECIP(src=a, dest=d)], self(s[0]))
      if is_code(SF.EXEXP): return self.add("exexp", lambda d,a: [tt.SFPEXEXP(src=a, dest=d)], self(s[0]))
      if is_code(SF.EXMAN): return self.add("exman", lambda d,a: [tt.SFPEXMAN(src=a, dest=d)], self(s[0]))
      if is_code(SF.ABS): return self.add("abs", lambda d,a: [tt.SFPSETSGN(src=a, dest=d, mode=1)], self(s[0]))
      if is_code(SF.LUT):
        regs, mode = dict(zip((0, 1, 2, 4, 5, 6), map(imm, s[1:]))), imm(s[-1])
        if self.table not in ({}, regs): raise SFPUError("two lut6 tables in one expression, the LRegs hold one")
        self.table = regs
        # the stall logic reads the mode from bits 16 to 19
        self.code.append(Ins(lambda *_: [tt.SFPLUTFP32(dest=3 | mode << 12, mode=mode)], [out:=Val("lut")], [self(s[0])], pins=(3,)))
        return out
      if is_code(SF.SETEXP):
        e = self(s[1]).const or 0
        return self.add("setexp", lambda d,a: [tt.SFPSETEXP(imm=e, src=a, dest=d, mode=1)], self(s[0]))
      if is_code(SF.TRANSPOSE):
        xs, i = [self(x) for x in s[:-1]], int(self(s[-1]).const or 0)
        key = UOp.sink(*s[:-1])
        if key not in self.groups:
          xs = [self.copy(x) if x in xs[:j] else x for j,x in enumerate(xs)]
          outs = [Val(f"t{j}") for j in range(len(xs))]
          self.code.append(Ins(lambda *_: [tt.SFPTRANSP()], outs, xs, pins=tuple(range(len(xs))), clobbers=frozenset(range(len(xs), 8))))
          self.groups[key] = outs
        return self.groups[key][i]
    raise SFPUError(f"no SFPU instruction for {u.op} of {u.dtype}")
  def run(self, body:UOp) -> Val:
    self.uses:dict[UOp, int] = {}
    self.groups:dict[UOp, list[Val]] = {}
    for u in body.toposort():
      for x in u.src: self.uses[x] = self.uses.get(x, 0) + 1
    return self(body)

# ***** registers *****

def allocate(code:list[Ins], resident:list[Val], base:dict[Val, int]) -> tuple[list[tt.Tensix], list[int]]|None:
  """Linear scan over straight line code: the words, and the register of each resident, a value that stays for the whole loop. A value can't
  sit in a register an instruction it lives across destroys, and prefers the one its use pins. None: it doesn't fit"""
  last:dict[Val, int] = {}
  for i,ins in enumerate(code):
    for v in ins.src: last[v] = i
  born = {v:i for i,ins in enumerate(code) for v in ins.outs}
  avoid:dict[Val, set[int]] = {v:set() for v in born}
  want:dict[Val, int] = {}
  for i,ins in enumerate(code):
    for p,v in zip(ins.pins or (), ins.src): want.setdefault(v, p)
    if ins.tied and ins.outs[0] in want and last.get(ins.src[0]) == i: want.setdefault(ins.src[0], want[ins.outs[0]])
    if ins.pins:
      for v,b in born.items():
        if b < i < last.get(v, b): avoid[v] |= ins.clobbers | set(ins.pins)
  reg, free = dict(base), set(range(8)) - set(base.values())
  for v in resident:
    # it can't be anywhere a pinned instruction reaches
    apart = sorted(free - {r for ins in code if ins.pins for r in (*ins.pins, *ins.clobbers)}, reverse=True)
    if not apart: return None
    reg[v] = apart[0]
    free.discard(apart[0])
  out:list[tt.Tensix] = []
  for i,ins in enumerate(code):
    dying = {v for v in ins.src if last[v] == i and v not in resident and v not in base}
    if ins.pins is not None:
      # put each operand in its pin. Values that live on aren't in the way (avoid), so what is there is another operand: swap with it
      at = {v:reg[v] for v in ins.src}
      for p,v in zip(ins.pins, ins.src):
        if at[v] == p: continue
        if (other:=next((o for o in ins.src if at[o] == p), None)) is not None and at[v] < 8 and v in dying:
          out.append(tt.SFPSWAP(src=at[v], dest=p, mode=0))
          at[other] = at[v]
        elif other is None: out += mov(p, at[v])
        else: return None
        at[v] = p
      if any(v not in dying and reg[v] in ins.pins for v in ins.src): return None
      for v in dying: free.add(reg[v])
      for p,v in zip(ins.pins, ins.outs): reg[v] = p
      free -= set(ins.pins)
      out += ins.emit()
    else:
      srcs = [reg[v] for v in ins.src]
      pick = None
      if ins.tied and ins.src[0] in dying and reg[ins.src[0]] not in avoid[ins.outs[0]] and ins.src.count(ins.src[0]) == 1: pick = srcs[0]
      for v in dying: free.add(reg[v])
      if ins.outs:
        d, early = ins.outs[0], set(srcs) if len(ins.outs) > 1 else set()
        # an untied result may take a dying operand's register, a tied one is written before the other operands are read
        ok = free - avoid[d] - (set(srcs[1:]) if ins.tied else early)
        if pick is None:
          if not ok: return None
          pick = want[d] if want.get(d) in ok else min(ok, key=lambda r: (r in want.values(), r))
        if ins.tied: out += mov(pick, srcs[0])
        reg[d] = pick
        free.discard(pick)
        if len(ins.outs) - 1 > len(tmp:=sorted(free - early)): return None
        for v,r in zip(ins.outs[1:], tmp): reg[v] = r
        if ins.swap and (srcs[1] >= 8 or ins.src[1] in dying): out.append(tt.SFPSWAP(src=srcs[1], dest=pick, mode=ins.swap))
        else: out += ins.emit(pick, *(reg[v] for v in ins.outs[1:]), *srcs)
      else: out += ins.emit(*srcs)
    for v in ins.outs:
      if v not in last: free.add(reg[v])
  return out, [reg[v] for v in resident]

@dataclass
class Compiled:
  """setup: words to run once. body: those of a run, an SFPSTORE to each address last. lane: the LReg that must hold lane(). loads: see Select"""
  setup: list[tt.Tensix]
  body: list[tt.Tensix]
  lane: int|None = None
  loads: set[tuple[int, int]] = field(default_factory=set)
def compile_sfpu(body:UOp, addrs:Sequence[int], formats:Sequence[tt.SfpuFormat], out_addrs:Sequence[int], out_format:tt.SfpuFormat) -> Compiled:
  sel = Select(addrs, formats)
  res = sel.run(body)
  held = {v:n for n,v in sel.held.items()}
  if res in held and held[res] >= 12: res = sel.copy(res)  # an SFPSTORE of a register above 11 would write a macro template instead
  for ins in sel.code:
    if ins.pins and (lost:=sorted({*held.values(), *sel.table} & {*ins.pins, *ins.clobbers})):
      what = "transpose writes all of LReg 0 to 7" if len(ins.pins) > 1 else "lut6 takes LReg 3"
      raise SFPUError(f"a {what}, also LReg {lost[0]}, which this expression names or has a lut6 table in")
  if lost:=sorted(set(held.values()) & set(sel.table)): raise SFPUError(f"a lut6 table needs LReg {lost[0]}, which this expression names")
  code = [*sel.code, Ins(lambda a: [tt.SFPSTORE(lreg=a, format=out_format, addr=x) for x in out_addrs], [], [res])]
  count = {v:sum(ins.src.count(v) for ins in code) for v in sel.consts.values()}
  consts = sorted((v for v,n in count.items() if n and v.reg is None), key=lambda v: (v is res, -count[v]))
  # SFPCONFIG reads LReg 0
  free = [] if 0 in sel.held else [r for r in (12, 13, 14) if r not in sel.held]
  cregs = dict(zip((v for v in consts if v is not res and not any(ins.src[i] is v for ins in code for i in ins.vd)), free))
  base = {v:v.reg for v in sel.consts.values() if v.reg is not None} | cregs | held | {Val(f"table{r}"):r for r in sel.table}
  setup = [w for v in cregs for w in (*loadi(0, v.const or 0), tt.SFPCONFIG(target=base[v]))]
  if setup: setup.append(tt.SFPNOP())
  setup += [w for r,v in sel.table.items() for w in loadi(r, v)]
  rest = [v for v in consts if v not in cregs]
  for k in range(len(rest), -1, -1):
    # the others are loaded where they are used
    code_k:list[Ins] = []
    for ins in code:
      sub = {v:Val(v.name) for v in rest[k:] if v in ins.src}
      code_k += [Ins(lambda d, c=v.const: loadi(d, c), [n], []) for v,n in sub.items()]
      code_k.append(Ins(ins.emit, ins.outs, [sub.get(v, v) for v in ins.src], ins.tied, ins.pins, ins.clobbers, ins.swap))
    lane = [] if sel.lane is None else [sel.lane]
    if (fit:=allocate(code_k, [*lane, *rest[:k]], base)) is not None:
      words, regs = fit
      setup += [w for r,v in zip(regs[len(lane):], rest[:k]) for w in loadi(r, v.const or 0)]
      return Compiled(setup, words, regs[0] if lane else None, sel.loads)
  live, peak = set[Val](), list[str]()
  for ins in reversed(code):
    live = (live - set(ins.outs)) | {v for v in ins.src if v not in base}
    if len(live) > len(peak): peak = [v.name for v in live]
  n = 8 - len(set(sel.held) & set(range(8))) - len(sel.table)
  raise SFPUError(f"SFPU: {len(peak)} values live at once in {n} LRegs ({', '.join(peak)}). Nothing is spilled for you: store some to Dst")
