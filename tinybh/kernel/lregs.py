"""SFPU LaneExpr -> Tensix instruction selector, LReg allocator, and elementary math library.

Never spills LRegs (raises SFPUError naming the live values if >8 are live). Keeps 0, 1, -1 in hardware
constant LRegs 9..11, up to 3 more constants in LRegs 12..14, and remaining constants in free LRegs 0..7."""
from __future__ import annotations
import functools, math, struct
from dataclasses import dataclass, field
from typing import Callable, Sequence
from tinybh.dtype import DType, dtypes
from tinybh.hw import tensix as tt
from tinybh.kernel.ir import LBinary, LCast, LConst, LParam, LRef, LSf, LUnary, LWhere, LaneExpr, MATH, SfpMacro, SfpSeq, maximum, minimum
from tinybh.kernel.view import View

class SFPUError(NotImplementedError): pass

# **** LaneExpr SFPU intrinsics ****

def arecip(x:LaneExpr) -> LaneExpr: return LSf("arecip", (x._as_lane(),), dtypes.float32)
def exexp(x:LaneExpr) -> LaneExpr: return LSf("exexp", (x._as_lane(),), dtypes.int32)
def exman(x:LaneExpr) -> LaneExpr: return LSf("exman", (x._as_lane(),), dtypes.int32)
def setexp(x:LaneExpr, e:int) -> LaneExpr: return LSf("setexp", (x._as_lane(), LConst(e, dtypes.int32)), dtypes.float32)
def fabs(x:LaneExpr) -> LaneExpr: return LSf("abs", (x._as_lane(),), dtypes.float32)

def transpose4(*xs:LaneExpr) -> tuple[LaneExpr, ...]:
  if len(xs) not in (4, 8): raise SFPUError("transpose4 takes 4 or 8 values")
  ls = tuple(x._as_lane() for x in xs)
  return tuple(LSf("transpose", (*ls, LConst(i, dtypes.int32)), x.dtype) for i, x in enumerate(ls))

def at(x:LaneExpr, tile:int=0, row:int=0, odd:bool=False) -> LaneExpr:
  lx = x._as_lane()
  if (not isinstance(lx, (LParam, LRef)) or isinstance(lx, LRef) and not isinstance(lx.ref, View)
      or type(tile) is not int or tile < 0 or row not in (0,4,8,12) or type(odd) is not bool):
    raise SFPUError("at() needs a Dst tile and row 0, 4, 8 or 12")
  return LSf("at", (lx, LConst(16 * tile + row + 2 * odd, dtypes.int32)), lx.dtype) if (tile or row or odd) else lx

def ror8(x:LaneExpr) -> LaneExpr: lx = x._as_lane(); return LSf("ror8", (lx,), lx.dtype)

def _bin_op(op:str, a:LaneExpr, b:LaneExpr) -> LaneExpr:
  return a + b if op == "add" else maximum(a,b) if op == "max" else LBinary(op, a, b, a.dtype)

def fold_cols(x:LaneExpr, op:str) -> LaneExpr:
  for n in (1, 2, 4): x = _bin_op(op, x, functools.reduce(lambda y, _: ror8(y), range(n), x))
  return x

def fold_rows(x:LaneExpr, op:str, rows:int=4) -> LaneExpr:
  ts = transpose4(x, x, x, x)
  if rows <= 1: return ts[0]
  a, b, *cd = ts[:rows]
  if not cd: return _bin_op(op, a, b)
  return _bin_op(op, _bin_op(op, a, b), cd[0] if len(cd) == 1 else _bin_op(op, cd[0], cd[1]))

def lreg(n:int, dtype:DType=dtypes.float32) -> LaneExpr:
  if not 0 <= n <= 15: raise SFPUError(f"there is no LReg {n}")
  return LSf("lreg", (LConst(n, dtypes.int32),), dtype)

def lane() -> LaneExpr: return LSf("lane", (), dtypes.int32)

def tile_idx():
  i = lane()
  return i >> 4, i & 15

def iter_lane(root:LaneExpr) -> list[LaneExpr]:
  seen: set[LaneExpr] = set()
  order: list[LaneExpr] = []
  def walk(u:LaneExpr):
    if u in seen: return
    seen.add(u)
    if isinstance(u, LUnary): walk(u.x)
    elif isinstance(u, LBinary): walk(u.a); walk(u.b)
    elif isinstance(u, LWhere): walk(u.cond); walk(u.t); walk(u.f)
    elif isinstance(u, LCast): walk(u.x)
    elif isinstance(u, LSf):
      for a in u.args: walk(a)
    order.append(u)
  walk(root)
  return order

def subst_lane(root:LaneExpr, env:dict[int, LaneExpr]) -> LaneExpr:
  if not env: return root
  memo: dict[LaneExpr, LaneExpr] = {}
  def go(u:LaneExpr) -> LaneExpr:
    if u in memo: return memo[u]
    if isinstance(u, LParam): res = env.get(u.slot, u)
    elif isinstance(u, LUnary): res = LUnary(u.op, go(u.x), u.dtype)
    elif isinstance(u, LBinary): res = LBinary(u.op, go(u.a), go(u.b), u.dtype)
    elif isinstance(u, LWhere): res = LWhere(go(u.cond), go(u.t), go(u.f), u.dtype)
    elif isinstance(u, LCast): res = LCast(go(u.x), u.dtype, u.bitcast)
    elif isinstance(u, LSf): res = LSf(u.op, tuple(go(a) for a in u.args), u.dtype)
    else: res = u
    memo[u] = res
    return res
  return go(root)

def lregs_of(body:LaneExpr) -> set[int]:
  return {int(u.args[0].val) for u in iter_lane(body) if isinstance(u, LSf) and u.op == "lreg" and isinstance(u.args[0], LConst)}

def lregs_written(ws:Sequence[tt.Tensix]) -> set[int]:
  regs = [1 << (w.lreg & 3) if isinstance(w, tt.SfpuMem) and w.op is tt.TensixOp.SFPLOADMACRO else w.lreg_writes for w in ws]
  return {r for m in regs for r in range(8) if m >> r & 1} | {w.target for w in ws if isinstance(w, tt.SfpuConfig) and 11 <= w.target <= 14}

def lut6_regs(slopes:Sequence[float], offsets:Sequence[float]) -> dict[int, int]:
  def half(v:float) -> int:
    h = struct.unpack("<H", struct.pack("<e", v))[0]
    if v and not 0 < (h >> 10) & 31 < 31: raise SFPUError(f"lut6 has no {v}: its numbers are 0 or 2^-14 to 65504")
    return h if v else 0x7c00
  if len(slopes) != 6 or len(offsets) != 6: raise SFPUError("lut6 has 6 pieces")
  return {at_ + i: half(xs[2 * i]) | (half(xs[2 * i + 1]) << 16) for at_, xs in ((0, slopes), (4, offsets)) for i in range(3)}

def lut6(x:LaneExpr, slopes:Sequence[float], offsets:Sequence[float], cut:int=3, odd:bool=False) -> LaneExpr:
  if cut not in (3, 4): raise SFPUError(f"lut6 cuts at 3 or 4, not {cut}")
  regs = lut6_regs(slopes, offsets)
  return LSf("lut", (x._as_lane(), *(LConst(v, dtypes.int32) for v in (*regs.values(), cut - 1 + 4 * odd))), dtypes.float32)

# **** Elementary math functions over LaneExpr ****

LOG2E, BIG = 1 / math.log(2), 1.5 * 2**23

def poly(x:LaneExpr, *cs:float) -> LaneExpr:
  y = x * cs[0] + cs[1]
  for c in cs[2:]: y = y * x + c
  return y

def scale2(y:LaneExpr, t:LaneExpr) -> LaneExpr:
  return (y.bitcast(dtypes.int32) + (t.bitcast(dtypes.int32) << 23)).bitcast(dtypes.float32)

def recip(x:LaneExpr) -> LaneExpr:
  y = arecip(x)
  e = 1.0 - x * y
  return y * (e * e + e) + y

def recip_fast(x:LaneExpr) -> LaneExpr:
  y = arecip(x)
  return y * (1.0 - x * y) + y

def exp2(x:LaneExpr) -> LaneExpr:
  x = minimum(maximum(x,-127.0),128.0)
  t = x + BIG
  f = x - (t - BIG)
  return scale2(poly(f, 0.00132644537, 0.00967172533, 0.0555073619, 0.240222394, 0.693147004, 1.0), t)

def exp2_fast(x:LaneExpr) -> LaneExpr:
  t = x + BIG
  return scale2(poly(x - (t - BIG), 0.0551703423, 0.242620587, 0.693261921, 0.999927521), t)

def exp(x:LaneExpr) -> LaneExpr:
  x = minimum(maximum(x,-88.0),88.72)
  t = x * LOG2E + BIG
  r = x - (t - BIG) * math.log(2)
  return scale2(poly(r, 0.00831239857, 0.0418912806, 0.166671202, 0.499992251, 1.0, 1.0), t)

exp_fast = exp

def log2(x:LaneExpr) -> LaneExpr:
  i = x.bitcast(dtypes.int32)
  n = (i - 0x3f3504f3) >> 23
  f = (i - (n << 23)).bitcast(dtypes.float32) - 1.0
  p = poly(f, -0.145811826, 0.234042615, -0.248876914, 0.287098676, -0.360239625, 0.480923235, -0.721352816, 1.4426949)
  return p * f + n.cast(dtypes.float32)

RSQRT_POLY = (0.274292707, 0.314002633, 0.374999791, 0.499998182)
RSQRT_FAST_C0, RSQRT_FAST_C1 = 0x5f0b3892, 1.89099014875

def rsqrt_fast(x:LaneExpr) -> LaneExpr:
  # Kokosiński & Moroz (2024) SQRT_10-bits: ~8e-4 rel err, 4 compute ops
  y = (LConst(RSQRT_FAST_C0, dtypes.int32) - (x.bitcast(dtypes.int32) >> 1)).bitcast(dtypes.float32)
  return y * (RSQRT_FAST_C1 - (x * y) * y)

def _rsqrt(x:LaneExpr) -> tuple[LaneExpr, LaneExpr, LaneExpr]:
  y = (LConst(0x5f3759df, dtypes.int32) - (x.bitcast(dtypes.int32) >> 1)).bitcast(dtypes.float32)
  q = x * y
  e = 1.0 - q * y
  return y, q, poly(e, *RSQRT_POLY) * e

def rsqrt(x:LaneExpr) -> LaneExpr: y, _, p = _rsqrt(x); return y * p + y
def sqrt(x:LaneExpr) -> LaneExpr: _, q, p = _rsqrt(x); return q * p + q

def sigmoid(x:LaneExpr) -> LaneExpr: return recip(exp(x * -1.0) + 1.0)
def silu(x:LaneExpr) -> LaneExpr: return x * sigmoid(x)
def gelu(x:LaneExpr) -> LaneExpr:
  k = math.sqrt(8 / math.pi)
  return x * sigmoid((x * x * (0.044715 * k) + k) * x)

def tanh(x:LaneExpr) -> LaneExpr:
  u = minimum(maximum(x * -2.0,-20.0),20.0)
  t = u * LOG2E + BIG
  r = u - (t - BIG) * math.log(2)
  s = scale2(LConst(1.0, dtypes.float32), t)
  e = s * (poly(r, 0.00833809469, 0.0418736599, 0.166668326, 0.49999395, 1.0) * r) + (s - 1.0)
  return e * -1.0 * recip(e + 2.0)

# Minimax L-inf 6-piece Lut16ToFp32 tables (fit in quantized FP16 space)
TANH_LUT = ((0.92431640625, 0.59912109375, 0.287109375, 0.11773681640625, 0.0310211181640625, 0.0),
            (0.00702667236328125, 0.1741943359375, 0.48193359375, 0.73193359375, 0.90576171875, 1.0))
SIG_LUT  = ((0.244873046875, 0.2171630859375, 0.1729736328125, 0.12646484375, 0.05059814453125, 0.0),
            (0.0004916191101074219, 0.0150909423828125, 0.0595703125, 0.1292724609375, 0.290283203125, 0.5))
SILU_LUT = ((0.1224365234375, 0.339599609375, 0.49072265625, 0.5703125, 0.58349609375, 0.5),
            (-0.007526397705078125, -0.11444091796875, -0.26318359375, -0.380615234375, -0.399169921875, 0.0))
GELU_LUT = ((0.19140625, 0.4912109375, 0.6171875, 0.609375, 0.54150390625, 0.5),
            (-0.0115814208984375, -0.1566162109375, -0.27734375, -0.262939453125, -0.1239013671875, 0.0))

def tanh_fast(x:LaneExpr) -> LaneExpr: return lut6(x, *TANH_LUT, cut=3, odd=True)
def sigmoid_fast(x:LaneExpr) -> LaneExpr: return lut6(x, *SIG_LUT, cut=4, odd=True) + 0.5
def silu_fast(x:LaneExpr) -> LaneExpr: return x * 0.5 + lut6(x, *SILU_LUT, cut=4, odd=False)
def gelu_fast(x:LaneExpr) -> LaneExpr: return x * 0.5 + lut6(x, *GELU_LUT, cut=3, odd=False)

_UNARY_MATH: dict[str, Callable[[LaneExpr], LaneExpr]] = {
  "recip": recip, "recip_fast": arecip, "exp": exp, "exp_fast": exp_fast, "exp2": exp2, "exp2_fast": exp2_fast,
  "log2": log2, "sqrt": sqrt, "rsqrt": rsqrt, "rsqrt_fast": rsqrt_fast,
  "sigmoid": sigmoid, "sigmoid_fast": sigmoid_fast, "tanh": tanh, "tanh_fast": tanh_fast,
  "silu": silu, "silu_fast": silu_fast, "gelu": gelu, "gelu_fast": gelu_fast,
}

# **** SFPLOADMACRO resource contracts (open_lregs, fixed clobbered LRegs) ****

_LUT6 = frozenset({0, 1, 2, 3, 4, 5, 6})
SFPU_MACRO_OPS: dict[str, tuple[int, frozenset[int]]] = {
  "recip_fast":   (1, frozenset({16})),
  "tanh_fast":    (0, _LUT6 | {16}),
  "sigmoid_fast": (0, _LUT6 | {12, 16}),
  "silu_fast":    (0, _LUT6 | {7, 12, 16}),
  "gelu_fast":    (0, _LUT6 | {7, 12, 16}),
  "exp_fast":     (4, frozenset({12, 13, 14, 16})),
  "exp2_fast":    (4, frozenset({12, 13, 14, 16})),
}

def expand_lane(root:LaneExpr) -> LaneExpr:
  """Expand named elementary math LUnary ops before use-counting & SFPMAD fusion."""
  memo: dict[LaneExpr, LaneExpr] = {}
  def go(u:LaneExpr) -> LaneExpr:
    if u in memo: return memo[u]
    if isinstance(u, LUnary):
      x = go(u.x)
      res: LaneExpr = go(_UNARY_MATH[u.op](x)) if dtypes.is_float(u.dtype) and u.op in _UNARY_MATH else LUnary(u.op, x, u.dtype)
    elif isinstance(u, LBinary): res = LBinary(u.op, go(u.a), go(u.b), u.dtype)
    elif isinstance(u, LWhere): res = LWhere(go(u.cond), go(u.t), go(u.f), u.dtype)
    elif isinstance(u, LCast): res = LCast(go(u.x), u.dtype, u.bitcast)
    elif isinstance(u, LSf): res = LSf(u.op, tuple(go(a) for a in u.args), u.dtype)
    else: res = u
    memo[u] = res
    return res
  return go(root)

# **** Virtual-register IR & selector ****

@dataclass(eq=False)
class Val:
  name: str
  const: int|None = None
  reg: int|None = None

@dataclass(eq=False)
class Ins:
  emit: Callable[..., Sequence[tt.Tensix]]
  outs: list[Val]
  src: list[Val]
  tied: bool = False
  pins: tuple[int, ...]|None = None
  clobbers: frozenset[int] = frozenset()
  swap: int = 0
  vd: tuple[int, ...] = ()

FIXED = {0: tt.LReg.ZERO, 0x3f800000: tt.LReg.ONE, 0xbf800000: tt.LReg.NEG_ONE}
FMT = {dtypes.float32: tt.SfpuFormat.FP32, dtypes.bfloat16: tt.SfpuFormat.BF16,
       dtypes.float16: tt.SfpuFormat.FP16, dtypes.int32: tt.SfpuFormat.INT32}

def bits(v, dtype:DType) -> int:
  return struct.unpack("<I", struct.pack("<f", float(v)))[0] if dtypes.is_float(dtype) else int(v) & 0xffffffff

def loadi(reg:int, v:int) -> list[tt.Tensix]:
  M = tt.LoadImm
  v &= 0xffffffff
  if v & 0xffff == 0: return [tt.SFPLOADI(lreg=reg, mode=M.FLOATB, imm=v >> 16)]
  if v <= 0xffff: return [tt.SFPLOADI(lreg=reg, mode=M.USHORT, imm=v)]
  if v >= 0xffff8000: return [tt.SFPLOADI(lreg=reg, mode=M.SHORT, imm=v & 0xffff)]
  return [tt.SFPLOADI(lreg=reg, mode=M.UPPER, imm=v >> 16), tt.SFPLOADI(lreg=reg, mode=M.LOWER, imm=v & 0xffff)]

def mov(d:int, s:int, neg:bool=False) -> list[tt.Tensix]:
  return [] if d == s and not neg else [tt.SFPMOV(src=s, dest=d, mode=int(neg))]

def _const_val(u:LaneExpr) -> float|int|bool|None:
  while isinstance(u, LCast) and not u.bitcast: u = u.x
  return u.val if isinstance(u, LConst) else None

def _is_const(u:LaneExpr, v:float|int) -> bool:
  cv = _const_val(u)
  return cv is not None and cv == v

def _nonneg_int(u:LaneExpr) -> bool:
  if isinstance(u, LConst) and not isinstance(u.val, float): return int(u.val) >= 0
  if isinstance(u, LSf) and u.op == "lane": return True
  return False

def _zeros(a:LaneExpr, b:LaneExpr) -> tuple[LaneExpr, LaneExpr]:
  """SFPGT orders bits, so it finds -0.0 < 0.0. Only that one pair is wrong. Rule it out."""
  u, v = _const_val(a), _const_val(b)
  if u is None and v is None:
    # Adding a nonzero constant never gives -0.0, and a magnitude has no sign.
    plus = isinstance(a, LBinary) and a.op in ("add","sub") and any(_const_val(x) for x in (a.a, a.b)) or isinstance(a, LSf) and a.op == "abs"
    return (a if plus else a + 0.0), b
  if u == 0: a = LConst(0.0, a.dtype)
  if v == 0: b = LConst(-0.0, b.dtype)
  return a, b

class Select:
  def __init__(self, addrs:Sequence[int], formats:Sequence[tt.SfpuFormat]):
    self.addrs, self.formats = addrs, formats
    self.code: list[Ins] = []
    self.memo: dict[LaneExpr, Val] = {}
    self.consts: dict[int, Val] = {}
    self.held: dict[int, Val] = {}
    self.lane: Val|None = None
    self.table: dict[int, int] = {}
    self.loads: set[tuple[int, int]] = set()
    self.uses: dict[LaneExpr, int] = {}
    self.groups: dict[tuple[LaneExpr, ...], list[Val]] = {}

  def const(self, v:int) -> Val:
    v &= 0xffffffff
    if v not in self.consts: self.consts[v] = Val(f"{v:#x}", v, int(FIXED[v]) if v in FIXED else None)
    return self.consts[v]

  def add(self, name:str, emit, *src:Val, **kw) -> Val:
    self.code.append(Ins(emit, [out := Val(name)], list(src), **kw))
    return out

  def mad(self, a:Val, b:Val, c:Val, mode:int=0) -> Val:
    return self.add("mad", lambda d, x, y, z: [tt.SFPMAD(a=x, b=y, c=z, dest=d, mode=mode)], a, b, c)

  def copy(self, v:Val) -> Val: return self.add(v.name, lambda d, s: mov(d, s), v)
  def two(self, name:str, word:Callable[[int, int], tt.Tensix], a:Val, b:Val) -> Val:
    return self.add(name, lambda d, x, y: [word(d, y)], a, b, tied=True)

  def cond(self, c:LaneExpr, neg:bool=False) -> list[list[tuple[LBinary, bool]]]:
    if isinstance(c, LConst): return [[]] if bool(c.val) != neg else []
    if isinstance(c, LUnary) and c.op == "not": return self.cond(c.x, not neg)
    if isinstance(c, LBinary) and c.op in ("and", "or"):
      x, y = self.cond(c.a, neg), self.cond(c.b, neg)
      return x + y if (c.op == "or") != neg else [p + q for p in x for q in y]
    if isinstance(c, LWhere):
      return [p + q for n, x in ((False, c.t), (True, c.f)) for p in self.cond(c.cond, n) for q in self.cond(x, neg)]
    if isinstance(c, LBinary) and c.op in ("ne", "eq", "xor") and c.a.dtype is dtypes.bool:
      same = (c.op == "eq") != neg
      return [p + q for n in (False, True) for p in self.cond(c.a, n) for q in self.cond(c.b, n if same else not n)]
    if isinstance(c, LCast) and c.x.dtype is not dtypes.bool: return self.cond(c.x != 0, neg)
    if not (isinstance(c, LBinary) and c.op in ("ne", "eq", "lt")): raise SFPUError(f"no SFPU condition for {c}")
    return [[(c, neg)]]

  def test(self, c:LBinary, neg:bool) -> tuple[Callable[..., tt.Tensix], list[Val], int|None]:
    a, b = c.a, c.b
    if c.op == "lt":
      if dtypes.is_float(a.dtype): a, b = _zeros(a, b)
      x, y = (self(a), self(b)) if dtypes.is_float(a.dtype) else self.ordered(a, b)[:2]
      return (lambda x, y: (tt.SFPLE if neg else tt.SFPGT)(src=x, dest=y, mode=1)), [x, y], 1
    x, y, flt = self(a), self(b), dtypes.is_float(a.dtype)
    if x.const is not None: x, y = y, x
    if y.const == 0:
      x = self.add("abs", lambda d, s: [tt.SFPSETSGN(src=s, dest=d, mode=1)], x) if flt else x
    else:
      if flt and y.const is None: x, y = (self.mad(self.const(0x3f800000), v, self.const(0)) for v in (x, y))
      x = self.two("xor", lambda d, y: tt.SFPXOR(src=y, dest=d), x, y)
    return (lambda x: tt.SFPSETCC(src=x, mode=2 if (c.op == "ne") != neg else 6)), [x], None

  def where(self, c:LaneExpr, t:Val, f:Val) -> Val:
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
        return [tt.SFPENCC(imm=1, mode=2), *(w(*r[at_]) for w, at_ in words), *mov(d, r[1]), tt.SFPENCC(imm=0, mode=2)]
      f = self.add("where", emit, *src, tied=True, vd=tuple(vd)) if terms else t
    return f

  def ordered(self, a:LaneExpr, b:LaneExpr) -> tuple[Val, Val, bool]:
    def signmag(x:LaneExpr) -> Val:
      if (v := self(x)).const is not None: return self.const(v.const if v.const < (1 << 31) else (1 << 31) | (-v.const & 0x7fffffff))
      return self.add("signmag", lambda d, s: [tt.SFPCAST(src=s, dest=d, mode=3)], v)
    if _nonneg_int(a) or _nonneg_int(b): return self(a), self(b), False
    return signmag(a), signmag(b), True

  def minmax(self, a:LaneExpr, b:LaneExpr, big:bool) -> Val:
    x, y, conv = (self(a), self(b), False) if dtypes.is_float(a.dtype) else self.ordered(a, b)
    if x.const is not None: x, y = y, x
    def emit(d:int, _:int, y:int) -> list[tt.Tensix]:
      return [tt.SFPENCC(imm=1, mode=2), tt.SFPGT(src=d, dest=y, mode=1) if big else tt.SFPGT(src=y, dest=d, mode=1),
              *mov(d, y), tt.SFPENCC(imm=0, mode=2)]
    r = self.add("max" if big else "min", emit, x, y, tied=True, swap=9 if big else 1)
    return self.add("int", lambda d, s: [tt.SFPCAST(src=s, dest=d, mode=3)], r) if conv else r

  def __call__(self, u:LaneExpr) -> Val:
    if u not in self.memo: self.memo[u] = self.select(u)
    return self.memo[u]

  def select(self, u:LaneExpr) -> Val:
    flt = dtypes.is_float(u.dtype)
    if isinstance(u, LConst): return self.const(bits(u.val, u.dtype))
    if isinstance(u, LParam):
      self.loads.add((u.slot, 0))
      return self.add(f"x{u.slot}", lambda d, slot=u.slot: [tt.SFPLOAD(lreg=d, format=self.formats[slot], addr=self.addrs[slot])])
    if isinstance(u, LCast):
      if u.bitcast: return self(u.x)
      if isinstance(u.x, LConst): return self.const(bits(u.x.val, u.dtype))
      if flt and dtypes.is_float(u.x.dtype): return self(u.x)
      if flt and u.x.dtype is dtypes.int32:
        return self.add("float", lambda d, a: [tt.SFPCAST(src=a, dest=d, mode=3), tt.SFPCAST(src=d, dest=d, mode=0)], self(u.x))
      if u.x.dtype is dtypes.bool: return self.where(u.x, self.const(bits(1, u.dtype)), self.const(0))
      if u.dtype is dtypes.int32 and dtypes.is_float(u.x.dtype):
        def trunc(d:int, e:int, x:int) -> list[tt.Tensix]:
          return [tt.SFPMOV(src=tt.LReg.ZERO, dest=d), tt.SFPENCC(imm=1, mode=2), tt.SFPEXEXP(src=x, dest=e, mode=10),
                  tt.SFPEXMAN(src=x, dest=d), tt.SFPIADD(imm=-23 & 0xfff, src=e, dest=e, mode=5), tt.SFPSHFT(src=e, dest=d),
                  tt.SFPSETCC(src=x), tt.SFPIADD(src=tt.LReg.ZERO, dest=d, mode=6), tt.SFPENCC(imm=0, mode=2)]
        self.code.append(Ins(trunc, [out := Val("int"), Val("exponent")], [self(u.x)]))
        return out
      raise SFPUError(f"no SFPU cast from {u.x.dtype} to {u.dtype}")
    if isinstance(u, LWhere): return self.where(u.cond, self(u.t), self(u.f))
    if isinstance(u, LUnary):
      if u.op == "stoch_round":
        return self.add(u.op, lambda d, a: [tt.SFP_STOCH_RND(rounding=1, b=9, src=a, dest=d, mode=int(u.dtype is dtypes.bf16))], self(u.x))
      if u.op == "neg":
        if flt: return self.add("neg", lambda d, a: mov(d, a, True), self(u.x))
        return self.two("neg", lambda d, y: tt.SFPIADD(src=y, dest=d, mode=6), self(u.x), self.const(0))
      if u.op == "not" and u.dtype is dtypes.int32:
        return self.two("not", lambda d, y: tt.SFPXOR(src=y, dest=d), self(u.x), self.const(0xffffffff))
      if flt and (fn := _UNARY_MATH.get(u.op)) is not None:
        return self(fn(u.x))
      if u.op == "trunc":
        return self(u.x.cast(dtypes.int32).cast(u.dtype)) if flt else self(u.x)
      raise SFPUError(f"no SFPU unary op {u.op} of {u.dtype}")
    if isinstance(u, LBinary):
      if u.op in ("max", "min"): return self.minmax(u.a, u.b, u.op == "max")
      if u.op in ("lt", "eq", "ne") and u.dtype is dtypes.bool: return self.where(u, self.const(1), self.const(0))
      if flt and u.op in ("add", "sub"):
        def product(m:LaneExpr, neg:int=0) -> tuple[LaneExpr, LaneExpr, int]|None:
          if isinstance(m, LUnary) and m.op == "neg" and self.uses.get(m, 0) == 1: return product(m.x, neg ^ 1)
          if not (isinstance(m, LBinary) and m.op == "mul") or m in self.memo or self.uses.get(m, 0) != 1: return None
          if _is_const(m.b, -1.0) and (inner := product(m.a, neg ^ 1)) is not None: return inner
          return m.a, m.b, neg
        sub = 2 if u.op == "sub" else 0
        for m, c, mode in ((u.a, u.b, sub), (u.b, u.a, sub // 2)):
          if (p := product(m)) is None: continue
          if isinstance(c, LUnary) and c.op == "neg": c, mode = c.x, mode ^ 2
          elif isinstance(c, LBinary) and c.op == "mul" and _is_const(c.b, -1.0): c, mode = c.a, mode ^ 2
          if isinstance(c, LBinary) and c.op == "add" and all(isinstance(x, LParam) or (isinstance(x, LSf) and x.op == "at") for x in p[:2]):
            self(c)
          return self.mad(self(p[0]), self(p[1]), self(c), mode ^ p[2])
        return self.mad(self.const(0x3f800000), self(u.a), self(u.b), sub)
      if flt and u.op == "mul": return self.mad(self(u.a), self(u.b), self.const(0))
      if u.dtype is dtypes.int32:
        if u.op == "mul" and _is_const(u.b, -1):
          return self.two("neg", lambda d, y: tt.SFPIADD(src=y, dest=d, mode=6), self(u.a), self.const(0))
        by = _const_val(u.b) if u.op in ("add", "sub", "mul") else None
        if u.op == "mul" and isinstance(by, int) and by > 0 and by.bit_count() == 1:
          return self(u.a << (by.bit_length() - 1))
        if isinstance(by, int) and u.op != "mul" and -2048 <= (n := by if u.op == "add" else -by) < 2048:
          return self.add("iadd", lambda d, a, n=n: [tt.SFPIADD(imm=n & 0xfff, src=a, dest=d, mode=5)], self(u.a))
        if u.op == "add": return self.two("iadd", lambda d, y: tt.SFPIADD(src=y, dest=d, mode=4), self(u.a), self(u.b))
        if u.op == "sub": return self.two("isub", lambda d, y: tt.SFPIADD(src=y, dest=d, mode=6), self(u.b), self(u.a))
        if u.op in (wmap := {"and": tt.SFPAND, "or": tt.SFPOR, "xor": tt.SFPXOR}):
          wcls = wmap[u.op]
          return self.two(u.op, lambda d, y, wcls=wcls: wcls(src=y, dest=d), self(u.a), self(u.b))
        if u.op in ("shl", "shr") and (sh := self(u.b)).const is not None:
          n12 = (sh.const if u.op == "shl" else -sh.const) & 0xfff
          m = 5 if u.op == "shl" else 7
          return self.add("shift", lambda d, a, n12=n12, m=m: [tt.SFPSHFT(imm=n12, src=a, dest=d, mode=m)], self(u.a))
      raise SFPUError(f"no SFPU binary op {u.op} of {u.dtype}")
    if isinstance(u, LSf):
      s = u.args
      if u.op == "at":
        p, on = s[0], int(s[1].val)
        assert isinstance(p, LParam)
        self.loads.add((p.slot, on))
        return self.add(f"x{p.slot}", lambda d, slot=p.slot, on=on: [tt.SFPLOAD(lreg=d, format=self.formats[slot], addr=self.addrs[slot] + on)])
      if u.op == "lreg":
        n = int(s[0].val)
        return self.held.setdefault(n, Val(f"lreg({n})", reg=n))
      if u.op == "lane":
        if self.lane is None: self.lane = Val("lane")
        return self.lane
      if u.op == "ror8": return self.add("ror8", lambda d, a: [tt.SFPSHFT2(src=a, dest=d, mode=3)], self(s[0]))
      if u.op == "arecip": return self.add("arecip", lambda d, a: [tt.SFPARECIP(src=a, dest=d)], self(s[0]))
      if u.op == "exexp": return self.add("exexp", lambda d, a: [tt.SFPEXEXP(src=a, dest=d)], self(s[0]))
      if u.op == "exman": return self.add("exman", lambda d, a: [tt.SFPEXMAN(src=a, dest=d)], self(s[0]))
      if u.op == "abs": return self.add("abs", lambda d, a: [tt.SFPSETSGN(src=a, dest=d, mode=1)], self(s[0]))
      if u.op == "setexp":
        e = int(s[1].val)
        return self.add("setexp", lambda d, a, e=e: [tt.SFPSETEXP(imm=e, src=a, dest=d, mode=1)], self(s[0]))
      if u.op == "lut":
        regs, mode = dict(zip((0, 1, 2, 4, 5, 6), (int(x.val) for x in s[1:7]))), int(s[7].val)
        if self.table not in ({}, regs): raise SFPUError("two lut6 tables in one expression, the LRegs hold one")
        self.table = regs
        self.code.append(Ins(lambda *_, mode=mode: [tt.SFPLUTFP32(dest=3 | (mode << 12), mode=mode)], [out := Val("lut")], [self(s[0])], pins=(3,)))
        return out
      if u.op == "transpose":
        key, i = s[:-1], int(s[-1].val)
        if key not in self.groups:
          xs = [self(x) for x in key]
          xs = [self.copy(x) if x in xs[:j] else x for j, x in enumerate(xs)]
          outs = [Val(f"t{j}") for j in range(len(xs))]
          self.code.append(Ins(lambda *_: [tt.SFPTRANSP()], outs, xs, pins=tuple(range(len(xs))), clobbers=frozenset(range(len(xs), 8))))
          self.groups[key] = outs
        return self.groups[key][i]
    raise SFPUError(f"no SFPU instruction for {u}")

  def run(self, body:LaneExpr) -> Val:
    body = expand_lane(body)
    self.uses.clear(); self.groups.clear()
    for u in iter_lane(body):
      children = ((u.x,) if isinstance(u, (LUnary, LCast)) else (u.a, u.b) if isinstance(u, LBinary) else
                  (u.cond, u.t, u.f) if isinstance(u, LWhere) else u.args if isinstance(u, LSf) else ())
      for c in children: self.uses[c] = self.uses.get(c, 0) + 1
    return self(body)

# **** Linear-scan LReg allocator (exact parity with compiler/lregs.py) ****

def allocate(code:list[Ins], resident:list[Val], base:dict[Val, int]) -> tuple[list[tt.Tensix], list[int]]|None:
  last: dict[Val, int] = {}
  for i, ins in enumerate(code):
    for v in ins.src: last[v] = i
  born = {v: i for i, ins in enumerate(code) for v in ins.outs}
  avoid: dict[Val, set[int]] = {v: set() for v in born}
  want: dict[Val, int] = {}
  for i, ins in enumerate(code):
    for p, v in zip(ins.pins or (), ins.src): want.setdefault(v, p)
    if ins.tied and ins.outs[0] in want and last.get(ins.src[0]) == i: want.setdefault(ins.src[0], want[ins.outs[0]])
    if ins.pins:
      for v, b in born.items():
        if b < i < last.get(v, b): avoid[v] |= ins.clobbers | set(ins.pins)
  reg, free = dict(base), set(range(8)) - set(base.values())
  for v in resident:
    apart = sorted(free - {r for ins in code if ins.pins for r in (*ins.pins, *ins.clobbers)}, reverse=True)
    if not apart: return None
    reg[v] = apart[0]; free.discard(apart[0])
  out: list[tt.Tensix] = []
  for i, ins in enumerate(code):
    dying = {v for v in ins.src if last[v] == i and v not in resident and v not in base}
    if ins.pins is not None:
      at_ = {v: reg[v] for v in ins.src}
      for p, v in zip(ins.pins, ins.src):
        if at_[v] == p: continue
        if (other := next((o for o in ins.src if at_[o] == p), None)) is not None and at_[v] < 8 and v in dying:
          out.append(tt.SFPSWAP(src=at_[v], dest=p, mode=0))
          at_[other] = at_[v]
        elif other is None: out += mov(p, at_[v])
        else: return None
        at_[v] = p
      if any(v not in dying and reg[v] in ins.pins for v in ins.src): return None
      for v in dying: free.add(reg[v])
      for p, v in zip(ins.pins, ins.outs): reg[v] = p
      free -= set(ins.pins)
      out += ins.emit()
    else:
      srcs = [reg[v] for v in ins.src]
      pick = None
      if ins.tied and ins.src[0] in dying and reg[ins.src[0]] not in avoid[ins.outs[0]] and ins.src.count(ins.src[0]) == 1:
        pick = srcs[0]
      for v in dying: free.add(reg[v])
      if ins.outs:
        d, early = ins.outs[0], set(srcs) if len(ins.outs) > 1 else set()
        ok = free - avoid[d] - (set(srcs[1:]) if ins.tied else early)
        if pick is None:
          if not ok: return None
          pick = want[d] if want.get(d) in ok else min(ok, key=lambda r: (r in want.values(), r))
        if ins.tied: out += mov(pick, srcs[0])
        reg[d] = pick; free.discard(pick)
        if len(ins.outs) - 1 > len(tmp := sorted(free - early)): return None
        for v, r in zip(ins.outs[1:], tmp): reg[v] = r
        if ins.swap and (srcs[1] >= 8 or ins.src[1] in dying): out.append(tt.SFPSWAP(src=srcs[1], dest=pick, mode=ins.swap))
        else: out += ins.emit(pick, *(reg[v] for v in ins.outs[1:]), *srcs)
      else: out += ins.emit(*srcs)
    for v in ins.outs:
      if v not in last: free.add(reg[v])
  return out, [reg[v] for v in resident]

@dataclass
class Compiled:
  setup: list[tt.Tensix]
  body: list[tt.Tensix]
  lane: int|None = None
  loads: set[tuple[int, int]] = field(default_factory=set)
  resident: frozenset[int] = frozenset()

def compile_sfpu(body:LaneExpr, addrs:Sequence[int], formats:Sequence[tt.SfpuFormat],
                 out_addrs:Sequence[int], out_format:tt.SfpuFormat, *, avoid:frozenset[int]=frozenset(),
                 prefer_interleave:bool=False) -> Compiled:
  sel = Select(addrs, formats)
  res = sel.run(body)
  held = {v: n for n, v in sel.held.items()}
  if res in held and held[res] >= 12: res = sel.copy(res)
  reserved = set(held.values()) | set(avoid)
  for ins in sel.code:
    if ins.pins and (lost := sorted({*reserved, *sel.table} & {*ins.pins, *ins.clobbers})):
      what = "transpose writes all of LReg 0 to 7" if len(ins.pins) > 1 else "lut6 takes LReg 3"
      raise SFPUError(f"a {what}, also LReg {lost[0]}, which this kernel holds live")
  if lost := sorted(reserved & set(sel.table)):
    raise SFPUError(f"a lut6 table needs LReg {lost[0]}, which this kernel holds live")
  code = [*sel.code, Ins(lambda a: [tt.SFPSTORE(lreg=a, format=out_format, addr=x) for x in out_addrs], [], [res])]
  count = {v: sum(ins.src.count(v) for ins in code) for v in sel.consts.values()}
  consts = sorted((v for v, n in count.items() if n and v.reg is None), key=lambda v: (v is res, -count[v]))
  free_c = [] if 0 in reserved else [r for r in (12, 13, 14) if r not in reserved]
  cregs = dict(zip((v for v in consts if v is not res and not any(ins.src[i] is v for ins in code for i in ins.vd)), free_c))
  base = ({v: v.reg for v in sel.consts.values() if v.reg is not None} | cregs | held |
          {Val(f"avoid{r}"): r for r in avoid if r < 8 and r not in held.values()} |
          {Val(f"table{r}"): r for r in sel.table})
  setup = [w for v in cregs for w in (*loadi(0, v.const or 0), tt.SFPCONFIG(target=base[v]))]
  if setup: setup.append(tt.SFPNOP())
  setup += [w for r, v in sel.table.items() for w in loadi(r, v)]
  rest = [v for v in consts if v not in cregs]
  def _est_1way(ws:list[tt.Tensix]) -> int:
    # 1 cycle per instruction + 1 extra bubble when a 2-cycle MAD writes an LReg read by the very next op
    cyc, prev_mad = 0, 0
    for w in tt.insert_sfp_nops(ws, cyclic=True):
      cyc += 1
      if prev_mad and (prev_mad & sum(1 << r for r in _word_lregs(w))): cyc += 1
      prev_mad = w.lreg_late_writes
    return cyc

  def _compile_k(k:int) -> Compiled|None:
    code_k: list[Ins] = []
    for ins in code:
      sub = {v: Val(v.name) for v in rest[k:] if v in ins.src}
      code_k += [Ins(lambda d, c=v.const: loadi(d, c or 0), [n], []) for v, n in sub.items()]
      code_k.append(Ins(ins.emit, ins.outs, [sub.get(v, v) for v in ins.src], ins.tied, ins.pins, ins.clobbers, ins.swap))
    lane_ = [] if sel.lane is None else [sel.lane]
    if (fit := allocate(code_k, [*lane_, *rest[:k]], base)) is None: return None
    words, regs = fit
    return Compiled([*setup, *(w for r, v in zip(regs[len(lane_):], rest[:k]) for w in loadi(r, v.const or 0))],
                    words, regs[0] if lane_ else None, sel.loads, frozenset(regs[len(lane_):]))

  best_1way: Compiled|None = None
  for k in range(len(rest), -1, -1):
    if (best_1way := _compile_k(k)) is not None: break
  if best_1way is not None:
    if prefer_interleave and sel.lane is None and not sel.table:
      if interleave2(best_1way, avoid=avoid | frozenset(held.values())) is not None: return best_1way
      c1 = _est_1way(best_1way.body)
      open_n = 8 - len(reserved & set(range(8)))
      for k in range(min(len(rest) - 1, max(0, open_n - 4)), -1, -1):
        if (cand := _compile_k(k)) is not None and (ilv := interleave2(cand, avoid=avoid | frozenset(held.values()))) is not None:
          if len(ilv) // 2 < c1: return cand
          break
    return best_1way
  live, peak = set[Val](), list[str]()
  for ins in reversed(code):
    live = (live - set(ins.outs)) | {v for v in ins.src if v not in base}
    if len(live) > len(peak): peak = [v.name for v in live]
  n = 8 - len((reserved & set(range(8))) | set(sel.table))
  raise SFPUError(f"SFPU: {len(peak)} values live at once in {n} open LRegs ({', '.join(peak)}). Nothing is spilled for you: store some to Dst")

# **** Automatic 2-way LReg interleaving (hides 2-cycle SFPMAD bubbles without touching `avoid`) ****

_NO_INTERLEAVE = frozenset({
  tt.TensixOp.SFPENCC, tt.TensixOp.SFPSETCC, tt.TensixOp.SFPPUSHC, tt.TensixOp.SFPPOPC, tt.TensixOp.SFPCOMPC,
  tt.TensixOp.SFPGT, tt.TensixOp.SFPLE, tt.TensixOp.SFPLZ, tt.TensixOp.SFPLUTFP32, tt.TensixOp.SFPLUT,
  tt.TensixOp.SFPTRANSP, tt.TensixOp.SFPLOADMACRO, tt.TensixOp.SFPCONFIG,
})

def _word_lregs(w:tt.Tensix) -> set[int]:
  rs: set[int] = set()
  if isinstance(w, (tt.SfpuMem, tt.SfpuLoadImm)): rs.add(int(w.lreg))
  elif isinstance(w, tt.SfpuMad): rs.update((int(w.a), int(w.b), int(w.c), int(w.dest)))
  elif isinstance(w, tt.SfpuImm16): rs.add(int(w.dest))
  elif isinstance(w, tt.SfpuAlu):
    rs.update((int(w.src), int(w.dest)))
    if w.op in (tt.TensixOp.SFPAND, tt.TensixOp.SFPOR, tt.TensixOp.SFPARECIP) and (w.mode & 1): rs.add(w.imm & 15)
  elif isinstance(w, tt.SfpuCast): rs.update((int(w.src), int(w.dest)))
  elif isinstance(w, tt.SfpuStochRnd): rs.update((int(w.b), int(w.src), int(w.dest)))
  return {r for r in rs if r < 8}

def _remap_word(w:tt.Tensix, rmap:dict[int, int], d_addr:int) -> tt.Tensix|None:
  m = lambda r: rmap.get(int(r), int(r))
  if w.op is tt.TensixOp.SFPNOP: return w
  if isinstance(w, tt.SfpuMem): return w.replace(lreg=m(w.lreg), addr=(w.addr + d_addr) & 1023)
  if isinstance(w, tt.SfpuLoadImm): return w.replace(lreg=m(w.lreg))
  if isinstance(w, tt.SfpuMad): return w.replace(a=m(w.a), b=m(w.b), c=m(w.c), dest=m(w.dest))
  if isinstance(w, tt.SfpuImm16): return w.replace(dest=m(w.dest))
  if isinstance(w, tt.SfpuAlu):
    imm = (w.imm & ~15) | m(w.imm & 15) if w.op in (tt.TensixOp.SFPAND, tt.TensixOp.SFPOR, tt.TensixOp.SFPARECIP) and (w.mode & 1) else w.imm
    return w.replace(imm=imm, src=m(w.src), dest=m(w.dest))
  if isinstance(w, tt.SfpuCast): return w.replace(src=m(w.src), dest=m(w.dest))
  if isinstance(w, tt.SfpuStochRnd): return w.replace(b=m(w.b), src=m(w.src), dest=m(w.dest))
  return None

def interleave2(sf:Compiled, *, avoid:frozenset[int]=frozenset(), d_addr:int=2) -> list[tt.Tensix]|None:
  """2-way LReg interleave `sf.body` when <=4 LRegs are used and disjoint partner LRegs exist outside `avoid`."""
  if sf.lane is not None or any(w.op in _NO_INTERLEAVE for w in sf.body): return None
  written = lregs_written(sf.body) & set(range(8))
  if not written or (written & sf.resident): return None
  used = set().union(*(_word_lregs(w) for w in sf.body)) - sf.resident
  free = [r for r in range(8) if r not in used and r not in sf.resident and r not in avoid]
  if len(written) > len(free): return None
  # Never evict a REPLAY-fitting loop out of the 32-slot hardware REPLAY buffer
  if 2 * len(sf.body) > tt.REPLAY_LEN + 1 and len(sf.body) <= tt.REPLAY_LEN + 1: return None
  # Read-only registers (e.g. scalar parameters) are shared by both iterations.
  rmap = dict(zip(sorted(written), free))
  out: list[tt.Tensix] = []
  for w in sf.body:
    wb = _remap_word(w, rmap, d_addr)
    if wb is None: return None
    out.extend((w, wb))
  return out

# **** Relocatable 100%-roofline SFPLOADMACRO builders (respecting `avoid`) ****

def _lm(seq:int, vd:int, addr:int) -> int:
  return int(tt.SFPLOADMACRO(lreg=(seq << 2) | (vd & 3), format=0, addr_mod=0, addr=addr | ((vd >> 2) & 1)))

def _lut_setup(lut:tuple[tuple[float, ...], tuple[float, ...]], with_half:bool=False) -> tuple[int, ...]:
  pre = [*loadi(0, bits(0.5, dtypes.float32)), tt.SFPCONFIG(target=12), tt.SFPNOP()] if with_half else []
  return tuple(int(w) for w in [*pre, *(w for r, v in lut6_regs(*lut).items() for w in loadi(r, v))])

def sfpu_macro_for(op:str, dst:View, avoid:frozenset[int]=frozenset(), thread:int=MATH) -> SfpMacro|None:
  """Return a 100%-roofline SfpMacro for standalone in-place `sfpu(dst, op(dst))` if free LRegs permit, else None."""
  if dst.dtype is not dtypes.float32 or op not in SFPU_MACRO_OPS or 0 in avoid: return None
  open_lregs, clobbers = SFPU_MACRO_OPS[op]
  if avoid & clobbers: return None
  free = [r for r in range(8) if r not in avoid and r not in clobbers]
  if len(free) < open_lregs: return None
  rows = int(dst.shape[-2])
  n_vecs = (int(dst.numel) // (rows * 16)) * (max(4, rows) // 2) if rows <= 16 else 0
  spec = LUnary(op, LParam(0, dst.dtype), dst.dtype)

  if op == "recip_fast":
    vd = free[0]
    return SfpMacro(dst, (dst,), (_lm(0, vd, 0),), (int(tt.SFPARECIP(src=0, dest=12, mode=0)),),
                    (SfpSeq(simple=(0, 0, 0x40), store=(1, 0x40)),), (), 0, thread, 1, spec)

  if op == "tanh_fast":
    return SfpMacro(dst, (dst,), (_lm(0, 3, 0),), (int(tt.SFPLUTFP32(dest=12, mode=6)),),
                    (SfpSeq(mad=(0, 0, 0x40), store=(2, 0x40)),), _lut_setup(TANH_LUT), 0, thread, 1, spec)

  if op == "sigmoid_fast":
    return SfpMacro(dst, (dst,), (_lm(0, 3, 0), int(tt.SFPLUTFP32(dest=3, mode=7)), int(tt.SFPNOP())),
                    (int(tt.SFPMAD(a=tt.LReg.ONE, b=0, c=12, dest=12, mode=0)),),
                    (SfpSeq(mad=(0, 2, 0xC0), store=(4, 0x40)),), _lut_setup(SIG_LUT, True), 0, thread, 1, spec)

  if op in ("silu_fast", "gelu_fast"):
    lut, mode = (SILU_LUT, 3) if op == "silu_fast" else (GELU_LUT, 2)
    return SfpMacro(dst, (dst,), (_lm(0, 3, 0), int(tt.SFPLUTFP32(dest=7, mode=mode)), int(tt.SFPNOP())),
                    (int(tt.SFPMAD(a=12, b=0, c=7, dest=12, mode=0)),),
                    (SfpSeq(mad=(0, 2, 0xC0), store=(4, 0x40)),), _lut_setup(lut, True), 0, thread, 1, spec)

  if op in ("exp_fast", "exp2_fast"):
    # Clamped Schraudolph (3c/32, safe down to -inf!) when full 16-row tiles (span=8) and L0 is free for SFPCONFIG
    if rows == 16 and n_vecs >= 8 and 0 not in avoid:
      regs = free[:4]
      A = (256.0 / math.log(2.0)) if op == "exp_fast" else 256.0
      B_C = 127.0 * 256.0 - 11.181640625
      lo_clamp = -87.9 if op == "exp_fast" else -126.9
      setup = tuple(int(w) for w in [
        *loadi(0, bits(A, dtypes.float32)), tt.SFPCONFIG(target=12),
        *loadi(0, bits(B_C, dtypes.float32)), tt.SFPCONFIG(target=13),
        *loadi(0, bits(lo_clamp, dtypes.float32)), tt.SFPCONFIG(target=14), tt.SFPNOP(),
      ])
      ws = tuple([w for i in range(8) for w in (_lm(1, regs[i % 4], 2 * i), int(tt.SFPNOP()))] +
                 [_lm(0, regs[i % 4], 2 * i) for i in range(8)])
      tmpls = (int(tt.SFPSWAP(imm=0, src=0, dest=14, mode=1)),
               int(tt.SFPMAD(a=12, b=0, c=13, dest=0, mode=0)),
               int(tt.SFP_STOCH_RND(rounding=0, imm=0, b=0, src=0, dest=0, mode=14)),
               int(tt.SFPSHFT(imm=15, src=0, dest=0, mode=1)))
      seqs = (SfpSeq(mad=(1, 0, 0x80), round=(2, 2, 0), simple=(3, 3, 0xC0), store=(4, 0x40)),
              SfpSeq(simple=(0, 0, 0), store=(2, 0)))
      return SfpMacro(dst, (dst,), ws, tmpls, seqs, setup, 0, thread, 8, spec)
  return None
