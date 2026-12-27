"""The SFPU: lane expressions, the math library built from them, and their lowering to LReg code.

A LaneExpr describes what one 32-bit lane computes. `compile_sfpu` turns it into SFPU words:
selection picks instructions over virtual registers, allocation maps them onto the eight LRegs,
and `interleave2` runs two row pairs through one body. SFPLOADMACRO sequences cover the fast approximations.
"""
from __future__ import annotations
import functools, math, struct
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from tinybh.autogen import tensix as tt
from tinybh.dtype import DType, dtypes

# **** Lane expressions ****

class SFPUError(NotImplementedError): pass

class LaneExpr:
  __slots__ = ()
  dtype: DType
  __hash__ = object.__hash__  # Lane DAGs are memoized by identity.

  def children(self) -> tuple[LaneExpr, ...]: return ()
  def _as_lane(self) -> LaneExpr: return self

  def _wrap(self, x, hint: DType | None = None) -> LaneExpr:
    dt = self.dtype if hint is None else hint
    if isinstance(x, LaneExpr): return x._as_lane()
    if isinstance(x, bool): return LConst(x, dtypes.bool)
    if isinstance(x, int): return LConst(x, dtypes.int32 if dtypes.is_int(dt) else dt)
    if isinstance(x, float): return LConst(x, dtypes.float32 if not dtypes.is_float(dt) else dt)
    raise TypeError(f"unsupported LaneExpr operand {type(x).__name__}")

  def _bin(self, op: str, o, *, flip: bool = False) -> LaneExpr:
    if not isinstance(o, (LaneExpr, bool, int, float)): return NotImplemented  # a Dst value takes over through its reflected operator
    a, b = _common(self._as_lane(), self._wrap(o, self.dtype))
    if flip: a, b = b, a
    return LBinary(op, a, b, dtypes.bool if op in ("lt", "eq", "ne") else a.dtype)

  def __bool__(self): raise TypeError("a lane expression has no Python truth value. Use where()")
  def __abs__(self): return LSf("abs", (self._as_lane(),), dtypes.float32)

  def __truediv__(self, other):
    x = self._as_lane()
    if not dtypes.is_float(x.dtype): raise TypeError("SFPU division requires a floating value")
    if type(other) in (int, float): return x * (1.0 / other)
    if not isinstance(other, LaneExpr): return NotImplemented
    return x * LUnary("recip", self._wrap(other, x.dtype).cast(dtypes.f32), dtypes.f32)

  def __rtruediv__(self, other):
    inv = LUnary("recip", self._as_lane().cast(dtypes.f32), dtypes.f32)
    return inv if type(other) in (int, float) and other == 1 else other * inv

  def stoch_round(self, dtype: DType) -> LaneExpr:
    if self.dtype is not dtypes.f32 or dtype not in (dtypes.f16, dtypes.bf16):
      raise TypeError("stoch_round requires F32 to F16 or BF16")
    return LUnary("stoch_round", self._as_lane(), dtype)

  def __neg__(self) -> LaneExpr:
    a = self._as_lane()
    return LUnary("neg", a, a.dtype)

  def __invert__(self) -> LaneExpr:
    a = self._as_lane()
    return LUnary("not", a, a.dtype)

  def _pair(op: str):
    return (lambda self, x: self._bin(op, x)), (lambda self, x: self._bin(op, x, flip=True))

  __add__, __radd__ = _pair("add")
  __sub__, __rsub__ = _pair("sub")
  __mul__, __rmul__ = _pair("mul")
  __and__, __rand__ = _pair("and")
  __or__, __ror__ = _pair("or")
  __xor__, __rxor__ = _pair("xor")
  __lt__, __gt__ = _pair("lt")
  def __le__(self, x): return NotImplemented if (p := self.__gt__(x)) is NotImplemented else ~p
  def __ge__(self, x): return NotImplemented if (p := self.__lt__(x)) is NotImplemented else ~p
  def __eq__(self, x): return self._bin("eq", x)  # type: ignore[override]
  def __ne__(self, x): return self._bin("ne", x)  # type: ignore[override]
  def __lshift__(self, x): return self._bin("shl", x)
  def __rshift__(self, x): return self._bin("shr", x)

  def cast(self, dtype: DType) -> LaneExpr:
    a = self._as_lane()
    return self if a.dtype is dtype else LCast(a, dtype, False)

  def bitcast(self, dtype: DType) -> LaneExpr:
    a = self._as_lane()
    return self if a.dtype is dtype else LCast(a, dtype, True)

  def trunc(self) -> LaneExpr:
    a = self._as_lane()
    return LUnary("trunc", a, a.dtype)

def _common(a: LaneExpr, b: LaneExpr) -> tuple[LaneExpr, LaneExpr]:
  if a.dtype is b.dtype: return a, b
  floats = [x.dtype for x in (a, b) if dtypes.is_float(x.dtype)]
  to = dtypes.f32 if len(floats) == 2 else floats[0] if floats else next(x.dtype for x in (a, b) if x.dtype is not dtypes.bool)
  return tuple(x if x.dtype is to else LCast(x, to) for x in (a, b))  # type: ignore[return-value]

@dataclass(frozen=True, slots=True, eq=False)
class LConst(LaneExpr):
  val: float | int | bool
  dtype: DType = dtypes.float32
  name: str = ""  # the author's name for it, which UIR prints in place of the value

  def __post_init__(self):
    # The SFPU holds a float constant as FP32, so that is its value: 1/127 and its nearest FP32 are one constant.
    if type(self.val) is float and math.isfinite(self.val): object.__setattr__(self, "val", struct.unpack("<f", struct.pack("<f", self.val))[0])

@dataclass(frozen=True, slots=True, eq=False)
class LParam(LaneExpr):
  slot: int
  dtype: DType = dtypes.float32
  name: str = ""

@dataclass(frozen=True, slots=True, eq=False)
class LUnary(LaneExpr):
  op: str
  x: LaneExpr
  dtype: DType
  def children(self) -> tuple[LaneExpr, ...]: return (self.x,)

@dataclass(frozen=True, slots=True, eq=False)
class LBinary(LaneExpr):
  op: str
  a: LaneExpr
  b: LaneExpr
  dtype: DType
  def children(self) -> tuple[LaneExpr, ...]: return (self.a, self.b)

@dataclass(frozen=True, slots=True, eq=False)
class LWhere(LaneExpr):
  cond: LaneExpr
  t: LaneExpr
  f: LaneExpr
  dtype: DType
  def children(self) -> tuple[LaneExpr, ...]: return (self.cond, self.t, self.f)

@dataclass(frozen=True, slots=True, eq=False)
class LCast(LaneExpr):
  x: LaneExpr
  dtype: DType
  bitcast: bool = False
  def children(self) -> tuple[LaneExpr, ...]: return (self.x,)

@dataclass(frozen=True, slots=True, eq=False)
class LSf(LaneExpr):
  op: str
  args: tuple[LaneExpr, ...]
  dtype: DType
  def children(self) -> tuple[LaneExpr, ...]: return self.args

def where(cond, t, f):
  if not isinstance(cond, LaneExpr) or cond.dtype is not dtypes.bool:
    raise TypeError("where requires a lane or index predicate")
  hint = next((v.dtype for v in (t, f) if isinstance(v, LaneExpr)), dtypes.f32 if any(type(v) is float for v in (t, f)) else dtypes.i32)
  a, b = _common(cond._wrap(t, hint), cond._wrap(f, hint))
  return LWhere(cond._as_lane(), a, b, a.dtype)

def _extreme(op: str, a, b):
  if isinstance(a, LaneExpr): return a._bin(op, b)
  if isinstance(b, LaneExpr): return b._bin(op, a, flip=True)
  return (max if op == "max" else min)(a, b)

def maximum(a, b): return _extreme("max", a, b)
def minimum(a, b): return _extreme("min", a, b)

def iter_lane(*roots: LaneExpr) -> list[LaneExpr]:
  order, seen = [], set()
  def walk(u: LaneExpr):
    if u in seen: return
    seen.add(u)
    for c in u.children(): walk(c)
    order.append(u)
  for root in roots: walk(root)
  return order

def map_lanes(roots: Sequence[LaneExpr], fn) -> list[LaneExpr]:
  """Rewrite several roots of one DAG bottom-up. A node the roots share stays shared."""
  memo: dict[LaneExpr, LaneExpr] = {}
  def go(u: LaneExpr) -> LaneExpr:
    if u in memo: return memo[u]
    orig, children = u, u.children()
    kids = tuple(map(go, children))
    if children and any(a is not b for a, b in zip(kids, children)):
      match u:
        case LUnary(op): u = LUnary(op, *kids, u.dtype)
        case LBinary(op): u = LBinary(op, *kids, u.dtype)
        case LWhere(): u = LWhere(*kids, u.dtype)
        case LCast(): u = LCast(*kids, u.dtype, u.bitcast)
        case LSf(op): u = LSf(op, kids, u.dtype)
    memo[orig] = fn(u, go)
    return memo[orig]
  return [go(root) for root in roots]

def map_lane(root: LaneExpr, fn) -> LaneExpr: return map_lanes((root,), fn)[0]

# **** SFPU intrinsics ****

def arecip(x: LaneExpr) -> LaneExpr: return LSf("arecip", (x._as_lane(),), dtypes.float32)
def exexp(x: LaneExpr) -> LaneExpr: return LSf("exexp", (x._as_lane(),), dtypes.int32)
def exman(x: LaneExpr) -> LaneExpr: return LSf("exman", (x._as_lane(),), dtypes.int32)
def setexp(x: LaneExpr, e: int) -> LaneExpr: return LSf("setexp", (x._as_lane(), LConst(e, dtypes.int32)), dtypes.float32)
def ror8(x: LaneExpr) -> LaneExpr:
  lx = x._as_lane()
  return LSf("ror8", (lx,), lx.dtype)

def transpose4(*xs: LaneExpr) -> tuple[LaneExpr, ...]:
  if len(xs) not in (4, 8): raise SFPUError("transpose4 takes 4 or 8 values")
  ls = tuple(x._as_lane() for x in xs)
  return tuple(LSf("transpose", (*ls, LConst(i, dtypes.int32)), x.dtype) for i, x in enumerate(ls))

def _bin_op(op: str, a: LaneExpr, b: LaneExpr) -> LaneExpr:
  return a + b if op == "add" else maximum(a, b) if op == "max" else LBinary(op, a, b, a.dtype)

def fold_cols(x: LaneExpr, op: str) -> LaneExpr:
  for n in (1, 2, 4): x = _bin_op(op, x, functools.reduce(lambda y, _: ror8(y), range(n), x))
  return x

def fold_rows(x: LaneExpr, op: str, rows: int = 4) -> LaneExpr:
  ts = transpose4(x, x, x, x)
  if rows <= 1: return ts[0]
  a, b, *cd = ts[:rows]
  if not cd: return _bin_op(op, a, b)
  return _bin_op(op, _bin_op(op, a, b), cd[0] if len(cd) == 1 else _bin_op(op, cd[0], cd[1]))

def lreg(n: int, dtype: DType = dtypes.float32) -> LaneExpr:
  if not 0 <= n <= 15: raise SFPUError(f"there is no LReg {n}")
  return LSf("lreg", (LConst(n, dtypes.int32),), dtype)

def lane() -> LaneExpr: return LSf("lane", (), dtypes.int32)
def lane_row() -> LaneExpr: return LSf("lane_row", (), dtypes.int32)
def lane_col() -> LaneExpr: return LSf("lane_col", (), dtypes.int32)

def tile_idx():
  i = lane()
  return i >> 4, i & 15

def lut6_regs(slopes: Sequence[float], offsets: Sequence[float]) -> dict[int, int]:
  def half(v: float) -> int:
    h = struct.unpack("<H", struct.pack("<e", v))[0]
    if v and not 0 < (h >> 10) & 31 < 31: raise SFPUError(f"lut6 has no {v}: its numbers are 0 or 2^-14 to 65504")
    return h if v else 0x7C00
  if len(slopes) != 6 or len(offsets) != 6: raise SFPUError("lut6 has 6 pieces")
  return {at_ + i: half(xs[2 * i]) | (half(xs[2 * i + 1]) << 16) for at_, xs in ((0, slopes), (4, offsets)) for i in range(3)}

def lut6(x: LaneExpr, slopes: Sequence[float], offsets: Sequence[float], cut: int = 3, odd: bool = False) -> LaneExpr:
  if cut not in (3, 4): raise SFPUError(f"lut6 cuts at 3 or 4, not {cut}")
  regs = lut6_regs(slopes, offsets)
  return LSf("lut", (x._as_lane(), *(LConst(v, dtypes.int32) for v in (*regs.values(), cut - 1 + 4 * odd))), dtypes.float32)

# **** Elementary math functions & minimax LUTs ****

LOG2E, BIG = 1 / math.log(2), 1.5 * 2**23
RSQRT_POLY = (0.274292707, 0.314002633, 0.374999791, 0.499998182)
RSQRT_FAST_C0, RSQRT_FAST_C1 = 0x5F0B3892, 1.89099014875

def poly(x: LaneExpr, *cs: float) -> LaneExpr:
  y = x * cs[0] + cs[1]
  for c in cs[2:]: y = y * x + c
  return y

def scale2(y: LaneExpr, t: LaneExpr) -> LaneExpr:
  return (y.bitcast(dtypes.int32) + (t.bitcast(dtypes.int32) << 23)).bitcast(dtypes.float32)

def recip(x: LaneExpr) -> LaneExpr:
  y = arecip(x)
  e = 1.0 - x * y
  return y * (e * e + e) + y

def recip_fast(x: LaneExpr) -> LaneExpr:
  y = arecip(x)
  return y * (1.0 - x * y) + y

def exp2(x: LaneExpr) -> LaneExpr:
  x = minimum(maximum(x, -127.0), 128.0)
  t = x + BIG
  return scale2(poly(x - (t - BIG), 0.00132644537, 0.00967172533, 0.0555073619, 0.240222394, 0.693147004, 1.0), t)

def exp2_fast(x: LaneExpr) -> LaneExpr:
  t = x + BIG
  return scale2(poly(x - (t - BIG), 0.0551703423, 0.242620587, 0.693261921, 0.999927521), t)

def exp(x: LaneExpr) -> LaneExpr:
  x = minimum(maximum(x, -88.0), 88.72)
  t = x * LOG2E + BIG
  r = x - (t - BIG) * math.log(2)
  return scale2(poly(r, 0.00831239857, 0.0418912806, 0.166671202, 0.499992251, 1.0, 1.0), t)

def exp_fast(x: LaneExpr) -> LaneExpr:
  return exp2_fast(minimum(maximum(x, -88.0), 88.72) * LOG2E)

def log2(x: LaneExpr) -> LaneExpr:
  i = x.bitcast(dtypes.int32)
  n = (i - 0x3F3504F3) >> 23
  f = (i - (n << 23)).bitcast(dtypes.float32) - 1.0
  p = poly(f, -0.145811826, 0.234042615, -0.248876914, 0.287098676, -0.360239625, 0.480923235, -0.721352816, 1.4426949)
  return p * f + n.cast(dtypes.float32)

def rsqrt_fast(x: LaneExpr) -> LaneExpr:
  y = (LConst(RSQRT_FAST_C0, dtypes.int32) - (x.bitcast(dtypes.int32) >> 1)).bitcast(dtypes.float32)
  return y * (RSQRT_FAST_C1 - (x * y) * y)

def _rsqrt(x: LaneExpr) -> tuple[LaneExpr, LaneExpr, LaneExpr]:
  y = (LConst(0x5F3759DF, dtypes.int32) - (x.bitcast(dtypes.int32) >> 1)).bitcast(dtypes.float32)
  q = x * y
  e = 1.0 - q * y
  return y, q, poly(e, *RSQRT_POLY) * e

def rsqrt(x: LaneExpr) -> LaneExpr:
  y, _, p = _rsqrt(x)
  return y * p + y

def sqrt(x: LaneExpr) -> LaneExpr:
  _, q, p = _rsqrt(x)
  return q * p + q

def sigmoid(x: LaneExpr) -> LaneExpr: return recip(exp(x * -1.0) + 1.0)
def silu(x: LaneExpr) -> LaneExpr: return x * sigmoid(x)
def gelu(x: LaneExpr) -> LaneExpr:
  k = math.sqrt(8 / math.pi)
  return x * sigmoid((x * x * (0.044715 * k) + k) * x)

def tanh(x: LaneExpr) -> LaneExpr:
  u = minimum(maximum(x * -2.0, -20.0), 20.0)
  t = u * LOG2E + BIG
  r = u - (t - BIG) * math.log(2)
  s = scale2(LConst(1.0, dtypes.float32), t)
  e = s * (poly(r, 0.00833809469, 0.0418736599, 0.166668326, 0.49999395, 1.0) * r) + (s - 1.0)
  return e * -1.0 * recip(e + 2.0)

TANH_LUT = (
  (0.92431640625, 0.59912109375, 0.287109375, 0.11773681640625, 0.0310211181640625, 0.0),
  (0.00702667236328125, 0.1741943359375, 0.48193359375, 0.73193359375, 0.90576171875, 1.0),
)
SIG_LUT = (
  (0.244873046875, 0.2171630859375, 0.1729736328125, 0.12646484375, 0.05059814453125, 0.0),
  (0.0004916191101074219, 0.0150909423828125, 0.0595703125, 0.1292724609375, 0.290283203125, 0.5),
)
SILU_LUT = (
  (0.1224365234375, 0.339599609375, 0.49072265625, 0.5703125, 0.58349609375, 0.5),
  (-0.007526397705078125, -0.11444091796875, -0.26318359375, -0.380615234375, -0.399169921875, 0.0),
)
GELU_LUT = (
  (0.19140625, 0.4912109375, 0.6171875, 0.609375, 0.54150390625, 0.5),
  (-0.0115814208984375, -0.1566162109375, -0.27734375, -0.262939453125, -0.1239013671875, 0.0),
)

def tanh_fast(x: LaneExpr) -> LaneExpr: return lut6(x, *TANH_LUT, cut=3, odd=True)
def sigmoid_fast(x: LaneExpr) -> LaneExpr: return lut6(x, *SIG_LUT, cut=4, odd=True) + 0.5
def silu_fast(x: LaneExpr) -> LaneExpr: return x * 0.5 + lut6(x, *SILU_LUT, cut=4, odd=False)
def gelu_fast(x: LaneExpr) -> LaneExpr: return x * 0.5 + lut6(x, *GELU_LUT, cut=3, odd=False)

_UNARY_MATH: dict[str, Callable[[LaneExpr], LaneExpr]] = {
  "recip": recip, "recip_fast": recip_fast, "exp": exp, "exp_fast": exp_fast, "exp2": exp2, "exp2_fast": exp2_fast,
  "log2": log2, "sqrt": sqrt, "rsqrt": rsqrt, "rsqrt_fast": rsqrt_fast, "sigmoid": sigmoid, "sigmoid_fast": sigmoid_fast,
  "tanh": tanh, "tanh_fast": tanh_fast, "silu": silu, "silu_fast": silu_fast, "gelu": gelu, "gelu_fast": gelu_fast,
}

def expand_lanes(roots: Sequence[LaneExpr]) -> list[LaneExpr]:
  return map_lanes(roots, lambda u, go: go(_UNARY_MATH[u.op](u.x)) if isinstance(u, LUnary) and dtypes.is_float(u.dtype) and u.op in _UNARY_MATH else u)

def expand_lane(root: LaneExpr) -> LaneExpr: return expand_lanes((root,))[0]

# **** Immediates ****

def bits(v, dtype: DType) -> int:
  return struct.unpack("<I", struct.pack("<f", float(v)))[0] if dtypes.is_float(dtype) else int(v) & 0xFFFFFFFF

def loadi(reg: int, v: int) -> list[tt.Tensix]:
  m = tt.LoadImm
  v &= 0xFFFFFFFF
  if v & 0xFFFF == 0: return [tt.SFPLOADI(lreg=reg, mode=m.FLOATB, imm=v >> 16)]
  if v <= 0xFFFF: return [tt.SFPLOADI(lreg=reg, mode=m.USHORT, imm=v)]
  if v >= 0xFFFF8000: return [tt.SFPLOADI(lreg=reg, mode=m.SHORT, imm=v & 0xFFFF)]
  return [tt.SFPLOADI(lreg=reg, mode=m.UPPER, imm=v >> 16), tt.SFPLOADI(lreg=reg, mode=m.LOWER, imm=v & 0xFFFF)]

# **** Instruction selection over virtual registers ****

@dataclass(eq=False)
class VReg:
  name: str
  const: int | None = None
  reg: int | None = None

@dataclass(eq=False)
class Ins:
  emit: Callable[..., Sequence[tt.Tensix]]
  outs: list[VReg]
  src: list[VReg]
  tied: bool = False
  pins: tuple[int, ...] | None = None
  clobbers: frozenset[int] = frozenset()
  swap: int = 0
  vd: tuple[int, ...] = ()

FIXED = {0: tt.LReg.ZERO, 0x3F800000: tt.LReg.ONE, 0xBF800000: tt.LReg.NEG_ONE}

def mov(d: int, s: int, neg: bool = False) -> list[tt.Tensix]:
  return [] if d == s and not neg else [tt.SFPMOV(src=s, dest=d, mode=int(neg))]

def lregs_written(ws: Sequence[tt.Tensix]) -> set[int]:
  regs = [1 << (w.lreg & 3) if isinstance(w, tt.SfpuMem) and w.op is tt.TensixOp.SFPLOADMACRO else w.lreg_writes for w in ws]
  return {r for m in regs for r in range(8) if m >> r & 1} | {w.target for w in ws if isinstance(w, tt.SfpuConfig) and 11 <= w.target <= 14}

def _const_val(u: LaneExpr) -> float | int | bool | None:
  while isinstance(u, LCast) and not u.bitcast: u = u.x
  return u.val if isinstance(u, LConst) else None

def _is_const(u: LaneExpr, v: float) -> bool:
  cv = _const_val(u)
  return cv is not None and cv == v

def _nonneg_int(u: LaneExpr) -> bool:
  if isinstance(u, LConst) and not isinstance(u.val, float): return int(u.val) >= 0
  return isinstance(u, LSf) and u.op in ("lane", "lane_row", "lane_col")

def _zeros(a: LaneExpr, b: LaneExpr) -> tuple[LaneExpr, LaneExpr]:
  # SFPGT orders bits, so it finds -0.0 < 0.0. Rule out that one pair.
  u, v = _const_val(a), _const_val(b)
  if u is None and v is None:
    plus = (isinstance(a, LBinary) and a.op in ("add", "sub") and any(_const_val(x) for x in (a.a, a.b))) or (
      isinstance(a, LSf) and a.op == "abs"
    )
    return (a if plus else a + 0.0), b
  return (LConst(0.0, a.dtype) if u == 0 else a), (LConst(-0.0, b.dtype) if v == 0 else b)

_SF_UNARY = {
  "ror8": lambda d, a: [tt.SFPSHFT2(src=a, dest=d, mode=3)],
  "arecip": lambda d, a: [tt.SFPARECIP(src=a, dest=d)],
  "exexp": lambda d, a: [tt.SFPEXEXP(src=a, dest=d)],
  "exman": lambda d, a: [tt.SFPEXMAN(src=a, dest=d)],
  "abs": lambda d, a: [tt.SFPSETSGN(src=a, dest=d, mode=1)],
}
_BITWISE = {"and": tt.SFPAND, "or": tt.SFPOR, "xor": tt.SFPXOR}

class Select:
  def __init__(self, addrs: Sequence[int], formats: Sequence[tt.SfpuFormat]):
    self.addrs, self.formats = addrs, formats
    self.code: list[Ins] = []
    self.memo: dict[LaneExpr, VReg] = {}
    self.consts: dict[int, VReg] = {}
    self.held: dict[int, VReg] = {}
    self.lane: VReg | None = None
    self.lane_ops: frozenset[str] = frozenset()
    self.table: dict[int, int] = {}
    self.loads: set[tuple[int, int]] = set()
    self.uses: dict[LaneExpr, int] = {}
    self.groups: dict[tuple[LaneExpr, ...], list[VReg]] = {}

  def const(self, v: int) -> VReg:
    v &= 0xFFFFFFFF
    if v not in self.consts: self.consts[v] = VReg(f"{v:#x}", v, int(FIXED[v]) if v in FIXED else None)
    return self.consts[v]

  def add(self, name: str, emit, *src: VReg, **kw) -> VReg:
    self.code.append(Ins(emit, [out := VReg(name)], list(src), **kw))
    return out

  def mad(self, a: VReg, b: VReg, c: VReg, mode: int = 0) -> VReg:
    return self.add("mad", lambda d, x, y, z: [tt.SFPMAD(a=x, b=y, c=z, dest=d, mode=mode)], a, b, c)

  def copy(self, v: VReg) -> VReg:
    return self.add(v.name, lambda d, s: mov(d, s), v)

  def two(self, name: str, word: Callable[[int, int], tt.Tensix], a: VReg, b: VReg) -> VReg:
    return self.add(name, lambda d, x, y: [word(d, y)], a, b, tied=True)

  def cond(self, c: LaneExpr, neg: bool = False) -> list[list[tuple[LBinary, bool]]]:
    match c:
      case LConst(v): return [[]] if bool(v) != neg else []
      case LUnary("not", x): return self.cond(x, not neg)
      case LBinary("and" | "or" as op, a, b):
        x, y = self.cond(a, neg), self.cond(b, neg)
        return x + y if (op == "or") != neg else [p + q for p in x for q in y]
      case LWhere(cc, t, f):
        return [p + q for n, x in ((False, t), (True, f)) for p in self.cond(cc, n) for q in self.cond(x, neg)]
      case LBinary("ne" | "eq" | "xor" as op, a, b) if a.dtype is dtypes.bool:
        same = (op == "eq") != neg
        return [p + q for n in (False, True) for p in self.cond(a, n) for q in self.cond(b, n if same else not n)]
      case LCast(x) if x.dtype is not dtypes.bool: return self.cond(x != 0, neg)
      case LBinary("ne" | "eq" | "lt"): return [[(c, neg)]]
      case _: raise SFPUError(f"no SFPU condition for {c}")

  def test(self, c: LBinary, neg: bool) -> tuple[Callable[..., tt.Tensix], list[VReg], int | None]:
    a, b = c.a, c.b
    if c.op == "lt":
      if dtypes.is_float(a.dtype): a, b = _zeros(a, b)
      x, y = (self(a), self(b)) if dtypes.is_float(a.dtype) else self.ordered(a, b)[:2]
      return (lambda x, y: (tt.SFPLE if neg else tt.SFPGT)(src=x, dest=y, mode=1)), [x, y], 1
    x, y, flt = self(a), self(b), dtypes.is_float(a.dtype)
    if x.const is not None: x, y = y, x
    if y.const == 0: x = self.add("abs", lambda d, s: [tt.SFPSETSGN(src=s, dest=d, mode=1)], x) if flt else x
    else:
      if flt and y.const is None: x, y = (self.mad(self.const(0x3F800000), v, self.const(0)) for v in (x, y))
      x = self.two("xor", lambda d, y: tt.SFPXOR(src=y, dest=d), x, y)
    return (lambda x: tt.SFPSETCC(src=x, mode=2 if (c.op == "ne") != neg else 6)), [x], None

  def where(self, c: LaneExpr, t: VReg, f: VReg) -> VReg:
    for terms in self.cond(c):
      src, words, vd = [f, t], list[tuple[Callable[..., tt.Tensix], slice]](), list[int]()
      for x in terms:
        word, xs, i = self.test(*x)
        if i is not None:
          if (xs[i].reg or 0) >= 12: xs[i] = self.copy(xs[i])
          vd.append(len(src) + i)
        words.append((word, slice(len(src), len(src) + len(xs))))
        src += xs
      def emit(d: int, *r: int, words=words) -> list[tt.Tensix]:
        return [tt.SFPENCC(imm=1, mode=2), *(w(*r[at_]) for w, at_ in words), *mov(d, r[1]), tt.SFPENCC(imm=0, mode=2)]
      f = self.add("where", emit, *src, tied=True, vd=tuple(vd)) if terms else t
    return f

  def ordered(self, a: LaneExpr, b: LaneExpr) -> tuple[VReg, VReg, bool]:
    def signmag(x: LaneExpr) -> VReg:
      if (v := self(x)).const is not None:
        return self.const(v.const if v.const < (1 << 31) else (1 << 31) | (-v.const & 0x7FFFFFFF))
      return self.add("signmag", lambda d, s: [tt.SFPCAST(src=s, dest=d, mode=3)], v)
    if _nonneg_int(a) or _nonneg_int(b): return self(a), self(b), False
    return signmag(a), signmag(b), True

  def minmax(self, a: LaneExpr, b: LaneExpr, big: bool) -> VReg:
    x, y, conv = (self(a), self(b), False) if dtypes.is_float(a.dtype) else self.ordered(a, b)
    if x.const is not None: x, y = y, x
    def emit(d: int, _: int, y: int) -> list[tt.Tensix]:
      return [tt.SFPENCC(imm=1, mode=2), tt.SFPGT(src=d, dest=y, mode=1) if big else tt.SFPGT(src=y, dest=d, mode=1), *mov(d, y),
              tt.SFPENCC(imm=0, mode=2)]
    r = self.add("max" if big else "min", emit, x, y, tied=True, swap=9 if big else 1)
    return self.add("int", lambda d, s: [tt.SFPCAST(src=s, dest=d, mode=3)], r) if conv else r

  def __call__(self, u: LaneExpr) -> VReg:
    if u not in self.memo: self.memo[u] = self.select(u)
    return self.memo[u]

  def _select_flt_addsub(self, u: LBinary) -> VReg:
    def product(m: LaneExpr, neg: int = 0) -> tuple[LaneExpr, LaneExpr, int] | None:
      if isinstance(m, LUnary) and m.op == "neg" and self.uses.get(m, 0) == 1: return product(m.x, neg ^ 1)
      if not (isinstance(m, LBinary) and m.op == "mul") or m in self.memo or self.uses.get(m, 0) != 1: return None
      if _is_const(m.b, -1.0) and (inner := product(m.a, neg ^ 1)) is not None: return inner
      return m.a, m.b, neg
    sub = 2 if u.op == "sub" else 0
    for m, c, mode in ((u.a, u.b, sub), (u.b, u.a, sub // 2)):
      if (p := product(m)) is None: continue
      if isinstance(c, LUnary) and c.op == "neg": c, mode = c.x, mode ^ 2
      elif isinstance(c, LBinary) and c.op == "mul" and _is_const(c.b, -1.0): c, mode = c.a, mode ^ 2
      if isinstance(c, LBinary) and c.op == "add" and all(isinstance(x, LParam) for x in p[:2]): self(c)
      return self.mad(self(p[0]), self(p[1]), self(c), mode ^ p[2])
    return self.mad(self.const(0x3F800000), self(u.a), self(u.b), sub)

  def _select_int_bin(self, u: LBinary) -> VReg:
    if u.op == "mul" and _is_const(u.b, -1): return self.two("neg", lambda d, y: tt.SFPIADD(src=y, dest=d, mode=6), self(u.a), self.const(0))
    by = _const_val(u.b) if u.op in ("add", "sub", "mul") else None
    if u.op == "mul" and isinstance(by, int) and by > 0 and by.bit_count() == 1: return self(u.a << (by.bit_length() - 1))
    if isinstance(by, int) and u.op != "mul" and -2048 <= (n := by if u.op == "add" else -by) < 2048:
      return self.add("iadd", lambda d, a, n=n: [tt.SFPIADD(imm=n & 0xFFF, src=a, dest=d, mode=5)], self(u.a))
    match u.op:
      case "add": return self.two("iadd", lambda d, y: tt.SFPIADD(src=y, dest=d, mode=4), self(u.a), self(u.b))
      case "sub": return self.two("isub", lambda d, y: tt.SFPIADD(src=y, dest=d, mode=6), self(u.b), self(u.a))
      case "and" | "or" | "xor":
        wcls = _BITWISE[u.op]
        return self.two(u.op, lambda d, y, wcls=wcls: wcls(src=y, dest=d), self(u.a), self(u.b))
      case "shl" | "shr" if (sh := self(u.b)).const is not None:
        n12, m = (sh.const if u.op == "shl" else -sh.const) & 0xFFF, 5 if u.op == "shl" else 7
        return self.add("shift", lambda d, a, n12=n12, m=m: [tt.SFPSHFT(imm=n12, src=a, dest=d, mode=m)], self(u.a))
    raise SFPUError(f"no SFPU binary op {u.op} of {u.dtype}")

  def select(self, u: LaneExpr) -> VReg:
    flt = dtypes.is_float(u.dtype)
    match u:
      case LConst(v, dt): return self.const(bits(v, dt))
      case LParam(slot):
        self.loads.add((slot, 0))
        return self.add(f"x{slot}", lambda d: [tt.SFPLOAD(lreg=d, format=self.formats[slot], addr=self.addrs[slot])])
      case LCast(x, dt, bitcast):
        if bitcast or (flt and dtypes.is_float(x.dtype)): return self(x)
        if isinstance(x, LConst): return self.const(bits(x.val, dt))
        if flt and x.dtype is dtypes.int32:
          return self.add("float", lambda d, a: [tt.SFPCAST(src=a, dest=d, mode=3), tt.SFPCAST(src=d, dest=d, mode=0)], self(x))
        if x.dtype is dtypes.bool: return self.where(x, self.const(bits(1, dt)), self.const(0))
        if dt is dtypes.int32 and dtypes.is_float(x.dtype):
          def trunc(d: int, e: int, xv: int) -> list[tt.Tensix]:
            return [
              tt.SFPMOV(src=tt.LReg.ZERO, dest=d), tt.SFPENCC(imm=1, mode=2), tt.SFPEXEXP(src=xv, dest=e, mode=10),
              tt.SFPEXMAN(src=xv, dest=d), tt.SFPIADD(imm=-23 & 0xFFF, src=e, dest=e, mode=5), tt.SFPSHFT(src=e, dest=d),
              tt.SFPSETCC(src=xv), tt.SFPIADD(src=tt.LReg.ZERO, dest=d, mode=6), tt.SFPENCC(imm=0, mode=2),
            ]
          self.code.append(Ins(trunc, [out := VReg("int"), VReg("exponent")], [self(x)]))
          return out
        raise SFPUError(f"no SFPU cast from {x.dtype} to {dt}")
      case LWhere(cc, t, f): return self.where(cc, self(t), self(f))
      case LUnary(op, x, dt):
        match op:
          case "round_bf16": return self.add(op, lambda d, a: [tt.SFP_STOCH_RND(rounding=0, b=9, src=a, dest=d, mode=1)], self(x))
          case "stoch_round":
            return self.add(op, lambda d, a: [tt.SFP_STOCH_RND(rounding=1, b=9, src=a, dest=d, mode=int(dt is dtypes.bf16))], self(x))
          case "neg":
            return self.add("neg", lambda d, a: mov(d, a, True), self(x)) if flt else (
              self.two("neg", lambda d, y: tt.SFPIADD(src=y, dest=d, mode=6), self(x), self.const(0)))
          case "not" if dt is dtypes.int32:
            return self.two("not", lambda d, y: tt.SFPXOR(src=y, dest=d), self(x), self.const(0xFFFFFFFF))
          case "trunc": return self(x.cast(dtypes.int32).cast(dt)) if flt else self(x)
          case _ if flt and (fn := _UNARY_MATH.get(op)) is not None: return self(fn(x))
        raise SFPUError(f"no SFPU unary op {op} of {dt}")
      case LBinary(op, a, b, dt):
        if op in ("max", "min"): return self.minmax(a, b, op == "max")
        if op in ("lt", "eq", "ne") and dt is dtypes.bool: return self.where(u, self.const(1), self.const(0))
        if flt and op in ("add", "sub"): return self._select_flt_addsub(u)
        if flt and op == "mul": return self.mad(self(a), self(b), self.const(0))
        if dt is dtypes.int32: return self._select_int_bin(u)
        raise SFPUError(f"no SFPU binary op {op} of {dt}")
      case LSf(op, s):
        match op:
          case "lreg":
            n = int(s[0].val)  # type: ignore[attr-defined]
            return self.held.setdefault(n, VReg(f"lreg({n})", reg=n))
          case "lane" | "lane_row" | "lane_col":
            # LReg 15 is twice the lane number. The emitter adds column parity and,
            # for lane_row, the four-row group's base in elements. Legacy lane() wraps at 64.
            if self.lane is None: self.lane = VReg("lane")
            if op == "lane_row":
              return self.add(op, lambda d, a: [tt.SFPSHFT(imm=(-4 & 0xFFF), src=a, dest=d, mode=7)], self.lane)
            if op == "lane" and "lane_row" not in self.lane_ops: return self.lane
            return self.add(op, lambda d, a, m: [tt.SFPAND(imm=m, src=a, dest=d, mode=1)], self.lane, self.const(15 if op == "lane_col" else 63))
          case _ if (fn := _SF_UNARY.get(op)) is not None: return self.add(op, fn, self(s[0]))
          case "setexp":
            e = int(s[1].val)  # type: ignore[attr-defined]
            return self.add("setexp", lambda d, a, e=e: [tt.SFPSETEXP(imm=e, src=a, dest=d, mode=1)], self(s[0]))
          case "lut":
            regs, mode = dict(zip((0, 1, 2, 4, 5, 6), (int(x.val) for x in s[1:7]))), int(s[7].val)  # type: ignore[attr-defined]
            if self.table not in ({}, regs): raise SFPUError("two lut6 tables in one expression, the LRegs hold one")
            self.table = regs
            self.code.append(
              Ins(lambda *_, mode=mode: [tt.SFPLUTFP32(dest=3 | (mode << 12), mode=mode)], [out := VReg("lut")], [self(s[0])], pins=(3,))
            )
            return out
          case "transpose":
            key, i = s[:-1], int(s[-1].val)  # type: ignore[attr-defined]
            if key not in self.groups:
              xs = [self(x) for x in key]
              xs = [self.copy(x) if x in xs[:j] else x for j, x in enumerate(xs)]
              outs = [VReg(f"t{j}") for j in range(len(xs))]
              self.code.append(Ins(lambda *_: [tt.SFPTRANSP()], outs, xs, pins=tuple(range(len(xs))), clobbers=frozenset(range(len(xs), 8))))
              self.groups[key] = outs
            return self.groups[key][i]
    raise SFPUError(f"no SFPU instruction for {u}")

  def run(self, bodies: Sequence[LaneExpr], outs: Sequence[tuple[Sequence[int], tt.SfpuFormat]]) -> list[VReg]:
    """Select every output of one pass. Each is stored as soon as it exists, so its LReg is free for what follows."""
    bodies = expand_lanes(bodies)
    self.groups.clear()
    nodes = iter_lane(*bodies)
    self.lane_ops = frozenset(u.op for u in nodes if isinstance(u, LSf) and u.op in ("lane", "lane_row", "lane_col"))
    self.uses = Counter(c for u in nodes for c in u.children()) + Counter(bodies)
    results = []
    for body, (out_addrs, out_format) in zip(bodies, outs):
      res = self(body)
      if res.reg is not None and res.reg >= 12 and res.const is None: res = self.copy(res)
      self.code.append(Ins(lambda a, xs=tuple(out_addrs), f=out_format: [tt.SFPSTORE(lreg=a, format=f, addr=x) for x in xs], [], [res]))
      results.append(res)
    return results

# **** LReg allocation ****

def allocate(code: list[Ins], resident: list[VReg], base: dict[VReg, int]) -> tuple[list[tt.Tensix], list[int]] | None:
  last = {v: i for i, ins in enumerate(code) for v in ins.src}
  avoid: dict[VReg, set[int]] = {}
  want: dict[VReg, int] = {}
  pinned: set[int] = set()
  pins = [(i, ins) for i, ins in enumerate(code) if ins.pins]
  if pins: born = {v: i for i, ins in enumerate(code) for v in ins.outs}
  for i, ins in pins:
    for p, v in zip(ins.pins, ins.src): want.setdefault(v, p)  # type: ignore[arg-type]
    clobbers = ins.clobbers | set(ins.pins)  # type: ignore[arg-type]
    pinned.update(clobbers)
    for v, b in born.items():
      if b < i < last.get(v, b): avoid.setdefault(v, set()).update(clobbers)
  free = set(range(8)) - set(base.values())
  apart = sorted(free - pinned, reverse=True)[:len(resident)]
  if len(apart) < len(resident): return None
  reg = base | dict(zip(resident, apart))
  free.difference_update(apart)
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
      free.update(reg[v] for v in dying)
      if ins.outs:
        d = ins.outs[0]
        ok = free - avoid[d] if d in avoid else free
        if ins.tied or len(ins.outs) > 1: ok = ok - set(srcs[1:] if ins.tied else srcs)
        if not ok: return None
        if ins.tied and srcs[0] in ok: pick = srcs[0]
        elif not want: pick = min(ok)
        elif want.get(d) in ok: pick = want[d]
        else: pick = min(ok, key=lambda r: (r in want.values(), r))
        if ins.tied: out += mov(pick, srcs[0])
        reg[d] = pick
        free.discard(pick)
        if len(ins.outs) > 1:
          tmp = sorted(free - set(srcs))
          if len(ins.outs) - 1 > len(tmp): return None
          reg.update(zip(ins.outs[1:], tmp))
        if ins.swap and (srcs[1] >= 8 or ins.src[1] in dying): out.append(tt.SFPSWAP(src=srcs[1], dest=pick, mode=ins.swap))
        elif len(ins.outs) == 1: out += ins.emit(pick, *srcs)
        else: out += ins.emit(pick, *(reg[v] for v in ins.outs[1:]), *srcs)
      else: out += ins.emit(*srcs)
    for v in ins.outs:
      if v not in last: free.add(reg[v])
  return out, apart

# **** Compilation ****

@dataclass
class Compiled:
  setup: list[tt.Tensix]
  body: list[tt.Tensix]
  lane: int | None = None
  loads: set[tuple[int, int]] = field(default_factory=set)
  resident: frozenset[int] = frozenset()
  lane_ops: frozenset[str] = frozenset()

def compile_sfpu(
  bodies: Sequence[LaneExpr], addrs: Sequence[int], formats: Sequence[tt.SfpuFormat],
  outs: Sequence[tuple[Sequence[int], tt.SfpuFormat]], *, avoid: frozenset[int] = frozenset(), prefer_interleave: bool = False,
) -> Compiled:
  """Compile one pass: `bodies` are its outputs, which may share subexpressions, and `outs` says where each is stored."""
  sel = Select(addrs, formats)
  results = set(sel.run(bodies, outs))
  held = {v: n for n, v in sel.held.items()}
  reserved = set(held.values()) | set(avoid)
  for ins in sel.code:
    if ins.pins and (lost := sorted({*reserved, *sel.table} & {*ins.pins, *ins.clobbers})):
      what = "transpose writes all of LReg 0 to 7" if len(ins.pins) > 1 else "lut6 takes LReg 3"
      raise SFPUError(f"a {what}, also LReg {lost[0]}, which this kernel holds live")
  if lost := sorted(reserved & set(sel.table)):
    raise SFPUError(f"a lut6 table needs LReg {lost[0]}, which this kernel holds live")
  code = sel.code
  count = Counter(v for ins in code for v in ins.src)
  consts = sorted((v for v in sel.consts.values() if count[v] and v.reg is None), key=lambda v: (v in results, -count[v]))
  free_c = [] if 0 in reserved else [r for r in (12, 13, 14) if r not in reserved]
  cregs = dict(zip((v for v in consts if v not in results and not any(ins.src[i] is v for ins in code for i in ins.vd)), free_c))
  base = (
    {v: v.reg for v in sel.consts.values() if v.reg is not None}
    | cregs | held | {VReg(f"avoid{r}"): r for r in avoid if r < 8 and r not in held.values()}
    | {VReg(f"table{r}"): r for r in sel.table}
  )
  setup = [w for v in cregs for w in (*loadi(0, v.const or 0), tt.SFPCONFIG(target=base[v]))]
  if setup: setup.append(tt.SFPNOP())
  setup += [w for r, v in sel.table.items() for w in loadi(r, v)]
  rest = [v for v in consts if v not in cregs]

  def _est_1way(ws: list[tt.Tensix]) -> int:
    cyc, prev_mad = 0, 0
    for w in tt.insert_sfp_nops(ws, cyclic=True):
      cyc += 1
      if prev_mad and (prev_mad & sum(1 << r for r in _word_lregs(w))): cyc += 1
      prev_mad = w.lreg_late_writes
    return cyc

  def _compile_k(k: int) -> Compiled | None:
    code_k = code
    if k < len(rest):
      code_k = []
      for ins in code:
        sub = {v: VReg(v.name) for v in rest[k:] if v in ins.src}
        code_k += [Ins(lambda d, c=v.const: loadi(d, c or 0), [n], []) for v, n in sub.items()]
        code_k.append(replace(ins, src=[sub.get(v, v) for v in ins.src]) if sub else ins)
    lane_ = [] if sel.lane is None else [sel.lane]
    if (fit := allocate(code_k, [*lane_, *rest[:k]], base)) is None: return None
    words, regs = fit
    return Compiled(
      [*setup, *(w for r, v in zip(regs[len(lane_):], rest[:k]) for w in loadi(r, v.const or 0))],
      words, regs[0] if lane_ else None, sel.loads, frozenset(regs[len(lane_):]), sel.lane_ops,
    )

  for k in range(len(rest), -1, -1):
    if (best := _compile_k(k)) is None: continue
    if not prefer_interleave or sel.lane or sel.table or interleave2(best, avoid=reserved): return best
    limit = max(0, 4 - len(reserved & set(range(8))))
    for j in range(min(k - 1, limit), -1, -1):
      if (cand := _compile_k(j)) and (pair := interleave2(cand, avoid=reserved)):
        return cand if len(pair) // 2 < _est_1way(best.body) else best
    return best
  live, peak = set[VReg](), list[str]()
  for ins in reversed(code):
    live = (live - set(ins.outs)) | {v for v in ins.src if v not in base}
    if len(live) > len(peak): peak = [v.name for v in live]
  n = 8 - len((reserved & set(range(8))) | set(sel.table))
  raise SFPUError(f"SFPU: {len(peak)} values live at once in {n} open LRegs ({', '.join(peak)}). Nothing is spilled for you: store some to Dst")

# **** Two-way interleaving ****

_NO_INTERLEAVE = frozenset({
  tt.TensixOp.SFPENCC, tt.TensixOp.SFPSETCC, tt.TensixOp.SFPPUSHC, tt.TensixOp.SFPPOPC, tt.TensixOp.SFPCOMPC,
  tt.TensixOp.SFPGT, tt.TensixOp.SFPLE, tt.TensixOp.SFPLZ, tt.TensixOp.SFPLUTFP32, tt.TensixOp.SFPLUT,
  tt.TensixOp.SFPTRANSP, tt.TensixOp.SFPLOADMACRO, tt.TensixOp.SFPCONFIG,
})
_REG_FIELDS = {
  tt.SfpuMem: ("lreg",), tt.SfpuLoadImm: ("lreg",), tt.SfpuMad: ("a", "b", "c", "dest"),
  tt.SfpuImm16: ("dest",), tt.SfpuAlu: ("src", "dest"), tt.SfpuCast: ("src", "dest"), tt.SfpuStochRnd: ("b", "src", "dest"),
}

def _operands(w) -> dict[str, int]:
  regs = {key: int(getattr(w, key)) for key in _REG_FIELDS.get(type(w), ())}
  if w.op in (tt.TensixOp.SFPAND, tt.TensixOp.SFPOR, tt.TensixOp.SFPARECIP) and w.mode & 1: regs["imm"] = w.imm & 15
  return regs

def _word_lregs(w) -> set[int]:
  return {r for r in _operands(w).values() if r < 8}

def _remap_word(w, rmap: dict[int, int], d_addr: int):
  if w.op is tt.TensixOp.SFPNOP: return w
  if not (regs := _operands(w)): return None
  fields = {k: rmap.get(r, r) for k, r in regs.items()}
  if "imm" in fields: fields["imm"] |= w.imm & ~15
  if isinstance(w, tt.SfpuMem): fields["addr"] = (w.addr + d_addr) & 1023
  return w.replace(**fields)

def interleave2(sf: Compiled, *, avoid: frozenset[int] = frozenset(), d_addr: int = 2) -> list[tt.Tensix] | None:
  if sf.lane is not None or any(w.op in _NO_INTERLEAVE for w in sf.body): return None
  written = lregs_written(sf.body) & set(range(8))
  if not written or (written & sf.resident): return None
  used = set().union(*(_word_lregs(w) for w in sf.body)) - sf.resident
  free = [r for r in range(8) if r not in used and r not in sf.resident and r not in avoid]
  if len(written) > len(free): return None
  if 2 * len(sf.body) > tt.REPLAY_LEN + 1 and len(sf.body) <= tt.REPLAY_LEN + 1: return None
  rmap = dict(zip(sorted(written), free))
  out: list[tt.Tensix] = []
  for w in sf.body:
    if (wb := _remap_word(w, rmap, d_addr)) is None: return None
    out.extend((w, wb))
  return out

# **** SFPLOADMACRO sequences ****

# SFPLOADMACRO resource contracts: (open_lregs_needed, fixed_clobbered_lregs)
_LUT6 = frozenset({0, 1, 2, 3, 4, 5, 6})
SFPU_MACRO_OPS: dict[str, tuple[int, frozenset[int]]] = {
  "recip_fast": (1, frozenset({16})),
  "tanh_fast": (0, _LUT6 | {16}),
  "sigmoid_fast": (0, _LUT6 | {12, 16}),
  "silu_fast": (0, _LUT6 | {7, 12, 16}),
  "gelu_fast": (0, _LUT6 | {7, 12, 16}),
  "exp_fast": (4, frozenset({12, 13, 14, 16})),
  "exp2_fast": (4, frozenset({12, 13, 14, 16})),
}

_LUT_MAD = {
  "sigmoid_fast": (SIG_LUT, 7, 3, tt.LReg.ONE, 12),
  "silu_fast": (SILU_LUT, 3, 7, 12, 7),
  "gelu_fast": (GELU_LUT, 2, 7, 12, 7),
}

def _lm(seq: int, vd: int, addr: int) -> int:
  return int(tt.SFPLOADMACRO(lreg=(seq << 2) | (vd & 3), format=0, addr_mod=0, addr=addr | ((vd >> 2) & 1)))

def _lut_setup(lut: tuple[tuple[float, ...], tuple[float, ...]], with_half: bool = False) -> tuple[int, ...]:
  pre = [*loadi(0, bits(0.5, dtypes.float32)), tt.SFPCONFIG(target=12), tt.SFPNOP()] if with_half else []
  return tuple(int(w) for w in [*pre, *(w for r, v in lut6_regs(*lut).items() for w in loadi(r, v))])

@dataclass(frozen=True, slots=True)
class SfpSeq:
  simple: tuple[int, ...] | None = None
  mad: tuple[int, ...] | None = None
  round: tuple[int, ...] | None = None
  store: tuple[int, ...] | None = None

@dataclass(frozen=True, slots=True)
class SfpMacro:
  words: tuple[int, ...]
  templates: tuple[int, ...]
  seqs: tuple[SfpSeq, ...]
  setup: tuple[int, ...]
  span: int = 1

def sfpu_macro_for(op: str, rows: int, avoid: frozenset[int] = frozenset()) -> SfpMacro | None:
  if op not in SFPU_MACRO_OPS or 0 in avoid: return None
  open_lregs, clobbers = SFPU_MACRO_OPS[op]
  if avoid & clobbers: return None
  free = [r for r in range(8) if r not in avoid and r not in clobbers]
  if len(free) < open_lregs: return None
  match op:
    case "recip_fast":
      return SfpMacro(
        (_lm(0, free[0], 0),), (int(tt.SFPARECIP(src=0, dest=12, mode=0)),),
        (SfpSeq(simple=(0, 0, 0x40), store=(1, 0x40)),), (),
      )
    case "tanh_fast":
      return SfpMacro(
        (_lm(0, 3, 0),), (int(tt.SFPLUTFP32(dest=12, mode=6)),),
        (SfpSeq(mad=(0, 0, 0x40), store=(2, 0x40)),), _lut_setup(TANH_LUT),
      )
    case "sigmoid_fast" | "silu_fast" | "gelu_fast":
      lut, mode, lut_d, mad_a, mad_c = _LUT_MAD[op]
      return SfpMacro(
        (_lm(0, 3, 0), int(tt.SFPLUTFP32(dest=lut_d, mode=mode)), int(tt.SFPNOP())),
        (int(tt.SFPMAD(a=mad_a, b=0, c=mad_c, dest=12, mode=0)),),
        (SfpSeq(mad=(0, 2, 0xC0), store=(4, 0x40)),), _lut_setup(lut, True),
      )
    case "exp_fast" | "exp2_fast" if rows == 16:
      regs = free[:4]
      scale = (256.0 / math.log(2.0)) if op == "exp_fast" else 256.0
      bias, lo_clamp = 127.0 * 256.0 - 11.181640625, (-87.9 if op == "exp_fast" else -126.9)
      setup = tuple(int(w) for w in [
        *loadi(0, bits(scale, dtypes.float32)), tt.SFPCONFIG(target=12),
        *loadi(0, bits(bias, dtypes.float32)), tt.SFPCONFIG(target=13),
        *loadi(0, bits(lo_clamp, dtypes.float32)), tt.SFPCONFIG(target=14), tt.SFPNOP(),
      ])
      ws = (int(tt.SFPNOP()),) * 3 + tuple(_lm(seq, regs[i % 4], 2 * i) for seq in (1, 0) for i in range(8))
      tmpls = (
        int(tt.SFPSWAP(imm=0, src=0, dest=14, mode=1)),
        int(tt.SFPMAD(a=12, b=0, c=13, dest=0, mode=0)),
        int(tt.SFP_STOCH_RND(rounding=0, imm=0, b=0, src=0, dest=0, mode=14)),
        int(tt.SFPSHFT(imm=15, src=0, dest=0, mode=1)),
      )
      seqs = (SfpSeq(mad=(1, 0, 0x80), round=(2, 2, 0), simple=(3, 3, 0xC0), store=(4, 0x40)), SfpSeq(simple=(0, 0, 0), store=(2, 0)))
      return SfpMacro(ws, tmpls, seqs, setup, 8)
    case _: return None

def macro_words(macro: SfpMacro):
  setup, late = [], 0
  for i, v in enumerate(macro.templates):
    w = tt.decode(v)
    if isinstance(w, tt.SfpuLutFp32): setup.append(w.replace(dest=(w.dest & ~15) | (12 + i)))
    elif w.dest >= 12: setup.extend([*loadi(0, v), tt.SFPCONFIG(target=i), tt.SFPNOP()])
    else: setup.append(w.replace(dest=12 + i))
  for i, seq in enumerate(macro.seqs):
    word = 0
    for byte, entry in enumerate((seq.simple, seq.mad, seq.round, seq.store)):
      if not entry: continue
      index, delay, flags = (3, *entry) if byte == 3 else (4 + entry[0], *entry[1:])
      word |= (flags | delay << 3 | index) << (8 * byte)
      late = max(late, delay)
    setup.extend([*loadi(0, word), tt.SFPCONFIG(target=4 + i)])
  setup.extend([tt.SFPCONFIG(target=8, mode=1), tt.SFPNOP(), *map(tt.decode, macro.setup)])
  return tuple(tt.insert_sfp_nops(setup)), tuple(map(tt.decode, macro.words)), late + 2
