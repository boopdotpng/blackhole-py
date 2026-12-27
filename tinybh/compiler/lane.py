from __future__ import annotations
import functools, math, struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from tinybh.dtype import DType, dtypes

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
    a, b = _common(self._as_lane(), self._wrap(o, self.dtype))
    if flip: a, b = b, a
    return LBinary(op, a, b, dtypes.bool if op in ("lt", "eq", "ne") else a.dtype)

  def __bool__(self): raise TypeError("a lane expression has no Python truth value. Use where()")
  def __abs__(self): return LSf("abs", (self._as_lane(),), dtypes.float32)

  def __truediv__(self, other):
    x = self._as_lane()
    if not dtypes.is_float(x.dtype): raise TypeError("SFPU division requires a floating value")
    if type(other) in (int, float): return x * (1.0 / other)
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
  def __le__(self, x): return ~self.__gt__(x)
  def __ge__(self, x): return ~self.__lt__(x)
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

def iter_lane(root: LaneExpr) -> list[LaneExpr]:
  order, seen = [], set()
  def walk(u: LaneExpr):
    if u in seen: return
    seen.add(u)
    for c in u.children(): walk(c)
    order.append(u)
  walk(root)
  return order

def map_lane(root: LaneExpr, fn) -> LaneExpr:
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
  return go(root)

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

def expand_lane(root: LaneExpr) -> LaneExpr:
  return map_lane(root, lambda u, go: go(_UNARY_MATH[u.op](u.x)) if isinstance(u, LUnary) and dtypes.is_float(u.dtype) and u.op in _UNARY_MATH else u)
