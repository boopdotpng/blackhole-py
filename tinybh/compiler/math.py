"""Elementary functions of a lane for sfpu(), made of what lregs.py has: write your own the same way.

Errors are the largest measured on the card against float64 over 16384 points of the range given, relative if not said otherwise. Cycles are
what the math thread takes for sfpu(f, d) of one tile of 16 rows, 8 runs of 32 lanes, with its 16 loads and stores. Most of the rest is
MADs that wait a cycle for the one before. The *_tile functions take tiles in Dst instead of a lane."""
from __future__ import annotations
import math
from tinybh.dtype import dtypes
from tinybh.compiler import Seq, sfpmacro
from tinybh.compiler.lregs import arecip, loadi, lut6, lut6_regs
from tinybh.hw import tensix as tt
from tinybh.ir.ops import UOp

LOG2E, BIG = 1/math.log(2), 1.5*2**23  # x + BIG has round(x) in its low bits

def poly(x:UOp, *cs:float) -> UOp:
  """cs[0]*x^n + .. + cs[n]"""
  y = x*cs[0] + cs[1]
  for c in cs[2:]: y = y*x + c
  return y
def scale2(y:UOp, t:UOp) -> UOp:
  """y * 2^n, of t = n + BIG"""
  return (y.bitcast(dtypes.int32) + (t.bitcast(dtypes.int32) << 23)).bitcast(dtypes.float32)

def recip(x:UOp) -> UOp:
  """1/x. Error 2.2e-7 for 2^-126 <= |x| < 2^104, then more as the correction underflows, 5e-3 at 2^126. NaN of 0 and inf. 72 cycles"""
  y = arecip(x)
  e = 1.0 - x*y  # at most 0.0056, and 1/x = y/(1-e)
  return y*(e*e + e) + y
def recip_fast(x:UOp) -> UOp:
  """1/x with one Newton step. Error 3.1e-5 for 2^-126 <= |x| < 2^104. NaN of 0 and inf. 56 cycles"""
  y = arecip(x)
  return y*(1.0 - x*y) + y

def exp2(x:UOp) -> UOp:
  """2^x, 0 below -126 and inf from 128 on. Error 1.6e-7. 202 cycles"""
  x = x.maximum(-127.0).minimum(128.0)
  t = x + BIG
  f = x - (t - BIG)
  return scale2(poly(f, 0.00132644537, 0.00967172533, 0.0555073619, 0.240222394, 0.693147004, 1.0), t)
def exp2_fast(x:UOp) -> UOp:
  """2^x for -126 <= x < 128, and nonsense outside. Error 7.6e-5. 134 cycles"""
  t = x + BIG
  return scale2(poly(x - (t - BIG), 0.0551703423, 0.242620587, 0.693261921, 0.999927521), t)
def exp(x:UOp) -> UOp:
  """Flush underflow to zero, including masked attention scores."""
  return (x < -87.33).where(0.0, exp_fast(x))
def exp_fast(x:UOp) -> UOp:
  """e^x, at least 1.2e-38 and at most 3.4e38: x is clamped to -87.33 and 88.72. Error 1.8e-7 for |x| < 10, 8.6e-7 at the ends. 218 cycles"""
  x = x.maximum(-87.33).minimum(88.72)
  t = x*LOG2E + BIG
  r = x - (t - BIG)*math.log(2)
  return scale2(poly(r, 0.00831239857, 0.0418912806, 0.166671202, 0.499992251, 1.0, 1.0), t)
def log2(x:UOp) -> UOp:
  """log2 of a finite x >= 2^-126. Error 3.1e-7, also near 1. 250 cycles"""
  # x = 2^n * m, m in [sqrt(1/2), sqrt(2)): small where x is near 1
  i = x.bitcast(dtypes.int32)
  n = (i - 0x3f3504f3) >> 23
  f = (i - (n << 23)).bitcast(dtypes.float32) - 1.0
  p = poly(f, -0.145811826, 0.234042615, -0.248876914, 0.287098676, -0.360239625, 0.480923235, -0.721352816, 1.4426949)
  return p*f + n.cast(dtypes.float32)

def _rsqrt(x:UOp, *cs:float) -> tuple[UOp, UOp, UOp]:
  """y within 3.5% of 1/sqrt(x), x*y, and p with 1/sqrt(x) = y + y*p"""
  y = (UOp.const(0x5f3759df, dtypes.int32) - (x.bitcast(dtypes.int32) >> 1)).bitcast(dtypes.float32)
  q = x*y
  e = 1.0 - q*y
  return y, q, poly(e, *cs)*e
RSQRT, RSQRT_FAST = (0.274292707, 0.314002633, 0.374999791, 0.499998182), (0.375690669, 0.50114572)
def rsqrt(x:UOp) -> UOp:
  """1/sqrt(x) of a finite x >= 2^-126, 3e19 of 0. Error 1e-7. 174 cycles"""
  y, _, p = _rsqrt(x, *RSQRT)
  return y*p + y
def rsqrt_fast(x:UOp) -> UOp:
  """1/sqrt(x) of a finite x >= 2^-126. Error 2.7e-5. 138 cycles"""
  y, _, p = _rsqrt(x, *RSQRT_FAST)
  return y*p + y
def sqrt(x:UOp) -> UOp:
  """sqrt(x) of a finite x that is 0 or >= 2^-126. Error 1.1e-7. 174 cycles"""
  _, q, p = _rsqrt(x, *RSQRT)
  return q*p + q

def sigmoid(x:UOp) -> UOp:
  """1/(1+e^-x) of any x. Error 3.4e-7 for |x| < 10, 9e-7 for x > -70, below that as recip's. 305 cycles"""
  return recip(exp(x*-1.0) + 1.0)
def tanh(x:UOp) -> UOp:
  """tanh(x) of any x. Error 7.1e-7, also of a small x. 398 cycles"""
  # -E/(2+E) of E = e^-2x - 1, which keeps the digits that e^-2x loses near 0
  u = (x*-2.0).maximum(-20.0).minimum(20.0)
  t = u*LOG2E + BIG
  r = u - (t - BIG)*math.log(2)
  s = scale2(r.const_like(1.0), t)
  e = s*(poly(r, 0.00833809469, 0.0418736599, 0.166668326, 0.49999395, 1.0)*r) + (s - 1.0)
  return e*-1.0*recip(e + 2.0)
def silu(x:UOp) -> UOp:
  """x*sigmoid(x). Error as sigmoid's. 327 cycles"""
  return x*sigmoid(x)
def gelu(x:UOp) -> UOp:
  """tinybh's default gelu, the one with tanh, as x*sigmoid(1.596*(x + 0.044715x^3)). Error 8.1e-7 for x > -3, 3e-6 at -6. 423 cycles"""
  k = math.sqrt(8/math.pi)
  return x*sigmoid((x*x*(0.044715*k) + k)*x)

TANH = (0.92431640625, 0.59912109375, 0.287109375, 0.11773681640625, 0.0310211181640625, 0.0), \
       (0.007061004638671875, 0.17431640625, 0.48193359375, 0.73193359375, 0.90576171875, 0.99755859375)
def tanh_fast(x:UOp) -> UOp:
  """tanh(x) in 6 straight pieces of |x|, SFPLUTFP32. Absolute error 1.2e-2, 7e-3 at 0. 44 cycles. The table takes LReg 0 to 2 and 4 to 6"""
  return lut6(x, *TANH, odd=True)
def sigmoid_fast(x:UOp) -> UOp:
  """1/(1+e^-x) by tanh_fast. Absolute error 5.9e-3. 79 cycles"""
  return tanh_fast(x*0.5)*0.5 + 0.5
def silu_fast(x:UOp) -> UOp:
  """x*sigmoid_fast(x). Absolute error 1.2e-2 for |x| < 10. 95 cycles"""
  return x*sigmoid_fast(x)

F32 = tt.SfpuFormat.FP32
def tanh_tile(d:UOp, thread:int=1) -> UOp:
  """tanh_fast by SFPLOADMACRO: one word loads 32 lanes, looks them up and stores them. 33 cycles, 8 per tile after the first"""
  setup = tuple(w for r,v in lut6_regs(*TANH).items() for w in loadi(r, v))
  return sfpmacro(d, (tt.SFPLOADMACRO(lreg=3, format=F32),), (tt.SFPLUTFP32(mode=6),), (Seq(mad=(0, 0, 0x40), store=(2, 0x40)),), setup, thread)
def recip_tile(d:UOp, thread:int=1) -> UOp:
  """1/x by SFPARECIP alone, with SFPLOADMACRO. Error 5.6e-3 for 2^-126 <= |x| < 2^126. 20 cycles, 8 per tile after the first"""
  return sfpmacro(d, (tt.SFPLOADMACRO(lreg=0, format=F32),), (tt.SFPARECIP(),), (Seq(simple=(0, 0, 0x40), store=(1, 0x40)),), (), thread)
