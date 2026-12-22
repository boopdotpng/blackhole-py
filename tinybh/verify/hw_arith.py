"""Blackhole Tensix arithmetic models in NumPy.

Standard NumPy/CPU FP32/FP16 diverges from Blackhole hardware because Blackhole uses:
  - BFP4 / BFP8 block-floating formats (shared 8-bit exp per 16 datums, sign-magnitude mantissa,
    and the `-0 -> -inf` hardware decoding quirk)
  - FPU fidelity-phase partial products (SrcA 5b+3b x SrcB 7b+1b: LoFi, HiFi2, HiFi3, HiFi4)
  - Flush-to-zero (FTZ) on subnormals
  - SFPU polynomial / LUT6 approximations (`tinybh.compiler.math`)

The SFPU expressions use NumPy rounding. Only individual operations have
Lean proofs, e.g. the initial reciprocal approximation in Blackhole.Reciprocal.
"""
from __future__ import annotations
import math
import numpy as np

# =============================================================================
# 1. Blackhole Scalar Formats (with FTZ)
# =============================================================================

def _ftz_f32(x:np.ndarray) -> np.ndarray:
  a = np.asarray(x, dtype=np.float32)
  bits = a.view(np.uint32)
  is_sub = ((bits & np.uint32(0x7F800000)) == 0) & ((bits & np.uint32(0x007FFFFF)) != 0)
  return np.where(is_sub, np.uint32(bits & np.uint32(0x80000000)), bits).view(np.float32)

def bf16_truncate(x:np.ndarray) -> np.ndarray:
  """Truncate float32 -> BF16 (as float32 value) with FTZ."""
  bits = _ftz_f32(x).view(np.uint32)
  return (bits & np.uint32(0xFFFF0000)).view(np.float32)

def bf16_round(x:np.ndarray) -> np.ndarray:
  """Round-to-nearest-even float32 -> BF16 (as float32 value) with FTZ."""
  bits = _ftz_f32(x).view(np.uint32)
  is_nan = (bits & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
  lsb = (bits >> np.uint32(16)) & np.uint32(1)
  rounded = (bits + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
  return np.where(is_nan, bits | np.uint32(0x00400000), rounded).view(np.float32)

def tf32_truncate(x:np.ndarray) -> np.ndarray:
  """Truncate float32 -> TF32 (10-bit mantissa, 8-bit exp, FTZ)."""
  bits = _ftz_f32(x).view(np.uint32)
  return (bits & np.uint32(0xFFFFE000)).view(np.float32)

def fp16_bh(x:np.ndarray) -> np.ndarray:
  """Blackhole FP16 (5-bit exp, 10-bit mantissa, FTZ on subnormals)."""
  a = np.asarray(x, dtype=np.float32)
  out = a.astype(np.float16).astype(np.float32)
  return np.where(np.abs(out) < np.float32(2.0 ** -14), np.float32(0.0), out)

def fp8_bh(x:np.ndarray, fmt:str="e4m3") -> np.ndarray:
  """Blackhole FP8 quantization (`e4m3`: bias 7, 3-bit mantissa; `e5m2`: bias 15, 2-bit mantissa, FTZ)."""
  a = np.asarray(x, dtype=np.float32)
  if fmt == "e4m3": mant_bits, bias, max_val = 3, 7, 448.0
  elif fmt == "e5m2": mant_bits, bias, max_val = 2, 15, 57344.0
  else: raise ValueError(f"unknown fp8 fmt {fmt!r}")
  sign = np.sign(a)
  mag = np.minimum(np.abs(a), np.float32(max_val))
  min_norm = np.float32(2.0 ** (1 - bias))
  # FTZ below min normal
  valid = mag >= min_norm
  m, e = np.frexp(np.where(valid, mag, np.float32(1.0)))  # mag = m * 2^e, m in [0.5, 1)
  step = np.float32(2.0 ** (mant_bits + 1))
  q_m = np.round(m * step) / step
  q = np.ldexp(q_m, e).astype(np.float32)
  q = np.minimum(q, np.float32(max_val))
  return np.where(valid, sign * q, np.float32(0.0)).astype(np.float32)

# =============================================================================
# 2. Blackhole BFP4 / BFP8 Block-Float Encode & Decode
# =============================================================================

def bfp_encode(x:np.ndarray, bits:int=4) -> np.ndarray:
  """Encode faces `(..., n, 16, 16)` float32 -> Blackhole L1 uint8 `(..., n*(1+2*bits), 16)`.
  Matches `encodeBfpDatum_safe` in `Blackhole/Precision.lean`: clears sign bit when mag == 0
  so `-0` is never emitted (hardware decodes `-0` in BFP as `-inf`)."""
  if bits not in (4, 8): raise ValueError(f"BFP bits must be 4 or 8, got {bits}")
  x = np.asarray(x, dtype=np.float32)
  row_max = np.abs(x).max(axis=-1, keepdims=True)
  raw_e = np.frexp(row_max)[1] + 126
  e = np.where(row_max == 0, 0, np.clip(raw_e, 0, 255)).astype(np.int32)
  scale = np.ldexp(np.ones_like(x, dtype=np.float32), 127 - e + (bits - 2))
  mag = np.minimum(np.round(np.abs(x) * scale), (1 << (bits - 1)) - 1).astype(np.uint8)
  # Crucial Blackhole safety rule: never set sign bit when mag == 0 (avoids -0 -> -inf)
  neg = ((x < 0) & (mag != 0)).astype(np.uint8)
  d = (mag | (neg << (bits - 1))).reshape(*x.shape[:-3], -1)
  if bits == 4: d = d[..., ::2] | (d[..., 1::2] << 4)
  exps = e.astype(np.uint8).reshape(*x.shape[:-3], -1)
  return np.concatenate([exps, d], axis=-1).reshape(*x.shape[:-3], -1, 16)

def bfp_decode(b:np.ndarray, bits:int=4, strict_neg_zero:bool=True) -> np.ndarray:
  """Decode Blackhole L1 uint8 BFP4/BFP8 `(..., n*(1+2*bits), 16)` -> `(..., n, 16, 16)` float32.
  When `strict_neg_zero=True`, faithfully models the Blackhole `-0 -> -inf` quirk."""
  if bits not in (4, 8): raise ValueError(f"BFP bits must be 4 or 8, got {bits}")
  b = np.asarray(b, dtype=np.uint8)
  flat = b.reshape(*b.shape[:-2], -1)
  face_bytes = 16 + 32 * bits
  if flat.shape[-1] % face_bytes != 0: raise ValueError(f"expected multiple of {face_bytes} bytes, got {flat.shape[-1]}")
  n = flat.shape[-1] // face_bytes
  e = flat[..., :16 * n].astype(np.int32)
  d = flat[..., 16 * n:]
  if bits == 4: d = np.stack([d & np.uint8(15), d >> np.uint8(4)], axis=-1).reshape(*d.shape[:-1], -1)
  mag_mask = np.uint8((1 << (bits - 1)) - 1)
  mag = (d & mag_mask).astype(np.float32)
  neg = (d >> np.uint8(bits - 1)) != 0
  vals = np.where(neg, -mag, mag).reshape(*b.shape[:-2], n, 16, 16)
  exps = e.reshape(*b.shape[:-2], n, 16, 1)
  out = vals * (2.0 ** (exps - 127 - (bits - 2))).astype(np.float32)
  if strict_neg_zero:
    neg_zero = ((d & mag_mask) == 0) & neg
    out = np.where(neg_zero.reshape(out.shape), np.float32(-np.inf), out)
  return out

# =============================================================================
# 3. Exact Bit-for-Bit Blackhole FPU Arithmetic (`MatrixUnitArithmetic.md`)
# =============================================================================

def fpu_mul_sig(a_sig:np.ndarray, b_sig:np.ndarray, phases:int=0) -> np.ndarray:
  """Exact 8-bit BF16 significand product under Blackhole fidelity phases.
  SrcA = 5b hi + 3b lo; SrcB = 7b hi + 1b lo. Matches `Blackhole.Precision.fpuMul`."""
  a = np.asarray(a_sig, dtype=np.uint32)
  b = np.asarray(b_sig, dtype=np.uint32)
  a_hi, a_lo = a >> 3, a & 7
  b_hi, b_lo = b >> 1, b & 1
  p1 = (a_hi * b_hi) << 4
  if phases == 1: return p1
  p2 = p1 + ((a_lo * b_hi) << 1)
  if phases == 2: return p2
  p3 = p2 + ((a_hi * b_lo) << 3)
  if phases == 3: return p3
  return p3 + (a_lo * b_lo)  # phases 0 or 4: exact HiFi4

def fpu_mul(a:np.ndarray, b:np.ndarray, phases:int=0) -> np.ndarray:
  """Bit-accurate Blackhole FPU scalar/array BF16 multiply (`SrcA=a`, `SrcB=b`) at `phases` fidelity."""
  a_bits = bf16_truncate(a).view(np.uint32) >> np.uint32(16)
  b_bits = bf16_truncate(b).view(np.uint32) >> np.uint32(16)
  a_exp = ((a_bits >> 7) & 0xFF).astype(np.int32)
  b_exp = ((b_bits >> 7) & 0xFF).astype(np.int32)
  a_zero = a_exp == 0
  b_zero = b_exp == 0
  a_sig = np.where(a_zero, 0, 128 | (a_bits & 0x7F)).astype(np.uint32)
  b_sig = np.where(b_zero, 0, 128 | (b_bits & 0x7F)).astype(np.uint32)
  prod_sig = fpu_mul_sig(a_sig, b_sig, phases).astype(np.float64)
  sign = np.where(((a_bits ^ b_bits) >> 15) != 0, -1.0, 1.0)
  exp = a_exp + b_exp - 254 - 14
  res = sign * np.ldexp(prod_sig, exp)
  res = np.where(a_zero | b_zero, 0.0, res)
  return res.astype(np.float32)

def _f32_to_src19_parts(x:np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Convert float32 (already BF16/TF32) to `(sign, exp8, man10)` matching `MatrixUnitArithmetic.md`."""
  bits = np.asarray(x, dtype=np.float32).view(np.uint32)
  sign = (bits >> np.uint32(31)).astype(np.int32)
  exp = ((bits >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32)
  man10 = ((bits >> np.uint32(13)) & np.uint32(0x3FF)).astype(np.int64)
  return sign, exp, man10

def _lane_sum8(a_sign:np.ndarray, a_exp:np.ndarray, a_man10:np.ndarray,
               b_sign:np.ndarray, b_exp:np.ndarray, b_man10:np.ndarray,
               phase:int) -> tuple[np.ndarray, np.ndarray]:
  """Exact vectorized `LaneSumOfProducts` over last axis of size 8 (10 fractional bits)."""
  zero = (a_exp == 0) | (b_exp == 0)
  exp_sum = np.where(zero, 0, a_exp + b_exp)
  max_exp = exp_sum.max(axis=-1, keepdims=True)
  a_bits = ((a_man10 >> 1) & 0x1F) if (phase & 1) else (0x10 | (a_man10 >> 6))
  b_bits = ((b_man10 & 0xF) << 3) if (phase & 2) else (0x40 | (b_man10 >> 4))
  prod = np.where(zero, 0, a_bits * b_bits)
  shift = max_exp - exp_sum
  aligned = np.where(shift >= 16, 0, (((prod << 1) >> np.minimum(shift, 16)) + 1) >> 1)
  signed = np.where(a_sign != b_sign, -aligned, aligned)
  s = signed.sum(axis=-1, dtype=np.int64)
  phase_adj = (5 if (phase & 1) else 0) + (7 if (phase & 2) else 0)
  out_exp = (max_exp[..., 0] - 127 - phase_adj) & 0x3FF
  underflow = (out_exp == 0) | (out_exp >= 512)
  return np.where(underflow, 0, out_exp), np.where(underflow, 0, s)

def _shift_round(x:np.ndarray, n:np.ndarray) -> np.ndarray:
  """Exact `ShiftRound`: x / 2^n rounded to nearest, ties toward +inf."""
  n_safe = np.minimum(n, 62)
  # When n == 0 -> x; when n >= 63 -> 0; else (x + (1 << (n-1))) >> n
  bias = np.where(n == 0, 0, np.int64(1) << np.maximum(n_safe - 1, 0))
  shifted = (x + bias) >> n_safe
  return np.where(n == 0, x, np.where(n >= 63, 0, shifted))

def _lane_pair_accum(r0_exp:np.ndarray, r0_sum:np.ndarray, r1_exp:np.ndarray, r1_sum:np.ndarray,
                     dst_bits:np.ndarray, fp32:bool=True) -> np.ndarray:
  """Exact vectorized `LanePairResult` from `MatrixUnitArithmetic.md` (returns uint32 FP32 bits)."""
  d_sign = ((dst_bits >> np.uint32(31)) & np.uint32(1)).astype(np.int64)
  d_exp = ((dst_bits >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int64)
  d_man = (dst_bits & np.uint32(0x7FFFFF)).astype(np.int64)
  d_zero = d_exp == 0
  d_full = np.where(d_zero, 0, 0x800000 | d_man)
  exp = np.maximum(np.maximum(r0_exp, r1_exp), d_exp)
  low = 0 if fp32 else 13
  acc = _shift_round(r0_sum << (13 - low), np.minimum(exp - r0_exp, 31)) << low
  acc = acc + (_shift_round(r1_sum << (13 - low), np.minimum(exp - r1_exp, 31)) << low)
  d_term = _shift_round(d_full, np.minimum(exp - d_exp, 31) + low) << low
  acc = acc + np.where(d_sign != 0, -d_term, d_term)

  sign = (acc < 0).astype(np.uint32)
  mag = np.abs(acc).astype(np.uint64)
  is_zero = (exp == 0) | (mag == 0)
  # Position of MSB of mag (0..31)
  top = np.where(mag == 0, 0, np.floor(np.log2(np.maximum(mag, 1).astype(np.float64))).astype(np.int64))
  # Correct any float64 log2 edge for exact powers of 2
  top = np.where((mag > 0) & ((np.uint64(1) << (top.astype(np.uint64) + 1)) <= mag), top + 1, top)
  top = np.where((mag > 0) & ((np.uint64(1) << top.astype(np.uint64)) > mag), top - 1, top)
  res_exp = exp + top - 23
  norm = np.where(top <= 28, mag << (28 - np.minimum(top, 28)).astype(np.uint64), mag >> np.maximum(top - 28, 0).astype(np.uint64))
  dropped = 5 if fp32 else 21
  rounded = (norm >> np.uint64(dropped)) + ((norm >> np.uint64(dropped - 1)) & np.uint64(1))
  carry = (rounded >> np.uint64(29 - dropped)) != 0
  rounded = np.where(carry, rounded >> np.uint64(1), rounded)
  res_exp = np.where(carry, res_exp + 1, res_exp)
  man = ((rounded << np.uint64(dropped - 5)) & np.uint64(0x7FFFFF)).astype(np.uint32)

  out = (sign << np.uint32(31)) | (res_exp.astype(np.uint32) << np.uint32(23)) | man
  out = np.where(res_exp >= 255, (sign << np.uint32(31)) | np.uint32(255 << 23), out)
  out = np.where(is_zero | (res_exp <= 0) | (res_exp >= 512), np.uint32(0), out)
  return out.astype(np.uint32)

def fpu_matvec(W:np.ndarray, x:np.ndarray, phases:int=0, dst_dtype:str="f32", relu:bool=False) -> np.ndarray:
  """Bit-accurate Blackhole FPU matrix-vector product `y = W @ x` (`SrcA=W`, `SrcB=x`),
  implementing the exact 8-multiplier lane + 10-bit fixed-point alignment + Dst rounding of
  `MatrixUnitArithmetic.md`. `W`: [N, K] float32 (BF16/BFP-decoded), `x`: [K] float32."""
  W = np.asarray(W, dtype=np.float32)
  x = np.asarray(x, dtype=np.float32)
  n, k = W.shape
  assert x.shape == (k,) and k % 16 == 0
  n_phases = 4 if phases == 0 else phases
  fp32 = dst_dtype == "f32"
  if dst_dtype not in ("f32", "bf16"): raise ValueError(f"unsupported dst_dtype {dst_dtype!r}")

  a_sign, a_exp, a_man = _f32_to_src19_parts(W)
  b_sign, b_exp, b_man = _f32_to_src19_parts(x)
  dst_bits = np.zeros(n, dtype=np.uint32)

  # Each MVMUL tile multiplies 16 K elements split across r0 (0..7) and r1 (8..15),
  # issuing fidelity phases 0..n_phases-1 in order (each rounding into Dst once).
  for k0 in range(0, k, 16):
    a0s, a0e, a0m = a_sign[:, k0:k0+8], a_exp[:, k0:k0+8], a_man[:, k0:k0+8]
    a1s, a1e, a1m = a_sign[:, k0+8:k0+16], a_exp[:, k0+8:k0+16], a_man[:, k0+8:k0+16]
    b0s, b0e, b0m = b_sign[None, k0:k0+8], b_exp[None, k0:k0+8], b_man[None, k0:k0+8]
    b1s, b1e, b1m = b_sign[None, k0+8:k0+16], b_exp[None, k0+8:k0+16], b_man[None, k0+8:k0+16]
    for ph in range(n_phases):
      r0_exp, r0_sum = _lane_sum8(a0s, a0e, a0m, b0s, b0e, b0m, ph)
      r1_exp, r1_sum = _lane_sum8(a1s, a1e, a1m, b1s, b1e, b1m, ph)
      dst_bits = _lane_pair_accum(r0_exp, r0_sum, r1_exp, r1_sum, dst_bits, fp32=fp32)

  acc = dst_bits.view(np.float32)
  return np.maximum(acc, np.float32(0.0)) if relu else acc

def fpu_matvec_split_l1acc(W:np.ndarray, x:np.ndarray, slab_tiles:int, phases:int=0,
                           dst_dtype:str="f32", l1_dtype:str="bf16") -> np.ndarray:
  """Bit-accurate split accumulation matching `pack(..., l1_acc=True)` in `examples/matmul.py`:
  accumulates each slab of `slab_tiles` K-tiles (16*slab_tiles elems) in `dst_dtype` Dst,
  then adds into `l1_dtype` L1 (rounding once per slab to `l1_dtype`, per `lower.py:944`)."""
  W = np.asarray(W, dtype=np.float32)
  x = np.asarray(x, dtype=np.float32)
  n, k = W.shape
  slab_k = slab_tiles * 16
  assert k % slab_k == 0
  l1_acc = np.zeros(n, dtype=np.float32)
  for k0 in range(0, k, slab_k):
    slab_dst = fpu_matvec(W[:, k0:k0+slab_k], x[k0:k0+slab_k], phases=phases, dst_dtype=dst_dtype)
    if k0 == 0:
      l1_acc = bf16_round(slab_dst) if l1_dtype == "bf16" else slab_dst
    else:
      # Packer adds FP32 Dst + L1 and rounds once to l1_dtype
      s = np.float32(l1_acc + slab_dst)
      l1_acc = bf16_round(s) if l1_dtype == "bf16" else s
  return l1_acc

# =============================================================================
# 4. Blackhole SFPU Math Models (mirrors `tinybh.compiler.math`)
# =============================================================================

_LOG2E = np.float32(1.0 / math.log(2.0))
_LN2 = np.float32(math.log(2.0))
_BIG = np.float32(1.5 * 2**23)

def _poly(x:np.ndarray, *cs:float) -> np.ndarray:
  y = np.float32(x * np.float32(cs[0]) + np.float32(cs[1]))
  for c in cs[2:]: y = np.float32(y * x + np.float32(c))
  return y

def _scale2(y:np.ndarray, t:np.ndarray) -> np.ndarray:
  return (np.asarray(y, np.float32).view(np.int32) + (np.asarray(t, np.float32).view(np.int32) << np.int32(23))).view(np.float32)

# BlackholeA0 SFPARECIP.md, mode 0. Rounding the reciprocal at each bin's
# midpoint reproduces all 128 documented entries (including the implicit bit).
_RECIP_LUT = np.array([((65536 + 128 + i) // (257 + 2*i) - 128) << 16 for i in range(128)], dtype=np.uint32)

def _arecip(x:np.ndarray) -> np.ndarray:
  """FP32 reciprocal seed before refinement, including the ISA's flush thresholds."""
  bits = np.asarray(x, dtype=np.float32).view(np.uint32)
  sign = bits & np.uint32(0x80000000)
  mag = bits & np.uint32(0x7fffffff)
  exp = (mag >> np.uint32(23)).astype(np.int32)
  frac = _RECIP_LUT[(mag >> np.uint32(16)) & np.uint32(127)]
  normal = ((np.int32(253) - exp).astype(np.uint32) << np.uint32(23)) | frac
  seed = np.where(exp == 0, np.uint32(0x7f800000), np.where(exp < 253, normal, np.uint32(0)))
  return (sign | seed).view(np.float32)

def sfpu_recip(x:np.ndarray) -> np.ndarray:
  x = np.asarray(x, dtype=np.float32)
  y = _arecip(x)
  e = np.float32(1.0) - x * y
  return np.float32(y * (e * e + e) + y)

def sfpu_exp2(x:np.ndarray) -> np.ndarray:
  x = np.clip(np.asarray(x, dtype=np.float32), np.float32(-127.0), np.float32(128.0))
  t = np.float32(x + _BIG)
  f = np.float32(x - np.float32(t - _BIG))
  return _scale2(_poly(f, 0.00132644537, 0.00967172533, 0.0555073619, 0.240222394, 0.693147004, 1.0), t)

def sfpu_exp(x:np.ndarray) -> np.ndarray:
  underflow = np.asarray(x, dtype=np.float32) < np.float32(-87.33)
  x = np.clip(np.asarray(x, dtype=np.float32), np.float32(-87.33), np.float32(88.72))
  t = np.float32(x * _LOG2E + _BIG)
  r = np.float32(x - np.float32(t - _BIG) * _LN2)
  y = _scale2(_poly(r, 0.00831239857, 0.0418912806, 0.166671202, 0.499992251, 1.0, 1.0), t)
  return np.where(underflow, np.float32(0), y)

def sfpu_log2(x:np.ndarray) -> np.ndarray:
  x = np.asarray(x, dtype=np.float32)
  i = x.view(np.int32)
  n = (i - np.int32(0x3f3504f3)) >> np.int32(23)
  f = (i - (n << np.int32(23))).view(np.float32) - np.float32(1.0)
  p = _poly(f, -0.145811826, 0.234042615, -0.248876914, 0.287098676, -0.360239625, 0.480923235, -0.721352816, 1.4426949)
  return np.float32(p * f + n.astype(np.float32))

def _sfpu_rsqrt_core(x:np.ndarray, cs:tuple[float, ...]):
  x = np.asarray(x, dtype=np.float32)
  y = (np.int32(0x5f3759df) - (x.view(np.int32) >> np.int32(1))).view(np.float32)
  q = np.float32(x * y)
  e = np.float32(1.0) - np.float32(q * y)
  return y, q, np.float32(_poly(e, *cs) * e)

def sfpu_rsqrt(x:np.ndarray) -> np.ndarray:
  y, _, p = _sfpu_rsqrt_core(x, (0.274292707, 0.314002633, 0.374999791, 0.499998182))
  return np.float32(y * p + y)

def sfpu_sqrt(x:np.ndarray) -> np.ndarray:
  _, q, p = _sfpu_rsqrt_core(x, (0.274292707, 0.314002633, 0.374999791, 0.499998182))
  return np.float32(q * p + q)

def sfpu_sigmoid(x:np.ndarray) -> np.ndarray:
  return sfpu_recip(sfpu_exp(np.asarray(x, dtype=np.float32) * np.float32(-1.0)) + np.float32(1.0))

def sfpu_tanh(x:np.ndarray) -> np.ndarray:
  u = np.clip(np.asarray(x, dtype=np.float32) * np.float32(-2.0), np.float32(-20.0), np.float32(20.0))
  t = np.float32(u * _LOG2E + _BIG)
  r = np.float32(u - np.float32(t - _BIG) * _LN2)
  s = _scale2(np.ones_like(r, dtype=np.float32), t)
  e = np.float32(s * np.float32(_poly(r, 0.00833809469, 0.0418736599, 0.166668326, 0.49999395, 1.0) * r) + np.float32(s - np.float32(1.0)))
  return np.float32(e * np.float32(-1.0) * sfpu_recip(e + np.float32(2.0)))

def sfpu_tanh_fast(x:np.ndarray) -> np.ndarray:
  """6-piece LUT approximation matching `tinybh.compiler.math.tanh_fast`."""
  x = np.asarray(x, dtype=np.float32)
  ax = np.abs(x)
  # Breakpoints in SFPLUTFP32 mode 6: [0, 0.5, 1, 1.5, 2, 3, inf)
  slopes = (0.92431640625, 0.59912109375, 0.287109375, 0.11773681640625, 0.0310211181640625, 0.0)
  biases = (0.007061004638671875, 0.17431640625, 0.48193359375, 0.73193359375, 0.90576171875, 0.99755859375)
  idx = np.digitize(ax, [0.5, 1.0, 1.5, 2.0, 3.0])
  y = np.asarray(slopes, np.float32)[idx] * ax + np.asarray(biases, np.float32)[idx]
  return np.where(x < 0, -y, y).astype(np.float32)
