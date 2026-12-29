"""SFPU roofline (macros, transcendentals, i32/bools, intrinsics, reductions, shuffles, fusions, random DAGs) & offline codegen."""
from __future__ import annotations

import operator

import numpy as np
import pytest

import tinybh as bh
from tinybh import dtypes
from tinybh.autogen import cfg, tensix as tt
from tinybh.compiler.ir import MATH, UNPACK
from .harness import FACES, O, TRIPS, Steady, check, hw, inner_loop, lower, mop_config, profile, read_l1, reload, tx, upload_l1

FAST_MACROS = {"recip": (1, 1), "tanh": (1, 1), "sigmoid": (3, 1), "silu": (3, 1), "gelu": (3, 1), "exp": (19, 16), "exp2": (19, 16)}


def fast(name): return operator.methodcaller(name, fast=True)
def sig(v): return 1 / (1 + np.exp(-np.clip(v, -40, 40)))
def gelu(v): return v * sig(1.59576912 * v * (1 + 0.044715 * v * v))


def exact_lut6(v, name):
  from tinybh.compiler import sfpu as _sfpu
  slopes, offsets, cut, odd = _sfpu._LUTS[name]
  av = np.abs(v).astype(np.float32)
  edges = (0.5, 1.0, 1.5, 2.0, float(cut))
  idx = np.searchsorted(edges, av, side="right")
  s = np.asarray(slopes, dtype=np.float32)[idx]
  b = np.asarray(offsets, dtype=np.float32)[idx]
  out = s * av + b
  if odd: out = np.copysign(out, v)
  if name == "sigmoid_fast": out = out + 0.5
  elif name in ("silu_fast", "gelu_fast"): out = v * 0.5 + out
  return out.astype(np.float32)


def vector(g, x, *, trips, op):
  for _, c in g.loop(trips, carry=dict(v=x)): c.next(v=op(c.v))
  return c.v.pack()


def rms_norm(v): return v * ((v * v).sum() * (1 / 64) + 1e-5).rsqrt(fast=True)
def softmax(v):
  e = (v - v.max()).exp(fast=True)
  return e * e.sum().recip(fast=True)
def four_live(v):
  a, b, c, d = v[0], v[1], v[2], v[3]
  return (a * b + c * d) * (a * c + b * d) + (a * d + b * c)
def typed_stack(v):
  i, mask = v.cast(dtypes.i32), v < 0.
  values = bh.stack(i[2], i[0])
  return bh.stack(mask[0], mask[2]).where(values.cast(dtypes.f32), 3.)


MACRO_FAST = (
  ("exp", lambda v: v.exp(fast=True) * -0.25, lambda v: np.exp(v) * -0.25, 5.4, 6.6),
  ("exp2", lambda v: v.exp2(fast=True) * -0.25, lambda v: np.exp2(v) * -0.25, 5.4, 6.4),
  ("recip", lambda v: v.recip(fast=True) * 1.5, lambda v: 1.5 / v, 4.0, 4.4),
)
FUSED_FAST = (
  ("sigmoid", lambda v: v.sigmoid(fast=True) * 0.5, lambda v: sig(v) * 0.5, 5, 5.0, 8.5),
  ("silu", lambda v: v.silu(fast=True) * 0.5, lambda v: v * sig(v) * 0.5, 6, 6.0, 9.5),
  ("tanh", lambda v: v.tanh(fast=True) * 0.5, lambda v: np.tanh(v) * 0.5, 4, 4.0, 6.5),
  ("gelu", lambda v: v.gelu(fast=True) * 0.5, lambda v: gelu(v) * 0.5, 6, 6.0, 9.5),
  ("rsqrt", lambda v: v.rsqrt(fast=True) * 0.5, lambda v: 0.5 / np.sqrt(v), 16, 8.0, 8.5),
)


def _iter_ref(ref, x):
  def f(n):
    y = x
    for _ in range(n): y = ref(y)
    return y
  return f


@hw
@pytest.mark.parametrize("name,fn,ref,floor_32,limit_32,domain,rtol,atol", [
  # Basic arithmetic & unary (32-lane hardware floor vs current limit)
  ("neg", lambda v: -v, np.negative, 3, 3.2, "sym", 0, 0),
  ("abs", abs, np.abs, 3, 3.2, "sym", 0, 0),
  ("add", lambda v: v + 1.0, lambda v: v + 1.0, 3, 3.2, "sym", 0, 0),
  ("sub", lambda v: v - v, np.zeros_like, 3, 3.2, "sym", 0, 0),
  ("mul", lambda v: v * -1.0, np.negative, 3, 3.2, "sym", 0, 0),
  ("fused mad", lambda v: v * -1.0 + 3.0, lambda v: 3.0 - v, 3, 3.2, "sym", 0, 0),
  ("div scalar", lambda v: v / 2.0, lambda v: v / 2.0, 3, 3.2, "sym", 0, 0),
  ("div", lambda v: v / (abs(v) + 1.0), lambda v: v / (abs(v) + 1.0), 9, 9.4, "sym", 1e-5, 1e-6),
  ("min", lambda v: v.minimum(0.0), lambda v: np.minimum(v, 0.0), 3, 4.2, "sym", 0, 0),
  ("max_abs", lambda v: v.maximum(v * -1.0), np.abs, 4, 5.2, "sym", 0, 0),
  ("trunc", lambda v: v.trunc(), np.trunc, 13, 13.5, "sym", 0, 0),
  ("cast f32->i32->f32", lambda v: v.cast(dtypes.i32).cast(dtypes.f32), np.trunc, 13, 13.5, "sym", 0, 0),
  ("predicated abs", lambda v: (v < 0.0).where(-v, v), np.abs, 8, 8.4, "sym", 0, 0),
  ("bitcast xor+and", lambda v: ((v.bitcast(dtypes.i32) ^ 0x800000) & 0x7FFFFFFF).bitcast(dtypes.f32),
   lambda v: ((v.view(np.int32) ^ 0x800000) & 0x7FFFFFFF).view(np.float32), 4, 4.2, "sym", 0, 0),
  ("shift i32", lambda v: ((v.cast(dtypes.i32) << 1) >> 1).cast(dtypes.f32), np.trunc, 15, 15.6, "sym", 0, 0),
  # Exact transcendentals (hw floor = raw non-bubble instruction count/32L!)
  ("recip", lambda v: v.recip(), np.reciprocal, 6, 6.4, "pos", 1e-4, 1e-6),
  ("sqrt", lambda v: v.sqrt(), np.sqrt, 11, 11.5, "pos", 1e-5, 1e-6),
  ("rsqrt", lambda v: v.rsqrt(), lambda v: 1 / np.sqrt(v), 11, 11.5, "pos", 1e-5, 1e-6),
  ("exp_scale", lambda v: v.exp() * -0.25, lambda v: np.exp(v) * -0.25, 20, 29.0, "pos", 1e-5, 1e-6),
  ("exp2_scale", lambda v: v.exp2() * -0.25, lambda v: np.exp2(v) * -0.25, 16, 27.0, "pos", 1e-5, 1e-6),
  ("log2_bias", lambda v: v.log2() + 3.0, lambda v: np.log2(v) + 3.0, 24, 31.0, "pos", 1e-5, 1e-6),
  ("log_bias", lambda v: v.log() + 3.0, lambda v: np.log(v) + 3.0, 25, 33.5, "pos", 1e-5, 1e-6),
  ("sigmoid", lambda v: v.sigmoid(), sig, 25, 37.5, "pos", 1e-5, 1e-6),
  ("silu", lambda v: v.silu(), lambda v: v * sig(v), 28, 40.5, "pos", 1e-5, 1e-6),
  ("tanh", lambda v: v.tanh(), np.tanh, 36, 49.5, "pos", 3e-4, 1e-6),
  ("gelu", lambda v: v.gelu(), gelu, 40, 52.5, "pos", 1e-5, 1e-6),
  # Fast transcendentals & load macros
  ("rsqrt_fast", fast("rsqrt"), lambda v: 1 / np.sqrt(v), 7, 7.4, "pos", 0.02, 0.01),
  ("recip_fast", fast("recip"), np.reciprocal, 1, 1.15, "pos", 0.02, 0.01),
  ("sigmoid_fast", fast("sigmoid"), sig, 3, 3.3, "pos", 0.06, 0.02),
  ("silu_fast", fast("silu"), lambda v: v * sig(v), 3, 3.3, "pos", 0.06, 0.02),
  ("gelu_fast", fast("gelu"), gelu, 3, 3.3, "pos", 0.06, 0.02),
  ("tanh_fast", fast("tanh"), lambda v: exact_lut6(v, "tanh_fast"), 1, 1.15, "tanh0", 1e-5, 1e-6),
  # Row reductions
  ("row_max", lambda v: v.max(over=bh.cols), lambda v: np.broadcast_to(v.max(-1, keepdims=True), v.shape), 7.5, 13.5, "sym", 0, 0),
  ("row_mean", lambda v: (v * 0.0625).sum(over=bh.cols),
   lambda v: np.broadcast_to(v.mean(-1, keepdims=True), v.shape), 10.5, 16.5, "sym", 1e-5, 1e-6),
], ids=lambda v: v if isinstance(v, str) else "")
def test_sfpu_issue_roofline(card, name, fn, ref, floor_32, limit_32, domain, rtol, atol):
  rng = np.random.default_rng(24)
  if domain == "pos": x = rng.uniform(0.5, 2.0, (FACES, 16, 16)).astype(np.float32)
  elif domain == "tanh0": x = rng.uniform(-0.45, 0.45, (FACES, 16, 16)).astype(np.float32)
  else: x = rng.integers(-18, 15, (FACES, 16, 16)).astype(np.float32) / 4
  n32 = FACES * 8
  profile(card, f"sfpu {name}", vector, dtypes.f32, (x,), _iter_ref(ref, x), TRIPS,
          Steady(n32 * floor_32, n32 * limit_32), op=fn, rtol=rtol, atol=atol)


@hw
def test_sfpu_wide_domains_and_all_lut_pieces(card):
  """Verify transcendentals, fast LUTs, exp/tanh clamps, and negative divisors over full domains."""
  rng = np.random.default_rng(71)
  wide = np.concatenate([
    rng.uniform(-6.0, 6.0, (8, 16, 16)),
    rng.uniform(-140.0, 140.0, (4, 16, 16)),
    np.broadcast_to(np.array([-130, -89, -25, -4.5, -3.5, -2.5, -1.75, -1.25, -0.75, -0.25, 0.0, 0.25, 0.75, 1.75, 3.5, 90],
                             np.float32), (4, 16, 16)),
  ], axis=0).astype(np.float32)
  for name, fn, ref, rtol, atol in [
    ("tanh_fast all pieces", fast("tanh"), lambda v: exact_lut6(v, "tanh_fast"), 1e-5, 1e-5),
    ("sigmoid_fast all pieces", fast("sigmoid"), lambda v: exact_lut6(v, "sigmoid_fast"), 1e-5, 1e-5),
    ("silu_fast all pieces", fast("silu"), lambda v: exact_lut6(v, "silu_fast"), 1e-4, 1e-4),
    ("gelu_fast all pieces", fast("gelu"), lambda v: exact_lut6(v, "gelu_fast"), 1e-4, 1e-4),
    ("sigmoid exact wide", lambda v: v.sigmoid(), lambda v: sig(v), 1e-5, 1e-6),
    ("silu exact wide", lambda v: v.silu(), lambda v: v * sig(v), 1e-4, 1e-5),
    ("tanh exact wide+clamp", lambda v: v.tanh(), np.tanh, 3e-4, 1e-5),
    ("gelu exact wide", lambda v: v.gelu(), gelu, 1e-4, 1e-4),
  ]:
    w = wide[:8] if "silu" in name or "gelu" in name else wide
    bx = upload_l1(card, w, dtypes.f32)
    try:
      out = bh.kernel(lambda g, v, f=fn: f(v).pack(), cores=1)(bx)
      try: np.testing.assert_allclose(read_l1(out), ref(w), rtol=rtol, atol=atol)
      finally: out.free()
    finally: bx.free()

  x = rng.uniform(-10, 4, (FACES, 16, 16)).astype(np.float32)
  for name, ref, floor, limit in [
    ("exp_fast", np.exp, 240.0, 510.0),
    ("exp2_fast", np.exp2, 240.0, 510.0),
    ("exp", np.exp, 2400.0, 3500.0),
    ("exp2", np.exp2, 1900.0, 3250.0),
    ("log2", np.log2, 2900.0, 3900.0),
  ]:
    data = x + 11 if name == "log2" else x
    cheap = name.endswith("_fast")
    fn = fast(name.removesuffix("_fast")) if cheap else operator.methodcaller(name)
    profile(card, f"sfpu reload {name}", reload, dtypes.f32, (data,), ref(data), 1024,
            Steady(floor, limit), op=fn, rtol=0.035 if cheap else 1e-5, atol=1e-6)

  neg_div = np.where(np.abs(wide[:4]) < 0.25, -1.5, wide[:4]).astype(np.float32)
  bx = upload_l1(card, neg_div, dtypes.f32)
  try:
    out = bh.kernel(lambda g, v: (1.0 / v).pack(), cores=1)(bx)
    try: np.testing.assert_allclose(read_l1(out), 1.0 / neg_div, rtol=1e-5, atol=1e-6)
    finally: out.free()
  finally: bx.free()

  for dt, step in [(dtypes.bf16, 2.0**-7), (dtypes.f16, 2.0**-10)]:
    lo = 1 + np.random.default_rng(23).integers(0, 120, (FACES, 16, 16)).astype(np.float32) * step
    def chk_sr(actual, lo=lo, step=step): np.testing.assert_array_equal(np.unique(actual - lo), [0.0, step])
    profile(card, f"sfpu stoch_round {dt.name}", reload, dtypes.f32, (lo + step / 2,),
            lambda _, chk=chk_sr: chk, 2048, Steady(384.0, 575.0), op=lambda v, dt=dt: v.stoch_round(dt))

  # 5. SFP_STOCH_RND integer quantization modes (f32 -> u8/i8/u16/i16 and i32 -> u8/i8 with shift)
  qf = np.concatenate([
    np.full((1, 16, 16), 42.5, np.float32),
    np.full((1, 16, 16), -42.5, np.float32),
    np.array([np.linspace(-40000.0, 70000.0, 256, dtype=np.float32).reshape(16, 16)]),
  ], axis=0)
  qi = np.concatenate([
    np.full((1, 16, 16), (42 << 4) + 8, np.int32),
    np.full((1, 16, 16), -((42 << 4) + 8), np.int32),
    np.array([np.linspace(-4000, 8000, 256, dtype=np.int32).reshape(16, 16)]),
  ], axis=0)
  @bh.kernel(cores=1)
  def stoch_int_modes(g, xf, xi):
    return (
      xf.stoch_round(dtypes.u8).pack(dtypes.i32),
      xf.stoch_round(dtypes.i8).pack(dtypes.i32),
      xf.stoch_round(dtypes.u16).pack(dtypes.i32),
      xf.stoch_round(dtypes.i16).pack(dtypes.i32),
      xi.stoch_round(dtypes.u8, shift=4).pack(dtypes.i32),
      xi.stoch_round(dtypes.i8, shift=4).pack(dtypes.i32),
    )
  bqf, bqi = upload_l1(card, qf, dtypes.f32), upload_l1(card, qi, dtypes.i32)
  try:
    ou8, oi8, ou16, oi16, oiu8, oii8 = stoch_int_modes(bqf, bqi)
    try:
      for arr, lo_b, hi_b in ((read_l1(ou8), 0, 255), (read_l1(oi8), -127, 127),
                              (read_l1(ou16), 0, 65535), (read_l1(oi16), -32767, 32767),
                              (read_l1(oiu8), 0, 255), (read_l1(oii8), -127, 127)):
        assert arr.min() >= lo_b and arr.max() <= hi_b
        assert set(np.unique(arr[0])).issubset({42, 43}) and len(np.unique(arr[0])) == 2
      assert set(np.unique(read_l1(oi8)[1])).issubset({-43, -42}) and len(np.unique(read_l1(oi8)[1])) == 2
      assert set(np.unique(read_l1(oii8)[1])).issubset({-43, -42}) and len(np.unique(read_l1(oii8)[1])) == 2
      assert read_l1(ou8)[2, 0, 0] == 255 and read_l1(oi8)[2, 0, 0] == -127 and read_l1(oi8)[2, -1, -1] == 127
      assert read_l1(ou16)[2, -1, -1] == 65535 and read_l1(oi16)[2, 0, 0] == -32767 and read_l1(oi16)[2, -1, -1] == 32767
    finally:
      for o in (ou8, oi8, ou16, oi16, oiu8, oii8): o.free()
  finally:
    bqf.free(); bqi.free()


@hw
@pytest.mark.parametrize("name,fn,ref,floor_32,limit_32,wide_in,rtol,atol", [
  *((f"fused_{n}_fast", fn, ref, fl, lim, False, 0.06, 0.02) for n, fn, ref, _, fl, lim in FUSED_FAST),
  *((f"macro_{n}_fast", fn, ref, fl, lim, n in ("exp", "exp2"), 0.035 if n in ("exp", "exp2") else 0.06,
     1e-7 if n in ("exp", "exp2") else 0.02) for n, fn, ref, fl, lim in MACRO_FAST),
], ids=lambda v: v if isinstance(v, str) else "")
def test_sfpu_fused_and_macro_fast(card, name, fn, ref, floor_32, limit_32, wide_in, rtol, atol):
  x = np.random.default_rng(82 if wide_in else 24).uniform(-10 if wide_in else 0.5, 4 if wide_in else 2.0, (FACES, 16, 16)).astype(np.float32)
  n32 = FACES * 8
  profile(card, name, vector, dtypes.f32, (x,), _iter_ref(ref, x), TRIPS,
          Steady(n32 * floor_32, n32 * limit_32), op=fn, rtol=rtol, atol=atol)


@hw
def test_sfpu_i32_bools_and_comparisons(card):
  """Cover SFPU integer, sign-magnitude, variable ==/!=, -0.0, compound bool & mixed _common paths."""
  rng = np.random.default_rng(404)
  a = rng.integers(-8, 9, (1, 16, 16)).astype(np.float32) / 2
  b = rng.integers(-8, 9, (1, 16, 16)).astype(np.float32) / 2
  a[0, 0, :4] = [-0.0, 0.0, -0.0, 1.5]
  b[0, 0, :4] = [0.0, -0.0, -0.0, 1.5]
  @bh.kernel(cores=1)
  def flt_cmp_and_bools(g, x, y):
    p_eq = x == y
    p_ne = x != y
    p_eq1 = x == 1.5
    p_lt = x < y
    p_and = (x < 0.0) & (y > 0.0)
    p_or = (x < -1.0) | (y > 1.0)
    p_demorgan = ~((x >= 0.0) & (y <= 0.0))
    p_xor = (x < 0.0) ^ (y < 0.0)
    p_beq = (x < 0.0) == (y < 0.0)
    p_nested = (x < 0.0).where(y < 0.0, y > 1.0)
    p_cast = x.cast(dtypes.bool)
    return (
      p_eq.where(1.0, -1.0).pack(),
      p_ne.where(1.0, -1.0).pack(),
      p_eq1.where(1.0, -1.0).pack(),
      p_lt.where(1.0, -1.0).pack(),
      p_and.where(x, y).pack(),
      p_or.where(x, y).pack(),
      p_demorgan.where(1.0, 0.0).pack(),
      p_xor.where(1.0, 0.0).pack(),
      p_beq.where(1.0, 0.0).pack(),
      p_nested.where(x + y, x - y).pack(),
      p_cast.where(1.0, 0.0).pack(),
    )
  ba, bb = upload_l1(card, a, dtypes.f32), upload_l1(card, b, dtypes.f32)
  try:
    outs = flt_cmp_and_bools(ba, bb)
    refs = (
      np.where(a == b, 1.0, -1.0),
      np.where(a != b, 1.0, -1.0),
      np.where(a == 1.5, 1.0, -1.0),
      np.where(a < b, 1.0, -1.0),
      np.where((a < 0) & (b > 0), a, b),
      np.where((a < -1) | (b > 1), a, b),
      np.where(~((a >= 0) & (b <= 0)), 1.0, 0.0),
      np.where((a < 0) ^ (b < 0), 1.0, 0.0),
      np.where((a < 0) == (b < 0), 1.0, 0.0),
      np.where(np.where(a < 0, b < 0, b > 1), a + b, a - b),
      np.where(a != 0, 1.0, 0.0),
    )
    try:
      for out, ref in zip(outs, refs, strict=True):
        np.testing.assert_array_equal(read_l1(out), ref.astype(np.float32))
    finally:
      for o in outs: o.free()
  finally:
    ba.free(); bb.free()

  ia = rng.integers(-5000, 5000, (2, 16, 16), dtype=np.int32)
  ib = rng.integers(-5000, 5000, (2, 16, 16), dtype=np.int32)
  ia[0, 0, :5] = np.array([-2048, -1, 0, 1, 2047], dtype=np.int32)
  ib[0, 0, :5] = np.array([-5, -1, 0, 5, -2048], dtype=np.int32)
  @bh.kernel(cores=1)
  def i32_all(g, x, y, fx):
    o_arith = ((x + 17) - (y * 4) + (x * -1) + (-y) + 5000).pack(dtypes.i32)
    o_bit = ((~x) | (y & 0xFF) ^ (x >> 2) ^ (y << 3)).pack(dtypes.i32)
    o_min_neg = x.minimum(y).pack(dtypes.i32)
    o_max_neg = x.maximum(y).pack(dtypes.i32)
    o_min_pos = x.minimum(5).pack(dtypes.i32)
    o_cmp_signed = (x < y).where(1, 0).pack(dtypes.i32)
    o_cmp_negc = (x < -10).where(1, 0).pack(dtypes.i32)
    o_cmp_posc = (x < 5).where(1, 0).pack(dtypes.i32)
    o_common = (fx + x).pack(dtypes.f32)
    o_refmax = bh.sfpu.maximum(1.5, fx).pack(dtypes.f32)
    o_mul24_lo = bh.sfpu.mul24(x, y).pack(dtypes.i32)
    o_mul24_hi = bh.sfpu.mul24(x, y, upper=True).pack(dtypes.i32)
    o_imul32 = (x * y).pack(dtypes.i32)
    o_imul_c = (x * 3).pack(dtypes.i32)
    return (o_arith, o_bit, o_min_neg, o_max_neg, o_min_pos, o_cmp_signed, o_cmp_negc, o_cmp_posc,
            o_common, o_refmax, o_mul24_lo, o_mul24_hi, o_imul32, o_imul_c)
  bia, bib, bfx = upload_l1(card, ia, dtypes.i32), upload_l1(card, ib, dtypes.i32), upload_l1(card, a[:2], dtypes.f32)
  try:
    outs = i32_all(bia, bib, bfx)
    p23 = (ia.view(np.uint32).astype(np.uint64) & 0x7FFFFF) * (ib.view(np.uint32).astype(np.uint64) & 0x7FFFFF)
    refs = (
      ((ia + 17) - (ib * 4) + (ia * -1) + (-ib) + 5000).astype(np.int32),
      ((~ia) | (ib & 0xFF) ^ (ia >> 2) ^ (ib << 3)).astype(np.int32),
      np.minimum(ia, ib),
      np.maximum(ia, ib),
      np.minimum(ia, 5),
      np.where(ia < ib, 1, 0).astype(np.int32),
      np.where(ia < -10, 1, 0).astype(np.int32),
      np.where(ia < 5, 1, 0).astype(np.int32),
      a[:2] + ia.astype(np.float32),
      np.maximum(1.5, a[:2]),
      (p23 & 0x7FFFFF).astype(np.uint32).view(np.int32),
      (p23 >> 23).astype(np.uint32).view(np.int32),
      (ia.astype(np.int64) * ib.astype(np.int64)).astype(np.int32),
      (ia.astype(np.int64) * 3).astype(np.int32),
    )
    try:
      for out, ref in zip(outs, refs, strict=True):
        np.testing.assert_array_equal(read_l1(out), ref)
    finally:
      for o in outs: o.free()
  finally:
    bia.free(); bib.free(); bfx.free()

  # 3. Full-range i32 * i32 wraparound including -2**31 and large 32-bit products + SFPMUL24 roofline
  ia_big = rng.integers(-2**31, 2**31, (FACES, 16, 16), dtype=np.int32)
  ia_big[0, 0, :4] = np.array([-2**31, 2**31 - 1, 0x7FFFFF, -0x800000], dtype=np.int32)
  profile(card, "sfpu mul24_lo", vector, dtypes.i32, (ia_big,),
          lambda n: lambda got: np.testing.assert_array_equal(got, _iter_ref(
            lambda v: (((v.view(np.uint32).astype(np.uint64) & 0x7FFFFF) * 3) & 0x7FFFFF).astype(np.uint32).view(np.int32), ia_big)(n)),
          TRIPS, Steady(FACES * 8 * 3.0, FACES * 8 * 4.5), op=lambda v: bh.sfpu.mul24(v, 3))
  profile(card, "sfpu i32 mul32", vector, dtypes.i32, (ia_big,),
          lambda n: (ia_big.astype(np.int64) * pow(3, n, 2**32)).astype(np.int32),
          TRIPS, Steady(FACES * 8 * 9.0, FACES * 8 * 14.0), op=lambda v: v * 3)


@hw
def test_sfpu_intrinsics_coords_and_transpose4(card):
  rng = np.random.default_rng(25)
  x = rng.uniform(-3, 3, (FACES, 16, 16)).astype(np.float32)
  n32 = FACES * 8
  for name, fn, ref, floor_32, limit_32 in [
    ("ror8", bh.sfpu.ror8, lambda v: np.roll(v, 2, axis=-1), 3, 4.2),
    ("fold_rows max4", lambda v: bh.sfpu.fold_rows(v, "max"),
     lambda v: np.repeat(v.reshape(*v.shape[:-2], 4, 4, 16).max(-2), 4, axis=-2), 9, 12.5),
    ("setexp", lambda v: bh.sfpu.setexp(v, 127), lambda v: np.frexp(v)[0] * 2, 3, 3.2),
    ("divp2+3", lambda v: bh.sfpu.divp2(v, 3), lambda v: np.ldexp(v, 3), 3, 3.2),
    ("divp2-2", lambda v: bh.sfpu.divp2(v, -2), lambda v: np.ldexp(v, -2), 3, 3.2),
    ("exman", lambda v: bh.sfpu.exman(v).cast(dtypes.f32), lambda v: np.abs(np.frexp(v)[0]) * 2.0**24, 5, 5.3),
    ("lane_col", lambda v: v + (bh.lane_col() & 1).cast(dtypes.f32),
     lambda v: v + (np.arange(16, dtype=np.int32) & 1).astype(np.float32), 8, 9.4),
  ]:
    profile(card, f"sfpu {name}", vector, dtypes.f32, (x,), _iter_ref(ref, x), TRIPS,
            Steady(n32 * floor_32, n32 * limit_32), op=fn)

  t4 = rng.uniform(0.25, 4.0, (4, 16, 16)).astype(np.float32)
  @bh.kernel(cores=1)
  def intrinsics_extra(g, v):
    o_exp = bh.sfpu.exexp(v[0]).cast(dtypes.f32).pack()
    o_lut = bh.sfpu.lut6(v[0], (1.0, 0.5, 0.25, 0.125, 0.0625, 0.0), (0.0, 0.25, 0.5, 0.75, 1.0, 2.0), cut=3, odd=False).pack()
    causal = (bh.lane_row() < bh.lane_col()).where(v[0], bh.full((16, 16), -9.0)).pack()
    coords = (bh.lane_row() * 16 + bh.lane_col() + bh.full((16, 16), 0, dtypes.i32)).pack(dtypes.i32, to=g.l1((16, 16), dtypes.i32))
    o_fold = bh.sfpu.fold_rows(v[0], "add", rows=4).pack()
    r0, r1, r2, r3 = bh.sfpu.transpose4(v[3] + 1.0, v[1] + 2.0, v[0] + 3.0, v[2] + 4.0)
    o_tr4 = (r0 + r1 * 2.0 + r2 * 3.0 + r3 * 4.0).pack()
    return o_exp, o_lut, causal, coords, o_fold, o_tr4
  bt = upload_l1(card, t4, dtypes.f32)
  try:
    o_exp, o_lut, causal, coords, o_fold, o_tr4 = intrinsics_extra(bt)
    try:
      _, exp_ref = np.frexp(t4[0])
      np.testing.assert_array_equal(read_l1(o_exp), (exp_ref - 1).astype(np.float32))
      av = np.abs(t4[0])
      idx = np.searchsorted((0.5, 1.0, 1.5, 2.0, 3.0), av, side="right")
      lut_ref = np.array([1.0, 0.5, 0.25, 0.125, 0.0625, 0.0], np.float32)[idx] * av + np.array([0.0, 0.25, 0.5, 0.75, 1.0, 2.0], np.float32)[idx]
      np.testing.assert_allclose(read_l1(o_lut), lut_ref, rtol=2e-3, atol=2e-3)
      rows_i, cols_i = np.arange(16, dtype=np.int32)[:, None], np.arange(16, dtype=np.int32)[None, :]
      np.testing.assert_array_equal(read_l1(causal), np.where(rows_i < cols_i, t4[0], -9.0))
      np.testing.assert_array_equal(read_l1(coords), rows_i * 16 + cols_i)
      fold_ref = np.repeat(t4[0].reshape(4, 4, 16).sum(axis=1, keepdims=True), 4, axis=1).reshape(16, 16)
      np.testing.assert_allclose(read_l1(o_fold), fold_ref, rtol=1e-5)
      ins = np.stack([t4[3] + 1.0, t4[1] + 2.0, t4[0] + 3.0, t4[2] + 4.0], axis=0).reshape(4, 4, 4, 16)
      tr = ins.swapaxes(0, 2).reshape(4, 16, 16)
      np.testing.assert_allclose(read_l1(o_tr4), tr[0] + tr[1] * 2.0 + tr[2] * 3.0 + tr[3] * 4.0, rtol=1e-5)
    finally:
      for o in (o_exp, o_lut, causal, coords, o_fold, o_tr4): o.free()
  finally:
    bt.free()

  for rows in (1, 2, 4, 8):
    s = np.zeros((2, rows, 16), dtype=np.int32)
    bs = upload_l1(card, s, dtypes.i32)
    try:
      out = bh.kernel(lambda g, v: (v + bh.lane_row() * 16 + bh.lane_col()).pack(dtypes.i32), cores=1)(bs)
      try:
        ref = np.broadcast_to(np.arange(rows, dtype=np.int32)[:, None] * 16 + np.arange(16, dtype=np.int32)[None, :], (2, rows, 16))
        np.testing.assert_array_equal(read_l1(out), ref)
      finally: out.free()
    finally: bs.free()


@hw
def test_sfpu_reduce_bcast_and_shuffles(card):
  s = np.random.default_rng(77).integers(-4, 5, (8, 1, 16)).astype(np.float32)
  profile(card, "reduce sum_all 8x1r", reload, dtypes.f32, (s,), np.broadcast_to(s.sum(), (1, 16)), 4096,
          Steady(40.0, 105.0), op=lambda a: a.sum())
  y_m = np.broadcast_to(s.reshape(-1)[:117].sum(), (1, 16))
  profile(card, "reduce masked sum", reload, dtypes.f32, (s.reshape(1, 8, 1, 16),), y_m, 4096,
          Steady(45.0, 122.0), valid=(1, 117), op=lambda a: a.sum())
  x = np.random.default_rng(32).integers(-18, 15, (4, 16, 16)).astype(np.float32)
  for n, ref, floor, lim in [(16, np.sum, 120.0, 225.0), (16, np.max, 120.0, 240.0),
                             (8, np.sum, 90.0, 176.0), (4, np.sum, 60.0, 142.0), (2, np.max, 50.0, 108.0)]:
    a = x[:, :n]
    profile(card, f"reduce {ref.__name__} rows {n}", reload, dtypes.f32, (a,), ref(a, axis=1, keepdims=True), 4096,
            Steady(floor, lim), op=operator.methodcaller(ref.__name__, over=bh.rows))
  for ref, floor, lim in [(np.sum, 150.0, 265.0), (np.max, 150.0, 285.0)]:
    profile(card, f"reduce {ref.__name__} full", reload, dtypes.f32, (x,), np.broadcast_to(ref(x), (1, 16)), 4096,
            Steady(floor, lim), op=operator.methodcaller(ref.__name__))
  neg = -np.abs(x[:1, :8].reshape(1, 8, 1, 16)) - 1
  neg[:, -1, :, 5:] = 10
  profile(card, "reduce masked max", reload, dtypes.f32, (neg,), np.broadcast_to(neg.reshape(-1)[:117].max(), (1, 16)), 4096,
          Steady(50.0, 136.0), valid=(1, 117), op=lambda v: v.max())

  xb = np.random.default_rng(33).integers(-8, 9, (4, 16, 16)).astype(np.float32)
  r = xb[:, :1]
  for name, data, fn, ref, floor, lim in [
    ("bcast row", xb, lambda a: a.bcast(row=15), np.broadcast_to(xb[:, 15:], xb.shape), 64.0, 138.0),
    ("bcast expand row", r, lambda a: a.bcast(row=0), np.broadcast_to(r, xb.shape), 56.0, 112.0),
    ("bcast col 16r", xb, lambda a: a.bcast(col=0), np.broadcast_to(xb[..., :1], xb.shape), 240.0, 465.0),
    ("bcast col 4r", xb[:, :4], lambda a: a.bcast(col=0), np.broadcast_to(xb[:, :4, :1], (4, 4, 16)), 60.0, 160.0),
    ("bcast scalar", xb, lambda a: a.bcast(row=6, col=0), np.broadcast_to(xb[:, 6:7, :1], xb.shape), 100.0, 220.0),
  ]:
    profile(card, name, reload, dtypes.f32, (data,), ref, 4096, Steady(floor, lim), op=fn)
  profile(card, "bcast elem", reload, dtypes.f32, (r,), np.broadcast_to(r[0, :, 11:12], (1, 16)), 4096,
          Steady(25.0, 58.0), load=lambda a: a[0], op=lambda a: a.bcast(col=11))
  profile(card, "bcast scale", reload, dtypes.f32, (r,), r * r.sum(), 4096, Steady(50.0, 115.0), op=lambda v: v * v.sum())

  bx, br = upload_l1(card, xb, dtypes.f32), upload_l1(card, r, dtypes.f32)
  try:
    out = bh.kernel(lambda g, a, b: (a + b).pack(), cores=1)(bx, br)
    try: np.testing.assert_array_equal(read_l1(out), xb + r)
    finally: out.free()
  finally:
    bx.free(); br.free()

  xs = np.random.default_rng(19).uniform(-2, 2, (FACES, 16, 16)).astype(np.float32)
  def shift_ref(axis, k):
    def f(v):
      y = np.roll(v, k, axis=axis)
      if abs(k) >= v.shape[axis]: y[...] = 0
      else: y.swapaxes(axis, 0)[slice(k) if k >= 0 else slice(k, None)] = 0
      return y
    return f
  def sort_step_ref(d, size=16, desc=False):
    def f(v):
      j = np.arange(16)
      p = v[..., j ^ d]
      asc = ((j & size) == 0) if size < 16 else np.ones(16, dtype=bool)
      if desc: asc = ~asc
      take_min = ((j // d) % 2 == 0) == asc
      return np.where(take_min, np.minimum(v, p), np.maximum(v, p))
    return f
  n32 = FACES * 8
  for name, fn, ref, floor_32, lim_32 in [
    ("swap_adjacent", lambda v: v.swap_adjacent(), lambda v: v[..., np.arange(16) ^ 1], 2.5, 3.2),
    ("shift_cols+3", lambda v: v.shift_cols(3), shift_ref(2, 3), 5.0, 5.4),
    ("shift_cols-5", lambda v: v.shift_cols(-5), shift_ref(2, -5), 20.0, 21.0),
    ("shift_rows+2", lambda v: v.shift_rows(2), shift_ref(1, 2), 4.0, 5.2),
    ("shift_rows-3", lambda v: v.shift_rows(-3), shift_ref(1, -3), 3.25, 3.6),
    ("shift_rows+5", lambda v: v.shift_rows(5), shift_ref(1, 5), 3.0, 5.0),
    ("shift_rows-6", lambda v: v.shift_rows(-6), shift_ref(1, -6), 3.0, 3.25),
    ("sort_step_1", lambda v: v.sort_step(1, 16), sort_step_ref(1, 16), 2.5, 3.2),
    ("sort_step_4_s8_desc", lambda v: v.sort_step(4, 8, descending=True), sort_step_ref(4, 8, True), 23.0, 30.5),
    ("sort_asc", lambda v: v.sort(), np.sort, 170.0, 192.0),
    ("sort_desc", lambda v: v.sort(descending=True), lambda v: np.sort(v)[..., ::-1], 170.0, 192.0),
  ]:
    profile(card, f"shuf {name}", vector, dtypes.f32, (xs,), _iter_ref(ref, xs), TRIPS,
            Steady(n32 * floor_32, n32 * lim_32), op=fn)

  def rope_loop(g, a, cos, sin, *, trips):
    for _, st in g.loop(trips, carry=dict(v=a)): st.next(v=st.v.rope(cos, sin))
    return st.v.pack()
  x4 = np.random.default_rng(20).uniform(-2, 2, (4, 16, 16)).astype(np.float32)
  theta = np.full_like(x4, 0.01)
  c, s_th = np.cos(theta), np.sin(theta)
  def rope_ref(n):
    cn, sn = np.cos(n * theta), np.sin(n * theta)
    rot = x4[..., np.arange(16) ^ 1].copy(); rot[..., ::2] *= -1
    return x4 * cn + rot * sn
  profile(card, "shuf rope", rope_loop, dtypes.f32, (x4, c, s_th), rope_ref, TRIPS,
          Steady(256.0, 395.0), rtol=1e-4, atol=1e-4)


@hw
def test_sfpu_composition_and_weird_fusions(card):
  x = np.random.default_rng(46).integers(-8, 9, (4, 16, 16)).astype(np.float32) / 8
  r = x[:, :1]
  rms = r / np.sqrt(np.mean(r * r, keepdims=True) + 1e-5)
  soft = np.exp(r) / np.sum(np.exp(r), keepdims=True)
  a, b, c, d = x[0], x[1], x[2], x[3]
  for name, data, fn, expected, floor, limit, rtol, atol in (
    ("RMSNorm 64", r, rms_norm, rms, 80.0, 166.0, 0.02, 0.005),
    ("softmax 64", r, softmax, soft, 140.0, 398.0, 0.05, 0.002),
    ("SwiGLU", x, lambda v: v[:2].silu(fast=True) * v[2:], x[:2] * sig(x[:2]) * x[2:], 96.0, 218.0, 0.06, 0.02),
    ("live SiLU", x, lambda v: v.silu(fast=True) + v, x * sig(x) + x, 192.0, 365.0, 0.06, 0.02),
    ("four live faces", x, four_live, (a * b + c * d) * (a * c + b * d) + (a * d + b * c), 112.0, 210.0, 0, 0),
  ):
    profile(card, f"comp {name}", reload, dtypes.f32, (data,), expected, 2048, Steady(floor, limit), op=fn, rtol=rtol, atol=atol)

  xd = np.random.default_rng(31).integers(-18, 15, (4, 16, 16)).astype(np.float32) / 4
  def saved(v):
    mask, i = v < 0.0, v.cast(dtypes.i32)
    return mask.where(abs(v), i.cast(dtypes.f32))
  for name, fn, ref, floor, lim in [
    ("typed stack", typed_stack, np.where(xd[[0, 2]] < 0.0, np.trunc(xd[[2, 0]]), 3.0), 400.0, 920.0),
    ("slice and face", lambda v: v[:1] * v + v[2], xd[:1] * xd + xd[2:3], 128.0, 232.0),
    ("saved mask+i32", saved, np.where(xd < 0.0, np.abs(xd), np.trunc(xd)), 350.0, 660.0),
    ("face reuse", lambda v: v[0] * v, xd[:1] * xd, 112.0, 200.0),
    ("sum faces", sum, xd.sum(0), 64.0, 134.0),
    ("stack", lambda v: bh.stack(*(v[i] for i in (2, 0, 1))), xd[[2, 0, 1]], 48.0, 116.0),
  ]:
    profile(card, f"dst {name}", reload, dtypes.f32, (xd,), ref, 4096, Steady(floor, lim), op=fn, rtol=1e-6)

  rng = np.random.default_rng(32)
  def split_lreg(g, x):
    values = [x + i for i in range(8)]
    return (sum(values) * sum(reversed(values))).pack()
  def spill_dst(g, x):
    values = [(v + 1)._pin() for v in x]
    total = values[0]
    for v in values[1:]: total = (total + v)._pin()
    return total.pack()
  def split_dst_operands(g, x):
    ps = [(x[i] + float(i))._pin() for i in range(10)]
    return sum(ps).pack()
  def spill_branch_join(g, x):
    p = g.param("p", 0, 2)
    keep = (x[:9] + 1.0)._pin()
    return p.where(keep, (x[:9] * 2.0)._pin()).pack(), keep.pack()
  def spill_loop_inv(g, x):
    vals = [(v + 1.0)._pin() for v in x]
    for _, c in g.loop(3, carry=dict(acc=bh.zeros((16, 16)))):
      c.next(acc=c.acc + sum(vals))
    return c.acc.pack()
  def weird_lut_macro_transp(g, x):
    two_luts = x[0].tanh(fast=True) + x[0].sigmoid(fast=True)
    tr_lut = bh.sfpu.fold_rows(x[1], "max") + x[1].tanh(fast=True)
    a_e = x[2].exp(fast=True)._pin()
    b_e = (x[2] * 2.0 + 1.0)._pin()
    macro_cancel = a_e + b_e
    return two_luts.pack(), tr_lut.pack(), macro_cancel.pack()

  d1 = rng.integers(-8, 9, (16, 16)).astype(np.float32)
  d17 = rng.integers(-8, 9, (17, 16, 16)).astype(np.float32)
  d12 = rng.integers(-4, 5, (12, 16, 16)).astype(np.float32)
  d4 = rng.uniform(-2.0, 2.0, (4, 16, 16)).astype(np.float32)

  for fn, data, ref_fn, sc in [
    (split_lreg, d1, lambda d: (8 * d + 28) ** 2, {}),
    (spill_dst, d17, lambda d: (d + 1).sum(axis=0), {}),
    (split_dst_operands, d12, lambda d: sum(d[i] + i for i in range(10)), {}),
    (spill_branch_join, d12[:9].copy(), lambda d: (d + 1.0, d + 1.0), {"p": 1}),
    (spill_branch_join, d12[:9].copy(), lambda d: (d * 2.0, d + 1.0), {"p": 0}),
    (spill_loop_inv, d17, lambda d: (d + 1).sum(axis=0) * 3, {}),
  ]:
    bx = upload_l1(card, data, dtypes.f32)
    try:
      out = bh.kernel(fn, cores=1).build(bx)(bx, **sc)
      try: check(out, ref_fn(data))
      finally:
        for o in (out if isinstance(out, tuple) else (out,)): o.free()
    finally: bx.free()

  bx4 = upload_l1(card, d4, dtypes.f32)
  try:
    o1, o2, o3 = bh.kernel(weird_lut_macro_transp, cores=1)(bx4)
    try:
      np.testing.assert_allclose(read_l1(o1), exact_lut6(d4[0], "tanh_fast") + exact_lut6(d4[0], "sigmoid_fast"), rtol=1e-4, atol=1e-4)
      fold_ref = np.repeat(d4[1].reshape(4, 4, 16).max(-2), 4, axis=-2)
      np.testing.assert_allclose(read_l1(o2), fold_ref + exact_lut6(d4[1], "tanh_fast"), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(read_l1(o3), np.exp(d4[2]) + (d4[2] * 2 + 1), rtol=4e-2, atol=2e-2)
    finally:
      o1.free(); o2.free(); o3.free()
  finally:
    bx4.free()


@hw
def test_sfpu_random_mixed_dags(card):
  """Randomized multi-output SFPU DAG fuzzer mixing arithmetic, transcendentals, i32/bool casts, compound preds & coords."""
  def random_dag(r, leaves, ops, outputs, is_np):
    vals = [(v, 8.0, 0, True) for v in leaves]
    row_c = np.arange(16, dtype=np.int32)[:, None] if is_np else bh.lane_row()
    col_c = np.arange(16, dtype=np.int32)[None, :] if is_np else bh.lane_col()
    for _ in range(ops):
      (a, ba, da, ea), (b, bb, db, eb) = (vals[int(r.integers(len(vals)))] for _ in range(2))
      c = float(r.choice((-2.0, 0.5, 2.0, 3.0)))
      kind = int(r.integers(14))
      exact_ab = ea and eb
      if kind == 0: new, ex = (a + b, ba + bb), exact_ab
      elif kind == 1: new, ex = (a - b, ba + bb), exact_ab
      elif kind == 2: new, ex = ((a * b, ba * bb) if da == db == 0 else (a * c, ba * abs(c))), exact_ab if da == db == 0 else ea
      elif kind == 3: new, ex = ((np.maximum(a, b) if is_np else a.maximum(b)), max(ba, bb)), exact_ab
      elif kind == 4: new, ex = ((np.minimum(a, b) if is_np else a.minimum(b)), max(ba, bb)), exact_ab
      elif kind == 5: new, ex = (-a, ba), ea
      elif kind == 6 and exact_ab: new, ex = ((np.where(a < b, a, b * c) if is_np else (a < b).where(a, b * c)), max(ba, bb * abs(c))), True
      elif kind == 7: new, ex = (a * c + b, ba * abs(c) + bb), exact_ab
      elif kind == 8 and exact_ab:
        new, ex = ((np.where((a < b) & (b > 0.0), a + 1.0, b) if is_np else ((a < b) & (b > 0.0)).where(a + 1.0, b)), max(ba + 1, bb)), True
      elif kind == 9 and exact_ab:
        new, ex = ((np.where((a < -1.0) | (a == b), -a, b) if is_np else ((a < -1.0) | (a == b)).where(-a, b)), max(ba, bb)), True
      elif kind == 10:
        lv = leaves[int(r.integers(len(leaves)))]
        new, ex = ((np.trunc(lv) if is_np else lv.cast(dtypes.i32).cast(dtypes.f32)), 8.0), True
      elif kind == 11: new, ex = ((np.abs(a) + 1.0) ** -1 if is_np else (abs(a) + 1.0).recip(), 1.0), False
      elif kind == 12: new, ex = (sig(np.clip(a, -4, 4)) if is_np else a.maximum(-4.0).minimum(4.0).sigmoid(), 1.0), False
      else: new, ex = ((a + ((row_c + col_c) & 3).astype(np.float32)) if is_np else (a + ((row_c + col_c) & 3).cast(dtypes.f32)), ba + 3.0), ea
      if new[1] < 2**18: vals.append((*new, 1 + max(da, db), ex))
    made = vals[len(leaves):]
    return [made[int(i)][0] for i in r.choice(len(made), size=min(outputs, len(made)), replace=False)]

  def dag_kernel(g, a, b, *, seed, ops, outputs):
    outs = random_dag(np.random.default_rng(seed), [a, b], ops, outputs, is_np=False)
    return tuple(v.pack() for v in outs)

  rng5, multi = np.random.default_rng(5), 0
  for seed in range(8):
    faces, ops, outputs = (1, 2, 3)[seed % 3], 6 + seed, 1 + seed % 4
    data = [(rng5.integers(-16, 17, size=(faces, 16, 16)) / 2).astype(np.float32) for _ in range(2)]
    args = [upload_l1(card, v, dtypes.f32) for v in data]
    try:
      kernel = bh.kernel(dag_kernel, cores=1, seed=seed, ops=ops, outputs=outputs).build(*args)
      multi += sum(o.kind == "SFPU" and len(o.dst) > 1 for o in kernel.lower(to="select").ops)
      got = kernel(*args)
      got = got if isinstance(got, tuple) else (got,)
      want = random_dag(np.random.default_rng(seed), data, ops, outputs, is_np=True)
      try:
        for out, ref in zip(got, want, strict=True):
          np.testing.assert_allclose(read_l1(out), ref, rtol=1e-4, atol=1e-4)
      finally:
        for out in got: out.free()
    finally:
      for a in args: a.free()
  assert multi > 0


# ---- Offline codegen checks ----

def test_face_coordinates_codegen():
  @bh.kernel(cores=1)
  def coords(g, x): return (x + bh.lane_row() + bh.lane_col()).pack()
  for rows in (1, 2, 4, 8, 16):
    words = tx(coords.lower(bh.Buffer((2, rows, 16), dtypes.i32, l1=True)).assembly[MATH])
    assert not any(w.op in (O.REPLAY, O.MOP) for w in words)
    assert [w.imm for w in words if w.op == O.SFPLOADI] == [15]
    offsets = [16 * f + j for f in (0, 1) for j in range(0, max(4, rows), 2)]
    assert [w.addr for w in words if w.op == O.SFPSTORE] == offsets
    adds = [w for w in words if w.op == O.SFPIADD and w.src == 15]
    assert len(adds) == len(offsets)
    for addr, add in zip(offsets, adds):
      assert add.mode == 5
      for i in range(32):
        row, col = (addr & 12) + i // 8, (i % 8) * 2 + ((addr >> 1) & 1)
        if row < rows:
          v = 2 * i + add.imm
          assert (v >> 4, v & 15) == (row, col)
    reg = adds[0].dest
    assert [w for w in words if w.op == O.SFPSHFT] == [tt.SFPSHFT(imm=0xFFC, src=reg, dest=1, mode=7)] * len(adds)
    assert [w for w in words if w.op == O.SFPAND] == [tt.SFPAND(imm=12, src=reg, dest=1, mode=1)] * len(adds)


def test_column_replay_codegen():
  @bh.kernel(cores=1)
  def cols(g, x): return (x + bh.lane_col()).pack()
  code = cols.lower(bh.Buffer((2, 16, 16), dtypes.i32, l1=True)).assembly[MATH]
  words = tx(code)
  assert tt.MOP(template=1) in words
  assert tt.SETC16(word=cfg.ADDR_MOD[7].dst_incr.word, value=4) in words
  assert [w.imm for w in words if w.op == O.SFPIADD and w.src == 15] == [0, 1]
  assert [w.addr for w in words if w.op == O.SFPLOAD] == [0, 2]
  assert mop_config(code)[:2] == [8, 1]


def test_splat_loads_and_loop_codegen():
  @bh.kernel(cores=1)
  def constant(g): return bh.splat(-0x1234567).pack(to=g.l1((1, 16), dtypes.i32))
  @bh.kernel(cores=1)
  def small(g): return bh.splat(g.param("v", 0, 65536)).pack(to=g.l1((1, 16), dtypes.i32))
  @bh.kernel(cores=1)
  def wide(g): return bh.splat(g.param("v"), shape=(2, 8, 16)).pack(to=g.l1((2, 8, 16), dtypes.i32))
  def pushed(code, v):
    regs, words = {}, []
    for i in code:
      match i.op:
        case "li": regs[i.rd] = i.imm
        case "lw": regs[i.rd] = v
        case "srai": regs[i.rd] = regs[i.rs1] >> i.imm
        case "and": regs[i.rd] = regs[i.rs1] & regs[i.rs2]
        case "or": regs[i.rd] = regs[i.rs1] | regs[i.rs2]
        case "push_word": words.append(regs[i.rs1])
    return words
  static = constant.lower().assembly[MATH]
  assert pushed(static, 0) == []
  assert [int(w) for w in tx(static) if w.op == O.SFPLOADI] == [0x7108FEDC, 0x710ABA99]
  assert [w.addr for w in tx(static) if w.op == O.SFPSTORE] == [0, 2]
  narrow = small.lower().assembly[MATH]
  for v in (0, 32768, 65535): assert pushed(narrow, v) == [0x71020000 | v]
  full = wide.lower().assembly[MATH]
  for v in (-2**31, -0x1234567, -1, 0, 65536, 2**31 - 1):
    assert pushed(full, v) == [0x71080000 | ((v >> 16) & 65535), 0x710A0000 | (v & 65535)]
  @bh.kernel(cores=1)
  def acc_splat(g):
    v = g.param("v", 0, 17)
    for i, c in g.loop(10, carry=dict(a=bh.splat(0))): c.next(a=c.a + bh.splat(i + v))
    return c.a.pack()
  code = inner_loop(acc_splat.lower().assembly[MATH])
  assert sum(i.op == "push_word" for i in code) == 1
  assert not any(w.op in (O.REPLAY, O.MOP) for w in tx(code))


def test_fast_macros_and_live_input_codegen():
  for name, (length, loads) in FAST_MACROS.items():
    code = lower(vector, bh.Buffer((FACES, 16, 16), dtypes.f32, l1=True), trips=TRIPS, op=fast(name)).assembly[MATH]
    words = tx(code)
    config = mop_config(code)
    assert config[:2] == [TRIPS, FACES if loads == 16 else FACES * 8]
    assert sum(w.op == O.MOP for w in words) == 1 and tt.SFPCONFIG(target=8, mode=1) in words
    assert [w.length for w in words if w.op == O.REPLAY and w.record] == ([] if length == 1 else [length])
    if length == 1:
      assert tt.decode(config[5]).op == O.SFPLOADMACRO and tt.decode(config[7]).addr_mod == 2
    else:
      assert config[5] == tt.replay_exec(length) and sum(w.op == O.SFPLOADMACRO for w in words) == loads

  def saved(g, a, *, op):
    v = g._dst(a)
    return op(v).pack(), v.pack()
  for name in FAST_MACROS:
    p = lower(saved, bh.Buffer((8, 16, 16), dtypes.f32, l1=True), op=fast(name))
    op, = (o for o in p.ops if o.kind == "SFPU")
    assert p.placement[op.src[0].id].at != p.placement[op.dst[0].id].at
    assert not any(w.op == O.SFPLOADMACRO for w in tx(p.assembly[MATH]))
    assert tt.decode(mop_config(p.assembly[MATH])[5]).op == O.SFPSTORE


def test_fused_replay_and_peeled_setup_codegen():
  tile = bh.Buffer((FACES, 16, 16), dtypes.f32, l1=True)
  for name, fn, _, budget, _, _ in FUSED_FAST:
    p = lower(vector, tile, trips=TRIPS, op=fn)
    words = tx(p.assembly[MATH])
    (record,) = [w for w in words if w.op == O.REPLAY and w.record]
    assert record.length <= budget and sum(w.op == O.MOP for w in words) == 1
    assert not any(w.op == O.SFPLOADMACRO for w in words)
    groups = mop_config(p.assembly[MATH])[1]
    for op in (O.SFPLOAD, O.SFPSTORE): assert groups * sum(w.op == op for w in words) == FACES * 8
  for name, fn, _, _, _ in MACRO_FAST:
    p = lower(vector, tile, trips=TRIPS, op=fn, to="select")
    macro, consumer = [o for o in p.ops if o.kind == "SFPU"]
    assert macro.arg.macro and not consumer.arg.macro and consumer.arg.repeat[0] == 4
  p = lower(vector, tile, trips=TRIPS, op=lambda v: v * -1.0 + 3.0)
  words = tx(p.assembly[MATH])
  start = words.index(tt.REPLAY(length=6, record=1)) + 1
  assert [w.op for w in words[start:start + 6]] == [O.SFPLOAD] * 2 + [O.SFPMAD] * 2 + [O.SFPSTORE] * 2

  p = lower(reload, tile, trips=1024, op=lambda a: a.exp(fast=True))
  for role in (UNPACK, MATH):
    body = inner_loop(p.assembly[role])
    assert not any(i.op in ("sw", "push_word") for i in body)
    assert not any(w.writes_cfg or w.op in (O.SFPCONFIG, O.SFPLOADI, O.REPLAY) for w in tx(body))
  assert tt.MOP(template=1) in tx(inner_loop(p.assembly[MATH]))
  assert sum(w.op == O.UNPACR for w in tx(inner_loop(p.assembly[UNPACK]))) == 4

  tile16 = bh.Buffer((16, 16, 16), dtypes.f32, l1=True)
  for name, tail in (("tanh", 4), ("gelu", 8)):
    code = lower(vector, tile16, trips=TRIPS, op=operator.methodcaller(name)).assembly[MATH]
    assert [w.length for w in tx(code) if w.op == O.REPLAY and w.record] == [32]
    words = tx(inner_loop(code))
    assert words[0] == tt.replay_exec(32) and len(words) == 1 + tail and words[-1].addr_mod == 7


def test_weird_sfpu_codegen():
  @bh.kernel(cores=1)
  def i32_cmp(g, a, b): return a.minimum(b).pack(dtypes.i32), a.minimum(5).pack(dtypes.i32)
  t = bh.Buffer((16, 16), dtypes.i32, l1=True)
  words = tx(i32_cmp.lower(t, t).assembly[MATH])
  assert any(w.op == O.SFPCAST and w.mode == 3 for w in words)

  @bh.kernel(cores=1)
  def cmp_bool(g, a, b): return (((a < 0.0) & (b > 0.0)) | (a == b)).where(1.0, 0.0).pack()
  tf = bh.Buffer((16, 16), dtypes.f32, l1=True)
  words = tx(cmp_bool.lower(tf, tf).assembly[MATH])
  assert sum(w.op == O.SFPENCC and w.imm == 1 for w in words) >= 2
  assert any(w.op == O.SFPXOR for w in words)

  @bh.kernel(cores=1)
  def macro_cancel(g, x):
    a = x.exp(fast=True)._pin()
    b = (x * 2.0)._pin()
    return (a + b).pack()
  p = macro_cancel.lower(tf, to="select")
  assert not any(o.kind == "SFPU" and o.arg.macro for o in p.ops)

  @bh.kernel(cores=1)
  def many_ops(g, x):
    ps = [(x[i] + float(i))._pin() for i in range(10)]
    return sum(ps).pack()
  p_sp = many_ops.lower(bh.Buffer((10, 16, 16), dtypes.f32, l1=True), to="trace")
  assert any("auto-split SFPU" in n and "Dst operands" in n for n in p_sp.lowering_notes)

  @bh.kernel(cores=1)
  def branch_spill(g, x):
    p = g.param("p", 0, 2)
    keep = (x[:9] + 1.0)._pin()
    return p.where(keep, (x[:9] * 2.0)._pin()).pack(), keep.pack()
  p_bs = branch_spill.lower(bh.Buffer((9, 16, 16), dtypes.f32, l1=True), to="trace")
  assert any("across branch join" in n for n in p_bs.lowering_notes)

  from tinybh.compiler import sfpu as sfpu_mod
  xs = [sfpu_mod.LParam(i, dtypes.f32) + float(i + 1) for i in range(4)]
  t0, t1, t2, t3 = sfpu_mod.transpose4(xs[0], xs[1], xs[2], xs[3])
  r0, r1, r2, r3 = sfpu_mod.transpose4(t3, t2, t1, t0)
  prog = sfpu_mod.compile_sfpu(
    (r0 + r1 * 2.0 + r2 * 3.0 + r3 * 4.0,), (0, 2, 4, 6), (tt.SfpuFormat.FP32,) * 4, (((8,), tt.SfpuFormat.FP32),),
  )
  assert any(w.op == O.SFPTRANSP for w in prog.body)
  assert any(w.op == O.SFPSWAP for w in prog.body)


def test_authored_transpose4_tuple_unpack_codegen():
  @bh.kernel(cores=1)
  def tr4(g, v):
    r0, r1, r2, r3 = bh.sfpu.transpose4(v[3] + 1.0, v[1] + 2.0, v[0] + 3.0, v[2] + 4.0)
    return (r0 + r1 + r2 + r3).pack()
  words = tx(tr4.lower(bh.Buffer((4, 16, 16), dtypes.f32, l1=True)).assembly[MATH])
  assert any(w.op == O.SFPTRANSP for w in words)


def test_local_composition_and_shuffles_codegen():
  for fn, rows in ((rms_norm, 1), (softmax, 1), (four_live, 16)):
    p = lower(reload, bh.Buffer((4, rows, 16), dtypes.f32, l1=True), trips=2048, op=fn)
    assert not any(o.kind == "PACK" and o.scope for o in p.ops) and sum(o.kind == "PACK" for o in p.ops) == 1
    if fn is four_live: assert [len(o.src) for o in p.ops if o.kind == "SFPU" and o.scope] == [4]
  p = lower(reload, bh.Buffer((4, 16, 16), l1=True), trips=2048, op=typed_stack)
  assert (dtypes.i32, dtypes.bool) in [tuple(v.dtype for v in o.dst) for o in p.ops if o.kind == "SFPU" and o.scope]

  tile = bh.Buffer((4, 16, 16), dtypes.f32, l1=True)
  for fn, need_op, single_mop in [
    (lambda v: v.swap_adjacent(), O.SFPSWAP, True), (lambda v: v.shift_cols(3), O.SFPSHFT2, True),
    (lambda v: v.shift_cols(-5), O.SFPSHFT2, False), (lambda v: v.shift_rows(2), O.SFPTRANSP, True),
    (lambda v: v.shift_rows(-3), O.SFPTRANSP, True), (lambda v: v.sort_step(4, 16), O.SFPSWAP, False),
    (lambda v: v.sort(), O.SFPSWAP, False),
  ]:
    p = lower(vector, tile, trips=64, op=fn)
    assert not [n for n in p.lowering_notes if "auto-spilled" in n]
    words = tx(p.assembly[MATH])
    assert need_op in [w.op for w in words]
    if single_mop: assert sum(w.op == O.MOP for w in words) == 1 and mop_config(p.assembly[MATH])[0] == 64
    else: assert any(w.op == O.REPLAY and w.record for w in words)

  bc_code = lower(reload, tile, trips=64, op=lambda a: a.bcast(col=0)).assembly[MATH]
  assert tt.MOP(template=1) in tx(inner_loop(bc_code)) and not any(w.op == O.SFPIADD for w in tx(inner_loop(bc_code)))


def test_mul24_divp2_and_stoch_int_codegen():
  ti = bh.Buffer((16, 16), dtypes.i32, l1=True)
  tf = bh.Buffer((16, 16), dtypes.f32, l1=True)

  @bh.kernel(cores=1)
  def k_mul(g, a, b): return (a * b).pack(dtypes.i32), bh.sfpu.mul24(a, b, upper=True).pack(dtypes.i32)
  words = tx(k_mul.lower(ti, ti).assembly[MATH])
  m24s = [w for w in words if w.op == O.SFPMUL24]
  assert len(m24s) >= 5 and all(w.src_c == 9 for w in m24s)
  assert any(w.mode == 1 for w in m24s) and any(w.mode == 0 for w in m24s)

  @bh.kernel(cores=1)
  def k_divp2(g, x): return bh.sfpu.divp2(x, -3).pack()
  d_words = [w for w in tx(k_divp2.lower(tf).assembly[MATH]) if w.op == O.SFPDIVP2]
  assert d_words and all(w.mode == 1 and w.imm == (-3 & 0xFFF) for w in d_words)

  @bh.kernel(cores=1)
  def k_sr(g, xf, xi):
    return (xf.stoch_round(dtypes.u8).pack(dtypes.i32), xf.stoch_round(dtypes.i8).pack(dtypes.i32),
            xf.stoch_round(dtypes.u16).pack(dtypes.i32), xf.stoch_round(dtypes.i16).pack(dtypes.i32),
            xi.stoch_round(dtypes.u8, shift=4).pack(dtypes.i32), xi.stoch_round(dtypes.i8, shift=4).pack(dtypes.i32))
  sr_words = [w for w in tx(k_sr.lower(tf, ti).assembly[MATH]) if w.op == O.SFP_STOCH_RND]
  assert {w.mode for w in sr_words} == {2, 3, 6, 7, 12, 13}
  assert all(w.rounding == 1 and w.src_b == 9 for w in sr_words)
