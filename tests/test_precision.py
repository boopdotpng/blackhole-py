"""Static numerical precision, hardware fidelity, and quirk/hazard analysis tests."""
from __future__ import annotations

import pytest

import tinybh as bh
from tinybh import dtypes

_TILE, _TILE_BF16 = bh.Buffer((1, 16, 16)), bh.Buffer((1, 16, 16), dtypes.bf16)


def _to_dram(g, v):
  out = g.dram(v)
  out[...] = v
  return out


@bh.kernel(cores=1)
def _pack_k(g, x, *, out_dt=dtypes.f32):
  return _to_dram(g, x.read().pack(out_dt))


@bh.kernel(cores=1)
def _mm_k(g, a, b, *, fid=4):
  return b.read().matmul(a.read(), fidelity=fid).pack(dtypes.f32)


@bh.kernel(cores=1)
def _l1_acc_k(g, x, *, acc_dt=dtypes.bf16, slabs=2, tail=False):
  acc = g.l1((1, 16, 16), acc_dt)
  for i in g.loop(slabs):
    x[i].read().pack(to=acc, add=i > 0, round=True)
  if tail: x[slabs].read().pack(to=acc, add=True, round=True)
  return _to_dram(g, acc)


@pytest.mark.parametrize("mb_a,mb_b,phases,expected", [
  # Exhaustively verified against MatrixUnitArithmetic.md 5b SrcA x 7b SrcB multiplier
  (7, 7, frozenset({0}), 1031 / 17415),
  (7, 7, frozenset({0, 1}), 1 / 129),
  (7, 7, frozenset({0, 1, 2}), 7 / 17415),
  (7, 7, frozenset({0, 1, 2, 3}), 0.0),
  # TF32/FP16 SrcA mantissa bit 0 is ALWAYS dropped even at HiFi4 -> 1/1025 floor
  (10, 10, frozenset({0, 1, 2, 3}), 1 / 1025),
  # BFP4 (2 mantissa bits) x BF16: phases {0, 2} are exact; {0, 1} still omits SrcB bit 3
  (2, 7, frozenset({0, 2}), 0.0),
  (2, 7, frozenset({0, 1}), 1 / 129),
])
def test_mvmul_exact_hardware_bounds(mb_a, mb_b, phases, expected):
  assert bh.verify.precision.mvmul_max_rel_err(mb_a, mb_b, phases) == pytest.approx(expected, abs=1e-12)


def test_fp32_exact_kernel_has_zero_bits_off():
  @bh.kernel(cores=1)
  def exact_sfpu(g, x):
    d = x.read()
    return (d.rsqrt() + d.exp() + d.recip()).pack(dtypes.f32)
  rep = bh.verify.precision.analyze(exact_sfpu, _TILE)
  assert (rep.bits_off, rep.avoidable_err, rep.hazards) == (0.0, 0.0, ())


def test_mvmul_fidelity_progression_bf16():
  reps = {f: bh.verify.precision.analyze(_mm_k.specialize(fid=f), _TILE_BF16, _TILE_BF16) for f in (1, 2, 3, 4)}
  assert (reps[4].bits_off, reps[4].avoidable_err) == (0.0, 0.0)
  assert reps[3].avoidable_err == pytest.approx(7 / 17415, abs=1e-12)
  assert reps[2].avoidable_err == pytest.approx(1 / 129, abs=1e-12)
  assert reps[1].avoidable_err == pytest.approx(1031 / 17415, abs=1e-12)
  assert reps[1].bits_off > reps[2].bits_off > reps[3].bits_off > reps[4].bits_off == 0.0


def test_f32_unpack_to_src_truncates_to_tf32_and_flags_srca_lsb_drop():
  rep = bh.verify.precision.analyze(_mm_k, _TILE, _TILE)
  qmap = {q.code: q for q in rep.quirks}
  assert qmap["unpack_f32_to_tf32_trunc"].severity == "info"
  assert "srca_tf32_lsb_drop" in qmap
  assert rep.bits_off == 0.0
  assert next(o for o in rep.ops if o.unit == "unpack").rel_err == pytest.approx(2.0**-10, abs=1e-12)
  fpu_op = next(o for o in rep.ops if o.unit == "fpu")
  assert fpu_op.bits_off == 0.0
  assert fpu_op.hw_max_err == pytest.approx(1 / 1025, abs=1e-12)

  # Unpacking f32 to SrcA/SrcB for ELWADD is avoidable (unpack_dst is exact FP32 -> 14b off)
  @bh.kernel(cores=1)
  def add_f32_fpu(g, a, b): return b.read().elwadd(a.read()).pack(dtypes.f32)
  rep_add = bh.verify.precision.analyze(add_f32_fpu, _TILE, _TILE)
  assert rep_add.bits_off == pytest.approx(14.0, abs=1e-5)
  assert next(q for q in rep_add.quirks if q.code == "unpack_f32_to_tf32_trunc").severity == "loss"


def test_fp8_e4m3_pack_and_unpack_hardware_quirks():
  rep_p = bh.verify.precision.analyze(_pack_k.specialize(out_dt=dtypes.fp8e4m3), _TILE)
  assert {"fp8_e4m3_flush_below_2e-7", "fp8_e4m3_corrupt_2e-7_to_2e-6", "pack_truncates_not_rounds"} <= {q.code for q in rep_p.hazards}
  assert rep_p.bits_off == pytest.approx(1.0, abs=1e-5)

  rep_u = bh.verify.precision.analyze(_mm_k, bh.Buffer((1, 16, 16), dtypes.fp8e4m3), bh.Buffer((1, 16, 16), dtypes.f16))
  assert "fp8_e4m3_subnormal_ftz" in {q.code for q in rep_u.hazards}


def test_fp16_pack_and_l1_acc_hardware_bugs():
  rep = bh.verify.precision.analyze(_l1_acc_k.specialize(acc_dt=dtypes.f16, slabs=2), bh.Buffer((2, 1, 16, 16)))
  assert {"fp16_corrupt_2e-15_to_2e-14", "fp16_l1_acc_underflow_saturate", "l1_acc_fp16_narrow"} <= {q.code for q in rep.hazards}
  assert rep.avoidable_err == pytest.approx(1.0 - (1.0 - 2.0**-11) ** 2, abs=1e-10)
  assert rep.bits_off > 13.5


def test_bf16_final_rounded_vs_intermediate_and_l1_acc_truncated():
  bf16_k = _pack_k.specialize(out_dt=dtypes.bf16)
  rep_fin = bh.verify.precision.analyze(bf16_k, _TILE)
  assert (rep_fin.bits_off, rep_fin.hazards) == (0.0, ())
  assert bh.verify.precision.analyze(bf16_k, _TILE, intermediate_outputs=(0,)).bits_off == pytest.approx(16.0, abs=1e-5)

  rep_acc = bh.verify.precision.analyze(_l1_acc_k.specialize(acc_dt=dtypes.bf16, slabs=2), bh.Buffer((2, 1, 16, 16)))
  assert {"pack_truncates_not_rounds", "l1_acc_bf16_narrow", "l1_acc_bf16_nan_as_finite"} <= {q.code for q in rep_acc.hazards}
  assert rep_acc.avoidable_err == pytest.approx(1.0 - (1.0 - 2.0**-7) * (1.0 - 2.0**-8), abs=1e-10)
  assert rep_acc.bits_off > 17.5

  rep_bf16_16 = bh.verify.precision.analyze(_l1_acc_k.specialize(acc_dt=dtypes.bf16, slabs=16), bh.Buffer((16, 1, 16, 16)))
  rep_f32_16 = bh.verify.precision.analyze(_l1_acc_k.specialize(acc_dt=dtypes.f32, slabs=16), bh.Buffer((16, 1, 16, 16)))
  assert rep_f32_16.bits_off == 0.0
  assert rep_bf16_16.avoidable_err > rep_acc.avoidable_err
  assert next(o for o in rep_bf16_16.ops if o.unit == "l1_acc").acc_steps == 15


def test_bfp8_and_bfp4_pack_quirks():
  rep8 = bh.verify.precision.analyze(_pack_k.specialize(out_dt=dtypes.bfp8), _TILE)
  assert "bfp8_shared_exp_flush" in {q.code for q in rep8.hazards}
  rep4 = bh.verify.precision.analyze(_pack_k.specialize(out_dt=dtypes.bfp4), _TILE)
  assert {"bfp4_truncates_from_bfp8", "bfp4_shared_exp_flush"} <= {q.code for q in rep4.hazards}
  assert rep4.bits_off == pytest.approx(1.0, abs=1e-5)


def test_sfpu_fast_approximations_and_stoch_round():
  @bh.kernel(cores=1)
  def fast_ops(g, x):
    d = x.read()
    return sum(fn(fast=True)._pin() for fn in (d.rsqrt, d.exp, d.recip, d.silu, d.tanh)).pack(dtypes.f32)

  @bh.kernel(cores=1)
  def stoch(g, x): return x.read().stoch_round(dtypes.bf16).pack(dtypes.bf16)

  @bh.kernel(cores=1)
  def stoch_i8(g, x): return x.read().stoch_round(dtypes.i8).pack(dtypes.i32)

  rep_f = bh.verify.precision.analyze(fast_ops, _TILE)
  assert {"sfpu_rsqrt_fast", "sfpu_exp_fast", "sfpu_recip_fast", "sfpu_silu_fast", "sfpu_tanh_fast"} <= {q.code for q in rep_f.quirks}
  assert rep_f.bits_off > 18.0

  rep_s = bh.verify.precision.analyze(stoch, _TILE)
  assert "stoch_round_bias" in {q.code for q in rep_s.hazards}
  assert rep_s.bits_off == pytest.approx(1.0, abs=1e-5)
  assert "stoch_round_bias" in {q.code for q in bh.verify.precision.analyze(stoch_i8, _TILE).hazards}
  assert dtypes.fp8e5m2 not in bh.verify.precision._FMT_MAN_BITS


def test_chained_l1_updates_mark_first_pack_intermediate():
  rep = bh.verify.precision.analyze(_l1_acc_k.specialize(acc_dt=dtypes.bf16, slabs=4, tail=True), bh.Buffer((5, 1, 16, 16)))
  l1_ops = [o for o in rep.ops if o.unit == "l1_acc"]
  assert [(o.intermediate, o.acc_steps) for o in l1_ops] == [(True, 3), (False, 1)]


def test_queue_offline_multi_kernel_and_exact_per_spec_counts_and_origins():
  @bh.kernel(cores=1)
  def prod_out(g, x, *, out_dt): return _to_dram(g, x.read().silu().pack(out_dt))

  def step(x):
    y1 = _pack_k(prod_out.specialize(out_dt=dtypes.bf16)(x))
    y2 = _pack_k(prod_out.specialize(out_dt=dtypes.bf16)(y1))
    return prod_out.specialize(out_dt=dtypes.f32)(y2)

  q = bh.Queue.capture(step, _TILE)
  grep = q.precision()
  assert grep.total_launches == 5
  assert grep.bits_off == pytest.approx(16.0, abs=1e-5)
  s = str(grep)
  assert "x2" in s and "test_precision.py:" in s
  assert "pack f32->bf16 (intermediate)" in grep.format(verbose=True)
  assert len(grep.sites()) >= 1


def test_custom_lut6_and_untraced_jit_never_error():
  @bh.kernel(cores=1)
  def custom_lut(g, x): return bh.sfpu.lut6(x.read(), (1.0,) * 6, (0.0,) * 6).pack(dtypes.f32)
  rep = custom_lut.precision(_TILE)
  assert rep.bits_off == 0.0
  assert "sfpu_lut6_fp16_coeff" in {q.code for q in rep.quirks}

  @bh.jit
  def untraced(x): return x
  grep = untraced.precision()
  assert (grep.total_launches, len(grep.missing_kernels)) == (0, 1)


def test_gmpool_sum_rows_movb2d_and_movd2src_precision():
  t4 = bh.Buffer((4, 16, 16), dtypes.bf16)
  t4_bfp4 = bh.Buffer((4, 16, 16), dtypes.bfp4)
  t1 = bh.Buffer((1, 16, 16), dtypes.bf16)

  @bh.kernel(cores=1)
  def fpu_red(g, x):
    xl = x.read()
    return xl.max(over=bh.rows).pack(dtypes.f32), xl.sum(over=bh.rows).pack(dtypes.f32), xl.bcast(row=0, col=0).pack(dtypes.f32)

  for buf in (t4, t4_bfp4):
    rep = bh.verify.precision.analyze(fpu_red, buf)
    assert rep.bits_off == 0.0
    assert any(o.kind.startswith("gmpool") for o in rep.ops)
    assert any(o.kind.startswith("sum_rows") for o in rep.ops)

  @bh.kernel(cores=1)
  def d2s_mm(g, q, k, v): return q.read().matmul(k.read(), fidelity=4).exp2().to_src().matmul(v.read(), fidelity=4).pack(dtypes.f32)
  rep_mm = bh.verify.precision.analyze(d2s_mm, t1, t1, t1)
  qmap = {q.code: q for q in rep_mm.quirks}
  assert qmap["movd2src_f32_to_tf32_trunc"].severity == "info"
  assert rep_mm.bits_off == 0.0

  @bh.kernel(cores=1)
  def d2s_add(g, a, b): return (a.read() + 1.0).to_src().elwadd(b.read()).pack(dtypes.f32)
  rep_add = bh.verify.precision.analyze(d2s_add, t1, t1)
  assert next(q for q in rep_add.quirks if q.code == "movd2src_f32_to_tf32_trunc").severity == "loss"
  assert rep_add.bits_off == pytest.approx(14.0, abs=1e-5)


def test_verify_check_hazard_and_precision_gate():
  @bh.kernel(cores=1)
  def fast_silu(g, x):
    o = g.dram(x)
    o[...] = x.read().silu(fast=True).pack(dtypes.f32)
    return o

  assert bh.verify.check(fast_silu, lambda x: x.silu(), _TILE)
  with pytest.raises(ValueError, match="PRECISION"):
    bh.verify.check(fast_silu, lambda x: x.silu(), _TILE, max_bits_off=1.0)

  @bh.kernel(cores=1)
  def fp16_acc_bug(g, x):
    acc = g.l1((1, 16, 16), dtypes.f16)
    for i in g.loop(2):
      x[i].read().pack(to=acc, add=i > 0, round=True)
    return _to_dram(g, acc)

  x2 = bh.Buffer((2, 1, 16, 16))
  with pytest.raises(ValueError, match="HAZARD.*fp16_l1_acc_underflow_saturate"):
    bh.verify.check(fp16_acc_bug, lambda x: x.sum(axis=0), x2)
  assert bh.verify.check(fp16_acc_bug, lambda x: x.sum(axis=0), x2, allow_hazards=True)
