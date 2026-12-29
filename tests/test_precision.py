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
def _pack_k(g, x, *, out_dt=dtypes.f32): return _to_dram(g, x.read().pack(out_dt))

@bh.kernel(cores=1)
def _mm_k(g, a, b, *, fid=4): return b.read().matmul(a.read(), fidelity=fid).pack(dtypes.f32)

@bh.kernel(cores=1)
def _l1_acc_k(g, x, *, acc_dt=dtypes.bf16, slabs=2, tail=False):
  acc = g.l1((1, 16, 16), acc_dt)
  for i in g.loop(slabs): x[i].read().pack(to=acc, add=i > 0, round=True)
  if tail: x[slabs].read().pack(to=acc, add=True, round=True)
  return _to_dram(g, acc)


@pytest.mark.parametrize("mb_a,mb_b,phases,expected", [
  (7, 7, frozenset({0}), 1031 / 17415), (7, 7, frozenset({0, 1}), 1 / 129),
  (7, 7, frozenset({0, 1, 2}), 7 / 17415), (7, 7, frozenset({0, 1, 2, 3}), 0.0),
  (10, 10, frozenset({0, 1, 2, 3}), 1 / 1025),
  (2, 7, frozenset({0, 2}), 0.0), (2, 7, frozenset({0, 1}), 1 / 129),
])
def test_mvmul_exact_hardware_bounds(mb_a, mb_b, phases, expected):
  assert bh.verify.precision.mvmul_max_rel_err(mb_a, mb_b, phases) == pytest.approx(expected, abs=1e-12)


def test_exact_sfpu_and_mvmul_fidelity_and_tf32():
  rep0 = bh.verify.precision.analyze(bh.kernel(lambda g, x: ((d := x.read()), (d.rsqrt() + d.exp() + d.recip()).pack(dtypes.f32))[1], cores=1), _TILE)
  assert (rep0.bits_off, rep0.avoidable_err, rep0.hazards) == (0.0, 0.0, ())

  reps = {f: bh.verify.precision.analyze(_mm_k.specialize(fid=f), _TILE_BF16, _TILE_BF16) for f in (1, 2, 3, 4)}
  assert (reps[4].bits_off, reps[4].avoidable_err) == (0.0, 0.0)
  for fid, err in ((3, 7 / 17415), (2, 1 / 129), (1, 1031 / 17415)):
    assert reps[fid].avoidable_err == pytest.approx(err, abs=1e-12)
  assert reps[1].bits_off > reps[2].bits_off > reps[3].bits_off > reps[4].bits_off == 0.0

  rep = bh.verify.precision.analyze(_mm_k, _TILE, _TILE)
  qmap = {q.code: q for q in rep.quirks}
  assert qmap["unpack_f32_to_tf32_trunc"].severity == "info" and "srca_tf32_lsb_drop" in qmap and rep.bits_off == 0.0
  assert next(o for o in rep.ops if o.unit == "unpack").rel_err == pytest.approx(2.0**-10, abs=1e-12)
  fpu_op = next(o for o in rep.ops if o.unit == "fpu")
  assert fpu_op.bits_off == 0.0 and fpu_op.hw_max_err == pytest.approx(1 / 1025, abs=1e-12)

  rep_add = bh.verify.precision.analyze(bh.kernel(lambda g, a, b: b.read().elwadd(a.read()).pack(dtypes.f32), cores=1), _TILE, _TILE)
  assert rep_add.bits_off == pytest.approx(14.0, abs=1e-5)
  assert next(q for q in rep_add.quirks if q.code == "unpack_f32_to_tf32_trunc").severity == "loss"


@pytest.mark.parametrize("out_dt,hazards,bits_off", [
  (dtypes.fp8e4m3, {"fp8_e4m3_flush_below_2e-7", "fp8_e4m3_corrupt_2e-7_to_2e-6", "pack_truncates_not_rounds"}, 1.0),
  (dtypes.f16, {"pack_truncates_not_rounds", "fp16_corrupt_2e-15_to_2e-14"}, 1.0),
  (dtypes.bfp8, {"bfp8_shared_exp_flush"}, None),
  (dtypes.bfp4, {"bfp4_truncates_from_bfp8", "bfp4_shared_exp_flush"}, 1.0),
  (dtypes.bf16, set(), 0.0),
], ids=lambda v: v.name if hasattr(v, "name") else str(v))
def test_pack_format_quirks(out_dt, hazards, bits_off):
  rep = bh.verify.precision.analyze(_pack_k.specialize(out_dt=out_dt), _TILE)
  assert hazards <= {q.code for q in rep.hazards}
  if bits_off is not None: assert rep.bits_off == pytest.approx(bits_off, abs=1e-5)
  if out_dt is dtypes.bf16:
    assert rep.hazards == ()
    rep_mid = bh.verify.precision.analyze(_pack_k.specialize(out_dt=dtypes.bf16), _TILE, intermediate_outputs=(0,))
    assert rep_mid.bits_off == pytest.approx(16.0, abs=1e-5)
  if out_dt is dtypes.fp8e4m3:
    rep_u = bh.verify.precision.analyze(_mm_k, bh.Buffer((1, 16, 16), dtypes.fp8e4m3), bh.Buffer((1, 16, 16), dtypes.f16))
    assert "fp8_e4m3_subnormal_ftz" in {q.code for q in rep_u.hazards}


def test_l1_acc_quirks_and_chaining():
  rep_f16 = bh.verify.precision.analyze(_l1_acc_k.specialize(acc_dt=dtypes.f16, slabs=2), bh.Buffer((2, 1, 16, 16)))
  assert {"pack_truncates_not_rounds", "fp16_corrupt_2e-15_to_2e-14", "fp16_l1_acc_underflow_saturate", "l1_acc_fp16_narrow"} <= {q.code for q in rep_f16.hazards}
  assert rep_f16.avoidable_err == pytest.approx(1.0 - (1.0 - 2.0**-10) * (1.0 - 2.0**-11), abs=1e-10) and rep_f16.bits_off > 14.0

  rep_bf = bh.verify.precision.analyze(_l1_acc_k.specialize(acc_dt=dtypes.bf16, slabs=2), bh.Buffer((2, 1, 16, 16)))
  assert {"pack_truncates_not_rounds", "l1_acc_bf16_narrow", "l1_acc_bf16_nan_as_finite"} <= {q.code for q in rep_bf.hazards}
  assert rep_bf.avoidable_err == pytest.approx(1.0 - (1.0 - 2.0**-7) * (1.0 - 2.0**-8), abs=1e-10) and rep_bf.bits_off > 17.5

  rep_bf16 = bh.verify.precision.analyze(_l1_acc_k.specialize(acc_dt=dtypes.bf16, slabs=16), bh.Buffer((16, 1, 16, 16)))
  assert bh.verify.precision.analyze(_l1_acc_k.specialize(acc_dt=dtypes.f32, slabs=16), bh.Buffer((16, 1, 16, 16))).bits_off == 0.0
  assert rep_bf16.avoidable_err > rep_bf.avoidable_err and next(o for o in rep_bf16.ops if o.unit == "l1_acc").acc_steps == 15

  rep_chain = bh.verify.precision.analyze(_l1_acc_k.specialize(acc_dt=dtypes.bf16, slabs=4, tail=True), bh.Buffer((5, 1, 16, 16)))
  assert [(o.intermediate, o.acc_steps) for o in rep_chain.ops if o.unit == "l1_acc"] == [(True, 3), (False, 1)]


def test_sfpu_fast_stoch_lut6_fpu_red_and_movd2src():
  @bh.kernel(cores=1)
  def fast_ops(g, x):
    d = x.read()
    return sum(fn(fast=True)._pin() for fn in (d.rsqrt, d.exp, d.recip, d.silu, d.tanh)).pack(dtypes.f32)
  rep_f = bh.verify.precision.analyze(fast_ops, _TILE)
  assert {"sfpu_rsqrt_fast", "sfpu_exp_fast", "sfpu_recip_fast", "sfpu_silu_fast", "sfpu_tanh_fast"} <= {q.code for q in rep_f.quirks}
  assert rep_f.bits_off > 18.0

  rep_s = bh.verify.precision.analyze(bh.kernel(lambda g, x: x.read().stoch_round(dtypes.bf16).pack(dtypes.bf16), cores=1), _TILE)
  assert "stoch_round_bias" in {q.code for q in rep_s.hazards} and rep_s.bits_off == pytest.approx(1.0, abs=1e-5)
  rep_si8 = bh.verify.precision.analyze(bh.kernel(lambda g, x: x.read().stoch_round(dtypes.i8).pack(dtypes.i32), cores=1), _TILE)
  assert "stoch_round_bias" in {q.code for q in rep_si8.hazards}
  assert dtypes.fp8e5m2 not in bh.verify.precision._FMT_MAN_BITS

  rep_lut = bh.kernel(lambda g, x: bh.sfpu.lut6(x.read(), (1.0,) * 6, (0.0,) * 6).pack(dtypes.f32), cores=1).precision(_TILE)
  assert rep_lut.bits_off == 0.0 and "sfpu_lut6_fp16_coeff" in {q.code for q in rep_lut.quirks}
  assert (bh.jit(lambda x: x).precision().total_launches, len(bh.jit(lambda x: x).precision().missing_kernels)) == (0, 1)

  @bh.kernel(cores=1)
  def fpu_red(g, x):
    xl = x.read()
    return xl.max(over=bh.rows).pack(dtypes.f32), xl.sum(over=bh.rows).pack(dtypes.f32), xl.bcast(row=0, col=0).pack(dtypes.f32)
  for dt in (dtypes.bf16, dtypes.bfp4):
    rep = bh.verify.precision.analyze(fpu_red, bh.Buffer((4, 16, 16), dt))
    assert rep.bits_off == 0.0 and any(o.kind.startswith("gmpool") for o in rep.ops) and any(o.kind.startswith("sum_rows") for o in rep.ops)

  rep_mm = bh.verify.precision.analyze(
    bh.kernel(lambda g, q, k, v: q.read().matmul(k.read(), fidelity=4).exp2().to_src().matmul(v.read(), fidelity=4).pack(dtypes.f32), cores=1),
    _TILE_BF16, _TILE_BF16, _TILE_BF16)
  assert {q.code: q for q in rep_mm.quirks}["movd2src_f32_to_tf32_trunc"].severity == "info" and rep_mm.bits_off == 0.0
  rep_add = bh.verify.precision.analyze(
    bh.kernel(lambda g, a, b: (a.read() + 1.0).to_src().elwadd(b.read()).pack(dtypes.f32), cores=1), _TILE_BF16, _TILE_BF16)
  assert next(q for q in rep_add.quirks if q.code == "movd2src_f32_to_tf32_trunc").severity == "loss"
  assert rep_add.bits_off == pytest.approx(14.0, abs=1e-5)


def test_queue_offline_precision_and_verify_gates():
  @bh.kernel(cores=1)
  def prod_out(g, x, *, out_dt): return _to_dram(g, x.read().silu().pack(out_dt))
  def step(x):
    y1 = _pack_k(prod_out.specialize(out_dt=dtypes.bf16)(x))
    return prod_out.specialize(out_dt=dtypes.f32)(_pack_k(prod_out.specialize(out_dt=dtypes.bf16)(y1)))

  grep = bh.Queue.capture(step, _TILE).precision()
  assert grep.total_launches == 5 and grep.bits_off == pytest.approx(16.0, abs=1e-5) and len(grep.sites()) >= 1
  assert "x2" in str(grep) and "test_precision.py:" in str(grep) and "pack f32->bf16 (intermediate)" in grep.format(verbose=True)

  fast_silu = bh.kernel(lambda g, x: _to_dram(g, x.read().silu(fast=True).pack(dtypes.f32)), cores=1)
  assert bh.verify.check(fast_silu, lambda x: x.silu(), _TILE)
  with pytest.raises(ValueError, match="PRECISION"): bh.verify.check(fast_silu, lambda x: x.silu(), _TILE, max_bits_off=1.0)

  x2 = bh.Buffer((2, 1, 16, 16))
  fp16_acc = _l1_acc_k.specialize(acc_dt=dtypes.f16, slabs=2)
  with pytest.raises(ValueError, match="HAZARD.*fp16_l1_acc_underflow_saturate"):
    bh.verify.check(fp16_acc, lambda x: x.sum(axis=0), x2)
  assert bh.verify.check(fp16_acc, lambda x: x.sum(axis=0), x2, allow_hazards=True)

  relu6_k = bh.kernel(lambda g, x: _to_dram(g, x.read().pack(dtypes.bf16, relu=6.0)), cores=1)
  assert "pack_relu_thresh_bf16" in {q.code for q in bh.verify.precision.analyze(relu6_k, _TILE).quirks}
