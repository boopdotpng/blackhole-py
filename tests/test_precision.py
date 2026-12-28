from __future__ import annotations
import unittest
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

class TestPrecisionAnalysis(unittest.TestCase):
  def test_mvmul_exact_hardware_bounds(self):
    # Exhaustively verified against MatrixUnitArithmetic.md 5b SrcA x 7b SrcB multiplier
    self.assertAlmostEqual(bh.precision.mvmul_max_rel_err(7, 7, frozenset({0})), 1031 / 17415, places=12)
    self.assertAlmostEqual(bh.precision.mvmul_max_rel_err(7, 7, frozenset({0, 1})), 1 / 129, places=12)
    self.assertAlmostEqual(bh.precision.mvmul_max_rel_err(7, 7, frozenset({0, 1, 2})), 7 / 17415, places=12)
    self.assertEqual(bh.precision.mvmul_max_rel_err(7, 7, frozenset({0, 1, 2, 3})), 0.0)
    # TF32/FP16 SrcA mantissa bit 0 is ALWAYS dropped even at HiFi4 -> 1/1025 floor
    self.assertAlmostEqual(bh.precision.mvmul_max_rel_err(10, 10, frozenset({0, 1, 2, 3})), 1 / 1025, places=12)
    # BFP4 (2 mantissa bits) x BF16: phases {0, 2} are exact; {0, 1} still omits SrcB bit 3
    self.assertEqual(bh.precision.mvmul_max_rel_err(2, 7, frozenset({0, 2})), 0.0)
    self.assertAlmostEqual(bh.precision.mvmul_max_rel_err(2, 7, frozenset({0, 1})), 1 / 129, places=12)

  def test_fp32_exact_kernel_has_zero_bits_off(self):
    @bh.kernel(cores=1)
    def exact_sfpu(g, x):
      d = x.read()
      return (d.rsqrt() + d.exp() + d.recip()).pack(dtypes.f32)
    rep = bh.precision.analyze(exact_sfpu, _TILE)
    self.assertEqual((rep.bits_off, rep.avoidable_err, rep.hazards), (0.0, 0.0, ()))

  def test_mvmul_fidelity_progression_bf16(self):
    reps = {f: bh.precision.analyze(_mm_k.specialize(fid=f), _TILE_BF16, _TILE_BF16) for f in (1, 2, 3, 4)}
    self.assertEqual((reps[4].bits_off, reps[4].avoidable_err), (0.0, 0.0))
    self.assertAlmostEqual(reps[3].avoidable_err, 7 / 17415, places=12)
    self.assertAlmostEqual(reps[2].avoidable_err, 1 / 129, places=12)
    self.assertAlmostEqual(reps[1].avoidable_err, 1031 / 17415, places=12)
    self.assertTrue(reps[1].bits_off > reps[2].bits_off > reps[3].bits_off > reps[4].bits_off == 0.0)

  def test_f32_unpack_to_src_truncates_to_tf32_and_flags_srca_lsb_drop(self):
    rep = bh.precision.analyze(_mm_k, _TILE, _TILE)
    qmap = {q.code: q for q in rep.quirks}
    self.assertEqual(qmap["unpack_f32_to_tf32_trunc"].severity, "info")
    self.assertIn("srca_tf32_lsb_drop", qmap)
    self.assertEqual(rep.bits_off, 0.0)
    self.assertAlmostEqual(next(o for o in rep.ops if o.unit == "unpack").rel_err, 2.0**-10, places=12)
    fpu_op = next(o for o in rep.ops if o.unit == "fpu")
    self.assertEqual(fpu_op.bits_off, 0.0)
    self.assertAlmostEqual(fpu_op.hw_max_err, 1 / 1025, places=12)

    # Unpacking f32 to SrcA/SrcB for ELWADD is avoidable (unpack_dst is exact FP32 -> 14b off)
    @bh.kernel(cores=1)
    def add_f32_fpu(g, a, b): return b.read().elwadd(a.read()).pack(dtypes.f32)
    rep_add = bh.precision.analyze(add_f32_fpu, _TILE, _TILE)
    self.assertAlmostEqual(rep_add.bits_off, 14.0, places=5)
    self.assertEqual(next(q for q in rep_add.quirks if q.code == "unpack_f32_to_tf32_trunc").severity, "loss")

  def test_fp8_e4m3_pack_and_unpack_hardware_quirks(self):
    rep_p = bh.precision.analyze(_pack_k.specialize(out_dt=dtypes.fp8e4m3), _TILE)
    self.assertTrue({"fp8_e4m3_flush_below_2e-7", "fp8_e4m3_corrupt_2e-7_to_2e-6", "pack_truncates_not_rounds"} <= {q.code for q in rep_p.hazards})
    self.assertAlmostEqual(rep_p.bits_off, 1.0, places=5)

    rep_u = bh.precision.analyze(_mm_k, bh.Buffer((1, 16, 16), dtypes.fp8e4m3), bh.Buffer((1, 16, 16), dtypes.f16))
    self.assertIn("fp8_e4m3_subnormal_ftz", {q.code for q in rep_u.hazards})

  def test_fp16_pack_and_l1_acc_hardware_bugs(self):
    rep = bh.precision.analyze(_l1_acc_k.specialize(acc_dt=dtypes.f16, slabs=2), bh.Buffer((2, 1, 16, 16)))
    self.assertTrue({"fp16_corrupt_2e-15_to_2e-14", "fp16_l1_acc_underflow_saturate", "l1_acc_fp16_narrow"} <= {q.code for q in rep.hazards})
    self.assertAlmostEqual(rep.avoidable_err, 1.0 - (1.0 - 2.0**-11) ** 2, places=10)
    self.assertGreater(rep.bits_off, 13.5)

  def test_bf16_final_rounded_vs_intermediate_and_l1_acc_truncated(self):
    bf16_k = _pack_k.specialize(out_dt=dtypes.bf16)
    rep_fin = bh.precision.analyze(bf16_k, _TILE)
    self.assertEqual((rep_fin.bits_off, rep_fin.hazards), (0.0, ()))
    self.assertAlmostEqual(bh.precision.analyze(bf16_k, _TILE, intermediate_outputs=(0,)).bits_off, 16.0, places=5)

    rep_acc = bh.precision.analyze(_l1_acc_k.specialize(acc_dt=dtypes.bf16, slabs=2), bh.Buffer((2, 1, 16, 16)))
    self.assertTrue({"pack_truncates_not_rounds", "l1_acc_bf16_narrow", "l1_acc_bf16_nan_as_finite"} <= {q.code for q in rep_acc.hazards})
    self.assertAlmostEqual(rep_acc.avoidable_err, 1.0 - (1.0 - 2.0**-7) * (1.0 - 2.0**-8), places=10)
    self.assertGreater(rep_acc.bits_off, 17.5)

    rep_bf16_16 = bh.precision.analyze(_l1_acc_k.specialize(acc_dt=dtypes.bf16, slabs=16), bh.Buffer((16, 1, 16, 16)))
    rep_f32_16 = bh.precision.analyze(_l1_acc_k.specialize(acc_dt=dtypes.f32, slabs=16), bh.Buffer((16, 1, 16, 16)))
    self.assertEqual(rep_f32_16.bits_off, 0.0)
    self.assertGreater(rep_bf16_16.avoidable_err, rep_acc.avoidable_err)
    self.assertEqual(next(o for o in rep_bf16_16.ops if o.unit == "l1_acc").acc_steps, 15)

  def test_bfp8_and_bfp4_pack_quirks(self):
    rep8 = bh.precision.analyze(_pack_k.specialize(out_dt=dtypes.bfp8), _TILE)
    self.assertIn("bfp8_shared_exp_flush", {q.code for q in rep8.hazards})
    rep4 = bh.precision.analyze(_pack_k.specialize(out_dt=dtypes.bfp4), _TILE)
    self.assertTrue({"bfp4_truncates_from_bfp8", "bfp4_shared_exp_flush"} <= {q.code for q in rep4.hazards})
    self.assertAlmostEqual(rep4.bits_off, 1.0, places=5)

  def test_sfpu_fast_approximations_and_stoch_round(self):
    @bh.kernel(cores=1)
    def fast_ops(g, x):
      d = x.read()
      return sum(fn(fast=True).eval() for fn in (d.rsqrt, d.exp, d.recip, d.silu, d.tanh)).pack(dtypes.f32)
    @bh.kernel(cores=1)
    def stoch(g, x): return x.read().stoch_round(dtypes.bf16).pack(dtypes.bf16)

    rep_f = bh.precision.analyze(fast_ops, _TILE)
    self.assertTrue({"sfpu_rsqrt_fast", "sfpu_exp_fast", "sfpu_recip_fast", "sfpu_silu_fast", "sfpu_tanh_fast"} <= {q.code for q in rep_f.quirks})
    self.assertGreater(rep_f.bits_off, 18.0)

    rep_s = bh.precision.analyze(stoch, _TILE)
    self.assertIn("stoch_round_bias", {q.code for q in rep_s.hazards})
    self.assertAlmostEqual(rep_s.bits_off, 1.0, places=5)

  def test_chained_l1_updates_mark_first_pack_intermediate(self):
    rep = bh.precision.analyze(_l1_acc_k.specialize(acc_dt=dtypes.bf16, slabs=4, tail=True), bh.Buffer((5, 1, 16, 16)))
    l1_ops = [o for o in rep.ops if o.unit == "l1_acc"]
    self.assertEqual([(o.intermediate, o.acc_steps) for o in l1_ops], [(True, 3), (False, 1)])

  def test_trace_offline_multi_kernel_and_exact_per_spec_counts_and_origins(self):
    @bh.kernel(cores=1)
    def prod_out(g, x, *, out_dt): return _to_dram(g, x.read().silu().pack(out_dt))

    def step(x):
      y1 = _pack_k(prod_out.specialize(out_dt=dtypes.bf16)(x))
      y2 = _pack_k(prod_out.specialize(out_dt=dtypes.bf16)(y1))
      return prod_out.specialize(out_dt=dtypes.f32)(y2)

    grep = bh.precision.trace(step, _TILE)
    self.assertEqual(grep.total_launches, 5)
    self.assertAlmostEqual(grep.bits_off, 16.0, places=5)
    s = grep.summary()
    self.assertIn("x2", s)
    self.assertIn("test_precision.py:", s)
    self.assertIn("pack f32->bf16 (intermediate)", grep.summary(verbose=True))
    self.assertGreaterEqual(len(grep.sites()), 1)

  def test_custom_lut6_and_untraced_jit_never_error(self):
    @bh.kernel(cores=1)
    def custom_lut(g, x): return bh.sfpu.lut6(x.read(), (1.0,) * 6, (0.0,) * 6).pack(dtypes.f32)
    rep = bh.precision.analyze(custom_lut, _TILE)
    self.assertEqual(rep.bits_off, 0.0)
    self.assertIn("sfpu_lut6_fp16_coeff", {q.code for q in rep.quirks})

    @bh.jit
    def untraced(x): return x
    grep = bh.precision.analyze(untraced)
    self.assertEqual((grep.total_launches, len(grep.missing_kernels)), (0, 1))

if __name__ == "__main__":
  unittest.main()
