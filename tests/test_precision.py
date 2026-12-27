from __future__ import annotations

import unittest

import tinybh as bh
from tinybh import dtypes
from tinybh.compiler import dsl


class TestPrecisionAnalysis(unittest.TestCase):
  def test_mvmul_exact_hardware_bounds(self):
    # Exhaustively verified against MatrixUnitArithmetic.md 5b SrcA x 7b SrcB multiplier
    self.assertAlmostEqual(bh.precision.mvmul_max_rel_err(7, 7, frozenset({0})), 1031 / 17415, places=12)
    self.assertAlmostEqual(bh.precision.mvmul_max_rel_err(7, 7, frozenset({0, 1})), 1 / 129, places=12)
    self.assertAlmostEqual(bh.precision.mvmul_max_rel_err(7, 7, frozenset({0, 1, 2})), 7 / 17415, places=12)
    self.assertEqual(bh.precision.mvmul_max_rel_err(7, 7, frozenset({0, 1, 2, 3})), 0.0)
    # TF32/FP16 SrcA mantissa bit 0 is ALWAYS dropped even at HiFi4 -> 1/1025 floor!
    self.assertAlmostEqual(bh.precision.mvmul_max_rel_err(10, 10, frozenset({0, 1, 2, 3})), 1 / 1025, places=12)
    # BFP4 (2 mantissa bits) x BF16: phases {0, 2} are exact; {0, 1} still omits SrcB bit 3
    self.assertEqual(bh.precision.mvmul_max_rel_err(2, 7, frozenset({0, 2})), 0.0)
    self.assertAlmostEqual(bh.precision.mvmul_max_rel_err(2, 7, frozenset({0, 1})), 1 / 129, places=12)

  def test_fp32_exact_kernel_has_zero_bits_off(self):
    @dsl.kernel(cores=1)
    def exact_sfpu(x: bh.dram((1, 16, 16), dtypes.f32)):
      d = x.read().unpack_dst()
      value = (bh.rsqrt(d) + bh.exp(d) + bh.recip(d)).pack(dtypes.f32)
      result = bh.dram.empty(value)
      result[...] = value
      return result

    rep = bh.precision.analyze(exact_sfpu.lower(to="select"))
    self.assertEqual(rep.bits_off, 0.0)
    self.assertEqual(rep.avoidable_err, 0.0)
    self.assertEqual(rep.hazards, ())

  def test_mvmul_fidelity_progression_bf16(self):
    @dsl.kernel(cores=1)
    def mm(a: bh.dram((1, 16, 16), dtypes.bf16), b: bh.dram((1, 16, 16), dtypes.bf16), *, fid: int):
      acc = bh.zeros((1, 16, 16)).mvmul(b.read().unpack_b(), a.read().unpack_a(), fidelity=fid)
      value = acc.pack(dtypes.f32)
      result = bh.dram.empty(value)
      result[...] = value
      return result

    reps = {f: bh.precision.analyze(mm.lower(fid=f, to="select")) for f in (1, 2, 3, 4)}
    self.assertEqual(reps[4].bits_off, 0.0)
    self.assertEqual(reps[4].avoidable_err, 0.0)
    self.assertAlmostEqual(reps[3].avoidable_err, 7 / 17415, places=12)
    self.assertAlmostEqual(reps[2].avoidable_err, 1 / 129, places=12)
    self.assertAlmostEqual(reps[1].avoidable_err, 1031 / 17415, places=12)
    self.assertTrue(reps[1].bits_off > reps[2].bits_off > reps[3].bits_off > reps[4].bits_off == 0.0)

  def test_f32_unpack_to_src_truncates_to_tf32_and_flags_srca_lsb_drop(self):
    @dsl.kernel(cores=1)
    def mm_f32(a: bh.dram((1, 16, 16), dtypes.f32), b: bh.dram((1, 16, 16), dtypes.f32)):
      acc = bh.zeros((1, 16, 16)).mvmul(b.read().unpack_b(), a.read().unpack_a(), fidelity=4)
      value = acc.pack(dtypes.f32)
      result = bh.dram.empty(value)
      result[...] = value
      return result

    rep = bh.precision.analyze(mm_f32.lower(to="select"))
    qmap = {q.code: q for q in rep.quirks}
    self.assertIn("unpack_f32_to_tf32_trunc", qmap)
    self.assertEqual(qmap["unpack_f32_to_tf32_trunc"].severity, "info")
    self.assertIn("srca_tf32_lsb_drop", qmap)
    # For MVMUL, SrcA/SrcB cannot hold FP32: TF32 unpack + HiFi4 IS Blackhole HW max (0 bits off),
    # while rel_err still accurately records the 2^-10 TF32 truncation and 1/1025 SrcA bit-0 floor.
    self.assertEqual(rep.bits_off, 0.0)
    unp_op = next(o for o in rep.ops if o.unit == "unpack")
    self.assertAlmostEqual(unp_op.rel_err, 2.0**-10, places=12)
    fpu_op = next(o for o in rep.ops if o.unit == "fpu")
    self.assertEqual(fpu_op.bits_off, 0.0)
    self.assertAlmostEqual(fpu_op.hw_max_err, 1 / 1025, places=12)

    # By contrast, unpacking f32 to SrcA/SrcB for ELWADD is avoidable (unpack_dst is exact FP32 -> 14b off!).
    @dsl.kernel(cores=1)
    def add_f32_fpu(a: bh.dram((1, 16, 16), dtypes.f32), b: bh.dram((1, 16, 16), dtypes.f32)):
      value = bh.elwadd(b.read().unpack_b(), a.read().unpack_a()).pack(dtypes.f32)
      result = bh.dram.empty(value)
      result[...] = value
      return result

    rep_add = bh.precision.analyze(add_f32_fpu.lower(to="select"))
    self.assertAlmostEqual(rep_add.bits_off, 14.0, places=5)
    self.assertEqual(next(q for q in rep_add.quirks if q.code == "unpack_f32_to_tf32_trunc").severity, "loss")

  def test_fp8_e4m3_pack_and_unpack_hardware_quirks(self):
    @dsl.kernel(cores=1)
    def pack_fp8(x: bh.dram((1, 16, 16), dtypes.f32)):
      value = x.read().unpack_dst().pack(dtypes.fp8e4m3)
      result = bh.dram.empty(value)
      result[...] = value
      return result

    @dsl.kernel(cores=1)
    def unpack_fp8(a: bh.dram((1, 16, 16), dtypes.fp8e4m3), b: bh.dram((1, 16, 16), dtypes.f16)):
      acc = bh.zeros((1, 16, 16)).mvmul(b.read().unpack_b(), a.read().unpack_a(), fidelity=4)
      value = acc.pack(dtypes.f32)
      result = bh.dram.empty(value)
      result[...] = value
      return result

    rep_p = bh.precision.analyze(pack_fp8.lower(to="select"))
    pcodes = {q.code for q in rep_p.hazards}
    self.assertIn("fp8_e4m3_flush_below_2e-7", pcodes)
    self.assertIn("fp8_e4m3_corrupt_2e-7_to_2e-6", pcodes)
    self.assertIn("pack_truncates_not_rounds", pcodes)
    # Truncating instead of rounding final FP8 E4M3 output loses 1.0 avoidable bit (2^-3 vs 2^-4)
    self.assertAlmostEqual(rep_p.bits_off, 1.0, places=5)

    rep_u = bh.precision.analyze(unpack_fp8.lower(to="select"))
    ucodes = {q.code for q in rep_u.hazards}
    self.assertIn("fp8_e4m3_subnormal_ftz", ucodes)

  def test_fp16_pack_and_l1_acc_hardware_bugs(self):
    @dsl.kernel(cores=1)
    def pack_f16_acc(x: bh.dram((2, 1, 16, 16), dtypes.f32)):
      acc = bh.l1.empty((1, 16, 16), dtypes.f16)
      for i in bh.loop(2):
        x[i].read().unpack_dst().pack(to=acc, add=i > 0, round=True)
      result = bh.dram.empty(acc)
      result[...] = acc
      return result

    rep = bh.precision.analyze(pack_f16_acc.lower(to="select"))
    hcodes = {q.code for q in rep.hazards}
    self.assertIn("fp16_corrupt_2e-15_to_2e-14", hcodes)
    self.assertIn("fp16_l1_acc_underflow_saturate", hcodes)
    self.assertIn("l1_acc_fp16_narrow", hcodes)
    # FP16 L1 accumulation (1 add across 2 slabs) is avoidable vs FP32 L1 acc
    self.assertAlmostEqual(rep.avoidable_err, 1.0 - (1.0 - 2.0**-11) ** 2, places=10)
    self.assertGreater(rep.bits_off, 13.5)

  def test_bf16_final_rounded_vs_intermediate_and_l1_acc_truncated(self):
    @dsl.kernel(cores=1)
    def final_bf16(x: bh.dram((1, 16, 16), dtypes.f32)):
      value = x.read().unpack_dst().pack(dtypes.bf16)
      result = bh.dram.empty(value)
      result[...] = value
      return result

    @dsl.kernel(cores=1)
    def l1_acc_bf16(x: bh.dram((2, 1, 16, 16), dtypes.f32)):
      acc = bh.l1.empty((1, 16, 16), dtypes.bf16)
      for i in bh.loop(2):
        x[i].read().unpack_dst().pack(to=acc, add=i > 0, round=True)
      result = bh.dram.empty(acc)
      result[...] = acc
      return result

    # Final BF16 output is SFPU-rounded -> 0 bits off Blackhole hw max for BF16 output!
    rep_fin = bh.precision.analyze(final_bf16.lower(to="select"))
    self.assertEqual(rep_fin.bits_off, 0.0)
    self.assertEqual(rep_fin.hazards, ())

    # Same kernel when its output is consumed downstream in a CommandGraph -> 16 bits off FP32!
    rep_inter = bh.precision.analyze(final_bf16.lower(to="select"), intermediate_outputs=(0,))
    self.assertAlmostEqual(rep_inter.bits_off, 16.0, places=5)

    # BF16 Pack_L1_Acc truncates AND accumulates in BF16 across slabs -> grows with slab count!
    rep_acc = bh.precision.analyze(l1_acc_bf16.lower(to="select"))
    hcodes = {q.code for q in rep_acc.hazards}
    self.assertIn("pack_truncates_not_rounds", hcodes)
    self.assertIn("l1_acc_bf16_narrow", hcodes)
    self.assertIn("l1_acc_bf16_nan_as_finite", hcodes)
    self.assertAlmostEqual(rep_acc.avoidable_err, 1.0 - (1.0 - 2.0**-7) * (1.0 - 2.0**-8), places=10)
    self.assertGreater(rep_acc.bits_off, 17.5)

    # More K-slabs with BF16 Pack_L1_Acc compounds error monotonically vs FP32 L1 accumulator!
    @dsl.kernel(cores=1)
    def multi_slab(x: bh.dram((16, 1, 16, 16), dtypes.f32), *, acc_dt):
      acc = bh.l1.empty((1, 16, 16), acc_dt)
      for i in bh.loop(16):
        x[i].read().unpack_dst().pack(to=acc, add=i > 0, round=True)
      result = bh.dram.empty(acc)
      result[...] = acc
      return result

    rep_bf16_16 = bh.precision.analyze(multi_slab.lower(acc_dt=dtypes.bf16, to="select"))
    rep_f32_16 = bh.precision.analyze(multi_slab.lower(acc_dt=dtypes.f32, to="select"))
    self.assertEqual(rep_f32_16.bits_off, 0.0)
    self.assertGreater(rep_bf16_16.avoidable_err, rep_acc.avoidable_err)
    self.assertEqual(next(o for o in rep_bf16_16.ops if o.unit == "l1_acc").acc_steps, 15)

  def test_bfp8_and_bfp4_pack_quirks(self):
    @dsl.kernel(cores=1)
    def pack_bfp8(x: bh.dram((1, 16, 16), dtypes.f32)):
      value = x.read().unpack_dst().pack(dtypes.bfp8)
      result = bh.dram.empty(value)
      result[...] = value
      return result

    @dsl.kernel(cores=1)
    def pack_bfp4(x: bh.dram((1, 16, 16), dtypes.f32)):
      value = x.read().unpack_dst().pack(dtypes.bfp4)
      result = bh.dram.empty(value)
      result[...] = value
      return result

    rep8 = bh.precision.analyze(pack_bfp8.lower(to="select"))
    self.assertIn("bfp8_shared_exp_flush", {q.code for q in rep8.hazards})

    rep4 = bh.precision.analyze(pack_bfp4.lower(to="select"))
    h4 = {q.code for q in rep4.hazards}
    self.assertIn("bfp4_truncates_from_bfp8", h4)
    self.assertIn("bfp4_shared_exp_flush", h4)
    # BFP4 truncates from BFP8 -> 1 bit off rounded 2-bit mantissa
    self.assertAlmostEqual(rep4.bits_off, 1.0, places=5)

  def test_sfpu_fast_approximations_and_stoch_round(self):
    @dsl.kernel(cores=1)
    def fast_ops(x: bh.dram((1, 16, 16), dtypes.f32)):
      d = x.read().unpack_dst()
      # One SFPU pass has eight LRegs and one lut6 table, so each function gets a pass of its own and the sum is a sixth.
      y = sum(fn(d, fast=True).eval() for fn in (bh.rsqrt, bh.exp, bh.recip, bh.silu, bh.tanh))
      value = y.pack(dtypes.f32)
      result = bh.dram.empty(value)
      result[...] = value
      return result

    @dsl.kernel(cores=1)
    def stoch(x: bh.dram((1, 16, 16), dtypes.f32)):
      d = x.read().unpack_dst().stoch_round(dtypes.bf16)
      value = d.pack(dtypes.bf16)
      result = bh.dram.empty(value)
      result[...] = value
      return result

    rep_f = bh.precision.analyze(fast_ops.lower(to="select"))
    codes = {q.code for q in rep_f.quirks}
    self.assertTrue({"sfpu_rsqrt_fast", "sfpu_exp_fast", "sfpu_recip_fast", "sfpu_silu_fast", "sfpu_tanh_fast"} <= codes)
    self.assertGreater(rep_f.bits_off, 18.0)  # silu_fast ~0.072 abs error vs ~1e-7

    rep_s = bh.precision.analyze(stoch.lower(to="select"))
    self.assertIn("stoch_round_bias", {q.code for q in rep_s.hazards})
    self.assertAlmostEqual(rep_s.bits_off, 1.0, places=5)

  def test_chained_l1_updates_mark_first_pack_intermediate(self):
    @dsl.kernel(cores=1)
    def chained_folds(x: bh.dram((5, 1, 16, 16), dtypes.f32)):
      out = bh.l1.empty((1, 16, 16), dtypes.bf16)
      for i in bh.loop(4):
        x[i].read().unpack_dst().pack(to=out, add=i > 0, round=True)
      x[4].read().unpack_dst().pack(to=out, add=True, round=True)
      result = bh.dram.empty(out)
      result[...] = out
      return result

    rep = bh.precision.analyze(chained_folds.lower(to="select"))
    l1_ops = [o for o in rep.ops if o.unit == "l1_acc"]
    self.assertEqual(len(l1_ops), 2)
    self.assertTrue(l1_ops[0].intermediate)
    self.assertEqual(l1_ops[0].acc_steps, 3)
    self.assertFalse(l1_ops[1].intermediate)
    self.assertEqual(l1_ops[1].acc_steps, 1)

  def test_trace_offline_multi_kernel_and_exact_per_spec_counts_and_origins(self):
    @dsl.kernel(cores=1)
    def prod_out(x: bh.dram((1, 16, 16), dtypes.f32), *, out_dt):
      value = bh.silu(x.read().unpack_dst()).pack(out_dt)
      result = bh.dram.empty(value)
      result[...] = value
      return result

    @dsl.kernel(cores=1)
    def cons(x: bh.dram((1, 16, 16), dtypes.bf16)):
      value = x.read().unpack_dst().pack(dtypes.f32)
      result = bh.dram.empty(value)
      result[...] = value
      return result

    def step(x):
      # 2 BF16 intermediate launches + 1 FP32 final launch of the same kernel name `prod_out`
      m1 = prod_out(x, out_dt=dtypes.bf16)
      y1 = cons(m1)
      m2 = prod_out(y1, out_dt=dtypes.bf16)
      y2 = cons(m2)
      return prod_out(y2, out_dt=dtypes.f32)

    grep = bh.precision.trace(step, bh.Buffer((1, 16, 16), dtypes.f32))
    self.assertEqual(grep.total_launches, 5)
    self.assertAlmostEqual(grep.bits_off, 16.0, places=5)
    s = grep.summary()
    # Exact per-spec launch count: 2 degraded BF16 intermediate launches (NOT 3 total `prod_out` launches)
    self.assertIn("x2", s)
    self.assertIn("test_precision.py:", s)
    sv = grep.summary(verbose=True)
    self.assertIn("pack f32->bf16 (intermediate)", sv)
    self.assertTrue(len(grep.sites()) >= 1)

  def test_custom_lut6_and_untraced_jit_never_error(self):

    @dsl.kernel(cores=1)
    def custom_lut(x: bh.dram((1, 16, 16), dtypes.f32)):
      d = bh.sfpu.lut6(x.read().unpack_dst(), (1.0,) * 6, (0.0,) * 6)
      value = d.pack(dtypes.f32)
      result = bh.dram.empty(value)
      result[...] = value
      return result

    rep = bh.precision.analyze(custom_lut.lower(to="select"))
    self.assertEqual(rep.bits_off, 0.0)
    self.assertIn("sfpu_lut6_fp16_coeff", {q.code for q in rep.quirks})

    @bh.jit
    def untraced(x):
      return x

    grep = bh.precision.analyze(untraced)
    self.assertEqual(grep.total_launches, 0)
    self.assertTrue(len(grep.missing_kernels) == 1)

  def test_precision_disk_cache_skips_select_and_rebinds_origins(self):
    import tempfile
    from pathlib import Path
    from unittest.mock import patch
    from tinybh.compiler import lower as sel_mod

    @dsl.kernel(cores=1)
    def k1(x: bh.dram((1, 16, 16), dtypes.f32)):
      value = bh.exp(x.read().unpack_dst(), fast=True).pack(dtypes.f32)
      result = bh.dram.empty(value)
      result[...] = value
      return result

    @dsl.kernel(cores=1)
    def k2(x: bh.dram((1, 16, 16), dtypes.f32)):
      value = bh.exp(x.read().unpack_dst(), fast=True).pack(dtypes.f32)
      result = bh.dram.empty(value)
      result[...] = value
      return result

    with tempfile.TemporaryDirectory() as td:
      with patch.object(bh.precision, "CACHE_DIR", td), patch.object(bh.precision, "_report_cache", {}):
        with bh.Context(TT_KERNEL_CACHE=1):
          r1 = bh.precision.analyze(k1.lower(to="trace"))
          self.assertGreater(r1.bits_off, 9.0)
          files = list((Path(td) / "precision").glob("*.json"))
          self.assertEqual(len(files), 1)

          # Clear in-memory cache: second kernel with identical trace hits disk cache WITHOUT calling select()
          # AND rebinds both the live kernel name (`k2`) and live line number!
          bh.precision._report_cache.clear()
          with patch.object(sel_mod, "select", side_effect=AssertionError("select should be skipped on cache hit")):
            r2 = bh.precision.analyze(k2.lower(to="trace"))
          self.assertEqual(r2.name, "k2")
          self.assertAlmostEqual(r2.bits_off, r1.bits_off, places=6)
          self.assertNotEqual(r1.ops[0].origin, r2.ops[0].origin)

          # Corrupted disk entry gracefully recomputes instead of raising
          bh.precision._report_cache.clear()
          files[0].write_bytes(b"corrupt")
          r3 = bh.precision.analyze(k2.lower(to="trace"))
          self.assertAlmostEqual(r3.bits_off, r1.bits_off, places=6)

  def test_runtime_stays_stdlib_only(self):
    import subprocess, sys
    r = subprocess.run(
      [sys.executable, "-c", "import sys, tinybh; from tinybh import precision; assert 'tinygrad' not in sys.modules and 'numpy' not in sys.modules"],
      check=True,
    )
    self.assertEqual(r.returncode, 0)


if __name__ == "__main__":
  unittest.main()
