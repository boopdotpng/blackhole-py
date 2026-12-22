"""Tests for `tinybh.verify` (bit-accurate Blackhole arithmetic, Layer-1 precision analyzer, Lean 4 export)."""
from __future__ import annotations
import unittest
import numpy as np
from tinybh import Device, Tensor, Variable, dtypes
from tinybh.compiler import (NATIVES, Broadcast, coord, dst, dst_bcast, elwadd, kernel, l1, mvmul, put, raw_tensix, send, sfpu, tiles)
from tinybh.hw import tensix as tt
from tinybh.ir.ops import Ops, UOp
from tinybh.verify import (
  HANDLED_NATIVES, analyze_kernel, bf16_round, bf16_truncate, bfp_decode, bfp_encode, export_kernel_lean,
  fp8_bh, fp16_bh, fpu_matvec, fpu_mul_sig, sfpu_exp, sfpu_exp2, sfpu_log2,
  sfpu_recip, sfpu_rsqrt, sfpu_sigmoid, sfpu_sqrt, sfpu_tanh, sfpu_tanh_fast, tf32_truncate,
)
from tinybh.verify.hw_arith import _arecip
from examples.gemv import gemv
from examples.matmul import Plan, matmul

card = unittest.skipUnless(Device.available(), "needs the card")


class TestHwArith(unittest.TestCase):
  def test_fpu_fidelity_exhaustive_matches_lean(self):
    """Exhaustive check over all 256 x 256 8-bit significands matching `Blackhole.Precision`."""
    a = np.arange(256, dtype=np.uint32)[:, None]
    b = np.arange(256, dtype=np.uint32)[None, :]
    exact = a * b
    self.assertEqual(int((exact - fpu_mul_sig(a, b, 4)).max()), 0)
    self.assertEqual(int((exact - fpu_mul_sig(a, b, 0)).max()), 0)
    self.assertEqual(int((exact - fpu_mul_sig(a, b, 3)).max()), 7)
    self.assertEqual(int((exact - fpu_mul_sig(a, b, 2)).max()), 255)
    self.assertEqual(int((exact - fpu_mul_sig(a, b, 1)).max()), 2033)
    for p in (0, 1, 2, 3, 4):
      self.assertTrue(bool((fpu_mul_sig(a, b, p) <= exact).all()))

  def test_bfp_encode_decode_and_neg_zero_safety(self):
    rng = np.random.default_rng(7)
    x = rng.standard_normal((2, 4, 16, 16)).astype(np.float32)
    x[0, 0, 0, 0] = -1e-9  # tiny negative number that quantizes to magnitude 0
    for bits, tol in ((4, 0.14), (8, 1e-2)):
      packed = bfp_encode(x, bits=bits)
      dec = bfp_decode(packed, bits=bits, strict_neg_zero=True)
      self.assertTrue(bool(np.isfinite(dec).all()), f"bfp{bits} emitted -0 (-inf)")
      row_max = np.maximum(np.abs(x).max(axis=-1, keepdims=True), 1e-30)
      rel_block = np.abs(dec - x) / row_max
      self.assertLess(float(rel_block.max()), tol)

    # Explicitly inject Blackhole -0 hazard (`0x8` nibble in BFP4) and confirm strict decoder catches `-inf`
    bad = bfp_encode(np.ones((1, 1, 16, 16), np.float32), bits=4)
    bad[0, 1, 0] = np.uint8(0x08)  # low nibble = sign=1, mag=0
    dec_bad = bfp_decode(bad, bits=4, strict_neg_zero=True)
    self.assertTrue(bool(np.isneginf(dec_bad[0, 0, 0, 0])))

  def test_scalar_formats_ftz(self):
    sub = np.array([1e-40, -1e-40, 1.5, -2.25], dtype=np.float32)
    self.assertEqual(float(bf16_truncate(sub)[0]), 0.0)
    self.assertEqual(float(bf16_round(sub)[2]), 1.5)
    self.assertEqual(float(tf32_truncate(sub)[3]), -2.25)
    self.assertEqual(float(fp16_bh(np.array([1e-6], np.float32))[0]), 0.0)
    self.assertEqual(float(fp8_bh(np.array([1.0, 448.0, 1000.0], np.float32), "e4m3")[2]), 448.0)
    self.assertEqual(float(fp8_bh(np.array([1e-6], np.float32), "e4m3")[0]), 0.0)

  def test_sfpu_math_bounds(self):
    x = np.linspace(-8.0, 8.0, 2048, dtype=np.float32)
    pos = np.linspace(0.05, 50.0, 2048, dtype=np.float32)
    self.assertLess(float(np.max(np.abs(sfpu_exp(x) - np.exp(x.astype(np.float64))) / np.exp(x.astype(np.float64)))), 1e-6)
    self.assertLess(float(np.max(np.abs(sfpu_exp2(x) - np.exp2(x.astype(np.float64))) / np.exp2(x.astype(np.float64)))), 1e-6)
    self.assertLess(float(np.max(np.abs(sfpu_log2(pos) - np.log2(pos.astype(np.float64))))), 1e-6)
    self.assertLess(float(np.max(np.abs(sfpu_rsqrt(pos) - 1.0 / np.sqrt(pos.astype(np.float64))) * np.sqrt(pos.astype(np.float64)))), 1e-6)
    self.assertLess(float(np.max(np.abs(sfpu_sqrt(pos) - np.sqrt(pos.astype(np.float64))) / np.sqrt(pos.astype(np.float64)))), 1e-6)
    self.assertLess(float(np.max(np.abs(sfpu_recip(pos) - 1.0 / pos.astype(np.float64)) * pos.astype(np.float64))), 1e-6)
    sig_ref = 1.0 / (1.0 + np.exp(-x.astype(np.float64)))
    self.assertLess(float(np.max(np.abs(sfpu_sigmoid(x) - sig_ref) / sig_ref)), 1e-6)
    self.assertLess(float(np.max(np.abs(sfpu_tanh(x) - np.tanh(x.astype(np.float64))))), 1e-6)
    self.assertLess(float(np.max(np.abs(sfpu_tanh_fast(x) - np.tanh(x.astype(np.float64))))), 1.5e-2)

  def test_reciprocal_seed_bins_and_thresholds(self):
    i = np.arange(128, dtype=np.uint32)
    a = (0x3f800000 + (i << 16))[:, None] + np.array([0, 65535], dtype=np.uint32)
    x = a.view(np.float32)
    expected = np.rint(256 / (1 + (i + 0.5) / 128)) / 256
    for sign in (1, -1):
      y = _arecip(sign*x)
      np.testing.assert_array_equal(y, sign*np.broadcast_to(expected[:, None], x.shape))
      self.assertEqual(np.max(np.abs(sign*x.astype(np.float64)*y - 1)), 183/32768)
    edge = np.array([0, 0x007fffff, 0x00800000, 0x3f800000, 0x7e7fffff, 0x7e800000, 0x7f800000, 0x7fc00000], np.uint32)
    exp_edge = np.array([0x7f800000, 0x7f800000, 0x7e7f0000, 0x3f7f0000, 0x00800000, 0, 0, 0], np.uint32)
    for sign in (0, 0x80000000):
      np.testing.assert_array_equal(_arecip((edge | sign).view(np.float32)).view(np.uint32), exp_edge | sign)


class TestGraphAnalyzerAndLeanExport(unittest.TestCase):
  def test_analyze_gemv_bf16_and_bfp4(self):
    s_bf16 = gemv(4, 5, 64)(UOp.param(0, dtypes.float32, 4 * 5 * 64),
                            UOp.param(1, dtypes.uint16, 4 * 5 * 64 * 1024),
                            UOp.param(2, dtypes.uint16, 64 * 16))
    rep = analyze_kernel(s_bf16)
    self.assertEqual(rep.cores, "4")
    # Compare with the compiler. Auto BF16 GEMV uses three phases.
    from tinybh.compiler import lower
    params = tuple(sorted((u for u in s_bf16.toposort() if u.op is Ops.PARAM), key=lambda p:p.arg.slot))
    tree = lower.Lower(s_bf16, params)
    self.assertEqual(rep.fpu_phases, {tree.fidelity(o)[0] for o in lower.ops(tree.root) if o.kind == "mvmul"})
    self.assertEqual(rep.bfp_bits, set())
    self.assertTrue(any(st.kind == "fpuMvmul" for st in rep.steps))
    self.assertTrue(any(st.kind == "unpackToSrc" for st in rep.steps))
    self.assertTrue(any(st.kind == "dstToL1" for st in rep.steps))
    self.assertLess(rep.total_err_float, 2e-3)

    s_bfp4 = gemv(4, 2, 32, bits=4, phases=3)(
      UOp.param(0, dtypes.float32, 4 * 2 * 64),
      UOp.param(1, dtypes.uint8, 4 * 2 * 32 * 576),
      UOp.param(2, dtypes.uint16, 32 * 16),
    )
    rep4 = analyze_kernel(s_bfp4)
    self.assertEqual(rep4.bfp_bits, {4})
    self.assertIn(3, rep4.fpu_phases)
    self.assertTrue(any(h.code == "BFP4_QUANT" for h in rep4.hazards))
    self.assertGreater(rep4.total_err_float, 0.05)

  def test_detects_dst_16bit_and_lofi_hazards(self):
    def bad_kernel(y:UOp, W:UOp, x:UOp) -> UOp:
      lw = put(l1(4, dtype=dtypes.bfloat16), tiles(W, 4, dtype=dtypes.bfloat16))
      lx = put(l1(1, dtype=dtypes.bfloat16, rows=1), tiles(x, 1, rows=1, dtype=dtypes.bfloat16))
      d = dst(4, dtype=dtypes.bfloat16, rows=1, depth=1)
      d = put(d, mvmul(lw, lx[0], d, phases=1))
      return tiles(y, 4, rows=1, dtype=dtypes.bfloat16).store(put(l1(4, dtype=dtypes.bfloat16, rows=1), d))
    s = kernel("bad_lofi_dst16", bad_kernel, 1)(
      UOp.param(0, dtypes.uint16, 64), UOp.param(1, dtypes.uint16, 1024), UOp.param(2, dtypes.uint16, 16)
    )
    rep = analyze_kernel(s)
    codes = {h.code for h in rep.hazards}
    self.assertIn("DST_16BIT", codes)
    self.assertIn("FPU_HIFI1", codes)

  def test_analyze_inkling_kernels_and_export_lean(self):
    from examples.inkling import ROUTE_K, attend, moe_up, route
    # route includes RMS norm (rsqrt + dstReduce) and BF16 pack narrowing
    s_route = route(
      UOp.param(0, dtypes.float32, 2304), UOp.param(1, dtypes.float32, 2304),
      UOp.param(2, dtypes.uint16, 8 * 2 * 2 * 36 * 256), UOp.param(3, dtypes.uint16, 2304),
      UOp.param(4, dtypes.float32, ROUTE_K * 128), n_s=1,
    )
    rep_route = analyze_kernel(s_route)
    self.assertIn("rsqrt", rep_route.sfpu_ops)
    self.assertTrue(any(st.kind == "dstReduce" for st in rep_route.steps))
    self.assertTrue(any(h.code == "PACK_NARROW" for h in rep_route.hazards))

    s_moe = moe_up(
      UOp.param(0, dtypes.uint16, 2304), UOp.param(1, dtypes.uint8, 128 * 2 * 18 * 144 * 576),
      UOp.param(2, dtypes.int32, 16), UOp.param(3, dtypes.float32, 16), UOp.param(4, dtypes.uint16, 8 * 1152),
      bits=4,
    )
    rep_moe = analyze_kernel(s_moe)
    self.assertTrue(rep_moe.has_mcast)
    self.assertEqual(rep_moe.bfp_bits, {4})
    self.assertIn("tanh", rep_moe.sfpu_ops)
    self.assertIn("sigmoid", rep_moe.sfpu_ops)

    s_att = attend(
      UOp.param(0, dtypes.float32, 138 * 64), UOp.param(1, dtypes.float32, 24 * 128),
      UOp.param(2, dtypes.float32, 24 * 16), UOp.param(3, dtypes.uint16, 16 * 4 * 256),
      UOp.param(4, dtypes.float32, 1024), UOp.param(5, dtypes.float32, 16 * 1024 * 128),
      UOp.param(6, dtypes.uint16, 3072), Variable("pos", 0, 1023),
      ctx=1024, full=False,
    )
    rep_att = analyze_kernel(s_att)
    self.assertIn("exp", rep_att.sfpu_ops)
    self.assertIn("sigmoid", rep_att.sfpu_ops)
    self.assertIn("recip", rep_att.sfpu_ops)
    self.assertTrue(any(l.is_symbolic for l in rep_att.loops))

    lean_src = export_kernel_lean(rep_moe)
    self.assertIn("import Blackhole.Precision", lean_src)
    self.assertIn(".bfpUnpack 4", lean_src)
    self.assertIn("theorem precision_within_budget", lean_src)

  def test_covers_all_compiler_natives_and_special_edges(self):
    """Every NATIVE in `tinybh.compiler.NATIVES` is explicitly handled, including split `l1_acc`,
    `L1(F32)->Src(TF32)`, `MOVD2A/B` truncation, `BCAST`, `SEND`, `MIXED_DST_16_32`, and `OPAQUE_RAW`."""
    self.assertEqual(set(HANDLED_NATIVES), set(NATIVES))

    # 1. Split accumulation (FP32 Dst + BF16 l1_acc) in examples/matmul.py
    p = Plan()
    s_mm = matmul(p)(*[UOp.param(i, dtypes.uint16, int(np.prod(sh)) * 256) for i, sh in enumerate(p.shapes.values())])
    rep_mm = analyze_kernel(s_mm)
    self.assertTrue(rep_mm.has_l1_acc)
    self.assertTrue(any(st.kind == "packL1Acc" for st in rep_mm.steps))
    self.assertTrue(any(h.code == "L1_ACC_BF16" for h in rep_mm.hazards))

    # 2. MOVD2A/B truncation, L1(F32)->Src(TF32) unpack truncation, BCAST, MIXED_DST_16_32, SFPU 16b store, SEND, RAW
    def edge_kernel(y:UOp, a:UOp) -> UOp:
      la = put(l1(1, dtype=dtypes.float32), tiles(a, 1))
      c0 = coord(UOp.const(0, dtypes.int), UOp.const(0, dtypes.int))
      ls = put(l1(1, dtype=dtypes.float32), send(la, c0, c0))
      d32 = put(dst(1, at=0, dtype=dtypes.float32, depth=1), ls)
      d32 = put(d32, dst_bcast(d32, Broadcast.ROW, d32))
      # ELWADD reading Dst(F32) (MOVD2A -> 10b TF32) and L1(F32) (UNPACK -> 10b TF32)!
      d32 = put(d32, elwadd(d32, ls, d32))
      # Mixed 16-bit Dst + SFPU store narrowing + opaque RAW
      d16 = dst(1, at=2, dtype=dtypes.bfloat16, depth=1)
      d16 = put(d16, sfpu(lambda: 1.0, like=d16))
      d32 = put(d32, raw_tensix(d32, 1, (tt.NOP(),), d32))
      return tiles(y, 1).store(put(l1(1, dtype=dtypes.float32), d32.after(d16)))
    s_edge = kernel("all_edges", edge_kernel, 1)(UOp.param(0, dtypes.float32, 256), UOp.param(1, dtypes.float32, 256))
    rep_edge = analyze_kernel(s_edge)
    kinds = {st.kind for st in rep_edge.steps}
    codes = {h.code for h in rep_edge.hazards}
    for k in ("send", "dstBcast", "movd2s", "unpackToSrc", "sfpuStore", "rawOpaque"):
      self.assertIn(k, kinds, f"missing step kind {k}")
    for c in ("MOVD2S_TRUNC", "UNPACK_F32_TO_TF32", "MIXED_DST_16_32", "SFPU_DST_16BIT_STORE", "OPAQUE_RAW"):
      self.assertIn(c, codes, f"missing hazard {c}")
    self.assertTrue(rep_edge.has_opaque_raw)


@card
class TestCardMatchesHwArith(unittest.TestCase):
  def test_bf16_lofi_hifi_matches_card_tighter_than_numpy(self):
    """Under LoFi (`phases=1`), naive NumPy FP32 diverges by ~1-3%, whereas `hw_arith.fpu_matvec(..., phases=1)`
    matches Blackhole hardware to FP32 accumulation precision (~1e-5)."""
    rng = np.random.default_rng(123)
    cores, blocks, k = 2, 2, 32
    W_f32 = rng.standard_normal((cores * blocks, k, 4, 16, 16)).astype(np.float32)
    x_f32 = rng.standard_normal((k, 16)).astype(np.float32)
    W_bf16_u16 = (bf16_truncate(W_f32).view(np.uint32) >> 16).astype(np.uint16)
    x_bf16_u16 = (bf16_truncate(x_f32).view(np.uint32) >> 16).astype(np.uint16)
    W_logical = bf16_truncate(W_f32).transpose(0, 2, 4, 1, 3).reshape(cores * blocks * 64, k * 16)
    x_logical = bf16_truncate(x_f32).reshape(k * 16)

    tw = Tensor(W_bf16_u16.reshape(-1)).realize()
    tx = Tensor(x_bf16_u16.reshape(-1)).realize()
    for phases in (1, 2, 3, 4):
      fxn = gemv(cores, blocks, k, act=None, phases=phases)
      got = Tensor.custom_kernel(Tensor.empty(cores * blocks * 64, dtype=dtypes.float32), tw, tx, fxn=fxn)[0].realize().numpy()
      hw_ref = fpu_matvec(W_logical, x_logical, phases=phases, dst_dtype="f32", relu=False)
      np_ref = (W_logical.astype(np.float64) @ x_logical.astype(np.float64)).astype(np.float32)
      # Bit-for-bit 0-ULP match against real Blackhole silicon!
      np.testing.assert_array_equal(got.view(np.uint32), hw_ref.view(np.uint32),
                                    err_msg=f"phases={phases} diverged from exact MatrixUnitArithmetic model")
      if phases == 1:
        err_np = float(np.max(np.abs(got - np_ref)) / np.max(np.abs(np_ref)))
        self.assertGreater(err_np, 1e-2)

  def test_bfp4_matches_card_via_hw_arith(self):
    """Quantized BFP4 weights on card match `hw_arith` (`bfp_decode` + `fpu_matvec`) to ~1e-5."""
    rng = np.random.default_rng(99)
    cores, blocks, k = 2, 2, 32
    # In gemv(bits=4), W tiles are transposed 16n x 16k faces packed as BFP4
    W_faces = rng.standard_normal((cores * blocks, k, 4, 16, 16)).astype(np.float32)
    W_bfp4 = bfp_encode(W_faces, bits=4)  # [cores*blocks, k, 36, 16] uint8
    W_dec = bfp_decode(W_bfp4, bits=4)    # [cores*blocks, k, 4, 16, 16] float32 (exact hw dequant!)
    # gemv(bits=4) does transpose(bfp(w, 4)) -> each face is [16n, 16k] before transpose, so W_logical is [n, k]
    W_logical = W_dec.transpose(0, 2, 3, 1, 4).reshape(cores * blocks * 64, k * 16)
    x_f32 = rng.standard_normal((k, 16)).astype(np.float32)
    x_bf16_u16 = (bf16_truncate(x_f32).view(np.uint32) >> 16).astype(np.uint16)
    x_logical = bf16_truncate(x_f32).reshape(k * 16)

    tw = Tensor(W_bfp4.reshape(-1)).realize()
    tx = Tensor(x_bf16_u16.reshape(-1)).realize()
    fxn = gemv(cores, blocks, k, act=None, bits=4, phases=3)
    got = Tensor.custom_kernel(Tensor.empty(cores * blocks * 64, dtype=dtypes.float32), tw, tx, fxn=fxn)[0].realize().numpy()
    hw_ref = fpu_matvec(W_logical, x_logical, phases=3, dst_dtype="f32", relu=False)
    # Bit-for-bit 0-ULP match on quantized BFP4 weights!
    np.testing.assert_array_equal(got.view(np.uint32), hw_ref.view(np.uint32))


if __name__ == "__main__": unittest.main()
