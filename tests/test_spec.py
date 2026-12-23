"""Tests for `tinybh.spec`: Tensor-UOp frontend, rewrite equivalence, Lean export, and precision audit."""
import unittest
import numpy as np
from tinybh.spec import (EdgeStep, PrecisionContract, UOp, audit_steps, const, equivalent, eval_np, iota, normalize,
                         param, where)

class TestSpecUOp(unittest.TestCase):
  def test_mlp_and_attention_eval_vs_numpy(self):
    rng = np.random.default_rng(42)
    X = param("X", (4, 16))
    Wg = param("Wg", (32, 16))
    Wu = param("Wu", (32, 16))
    Wd = param("Wd", (16, 32))
    G = param("gamma", (16,))

    # RMSNorm -> SwiGLU -> down_proj + residual
    h = X.rmsnorm(G, eps=1e-5)
    mlp = X + ((h @ Wg.T).silu() * (h @ Wu.T)) @ Wd.T

    env = {
      "X": rng.normal(0, 0.5, (4, 16)),
      "Wg": rng.normal(0, 0.2, (32, 16)),
      "Wu": rng.normal(0, 0.2, (32, 16)),
      "Wd": rng.normal(0, 0.2, (16, 32)),
      "gamma": rng.normal(1.0, 0.1, (16,)),
    }
    got = eval_np(mlp, env)

    # Direct FP64 NumPy reference
    hn = env["X"] * (1.0 / np.sqrt(np.mean(env["X"] ** 2, axis=-1, keepdims=True) + 1e-5)) * env["gamma"]
    g = hn @ env["Wg"].T
    u = hn @ env["Wu"].T
    want = env["X"] + ((g / (1.0 + np.exp(-g))) * u) @ env["Wd"].T
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)

  def test_causal_attention_eval_vs_numpy(self):
    rng = np.random.default_rng(7)
    S, D = 8, 16
    Q, K, V = param("Q", (S, D)), param("K", (S, D)), param("V", (S, D))
    r, c = iota(S).reshape(S, 1), iota(S).reshape(1, S)
    scores = where(r < c, -1e30, (Q @ K.T) / (D ** 0.5))
    attn = scores.softmax(-1) @ V

    env = {n: rng.normal(0, 0.5, (S, D)) for n in ("Q", "K", "V")}
    got = eval_np(attn, env)
    sc = env["Q"] @ env["K"].T / np.sqrt(D)
    sc = np.where(np.arange(S)[:, None] < np.arange(S)[None, :], -1e30, sc)
    e = np.exp(sc - sc.max(axis=-1, keepdims=True))
    want = (e / e.sum(axis=-1, keepdims=True)) @ env["V"]
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)

  def test_split_k_matmul_exact_graph_equivalence(self):
    # Spec: flat (M, T*Kb) @ (N, T*Kb).T
    T, M, N, Kb = 6, 16, 32, 16
    X = param("X", (T, M, Kb))
    W = param("W", (T, N, Kb))
    spec = X.permute(1, 0, 2).reshape(M, T * Kb) @ W.permute(1, 0, 2).reshape(N, T * Kb).T

    # Tiled Blackhole-style split-K accumulation with casts + zero init
    acc = const(0.0, (M, N))
    for k in range(T):
      acc = acc + (X[k] @ W[k].T)
    lifted = acc.cast("bf16").contract("gemm", PrecisionContract(accumulate="f32"))

    res = equivalent(spec, lifted)
    self.assertTrue(res.exact)
    self.assertIs(res.a_norm, res.b_norm)

  def test_disjoint_core_shard_union_equivalence(self):
    # Sharding a (64, 16) tensor across 4 cores via zero-padded slices -> exact full tensor
    X = param("X", (64, 16))
    shards = [X[i * 16:(i + 1) * 16].pad(((i * 16, (3 - i) * 16), (0, 0))) for i in range(4)]
    combined = shards[0] + shards[1] + shards[2] + shards[3]
    self.assertTrue(equivalent(X, combined).exact)

  def test_relu_canonicalization_and_lean_export(self):
    X = param("X", (16, 16))
    a = X.relu()
    b = X.maximum(0.0)
    self.assertTrue(equivalent(a, b).exact)
    lean_str = a.to_lean()
    self.assertIn(".where_", lean_str)
    self.assertIn(".param 0 [16, 16] .fp32", lean_str)

  def test_static_edge_precision_audit(self):
    # Clean bf16 gate/up: no warnings
    clean = (
      EdgeStep("loop", trips=12, body=(
        EdgeStep("unpack", src_dtype="bf16", dst_dtype="bf16"),
        EdgeStep("mvmul", src_dtype="bf16", dst_dtype="f32", phases=3),
      )),
      EdgeStep("sfpu", sfpu_op="silu", dst_dtype="f32"),
      EdgeStep("pack", src_dtype="f32", dst_dtype="bf16"),
    )
    rep = audit_steps(clean)
    self.assertEqual(rep.warnings, ())
    self.assertGreater(rep.err_units, 0)

    # Hazard kernel: f32 -> SrcB truncation + bfp4 phases=4 waste + bf16 split l1_acc + tanh_fast
    bad = (
      EdgeStep("unpack", src_dtype="f32", dst_dtype="f32", label="act"),
      EdgeStep("mvmul", src_dtype="bfp4", dst_dtype="f32", phases=4, label="proj"),
      EdgeStep("sfpu", sfpu_op="tanh_fast", dst_dtype="f32"),
      EdgeStep("loop", trips=4, body=(
        EdgeStep("pack", src_dtype="f32", dst_dtype="bf16", l1_acc=True, label="slab_acc"),
      )),
    )
    bad_rep = audit_steps(bad)
    kinds = {w.kind for w in bad_rep.warnings}
    self.assertEqual(kinds, {"tf32_trunc", "redundant_fidelity", "approx_sfpu", "split_l1_acc"})

  def test_real_kernel_lift_and_precision_audit(self):
    from tinybh import bf16, Tile, full, kernel, load, loop, mm, output, silu
    from tinybh.spec import audit_kernel, lift_kernel

    @kernel(cores=1)
    def gate_up(x: Tile[bf16, 4, 1], w: Tile[bf16, 2, 4, 2]):
      g, u = full(Tile[bf16, 2], 0.), full(Tile[bf16, 2], 0.)
      for i in loop(4):
        xi = load(x[i])
        g += mm(xi, load(w[0, i], stages=4), phases=3)
        u += mm(xi, load(w[1, i], stages=4), phases=3)
      y = output(Tile[bf16, 2])
      y[...] = silu(g) * u
      return y

    ir = gate_up.trace()
    # 1. Precision audit flags narrow BF16 Dst accumulation across the 4-trip loop!
    rep = audit_kernel(ir)
    self.assertIn("narrow_acc", {w.kind for w in rep.warnings})

    # 2. Lift real Kernel IR -> Tensor UOp and verify numerically against direct FP64 formula!
    (lifted_y,) = lift_kernel(ir)
    rng = np.random.default_rng(123)
    x_np = rng.normal(0, 0.3, (4, 1, 16, 16))
    w_np = rng.normal(0, 0.3, (2, 4, 2, 16, 16))
    got = eval_np(lifted_y, {"p0": x_np, "p1": w_np})
    g_ref = sum(x_np[i, 0] @ w_np[0, i] for i in range(4))
    u_ref = sum(x_np[i, 0] @ w_np[1, i] for i in range(4))
    want = (g_ref / (1.0 + np.exp(-g_ref))) * u_ref
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)

  def test_lifter_supports_elw_and_fails_closed(self):
    from tinybh import bf16, core, f32, fpu, Tile, full, kernel, load, on, output
    from tinybh.spec import lift_kernel

    @kernel(cores=1)
    def double(x: Tile[bf16, 1]):
      y, a, d = output(Tile[f32, 1]), load(x), full(Tile[f32, 1], 0.)
      d += fpu("add", a, a)
      y[...] = d
      return y

    (lifted,) = lift_kernel(double.trace())
    x_np = np.ones((1, 16, 16)) * 3.0
    np.testing.assert_allclose(eval_np(lifted, {"p0": x_np}), 2.0 * x_np, rtol=1e-12, atol=1e-12)

    @kernel(cores=2)
    def guarded(x: Tile[bf16, 1]):
      y = output(Tile[bf16, 1])
      with on(core.id == 0): y[...] = load(x)
      return y

    with self.assertRaises(NotImplementedError):
      lift_kernel(guarded.trace())

if __name__ == "__main__":
  unittest.main()
