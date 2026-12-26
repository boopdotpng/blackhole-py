"""Offline formal verification tests: Stage 2 IR lifting, precision auditing, `trace`, `check`, and `compare`.

Verifies all 6 v4 examples in milliseconds without hardware, plus multi-kernel composition,
Best-Case Blackhole Precision rules, and soundness/counterexample negative cases.
"""

from __future__ import annotations

import subprocess
import sys
import unittest

import numpy as np

import tinybh as bh
from tinybh import (
  EQUAL,
  PROBED_OK,
  Buffer,
  Row,
  Tensor,
  Tile,
  bf16,
  bfp4,
  check,
  i32,
  cols,
  compare,
  core,
  dram,
  dst,
  exp,
  f16,
  f32,
  fold,
  fpu,
  jit,
  kernel,
  log,
  loop,
  noc,
  pack,
  rows,
  rsqrt,
  sfpu,
  shard,
  sigmoid,
  silu,
  trace,
  unpack,
  where,
)
from examples.activate import activate, sum_exp
from examples.fold_matmul import matmul as fold_matmul
from examples.gdn import dot as gdn_dot, gdn_step_sfpu, normalize as gdn_normalize
from examples.matmul_peak import COLS, KT, RM, RN, ROWS, WORKERS, matmul_peak
from examples.models import gdn as gdn_model
from examples.online_softmax import attention, online_softmax
from examples.two_products import two_products


def _ref_online_softmax(scores, values, init_max):
  m = init_max[0]
  l = m * 0.0
  o = m * 0.0
  for k in range(4):
    s, v = scores[k], values[k]
    peak = m.maximum(s.max(-1, keepdim=True).expand(16, 16))
    scale, p = (m - peak).exp2(), (s - peak).exp2()
    m = peak
    l = l * scale + p.sum(-1, keepdim=True).expand(16, 16)
    o = o * scale + (p * v).sum(-1, keepdim=True).expand(16, 16)
  return Tensor.stack(m, l, o)


def _ref_attention(q, kt, v, init_max):
  qf = q[0].cast(f32)
  scores = Tensor.stack(*[qf @ kt[k].cast(f32) for k in range(4)])
  m = init_max[0]
  l = m * 0.0
  o = m * 0.0
  for k in range(4):
    s = scores[k]
    peak = m.maximum(s.max(-1, keepdim=True).expand(16, 16))
    scale, p = (m - peak).exp2(), (s - peak).exp2()
    m = peak
    l = l * scale + p.sum(-1, keepdim=True).expand(16, 16)
    o = o * scale + (p @ v[k].cast(f32))
  return (o / l).reshape(1, 16, 16)


def _ref_gdn(state, q, k, v, gates):
  v_vec = v.reshape(16, 16, 4, 16).permute(0, 2, 1, 3)[:, :, :, 0].reshape(16, 64)
  ns, out = gdn_model.step(state, q, k, v_vec, gates[:, 0, :3])
  out_tiled = out.reshape(16, 4, 16, 1).expand(16, 4, 16, 16).permute(0, 2, 1, 3).reshape(256, 64)
  return ns, out_tiled


def _gdn_probe_data():
  rng = np.random.default_rng(19)
  v_vec = rng.standard_normal((16, 4, 16, 1)).astype(np.float32)
  v_tiled = np.broadcast_to(v_vec, (16, 4, 16, 16)).transpose(0, 2, 1, 3).reshape(256, 64).copy()
  return (
    rng.standard_normal((16, 64, 64)).astype(np.float32) / 8,
    rng.standard_normal((16, 64)).astype(np.float32),
    rng.standard_normal((16, 64)).astype(np.float32),
    v_tiled,
    rng.standard_normal((16, 1, 16)).astype(np.float32),
  )


def _ref_matmul_peak(pa, pb):
  a_mat = pa.cast(f32).reshape(ROWS, RM, KT, 16, 4, 16).permute(0, 1, 4, 3, 2, 5).reshape(ROWS, RM, 64, KT * 16)
  return (
    a_mat.reshape(1, ROWS, RM, 1, 64, KT * 16) @ pb.cast(f32).reshape(COLS, 1, 1, RN, KT * 16, 64)
  ).reshape(COLS * ROWS, RM, RN, 64, 64)[:WORKERS]


class TestExamplesVerify(unittest.TestCase):
  def test_activate_uneven_shard_equal(self):
    res = check(activate, lambda x, b: (x.cast(f32) + b).silu(), n=11)
    self.assertEqual(res.verdict, EQUAL)
    # Output pack f32->bf16 is severity="info", not a warning
    self.assertTrue(all(n.severity == "info" for n in res.precision))

  def test_sum_exp_padded_mask_equal(self):
    res = check(
      sum_exp,
      lambda x: x.cast(f32).exp().sum().reshape(1, 1, 1).expand(1, 1, 16),
      Buffer((1, 4), bf16, face=1, valid=(1, 60)),
    )
    self.assertEqual(res.verdict, EQUAL)

  def test_fold_matmul_o1_symbolic_equal(self):
    res = check(fold_matmul, lambda a, w: a.cast(f32) @ w.cast(f32), k=64)
    self.assertEqual(res.verdict, EQUAL)

  def test_two_products_equal(self):
    res = check(
      two_products,
      lambda x, w: Tensor.stack(x.cast(f32).reshape(128) @ w[0].cast(f32), x.cast(f32).reshape(128) @ w[1].cast(f32)),
    )
    self.assertEqual(res.verdict, EQUAL)

  def test_online_softmax_probed_ok(self):
    res = check(online_softmax, _ref_online_softmax, n=4, probe=True)
    self.assertEqual(res.verdict, PROBED_OK)

  def test_attention_flags_tf32_by_default_and_passes_when_budgeted(self):
    with self.assertRaisesRegex(ValueError, r"(?s)PRECISION.*tf32_trunc"):
      check(attention, _ref_attention, n=4, probe=True)
    res = check(attention, _ref_attention, n=4, tf32=True, probe=True)
    self.assertEqual(res.verdict, PROBED_OK)
    self.assertTrue(any(n.kind == "tf32_trunc" for n in res.precision))

  def test_gdn_step_sfpu_against_model_spec(self):
    res = check(gdn_step_sfpu, _ref_gdn, probe=True, data=_gdn_probe_data())
    self.assertEqual(res.verdict, PROBED_OK)
    self.assertEqual(res.precision, ())

  def test_matmul_peak_138_cores_equal(self):
    a_f16, b_f16 = Buffer((ROWS, RM, KT, 4), f16), Buffer((COLS, RN, KT, 4), f16)
    # Intermediate BF16 Pack_L1_Acc narrowing is caught by default
    with self.assertRaisesRegex(ValueError, r"(?s)PRECISION.*narrow_pack"):
      check(matmul_peak, _ref_matmul_peak, a_f16, b_f16, fidelity=4)
    # Budgeted intermediate narrowing -> exact symbolic EQUAL across 138 cores & K=4096 split into 22*8 + 80!
    res = check(matmul_peak, _ref_matmul_peak, a_f16, b_f16, fidelity=4, narrow=True)
    self.assertEqual(res.verdict, EQUAL)
    # BFP4 LoFi (fidelity=1) IS best-case for BFP4 — no fidelity warning!
    a_bfp4, b_bfp4 = Buffer((ROWS, RM, KT, 4), bfp4), Buffer((COLS, RN, KT, 4), bfp4)
    res_bfp4 = check(matmul_peak, _ref_matmul_peak, a_bfp4, b_bfp4, fidelity=1, narrow=True)
    self.assertEqual(res_bfp4.verdict, EQUAL)
    self.assertFalse(any(n.kind == "fidelity" for n in res_bfp4.precision))


class TestCompositionAndCompare(unittest.TestCase):
  def test_two_kernel_composition_and_jit_vs_fused(self):
    @kernel(cores=1)
    def mm_only(x: Tile[bf16, 2, 4], w: Tile[bf16, 4, 2]):
      def step(k, acc):
        return fpu.mvmul(acc, unpack.b(noc.read(x[:, k])), unpack.a(noc.read(w[k, :])))
      return noc.write(pack(fold(4, dst.zeros((2, 2)), step)))

    @kernel(cores=1)
    def relu_only(y: Tile[f32, 2, 2]):
      return noc.write(pack(unpack.dst(noc.read(y)), relu=True))

    @kernel(cores=1)
    def mm_relu_fused(x: Tile[bf16, 2, 4], w: Tile[bf16, 4, 2]):
      def step(k, acc):
        return fpu.mvmul(acc, unpack.b(noc.read(x[:, k])), unpack.a(noc.read(w[k, :])))
      return noc.write(pack(fold(4, dst.zeros((2, 2)), step), relu=True))

    @jit
    def two_stage(x, w):
      return relu_only(mm_only(x, w))

    x_buf, w_buf = Buffer((2, 4), bf16), Buffer((4, 2), bf16)
    res_split = check(two_stage, lambda x, w: (x.cast(f32) @ w.cast(f32)).relu(), x_buf, w_buf)
    self.assertEqual(res_split.verdict, EQUAL)
    self.assertEqual(len(res_split.trace.kernels), 2)

    cmp_res = compare(two_stage, mm_relu_fused, x_buf, w_buf)
    self.assertEqual(cmp_res.verdict, EQUAL)
    self.assertEqual(cmp_res.static_delta["kernels"], (2, 1))

  def test_compare_reports_precision_diff(self):
    @kernel(cores=1)
    def mm_hifi3(x: Tile[bf16, 1, 2], w: Tile[bf16, 2, 1]):
      def step(k, acc):
        return fpu.mvmul(acc, unpack.b(noc.read(x[:, k])), unpack.a(noc.read(w[k, :])), fidelity=3)
      return noc.write(pack(fold(2, dst.zeros((1, 1)), step)))

    @kernel(cores=1)
    def mm_hifi2(x: Tile[bf16, 1, 2], w: Tile[bf16, 2, 1]):
      def step(k, acc):
        return fpu.mvmul(acc, unpack.b(noc.read(x[:, k])), unpack.a(noc.read(w[k, :])), fidelity=2)
      return noc.write(pack(fold(2, dst.zeros((1, 1)), step)))

    cmp_res = compare(mm_hifi3, mm_hifi2)
    self.assertEqual(cmp_res.verdict, EQUAL)
    only_a, only_b = cmp_res.precision_diff
    self.assertEqual(only_a, ())
    self.assertEqual(len(only_b), 1)
    self.assertEqual(only_b[0].kind, "fidelity")
    self.assertEqual((only_b[0].fidelity, only_b[0].best_fidelity), (2, 3))

  def test_l1_terminal_return_lifts_equal(self):
    @kernel(cores=1)
    def add_l1(x: Tile[f32, 2], y: Tile[f32, 2]):
      return pack(unpack.dst(noc.read(x)) + unpack.dst(noc.read(y)))

    res = check(add_l1, lambda x, y: x + y)
    self.assertEqual(res.verdict, EQUAL)


class TestPrecisionAudit(unittest.TestCase):
  def test_approx_sfpu_rejected_by_default(self):
    @kernel(cores=1)
    def fast_act(x: Tile[f32, 2]):
      return noc.write(pack(sfpu.silu_fast(unpack.dst(noc.read(x)))))

    with self.assertRaisesRegex(ValueError, r"(?s)PRECISION.*approx"):
      check(fast_act, lambda x: x.silu())
    res = check(fast_act, lambda x: x.silu(), approx=True)
    self.assertEqual(res.verdict, EQUAL)

  def test_low_fidelity_budget(self):
    @kernel(cores=1)
    def mm_lo(x: Tile[bf16, 1, 2], w: Tile[bf16, 2, 1]):
      def step(k, acc):
        return fpu.mvmul(acc, unpack.b(noc.read(x[:, k])), unpack.a(noc.read(w[k, :])), fidelity=2)
      return noc.write(pack(fold(2, dst.zeros((1, 1)), step)))

    ref = lambda x, w: x.cast(f32) @ w.cast(f32)
    with self.assertRaisesRegex(ValueError, r"(?s)PRECISION.*fidelity"):
      check(mm_lo, ref)
    with self.assertRaisesRegex(ValueError, r"(?s)PRECISION.*fidelity"):
      check(mm_lo, ref, fidelity=3)
    res = check(mm_lo, ref, fidelity=2)
    self.assertEqual(res.verdict, EQUAL)


class TestSoundness(unittest.TestCase):
  def test_wrong_index_detected(self):
    @kernel(cores=4)
    def buggy_activate(x: Tile[bf16, "n"], bias: Tile[f32]):  # noqa: F821
      out = dram.alloc(x)
      b = unpack.dst(noc.read(bias))
      for i in shard(x.tiles[0]):
        v = unpack.dst(noc.read(x[0]))  # bug: always reads tile 0!
        out[i] = pack(silu(v + b), dtype=bf16)
      return out

    with self.assertRaisesRegex(ValueError, "UNKNOWN"):
      check(buggy_activate, lambda x, b: (x.cast(f32) + b).silu(), n=11)
    with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
      check(buggy_activate, lambda x, b: (x.cast(f32) + b).silu(), n=11, probe=True)

  def test_unknown_never_passes_without_probe(self):
    # softplus form differs structurally from tinygrad's logaddexp softplus -> MUST raise UNKNOWN unless probe=True
    with self.assertRaisesRegex(ValueError, "UNKNOWN"):
      check(gdn_step_sfpu, _ref_gdn)

  def test_corrupted_gdn_state_detected(self):
    @kernel(cores=16)
    def buggy_gdn(state: Tile[f32, 16, 4, 4], q: Row[f32, 16, 4], k: Row[f32, 16, 4],
                  v: Tile[f32, 16, 4], gates: Row[f32, 16]):
      h = core.id
      next_state, out = dram.alloc(state), dram.alloc(v)
      q, k = gdn_normalize(q[h]), gdn_normalize(k[h])
      gate = unpack.dst(noc.read(gates[h]))
      z, a, b = (gate.elem[i] for i in range(3))
      decay = exp(-exp(a) * where(z > 20., z, log(1. + exp(z)))).bcast(rows)
      beta = sigmoid(b).bcast(rows)
      for j in loop(4):
        old = unpack.dst(noc.read(state[h, j])) * decay
        kd = unpack.dst(k)
        pred = gdn_dot(old, kd)
        delta = beta * (unpack.dst(noc.read(v[h, j])) - pred)
        new = old + delta * kd
        next_state[h, j] = pack(old)  # bug: drops delta update in next_state while out still uses `new`!
        out[h, j] = pack(gdn_dot(new, unpack.dst(q)))
      return next_state, out

    with self.assertRaisesRegex(ValueError, "DIFFERENT at output 0.*COUNTEREXAMPLE"):
      check(buggy_gdn, _ref_gdn, probe=True, data=_gdn_probe_data())

  def test_shape_mismatch_is_different(self):
    with self.assertRaisesRegex(ValueError, "DIFFERENT: expected output shapes"):
      check(activate, lambda x, b: (x.cast(f32) + b).silu()[:5], n=11)

  def test_redteam_bad_l1_acc_predicate_blocked(self):
    # Bug: s > 1 instead of s > 0 causes step 1 to overwrite step 0 -> must NOT prove EQUAL to sum(0..3)
    @kernel(cores=1)
    def bad_l1_acc(x: Tile[bf16, 4]):
      out = fold(4, pack(dst.zeros(())), lambda s, prev: pack(unpack.dst(noc.read(x[s])), add=(prev, s > 1)))
      return noc.write(out)

    with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
      check(bad_l1_acc, lambda x: x.cast(f32).sum(0).reshape(1, 16, 16), probe=True)
    res_true = check(bad_l1_acc, lambda x: x.cast(f32)[1:].sum(0).reshape(1, 16, 16), probe=True)
    self.assertEqual(res_true.verdict, PROBED_OK)

  def test_redteam_guarded_writes_honored(self):
    @kernel(cores=4)
    def guarded(x: Tile[f32, 4]):
      out = dram.alloc(x)
      with bh.on(core.id < 2):
        out[core.id] = pack(unpack.dst(noc.read(x[core.id])))
      with bh.on(core.id >= 2):
        out[core.id] = pack(unpack.dst(noc.read(x[core.id])) * 2.0)
      return out

    with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
      check(guarded, lambda x: x, probe=True)
    with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
      check(guarded, lambda x: x * 2.0, probe=True)
    res_true = check(guarded, lambda x: Tensor.cat(x[:2], x[2:] * 2.0, dim=0), probe=True)
    self.assertEqual(res_true.verdict, PROBED_OK)

  def test_redteam_coupled_swap_fold_blocked(self):
    @kernel(cores=1)
    def swap_fold(x: Tile[f32, 4]):
      def step(k, a, b):
        v = unpack.dst(noc.read(x[k]))
        return b + v, a + v * 2.0
      a, _ = fold(4, (dst.zeros(()), dst.zeros(())), step)
      return noc.write(pack(a))

    with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
      check(swap_fold, lambda x: x.sum(0).reshape(1, 16, 16), probe=True)
    res_true = check(swap_fold, lambda x: (x[0] * 2.0 + x[1] + x[2] * 2.0 + x[3]).reshape(1, 16, 16))
    self.assertEqual(res_true.verdict, EQUAL)

  def test_redteam_threshold_bug_caught_by_prober(self):
    @kernel(cores=1)
    def bad_softplus(z: Tile[f32]):
      v = unpack.dst(noc.read(z))
      return noc.write(pack(where(v > 20.0, -999.0, log(1.0 + exp(v)))))

    with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
      check(bad_softplus, lambda z: z.softplus(), probe=True)

  def test_redteam_lane_rows4_is_64_lanes(self):
    from tinybh.compiler import lregs as lr

    @kernel(cores=1)
    def add_lane(x):
      return noc.write(pack(sfpu.map(lambda a: a + lr.lane().cast(f32), unpack.dst(noc.read(x)))))

    b4 = Buffer((1,), f32, face=4)
    with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
      check(add_lane, lambda x: x + Tensor.arange(16).cast(f32).reshape(1, 1, 16).expand(1, 4, 16), b4, probe=True)
    res_true = check(add_lane, lambda x: x + Tensor.arange(64).cast(f32).reshape(1, 4, 16), b4)
    self.assertEqual(res_true.verdict, EQUAL)

  def test_redteam_overwrite_fold_uses_last_iter(self):
    @kernel(cores=1)
    def overwrite_fold(x: Tile[f32, 4]):
      return noc.write(pack(fold(4, dst.zeros(()), lambda k, acc: unpack.dst(noc.read(x[k])))))

    with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
      check(overwrite_fold, lambda x: x[0:1], probe=True)
    res_true = check(overwrite_fold, lambda x: x[3:4])
    self.assertEqual(res_true.verdict, EQUAL)

  def test_runtime_stays_stdlib_only(self):
    proc = subprocess.run(
      [
        sys.executable,
        "-S",
        "-c",
        "import sys; sys.path.insert(0, '.'); import tinybh.runtime; "
        "assert 'tinygrad' not in sys.modules and 'numpy' not in sys.modules",
      ],
      capture_output=True,
      text=True,
      check=False,
    )
    self.assertEqual(proc.returncode, 0, proc.stderr)


class TestCollectivesVerify(unittest.TestCase):
  def test_bcast_live_equal(self):
    from tinybh import all_cores, core, dram, kernel, noc, pack, unpack

    @kernel(cores=16)
    def k_bcast(X: Tile[f32, "N", "M"]):
      Y = dram.alloc(X)
      x = noc.read(X[core.id])
      b = noc.broadcast(x, group=all_cores(root=(0, 0)))
      noc.write(pack(unpack.dst(x) + unpack.dst(b)), to=Y[core.id])
      return Y

    def ref(X: Tensor):
      x = X.reshape(16, 16, 16)
      return (x + x[:1]).reshape(256, 16)

    res = check(k_bcast, ref, Buffer((16, 1), f32))
    self.assertEqual(res.verdict, EQUAL)

  def test_send_partner_swap(self):
    from tinybh import core, dram, kernel, noc, pack, unpack

    @kernel(cores=20)
    def k_swap(X: Tile[f32, "N", "M"]):
      Y = dram.alloc(X)
      x = noc.read(X[core.id])
      p = noc.send(x, peer=((core.x + 1) % 2, core.y))
      noc.write(pack(unpack.dst(x) - unpack.dst(p)), to=Y[core.id])
      return Y

    def ref(X: Tensor):
      x2 = X.reshape(2, 10, 16, 16)
      return (x2 - Tensor.cat(x2[1:2], x2[0:1], dim=0)).reshape(320, 16)

    res = check(k_swap, ref, Buffer((20, 1), f32), probe=True)
    self.assertEqual(res.verdict, PROBED_OK)

  def test_gather_ksplit_80_cores_equal(self):
    from tinybh import core, dram, dst, fold, fpu, kernel, noc, on, pack, unpack

    @kernel(cores=80)
    def k_ksplit(X: Tile[bf16, "M", "K"], W: Tile[bf16, "K", "N"]):
      Y = dram.alloc((1, 10), f32)
      a, b = noc.read(X[0, core.x]), noc.read(W[core.x, core.y])
      part = pack(fpu.mvmul(dst.zeros((), f32), unpack.b(a), unpack.a(b)))
      g = noc.gather(part, root=(0, core.y), at=core.x, count=8)
      with on(core.x == 0):
        tot = fold(8, dst.zeros((), f32), lambda k, acc: acc + unpack.dst(g[k]))
        noc.write(pack(tot), to=Y[0, core.y])
      return Y

    res = check(k_ksplit, lambda X, W: X.float() @ W.float(), Buffer((1, 8), bf16), Buffer((8, 10), bf16))
    self.assertEqual(res.verdict, EQUAL)

  def test_looped_send_gather_broadcast(self):
    from tinybh import all_cores, core, dram, dst, fold, kernel, loop, noc, pack, unpack

    @kernel(cores=10)
    def k_loop(X: Tile[f32, "T", "C"]):
      Y = dram.alloc(X)
      for t in loop(4):
        x = noc.read(X[t, core.id])
        p = noc.send(x, peer=(0, (core.y + 1) % 10), from_peer=(0, (core.y + 9) % 10))
        g = noc.gather(p, root=(0, 0), at=core.y, count=10)
        tot = pack(fold(10, dst.zeros((), f32), lambda k, acc: acc + unpack.dst(g[k])))
        b = noc.broadcast(tot, group=all_cores(root=(0, 0)))
        noc.write(pack(unpack.dst(p) + unpack.dst(b)), to=Y[t, core.id])
      return Y

    def ref(X: Tensor):
      x = X.reshape(4, 16, 10, 16).permute(0, 2, 1, 3)
      p = Tensor.cat(x[:, 9:10], x[:, :9], dim=1)
      return (p + p.sum(axis=1, keepdim=True)).permute(0, 2, 1, 3).reshape(64, 160)

    res = check(k_loop, ref, Buffer((4, 10), f32), probe=True)
    self.assertEqual(res.verdict, PROBED_OK)

  def test_gather_wrong_slot_counterexample(self):
    from tinybh import core, dram, kernel, noc, on

    @kernel(cores=10)
    def k_bad(X: Tile[f32, "C", "M"]):
      Y = dram.alloc((1, 1), f32)
      g = noc.gather(noc.read(X[core.id, 0]), root=(0, 0), at=9 - core.id, count=10)
      with on(core.id == 0):
        noc.write(g[0], to=Y[0, 0])
      return Y

    with self.assertRaisesRegex(ValueError, "DIFFERENT"):
      check(k_bad, lambda X: X[:16, :16], Buffer((10, 1), f32), probe=True)

  def test_collectives_static_validation(self):
    from tinybh import core, dram, kernel, noc

    @kernel(cores=10)
    def k_bad_send(X: Tile[f32, "C", "M"]):
      Y = dram.alloc(X)
      # Asymmetric peer without from_peer must be rejected at trace time.
      p = noc.send(noc.read(X[core.id, 0]), peer=(0, (core.y + 1) % 10))
      noc.write(p, to=Y[core.id, 0])
      return Y

    with self.assertRaisesRegex(ValueError, "from_peer"):
      k_bad_send.lower(Buffer((10, 1), f32), to="trace")

    @kernel(cores=10)
    def k_bad_gather_dup(X: Tile[f32, "C", "M"]):
      Y = dram.alloc((1, 1), f32)
      g = noc.gather(noc.read(X[core.id, 0]), root=(0, 0), at=core.id % 5, count=10)
      noc.write(g[0], to=Y[0, 0])
      return Y

    with self.assertRaisesRegex(ValueError, "duplicate gather slot"):
      k_bad_gather_dup.lower(Buffer((10, 1), f32), to="trace")

  def test_i32_pack_unpack_and_scalar(self):
    from tinybh import Row, dram, i32, kernel, noc, pack, scalar, sfpu, unpack

    @kernel(cores=1)
    def k_i32_add(x: Row[i32]):
      out = dram.alloc((1,), i32, face=1)
      out[0] = pack(sfpu.map(lambda a: a + 7, unpack.dst(noc.read(x))), dtype=i32)
      return out

    @kernel(cores=1)
    def k_f32_to_i32_lookup(x: Row[f32], table: Row[f32, 8]):
      out = dram.alloc((1,), f32, face=1)
      idx = scalar(pack(unpack.dst(noc.read(x)), dtype=i32), 0, clamp=(0, 7))
      out[0] = noc.read(table[idx])
      return out

    self.assertEqual(check(k_i32_add, lambda x: x + 7).verdict, EQUAL)
    k_i32_add.lower(to="emit")
    self.assertEqual(
      check(k_f32_to_i32_lookup, lambda x, tab: tab[x[0, 0, 0].cast(i32).clip(0, 7)].unsqueeze(0), probe=True).verdict,
      PROBED_OK,
    )
    k_f32_to_i32_lookup.lower(to="emit")


if __name__ == "__main__":
  unittest.main()
