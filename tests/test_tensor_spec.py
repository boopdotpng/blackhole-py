"""General tinygrad-style Tensor spec verification against Blackhole UOps.

Tests:
  1. High-level Tensor ops under SPEC=3 (reductions, matmul, activations, rmsnorm, softmax, cat, take, arange, topk, require).
  2. Exporting arbitrary non-GEMV Tensor graphs (2D matmul, RMSNorm, Softmax, MoE router + topk + take, pad/shrink, cat)
     to Lean `Blackhole.Spec.Expr` and checking their shapes/contracts/denotations directly in Lean.
  3. End-to-end Lean refinement of Blackhole fused & split kernels directly against plain `Tensor` specs
     (no bespoke `GemvSpec`), including commuted/idempotent forms, multicast, and rejection of broken kernels.
"""
import subprocess, unittest
from examples.gemv import gemv
from examples.verify_gemv import candidate, model
from tinybh import Tensor, dtypes
from tinybh.compiler import mcast
from tinybh.compiler.lower import compile_kernel
from tinybh.ir.ops import Ops, UOp
from tinybh.verify.export_lean import DEFAULT_LEAN_DIR, find_lake
from tinybh.verify.spec import SpecMismatch, UnsupportedSpec, export_tensor_expr, export_tensor_verification, verify_tensor_spec

def _check_lean(src:str):
  lake = find_lake()
  subprocess.run([lake, "build", "Blackhole"], cwd=DEFAULT_LEAN_DIR, check=True, stdout=subprocess.DEVNULL)
  res = subprocess.run([lake, "env", "lean", "--stdin"], cwd=DEFAULT_LEAN_DIR, input=src, text=True, capture_output=True)
  if res.returncode: raise AssertionError(res.stdout + res.stderr)

class TestGeneralTensorOps(unittest.TestCase):
  def test_gemv_input_binding_and_casts(self):
    w = Tensor.empty(256, 128, dtype=dtypes.bfloat16)
    x = Tensor.empty(128, dtype=dtypes.bfloat16)
    sink = candidate(2, 2, 4)
    with self.assertRaisesRegex(UnsupportedSpec, "cast"):
      export_tensor_verification((w @ x).relu().bool(), sink, inputs=(w, x))
    other = Tensor(UOp.param(1, dtypes.bfloat16, 128))
    with self.assertRaisesRegex(UnsupportedSpec, "unbound"):
      export_tensor_verification((w @ other).relu(), sink, inputs=(w, x))

  def test_high_level_ops_build_valid_graphs(self):
    W = Tensor.empty(64, 32, dtype=dtypes.bfloat16)
    x = Tensor.empty(32, dtype=dtypes.bfloat16)
    y = (W @ x).require("proj", accumulate=dtypes.float32, full_product=True).relu()
    self.assertEqual(y.shape, (64,))

    A, B = Tensor.empty(16, 32, dtype=dtypes.bfloat16), Tensor.empty(32, 24, dtype=dtypes.bfloat16)
    self.assertEqual((A @ B).shape, (16, 24))
    self.assertEqual((A @ B).softmax(-1).shape, (16, 24))
    self.assertEqual((A @ B).log_softmax(-1).shape, (16, 24))

    g = Tensor.empty(32, dtype=dtypes.float32)
    self.assertEqual(x.float().rmsnorm(g).shape, (32,))
    self.assertEqual(x.float().layernorm().shape, (32,))
    self.assertEqual(x.float().silu().shape, (32,))
    self.assertEqual(x.float().gelu().shape, (32,))

    router = Tensor.empty(16, 32, dtype=dtypes.bfloat16)
    scores = (router @ x).sigmoid()
    vals, ids = scores.topk(4, ties="lowest_index")
    experts = Tensor.empty(16, 48, 32, dtype=dtypes.bfloat16)
    self.assertEqual(vals.shape, (4,))
    self.assertEqual(ids.shape, (4,))
    self.assertEqual(experts.take(ids, axis=0).shape, (4, 48, 32))

    self.assertEqual(Tensor.arange(16).shape, (16,))
    self.assertEqual(Tensor.arange(2, 10, 2).shape, (4,))
    c = Tensor.empty(4, 8, dtype=dtypes.float32).cat(Tensor.empty(6, 8, dtype=dtypes.float32), dim=0)
    self.assertEqual(c.shape, (10, 8))

class TestLeanTensorSpec(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    try: find_lake()
    except FileNotFoundError: raise unittest.SkipTest("requires Lean 4 and lake")

  def test_export_arbitrary_ml_graphs_to_lean(self):
    """Export 2D matmul, RMSNorm, Softmax, MoE routing+take, and contracts to Lean and check shapes/contracts."""
    A, B = Tensor.empty(8, 16, dtype=dtypes.bfloat16), Tensor.empty(16, 12, dtype=dtypes.bfloat16)
    mm_lean = export_tensor_expr(A @ B, inputs=(A, B))

    x = Tensor.empty(32, dtype=dtypes.float32)
    g = Tensor.empty(32, dtype=dtypes.float32)
    rms_lean = export_tensor_expr(x.rmsnorm(g).require("norm", accumulate=dtypes.float32, max_abs_err=(1, 10000)), inputs=(x, g))

    logits = Tensor.empty(16, dtype=dtypes.float32)
    sm_lean = export_tensor_expr(logits.softmax(-1).require("probs", max_abs_err=(1, 100000)), inputs=(logits,))

    router = Tensor.empty(16, 32, dtype=dtypes.bfloat16)
    experts = Tensor.empty(16, 8, 32, dtype=dtypes.bfloat16)
    _, ids = (router @ x.bfloat16()).sigmoid().topk(4, ties="lowest_index")
    picked_lean = export_tensor_expr(experts.take(ids, axis=0), inputs=(router, x, experts))

    src = f"""import Blackhole.Spec.Tensor
open Blackhole.Spec

def mmSpec : Expr := {mm_lean}
def rmsSpec : Expr := {rms_lean}
def smSpec : Expr := {sm_lean}
def moePickSpec : Expr := {picked_lean}

theorem shapes_ok :
    mmSpec.shape = [8, 12] ∧
    rmsSpec.shape = [32] ∧
    smSpec.shape = [16] ∧
    moePickSpec.shape = [4, 8, 32] := by decide

theorem contracts_preserved :
    rmsSpec.contracts.length = 1 ∧
    smSpec.contracts.length = 1 := by decide

-- Concrete symbolic check: exported 2D matmul agrees with flat dot product at (3, 5)
theorem mm_eval_point (env : Nat → Nat → Int) :
    mmSpec.evalInt env [3, 5] =
      Blackhole.Semantics.sumInt 16 (fun k => env 0 (3 * 16 + k) * env 1 (k * 12 + 5)) := by
  dsimp only [mmSpec, Expr.evalInt, Expr.eval, Expr.shape, broadcastShape, broadcastIdx,
              invPermuteIdx, findPos, flattenIdx, unflattenIdx, shapeProd, reduceAxes, intOps]
  rfl
"""
    _check_lean(src)

  def test_verify_fused_and_split_from_plain_tensor_specs(self):
    """Different Python Tensor expressions for the same math all verify against both fused & split Blackhole kernels."""
    W = Tensor.empty(256, 128, dtype=dtypes.bfloat16)
    x = Tensor.empty(128, dtype=dtypes.bfloat16)
    w_flat = Tensor.empty(256*128, dtype=dtypes.uint16)
    x_flat = Tensor.empty(128, dtype=dtypes.uint16)

    equivalent_specs = [
      (W @ x).require("proj", accumulate=dtypes.float32, full_product=True).relu(),
      (x * W).sum(-1).maximum(0).require("proj", full_product=True),
      (W @ x).relu().relu().require("proj", full_product=True),
      (W * x.reshape(1, 128)).sum(1).relu().require("proj", full_product=True),
    ]
    for sp in equivalent_specs:
      for fused in (True, False):
        verify_tensor_spec(sp, model(w_flat, x_flat, fused), inputs=(W, x), impl_inputs=(w_flat, x_flat))

  def test_verify_direct_sink_schedules_and_multicast(self):
    W = Tensor.empty(256, 128, dtype=dtypes.bfloat16)
    x = Tensor.empty(128, dtype=dtypes.bfloat16)
    spec_relu = (W @ x).require("proj", full_product=True).relu()
    spec_linear = (W @ x).require("proj", full_product=True)

    for args in ((2, 2, 4), (4, 1, 2), (1, 4, 8)):
      verify_tensor_spec(spec_relu, candidate(*args), inputs=(W, x))

    group = mcast(0, 0, 1, 2, 0, 0, 1)
    y_p, w_p, x_p = UOp.param(0, dtypes.float32, 256), UOp.param(1, dtypes.uint16, 256*128), UOp.param(2, dtypes.uint16, 128)
    sink_mcast = gemv(2, 2, 8, chunk=4, phases=4, act=None, x_group=group)(y_p, w_p, x_p)
    verify_tensor_spec(spec_linear, sink_mcast, inputs=(W, x))

  def test_precision_contract_enforced_by_lean(self):
    W = Tensor.empty(256, 128, dtype=dtypes.bfloat16)
    x = Tensor.empty(128, dtype=dtypes.bfloat16)
    y_p, w_p, x_p = UOp.param(0, dtypes.float32, 256), UOp.param(1, dtypes.uint16, 256*128), UOp.param(2, dtypes.uint16, 128)
    sink_hifi3 = gemv(2, 2, 8, chunk=4, phases=3)(y_p, w_p, x_p)

    # Without full_product contract, HiFi3 (3 phases) passes.
    verify_tensor_spec((W @ x).relu(), sink_hifi3, inputs=(W, x))
    # With full_product=True contract on the intermediate (even before relu!), Lean rejects HiFi3.
    with self.assertRaises(SpecMismatch):
      verify_tensor_spec((W @ x).require("proj", full_product=True).relu(), sink_hifi3, inputs=(W, x))

  def test_rejects_unproved_contracts_and_nonzero_floor(self):
    w = Tensor.empty(256, 128, dtype=dtypes.bfloat16)
    x = Tensor.empty(128, dtype=dtypes.bfloat16)
    y, sink = w @ x, candidate(2, 2, 4)
    for policy in (dict(storage=dtypes.int32), dict(accumulate=dtypes.float16),
                   dict(max_abs_err=(0, 1)), dict(max_rel_err=(0, 1))):
      with self.subTest(policy=policy), self.assertRaises(SpecMismatch):
        verify_tensor_spec(y.require("proj", **policy).relu(), sink, inputs=(w, x))
    with self.assertRaises(SpecMismatch):
      verify_tensor_spec(y.maximum(1e-12), sink, inputs=(w, x))

  def test_rejects_broken_kernels_and_wrong_shapes(self):
    W = Tensor.empty(256, 128, dtype=dtypes.bfloat16)
    x = Tensor.empty(128, dtype=dtypes.bfloat16)
    spec = (W @ x).require("proj", full_product=True).relu()

    # Dropped packer column 15
    with self.assertRaises(SpecMismatch):
      verify_tensor_spec(spec, candidate(2, 2, 4, cols=15), inputs=(W, x))

    # Wrong spec shape (128 rows vs 256-row kernel)
    W_small = Tensor.empty(128, 128, dtype=dtypes.bfloat16)
    with self.assertRaises(SpecMismatch):
      verify_tensor_spec((W_small @ x).relu(), candidate(2, 2, 4), inputs=(W_small, x))

    # Wrong activation (spec asks for linear, kernel applies ReLU)
    with self.assertRaises(SpecMismatch):
      verify_tensor_spec((W @ x).require("proj", full_product=True), candidate(2, 2, 4), inputs=(W, x))

    # Mutated weight index in a compilable kernel
    sink = candidate(2, 2, 4)
    idx, = (u for u in sink.toposort() if u.op is Ops.INDEX and u.shape == (4, 16, 16))
    src = list(idx.src)
    src[-1] = src[-1].const_like(0)
    bad = sink.substitute({idx: idx.replace(src=tuple(src))})
    compile_kernel(bad)
    with self.assertRaises(SpecMismatch):
      verify_tensor_spec(spec, bad, inputs=(W, x))

if __name__ == "__main__":
  unittest.main()
