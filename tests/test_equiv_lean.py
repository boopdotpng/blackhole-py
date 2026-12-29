"""Phase 3b end-to-end Lean 4 functional equivalence tests (ZERO trust in lift.py / egraph.py / tg.py rewrites)."""
from __future__ import annotations

import pytest
import tinybh as bh
from tinybh import dtypes
from tinybh.verify.lean_equiv import build_equiv_lean_source, check_equiv_lean, run_lean_proof


class TestLeanEquiv:
  def test_sharded_elementwise_add_one(self):
    @bh.kernel(cores=4)
    def add_one(g, x):
      out = g.dram(x)
      for i in g.shard(4):
        out[i] = (x[i].read() + 1.0).pack(dtypes.bf16)
      return out

    x = bh.Buffer((4, 16, 16), dtypes.bf16)
    assert check_equiv_lean(add_one, lambda t: t + 1.0, x) is True

  def test_non_divisible_shard_5_tiles_on_4_cores(self):
    @bh.kernel(cores=4)
    def scale_add(g, x):
      out = g.dram(x)
      for i in g.shard(5):
        out[i] = (x[i].read() * 2.0 + 1.0).pack(dtypes.bf16)
      return out

    x = bh.Buffer((5, 16, 16), dtypes.bf16)
    assert check_equiv_lean(scale_add, lambda t: t * 2.0 + 1.0, x) is True

  def test_4core_tiled_matmul(self):
    @bh.kernel(cores=4)
    def mm(g, x, w):
      out = g.dram((4, 16, 16), dtypes.bf16)
      for r in g.shard(4):
        acc = bh.zeros((16, 16))
        for k, s in g.loop(4, carry=dict(acc=acc)):
          s.next(acc=s.acc + (x[r, k].read() @ w[k].read()))
        out[r] = s.acc.pack(dtypes.bf16)
      return out

    x = bh.Buffer((4, 4, 16, 16), dtypes.bf16)
    w = bh.Buffer((4, 16, 16), dtypes.bf16)
    assert check_equiv_lean(mm, lambda a, b: (a.permute(0, 2, 1, 3).reshape(4, 16, 64) @ b.reshape(64, 16)), x, w) is True

  def test_4core_fused_matmul_bias_silu(self):
    @bh.kernel(cores=4)
    def mm_fused(g, x, w, bias):
      out = g.dram((4, 16, 16), dtypes.bf16)
      b = bias.read()
      for r in g.shard(4):
        acc = bh.zeros((16, 16))
        for k, s in g.loop(4, carry=dict(acc=acc)):
          s.next(acc=s.acc + (x[r, k].read() @ w[k].read()))
        out[r] = (s.acc + b).silu().pack(dtypes.bf16)
      return out

    x = bh.Buffer((4, 4, 16, 16), dtypes.bf16)
    w = bh.Buffer((4, 16, 16), dtypes.bf16)
    bias = bh.Buffer((16, 16), dtypes.bf16)
    assert check_equiv_lean(
      mm_fused,
      lambda a, b, c: (a.permute(0, 2, 1, 3).reshape(4, 16, 64) @ b.reshape(64, 16) + c).silu(),
      x, w, bias,
    ) is True

  def test_4core_remote_read_roll_add(self):
    @bh.kernel(cores=4)
    def rr_roll(g, x):
      s = g.l1((16, 16), dtypes.bf16, shared=True)
      x[g.core.id].read().pack(dtypes.bf16, to=s)
      g.barrier()
      peer = s.remote_read((g.core.id + 1) % 4)
      out = g.dram((4, 16, 16), dtypes.bf16)
      for i in g.shard(4):
        out[i] = (peer + x[i].read()).pack(dtypes.bf16)
      return out

    x = bh.Buffer((4, 16, 16), dtypes.bf16)
    assert check_equiv_lean(rr_roll, lambda t: t.roll(-1, dims=0) + t, x) is True

  def test_online_softmax_and_cross_layer_fusion_theorems(self):
    """Verify arbitrary-T FlashAttention online softmax and shifted cross-layer model composition in Lean."""
    src = """import Blackhole.Equiv
open Blackhole.Equiv BHField

theorem flash_attn_arbitrary_T {R : Type} [BHField R]
    (nb B : Nat) (scores vals : Nat → R) :
    let (_, l, o) := onlineSoftmaxBlockRun B scores vals nb
    let m := maxN (nb * B) scores
    div o l =
      div (sumN (nb * B) (fun k => mul (exp (sub (scores k) m)) (vals k)))
          (sumN (nb * B) (fun k => exp (sub (scores k) m))) :=
  onlineSoftmaxBlock_equiv nb B scores vals

theorem model_cross_layer_fusion {S W : Type}
    (head body : W → S → S) (w0 : W) (ws : List W) (x : S) :
    runShiftedLayers head body w0 ws (head w0 x) =
    runLayers (fun w s => body w (head w s)) (w0 :: ws) x :=
  shifted_layers_equiv head body w0 ws x

#print axioms flash_attn_arbitrary_T
#print axioms model_cross_layer_fusion
"""
    assert set(run_lean_proof(src, theorem_name="flash_attn_arbitrary_T")) <= {"propext", "Quot.sound"}
    assert set(run_lean_proof(src, theorem_name="model_cross_layer_fusion")) <= {"propext", "Quot.sound"}

  def test_negative_rejects_wrong_math_and_sorry(self):
    @bh.kernel(cores=4)
    def add_two(g, x):
      out = g.dram(x)
      for i in g.shard(4):
        out[i] = (x[i].read() + 2.0).pack(dtypes.bf16)
      return out

    x = bh.Buffer((4, 16, 16), dtypes.bf16)
    with pytest.raises(ValueError, match="LEAN_EQUIV FAILED"):
      check_equiv_lean(add_two, lambda t: t + 1.0, x)

    # Anti-sorry gate must reject any proof using `sorry`
    bogus = """import Blackhole.Equiv
open Blackhole.Equiv BHField
theorem kernel_equiv : (1 : Nat) = 2 := by sorry
#print axioms kernel_equiv
"""
    with pytest.raises(ValueError, match="sorryAx"):
      run_lean_proof(bogus, theorem_name="kernel_equiv")
