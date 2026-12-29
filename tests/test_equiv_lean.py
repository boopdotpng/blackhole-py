"""Phase 3b end-to-end Lean 4 functional equivalence tests (ZERO trust in lift.py / egraph.py / tg.py rewrites)."""
from __future__ import annotations

import pytest
import tinybh as bh
from tinybh import dtypes
from tinybh.verify.lean_equiv import (
  build_equiv_lean_source,
  check_2card_equiv_lean,
  check_equiv_lean,
  check_layers_equiv_lean,
  check_queue_equiv_lean,
  lean_available,
  run_lean_proof,
)
from tinygrad import Tensor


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

  def test_4core_rmsnorm_row_reduce(self):
    @bh.kernel(cores=4)
    def rmsnorm(g, x, w):
      out = g.dram(x)
      wt = w.read()
      for r in g.shard(4):
        t = x[r].read()
        ss = (t * t).sum(bh.cols)
        inv = (ss * (1.0 / 16.0) + 1e-5).rsqrt()
        out[r] = (t * inv * wt).pack(dtypes.bf16)
      return out

    x = bh.Buffer((4, 16, 16), dtypes.bf16)
    w = bh.Buffer((16, 16), dtypes.bf16)
    assert check_equiv_lean(
      rmsnorm,
      lambda t, wt: t * ((t * t).sum(-1, keepdim=True) * (1.0 / 16.0) + 1e-5).rsqrt() * wt,
      x, w,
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

  def test_4core_flash_attention_online_softmax_end_to_end(self):
    """Real 4-core FlashAttention online-softmax kernel (3 carries m, l, o + FPU mma + LoopHint)
    proved end-to-end in Lean 4 against raw naive 2-pass `scores.softmax(-1) @ V`."""
    @bh.kernel(cores=4)
    def online_sm(g, scores, vals):
      out = g.dram((4, 16, 16), dtypes.bf16)
      for r in g.shard(4):
        m0 = bh.full((16, 16), float("-inf"))
        l0 = bh.zeros((16, 16))
        o0 = bh.zeros((16, 16))
        for k, s in g.loop(4, carry=dict(m=m0, l=l0, o=o0), hint="online_softmax"):
          sc = scores[r, k].read()
          v = vals[k].read()
          m1 = s.m.maximum(sc.max(bh.cols))
          alpha = (s.m - m1).exp()
          p_w = (sc - m1).exp()
          l1 = s.l * alpha + p_w.sum(bh.cols)
          o1 = s.o * alpha + (p_w.pack(dtypes.bf16) @ v)
          s.next(m=m1, l=l1, o=o1)
        out[r] = (s.o * s.l.recip()).pack(dtypes.bf16)
      return out

    sc = bh.Buffer((4, 4, 16, 16), dtypes.bf16)
    v = bh.Buffer((4, 16, 16), dtypes.bf16)
    assert check_equiv_lean(
      online_sm,
      lambda s, vals: s.permute(0, 2, 1, 3).reshape(4, 16, 64).softmax(-1) @ vals.reshape(64, 16),
      sc, v,
    ) is True

  def test_multi_kernel_queue_compositional_proof(self):
    """Multi-kernel Queue (`rmsnorm -> residual_silu`) proved compositionally in Lean 4."""
    @bh.kernel(cores=4)
    def k_norm(g, x, w):
      out = g.dram(x)
      wt = w.read()
      for r in g.shard(4):
        t = x[r].read()
        inv = ((t * t).sum(bh.cols) * (1.0 / 16.0) + 1e-5).rsqrt()
        out[r] = (t * inv * wt).pack(dtypes.bf16)
      return out

    @bh.kernel(cores=4)
    def k_res(g, x, h):
      out = g.dram(x)
      for r in g.shard(4):
        out[r] = (x[r].read() + h[r].read().silu()).pack(dtypes.bf16)
      return out

    x = bh.Buffer((4, 16, 16), dtypes.bf16)
    w = bh.Buffer((16, 16), dtypes.bf16)
    def layer0(a, wt):
      h = k_norm(a, wt)
      return k_res(a, h)

    q = bh.Queue.capture(layer0, x, w, stage="streams")
    assert len(q.ops) == 2
    assert check_queue_equiv_lean(
      q,
      lambda a, wt: a + (a * ((a * a).sum(-1, keepdim=True) * (1.0 / 16.0) + 1e-5).rsqrt() * wt).silu(),
    ) is True

  def test_arbitrary_n_layer_model_composition(self):
    """Prove 1-layer residual RMSNorm kernel AND lift to arbitrary N layers via Lean `runLayers_congr`."""
    @bh.kernel(cores=4)
    def residual_norm_layer(g, x, w):
      out = g.dram(x)
      wt = w.read()
      for r in g.shard(4):
        t = x[r].read()
        inv = ((t * t).sum(bh.cols) * (1.0 / 16.0) + 1e-5).rsqrt()
        out[r] = (t + (t * inv * wt).silu()).pack(dtypes.bf16)
      return out

    x = bh.Buffer((4, 16, 16), dtypes.bf16)
    w = bh.Buffer((16, 16), dtypes.bf16)
    assert check_layers_equiv_lean(
      residual_norm_layer,
      lambda t, wt: t + (t * ((t * t).sum(-1, keepdim=True) * (1.0 / 16.0) + 1e-5).rsqrt() * wt).silu(),
      x, w,
    ) is True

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

  def test_negative_rejects_wrong_math_overlapping_writes_and_sorry(self):
    @bh.kernel(cores=4)
    def add_two(g, x):
      out = g.dram(x)
      for i in g.shard(4):
        out[i] = (x[i].read() + 2.0).pack(dtypes.bf16)
      return out

    x = bh.Buffer((4, 16, 16), dtypes.bf16)
    with pytest.raises(ValueError, match="LEAN_EQUIV FAILED"):
      check_equiv_lean(add_two, lambda t: t + 1.0, x)

    # Overlapping multi-core DRAM writes (cores 0,2 collide on face 0; cores 1,3 collide on face 1!):
    # Bypasses trace.py's const-offset check, and Lean MUST reject `ValidWriteBijection`!
    @bh.kernel(cores=4)
    def overlapping_write(g, x):
      out = g.dram(x)
      out[g.core.id % 2] = (x[g.core.id % 2].read() + 1.0).pack(dtypes.bf16)
      return out

    with pytest.raises(ValueError, match="LEAN_EQUIV FAILED"):
      check_equiv_lean(overlapping_write, lambda t: t + 1.0, x)

    # Anti-sorry gate must reject any proof using `sorry`
    bogus = """import Blackhole.Equiv
open Blackhole.Equiv BHField
theorem kernel_equiv : (1 : Nat) = 2 := by sorry
#print axioms kernel_equiv
"""
    with pytest.raises(ValueError, match="sorryAx"):
      run_lean_proof(bogus, theorem_name="kernel_equiv")

  # **** Unified `bh.verify.check` (Single Lean-Only Path) ****

  def test_unified_verify_check_lean_only(self):
    assert lean_available() is True

    @bh.kernel(cores=4)
    def add_one(g, x):
      out = g.dram(x)
      for i in g.shard(4):
        out[i] = (x[i].read() + 1.0).pack(dtypes.bf16)
      return out

    x = bh.Buffer((4, 16, 16), dtypes.bf16)
    assert bh.verify.check(add_one, lambda t: t + 1.0, x) is True
    with pytest.raises(ValueError, match="LEAN_EQUIV FAILED"):
      bh.verify.check(add_one, lambda t: t + 2.0, x)

  # **** GELU, LWhere (Value & Causal Mask), and Bitonic sort_step ****

  def test_gelu_lwhere_and_sort_step(self):
    @bh.kernel(cores=4)
    def gelu_k(g, x):
      out = g.dram(x)
      for i in g.shard(4):
        out[i] = x[i].read().gelu().pack(dtypes.bf16)
      return out

    @bh.kernel(cores=1)
    def leaky_relu_k(g, x):
      d = x.read()
      return (d > 0.0).where(d, d * 0.1).dram(dtypes.bf16)

    @bh.kernel(cores=1)
    def causal_mask_k(g, x):
      d = x.read()
      return (bh.lane_row() < bh.lane_col()).where(float("-inf"), d).dram(dtypes.bf16)

    @bh.kernel(cores=1)
    def sort_step_k(g, x):
      return x.read().sort_step(1, 16).dram(dtypes.bf16)

    x4 = bh.Buffer((4, 16, 16), dtypes.bf16)
    x1 = bh.Buffer((16, 16), dtypes.bf16)
    assert check_equiv_lean(gelu_k, lambda t: t.gelu(), x4) is True
    assert check_equiv_lean(leaky_relu_k, lambda t: (t > 0.0).where(t, t * 0.1), x1) is True
    assert check_equiv_lean(
      causal_mask_k,
      lambda t: (Tensor.arange(16).reshape(16, 1) < Tensor.arange(16).reshape(1, 16)).where(float("-inf"), t),
      x1,
    ) is True
    assert check_equiv_lean(
      sort_step_k,
      lambda t: Tensor.stack(t[:, 0::2].minimum(t[:, 1::2]), t[:, 0::2].maximum(t[:, 1::2]), dim=-1).reshape(16, 16),
      x1,
    ) is True

  # **** Tile Ops: RoPE, Shuffle, Stack, Bcast, Pack relu/mask, col_sum/sum_all ****

  def test_4core_rope_rotate_pairs(self):
    @bh.kernel(cores=4)
    def rope_k(g, x, cos, sin):
      out = g.dram(x)
      for i in g.shard(4):
        out[i] = x[i].read().rope(cos[i].read(), sin[i].read()).pack(dtypes.bf16)
      return out

    x = bh.Buffer((4, 16, 16), dtypes.bf16)
    cos = bh.Buffer((4, 16, 16), dtypes.bf16)
    sin = bh.Buffer((4, 16, 16), dtypes.bf16)
    def ref_rope(t, c, s):
      rot = Tensor.stack(-t[..., 1::2], t[..., 0::2], dim=-1).reshape(4, 16, 16)
      return t * c + rot * s
    assert check_equiv_lean(rope_k, ref_rope, x, cos, sin) is True

  def test_shuffle_swap_and_shifts(self):
    @bh.kernel(cores=1)
    def swap_k(g, x):
      return x.read().swap_adjacent().dram(dtypes.bf16)

    @bh.kernel(cores=1)
    def shift_c_k(g, x):
      return x.read().shift_cols(2).dram(dtypes.bf16)

    @bh.kernel(cores=1)
    def shift_r_k(g, x):
      return x.read().shift_rows(-1).dram(dtypes.bf16)

    x = bh.Buffer((16, 16), dtypes.bf16)
    assert check_equiv_lean(
      swap_k,
      lambda t: Tensor.stack(t[:, 1::2], t[:, 0::2], dim=-1).reshape(16, 16),
      x,
    ) is True
    assert check_equiv_lean(
      shift_c_k,
      lambda t: t[:, :14].pad(((0, 0), (2, 0))),
      x,
    ) is True
    assert check_equiv_lean(
      shift_r_k,
      lambda t: t[1:, :].pad(((0, 1), (0, 0))),
      x,
    ) is True

  def test_stack_bcast_and_col_reduce(self):
    @bh.kernel(cores=1)
    def stack_k(g, a, b):
      return bh.stack(a.read() + 1.0, b.read() * 2.0).dram(dtypes.bf16)

    @bh.kernel(cores=1)
    def col_sum_bcast_k(g, x):
      t = x.read()
      cs = t.sum(bh.rows).bcast(row=0)
      return (t + cs).dram(dtypes.bf16)

    a = bh.Buffer((16, 16), dtypes.bf16)
    b = bh.Buffer((16, 16), dtypes.bf16)
    assert check_equiv_lean(stack_k, lambda u, v: Tensor.cat(u + 1.0, v * 2.0, dim=0).reshape(2, 16, 16), a, b) is True
    assert check_equiv_lean(col_sum_bcast_k, lambda t: t + t.sum(0, keepdim=True), a) is True

  def test_pack_relu_thresh_and_edge_mask(self):
    @bh.kernel(cores=4)
    def relu_k(g, x):
      out = g.dram(x)
      for i in g.shard(4):
        out[i] = (x[i].read() + 1.0).pack(dtypes.bf16, relu=True)
      return out

    @bh.kernel(cores=4)
    def relu6_k(g, x):
      out = g.dram(x)
      for i in g.shard(4):
        out[i] = (x[i].read() + 1.0).pack(dtypes.bf16, relu=6.0)
      return out

    @bh.kernel(cores=4)
    def mask_k(g, x):
      out = g.dram(x)
      for i in g.shard(4):
        out[i] = x[i].read().pack(dtypes.bf16, mask=(12, 10))
      return out

    x = bh.Buffer((4, 16, 16), dtypes.bf16)
    assert check_equiv_lean(relu_k, lambda t: (t + 1.0).relu(), x) is True
    assert check_equiv_lean(relu6_k, lambda t: (t + 1.0).clip(0.0, 6.0), x) is True
    assert check_equiv_lean(mask_k, lambda t: t[:, :12, :10].pad(((0, 0), (0, 4), (0, 6))), x) is True

  # **** Write Shapes: Nested Loops, Multi-Write, Multi-Output, L1 Output ****

  def test_nested_write_loops(self):
    @bh.kernel(cores=4)
    def nested_2d(g, x):
      out = g.dram(x)
      for r in g.loop(2):
        for c in g.loop(2):
          out[g.core.id, r, c] = (x[g.core.id, r, c].read() * 2.0 + 1.0).pack(dtypes.bf16)
      return out

    x = bh.Buffer((4, 2, 2, 16, 16), dtypes.bf16)
    assert check_equiv_lean(nested_2d, lambda t: t * 2.0 + 1.0, x) is True

  def test_multiple_dram_writes_and_multi_output(self):
    @bh.kernel(cores=4)
    def two_writes(g, x):
      out = g.dram(x)
      out[g.core.id] = (x[g.core.id].read() + 1.0).pack(dtypes.bf16)
      out[g.core.id + 4] = (x[g.core.id + 4].read() + 1.0).pack(dtypes.bf16)
      return out

    @bh.kernel(cores=4)
    def multi_out(g, x):
      out_a = g.dram(x)
      out_b = g.dram(x)
      for i in g.shard(4):
        t = x[i].read()
        out_a[i] = (t + 1.0).pack(dtypes.bf16)
        out_b[i] = (t * 2.0).pack(dtypes.bf16)
      return out_a, out_b

    x8 = bh.Buffer((8, 16, 16), dtypes.bf16)
    x4 = bh.Buffer((4, 16, 16), dtypes.bf16)
    assert check_equiv_lean(two_writes, lambda t: t + 1.0, x8) is True
    assert check_equiv_lean(multi_out, lambda t: (t + 1.0, t * 2.0), x4) is True

  def test_l1_output_kernel(self):
    @bh.kernel(cores=1)
    def l1_out(g, x):
      return (x.read() + 1.0).pack(dtypes.bf16)

    x = bh.Buffer((16, 16), dtypes.bf16)
    assert check_equiv_lean(l1_out, lambda t: t + 1.0, x) is True

  # **** Collectives: Multicast, Send, Gather & 2-Card Exchange ****

  def test_multicast_collective(self):
    @bh.kernel(cores=4)
    def mcast_add(g, x, b):
      bv = b.mcast(to=g.core.all)
      out = g.dram(x)
      for i in g.shard(4):
        out[i] = (x[i].read() + bv).pack(dtypes.bf16)
      return out

    x = bh.Buffer((4, 16, 16), dtypes.bf16)
    b = bh.Buffer((16, 16), dtypes.bf16)
    assert check_equiv_lean(mcast_add, lambda t, bias: t + bias, x, b) is True

  def test_send_ring_collective(self):
    @bh.kernel(cores=4)
    def send_ring(g, x):
      local = x[g.core.id].read()
      peer = local.send(to=(0, (g.core.y + 1) % 4), source=(0, (g.core.y + 3) % 4))
      out = g.dram(x)
      out[g.core.id] = (local + peer).pack(dtypes.bf16)
      return out

    x = bh.Buffer((4, 16, 16), dtypes.bf16)
    assert check_equiv_lean(send_ring, lambda t: t + t.roll(1, dims=0), x) is True

  def test_gather_collective(self):
    @bh.kernel(cores=4)
    def gather_sum(g, x):
      local = x[g.core.id].read()
      all_tiles = local.gather(root=(0, 0), at=g.core.id, count=4)
      out = g.dram((16, 16), dtypes.bf16)
      with g.when(g.core.id == 0):
        acc = bh.zeros((16, 16))
        for k, s in g.loop(4, carry=dict(acc=acc)):
          s.next(acc=s.acc + all_tiles[k])
        out.write(s.acc.pack(dtypes.bf16))
      return out

    x = bh.Buffer((4, 16, 16), dtypes.bf16)
    assert check_equiv_lean(gather_sum, lambda t: t.sum(0), x) is True

  def test_2card_exchange_allreduce_and_negative(self):
    @bh.kernel(cores=4)
    def tp2_allreduce(g, x):
      out = g.dram(x)
      for i in g.shard(4):
        local = x[i].read()
        peer = local.exchange()
        out[i] = (local + peer).pack(dtypes.bf16)
      return out

    @bh.kernel(cores=4)
    def tp2_asym(g, x):
      out = g.dram(x)
      for i in g.shard(4):
        local = x[i].read()
        peer = local.exchange()
        out[i] = (local * 2.0 + peer).pack(dtypes.bf16)
      return out

    @bh.kernel(cores=4)
    def tp2_buggy_double_bias(g, x, bias):
      out = g.dram(x)
      b = bias.read()
      for i in g.shard(4):
        local = (x[i].read() + b).pack(dtypes.bf16)
        peer = local.exchange()
        out[i] = (local + peer).pack(dtypes.bf16)
      return out

    x = bh.Buffer((4, 16, 16), dtypes.bf16)
    b = bh.Buffer((16, 16), dtypes.bf16)
    assert check_2card_equiv_lean(tp2_allreduce, lambda x0, x1: x0 + x1, x) is True
    assert check_2card_equiv_lean(tp2_asym, lambda x0, x1: (x0 * 2.0 + x1, x1 * 2.0 + x0), x) is True
    with pytest.raises(ValueError, match="LEAN_EQUIV FAILED"):
      check_2card_equiv_lean(tp2_buggy_double_bias, lambda x0, b0, x1, b1: x0 + x1 + b0, x, b)

  # **** IF/ELSE Guards (Value Joins & Guarded Writes) ****

  def test_if_else_guards(self):
    @bh.kernel(cores=4)
    def guarded_writes(g, x):
      out = g.dram((2, 16, 16), dtypes.bf16)
      with g.when(g.core.id < 2):
        out[g.core.id] = (x[g.core.id].read() + 1.0).pack(dtypes.bf16)
      return out

    @bh.kernel(cores=4)
    def branch_split_write(g, x):
      out = g.dram(x)
      with g.when(g.core.id < 2):
        out[g.core.id] = (x[g.core.id].read() + 1.0).pack(dtypes.bf16)
      with g.otherwise():
        out[g.core.id] = (x[g.core.id].read() * 2.0).pack(dtypes.bf16)
      return out

    x = bh.Buffer((4, 16, 16), dtypes.bf16)
    assert check_equiv_lean(guarded_writes, lambda t: t[:2] + 1.0, x) is True
    assert check_equiv_lean(branch_split_write, lambda t: Tensor.cat(t[:2] + 1.0, t[2:] * 2.0, dim=0), x) is True

  def test_if_else_scratch_l1_and_sum_all(self):
    @bh.kernel(cores=4)
    def branch_l1(g, x):
      buf = g.l1((16, 16), dtypes.bf16)
      with g.when(g.core.id < 2):
        (x[g.core.id].read() + 1.0).pack(dtypes.bf16, to=buf)
      with g.otherwise():
        (x[g.core.id].read() * 2.0).pack(dtypes.bf16, to=buf)
      out = g.dram(x)
      out[g.core.id] = (buf + 3.0).pack(dtypes.bf16)
      return out

    @bh.kernel(cores=1)
    def total_sum_k(g, x):
      t = x.read()
      return (t + t.sum().bcast(row=0, col=0)).dram(dtypes.bf16)

    x4 = bh.Buffer((4, 16, 16), dtypes.bf16)
    x1 = bh.Buffer((16, 16), dtypes.bf16)
    assert check_equiv_lean(branch_l1, lambda t: Tensor.cat(t[:2] + 1.0, t[2:] * 2.0, dim=0) + 3.0, x4) is True
    assert check_equiv_lean(total_sum_k, lambda t: t + t.sum(), x1) is True
