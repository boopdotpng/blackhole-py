"""Offline formal verification & full RV32+Tensix emission tests for Qwen 3.8 27B.

Covers the exact Qwen 3.8 27B hybrid architecture (Qwen3.5: 48 Gated DeltaNet layers +
16 Full Attention layers, D=5120, INTER=17408, VOCAB=248320):
  - Formal spec lowering (`lower_spec(qwen.reference(length=32))` -> 2 shared CALL bodies)
  - Shared blocks at full scale: centered RMSNorm (D=5120, 20-core gather+broadcast),
    SwiGLU MLP (D=5120, INTER=17408, BFP4/BFP8 2-kernel @jit), LM head (D=5120 -> 248320)
  - Full-Attention blocks at full scale: QKVG proj (BFP8), centered QK-norm + partial RoPE
    (64/256, H_Q=24, H_KV=4, HD=256), GQA-6 gated online-softmax decode attention (96 cores),
    and 80-core K-split noc.gather O-proj + residual
  - Gated DeltaNet blocks at full scale: conv4 + SiLU (CONV_DIM=10240, 80 cores), 48-head
    L2-norm + state recurrence + fused Gated RMSNorm (KH=16, VH=48, KD=VD=128)
  - BOTH full hybrid transformer layers (a full GDN decode layer and a full Full-Attention
    decode layer) composed end-to-end via `@jit` and verified directly against
    `examples/models/qwen.py`!
"""

import collections
import unittest

import numpy as np
from tinygrad import Ops

from examples.models import qwen
from tinybh import (
  EQUAL,
  PROBED_OK,
  Buffer,
  Row,
  Tensor,
  Tile,
  all_cores,
  bf16,
  bfp4,
  bfp8,
  check,
  cols,
  cond,
  core,
  dram,
  dst,
  exp,
  f32,
  fold,
  fpu,
  i32,
  jit,
  kernel,
  lane,
  log,
  loop,
  lower_spec,
  noc,
  on,
  pack,
  param,
  rows,
  rsqrt,
  scalar,
  sfpu,
  shard,
  sigmoid,
  silu,
  unpack,
  where,
)

D, DT, D_BLK = qwen.D, qwen.D // 16, qwen.D // 64               # 5120, 320, 80
INTER, INTER_T, INTER_BLK = qwen.INTER, qwen.INTER // 16, qwen.INTER // 64  # 17408, 1088, 272
VOCAB, VOCAB_BLK = qwen.VOCAB, qwen.VOCAB // 64                 # 248320, 3880
EPS = qwen.EPS                                                  # 1e-6

H_Q, H_KV, GQA, HD, HD_T = qwen.H_Q, qwen.H_KV, qwen.GQA, qwen.HD, qwen.HD // 16  # 24, 4, 6, 256, 16
ROPE_DIM, ROPE_HALF_T = qwen.ROPE_DIM, qwen.ROPE_DIM // 32      # 64, 2

KH, VH, GDN_REP, KD, VD = qwen.KH, qwen.VH, qwen.GDN_REP, qwen.KD, qwen.VD        # 16, 48, 3, 128, 128
KD_T, VD_T = KD // 16, VD // 16                                 # 8, 8
CONV_DIM, CONV_BLK = qwen.CONV_DIM, qwen.CONV_DIM // 64         # 10240, 160

_FORBIDDEN_MOPS = {"RESHAPE", "PERMUTE", "EXPAND", "PAD", "SHRINK", "STACK", "DETACH"}


def _all_ops(sg) -> collections.Counter:
  c: collections.Counter = collections.Counter()
  for u in sg.outputs:
    for n in u.toposort(gate=lambda x: x.op is not Ops.CALL):
      c[n.op.name] += 1
  for sub in sg.calls.values():
    c.update(_all_ops(sub))
  return c


def _emit_ok(k, *args, **kwargs):
  p = k.lower(*args, to="emit", **kwargs)
  p.check()
  assert len(p.binary.image) > 0
  return p


def _causal_mask_table() -> np.ndarray:
  return np.where(np.arange(16)[None, :] < np.arange(17)[:, None], 0.0, -1e30).astype(np.float32).reshape(17, 1, 16)


def _row_select_table() -> np.ndarray:
  tbl = np.zeros((17, 16, 16), dtype=np.float32)
  for r in range(16):
    tbl[r, r, :] = 1.0
  return tbl


class TestQwen38ReferenceSpec(unittest.TestCase):
  def test_reference_prefill_and_decode_lowering(self):
    sg = lower_spec(qwen.reference(length=32))
    self.assertEqual(sg.shapes, ((VOCAB,),))
    # 64 layers (48 GDN + 16 Full Attn) share EXACTLY 2 outlined Ops.CALL bodies
    self.assertEqual(len(sg.calls), 2)
    for sub in sg.calls.values():
      self.assertFalse(_FORBIDDEN_MOPS & _all_ops(sub).keys())
    call_nodes = [n for n in sg.outputs[0].toposort() if n.op is Ops.CALL]
    self.assertEqual(len(call_nodes), qwen.N_LAYERS)

    # Full 64-layer hybrid decode_step lowers cleanly into 2 shared decode bodies
    inputs = {"tok": param(0, (), i32), "pos": param(1, (), i32)}
    states = []
    slot = 2
    for i in range(qwen.N_LAYERS):
      if qwen.is_full_attn(i):
        states.append((param(slot, (64, H_KV, HD), f32), param(slot + 1, (64, H_KV, HD), f32)))
      else:
        states.append((param(slot, (3, CONV_DIM), f32), param(slot + 1, (VH, VD, KD), f32)))
      slot += 2

    def weight(name, shape, dtype):
      if name not in inputs:
        inputs[name] = param(slot + len(inputs) - 2, shape, dtype)
      return inputs[name]

    logits, nstates = qwen.decode_step(inputs["tok"], inputs["pos"], states, weight)
    sgd = lower_spec((logits, nstates[0][0], nstates[0][1], nstates[3][0], nstates[3][1]))
    self.assertEqual(len(sgd.calls), 2)
    self.assertEqual(sgd.shapes, ((VOCAB,), (3, CONV_DIM), (VH, VD, KD), (64, H_KV, HD), (64, H_KV, HD)))


class TestQwen38SharedBlocks(unittest.TestCase):
  def test_centered_rmsnorm_d5120_gather_broadcast_and_prefill_equal(self):
    # 20-core decode centered RMSNorm (D=5120 = 20 x 16 tiles, 2x10 rect) with noc.gather + noc.broadcast
    @kernel(cores=20)
    def k_centered_rms_decode(x: Row[f32, DT], w: Row[f32, DT]):
      out = dram.alloc((DT,), bf16, face=1)
      c = core.id
      k0 = c * 16
      ss = fold(
        16,
        dst.zeros((), face=1),
        lambda i, acc: acc + sfpu.sum(unpack.dst(noc.read(x[k0 + i])) * unpack.dst(noc.read(x[k0 + i]))),
      )
      g = noc.gather(pack(ss), root=(0, 0), at=c, count=20)
      inv_l1 = pack(rsqrt(fold(20, dst.zeros((), face=1), lambda i, acc: acc + unpack.dst(g[i])) * (1.0 / D) + EPS))
      inv = unpack.dst(noc.broadcast(inv_l1, group=all_cores(root=(0, 0))))
      for i in loop(16):
        out[k0 + i] = pack(unpack.dst(noc.read(x[k0 + i])) * inv * (unpack.dst(noc.read(w[k0 + i])) + 1.0), dtype=bf16)
      return out

    _emit_ok(k_centered_rms_decode)
    res_dec = check(k_centered_rms_decode, lambda x, w: qwen.rms_centered(x.reshape(D), w.reshape(D)).reshape(DT, 1, 16))
    self.assertEqual(res_dec.verdict, EQUAL)
    self.assertTrue(all(n.severity == "info" for n in res_dec.precision))

    # 4-core prefill centered RMSNorm over 64 tokens x D=5120
    @kernel(cores=4)
    def k_centered_rms_prefill(x: Tile[f32, 4, DT], w: Row[f32, DT]):
      out = dram.alloc((4, DT), bf16)
      m = core.id
      ss = fold(
        DT,
        dst.zeros(()),
        lambda k, acc: acc + sfpu.row_sum(unpack.dst(noc.read(x[m, k])) * unpack.dst(noc.read(x[m, k]))),
      )
      inv_l1 = pack(rsqrt(ss * (1.0 / D) + EPS))
      for k in loop(DT):
        v = unpack.dst(noc.read(x[m, k]))
        wk = (unpack.dst(noc.read(w[k])) + 1.0).bcast(rows)
        out[m, k] = pack(v * unpack.dst(inv_l1) * wk, dtype=bf16)
      return out

    _emit_ok(k_centered_rms_prefill)
    res_pre = check(k_centered_rms_prefill, lambda x, w: qwen.rms_centered(x, w.reshape(1, D)))
    self.assertEqual(res_pre.verdict, EQUAL)

  def test_swiglu_mlp_d5120_inter17408_bfp4_bfp8_jit_equal(self):
    # Full Qwen 3.8 27B SwiGLU MLP: D=5120 (320 tiles), INTER=17408 (1088 tiles = 272 blocks of 4)
    @kernel(cores=136)
    def k_swiglu_gu(x: Row[bf16, DT], wg: Tile[bfp4, INTER_BLK, DT, 4], wu: Tile[bfp4, INTER_BLK, DT, 4]):
      out = dram.alloc((INTER_BLK, 4), bf16, face=1)
      for j in shard(INTER_BLK):
        g, u = fold(
          DT,
          (dst.zeros((4,), face=1), dst.zeros((4,), face=1)),
          lambda k, g, u: (
            fpu.mvmul(g, unpack.b(noc.read(x[k])), unpack.a(noc.read(wg[j, k])), fidelity=1),
            fpu.mvmul(u, unpack.b(noc.read(x[k])), unpack.a(noc.read(wu[j, k])), fidelity=1),
          ),
        )
        out[j] = pack(silu(g) * u, dtype=bf16)
      return out

    @kernel(cores=D_BLK)
    def k_swiglu_down(act: Row[bf16, INTER_BLK, 4], wd: Tile[bfp8, D_BLK, INTER_T, 4], res: Row[f32, D_BLK, 4]):
      out = dram.alloc((D_BLK, 4), f32, face=1)
      c = core.id
      y = fold(
        INTER_T,
        dst.zeros((4,), face=1),
        lambda k, a: fpu.mvmul(a, unpack.b(noc.read(act[k // 4, k % 4])), unpack.a(noc.read(wd[c, k])), fidelity=2),
      )
      out[c] = pack(y + unpack.dst(noc.read(res[c])))
      return out

    _emit_ok(k_swiglu_gu)
    _emit_ok(k_swiglu_down)

    @jit
    def swiglu_mlp(x, wg, wu, wd, res):
      return k_swiglu_down(k_swiglu_gu(x, wg, wu), wd, res)

    def ref_swiglu(x, wg, wu, wd, res):
      xf = x.cast(f32).reshape(1, D)
      wgf = wg.cast(f32).permute(1, 0, 2).reshape(D, INTER)
      wuf = wu.cast(f32).permute(1, 0, 2).reshape(D, INTER)
      wdf = wd.cast(f32).permute(1, 0, 2).reshape(INTER, D)
      return qwen.mlp(xf, wgf, wuf, wdf).reshape(D_BLK, 64) + res

    res = check(
      swiglu_mlp,
      ref_swiglu,
      Buffer((DT,), bf16, face=1),
      Buffer((INTER_BLK, DT, 4), bfp4),
      Buffer((INTER_BLK, DT, 4), bfp4),
      Buffer((D_BLK, INTER_T, 4), bfp8),
      Buffer((D_BLK, 4), f32, face=1),
      fidelity=2,
      narrow=True,
    )
    self.assertEqual(res.verdict, EQUAL)
    self.assertEqual(len(res.trace.kernels), 2)
    self.assertEqual([n for n in res.trace.kernels[0].precision if n.kind == "fidelity"], [])

  def test_lm_head_d5120_vocab248320_multicore_equal(self):
    # Full Qwen 3.8 27B LM head: D=5120 -> VOCAB=248320 (3880 blocks of 4) in BFP8 (1.26 GiB < 2 GiB RV32 limit)
    @kernel(cores=40)
    def k_lm_head_full_bfp8(x: Row[f32, DT], norm: Row[f32, DT], W: Tile[bfp8, VOCAB_BLK, DT, 4]):
      ss = fold(
        80,
        dst.zeros((), face=1),
        lambda k, a: a + sfpu.sum(unpack.dst(noc.read(x[4 * k : 4 * k + 4])) * unpack.dst(noc.read(x[4 * k : 4 * k + 4]))),
      )
      inv = rsqrt(ss * (1.0 / D) + EPS)
      out = dram.alloc((VOCAB_BLK, 4), f32, face=1)
      for j in shard(VOCAB_BLK):
        def step(k, acc):
          v = pack(unpack.dst(noc.read(x[k])) * inv * (unpack.dst(noc.read(norm[k])) + 1.0), dtype=bf16)
          return fpu.mvmul(acc, unpack.b(v), unpack.a(noc.read(W[j, k])), fidelity=2)
        out[j] = pack(fold(DT, dst.zeros((4,), face=1), step))
      return out

    _emit_ok(k_lm_head_full_bfp8)
    res_bfp8 = check(
      k_lm_head_full_bfp8,
      lambda x, norm, W: (qwen.rms_centered(x.reshape(D), norm.reshape(D)) @ W.cast(f32).permute(1, 0, 2).reshape(D, VOCAB)).reshape(VOCAB_BLK, 64),
      fidelity=2,
      narrow=True,
    )
    self.assertEqual(res_bfp8.verdict, EQUAL)

    # TP=2 BF16 LM head shard: D=5120 -> VOCAB/2=124160 (1940 blocks, 1.27 GiB < 2 GiB RV32 limit)
    half_blk = VOCAB_BLK // 2

    @kernel(cores=20)
    def k_lm_head_tp2_bf16(x: Row[f32, DT], norm: Row[f32, DT], W: Tile[bf16, half_blk, DT, 4]):
      ss = fold(
        80,
        dst.zeros((), face=1),
        lambda k, a: a + sfpu.sum(unpack.dst(noc.read(x[4 * k : 4 * k + 4])) * unpack.dst(noc.read(x[4 * k : 4 * k + 4]))),
      )
      inv = rsqrt(ss * (1.0 / D) + EPS)
      out = dram.alloc((half_blk, 4), f32, face=1)
      for j in shard(half_blk):
        def step(k, acc):
          v = pack(unpack.dst(noc.read(x[k])) * inv * (unpack.dst(noc.read(norm[k])) + 1.0), dtype=bf16)
          return fpu.mvmul(acc, unpack.b(v), unpack.a(noc.read(W[j, k])))
        out[j] = pack(fold(DT, dst.zeros((4,), face=1), step))
      return out

    _emit_ok(k_lm_head_tp2_bf16)
    res_bf16 = check(
      k_lm_head_tp2_bf16,
      lambda x, norm, W: (qwen.rms_centered(x.reshape(D), norm.reshape(D)) @ W.cast(f32).permute(1, 0, 2).reshape(D, VOCAB // 2)).reshape(half_blk, 64),
      narrow=True,
    )
    self.assertEqual(res_bf16.verdict, EQUAL)


class TestQwen38FullAttnBlocks(unittest.TestCase):
  def test_qkvg_proj_qk_centered_norm_and_partial_rope(self):
    # Full Qwen 3.8 QKVG projection: D=5120 -> (24 Q + 24 Gate + 4 K + 4 V) = 56 heads x HD=256 (BFP8, 56 cores)
    n_heads_qkvg = 2 * H_Q + 2 * H_KV  # 56

    @kernel(cores=n_heads_qkvg)
    def k_qkvg_proj(x: Row[bf16, DT], W_qkvg: Tile[bfp8, 4, n_heads_qkvg, DT, 4]):
      out = dram.alloc((4, n_heads_qkvg, 4), f32, face=1)
      h = core.id
      for b in loop(4):
        out[b, h] = pack(
          fold(
            DT,
            dst.zeros((4,), face=1),
            lambda k, a: fpu.mvmul(a, unpack.b(noc.read(x[k])), unpack.a(noc.read(W_qkvg[b, h, k])), fidelity=2),
          )
        )
      return out

    _emit_ok(k_qkvg_proj)
    ref_qkvg = lambda x, W: (x.cast(f32).reshape(1, D) @ W.cast(f32).permute(2, 0, 1, 3).reshape(D, n_heads_qkvg * HD)).reshape(4, n_heads_qkvg, 64)
    with self.assertRaisesRegex(ValueError, r"(?s)PRECISION.*fidelity"):
      check(k_qkvg_proj, ref_qkvg)
    res_qkvg = check(k_qkvg_proj, ref_qkvg, fidelity=2)
    self.assertEqual(res_qkvg.verdict, EQUAL)

    # Full Qwen 3.8 centered QK-norm + partial RoPE (64/256): 28 cores (24 Q + 4 K), HD=256 (16 tiles)
    @kernel(cores=H_Q + H_KV)
    def k_qk_centered_partial_rope(qk: Row[f32, H_Q + H_KV, HD_T], q_norm: Row[f32, HD_T], k_norm: Row[f32, HD_T],
                                   cos_tab: Row[f32, 64, ROPE_HALF_T], sin_tab: Row[f32, 64, ROPE_HALF_T], pos: i32[0:64]):
      out = dram.alloc((HD_T, H_Q + H_KV), bf16, face=1)
      h = core.id
      ss = fold(
        HD_T,
        dst.zeros((), face=1),
        lambda d, a: a + sfpu.sum(unpack.dst(noc.read(qk[h, d])) * unpack.dst(noc.read(qk[h, d]))),
      )
      inv_l1 = pack(rsqrt(ss * (1.0 / HD) + EPS))
      # First 64 dims (tiles 0..3): centered RMSNorm + partial RoPE
      for i in loop(ROPE_HALF_T):
        inv = unpack.dst(inv_l1)
        w0 = cond(h < H_Q, lambda: unpack.dst(noc.read(q_norm[i])) + 1.0, lambda: unpack.dst(noc.read(k_norm[i])) + 1.0)
        w1 = cond(h < H_Q, lambda: unpack.dst(noc.read(q_norm[ROPE_HALF_T + i])) + 1.0, lambda: unpack.dst(noc.read(k_norm[ROPE_HALF_T + i])) + 1.0)
        n0 = unpack.dst(noc.read(qk[h, i])) * inv * w0
        n1 = unpack.dst(noc.read(qk[h, ROPE_HALF_T + i])) * inv * w1
        cs, sn = unpack.dst(noc.read(cos_tab[pos, i])), unpack.dst(noc.read(sin_tab[pos, i]))
        out[i, h] = pack(n0 * cs - n1 * sn, dtype=bf16)
        out[ROPE_HALF_T + i, h] = pack(n1 * cs + n0 * sn, dtype=bf16)
      # Remaining 192 dims (tiles 4..15): centered RMSNorm pass-through (no RoPE)
      for j in loop(HD_T - 2 * ROPE_HALF_T):
        inv = unpack.dst(inv_l1)
        wj = cond(h < H_Q, lambda: unpack.dst(noc.read(q_norm[4 + j])) + 1.0, lambda: unpack.dst(noc.read(k_norm[4 + j])) + 1.0)
        out[4 + j, h] = pack(unpack.dst(noc.read(qk[h, 4 + j])) * inv * wj, dtype=bf16)
      return out

    _emit_ok(k_qk_centered_partial_rope)
    rng = np.random.default_rng(13)
    pos_val = 29
    res_pr = check(
      k_qk_centered_partial_rope,
      lambda qk, qn, kn, ct, st: Tensor.cat(
        qwen.partial_rope(qwen.rms_centered(qk[:H_Q], qn.reshape(1, HD)), ct[pos_val].reshape(1, 32), st[pos_val].reshape(1, 32)),
        qwen.partial_rope(qwen.rms_centered(qk[H_Q:], kn.reshape(1, HD)), ct[pos_val].reshape(1, 32), st[pos_val].reshape(1, 32)),
        dim=0,
      ).reshape(H_Q + H_KV, HD_T, 16).permute(1, 0, 2).reshape(HD_T, (H_Q + H_KV) * 16),
      probe=True,
      tol=1e-6,
      samples=8,
      data={
        0: rng.standard_normal((H_Q + H_KV, HD)).astype(np.float32),
        1: rng.standard_normal((1, HD)).astype(np.float32),
        2: rng.standard_normal((1, HD)).astype(np.float32),
        3: np.cos(rng.uniform(-3.0, 3.0, size=(64, 32))).astype(np.float32),
        4: np.sin(rng.uniform(-3.0, 3.0, size=(64, 32))).astype(np.float32),
        "pos": pos_val,
      },
    )
    self.assertEqual(res_pr.verdict, PROBED_OK)

    # Indirect partial RoPE lookup reading `pos` via `scalar(..., clamp=...)` + negative sign-flip test
    @kernel(cores=H_KV)
    def k_partial_rope_scalar(x: Row[f32, H_KV, HD_T], cos_tab: Row[f32, 64, ROPE_HALF_T],
                              sin_tab: Row[f32, 64, ROPE_HALF_T], pos_buf: Row[i32]):
      out = dram.alloc((HD_T, H_KV), f32, face=1)
      h = core.id
      p = scalar(noc.read(pos_buf), 0, clamp=(0, 63))
      for i in loop(ROPE_HALF_T):
        x0, x1 = unpack.dst(noc.read(x[h, i])), unpack.dst(noc.read(x[h, ROPE_HALF_T + i]))
        cs, sn = unpack.dst(noc.read(cos_tab[p, i])), unpack.dst(noc.read(sin_tab[p, i]))
        out[i, h] = pack(x0 * cs - x1 * sn)
        out[ROPE_HALF_T + i, h] = pack(x1 * cs + x0 * sn)
      for j in loop(HD_T - 2 * ROPE_HALF_T):
        out[4 + j, h] = pack(unpack.dst(noc.read(x[h, 4 + j])))
      return out

    _emit_ok(k_partial_rope_scalar)
    ref_sc = lambda x, ct, st, pb: qwen.partial_rope(
      x, ct[pb[0, 0, 0].clip(0, 63)].reshape(1, 32), st[pb[0, 0, 0].clip(0, 63)].reshape(1, 32)
    ).reshape(H_KV, HD_T, 16).permute(1, 0, 2).reshape(HD_T, H_KV * 16)
    res_sc = check(k_partial_rope_scalar, ref_sc, probe=True, tol=1e-6, samples=8)
    self.assertEqual(res_sc.verdict, PROBED_OK)

  def test_gqa6_hd256_gated_attend_and_o_proj_ksplit(self):
    # Full Qwen 3.8 GQA-6 gated decode attention (H_Q=24, H_KV=4, HD=256, 64 cached tokens, runtime pos: i32)
    # 96 cores: 24 Q heads x 4 HD chunks of 4 tiles (pure Dst-resident online softmax + sigmoid output gate!)
    @kernel(cores=H_Q * 4)
    def k_gqa6_gated_attend(q: Row[bf16, H_Q, HD_T], gate: Row[f32, H_Q * 4, 4],
                            k_cache: Tile[bf16, H_KV, 4, HD_T], v_cache: Tile[bf16, H_KV, 4, 4, 4],
                            mask_tab: Row[f32, 17], pos: i32[0:64]):
      out = dram.alloc((H_Q * 4, 4), bf16, face=1)
      qh = core.id // 4
      dc = core.id % 4
      kv = qh // GQA
      qb = noc.read(q[qh])

      def step(blk, m, l, o):
        dot = fold(
          HD_T,
          dst.zeros((), face=1),
          lambda d, a: fpu.mvmul(a, unpack.b(qb[d]), unpack.a(noc.read(k_cache[kv, blk, d]), T=True), fidelity=2),
        )
        rem = (pos + 1 - blk * 16).clamp(0, 16)
        s = dot * (HD ** -0.5) + unpack.dst(noc.read(mask_tab[rem]))
        peak = sfpu.maximum(m, sfpu.max(s, over=cols))
        alpha, prob = exp(m - peak), exp(s - peak)
        l_next = l * alpha + sfpu.sum(prob, over=cols)
        pb = unpack.b(pack(prob, dtype=bf16))
        o_next = fpu.mvmul(o * alpha, pb, unpack.a(noc.read(v_cache[kv, blk, dc])), fidelity=2)
        return peak, l_next, o_next

      _, l, o = fold(4, (dst.zeros((), face=1) + (-1e30), dst.zeros((), face=1), dst.zeros((4,), face=1)), step)
      out[core.id] = pack((o / l) * sigmoid(unpack.dst(noc.read(gate[core.id]))), dtype=bf16)
      return out

    _emit_ok(k_gqa6_gated_attend)
    rng = np.random.default_rng(17)
    q_np = rng.standard_normal((H_Q, HD)).astype(np.float32) * 0.5
    g_np = rng.standard_normal((H_Q * 4, 64)).astype(np.float32) * 0.5
    kc_np = rng.standard_normal((H_KV, 64, HD)).astype(np.float32) * 0.5
    vc_np = rng.standard_normal((H_KV, 4, 4, 16, 64)).astype(np.float32) * 0.5
    mask_np = _causal_mask_table()

    for pos_val in (0, 15, 37, 63):
      res = check(
        k_gqa6_gated_attend,
        lambda q, g, kc, vc, mt, _p=pos_val: qwen.attend(
          q.cast(f32).reshape(1, H_Q, HD),
          kc.cast(f32).reshape(H_KV, 64, HD).transpose(0, 1),
          vc.cast(f32).reshape(H_KV, 4, 4, 16, 64).permute(0, 1, 3, 2, 4).reshape(H_KV, 64, HD).transpose(0, 1),
          g.reshape(1, H_Q, HD),
          causal=False,
          mask=(Tensor.arange(64) <= _p)[None, :],
        ).reshape(H_Q * 4, 64),
        fidelity=2,
        narrow=True,
        probe=True,
        tol=1e-5,
        samples=6,
        data={0: q_np, 1: g_np, 2: kc_np, 3: vc_np, 4: mask_np, "pos": pos_val},
      )
      self.assertEqual(res.verdict, PROBED_OK)

    # Static partial-block mask using `lane()` (first 11 of 16 tokens valid, GQA-6, HD=256)
    @kernel(cores=H_Q)
    def k_gqa6_lane_mask(q: Row[bf16, H_Q, HD_T], k_blk: Tile[bf16, H_KV, HD_T], v_blk: Tile[bf16, H_KV, 4]):
      out = dram.alloc((H_Q, 4), bf16, face=1)
      qh = core.id
      kv = qh // GQA
      qb = noc.read(q[qh])
      dot = fold(
        HD_T,
        dst.zeros((), face=1),
        lambda d, a: fpu.mvmul(a, unpack.b(qb[d]), unpack.a(noc.read(k_blk[kv, d]), T=True), fidelity=2),
      )
      s = sfpu.map(lambda v: where(lane() < 11, v * (HD ** -0.5), -1e30), dot)
      peak = sfpu.max(s, over=cols)
      prob = exp(s - peak)
      l = sfpu.sum(prob, over=cols)
      o = fpu.mvmul(dst.zeros((4,), face=1), unpack.b(pack(prob, dtype=bf16)), unpack.a(noc.read(v_blk[kv])), fidelity=2)
      out[qh] = pack(o / l, dtype=bf16)
      return out

    _emit_ok(k_gqa6_lane_mask)
    res_lane = check(
      k_gqa6_lane_mask,
      lambda q, kb, vb: (
        (
          (Tensor.arange(16) < 11).reshape(1, 1, 16).where(
            (q.cast(f32).reshape(H_Q, 1, HD) @ kb.cast(f32).reshape(H_KV, 16, HD).repeat_interleave(GQA, dim=0).transpose(-1, -2)) * (HD ** -0.5),
            -1e30,
          ).softmax(-1)
          @ vb.cast(f32).reshape(H_KV, 16, 64).repeat_interleave(GQA, dim=0)
        ).reshape(H_Q, 64)
      ),
      fidelity=2,
      narrow=True,
      probe=True,
      tol=1e-5,
      samples=8,
    )
    self.assertEqual(res_lane.verdict, PROBED_OK)

    # 80-core K-split O-proj (K=H_Q*HD=6144 = 384 tiles split 8 ways across core.x=0..7) + noc.gather + residual
    attn_t = H_Q * HD_T  # 384

    @kernel(cores=80)
    def k_o_proj_ksplit(x: Row[bf16, attn_t], W: Tile[bfp8, 10, attn_t, 4], res: Row[f32, 10, 4]):
      out = dram.alloc((10, 4), f32, face=1)
      k0 = core.x * 48
      part = fold(
        48,
        dst.zeros((4,), face=1),
        lambda k, a: fpu.mvmul(a, unpack.b(noc.read(x[k0 + k])), unpack.a(noc.read(W[core.y, k0 + k])), fidelity=2),
      )
      g = noc.gather(pack(part), root=(0, core.y), at=core.x, count=8)
      with on(core.x == 0):
        tot = fold(8, dst.zeros((4,), face=1), lambda i, acc: acc + unpack.dst(g[i]))
        out[core.id] = pack(tot + unpack.dst(noc.read(res[core.id])))
      return out

    _emit_ok(k_o_proj_ksplit)
    res_o = check(
      k_o_proj_ksplit,
      lambda x, W, res: (x.cast(f32).reshape(1, H_Q * HD) @ W.cast(f32).permute(1, 0, 2).reshape(H_Q * HD, 10 * 64)).reshape(10, 64) + res,
      fidelity=2,
    )
    self.assertEqual(res_o.verdict, EQUAL)


class TestQwen38GDNBlocks(unittest.TestCase):
  def test_gdn_conv4_silu_decode_10240(self):
    # Full Qwen 3.8 GDN causal 4-tap depthwise conv1d + SiLU (CONV_DIM=10240 = 160 blocks of 4, 80 cores)
    @kernel(cores=80)
    def k_gdn_conv4(cur: Row[f32, CONV_BLK, 4], st: Row[f32, 3, CONV_BLK, 4], w: Row[f32, 4, CONV_BLK, 4]):
      y_out = dram.alloc((CONV_BLK, 4), f32, face=1)
      st_out = dram.alloc((3, CONV_BLK, 4), f32, face=1)
      for blk in shard(CONV_BLK):
        s0, s1, s2 = noc.read(st[0, blk]), noc.read(st[1, blk]), noc.read(st[2, blk])
        c = noc.read(cur[blk])
        y = (
          unpack.dst(s0) * unpack.dst(noc.read(w[0, blk]))
          + unpack.dst(s1) * unpack.dst(noc.read(w[1, blk]))
          + unpack.dst(s2) * unpack.dst(noc.read(w[2, blk]))
          + unpack.dst(c) * unpack.dst(noc.read(w[3, blk]))
        )
        y_out[blk] = pack(silu(y))
        st_out[0, blk] = s1
        st_out[1, blk] = s2
        st_out[2, blk] = c
      return y_out, st_out

    _emit_ok(k_gdn_conv4)

    def ref_conv4(cur, st, w):
      y, sn = qwen.conv4_silu(cur.reshape(1, CONV_DIM), w.reshape(4, CONV_DIM), st.reshape(3, CONV_DIM))
      return y.reshape(CONV_BLK, 64), sn.reshape(3, CONV_BLK, 64)

    res = check(k_gdn_conv4, ref_conv4, probe=True, tol=1e-6)
    self.assertEqual(res.verdict, PROBED_OK)

  def test_gdn_decode_48heads_l2norm_recurrence_and_gated_rmsnorm(self):
    # Full Qwen 3.8 GDN decode: KH=16, VH=48, GDN_REP=3, KD=128, VD=128 (48 cores, 2-kernel @jit)
    @kernel(cores=VH)
    def k_gdn_state(S: Tile[f32, VH, VD_T, KD_T], q: Row[f32, KH, KD_T], k: Row[f32, KH, KD_T],
                    v: Row[f32, VH, VD_T], gates: Row[f32, VH]):
      S_out = dram.alloc((VH, VD_T, KD_T), f32)
      o_out = dram.alloc((VH, VD_T), f32, face=1)
      h = core.id
      kh = h // GDN_REP
      q_ss = fold(KD_T, dst.zeros((), face=1), lambda ki, a: a + sfpu.sum(unpack.dst(noc.read(q[kh, ki])) * unpack.dst(noc.read(q[kh, ki]))))
      q_inv_l1 = pack(rsqrt(q_ss + EPS) * (KD ** -0.5))
      k_ss = fold(KD_T, dst.zeros((), face=1), lambda ki, a: a + sfpu.sum(unpack.dst(noc.read(k[kh, ki])) * unpack.dst(noc.read(k[kh, ki]))))
      k_inv_l1 = pack(rsqrt(k_ss + EPS))

      g = unpack.dst(noc.read(gates[h]))
      b_v, a_v, aneg_v, dt_v = g.elem[0], g.elem[1], g.elem[2], g.elem[3]
      ad = a_v + dt_v
      sp = where(ad > 20.0, ad, log(1.0 + exp(ad)))
      decay_l1 = pack(exp(aneg_v * sp).bcast(rows))
      beta_l1 = pack(sigmoid(b_v).bcast(rows))

      for vi in loop(VD_T):
        def vp_step(ki, acc):
          st = unpack.dst(noc.read(S[h, vi, ki])) * unpack.dst(decay_l1)
          kn = (unpack.dst(noc.read(k[kh, ki])) * unpack.dst(k_inv_l1)).bcast(rows)
          return acc + sfpu.row_sum(st * kn)

        vp = fold(KD_T, dst.zeros(()), vp_step)
        v_bcast = pack(unpack.dst(noc.read(v[h, vi])).bcast(rows))
        delta_l1 = pack(unpack.dst(beta_l1) * (unpack.dst(v_bcast, T=True) - vp))
        for ki in loop(KD_T):
          st = unpack.dst(noc.read(S[h, vi, ki])) * unpack.dst(decay_l1)
          kn = (unpack.dst(noc.read(k[kh, ki])) * unpack.dst(k_inv_l1)).bcast(rows)
          S_out[h, vi, ki] = pack(st + unpack.dst(delta_l1) * kn)

        def o_step(ki, acc):
          st = unpack.dst(noc.read(S[h, vi, ki])) * unpack.dst(decay_l1)
          kn = (unpack.dst(noc.read(k[kh, ki])) * unpack.dst(k_inv_l1)).bcast(rows)
          qn = (unpack.dst(noc.read(q[kh, ki])) * unpack.dst(q_inv_l1)).bcast(rows)
          return acc + sfpu.row_sum((st + unpack.dst(delta_l1) * kn) * qn)

        o_col = pack(fold(KD_T, dst.zeros(()), o_step))
        o_out[h, vi] = pack(sfpu.sum(unpack.dst(o_col, T=True), over=rows) * (1.0 / 16.0))
      return S_out, o_out

    @kernel(cores=VH)
    def k_gdn_gated_rms(o_raw: Row[f32, VH, VD_T], z: Row[f32, VH, VD_T], gdn_norm: Row[f32, VD_T]):
      out = dram.alloc((VH, VD_T), bf16, face=1)
      h = core.id
      ss = fold(VD_T, dst.zeros((), face=1), lambda vi, a: a + sfpu.sum(unpack.dst(noc.read(o_raw[h, vi])) * unpack.dst(noc.read(o_raw[h, vi]))))
      inv_l1 = pack(rsqrt(ss * (1.0 / VD) + EPS))
      for vi in loop(VD_T):
        ov = unpack.dst(noc.read(o_raw[h, vi])) * unpack.dst(inv_l1) * unpack.dst(noc.read(gdn_norm[vi]))
        out[h, vi] = pack(ov * silu(unpack.dst(noc.read(z[h, vi]))), dtype=bf16)
      return out

    _emit_ok(k_gdn_state)
    _emit_ok(k_gdn_gated_rms)

    @jit
    def gdn_decode_jit(S, q, k, v, z, gates, gdn_norm):
      S_next, o_raw = k_gdn_state(S, q, k, v, gates)
      return S_next, k_gdn_gated_rms(o_raw, z, gdn_norm)

    def ref_gdn(S, q, k, v, z, gates, gdn_norm):
      S_next, o = qwen.gdn_step(S, q, k, v, gates[:, 0, 0], gates[:, 0, 1], gates[:, 0, 2], gates[:, 0, 3])
      return S_next, qwen.rms(o, gdn_norm.reshape(1, VD)) * z.silu()

    rng = np.random.default_rng(7)
    g_np = rng.standard_normal((VH, 1, 16)).astype(np.float32) * 0.5
    g_np[:, 0, 2] = -np.abs(g_np[:, 0, 2]) - 0.1
    bufs = (
      Buffer((VH, VD_T, KD_T), f32),
      Buffer((KH, KD_T), f32, face=1),
      Buffer((KH, KD_T), f32, face=1),
      Buffer((VH, VD_T), f32, face=1),
      Buffer((VH, VD_T), f32, face=1),
      Buffer((VH,), f32, face=1),
      Buffer((VD_T,), f32, face=1),
    )
    data = {
      0: rng.standard_normal((VH, VD, KD)).astype(np.float32) * 0.2,
      1: rng.standard_normal((KH, KD)).astype(np.float32),
      2: rng.standard_normal((KH, KD)).astype(np.float32),
      3: rng.standard_normal((VH, VD)).astype(np.float32),
      4: rng.standard_normal((VH, VD)).astype(np.float32),
      5: g_np,
      6: rng.standard_normal((1, VD)).astype(np.float32),
    }

    # Unbudgeted TF32 transpose via SrcA is caught by precision audit
    with self.assertRaisesRegex(ValueError, r"(?s)PRECISION.*tf32_trunc"):
      check(gdn_decode_jit, ref_gdn, *bufs, probe=True, tol=1e-5, samples=4, data=data)
    res = check(gdn_decode_jit, ref_gdn, *bufs, tf32=True, probe=True, tol=1e-5, samples=6, data=data)
    self.assertEqual(res.verdict, PROBED_OK)


class TestQwen38FullComposedLayers(unittest.TestCase):
  def test_full_gdn_decode_layer_jit(self):
    """End-to-end 10-kernel Qwen 3.8 Gated DeltaNet decode layer via @jit verified against `qwen.gdn_decode_layer`."""
    LD, LDT = 128, 8
    LKH, LVH, LKD, LVD = 2, 4, 32, 32
    LKDT, LVDT = 2, 2
    LCONV = 2 * LKH * LKD + LVH * LVD  # 256 = 16 tiles = 4 blocks of 4
    LCONVT = LCONV // 16               # 16
    LF, LFT = 256, 16

    @kernel(cores=4)
    def k_rms_c(x: Row[f32, 4, 2], w: Row[f32, 4, 2]):
      out = dram.alloc((LDT,), bf16, face=1)
      c = core.id
      ss = sfpu.sum(unpack.dst(noc.read(x[c])) * unpack.dst(noc.read(x[c])))
      g = noc.gather(pack(ss), root=(0, 0), at=c, count=4)
      inv_l1 = pack(rsqrt(fold(4, dst.zeros((), face=1), lambda i, a: a + unpack.dst(g[i])) * (1.0 / LD) + EPS))
      inv = unpack.dst(noc.broadcast(inv_l1, group=all_cores(root=(0, 0))))
      out[c * 2 : c * 2 + 2] = pack(unpack.dst(noc.read(x[c])) * inv * (unpack.dst(noc.read(w[c])) + 1.0), dtype=bf16)
      return out

    @kernel(cores=8)
    def k_in_qkv(x: Row[bf16, LDT], W: Tile[bfp8, 8, LDT, 2]):
      # Outputs 8 heads of 2 tiles = 16 tiles = CONV_DIM (2 Q + 2 K + 4 V)
      out = dram.alloc((8, 2), f32, face=1)
      h = core.id
      out[h] = pack(fold(LDT, dst.zeros((2,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(noc.read(x[k])), unpack.a(noc.read(W[h, k])), fidelity=2)))
      return out

    @kernel(cores=4)
    def k_in_z(x: Row[bf16, LDT], W: Tile[bfp8, LVH, LDT, LVDT]):
      out = dram.alloc((LVH, LVDT), f32, face=1)
      h = core.id
      out[h] = pack(fold(LDT, dst.zeros((LVDT,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(noc.read(x[k])), unpack.a(noc.read(W[h, k])), fidelity=2)))
      return out

    @kernel(cores=2)
    def k_in_ba(x: Row[bf16, LDT], W: Tile[bf16, 2, LDT, 1]):
      # core 0 -> b_in (first 4 lanes), core 1 -> a_in (first 4 lanes)
      out = dram.alloc((2,), f32, face=1)
      c = core.id
      out[c] = pack(fold(LDT, dst.zeros((), face=1), lambda k, a: fpu.mvmul(a, unpack.b(noc.read(x[k])), unpack.a(noc.read(W[c, k])))))
      return out

    @kernel(cores=8)
    def k_conv4(cur: Row[f32, 8, 2], st: Row[f32, 3, 8, 2], w: Row[f32, 4, 8, 2]):
      y_out = dram.alloc((8, 2), f32, face=1)
      st_out = dram.alloc((3, 8, 2), f32, face=1)
      h = core.id
      s0, s1, s2, c = noc.read(st[0, h]), noc.read(st[1, h]), noc.read(st[2, h]), noc.read(cur[h])
      y = (
        unpack.dst(s0) * unpack.dst(noc.read(w[0, h]))
        + unpack.dst(s1) * unpack.dst(noc.read(w[1, h]))
        + unpack.dst(s2) * unpack.dst(noc.read(w[2, h]))
        + unpack.dst(c) * unpack.dst(noc.read(w[3, h]))
      )
      y_out[h] = pack(silu(y))
      st_out[0, h] = s1
      st_out[1, h] = s2
      st_out[2, h] = c
      return y_out, st_out

    @kernel(cores=LVH)
    def k_gdn_step_layer(S: Tile[f32, LVH, LVDT, LKDT], qkv: Row[f32, 8, 2], ba: Row[f32, 2],
                         A_neg: Row[f32, LVH], dt_bias: Row[f32, LVH]):
      S_out = dram.alloc((LVH, LVDT, LKDT), f32)
      o_out = dram.alloc((LVH, LVDT), f32, face=1)
      h = core.id
      kh = h // 2
      q_ss = fold(LKDT, dst.zeros((), face=1), lambda ki, a: a + sfpu.sum(unpack.dst(noc.read(qkv[kh, ki])) * unpack.dst(noc.read(qkv[kh, ki]))))
      q_inv_l1 = pack(rsqrt(q_ss + EPS) * (LKD ** -0.5))
      k_ss = fold(LKDT, dst.zeros((), face=1), lambda ki, a: a + sfpu.sum(unpack.dst(noc.read(qkv[LKH + kh, ki])) * unpack.dst(noc.read(qkv[LKH + kh, ki]))))
      k_inv_l1 = pack(rsqrt(k_ss + EPS))

      b_row = unpack.dst(noc.read(ba[0]))
      a_row = unpack.dst(noc.read(ba[1]))
      b_v = cond(h < 2, lambda: cond(h == 0, lambda: b_row.elem[0], lambda: b_row.elem[1]),
                 lambda: cond(h == 2, lambda: b_row.elem[2], lambda: b_row.elem[3]))
      a_v = cond(h < 2, lambda: cond(h == 0, lambda: a_row.elem[0], lambda: a_row.elem[1]),
                 lambda: cond(h == 2, lambda: a_row.elem[2], lambda: a_row.elem[3]))
      ad = a_v + unpack.dst(noc.read(dt_bias[h])).elem[0]
      sp = where(ad > 20.0, ad, log(1.0 + exp(ad)))
      decay_l1 = pack(exp(unpack.dst(noc.read(A_neg[h])).elem[0] * sp).bcast(rows))
      beta_l1 = pack(sigmoid(b_v).bcast(rows))

      for vi in loop(LVDT):
        def vp_step(ki, acc):
          st = unpack.dst(noc.read(S[h, vi, ki])) * unpack.dst(decay_l1)
          kn = (unpack.dst(noc.read(qkv[LKH + kh, ki])) * unpack.dst(k_inv_l1)).bcast(rows)
          return acc + sfpu.row_sum(st * kn)

        vp = fold(LKDT, dst.zeros(()), vp_step)
        v_bcast = pack(unpack.dst(noc.read(qkv[2 * LKH + h, vi])).bcast(rows))
        delta_l1 = pack(unpack.dst(beta_l1) * (unpack.dst(v_bcast, T=True) - vp))
        for ki in loop(LKDT):
          st = unpack.dst(noc.read(S[h, vi, ki])) * unpack.dst(decay_l1)
          kn = (unpack.dst(noc.read(qkv[LKH + kh, ki])) * unpack.dst(k_inv_l1)).bcast(rows)
          S_out[h, vi, ki] = pack(st + unpack.dst(delta_l1) * kn)

        def o_step(ki, acc):
          st = unpack.dst(noc.read(S[h, vi, ki])) * unpack.dst(decay_l1)
          kn = (unpack.dst(noc.read(qkv[LKH + kh, ki])) * unpack.dst(k_inv_l1)).bcast(rows)
          qn = (unpack.dst(noc.read(qkv[kh, ki])) * unpack.dst(q_inv_l1)).bcast(rows)
          return acc + sfpu.row_sum((st + unpack.dst(delta_l1) * kn) * qn)

        o_col = pack(fold(LKDT, dst.zeros(()), o_step))
        o_out[h, vi] = pack(sfpu.sum(unpack.dst(o_col, T=True), over=rows) * (1.0 / 16.0))
      return S_out, o_out

    @kernel(cores=LVH)
    def k_gated_rms(o_raw: Row[f32, LVH, LVDT], z: Row[f32, LVH, LVDT], gdn_norm: Row[f32, LVDT]):
      out = dram.alloc((LVH, LVDT), bf16, face=1)
      h = core.id
      ov = unpack.dst(noc.read(o_raw[h]))
      inv = rsqrt(sfpu.sum(ov * ov) * (1.0 / LVD) + EPS)
      out[h] = pack(ov * inv * unpack.dst(noc.read(gdn_norm)) * silu(unpack.dst(noc.read(z[h]))), dtype=bf16)
      return out

    @kernel(cores=4)
    def k_out_proj(o_norm: Row[bf16, LVH, LVDT], W_out: Tile[bfp8, 4, LDT, 2], res: Row[f32, 4, 2]):
      out = dram.alloc((4, 2), f32, face=1)
      c = core.id
      y = fold(LDT, dst.zeros((2,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(noc.read(o_norm[k // 2, k % 2])), unpack.a(noc.read(W_out[c, k])), fidelity=2))
      out[c] = pack(y + unpack.dst(noc.read(res[c])))
      return out

    @kernel(cores=4)
    def k_mlp_gu(x: Row[bf16, LDT], wg: Tile[bfp4, 4, LDT, 4], wu: Tile[bfp4, 4, LDT, 4]):
      out = dram.alloc((4, 4), bf16, face=1)
      c = core.id
      g, u = fold(
        LDT,
        (dst.zeros((4,), face=1), dst.zeros((4,), face=1)),
        lambda k, g, u: (
          fpu.mvmul(g, unpack.b(noc.read(x[k])), unpack.a(noc.read(wg[c, k])), fidelity=1),
          fpu.mvmul(u, unpack.b(noc.read(x[k])), unpack.a(noc.read(wu[c, k])), fidelity=1),
        ),
      )
      out[c] = pack(silu(g) * u, dtype=bf16)
      return out

    @kernel(cores=4)
    def k_mlp_down(act: Row[bf16, 4, 4], wd: Tile[bfp8, 4, LFT, 2], res: Row[f32, 4, 2]):
      out = dram.alloc((4, 2), f32, face=1)
      c = core.id
      y = fold(LFT, dst.zeros((2,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(noc.read(act[k // 4, k % 4])), unpack.a(noc.read(wd[c, k])), fidelity=2))
      out[c] = pack(y + unpack.dst(noc.read(res[c])))
      return out

    for k in (k_rms_c, k_in_qkv, k_in_z, k_in_ba, k_conv4, k_gdn_step_layer, k_gated_rms, k_out_proj, k_mlp_gu, k_mlp_down):
      _emit_ok(k)

    @jit
    def gdn_decode_layer_jit(x, conv_state, S, in_norm, w_qkv, w_z, w_ba, conv_w, A_neg, dt_bias,
                             gdn_norm, w_out, post_norm, wg, wu, wd):
      h = k_rms_c(x, in_norm)
      qkv_cur = k_in_qkv(h, w_qkv)
      z = k_in_z(h, w_z)
      ba = k_in_ba(h, w_ba)
      qkv_y, conv_next = k_conv4(qkv_cur, conv_state, conv_w)
      S_next, o_raw = k_gdn_step_layer(S, qkv_y, ba, A_neg, dt_bias)
      o_norm = k_gated_rms(o_raw, z, gdn_norm)
      x1 = k_out_proj(o_norm, w_out, x)
      h2 = k_rms_c(x1, post_norm)
      act = k_mlp_gu(h2, wg, wu)
      x2 = k_mlp_down(act, wd, x1)
      return x2, conv_next, S_next

    def ref_gdn_layer(x, conv_state, S, in_norm, w_qkv, w_z, w_ba, conv_w, A_neg, dt_bias,
                      gdn_norm, w_out, post_norm, wg, wu, wd):
      wqkv_m = w_qkv.cast(f32).permute(1, 0, 2).reshape(LD, LCONV)
      wz_m = w_z.cast(f32).permute(1, 0, 2).reshape(LD, LVH * LVD)
      wb_m = w_ba[0, :, :LVH].cast(f32)
      wa_m = w_ba[1, :, :LVH].cast(f32)
      wout_m = w_out.cast(f32).permute(1, 0, 2).reshape(LVH * LVD, LD)
      wg_m = wg.cast(f32).permute(1, 0, 2).reshape(LD, LF)
      wu_m = wu.cast(f32).permute(1, 0, 2).reshape(LD, LF)
      wd_m = wd.cast(f32).permute(1, 0, 2).reshape(LF, LD)
      x_out, conv_out, S_out = qwen.gdn_decode_layer.__wrapped__(
        x.reshape(1, LD), conv_state.reshape(3, LCONV), S,
        in_norm.reshape(LD), wqkv_m, wz_m, wb_m, wa_m, conv_w.reshape(4, LCONV),
        A_neg[:, 0, 0], dt_bias[:, 0, 0], gdn_norm.reshape(LVD), wout_m,
        post_norm.reshape(LD), wg_m, wu_m, wd_m,
      )
      return x_out.reshape(4, 32), conv_out.reshape(3, 8, 32), S_out

    rng = np.random.default_rng(101)
    aneg_np = np.zeros((LVH, 1, 16), dtype=np.float32)
    aneg_np[:, 0, 0] = -np.abs(rng.standard_normal(LVH).astype(np.float32)) - 0.1
    dt_np = np.zeros((LVH, 1, 16), dtype=np.float32)
    dt_np[:, 0, 0] = rng.standard_normal(LVH).astype(np.float32) * 0.3

    bufs = (
      Buffer((4, 2), f32, face=1),
      Buffer((3, 8, 2), f32, face=1),
      Buffer((LVH, LVDT, LKDT), f32),
      Buffer((4, 2), f32, face=1),
      Buffer((8, LDT, 2), bfp8),
      Buffer((LVH, LDT, LVDT), bfp8),
      Buffer((2, LDT, 1), bf16),
      Buffer((4, 8, 2), f32, face=1),
      Buffer((LVH,), f32, face=1),
      Buffer((LVH,), f32, face=1),
      Buffer((LVDT,), f32, face=1),
      Buffer((4, LDT, 2), bfp8),
      Buffer((4, 2), f32, face=1),
      Buffer((4, LDT, 4), bfp4),
      Buffer((4, LDT, 4), bfp4),
      Buffer((4, LFT, 2), bfp8),
    )
    data = {
      0: rng.standard_normal((4, 32)).astype(np.float32) * 0.5,
      1: rng.standard_normal((3, 8, 32)).astype(np.float32) * 0.3,
      2: rng.standard_normal((LVH, LVD, LKD)).astype(np.float32) * 0.2,
      3: rng.standard_normal((4, 32)).astype(np.float32) * 0.5,
      4: rng.standard_normal((8, LD, 32)).astype(np.float32) * 0.2,
      5: rng.standard_normal((LVH, LD, LVD)).astype(np.float32) * 0.2,
      6: rng.standard_normal((2, LD, 16)).astype(np.float32) * 0.2,
      7: rng.standard_normal((4, 8, 32)).astype(np.float32) * 0.3,
      8: aneg_np,
      9: dt_np,
      10: rng.standard_normal((1, LVD)).astype(np.float32),
      11: rng.standard_normal((4, LD, 32)).astype(np.float32) * 0.2,
      12: rng.standard_normal((4, 32)).astype(np.float32) * 0.5,
      13: rng.standard_normal((4, LD, 64)).astype(np.float32) * 0.2,
      14: rng.standard_normal((4, LD, 64)).astype(np.float32) * 0.2,
      15: rng.standard_normal((4, LF, 32)).astype(np.float32) * 0.2,
    }

    res = check(
      gdn_decode_layer_jit, ref_gdn_layer, *bufs,
      fidelity=2, tf32=True, narrow=True, probe=True, tol=1e-5, samples=6, data=data,
    )
    self.assertEqual(res.verdict, PROBED_OK)
    self.assertEqual(len(res.trace.kernels), 11)

    # Soundness: dropping `silu(z)` in GDN gated RMSNorm is caught immediately
    @kernel(cores=LVH)
    def k_gated_rms_no_z(o_raw: Row[f32, LVH, LVDT], z: Row[f32, LVH, LVDT], gdn_norm: Row[f32, LVDT]):
      out = dram.alloc((LVH, LVDT), bf16, face=1)
      h = core.id
      ov = unpack.dst(noc.read(o_raw[h]))
      inv = rsqrt(sfpu.sum(ov * ov) * (1.0 / LVD) + EPS)
      out[h] = pack(ov * inv * unpack.dst(noc.read(gdn_norm)), dtype=bf16)  # bug: missing silu(z)!
      return out

    @jit
    def buggy_gdn_layer(x, conv_state, S, in_norm, w_qkv, w_z, w_ba, conv_w, A_neg, dt_bias,
                        gdn_norm, w_out, post_norm, wg, wu, wd):
      h = k_rms_c(x, in_norm)
      qkv_cur = k_in_qkv(h, w_qkv)
      z = k_in_z(h, w_z)
      ba = k_in_ba(h, w_ba)
      qkv_y, conv_next = k_conv4(qkv_cur, conv_state, conv_w)
      S_next, o_raw = k_gdn_step_layer(S, qkv_y, ba, A_neg, dt_bias)
      o_norm = k_gated_rms_no_z(o_raw, z, gdn_norm)
      x1 = k_out_proj(o_norm, w_out, x)
      h2 = k_rms_c(x1, post_norm)
      act = k_mlp_gu(h2, wg, wu)
      x2 = k_mlp_down(act, wd, x1)
      return x2, conv_next, S_next

    with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
      check(
        buggy_gdn_layer, ref_gdn_layer, *bufs,
        fidelity=2, tf32=True, narrow=True, probe=True, tol=1e-5, samples=4, data=data,
      )

  def test_full_attn_decode_layer_jit(self):
    """End-to-end 9-kernel Qwen 3.8 Full-Attention decode layer via @jit verified against `qwen.full_attn_decode_layer`."""
    LD, LDT = 128, 8
    LH_Q, LH_KV, LHD, LHDT = 2, 1, 64, 4  # GQA-2, HD=64 (4 tiles: partial RoPE on first 32 dims = 2 tiles, pass-through 2 tiles!)
    LROPE_HALF_T = 1                      # 16 dims each half -> 32 rotated dims, 32 pass-through dims
    LF, LFT = 256, 16
    LBLK, LCTX = 2, 32
    NQKVG = 2 * LH_Q + 2 * LH_KV          # 6 heads: [0..1]=Q, [2..3]=Gate, [4]=K, [5]=V

    @kernel(cores=4)
    def k_rms_c(x: Row[f32, 4, 2], w: Row[f32, 4, 2]):
      out = dram.alloc((LDT,), bf16, face=1)
      c = core.id
      ss = sfpu.sum(unpack.dst(noc.read(x[c])) * unpack.dst(noc.read(x[c])))
      g = noc.gather(pack(ss), root=(0, 0), at=c, count=4)
      inv_l1 = pack(rsqrt(fold(4, dst.zeros((), face=1), lambda i, a: a + unpack.dst(g[i])) * (1.0 / LD) + EPS))
      inv = unpack.dst(noc.broadcast(inv_l1, group=all_cores(root=(0, 0))))
      out[c * 2 : c * 2 + 2] = pack(unpack.dst(noc.read(x[c])) * inv * (unpack.dst(noc.read(w[c])) + 1.0), dtype=bf16)
      return out

    @kernel(cores=NQKVG)
    def k_qkvg(x: Row[bf16, LDT], W: Tile[bfp8, NQKVG, LDT, LHDT]):
      out = dram.alloc((NQKVG, LHDT), f32, face=1)
      h = core.id
      out[h] = pack(fold(LDT, dst.zeros((LHDT,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(noc.read(x[k])), unpack.a(noc.read(W[h, k])), fidelity=2)))
      return out

    @kernel(cores=LH_Q + LH_KV)
    def k_qk_centered_partial_rope(qkvg: Row[f32, NQKVG, LHDT], q_norm: Row[f32, LHDT], k_norm: Row[f32, LHDT],
                                   cos_tab: Row[f32, LCTX, LROPE_HALF_T], sin_tab: Row[f32, LCTX, LROPE_HALF_T], pos: i32[0:LCTX]):
      # Cores 0..1 = Q (qkvg[0..1]), Core 2 = K (qkvg[4]); outputs contiguous (3, 4) bf16
      out = dram.alloc((LH_Q + LH_KV, LHDT), bf16, face=1)
      h = core.id
      src_h = where(h < LH_Q, h, 2 * LH_Q)
      x0 = unpack.dst(noc.read(qkvg[src_h, 0]))
      x1 = unpack.dst(noc.read(qkvg[src_h, 1]))
      x2 = unpack.dst(noc.read(qkvg[src_h, 2]))
      x3 = unpack.dst(noc.read(qkvg[src_h, 3]))
      ss = sfpu.sum(x0 * x0) + sfpu.sum(x1 * x1) + sfpu.sum(x2 * x2) + sfpu.sum(x3 * x3)
      inv_l1 = pack(rsqrt(ss * (1.0 / LHD) + EPS))
      inv = unpack.dst(inv_l1)
      w0 = cond(h < LH_Q, lambda: unpack.dst(noc.read(q_norm[0])) + 1.0, lambda: unpack.dst(noc.read(k_norm[0])) + 1.0)
      w1 = cond(h < LH_Q, lambda: unpack.dst(noc.read(q_norm[1])) + 1.0, lambda: unpack.dst(noc.read(k_norm[1])) + 1.0)
      w2 = cond(h < LH_Q, lambda: unpack.dst(noc.read(q_norm[2])) + 1.0, lambda: unpack.dst(noc.read(k_norm[2])) + 1.0)
      w3 = cond(h < LH_Q, lambda: unpack.dst(noc.read(q_norm[3])) + 1.0, lambda: unpack.dst(noc.read(k_norm[3])) + 1.0)
      n0, n1 = x0 * inv * w0, x1 * inv * w1
      cs, sn = unpack.dst(noc.read(cos_tab[pos, 0])), unpack.dst(noc.read(sin_tab[pos, 0]))
      r0 = pack(n0 * cs - n1 * sn, dtype=bf16)
      r1 = pack(n1 * cs + n0 * sn, dtype=bf16)
      p2 = pack(x2 * inv * w2, dtype=bf16)
      p3 = pack(x3 * inv * w3, dtype=bf16)
      out[h] = pack(dst.stack((unpack.dst(r0), unpack.dst(r1), unpack.dst(p2), unpack.dst(p3))), dtype=bf16)
      return out

    @kernel(cores=LH_KV * LBLK)
    def k_kv_update(k_cache: Tile[bf16, LH_KV * LBLK, LHDT], v_cache: Tile[bf16, LH_KV * LBLK, LHDT],
                    qk_rot: Row[bf16, LH_Q + LH_KV, LHDT], qkvg: Row[f32, NQKVG, LHDT],
                    row_mask_tab: Tile[f32, 17], pos: i32[0:LCTX]):
      kn_out = dram.alloc((LH_KV * LBLK, LHDT), bf16)
      vn_out = dram.alloc((LH_KV * LBLK, LHDT), bf16)
      blk = core.id
      rel = pos - blk * 16
      midx = where((rel >= 0) & (rel < 16), rel.clamp(0, 15), 16)
      m = unpack.dst(noc.read(row_mask_tab[midx]))
      kn = unpack.dst(noc.read(qk_rot[LH_Q])).bcast(rows)
      vn = unpack.dst(noc.read(qkvg[2 * LH_Q + LH_KV])).bcast(rows)
      kn_out[blk] = pack(unpack.dst(noc.read(k_cache[blk])) * (1.0 - m) + kn * m, dtype=bf16)
      vn_out[blk] = pack(unpack.dst(noc.read(v_cache[blk])) * (1.0 - m) + vn * m, dtype=bf16)
      return kn_out, vn_out

    @kernel(cores=LH_Q)
    def k_gqa_gated(qk_rot: Row[bf16, LH_Q + LH_KV, LHDT], qkvg: Row[f32, NQKVG, LHDT],
                    k_cache: Tile[bf16, LH_KV * LBLK, LHDT], v_cache: Tile[bf16, LH_KV * LBLK, LHDT],
                    mask_tab: Row[f32, 17], pos: i32[0:LCTX]):
      out = dram.alloc((LH_Q, LHDT), bf16, face=1)
      qh = core.id
      qb = noc.read(qk_rot[qh])

      def step(blk, m, l, o):
        dot = fold(LHDT, dst.zeros((), face=1), lambda d, a: fpu.mvmul(a, unpack.b(qb[d]), unpack.a(noc.read(k_cache[blk, d]), T=True), fidelity=2))
        rem = (pos + 1 - blk * 16).clamp(0, 16)
        s = dot * (LHD ** -0.5) + unpack.dst(noc.read(mask_tab[rem]))
        peak = sfpu.maximum(m, sfpu.max(s, over=cols))
        alpha, prob = exp(m - peak), exp(s - peak)
        l_next = l * alpha + sfpu.sum(prob, over=cols)
        pb = unpack.b(pack(prob, dtype=bf16))
        o_next = fpu.mvmul(o * alpha, pb, unpack.a(noc.read(v_cache[blk])), fidelity=2)
        return peak, l_next, o_next

      _, l, o = fold(LBLK, (dst.zeros((), face=1) + (-1e30), dst.zeros((), face=1), dst.zeros((LHDT,), face=1)), step)
      g_v = unpack.dst(noc.read(qkvg[LH_Q + qh]))
      out[qh] = pack((o / l) * sigmoid(g_v), dtype=bf16)
      return out

    @kernel(cores=4)
    def k_o_proj(attn: Row[bf16, LH_Q, LHDT], W_o: Tile[bfp8, 4, LDT, 2], res: Row[f32, 4, 2]):
      out = dram.alloc((4, 2), f32, face=1)
      c = core.id
      y = fold(LDT, dst.zeros((2,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(noc.read(attn[k // 4, k % 4])), unpack.a(noc.read(W_o[c, k])), fidelity=2))
      out[c] = pack(y + unpack.dst(noc.read(res[c])))
      return out

    @kernel(cores=4)
    def k_mlp_gu(x: Row[bf16, LDT], wg: Tile[bfp4, 4, LDT, 4], wu: Tile[bfp4, 4, LDT, 4]):
      out = dram.alloc((4, 4), bf16, face=1)
      c = core.id
      g, u = fold(
        LDT,
        (dst.zeros((4,), face=1), dst.zeros((4,), face=1)),
        lambda k, g, u: (
          fpu.mvmul(g, unpack.b(noc.read(x[k])), unpack.a(noc.read(wg[c, k])), fidelity=1),
          fpu.mvmul(u, unpack.b(noc.read(x[k])), unpack.a(noc.read(wu[c, k])), fidelity=1),
        ),
      )
      out[c] = pack(silu(g) * u, dtype=bf16)
      return out

    @kernel(cores=4)
    def k_mlp_down(act: Row[bf16, 4, 4], wd: Tile[bfp8, 4, LFT, 2], res: Row[f32, 4, 2]):
      out = dram.alloc((4, 2), f32, face=1)
      c = core.id
      y = fold(LFT, dst.zeros((2,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(noc.read(act[k // 4, k % 4])), unpack.a(noc.read(wd[c, k])), fidelity=2))
      out[c] = pack(y + unpack.dst(noc.read(res[c])))
      return out

    for k in (k_rms_c, k_qkvg, k_qk_centered_partial_rope, k_kv_update, k_gqa_gated, k_o_proj, k_mlp_gu, k_mlp_down):
      _emit_ok(k)

    @jit
    def full_attn_decode_layer_jit(x, in_norm, w_qkvg, q_norm, k_norm, w_o, post_norm, wg, wu, wd,
                                   k_cache, v_cache, cos_tab, sin_tab, mask_tab, row_mask_tab, pos):
      h = k_rms_c(x, in_norm)
      qkvg = k_qkvg(h, w_qkvg)
      qk_rot = k_qk_centered_partial_rope(qkvg, q_norm, k_norm, cos_tab, sin_tab, pos)
      k_next, v_next = k_kv_update(k_cache, v_cache, qk_rot, qkvg, row_mask_tab, pos)
      attn = k_gqa_gated(qk_rot, qkvg, k_next, v_next, mask_tab, pos)
      x1 = k_o_proj(attn, w_o, x)
      h2 = k_rms_c(x1, post_norm)
      act = k_mlp_gu(h2, wg, wu)
      x2 = k_mlp_down(act, wd, x1)
      return x2, k_next, v_next

    rng = np.random.default_rng(42)
    pos_val = 19
    bufs = (
      Buffer((4, 2), f32, face=1),
      Buffer((4, 2), f32, face=1),
      Buffer((NQKVG, LDT, LHDT), bfp8),
      Buffer((LHDT,), f32, face=1),
      Buffer((LHDT,), f32, face=1),
      Buffer((4, LDT, 2), bfp8),
      Buffer((4, 2), f32, face=1),
      Buffer((4, LDT, 4), bfp4),
      Buffer((4, LDT, 4), bfp4),
      Buffer((4, LFT, 2), bfp8),
      Buffer((LH_KV * LBLK, LHDT), bf16),
      Buffer((LH_KV * LBLK, LHDT), bf16),
      Buffer((LCTX, LROPE_HALF_T), f32, face=1),
      Buffer((LCTX, LROPE_HALF_T), f32, face=1),
      Buffer((17,), f32, face=1),
      Buffer((17,), f32),
    )

    def ref_full_attn(x, in_norm, w_qkvg, q_norm, k_norm, w_o, post_norm, wg, wu, wd,
                      k_cache, v_cache, cos_tab, sin_tab, mask_tab, row_mask_tab):
      wq = w_qkvg[:2].cast(f32).permute(1, 0, 2).reshape(LD, LH_Q * LHD)
      wg_a = w_qkvg[2:4].cast(f32).permute(1, 0, 2).reshape(LD, LH_Q * LHD)
      wk = w_qkvg[4:5].cast(f32).permute(1, 0, 2).reshape(LD, LH_KV * LHD)
      wv = w_qkvg[5:6].cast(f32).permute(1, 0, 2).reshape(LD, LH_KV * LHD)
      wo = w_o.cast(f32).permute(1, 0, 2).reshape(LH_Q * LHD, LD)
      wgf = wg.cast(f32).permute(1, 0, 2).reshape(LD, LF)
      wuf = wu.cast(f32).permute(1, 0, 2).reshape(LD, LF)
      wdf = wd.cast(f32).permute(1, 0, 2).reshape(LF, LD)
      kc = k_cache.cast(f32).reshape(LH_KV, LCTX, LHD).transpose(0, 1)
      vc = v_cache.cast(f32).reshape(LH_KV, LCTX, LHD).transpose(0, 1)
      x_out, k_out, v_out = qwen.full_attn_decode_layer.__wrapped__(
        x.reshape(1, LD), Tensor(pos_val, dtype=i32), kc, vc,
        in_norm.reshape(LD), wq, wg_a, wk, wv, q_norm.reshape(LHD), k_norm.reshape(LHD),
        wo, post_norm.reshape(LD), wgf, wuf, wdf,
        cos_tab[pos_val].reshape(16), sin_tab[pos_val].reshape(16),
      )
      return (
        x_out.reshape(4, 32),
        k_out.transpose(0, 1).reshape(LH_KV * LBLK * 16, LHD),
        v_out.transpose(0, 1).reshape(LH_KV * LBLK * 16, LHD),
      )

    data = {
      0: rng.standard_normal((4, 32)).astype(np.float32) * 0.5,
      1: rng.standard_normal((4, 32)).astype(np.float32) * 0.5,
      2: rng.standard_normal((NQKVG, LD, LHD)).astype(np.float32) * 0.2,
      3: rng.standard_normal((LHDT, 1, 16)).astype(np.float32) * 0.5,
      4: rng.standard_normal((LHDT, 1, 16)).astype(np.float32) * 0.5,
      5: rng.standard_normal((4, LD, 32)).astype(np.float32) * 0.2,
      6: rng.standard_normal((4, 32)).astype(np.float32) * 0.5,
      7: rng.standard_normal((4, LD, 64)).astype(np.float32) * 0.2,
      8: rng.standard_normal((4, LD, 64)).astype(np.float32) * 0.2,
      9: rng.standard_normal((4, LF, 32)).astype(np.float32) * 0.2,
      10: rng.standard_normal((LH_KV * LBLK * 16, LHD)).astype(np.float32) * 0.5,
      11: rng.standard_normal((LH_KV * LBLK * 16, LHD)).astype(np.float32) * 0.5,
      12: np.cos(rng.uniform(-3.0, 3.0, size=(LCTX, 16))).astype(np.float32),
      13: np.sin(rng.uniform(-3.0, 3.0, size=(LCTX, 16))).astype(np.float32),
      14: _causal_mask_table(),
      15: _row_select_table(),
      "pos": pos_val,
    }

    res = check(
      full_attn_decode_layer_jit, ref_full_attn, *bufs, pos_val,
      fidelity=2, narrow=True, probe=True, tol=1e-5, samples=6, data=data,
    )
    self.assertEqual(res.verdict, PROBED_OK)
    self.assertEqual(len(res.trace.kernels), 9)

    # Soundness: dropping sigmoid(gate) in attention output is caught immediately
    @kernel(cores=LH_Q)
    def k_gqa_no_gate(qk_rot: Row[bf16, LH_Q + LH_KV, LHDT], qkvg: Row[f32, NQKVG, LHDT],
                      k_cache: Tile[bf16, LH_KV * LBLK, LHDT], v_cache: Tile[bf16, LH_KV * LBLK, LHDT],
                      mask_tab: Row[f32, 17], pos: i32[0:LCTX]):
      out = dram.alloc((LH_Q, LHDT), bf16, face=1)
      qh = core.id
      qb = noc.read(qk_rot[qh])

      def step(blk, m, l, o):
        dot = fold(LHDT, dst.zeros((), face=1), lambda d, a: fpu.mvmul(a, unpack.b(qb[d]), unpack.a(noc.read(k_cache[blk, d]), T=True), fidelity=2))
        rem = (pos + 1 - blk * 16).clamp(0, 16)
        s = dot * (LHD ** -0.5) + unpack.dst(noc.read(mask_tab[rem]))
        peak = sfpu.maximum(m, sfpu.max(s, over=cols))
        alpha, prob = exp(m - peak), exp(s - peak)
        l_next = l * alpha + sfpu.sum(prob, over=cols)
        pb = unpack.b(pack(prob, dtype=bf16))
        o_next = fpu.mvmul(o * alpha, pb, unpack.a(noc.read(v_cache[blk])), fidelity=2)
        return peak, l_next, o_next

      _, l, o = fold(LBLK, (dst.zeros((), face=1) + (-1e30), dst.zeros((), face=1), dst.zeros((LHDT,), face=1)), step)
      out[qh] = pack(o / l, dtype=bf16)  # bug: missing sigmoid(gate)!
      return out

    @jit
    def buggy_full_attn_layer(x, in_norm, w_qkvg, q_norm, k_norm, w_o, post_norm, wg, wu, wd,
                              k_cache, v_cache, cos_tab, sin_tab, mask_tab, row_mask_tab, pos):
      h = k_rms_c(x, in_norm)
      qkvg = k_qkvg(h, w_qkvg)
      qk_rot = k_qk_centered_partial_rope(qkvg, q_norm, k_norm, cos_tab, sin_tab, pos)
      k_next, v_next = k_kv_update(k_cache, v_cache, qk_rot, qkvg, row_mask_tab, pos)
      attn = k_gqa_no_gate(qk_rot, qkvg, k_next, v_next, mask_tab, pos)
      x1 = k_o_proj(attn, w_o, x)
      h2 = k_rms_c(x1, post_norm)
      act = k_mlp_gu(h2, wg, wu)
      x2 = k_mlp_down(act, wd, x1)
      return x2, k_next, v_next

    with self.assertRaisesRegex(ValueError, "DIFFERENT.*COUNTEREXAMPLE"):
      check(
        buggy_full_attn_layer, ref_full_attn, *bufs, pos_val,
        fidelity=2, narrow=True, probe=True, tol=1e-5, samples=4, data=data,
      )


if __name__ == "__main__":
  unittest.main()
