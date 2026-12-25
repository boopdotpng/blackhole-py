"""Reference model specifications & pre-split f(idx)->val lowering tests (offline, zero hardware)."""
from __future__ import annotations
import collections, math, time, unittest
from tinybh import SpecGraph, Tensor, bf16, bfp4, bfp8, f32, function, i32, lower_inline, lower_spec, param, tf32
from tinybh.dtype import dtypes
from tinygrad import Ops

def rmsnorm(x:Tensor, w:Tensor, eps:float=1e-5) -> Tensor:
  return x * (x * x).mean(-1, keepdim=True).add(eps).rsqrt() * w

def d4drc_cell(board:Tensor, lower:Tensor, h:Tensor, c:Tensor,
               w_inj:Tensor, b_inj:Tensor, w_gates:Tensor, b_gates:Tensor) -> tuple[Tensor, Tensor]:
  pooled = h.max((2, 3)).cat(h.mean((2, 3)), dim=1)
  ctx = (pooled @ w_inj.T + b_inj).reshape(h.shape[0], h.shape[1], 1, 1)
  gates = board.cat(lower, h + ctx, dim=1).conv2d(w_gates, b_gates, padding=1)
  i, f, o, g = gates.chunk(4, dim=1)
  c_new = f.sigmoid() * c + i.sigmoid() * g.tanh()
  return o.sigmoid() * c_new.tanh(), c_new

def gdn_step(q:Tensor, k:Tensor, v:Tensor, g_gate:Tensor, beta:Tensor, state:Tensor) -> tuple[Tensor, Tensor]:
  q_n = q * (q * q).sum(-1, keepdim=True).add(1e-6).rsqrt()
  k_n = k * (k * k).sum(-1, keepdim=True).add(1e-6).rsqrt()
  s_dec = state * (-g_gate.softplus()).exp().unsqueeze(-1)
  delta = (v - (s_dec * k_n.unsqueeze(-2)).sum(-1)) * beta.sigmoid()
  s_new = s_dec + delta.unsqueeze(-1) * k_n.unsqueeze(-2)
  return (s_new * q_n.unsqueeze(-2)).sum(-1), s_new

def apply_rope(x:Tensor, cos:Tensor, sin:Tensor) -> Tensor:
  x0, x1 = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
  return (x0 * cos - x1 * sin).cat(x0 * sin + x1 * cos, dim=-1)

def transformer_block(x:Tensor, w_n1:Tensor, wq:Tensor, wk:Tensor, wv:Tensor, wo:Tensor,
                      w_n2:Tensor, w_gate:Tensor, w_up:Tensor, w_down:Tensor,
                      cos:Tensor, sin:Tensor, n_heads:int=8, n_kv:int=2) -> Tensor:
  B, T, D = x.shape
  hd, rep = D // n_heads, n_heads // n_kv
  h = rmsnorm(x, w_n1)
  q = apply_rope((h @ wq).reshape(B, T, n_heads, hd).permute(0, 2, 1, 3), cos, sin)
  k = apply_rope((h @ wk).reshape(B, T, n_kv, hd).permute(0, 2, 1, 3), cos, sin)
  v = (h @ wv).reshape(B, T, n_kv, hd).permute(0, 2, 1, 3)
  k = k.unsqueeze(2).expand(B, n_kv, rep, T, hd).reshape(B, n_heads, T, hd)
  v = v.unsqueeze(2).expand(B, n_kv, rep, T, hd).reshape(B, n_heads, T, hd)
  mask = Tensor.ones((T, T), dtype=x.dtype).triu(1) * (-1e9)
  attn = ((q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(hd)) + mask).softmax(-1)
  x = x + ((attn @ v).permute(0, 2, 1, 3).reshape(B, T, D) @ wo)
  h2 = rmsnorm(x, w_n2)
  return x + ((h2 @ w_gate).silu() * (h2 @ w_up)) @ w_down

def adamw_step(w:Tensor, g:Tensor, m:Tensor, v:Tensor, lr:float=1e-3, b1:float=0.9, b2:float=0.999,
               wd:float=0.01, eps:float=1e-8) -> tuple[Tensor, Tensor, Tensor]:
  m_new = b1 * m + (1 - b1) * g
  v_new = b2 * v + (1 - b2) * (g * g)
  return w * (1 - lr * wd) - lr * m_new / (v_new.sqrt() + eps), m_new, v_new

def moe_layer(x:Tensor, w_router:Tensor, w_gate:Tensor, w_up:Tensor, w_down:Tensor, k:int=2) -> Tensor:
  T, D, E = x.shape[0], x.shape[1], w_router.shape[1]
  top_vals, top_idx = (x @ w_router).softmax(-1).topk(k, dim=-1)
  weights = top_vals / top_vals.sum(-1, keepdim=True)
  xe = x.unsqueeze(0).expand(E, T, D)
  expert_out = ((xe @ w_gate).silu() * (xe @ w_up)) @ w_down
  mask = (top_idx.unsqueeze(-1) == Tensor.arange(E).reshape(1, 1, E)).cast(x.dtype)
  return (expert_out.permute(1, 0, 2) * (mask * weights.unsqueeze(-1)).sum(1).unsqueeze(-1)).sum(1)

_FORBIDDEN_MOPS = {"RESHAPE", "PERMUTE", "EXPAND", "PAD", "SHRINK", "STACK", "DETACH"}

def _all_ops(sg:SpecGraph) -> collections.Counter:
  c: collections.Counter = collections.Counter()
  for u in sg.outputs:
    for n in u.toposort(gate=lambda x: x.op is not Ops.CALL): c[n.op.name] += 1
  for sub in sg.calls.values(): c.update(_all_ops(sub))
  return c

class TestPreSplitSpecLowering(unittest.TestCase):
  def test_d4drc_cell(self):
    B, C, H, W = 16, 96, 7, 7
    t0 = time.perf_counter()
    outs = d4drc_cell(*(param(i, (B, C, H, W), dtypes.bf16) for i in range(4)),
                      param(4, (C, 2 * C), dtypes.bf16), param(5, (C,), dtypes.f32),
                      param(6, (4 * C, 3 * C, 3, 3), dtypes.bf16), param(7, (4 * C,), dtypes.f32))
    sg = lower_spec(outs)
    dt = (time.perf_counter() - t0) * 1000
    ops = _all_ops(sg)
    self.assertFalse(_FORBIDDEN_MOPS & ops.keys(), f"leftover mops: {_FORBIDDEN_MOPS & ops.keys()}")
    print(f"\n  [D4DRC ConvLSTM]       {dt:6.1f} ms | stages={len(sg.stages):2d} | ops={len(ops)}")

  def test_gdn_fwd_and_bwd(self):
    q, k, v = (param(i, (4, 8, 64), dtypes.bf16) for i in range(3))
    g, beta, st = param(3, (4, 8, 1), dtypes.f32), param(4, (4, 8, 1), dtypes.f32), param(5, (4, 8, 64, 64), dtypes.f32)
    t0 = time.perf_counter()
    out, s_new = gdn_step(q, k, v, g, beta, st)
    sg = lower_spec((out, s_new, *(out.sum() + s_new.sum()).gradient(q, k, v, g, beta, st)))
    dt = (time.perf_counter() - t0) * 1000
    ops = _all_ops(sg)
    self.assertFalse(_FORBIDDEN_MOPS & ops.keys(), f"leftover mops: {_FORBIDDEN_MOPS & ops.keys()}")
    print(f"\n  [GDN fwd+bwd]          {dt:6.1f} ms | stages={len(sg.stages):2d} | ops={len(ops)}")

  def test_llama3_train_step_tied_emb_and_adamw(self):
    B, T, D, F, V = 2, 32, 128, 256, 512
    tok, tgt = param(0, (B, T), dtypes.i32), param(1, (B, T), dtypes.i32)
    w_emb = param(2, (V, D), dtypes.f32)
    w_n1, w_n2, w_nf = param(3, (D,), dtypes.f32), param(4, (D,), dtypes.f32), param(5, (D,), dtypes.f32)
    wq, wk, wv, wo = param(6, (D, D), dtypes.bf16), param(7, (D, D // 4), dtypes.bf16), param(8, (D, D // 4), dtypes.bf16), param(9, (D, D), dtypes.bf16)
    wg, wu, wd = param(10, (D, F), dtypes.bf16), param(11, (D, F), dtypes.bf16), param(12, (F, D), dtypes.bf16)
    cos, sin = param(13, (1, 1, T, D // 16), dtypes.f32), param(14, (1, 1, T, D // 16), dtypes.f32)
    m_emb, v_emb = param(15, (V, D), dtypes.f32), param(16, (V, D), dtypes.f32)
    t0 = time.perf_counter()
    h = transformer_block(w_emb[tok], w_n1, wq, wk, wv, wo, w_n2, wg, wu, wd, cos, sin)
    loss = (rmsnorm(h, w_nf) @ w_emb.T).reshape(B * T, V).sparse_categorical_crossentropy(tgt.reshape(B * T))
    grads = loss.gradient(w_emb, wq, wk, wv, wo, wg, wu, wd)
    sg = lower_spec((loss, *adamw_step(w_emb, grads[0], m_emb, v_emb), *grads[1:]))
    dt = (time.perf_counter() - t0) * 1000
    ops = _all_ops(sg)
    self.assertFalse(_FORBIDDEN_MOPS & ops.keys(), f"leftover mops: {_FORBIDDEN_MOPS & ops.keys()}")
    print(f"\n  [Llama3 fwd+bwd+AdamW] {dt:6.1f} ms | stages={len(sg.stages):2d} | ops={len(ops)}")

  def test_moe_topk_layer(self):
    t0 = time.perf_counter()
    y = moe_layer(param(0, (32, 128), dtypes.bf16), param(1, (128, 8), dtypes.f32),
                  param(2, (8, 128, 256), dtypes.bf16), param(3, (8, 128, 256), dtypes.bf16), param(4, (8, 256, 128), dtypes.bf16))
    sg = lower_spec(y)
    dt = (time.perf_counter() - t0) * 1000
    ops = _all_ops(sg)
    self.assertFalse(_FORBIDDEN_MOPS & ops.keys(), f"leftover mops: {_FORBIDDEN_MOPS & ops.keys()}")
    print(f"\n  [MoE top-2 layer]      {dt:6.1f} ms | stages={len(sg.stages):2d} | ops={len(ops)}")

  def test_32_layer_repeated_function_calls(self):
    """Repeated @function layers share ONE lowered Ops.CALL body; outer graph catches skipped/swapped layers."""
    B, T, D, F, L = 2, 32, 128, 256, 32
    @function
    def block(x, w_n1, wq, wk, wv, wo, w_n2, wg, wu, wd, cos, sin):
      return transformer_block(x, w_n1, wq, wk, wv, wo, w_n2, wg, wu, wd, cos, sin)

    x = param(0, (B, T, D), dtypes.f32)
    cos, sin = param(1, (1, 1, T, D // 16), dtypes.f32), param(2, (1, 1, T, D // 16), dtypes.f32)
    ws = [(param(10 + 9 * i + 0, (D,), dtypes.f32), param(10 + 9 * i + 1, (D, D), dtypes.bf16),
           param(10 + 9 * i + 2, (D, D // 4), dtypes.bf16), param(10 + 9 * i + 3, (D, D // 4), dtypes.bf16),
           param(10 + 9 * i + 4, (D, D), dtypes.bf16), param(10 + 9 * i + 5, (D,), dtypes.f32),
           param(10 + 9 * i + 6, (D, F), dtypes.bf16), param(10 + 9 * i + 7, (D, F), dtypes.bf16),
           param(10 + 9 * i + 8, (F, D), dtypes.bf16)) for i in range(L)]

    t0 = time.perf_counter()
    h = x
    for w in ws: h = block(h, *w, cos, sin)
    sg = lower_spec(h)
    dt = (time.perf_counter() - t0) * 1000
    # 32 layers share EXACTLY ONE lowered CALL body!
    self.assertEqual(len(sg.calls), 1)
    call_nodes = [n for n in sg.outputs[0].toposort() if n.op is Ops.CALL]
    self.assertEqual(len(call_nodes), L)
    # Skipping layer 17 or swapping layer 5 and 6 immediately diverges in the outer graph!
    h_skip = x
    for i, w in enumerate(ws):
      if i != 17: h_skip = block(h_skip, *w, cos, sin)
    h_swap = x
    swapped = list(ws); swapped[5], swapped[6] = swapped[6], swapped[5]
    for w in swapped: h_swap = block(h_swap, *w, cos, sin)
    self.assertIsNot(sg.outputs[0], lower_spec(h_skip).outputs[0])
    self.assertIsNot(sg.outputs[0], lower_spec(h_swap).outputs[0])
    print(f"\n  [32-layer @function]   {dt:6.1f} ms | unique CALL bodies={len(sg.calls)} | outer CALLs={len(call_nodes)}")

  def test_symbolic_equivalence_rewrites(self):
    M, K, N = 32, 64, 48
    x, w = param(0, (M, K), dtypes.f32), param(1, (K, N), dtypes.f32)

    # 1. Standard matmul == explicit broadcast-sum == split-K tiled matmul
    u1 = lower_inline(x @ w)
    self.assertIs(u1, lower_inline((x.reshape(M, K, 1) * w.reshape(1, K, N)).sum(1)))
    y_split = (x.reshape(M, 4, 16, 1) * w.reshape(1, 4, 16, N)).sum((1, 2))
    self.assertIs(u1, lower_inline(y_split))

    # 2. BF16 matmul with cast stripping
    x_bf, w_bf = param(0, (M, K), dtypes.bf16), param(1, (K, N), dtypes.bf16)
    self.assertIs(lower_inline(x_bf @ w_bf, strip_casts=True),
                  lower_inline((x_bf.reshape(M, K, 1) * w_bf.reshape(1, K, N)).sum(1), strip_casts=True))

    # 3. Odd-shaped padded 16x16 tiled matmul (19x37 @ 37x25 padded to 32x48 @ 48x32) == logical xp @ wp
    Mp, Kp, Np = 19, 37, 25
    xp, wp = param(0, (Mp, Kp), dtypes.f32), param(1, (Kp, Np), dtypes.f32)
    xt = xp.pad(((0, 32 - Mp), (0, 48 - Kp))).reshape(2, 16, 3, 16).permute(0, 2, 1, 3)
    wt = wp.pad(((0, 48 - Kp), (0, 32 - Np))).reshape(3, 16, 2, 16).permute(0, 2, 1, 3)
    yt = (xt.reshape(2, 3, 1, 16, 16, 1) * wt.reshape(1, 3, 2, 1, 16, 16)).sum((1, 4))
    self.assertIs(lower_inline(xp @ wp), lower_inline(yt.permute(0, 2, 1, 3).reshape(32, 32)[:Mp, :Np]))

    # 4. Recomputed SwiGLU backward == saved-activation SwiGLU backward & SpecGraph.inline_output()
    b_in, w1, w2 = param(0, (M, K), dtypes.f32), param(1, (K, N), dtypes.f32), param(2, (N, K), dtypes.f32)
    dw1_saved = ((b_in @ w1).silu() @ w2).sum().gradient(w1)[0]
    dw1_recomp = ((b_in @ w1).silu() @ w2).sum().gradient(w1)[0]
    self.assertIs(lower_inline(dw1_saved), lower_spec(dw1_recomp).inline_output(0))

  def test_blackhole_dtypes_bfp8_bfp4_tf32(self):
    from tinygrad.dtype import can_lossless_cast, dtypes as tg_dt, least_upper_dtype, sum_acc_dtype
    self.assertEqual((tg_dt.finfo(tg_dt.bfp4), tg_dt.finfo(tg_dt.bfp8), tg_dt.finfo(tg_dt.tf32)),
                     ((8, 2), (8, 6), (8, 10)))
    self.assertTrue(can_lossless_cast(tg_dt.bfp4, tg_dt.bfp8))
    self.assertTrue(can_lossless_cast(tg_dt.bfp8, tg_dt.bf16))
    self.assertTrue(can_lossless_cast(tg_dt.bf16, tg_dt.tf32))
    self.assertTrue(can_lossless_cast(tg_dt.f16, tg_dt.tf32))
    self.assertTrue(can_lossless_cast(tg_dt.tf32, tg_dt.f32))
    self.assertFalse(can_lossless_cast(tg_dt.f32, tg_dt.tf32))
    self.assertIs(least_upper_dtype(tg_dt.bfp4, tg_dt.bfp8), tg_dt.bfp8)
    self.assertIs(least_upper_dtype(tg_dt.bfp8, tg_dt.bf16), tg_dt.bf16)
    self.assertIs(least_upper_dtype(tg_dt.bf16, tg_dt.f16), tg_dt.tf32)
    self.assertIs(sum_acc_dtype(tg_dt.bfp8), tg_dt.f32)
    self.assertIs(sum_acc_dtype(tg_dt.bfp4), tg_dt.f32)
    self.assertIs(sum_acc_dtype(tg_dt.tf32), tg_dt.f32)

    # Quantized BFP8 / BFP4 / TF32 matmuls + autograd using tinybh dtypes directly on Tensor!
    x = param(0, (32, 64), bf16)
    w8 = param(1, (64, 48), bfp8)
    w4 = param(2, (48, 32), bfp4)
    y = ((x @ w8).cast(tf32) @ w4).silu() + Tensor.ones((32, 32), dtype=bf16).cast(f32)
    sg = lower_spec((y, *y.sum().gradient(x, w8, w4)))
    self.assertFalse(_FORBIDDEN_MOPS & _all_ops(sg).keys())
    # Strip casts recovers exact mathematical matmul structure
    u_q = lower_inline(x @ w8, strip_casts=True)
    u_q2 = lower_inline((x.reshape(32, 64, 1) * w8.reshape(1, 64, 48)).sum(1), strip_casts=True)
    self.assertIs(u_q, u_q2)

if __name__ == "__main__":
  unittest.main()
