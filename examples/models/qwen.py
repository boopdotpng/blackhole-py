"""Qwen 3.8 27B (Qwen3.5 hybrid Gated DeltaNet + Full Attention) formal reference spec.

64 layers: 48 Gated DeltaNet layers + 16 Full Attention layers (at i % 4 == 3).
Logical weights, single sequence, last-token logits for prefill and step-by-step decode.
"""

import math

from tinybh import Tensor, bf16, bfp4, bfp8, f32, function, i32, param

# Model constants (matching examples/qwen38.py)
N_LAYERS = L = 64
D = 5120
INTER = F = 17408
VOCAB = 248320
EPS = 1e-6

# Full Attention (layers 3, 7, ..., 63)
H_Q, H_KV, GQA, HD = 24, 4, 6, 256
ROPE_DIM = 64
ROPE_THETA = 10_000_000.0

# Gated DeltaNet (48 linear_attention layers)
KH, VH, GDN_REP, KD, VD = 16, 48, 3, 128, 128
CONV_K = 4
CONV_DIM = 2 * KH * KD + VH * VD  # 10240


def is_full_attn(layer_idx: int) -> bool:
  return (layer_idx + 1) % 4 == 0


def rms(x: Tensor, w: Tensor | None = None, eps: float = EPS) -> Tensor:
  """Standard RMSNorm over the last axis, with optional multiplicative weight `w`."""
  y = x * ((x * x).mean(-1, keepdim=True) + eps).rsqrt()
  return y if w is None else y * w


def rms_centered(x: Tensor, w: Tensor, eps: float = EPS) -> Tensor:
  """Zero-centered RMSNorm used by Qwen 3.8 input/post/Q/K/final norms: rms(x) * (1 + w)."""
  return rms(x, w + 1.0, eps=eps)


def l2_norm(x: Tensor, eps: float = EPS) -> Tensor:
  """L2 normalization over the last axis (sum of squares, used on GDN Q and K)."""
  return x * ((x * x).sum(-1, keepdim=True) + eps).rsqrt()


def partial_rope(x: Tensor, cos: Tensor, sin: Tensor, rope_dim: int | None = None) -> Tensor:
  """Partial rotary position embedding on the first `rope_dim` dimensions of the last axis."""
  half = cos.shape[-1] if rope_dim is None else rope_dim // 2
  rd = 2 * half
  x0, x1 = x[..., :half], x[..., half:rd]
  rot = (x0 * cos - x1 * sin).cat(x1 * cos + x0 * sin, dim=-1)
  return rot if rd == x.shape[-1] else rot.cat(x[..., rd:], dim=-1)


def attend(q: Tensor, k: Tensor, v: Tensor, gate: Tensor | None = None, *, causal: bool = True, mask: Tensor | None = None) -> Tensor:
  """Grouped-query scaled dot-product attention with optional sigmoid output gate.

  q, gate: [Tq, H_Q, HD], k, v: [Tk, H_KV, HD].
  """
  tq, h_q, hd = q.shape
  tk, h_kv, _ = k.shape
  qt = q.transpose(0, 1)
  kt = k.transpose(0, 1).repeat_interleave(h_q // h_kv, dim=0)
  vt = v.transpose(0, 1).repeat_interleave(h_q // h_kv, dim=0)
  scores = (qt @ kt.transpose(-1, -2)) * (1.0 / math.sqrt(hd))
  if mask is not None:
    scores = mask.where(scores, -math.inf)
  elif causal:
    pos = Tensor.arange(tq)[:, None] + (tk - tq)
    scores = (pos >= Tensor.arange(tk)[None, :]).where(scores, -math.inf)
  out = (scores.softmax(-1) @ vt).transpose(0, 1)
  return out if gate is None else out * gate.sigmoid()


def conv4_silu(x: Tensor, conv_w: Tensor, conv_state: Tensor | None = None) -> Tensor | tuple[Tensor, Tensor]:
  """Causal 4-tap depthwise conv1d + SiLU.

  x: [T, C], conv_w: [4, C] (tap 0 = t-3 .. tap 3 = current t), conv_state: optional [3, C].
  Returns `y` when `conv_state is None`, else `(y, next_conv_state)`.
  """
  t = x.shape[0]
  if conv_state is None:
    full = x.pad(((3, 0), None))
  else:
    full = conv_state.cat(x, dim=0)
  y = sum(full[k : k + t] * conv_w[k] for k in range(4)).silu()
  if conv_state is None:
    return y
  return y, full[-3:]


def gdn_step(S: Tensor, q: Tensor, k: Tensor, v: Tensor, b_in: Tensor, a_in: Tensor,
             A_neg: Tensor, dt_bias: Tensor) -> tuple[Tensor, Tensor]:
  """One Gated DeltaNet recurrent step on state S: [VH, VD, KD].

  q, k: [KH, KD] (unnormalized, pre-GQA-repeat), v: [VH, VD],
  b_in, a_in, A_neg, dt_bias: [VH].
  Returns (S_next: [VH, VD, KD], o: [VH, VD]).
  """
  vh, vd, kd = S.shape
  kh = q.shape[0]
  rep = vh // kh
  qn = (l2_norm(q) * (kd ** -0.5)).repeat_interleave(rep, dim=0)
  kn = l2_norm(k).repeat_interleave(rep, dim=0)
  decay = (A_neg * (a_in + dt_bias).softplus()).exp()
  beta = b_in.sigmoid()
  S_dec = S * decay[:, None, None]
  v_pred = (S_dec * kn[:, None, :]).sum(-1)
  delta = beta[:, None] * (v - v_pred)
  S_next = S_dec + delta[:, :, None] * kn[:, None, :]
  o = (S_next * qn[:, None, :]).sum(-1)
  return S_next, o


def mlp(x: Tensor, w_gate: Tensor, w_up: Tensor, w_down: Tensor) -> Tensor:
  """SwiGLU MLP: (silu(x @ w_gate) * (x @ w_up)) @ w_down."""
  return ((x @ w_gate).silu() * (x @ w_up)) @ w_down


@function
def gdn_layer(x, in_norm, w_qkv, w_z, w_b, w_a, conv_w, A_neg, dt_bias, gdn_norm, w_out,
              post_norm, w_gate, w_up, w_down):
  """One Qwen 3.8 Gated DeltaNet prefill layer from zero initial state."""
  t = x.shape[0]
  vh = A_neg.shape[0]
  vd = gdn_norm.shape[0]
  conv_dim = conv_w.shape[1]
  # Infer KD and KH from conv_dim = 2 * KH * KD + VH * VD (with KD == VD in Qwen 3.8)
  kd = vd
  kh = (conv_dim - vh * vd) // (2 * kd)
  h = rms_centered(x, in_norm)
  qkv = conv4_silu(h @ w_qkv, conv_w)
  z = (h @ w_z).reshape(t, vh, vd)
  b_in = h @ w_b
  a_in = h @ w_a
  qk_sz = kh * kd
  q_all = qkv[:, :qk_sz].reshape(t, kh, kd)
  k_all = qkv[:, qk_sz : 2 * qk_sz].reshape(t, kh, kd)
  v_all = qkv[:, 2 * qk_sz :].reshape(t, vh, vd)
  S = Tensor.zeros((vh, vd, kd), dtype=f32)
  outs = []
  for step in range(t):
    S, o_t = gdn_step(S, q_all[step], k_all[step], v_all[step], b_in[step], a_in[step], A_neg, dt_bias)
    outs.append(o_t)
  o = Tensor.stack(*outs, dim=0)
  o_norm = (rms(o, gdn_norm) * z.silu()).reshape(t, vh * vd)
  x = x + o_norm @ w_out
  return x + mlp(rms_centered(x, post_norm), w_gate, w_up, w_down)


@function
def full_attn_layer(x, in_norm, w_q, w_gate_attn, w_k, w_v, q_norm, k_norm, w_o,
                    post_norm, w_gate, w_up, w_down, cos, sin):
  """One Qwen 3.8 Full Attention prefill layer: centered QK-norm, partial RoPE (64/256), GQA-6, sigmoid output gate."""
  t = x.shape[0]
  hd = q_norm.shape[-1]
  h_q, h_kv = w_q.shape[-1] // hd, w_k.shape[-1] // hd
  h = rms_centered(x, in_norm)
  q = partial_rope(rms_centered((h @ w_q).reshape(t, h_q, hd), q_norm), cos[:, None, :], sin[:, None, :])
  gate = (h @ w_gate_attn).reshape(t, h_q, hd)
  k = partial_rope(rms_centered((h @ w_k).reshape(t, h_kv, hd), k_norm), cos[:, None, :], sin[:, None, :])
  v = (h @ w_v).reshape(t, h_kv, hd)
  x = x + attend(q, k, v, gate, causal=True).reshape(t, h_q * hd) @ w_o
  return x + mlp(rms_centered(x, post_norm), w_gate, w_up, w_down)


@function
def gdn_decode_layer(x, conv_state, S, in_norm, w_qkv, w_z, w_b, w_a, conv_w, A_neg, dt_bias,
                     gdn_norm, w_out, post_norm, w_gate, w_up, w_down):
  """One Qwen 3.8 Gated DeltaNet single-token decode layer, returning (x_next, conv_state_next, S_next)."""
  vh, vd, kd = S.shape
  kh = (conv_w.shape[1] - vh * vd) // (2 * kd)
  h = rms_centered(x, in_norm)
  qkv_y, conv_next = conv4_silu(h @ w_qkv, conv_w, conv_state)
  z = (h @ w_z).reshape(vh, vd)
  b_in = (h @ w_b).reshape(vh)
  a_in = (h @ w_a).reshape(vh)
  qk_sz = kh * kd
  q = qkv_y[0, :qk_sz].reshape(kh, kd)
  k = qkv_y[0, qk_sz : 2 * qk_sz].reshape(kh, kd)
  v = qkv_y[0, 2 * qk_sz :].reshape(vh, vd)
  S_next, o = gdn_step(S, q, k, v, b_in, a_in, A_neg, dt_bias)
  o_norm = (rms(o, gdn_norm) * z.silu()).reshape(1, vh * vd)
  x = x + o_norm @ w_out
  return x + mlp(rms_centered(x, post_norm), w_gate, w_up, w_down), conv_next, S_next


@function
def full_attn_decode_layer(x, pos, k_cache, v_cache, in_norm, w_q, w_gate_attn, w_k, w_v,
                           q_norm, k_norm, w_o, post_norm, w_gate, w_up, w_down, cos, sin):
  """One Qwen 3.8 Full Attention single-token decode layer, returning (x_next, k_cache_next, v_cache_next)."""
  hd = q_norm.shape[-1]
  h_q, h_kv = w_q.shape[-1] // hd, w_k.shape[-1] // hd
  max_ctx = k_cache.shape[0]
  half_r = cos.shape[-1]
  h = rms_centered(x, in_norm)
  q = partial_rope(rms_centered((h @ w_q).reshape(1, h_q, hd), q_norm), cos.reshape(1, 1, half_r), sin.reshape(1, 1, half_r))
  gate = (h @ w_gate_attn).reshape(1, h_q, hd)
  k_new = partial_rope(rms_centered((h @ w_k).reshape(1, h_kv, hd), k_norm), cos.reshape(1, 1, half_r), sin.reshape(1, 1, half_r))
  v_new = (h @ w_v).reshape(1, h_kv, hd)
  idx = Tensor.arange(max_ctx)
  at_pos = (idx == pos)[:, None, None]
  k_next = at_pos.where(k_new.expand(max_ctx, h_kv, hd), k_cache)
  v_next = at_pos.where(v_new.expand(max_ctx, h_kv, hd), v_cache)
  mask = (idx <= pos)[None, :]
  x = x + attend(q, k_next, v_next, gate, causal=False, mask=mask).reshape(1, h_q * hd) @ w_o
  return x + mlp(rms_centered(x, post_norm), w_gate, w_up, w_down), k_next, v_next


def prefill(tokens: Tensor, weight) -> Tensor:
  """Full 64-layer Qwen 3.8 27B hybrid prefill from empty history, returning last-token logits [VOCAB]."""
  def w(name, *shape, dtype=bf16):
    return weight(name, shape, dtype)

  t = tokens.shape[0]
  x = w("embed", VOCAB, D, dtype=bf16)[tokens].cast(f32)
  cos = w("rope_cos", t, ROPE_DIM // 2, dtype=f32)
  sin = w("rope_sin", t, ROPE_DIM // 2, dtype=f32)
  for i in range(N_LAYERS):
    def lw(name, *shape, dtype=bfp8):
      return w(f"layers.{i}.{name}", *shape, dtype=dtype)

    if is_full_attn(i):
      x = full_attn_layer(
        x,
        lw("in_norm", D, dtype=f32),
        lw("q", D, H_Q * HD, dtype=bfp8),
        lw("gate_attn", D, H_Q * HD, dtype=bfp8),
        lw("k", D, H_KV * HD, dtype=bfp8),
        lw("v", D, H_KV * HD, dtype=bfp8),
        lw("q_norm", HD, dtype=f32),
        lw("k_norm", HD, dtype=f32),
        lw("o", H_Q * HD, D, dtype=bfp8),
        lw("post_norm", D, dtype=f32),
        lw("mlp_gate", D, INTER, dtype=bfp4),
        lw("mlp_up", D, INTER, dtype=bfp4),
        lw("mlp_down", INTER, D, dtype=bfp8),
        cos,
        sin,
      )
    else:
      x = gdn_layer(
        x,
        lw("in_norm", D, dtype=f32),
        lw("in_proj_qkv", D, CONV_DIM, dtype=bfp8),
        lw("in_proj_z", D, VH * VD, dtype=bfp8),
        lw("in_proj_b", D, VH, dtype=bf16),
        lw("in_proj_a", D, VH, dtype=bf16),
        lw("conv_w", CONV_K, CONV_DIM, dtype=f32),
        lw("A_neg", VH, dtype=f32),
        lw("dt_bias", VH, dtype=f32),
        lw("gdn_norm", VD, dtype=f32),
        lw("out_proj", VH * VD, D, dtype=bfp8),
        lw("post_norm", D, dtype=f32),
        lw("mlp_gate", D, INTER, dtype=bfp4),
        lw("mlp_up", D, INTER, dtype=bfp4),
        lw("mlp_down", INTER, D, dtype=bfp8),
      )
  return rms_centered(x[-1], w("norm", D, dtype=f32)) @ w("lm_head", D, VOCAB, dtype=bf16)


def decode_step(token: Tensor, pos: Tensor, states: list[tuple[Tensor, Tensor]], weight) -> tuple[Tensor, list[tuple[Tensor, Tensor]]]:
  """Full 64-layer Qwen 3.8 27B single-token decode step.

  states[i] is (k_cache, v_cache) for full-attn layers, or (conv_state, S) for GDN layers.
  """
  def w(name, *shape, dtype=bf16):
    return weight(name, shape, dtype)

  max_ctx = states[3][0].shape[0]
  x = w("embed", VOCAB, D, dtype=bf16)[token].cast(f32).reshape(1, D)
  cos = w("rope_cos", max_ctx, ROPE_DIM // 2, dtype=f32)[pos]
  sin = w("rope_sin", max_ctx, ROPE_DIM // 2, dtype=f32)[pos]
  next_states = []
  for i in range(N_LAYERS):
    def lw(name, *shape, dtype=bfp8):
      return w(f"layers.{i}.{name}", *shape, dtype=dtype)

    if is_full_attn(i):
      kc, vc = states[i]
      x, kn, vn = full_attn_decode_layer(
        x,
        pos,
        kc,
        vc,
        lw("in_norm", D, dtype=f32),
        lw("q", D, H_Q * HD, dtype=bfp8),
        lw("gate_attn", D, H_Q * HD, dtype=bfp8),
        lw("k", D, H_KV * HD, dtype=bfp8),
        lw("v", D, H_KV * HD, dtype=bfp8),
        lw("q_norm", HD, dtype=f32),
        lw("k_norm", HD, dtype=f32),
        lw("o", H_Q * HD, D, dtype=bfp8),
        lw("post_norm", D, dtype=f32),
        lw("mlp_gate", D, INTER, dtype=bfp4),
        lw("mlp_up", D, INTER, dtype=bfp4),
        lw("mlp_down", INTER, D, dtype=bfp8),
        cos,
        sin,
      )
      next_states.append((kn, vn))
    else:
      cs, st = states[i]
      x, cs_next, st_next = gdn_decode_layer(
        x,
        cs,
        st,
        lw("in_norm", D, dtype=f32),
        lw("in_proj_qkv", D, CONV_DIM, dtype=bfp8),
        lw("in_proj_z", D, VH * VD, dtype=bfp8),
        lw("in_proj_b", D, VH, dtype=bf16),
        lw("in_proj_a", D, VH, dtype=bf16),
        lw("conv_w", CONV_K, CONV_DIM, dtype=f32),
        lw("A_neg", VH, dtype=f32),
        lw("dt_bias", VH, dtype=f32),
        lw("gdn_norm", VD, dtype=f32),
        lw("out_proj", VH * VD, D, dtype=bfp8),
        lw("post_norm", D, dtype=f32),
        lw("mlp_gate", D, INTER, dtype=bfp4),
        lw("mlp_up", D, INTER, dtype=bfp4),
        lw("mlp_down", INTER, D, dtype=bfp8),
      )
      next_states.append((cs_next, st_next))
  logits = rms_centered(x[0], w("norm", D, dtype=f32)) @ w("lm_head", D, VOCAB, dtype=bf16)
  return logits, next_states


def reference(length: int = 32) -> Tensor:
  """Symbolic Qwen 3.8 27B hybrid prefill reference for `length` tokens (last-token logits)."""
  inputs = {"tokens": param(0, (length,), i32)}

  def weight(name, shape, dtype):
    if name not in inputs:
      inputs[name] = param(len(inputs), shape, dtype)
    return inputs[name]

  return prefill(inputs["tokens"], weight)
