"""Qwen 3.8 27B (Qwen3.5 hybrid Gated DeltaNet + Full Attention) mathematical spec (`class Model` + `nn`).

64 layers: 48 Gated DeltaNet layers + 16 Full Attention layers (at i % 4 == 3).
"""

from __future__ import annotations

import math

from tinybh import dtypes
from tinybh.verify import Tensor, function, nn
from tinybh.verify.tg import bind_params, param

# Model constants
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


class CenteredRMSNorm:
  """Zero-centered RMSNorm used by Qwen 3.8: rmsnorm(x) * (1 + weight)."""

  def __init__(self, dim: int, eps: float = EPS):
    self.eps = eps
    self.weight = Tensor.empty(dim)

  def __call__(self, x: Tensor) -> Tensor:
    return x.rmsnorm(eps=self.eps) * (self.weight + 1.0)


def l2_norm(x: Tensor, eps: float = EPS) -> Tensor:
  return x * ((x * x).sum(-1, keepdim=True) + eps).rsqrt()


def partial_rope(x: Tensor, cos: Tensor, sin: Tensor, rope_dim: int | None = None) -> Tensor:
  half = cos.shape[-1] if rope_dim is None else rope_dim // 2
  rd = 2 * half
  x0, x1 = x[..., :half], x[..., half:rd]
  rot = (x0 * cos - x1 * sin).cat(x1 * cos + x0 * sin, dim=-1)
  return rot if rd == x.shape[-1] else rot.cat(x[..., rd:], dim=-1)


def attend(q: Tensor, k: Tensor, v: Tensor, gate: Tensor | None = None, *, causal: bool = True, mask: Tensor | None = None) -> Tensor:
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
  t = x.shape[0]
  full = x.pad(((3, 0), None)) if conv_state is None else conv_state.cat(x, dim=0)
  y = sum(full[k : k + t] * conv_w[k] for k in range(4)).silu()
  return y if conv_state is None else (y, full[-3:])


def gdn_step(S: Tensor, q: Tensor, k: Tensor, v: Tensor, b_in: Tensor, a_in: Tensor,
             A_neg: Tensor, dt_bias: Tensor) -> tuple[Tensor, Tensor]:
  vh, _, kd = S.shape
  rep = vh // q.shape[0]
  qn = (l2_norm(q) * (kd ** -0.5)).repeat_interleave(rep, dim=0)
  kn = l2_norm(k).repeat_interleave(rep, dim=0)
  decay = (A_neg * (a_in + dt_bias).softplus()).exp()
  beta = b_in.sigmoid()
  S_dec = S * decay[:, None, None]
  v_pred = (S_dec * kn[:, None, :]).sum(-1)
  delta = beta[:, None] * (v - v_pred)
  S_next = S_dec + delta[:, :, None] * kn[:, None, :]
  return S_next, (S_next * qn[:, None, :]).sum(-1)


class SwiGLU:
  def __init__(self, d: int = D, inter: int = INTER):
    self.gate = nn.Linear(d, inter, bias=False)
    self.up = nn.Linear(d, inter, bias=False)
    self.down = nn.Linear(inter, d, bias=False)

  def __call__(self, x: Tensor) -> Tensor:
    return self.down(self.gate(x).silu() * self.up(x))


class GDNBlock:
  def __init__(self, d: int = D, inter: int = INTER, kh: int = KH, vh: int = VH, kd: int = KD, vd: int = VD):
    self.kh, self.vh, self.kd, self.vd = kh, vh, kd, vd
    conv_dim = 2 * kh * kd + vh * vd
    self.in_norm = CenteredRMSNorm(d)
    self.in_proj_qkv = nn.Linear(d, conv_dim, bias=False)
    self.in_proj_z = nn.Linear(d, vh * vd, bias=False)
    self.in_proj_b = nn.Linear(d, vh, bias=False)
    self.in_proj_a = nn.Linear(d, vh, bias=False)
    self.conv_w = Tensor.empty(CONV_K, conv_dim)
    self.A_neg = Tensor.empty(vh)
    self.dt_bias = Tensor.empty(vh)
    self.gdn_norm = nn.RMSNorm(vd, eps=EPS)
    self.out_proj = nn.Linear(vh * vd, d, bias=False)
    self.post_norm = CenteredRMSNorm(d)
    self.mlp = SwiGLU(d, inter)

  @function
  def __call__(self, x: Tensor) -> Tensor:
    t = x.shape[0]
    h = self.in_norm(x)
    qkv = conv4_silu(self.in_proj_qkv(h), self.conv_w)
    z = self.in_proj_z(h).reshape(t, self.vh, self.vd)
    b_in, a_in = self.in_proj_b(h), self.in_proj_a(h)
    qk_sz = self.kh * self.kd
    q_all = qkv[:, :qk_sz].reshape(t, self.kh, self.kd)
    k_all = qkv[:, qk_sz : 2 * qk_sz].reshape(t, self.kh, self.kd)
    v_all = qkv[:, 2 * qk_sz :].reshape(t, self.vh, self.vd)
    S = Tensor.zeros((self.vh, self.vd, self.kd))
    outs = []
    for step in range(t):
      S, o_t = gdn_step(S, q_all[step], k_all[step], v_all[step], b_in[step], a_in[step], self.A_neg, self.dt_bias)
      outs.append(o_t)
    o = Tensor.stack(*outs, dim=0)
    o_norm = (self.gdn_norm(o) * z.silu()).reshape(t, self.vh * self.vd)
    x = x + self.out_proj(o_norm)
    return x + self.mlp(self.post_norm(x))


class FullAttnBlock:
  def __init__(self, d: int = D, inter: int = INTER, h_q: int = H_Q, h_kv: int = H_KV, hd: int = HD):
    self.h_q, self.h_kv, self.hd = h_q, h_kv, hd
    self.in_norm = CenteredRMSNorm(d)
    self.wq = nn.Linear(d, h_q * hd, bias=False)
    self.w_gate_attn = nn.Linear(d, h_q * hd, bias=False)
    self.wk = nn.Linear(d, h_kv * hd, bias=False)
    self.wv = nn.Linear(d, h_kv * hd, bias=False)
    self.q_norm = CenteredRMSNorm(hd)
    self.k_norm = CenteredRMSNorm(hd)
    self.wo = nn.Linear(h_q * hd, d, bias=False)
    self.post_norm = CenteredRMSNorm(d)
    self.mlp = SwiGLU(d, inter)

  @function
  def __call__(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    t = x.shape[0]
    h = self.in_norm(x)
    q = partial_rope(self.q_norm(self.wq(h).reshape(t, self.h_q, self.hd)), cos[:, None, :], sin[:, None, :])
    gate = self.w_gate_attn(h).reshape(t, self.h_q, self.hd)
    k = partial_rope(self.k_norm(self.wk(h).reshape(t, self.h_kv, self.hd)), cos[:, None, :], sin[:, None, :])
    v = self.wv(h).reshape(t, self.h_kv, self.hd)
    x = x + self.wo(attend(q, k, v, gate, causal=True).reshape(t, self.h_q * self.hd))
    return x + self.mlp(self.post_norm(x))


class Qwen38:
  def __init__(self, n_layers: int = N_LAYERS, d: int = D, inter: int = INTER, vocab: int = VOCAB):
    self.embed = nn.Embedding(vocab, d)
    self.layers = [FullAttnBlock(d, inter) if is_full_attn(i) else GDNBlock(d, inter) for i in range(n_layers)]
    self.norm = CenteredRMSNorm(d)
    self.lm_head = nn.Linear(d, vocab, bias=False)

  def __call__(self, tokens: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    x = self.embed(tokens)
    for layer in self.layers:
      x = layer(x, cos, sin) if isinstance(layer, FullAttnBlock) else layer(x)
    return self.lm_head(self.norm(x[-1]))


def reference(length: int = 32) -> Tensor:
  """Symbolic Qwen 3.8 27B hybrid prefill reference for `length` tokens (last-token logits)."""
  tokens = param(0, (length,), dtypes.i32)
  cos = param(1, (length, ROPE_DIM // 2))
  sin = param(2, (length, ROPE_DIM // 2))
  model = Qwen38()
  bind_params(model, start=3)
  return model(tokens, cos, sin)
