"""Llama 3.2 1B formal reference specification in pure tinybh.Tensor.

Logical weights (matching examples/train_llama3.py dimensions and tied embeddings),
pure f(idx)->val lowering with @function layer outlining, and automatic differentiation
via tinygrad .backward().
"""

from __future__ import annotations

import math

from tinybh import Tensor, bf16, f32, function, i32, param

# Llama 3.2 1B hyperparameters (matching examples/train_llama3.py:LLAMA3_1B)
LAYERS = 16
D = 2048
H = 32
KV = 8
HD = 64
F = 8192
VOCAB = 128256
RMS_EPS = 1e-5
ROPE_THETA = 500000.0


def rms(x: Tensor, weight: Tensor | None = None, eps: float = RMS_EPS) -> Tensor:
  """RMSNorm along the last dimension, with optional scale weight."""
  y = x * ((x * x).mean(-1, keepdim=True) + eps).rsqrt()
  return y if weight is None else y * weight


def rope_freqs(length: int, head_dim: int = HD, theta: float = ROPE_THETA, scaling: bool = True) -> tuple[Tensor, Tensor]:
  """Precompute half-split Llama 3 RoPE (cos, sin) tables of shape (length, head_dim // 2)."""
  i = Tensor.arange(head_dim // 2).cast(f32) * 2.0
  inv_freq = (-i * (math.log(theta) / head_dim)).exp()
  if scaling:
    # Meta Llama 3.2 smooth RoPE frequency scaling (factor=32, low=1, high=4, orig_ctx=8192)
    factor, low_f, high_f, old_ctx = 32.0, 1.0, 4.0, 8192.0
    wavelen = (2.0 * math.pi) / inv_freq
    hi_wl, lo_wl = old_ctx / high_f, old_ctx / low_f
    inv_low = (wavelen > lo_wl).where(inv_freq / factor, inv_freq)
    smooth = (old_ctx / wavelen - low_f) / (high_f - low_f)
    mid = (wavelen >= hi_wl) & (wavelen <= lo_wl)
    inv_freq = mid.where((1.0 - smooth) * (inv_freq / factor) + smooth * inv_freq, inv_low)
  freqs = Tensor.arange(length).cast(f32)[:, None] * inv_freq[None, :]
  return freqs.cos(), freqs.sin()


def rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
  """Half-split rotary position embedding along the last dimension."""
  half = x.shape[-1] // 2
  x0, x1 = x[..., :half], x[..., half:]
  return (x0 * cos - x1 * sin).cat(x0 * sin + x1 * cos, dim=-1)


def causal_gqa(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
  """Causal grouped-query attention.

  q: (..., T, H, HD), k/v: (..., T, KV, HD) -> (..., T, H, HD).
  """
  t, hq, hd = q.shape[-3], q.shape[-2], q.shape[-1]
  hkv = k.shape[-2]
  if hq % hkv != 0:
    raise ValueError(f"query heads {hq} must be a multiple of kv heads {hkv}")
  qt = q.transpose(-3, -2)
  kt = k.transpose(-3, -2)
  vt = v.transpose(-3, -2)
  if hq != hkv:
    grp = hq // hkv
    kt = kt.repeat_interleave(grp, dim=-3)
    vt = vt.repeat_interleave(grp, dim=-3)
  scores = (qt @ kt.transpose(-1, -2)) / math.sqrt(hd)
  pos = Tensor.arange(t)
  valid = pos[:, None] >= pos[None, :]
  probs = valid.where(scores, -math.inf).softmax(-1)
  return (probs @ vt).transpose(-3, -2)


def swiglu(x: Tensor, w_gate: Tensor, w_up: Tensor, w_down: Tensor) -> Tensor:
  """Llama 3 SwiGLU feed-forward block."""
  return ((x @ w_gate).silu() * (x @ w_up)) @ w_down


@function
def layer(
  x: Tensor,
  norm1: Tensor,
  wq: Tensor,
  wk: Tensor,
  wv: Tensor,
  wo: Tensor,
  norm2: Tensor,
  w_gate: Tensor,
  w_up: Tensor,
  w_down: Tensor,
  cos: Tensor,
  sin: Tensor,
) -> Tensor:
  """One Llama 3 transformer block: RMSNorm -> QKV+RoPE -> Causal GQA -> O-proj + res -> RMSNorm -> SwiGLU + res."""
  hd = cos.shape[-1] * 2
  hq = wq.shape[-1] // hd
  hkv = wk.shape[-1] // hd
  prefix = x.shape[:-1]
  h1 = rms(x, norm1)
  c, s = cos.unsqueeze(-2), sin.unsqueeze(-2)
  q = rope((h1 @ wq).reshape(*prefix, hq, hd), c, s)
  k = rope((h1 @ wk).reshape(*prefix, hkv, hd), c, s)
  v = (h1 @ wv).reshape(*prefix, hkv, hd)
  attn = causal_gqa(q, k, v).reshape(*prefix, hq * hd)
  mid = x + attn @ wo
  return mid + swiglu(rms(mid, norm2), w_gate, w_up, w_down)


def forward(
  tokens: Tensor,
  weight,
  *,
  layers: int = LAYERS,
  d: int = D,
  h: int = H,
  kv: int = KV,
  hd: int = HD,
  f: int = F,
  vocab: int = VOCAB,
  rope_scaling: bool = True,
) -> Tensor:
  """Llama 3 forward pass from token IDs to untied/tied logits.

  `weight(name, shape, dtype)` supplies logical parameter tensors.
  """
  def w(name: str, *shape: int, dtype=bf16) -> Tensor:
    return weight(name, shape, dtype)

  cos, sin = rope_freqs(tokens.shape[-1], hd, ROPE_THETA, scaling=rope_scaling)
  embed = w("embed", vocab, d)
  x = embed[tokens].cast(f32)
  for i in range(layers):
    def lw(name: str, *shape: int, dtype=bf16) -> Tensor:
      return w(f"layers.{i}.{name}", *shape, dtype=dtype)

    x = layer(
      x,
      lw("norm1", d, dtype=f32),
      lw("wq", d, h * hd),
      lw("wk", d, kv * hd),
      lw("wv", d, kv * hd),
      lw("wo", h * hd, d),
      lw("norm2", d, dtype=f32),
      lw("w_gate", d, f),
      lw("w_up", d, f),
      lw("w_down", f, d),
      cos,
      sin,
    )
  return rms(x, w("final_norm", d, dtype=f32)) @ embed.T


def loss(logits: Tensor, targets: Tensor) -> Tensor:
  """Mean cross-entropy loss over the last dimension.

  Accepts either dense probability/one-hot targets matching `logits.shape` or integer
  class indices of shape `logits.shape[:-1]`.
  """
  lsm = logits.log_softmax(-1)
  if targets.ndim == logits.ndim:
    return (-(lsm * targets).sum(-1)).mean()
  return (-lsm.gather(-1, targets.unsqueeze(-1)).squeeze(-1)).mean()


def reference(length: int = 32, *, with_loss: bool = False) -> Tensor:
  """Symbolic Llama 3 1B reference graph for offline inspection and verification."""
  inputs: dict[str, Tensor] = {"tokens": param(0, (length,), i32)}
  if with_loss:
    inputs["targets"] = param(1, (length,), i32)

  def weight(name: str, shape: tuple[int, ...], dtype) -> Tensor:
    if name not in inputs:
      inputs[name] = param(len(inputs), shape, dtype)
    return inputs[name]

  logits = forward(inputs["tokens"], weight)
  return loss(logits, inputs["targets"]) if with_loss else logits
