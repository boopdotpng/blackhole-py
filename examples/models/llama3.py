"""Llama 3.2 1B mathematical reference specification in pure tinygrad syntax (`class Model` + `nn`)."""

from __future__ import annotations

import math

from tinybh import dtypes
from tinybh.verify import Tensor, function, nn
from tinybh.verify.tg import bind_params, param

# Llama 3.2 1B hyperparameters
LAYERS = 16
D = 2048
H = 32
KV = 8
HD = 64
F = 8192
VOCAB = 128256
RMS_EPS = 1e-5
ROPE_THETA = 500000.0


def rope_freqs(length: int, head_dim: int = HD, theta: float = ROPE_THETA, scaling: bool = True) -> tuple[Tensor, Tensor]:
  """Precompute half-split Llama 3 RoPE (cos, sin) tables of shape (length, head_dim // 2)."""
  i = Tensor.arange(head_dim // 2).float() * 2.0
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
  freqs = Tensor.arange(length).float()[:, None] * inv_freq[None, :]
  return freqs.cos(), freqs.sin()


def rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
  """Half-split rotary position embedding along the last dimension."""
  half = x.shape[-1] // 2
  x0, x1 = x[..., :half], x[..., half:]
  return (x0 * cos - x1 * sin).cat(x0 * sin + x1 * cos, dim=-1)


def causal_gqa(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
  """Causal grouped-query attention: q (..., T, H, HD), k/v (..., T, KV, HD) -> (..., T, H, HD)."""
  t, hq, hd = q.shape[-3], q.shape[-2], q.shape[-1]
  hkv = k.shape[-2]
  if hq % hkv != 0:
    raise ValueError(f"query heads {hq} must be a multiple of kv heads {hkv}")
  qt, kt, vt = q.transpose(-3, -2), k.transpose(-3, -2), v.transpose(-3, -2)
  if hq != hkv:
    grp = hq // hkv
    kt = kt.repeat_interleave(grp, dim=-3)
    vt = vt.repeat_interleave(grp, dim=-3)
  scores = (qt @ kt.transpose(-1, -2)) / math.sqrt(hd)
  pos = Tensor.arange(t)
  probs = (pos[:, None] >= pos[None, :]).where(scores, -math.inf).softmax(-1)
  return (probs @ vt).transpose(-3, -2)


class Block:
  def __init__(self, d: int = D, h: int = H, kv: int = KV, hd: int = HD, f: int = F, eps: float = RMS_EPS):
    self.h, self.kv, self.hd = h, kv, hd
    self.norm1 = nn.RMSNorm(d, eps=eps)
    self.wq = nn.Linear(d, h * hd, bias=False)
    self.wk = nn.Linear(d, kv * hd, bias=False)
    self.wv = nn.Linear(d, kv * hd, bias=False)
    self.wo = nn.Linear(h * hd, d, bias=False)
    self.norm2 = nn.RMSNorm(d, eps=eps)
    self.w_gate = nn.Linear(d, f, bias=False)
    self.w_up = nn.Linear(d, f, bias=False)
    self.w_down = nn.Linear(f, d, bias=False)

  @function
  def __call__(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    prefix = x.shape[:-1]
    h1 = self.norm1(x)
    c, s = cos.unsqueeze(-2), sin.unsqueeze(-2)
    q = rope(self.wq(h1).reshape(*prefix, self.h, self.hd), c, s)
    k = rope(self.wk(h1).reshape(*prefix, self.kv, self.hd), c, s)
    v = self.wv(h1).reshape(*prefix, self.kv, self.hd)
    mid = x + self.wo(causal_gqa(q, k, v).reshape(*prefix, self.h * self.hd))
    h2 = self.norm2(mid)
    return mid + self.w_down(self.w_gate(h2).silu() * self.w_up(h2))


class Llama3:
  def __init__(
    self,
    layers: int = LAYERS,
    d: int = D,
    h: int = H,
    kv: int = KV,
    hd: int = HD,
    f: int = F,
    vocab: int = VOCAB,
    rope_scaling: bool = True,
  ):
    self.hd, self.rope_scaling = hd, rope_scaling
    self.embed = nn.Embedding(vocab, d)
    self.layers = [Block(d, h, kv, hd, f) for _ in range(layers)]
    self.norm = nn.RMSNorm(d, eps=RMS_EPS)

  def __call__(self, tokens: Tensor) -> Tensor:
    cos, sin = rope_freqs(tokens.shape[-1], self.hd, ROPE_THETA, scaling=self.rope_scaling)
    x = self.embed(tokens)
    for layer in self.layers:
      x = layer(x, cos, sin)
    return self.norm(x) @ self.embed.weight.T


def loss(logits: Tensor, targets: Tensor) -> Tensor:
  """Mean cross-entropy loss over the last dimension."""
  lsm = logits.log_softmax(-1)
  if targets.ndim == logits.ndim:
    return (-(lsm * targets).sum(-1)).mean()
  return (-lsm.gather(-1, targets.unsqueeze(-1)).squeeze(-1)).mean()


def reference(length: int = 32, *, with_loss: bool = False) -> Tensor:
  """Symbolic Llama 3 1B reference graph for whole-model offline verification."""
  tokens = param(0, (length,), dtypes.i32)
  targets = param(1, (length,), dtypes.i32) if with_loss else None
  model = Llama3()
  bind_params(model, start=2 if with_loss else 1)
  logits = model(tokens)
  return loss(logits, targets) if targets is not None else logits
