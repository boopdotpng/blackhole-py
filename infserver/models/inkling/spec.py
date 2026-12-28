"""Inkling 2 Mini text prefill mathematical reference (`class Model` + `nn`)."""

from __future__ import annotations

import math

from tinybh import dtypes
from tinybh.verify import Tensor, function, nn
from tinybh.verify.tg import bind_params, param

D, H, KV, HD, REL, WINDOW = 2304, 24, 8, 128, 16, 1024
E, K, F = 128, 8, 1152
VOCAB = 201024
OUT_VOCAB = 200058


def clip(x: Tensor, limit: float) -> Tensor:
  return x * (((x * x).sum(-1, keepdim=True) + 1e-12).rsqrt() * limit).minimum(1.0)


def sconv(x: Tensor, taps: Tensor, dyn: Tensor | None = None) -> Tensor:
  """Causal four-tap filter. Tap zero multiplies the current sample."""
  history = x.pad(((3, 0),) + (None,) * (x.ndim - 1))
  weights = taps if dyn is None else taps + dyn.unsqueeze(-1)
  return (x + sum(history[3 - i : 3 - i + x.shape[0]] * weights[..., i, :] for i in range(4))) / (math.sqrt(5) if dyn is None else 3.0)


@function
def mix(rows: Tensor, queries: Tensor) -> Tensor:
  values = rows.rmsnorm(eps=1e-6)
  return ((queries @ values.transpose(-1, -2)) / math.sqrt(D)).softmax(-1) @ values


@function
def control(x: Tensor, msg: Tensor, down: Tensor, fg: Tensor) -> Tensor:
  pair = x.expand(msg.shape).rmsnorm(eps=1e-6).cat(msg.rmsnorm(eps=1e-6), dim=-1)
  hidden = (pair.unsqueeze(-2) @ down).squeeze(-2)
  forget, gain = (hidden.unsqueeze(-2) @ fg).squeeze(-2).tanh().chunk(2, dim=-1)
  return (1 - forget) * x + gain * msg


def attend(q: Tensor, k: Tensor, v: Tensor, r: Tensor, rel: Tensor, sink: Tensor, gate: Tensor, full: bool) -> Tensor:
  t = q.shape[0]
  pos = Tensor.arange(t)
  back = pos[:, None] - pos[None, :]
  if full:
    tau = 1 + 0.1 * ((pos + 1) / 8192).maximum(1.0).log()
    q, r = q * tau[:, None, None], r * tau[:, None, None]
  bias = (r.transpose(0, 1) @ rel).gather(2, back.clip(0, WINDOW - 1).expand(H, t, t))
  k, v = (a.transpose(0, 1).repeat_interleave(H // KV, dim=0) for a in (k, v))
  scores = (q.transpose(0, 1) @ k.transpose(1, 2)) / math.sqrt(HD) + (back < WINDOW).where(bias, 0.0)
  valid = back >= 0 if full else (back >= 0) & (back < WINDOW)
  logits = valid.where(scores, -math.inf).cat(sink.T.unsqueeze(-1), dim=-1)
  return (logits.softmax(-1)[:, :, :-1] @ v).transpose(0, 1) * gate.sigmoid()


class AttentionBlock:
  def __init__(self, full: bool):
    self.full = full
    n = 3 if full else 1
    self.norm = Tensor.empty(n, D)
    self.wq = nn.Linear(D, H * HD, bias=False)
    self.wk = nn.Linear(D, KV * HD, bias=False)
    self.wv = nn.Linear(D, KV * HD, bias=False)
    self.wgate = nn.Linear(D, H * HD, bias=False)
    self.wr = nn.Linear(D, H * REL, bias=False)
    self.wsink = nn.Linear(D, H, bias=False)
    self.qs = Tensor.empty(H, HD)
    self.rs = Tensor.empty(H, REL)
    self.rel = Tensor.empty(REL, WINDOW)
    self.kt = Tensor.empty(KV, 4, HD)
    self.vt = Tensor.empty(KV, 4, HD)
    self.wo = nn.Linear(H * HD, D, bias=False)
    self.taps = Tensor.empty(4, D)
    self.dk = nn.Linear(D, KV * 4, bias=False) if full else None
    self.dv = nn.Linear(D, KV * 4, bias=False) if full else None

  @function
  def __call__(self, x: Tensor) -> Tensor:
    t = x.shape[0]
    h = x.rmsnorm(eps=1e-6) * self.norm
    qx, kx, vx = (h[:, i if self.full else 0] for i in range(3))
    q = clip(self.wq(qx).reshape(t, H, HD) * self.qs, math.sqrt(512))
    r = clip(self.wr(qx).reshape(t, H, REL) * self.rs, 8.0)
    def kv(src, proj, taps, dyn):
      coeff = dyn(src).reshape(t, KV, 4) if dyn is not None else None
      return sconv(proj(src).reshape(t, KV, HD), taps, coeff)
    k = clip(kv(kx, self.wk, self.kt, self.dk), math.sqrt(512))
    v = kv(vx, self.wv, self.vt, self.dv).rmsnorm(eps=1e-6)
    out = attend(q, k, v, r, self.rel, self.wsink(qx), self.wgate(qx).reshape(t, H, HD), self.full)
    return sconv(self.wo(out.reshape(t, H * HD)), self.taps)


class MoEBlock:
  def __init__(self):
    self.norm = nn.RMSNorm(D, eps=1e-6)
    self.router = nn.Linear(D, E, bias=False)
    self.bias = Tensor.empty(E)
    self.w13 = Tensor.empty(E, D, 2 * F)
    self.w2 = Tensor.empty(E, F, D)
    self.taps = Tensor.empty(4, D)

  @function
  def __call__(self, x: Tensor) -> Tensor:
    x = self.norm(x)
    scores = self.router(x).sigmoid()
    _, ids = (scores + self.bias).topk(K)
    chosen = scores.gather(1, ids)
    weights = chosen / (chosen.sum(-1, keepdim=True) + 1e-20) * 8.0
    gate, up = (x[:, None, None, :] @ self.w13[ids]).squeeze(-2).chunk(2, dim=-1)
    act = (gate / 4).tanh() * 4 * gate.sigmoid() * (up / 25).tanh() * 25
    parts = (act.unsqueeze(-2) @ self.w2[ids]).squeeze(-2)
    return sconv((parts * weights.unsqueeze(-1)).sum(1), self.taps)


class InklingLayer:
  def __init__(self, idx: int):
    self.full = idx % 6 == 5
    n = 3 if self.full else 1
    self.attn_query = None if idx == 0 else Tensor.empty(n, D)
    self.mlp_query = Tensor.empty(1, D)
    self.attn_down = Tensor.empty(n, 2 * D, 64) if 6 <= idx < 18 else None
    self.attn_fg = Tensor.empty(n, 64, 2 * D) if 6 <= idx < 18 else None
    self.mlp_down = Tensor.empty(1, 2 * D, 64) if 6 <= idx < 18 else None
    self.mlp_fg = Tensor.empty(1, 64, 2 * D) if 6 <= idx < 18 else None
    self.attn = AttentionBlock(self.full)
    self.moe = MoEBlock()


class Inkling:
  def __init__(self):
    self.embed = nn.Embedding(VOCAB, D)
    self.embed_norm = nn.RMSNorm(D, eps=1e-6)
    self.layers = [InklingLayer(i) for i in range(24)]
    self.message_queries = Tensor.empty(48, D)
    self.output_query = Tensor.empty(1, D)
    self.norm = nn.RMSNorm(D, eps=1e-6)
    self.unembed = nn.Linear(D, OUT_VOCAB, bias=False)

  def __call__(self, tokens: Tensor) -> Tensor:
    streams = [self.embed_norm(self.embed(tokens))]

    def visit(i: int, messages: Tensor | None = None):
      layer = self.layers[i]
      def source(query, down, fg, is_attn: bool):
        if query is None: return streams[0].unsqueeze(1)
        x = mix(Tensor.stack(*streams, dim=1), query)
        if messages is None: return x
        n = 3 if (is_attn and layer.full) else 1
        start = 4 * (i - 6) + (0 if is_attn else 3)
        return control(x, messages[:, start : start + n], down, fg)

      y = layer.attn(source(layer.attn_query, layer.attn_down, layer.attn_fg, True))
      if i % 6 == 0: streams.append(y)
      else: streams[-1] = streams[-1] + y
      streams[-1] = streams[-1] + layer.moe(source(layer.mlp_query, layer.mlp_down, layer.mlp_fg, False).squeeze(1))

    for i in range(6): visit(i)
    initial = streams.copy()
    messages = None
    for cycle in range(3):
      if cycle:
        messages = mix(Tensor.stack(*streams[2:], dim=1), self.message_queries)
        streams = initial.copy()
      for i in range(6, 18): visit(i, messages)
    for i in range(18, 24): visit(i)
    out = mix(Tensor.stack(*streams, dim=1), self.output_query)[-1, 0]
    logits = self.unembed(self.norm(out))
    return (logits / 30).tanh() * 30


def reference(length: int = 32) -> Tensor:
  """Symbolic Inkling 2 Mini prefill reference for `length` tokens (last-token logits)."""
  tokens = param(0, (length,), dtypes.i32)
  model = Inkling()
  bind_params(model, start=1)
  return model(tokens)
