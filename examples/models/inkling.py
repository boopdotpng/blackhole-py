"""Inkling 2 Mini text prefill from an empty history. Logical weights, single sequence, last-token logits."""
import math
from tinybh import Tensor, bf16, bfp4, bfp8, f32, function, i32, param

D, H, KV, HD, REL, WINDOW = 2304, 24, 8, 128, 16, 1024
E, K, F = 128, 8, 1152

def rms(x):
  return x * ((x*x).mean(-1, keepdim=True) + 1e-6).rsqrt()

def clip(x, limit):
  return x * (((x*x).sum(-1, keepdim=True) + 1e-12).rsqrt() * limit).minimum(1.)

def sconv(x, taps, dyn=None):
  """Causal four-tap filter. Tap zero multiplies the current sample."""
  history = x.pad(((3, 0),) + (None,)*(x.ndim-1))
  weights = taps if dyn is None else taps + dyn.unsqueeze(-1)
  return (x + sum(history[3-i:3-i+x.shape[0]] * weights[..., i, :] for i in range(4))) / (math.sqrt(5) if dyn is None else 3.)

@function
def mix(rows, queries):
  # [T, streams, D] -> [T, queries, D]
  values = rms(rows)
  return ((queries @ values.transpose(-1, -2)) / math.sqrt(D)).softmax(-1) @ values

@function
def control(x, msg, down, fg):
  pair = rms(x.expand(msg.shape)).cat(rms(msg), dim=-1)
  hidden = (pair.unsqueeze(-2) @ down).squeeze(-2)
  forget, gain = (hidden.unsqueeze(-2) @ fg).squeeze(-2).tanh().chunk(2, dim=-1)
  return (1-forget)*x + gain*msg

def route(x, router, bias):
  scores = (x @ router.T).sigmoid()
  _, ids = (scores + bias).topk(K)
  chosen = scores.gather(1, ids)
  return ids, chosen / (chosen.sum(-1, keepdim=True) + 1e-20) * 8.

@function
def moe(x, norm, router, bias, w13, w2, taps):
  x = rms(x) * norm
  ids, weights = route(x, router, bias)
  gate, up = (x[:, None, None, :] @ w13[ids]).squeeze(-2).chunk(2, dim=-1)
  act = (gate/4).tanh()*4 * gate.sigmoid() * (up/25).tanh()*25
  parts = (act.unsqueeze(-2) @ w2[ids]).squeeze(-2)
  return sconv((parts * weights.unsqueeze(-1)).sum(1), taps)

def attend(q, k, v, r, rel, sink, gate, full):
  t = q.shape[0]
  pos = Tensor.arange(t)
  back = pos[:, None] - pos[None, :]
  if full:
    tau = 1 + 0.1 * ((pos+1)/8192).maximum(1.).log()
    q, r = q*tau[:, None, None], r*tau[:, None, None]
  # Beyond the relative table the learned bias is zero, even for global attention.
  bias = (r.transpose(0, 1) @ rel).gather(2, back.clip(0, WINDOW-1).expand(H, t, t))
  k, v = (a.transpose(0, 1).repeat_interleave(H//KV, dim=0) for a in (k, v))
  scores = (q.transpose(0, 1) @ k.transpose(1, 2)) / math.sqrt(HD) + (back < WINDOW).where(bias, 0.)
  valid = back >= 0 if full else (back >= 0) & (back < WINDOW)
  logits = valid.where(scores, -math.inf).cat(sink.T.unsqueeze(-1), dim=-1)
  return (logits.softmax(-1)[:, :, :-1] @ v).transpose(0, 1) * gate.sigmoid()

@function
def attention(x, norm, wq, wk, wv, wg, wr, ws, qs, rs, rel, kt, vt, wo, taps, dk, dv):
  t, full = x.shape[0], dk is not None
  h = rms(x) * norm
  qx, kx, vx = (h[:, i if full else 0] for i in range(3))
  q = clip((qx @ wq).reshape(t,H,HD)*qs, math.sqrt(512))
  r = clip((qx @ wr).reshape(t,H,REL)*rs, 8.)
  def kv(src, w, taps, dyn):
    coeff = (src @ dyn).reshape(t,KV,4) if full else None
    return sconv((src @ w).reshape(t,KV,HD), taps, coeff)
  k, v = clip(kv(kx, wk, kt, dk), math.sqrt(512)), rms(kv(vx, wv, vt, dv))
  out = attend(q, k, v, r, rel, qx @ ws, (qx @ wg).reshape(t,H,HD), full)
  return sconv(out.reshape(t,H*HD) @ wo, taps)

def prefill(tokens, weight):
  """weight(name, shape, dtype) supplies logical tensors. Repeated passes reuse the same weights."""
  def w(name, *shape, dtype=bf16): return weight(name, shape, dtype)
  streams = [rms(w("embed", 201024, D)[tokens].cast(f32)) * w("embed_norm", D, dtype=f32)]

  def visit(i, messages=None):
    full = i % 6 == 5
    def layer(name, *shape, dtype=bf16): return w(f"layers.{i}.{name}", *shape, dtype=dtype)
    def source(name, count):
      if i == 0 and name == "attn": return streams[0].unsqueeze(1)
      x = mix(Tensor.stack(*streams, dim=1), layer(name+"_query", count, D, dtype=f32))
      if messages is None: return x
      n = 3 if name == "attn" else 1
      start = 4*(i-6) + (0 if n == 3 else 3)
      return control(x, messages[:, start:start+n], layer(name+"_down", n, 2*D, 64), layer(name+"_fg", n, 64, 2*D))
    n = 3 if full else 1
    y = attention(source("attn", n), layer("norm", n, D, dtype=f32),
                  *(layer(name, D, width) for name, width in zip(("q","k","v","gate","r","sink"), (H*HD,KV*HD,KV*HD,H*HD,H*REL,H))),
                  layer("qs", H, HD, dtype=f32), layer("rs", H, REL, dtype=f32), layer("rel", REL, WINDOW),
                  layer("kt", KV, 4, HD, dtype=f32), layer("vt", KV, 4, HD, dtype=f32), layer("o", H*HD, D),
                  layer("attn_taps", 4, D, dtype=f32), *(layer(d, D, KV*4) if full else None for d in ("dk","dv")))
    if i % 6 == 0: streams.append(y)
    else: streams[-1] = streams[-1] + y
    dt = bfp8 if i >= 20 else bfp4
    streams[-1] = streams[-1] + moe(source("mlp", 1).squeeze(1), layer("mlp_norm", D, dtype=f32),
      layer("router", E, D), layer("bias", E, dtype=f32), layer("w13", E, D, 2*F, dtype=dt),
      layer("w2", E, F, D, dtype=dt), layer("mlp_taps", 4, D, dtype=f32))

  for i in range(6): visit(i)
  initial = streams.copy()
  messages = None
  for cycle in range(3):
    if cycle:
      messages = mix(Tensor.stack(*streams[2:], dim=1), w("message_queries", 48, D, dtype=f32))
      streams = initial.copy()
    for i in range(6, 18): visit(i, messages)
  for i in range(18, 24): visit(i)
  out = mix(Tensor.stack(*streams, dim=1), w("output_query", 1, D, dtype=f32))[-1, 0]
  logits = (rms(out) * w("norm", D, dtype=f32)) @ w("unembed", D, 200058)
  return (logits / 30).tanh() * 30

def reference(length=32):
  inputs = {"tokens": param(0, (length,), i32)}
  def weight(name, shape, dtype):
    if name not in inputs: inputs[name] = param(len(inputs), shape, dtype)
    return inputs[name]
  return prefill(inputs["tokens"], weight)
