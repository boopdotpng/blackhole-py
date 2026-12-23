"""Inkling 2 Mini, a looped MoE transformer, on Blackhole: 1:1 hardware kernels, offline trace/compile, golden check, CLI.

Generate:  python3 -m examples.inkling --prompt "The capital of France is" --tokens 24
Check:     python3 -m examples.inkling --golden
Offline:   python3 -m examples.inkling --check"""
from __future__ import annotations
import argparse, base64, functools, json, math, operator, time
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator
import numpy as np
import torch
from safetensors import safe_open
from tinybh import (A, B, D, BF16, F32, I32, CommandGraph, Gather, Param, Send, Tensor, all_cores, axis, coord, copy,
                    core, dtypes, empty, exp, fabs, kernel, l1, lane, loop, mm, on, pack, recip, rect, rsqrt, scalar,
                    sigmoid, stored_rows, tanh)
from tinybh.helpers import prod, round_up
from tinybh.hw.program import L1_END
from tinybh.viz import profile_marker

BFP4, BFP8, CORES = dtypes.bfp4, dtypes.bfp8, 138
WIDTH, NT = 2304, 9
WEIGHTS = Path(__file__).resolve().parents[2] / "weights/inkling-2-mini"

# Fused q/gate/r/k/v/sink(/dyn) output layout in blocks of 32 floats (a GEMV job), tiles of 8 rows, and rows of 16:
#   blocks   0: q [24, 128]   96: gate [24, 128]   192: r [24, 16]   204: k [8, 128]   236: v [8, 128]   268: sink [24]
#   and in full attention layers 269, 270: dynamic parts [8, 4] of k and v convolutions
QKV_BLOCKS = (269, 271)
QKV_K_T8, QKV_R_ROW, QKV_SINK_ROW, QKV_DYN_ROW = 51, 384, 536, 538

# Row-balanced job schedules across Blackhole's 14x10-2 worker grid (bottom rows have higher NoC0 DRAM BW)
ROW_144 = (14, 14, 14, 14, 14, 14, 14, 14, 13, 19)
ROW_269 = (14, 14, 14, 14, 24, 28, 32, 39, 44, 46)
ROW_271 = (14, 14, 14, 14, 24, 28, 32, 40, 44, 47)
ROW_288 = (28, 28, 28, 28, 28, 28, 28, 28, 32, 32)

def select(i, pairs):
  return functools.reduce(lambda x, r: (i >= r[0]).where(r[1], x), pairs[1:], pairs[0][1])

def gemv(W, x, *, d=None, p=None):
  outer, inner, n = W.shape[:3]
  if W.dtype in dtypes.bfps: n //= stored_rows(16, W.dtype)
  x = x.reshape(outer, inner, 1, 16)
  acc = empty((n, 1, 16))
  for o in loop(outer):
    w = copy(W[o], d=d)
    for i in loop(inner):
      acc = mm(acc, A(w[i], T=W.dtype in dtypes.bfps), B(x[o, i]), p=p)
  return acc

VECTOR = (NT, 1, 16, 16)
SCALAR = (1, 1, 16)
ALL = (0, 1, 2)

def inv_rms(x):
  return rsqrt((x * x).sum(ALL) / WIDTH + 1e-6)

def mix(rows, query):
  """Softmax attention over the RMS-normalized residual streams."""
  n, q = rows.shape[0], D(query)
  scores, inv = D(-1e30, SCALAR), D(0., SCALAR)
  for i in loop(n):
    x = D(rows[i])
    r = D(inv_rms(x))
    score = (x * q).sum(ALL) * r / math.sqrt(WIDTH)
    scores = D(lane().eq(i).where(score, scores), to=scores)
    inv = D(lane().eq(i).where(r, inv), to=inv)
  scores = D((lane() < n).where(exp(scores - scores.max()), 0.))
  weights = pack(D(scores * recip(scores.sum()) * inv)).reshape(-1)
  out = D(0., VECTOR)
  for i in loop(n): out = D(out + D(rows[i]) * weights[i], to=out)
  return out

def clip(v, limit, *scale):
  s = (v * v).sum(ALL)
  return D(functools.reduce(operator.mul, scale, v * (rsqrt(s + 1e-12) * limit).minimum(1.)))

def sconv(x, old, w, pos, scale=1/math.sqrt(5), dyn=None):
  """Four-tap convolution over a circular history, with optional dynamic weights."""
  def tap(k):
    weight = D(w[k])
    return weight if dyn is None else weight + dyn[k]
  x = D(x * (tap(0) + 1.))
  for k in (1, 2, 3):
    y = x + D(old[(pos + 4 - k) & 3]) * tap(k)
    x = D(y * scale if k == 3 else y)
  return x

@kernel(cores=1)
def embed(table, tokens, gamma, streams, pos):
  tok = scalar(copy(tokens[pos.clamp(0, tokens.shape[0]-1)])[0, 0]).clamp(0, table.shape[0]-1)
  src, gl = copy(table[tok]), copy(gamma)
  v = empty(VECTOR)
  for i in range(0, NT, 3): v = D(A(src[i:i+3]), to=v[i:i+3])
  copy(pack(D(v * inv_rms(v) * D(gl))), streams[0])

@kernel(cores=NT)
def copy_rows(streams, *, moves):
  for a, b in moves: copy(copy(streams[a, core.id]), streams[b, core.id])

@kernel(cores=48)
def mix_messages(streams, queries, out, *, row):
  rows = copy(streams[row:row+2], route=all_cores())
  copy(pack(mix(rows, copy(queries[core.id]))), out[core.id])

@functools.cache
def controller(n, w=4):
  @kernel(cores=(n*w, 9))
  def control_fused(streams, queries, messages, W_down, W_fg, out, first, *, n_s):
    """Each controller splits its rectangle between mixing and message processing."""
    group, half = w * 9, w * 9 // 2
    k_down, n_out = 144 // half, 144 // group
    j, lx = core.x // w, core.x % w
    local, lead_x = lx * 9 + core.y, j * w
    idx = j * group + local
    is_mix, is_lead = lx < (w // 2), local.eq(0)
    first = first.clamp(0, messages.shape[0] * (4 if n == 3 else 1) - 1)
    rows = copy(streams[:n_s], route=all_cores())
    q = copy(queries, route=all_cores())
    msg = copy(messages[first // 4, :3] if n == 3 else messages[first], route=all_cores())
    down, fg = copy(W_down[idx]), copy(W_fg[idx])
    row = l1(VECTOR)
    with on(is_mix): pack(mix(rows, q[j % queries.shape[0]]), row)
    with on(~is_mix): pack(D(msg[j] if n == 3 else msg), row)

    partner = (lx + w // 2) % w
    peer = coord(lead_x + partner, core.y)
    slices = row.reshape(group, n_out, 1, 16)
    other = l1((n_out, 1, 16))
    copy(slices[partner * 9 + core.y], other, Send(peer, peer))
    x = D(row)
    xb = pack(D(x * inv_rms(x)), dtype=BF16).reshape(half, k_down, 1, 16)[local % half]
    part = empty((4, 1, 16))
    for k in loop(k_down): part = mm(part, A(down[k]), B(xb[k]))
    parts = l1((group, 4, 1, 16))
    copy(pack(part), parts[local], Gather(coord(lead_x, 0)))
    reduced = l1((4, 1, 16), BF16)
    with on(is_lead):
      acc = D(0., (1, 4, 16))
      p = parts.reshape(group // 4, 4, 1, 4, 16)
      for i in loop(group // 4): acc = D(sum((D(p[i, k]) for k in range(4)), acc), to=acc)
      pack(acc, reduced.reshape(1, 4, 16))
    copy(reduced, reduced, rect(lead_x, 0, w, 9, lead_x, 0, 1))
    def project(i):
      acc = empty((n_out, 1, 16))
      for k in loop(4): acc = mm(acc, A(fg[i, k]), B(reduced[k]))
      return D(tanh(acc))
    f, g = project(0), project(1)
    a, b = D(slices[local]), D(other)
    y = (1. - f) * is_mix.where(a, b) + g * is_mix.where(b, a)
    copy(pack(D(y)), out[j, local])
  return control_fused

def prepared_all(src, gamma, query, n_s, rows):
  s = copy(src[:n_s], route=all_cores())
  g = copy(gamma[:rows], route=all_cores())
  q = copy(query[:rows], route=all_cores()) if query is not None else None
  out = l1((rows, *VECTOR), BF16)
  for r in loop(rows):
    x = D(s[r]) if q is None else mix(s, q[r])
    pack(D(x * inv_rms(x) * D(g[r])), out[r])
  return out.reshape(rows, 16 * NT, 1, 16)

@kernel(cores=CORES)
def qkv_project(src, gamma, W, y, query=None, *, n, x_map, n_s):
  rows = len({r for _, r in x_map})
  xs = prepared_all(src, gamma, query, n_s, rows)
  base, cnt = axis(n, "core", skew=ROW_271 if n == 271 else ROW_269)
  for step in loop(cnt):
    job = base + step
    copy(pack(gemv(W[job], xs[select(job, x_map)] if rows > 1 else xs[0])), y[job])

@kernel(cores=CORES)
def kv_attend(qkv, kv_ring, kv_w, q_scale, r_scale, rel, tau, cache, y, attn_l1, pos, *, ctx, full, heads=24, extent=1024):
  """24 query heads perform online softmax, then all cores receive the result."""
  h = core.id
  active, kv, g = h < heads, h // 3, h % 3
  head_out = l1((1, 8, 16), BF16)
  pos = pos.clamp(0, ctx - 1 if full else tau.shape[0] * 16 - 1)
  with on(active):
    qkv_r = qkv.reshape(-1, 1, 1, 16)
    def current(i):
      raw = copy(qkv[QKV_K_T8 + 8*i + kv])
      old, w = copy(kv_ring[i, kv]), copy(kv_w[i, kv])
      dyn = None
      if full:
        coeff = copy(qkv_r[QKV_DYN_ROW + 2*i + kv // 4])
        dyn = [coeff[0, 0, kv % 4 * 4 + k] for k in range(4)]
      copy(raw, kv_ring[i, kv, pos & 3], where=g.eq(i))
      v = sconv(D(raw), old, w, pos, 1/3 if full else 1/math.sqrt(5), dyn)
      v = clip(v, math.sqrt(512)) if i == 0 else D(v * rsqrt((v*v).sum() / 128 + 1e-6))
      copy(pack(v), cache[kv, pos % ctx, i], where=g.eq(i))
      return v
    k_cur, v_cur = current(0), current(1)
    scale = [copy(tau[pos // 16])[0, pos % 16]] if full else []
    last = pos if full else pos.min(extent - 1)
    sink = copy(qkv_r[QKV_SINK_ROW + h // 16])
    r = D(D(copy(qkv_r[QKV_R_ROW + h])) * D(copy(r_scale[h])))
    rb = pack(clip(r, 8., *scale), dtype=BF16)
    lr = l1((16, 4, 1, 16))
    for i in loop(16):
      pack(mm(empty((4, 1, 16)), A(copy(rel[i], d=2)), B(rb)), lr[i])
    bias = lr.reshape(-1)
    q = clip(D(D(copy(qkv[h])) * D(copy(q_scale[h]))), math.sqrt(512), *scale)
    m = D(sink[0, 0, h % 16], q.shape)

    def weights(k, offset):
      s = D((q * k).sum() * (128**-0.5) + offset)
      e = D(exp(-fabs(s - m)))
      return s, (s > m).where(e, 1.), (s > m).where(1., e)
    s, a, b = weights(k_cur, bias[0])
    o, l, m = D(v_cur * b), D(a + b), D(m.maximum(s))
    for i in loop(last):
      back = last - i
      at = i if full else (pos + ctx - back) % ctx
      pair = copy(cache[kv, at], d=4)
      s, a, b = weights(D(pair[0]), (back < extent).where(bias[back.clamp(0, extent-1)], 0.))
      o = D(o * a + D(pair[1]) * b, to=o)
      l = D(l * a + b, to=l)
      m = D(m.maximum(s), to=m)
    pack(D(o * recip(l) * sigmoid(D(copy(qkv[heads + h])))), head_out)
    copy(head_out, y[h])
  copy(head_out, attn_l1.reshape(heads, 1, 8, 16)[h], Gather(coord(0, 0), where=active))
  copy(attn_l1, attn_l1, all_cores())

@kernel(cores=128)
def load_attn_out_l1(W_dram, W_l1):
  copy(W_dram[core.id % 16, core.id // 16], W_l1)

def residual(x, ring, w, stream, pos, boundary=False):
  old, taps = copy(ring), copy(w)
  if not boundary: res = copy(stream)
  copy(pack(x), ring[pos & 3])
  y = sconv(x, old, taps, pos)
  copy(pack(y if boundary else D(y + D(res))), stream)

@kernel(cores=128)
def attn_out_l1(attn_l1, W_l1, ring, w, streams, pos, row, *, boundary):
  """16 output groups of nine tiles each, with eight K splits sharing a gather."""
  out_g, kp = core.id % 16, core.id // 16
  xk = attn_l1.reshape(8, 24, 1, 16)[kp]
  part = l1((3, 3, 1, 16))
  for j in range(3):
    acc = empty((3, 1, 16))
    for k in loop(24): acc = mm(acc, A(W_l1[j, k]), B(xk[k]))
    pack(acc, part[j])
  parts = l1((8, 9, 1, 16))
  copy(part.reshape(9, 1, 16), parts[kp], Gather(coord(out_g // 10, out_g % 10)))
  with on(kp.eq(0)):
    acc = D(parts[0])
    for k in loop(1, 8): acc = D(acc + D(parts[k]), to=acc)
    residual(acc, ring[out_g], w[out_g], streams[row.clamp(0, 8), out_g], pos, boundary)

@kernel(cores=CORES)
def attn_out(attn_l1, W, ring, w, streams, pos, row, *, boundary):
  base, cnt = axis(144, "core", skew=ROW_144)
  for step in loop(cnt):
    job = base + step
    residual(gemv(W[job], attn_l1), ring[job], w[job], streams[row.clamp(0, 8), job], pos, boundary)

@kernel(cores=128)
def load_router_l1(W_dram, W_l1):
  copy(W_dram[core.id % 8, core.id // 8], W_l1)

@kernel(cores=CORES)
def route_topk8(src, gamma, W, bias_l1, hn, logits, ids, wts, hn_l1, ids_l1, wts_l1, query=None, *, n_s=1, scale=8., in_l1=True):
  """128 cores compute the router projection. Core 0 selects and broadcasts eight experts."""
  active, kp, out_i = core.id < 128, core.id // 8, core.id % 8
  s, g = copy(src[:n_s], route=all_cores()), copy(gamma[:1], route=all_cores())
  x = D(s[0]) if query is None else mix(s, copy(query[:1], route=all_cores())[0])
  pack(D(x * inv_rms(x) * D(g[0])), hn_l1.reshape(*VECTOR))
  copy(hn_l1, hn, where=core.id.eq(0))
  part = l1(SCALAR)
  with on(active):
    wt = W if in_l1 else copy(W[out_i, kp])
    xk = hn_l1.reshape(16, 9, 1, 16)[kp]
    acc = empty(SCALAR)
    for k in loop(9): acc = mm(acc, A(wt[k]), B(xk[k]))
    pack(acc, part)
  lg = l1((16, 8, 1, 1, 16))
  copy(part, lg[kp, out_i], Gather(coord(0, 0), where=active))
  with on(core.id.eq(0)):
    lgt = lg.reshape(16, 1, 8, 16)
    acc = D(0., (1, 8, 16))
    for p in range(0, 16, 4): acc = D(sum((D(lgt[p+i]) for i in range(4)), acc))
    copy(pack(acc), logits[0])
    sc = D(sigmoid(acc))
    key, scores = D(sc + D(bias_l1)), pack(sc).reshape(-1)
    ln = lane().cast(F32)
    chosen = D(0, SCALAR, I32)
    for k in loop(8):
      best = (key < key.max()).where(-999., -ln).max()
      chosen = D(lane().eq(k).where((-best).cast(I32), chosen), to=chosen)
      key = D(ln.eq(-best).where(-1e30, key), to=key)
    expert = pack(chosen, ids_l1).reshape(-1)
    w = D(0., SCALAR)
    for k in loop(8): w = D(lane().eq(k).where(scores[scalar(expert[k]).clamp(0, 127)], w), to=w)
    pack(D(w * recip(w.sum() + 1e-20) * scale), wts_l1)
    copy(ids_l1, ids[0])
    copy(wts_l1, wts[0])
  copy(ids_l1, ids_l1, all_cores())
  copy(wts_l1, wts_l1, all_cores())

@kernel(cores=CORES)
def moe_up(hn_l1, W, ids_l1, wts_l1, act_l1, *, gate_cap=4., up_cap=25.):
  """Reuse SrcB for the gate and up projections, then gather the weighted activations."""
  base, cnt = axis(144, "core", skew=ROW_144)
  out = l1((2, 4, 1, 16), BF16)
  ids, wts = ids_l1.reshape(-1), wts_l1.reshape(-1)
  for step in loop(cnt):
    e, nb = (base + step) // 18, (base + step) % 18
    expert = scalar(ids[e]).clamp(0, W.shape[0]-1)
    g, u = empty((4, 1, 16)), empty((4, 1, 16))
    for o in loop(12):
      wg, wu = copy(W[expert, 0, nb, o], d=4), copy(W[expert, 1, nb, o], d=4)
      for i in loop(12):
        b = B(hn_l1[o * 12 + i])
        g = mm(g, A(wg[i], T=True), b, p=3)
        u = mm(u, A(wu[i], T=True), b, p=3)
    up = D(tanh(u / up_cap) * wts[e])
    pack(D(tanh(g / gate_cap) * up * sigmoid(g) * (gate_cap * up_cap)), out[step])
  act = act_l1.reshape(144, 4, 1, 16)
  copy(out[0], act[base], Gather(coord(0, 0)))
  copy(out[1], act[base+1], Gather(coord(0, 0), where=cnt.eq(2)))
  copy(act_l1, act_l1, all_cores())

@kernel(cores=CORES)
def moe_down(act_l1, W, ids_l1, y):
  base, cnt = axis(288, "core", skew=ROW_288)
  for step in loop(cnt):
    e, nb = (base + step) // 36, (base + step) % 36
    expert = scalar(ids_l1.reshape(-1)[e]).clamp(0, W.shape[0]-1)
    copy(pack(gemv(W[expert, nb], act_l1[e], d=3, p=3)), y[e, nb])

@kernel(cores=72)
def moe_add(parts, ring, w, streams, pos, row):
  c = core.id
  p = copy(parts[:, c])
  x = D(D(p[0]) + D(p[1]) + D(p[2]) + D(p[3]))
  x = D(sum((D(p[i]) for i in range(4, 8)), x))
  residual(x, ring[c], w[c], streams[row.clamp(0, 8), c], pos)

@kernel(cores=CORES)
def unembed(src, gamma, query, W, logits, best_v, best_i, *, n_s, cap, blocks=3126):
  """Give the extra jobs to the bottom rows for DRAM bandwidth."""
  cx, cy, (base, more) = core.x, core.y, divmod(blocks, CORES)
  fast_id = (cy >= 8).where((9 - cy) * 13 + cx, 26 + (7 - cy) * 14 + cx)
  x = prepared_all(src, gamma, query, n_s, 1)[0]
  top, at = D(-1e30, (4, 1, 16)), D(0, (4, 1, 16), I32)
  for step in loop((fast_id < more).where(base + 1, base)):
    job = fast_id + step * CORES
    v = D(tanh(gemv(W[job], x) / cap) * cap)
    at = D((top < v).where(job, at), to=at)
    top = D(top.maximum(v), to=top)
    copy(pack(v, d=2), logits[job])
  copy(pack(top), best_v[core.id])
  copy(pack(at), best_i[core.id])

@kernel(cores=1)
def next_token(best_v, best_i, tokens, out, pos):
  tops, ats = copy(best_v), copy(best_i)
  top, at = D(-1e30, (1, 4, 16)), D(0, (1, 4, 16), I32)
  for i in loop(CORES):
    v, av = D(tops[i]), D(ats[i])
    at = D((top < v).where(av, at), to=at)
    top = D(top.maximum(v), to=top)
  best = (top < top.max()).where(-1e30, -((at << 6) + lane()).cast(F32)).max()
  tok = pack(D((-best).cast(I32))).reshape(4, 1, 16)[:1]
  copy(tok, tokens[pos.clamp(0, tokens.shape[0]-2) + 1])
  copy(tok, out[0])

@kernel(cores=1)
def load_bias(x, bias):
  copy(x, bias)

def tt(a:np.ndarray|torch.Tensor, *, dtype=None, shape:tuple[int, ...]|None=None) -> Tensor:
  if isinstance(a, torch.Tensor): a = (a.view(torch.uint16) if a.dtype is torch.bfloat16 else a).numpy()
  arr = np.ascontiguousarray(a, np.float32 if (a.dtype.kind == "f" and dtype is None) else a.dtype)
  return Tensor.from_numpy(arr, dtype=dtype, shape=shape)

def zeros(shape:tuple[int, ...], dtype=F32) -> Tensor: return Tensor.zeros(shape, dtype=dtype)
def bf16_np(t:Tensor) -> np.ndarray: return (t.numpy().ravel().astype(np.uint32) << 16).view(np.float32)

def faces(w:torch.Tensor, n:int=4) -> np.ndarray:
  """[N, K] -> bf16 [N / (16*n) rounded up, K/16, n, 16 (k), 16 (n)]"""
  a = w.to(torch.bfloat16).view(torch.uint16).numpy()
  a = np.pad(a, ((0, -a.shape[0] % (16 * n)), (0, 0)))
  return a.reshape(-1, n, 16, a.shape[1] // 16, 16).transpose(0, 3, 1, 4, 2)

class Inkling2Mini:
  def __init__(self, max_ctx:int=2048, layers:list[int]|None=None, head:bool=True, offline:bool=False):
    t0, self.offline = time.perf_counter(), offline
    self.cfg = json.loads((WEIGHTS / "nvfp4/config.json").read_text())["text_config"]
    cfg, lc = self.cfg, self.cfg["loop_config"]
    self.loop, self.passes, self.n_layers, self.max_ctx = range(lc["core_start"], lc["core_end"]), lc["num_passes"], cfg["num_hidden_layers"], max_ctx
    self.l1_floor = L1_END
    def _l1(shape, dtype, name=""):
      if not offline: return Tensor.l1(shape, dtype=dtype)
      self.l1_floor -= round_up(max(64, int(prod(shape)) * dtype.itemsize), 64)
      return Tensor.abstract_l1(shape, dtype=dtype, name=name)
    def _abs(shape, dtype=F32, name=""): return Tensor.abstract(shape, dtype=dtype, name=name)
    self._l1, self._abs = _l1, _abs
    if offline:
      self.embed_norm, self.norm, self.output_query = (_abs((NT, 1, 16, 16), F32, n) for n in ("embed_norm", "norm", "output_query"))
      self.message_queries = _abs((48, NT, 1, 16, 16), F32, "message_queries")
      if head:
        self.embed = _abs((cfg["vocab_size"], NT, 1, 16, 16), BF16, "embed")
        self.unembed = _abs((3126, 18, 8, 4, 16, 16), BF16, "unembed")
      self.layers = {i: self._abstract_layer(i) for i in (range(self.n_layers) if layers is None else layers)}
    else:
      self.f = safe_open(str(WEIGHTS / "tt.safetensors"), framework="pt")
      self.embed_norm, self.norm, self.output_query = (tt(self.get(n), shape=(NT, 1, 16, 16)) for n in ("embed_norm.weight", "norm.weight", "attn_res.output_query"))
      q, kv = (self.get(f"middle_cycle_cross_pass_{n}").reshape(-1, 2, WIDTH) for n in ("queries", "kv_queries"))
      self.message_queries = tt(torch.cat([q[:, :1], kv, q[:, 1:]], 1), shape=(48, NT, 1, 16, 16))
      if head:
        self.embed = tt(self.f.get_tensor("model.llm.embed.weight"), dtype=BF16, shape=(cfg["vocab_size"], NT, 1, 16, 16))
        self.unembed = tt(faces(self.f.get_tensor("model.llm.unembed.weight")[:cfg["unpadded_vocab_size"]]), dtype=BF16, shape=(3126, 18, 8, 4, 16, 16))
      self.layers = {i: self.load_layer(i) for i in (range(self.n_layers) if layers is None else layers)}
    mk = (lambda shp, dt=F32, k="": _abs(shp, dt, k)) if offline else (lambda shp, dt=F32, k="": zeros(shp, dt))
    self.s = SimpleNamespace(
      parts=mk((8, 36, 4, 1, 16), F32, "parts"),
      streams=mk((9, NT, 1, 16, 16), F32, "streams"),
      messages=mk((48, NT, 1, 16, 16), F32, "messages"),
      gated=mk((3, NT, 1, 16, 16), F32, "gated"),
      qkv=mk((QKV_BLOCKS[1] + 1, 2, 1, 16), F32, "qkv"),
      router=mk((1, 1, 8, 16), F32, "router"),
      wts=mk((1, 1, 1, 16), F32, "wts"),
      logits=mk((3126, 4, 1, 16), F32, "logits"),
      best_v=mk((CORES, 4, 1, 16), F32, "best_v"),
      best_i=mk((CORES, 4, 1, 16), I32, "best_i"),
      attn=mk((24, 1, 8, 16), BF16, "attn"),
      hn=mk((16 * NT, 1, 16), BF16, "hn"),
      ids=mk((1, 1, 1, 16), I32, "ids"),
      out=mk((1, 1, 1, 16), I32, "out"),
      attn_l1=_l1((192, 1, 16), BF16, "attn_l1"),
      hn_l1=_l1((144, 1, 16), BF16, "hn_l1"),
      ids_l1=_l1((1, 1, 16), I32, "ids_l1"),
      wts_l1=_l1((1, 1, 16), F32, "wts_l1"),
      act_l1=_l1((8, 72, 1, 16), BF16, "act_l1"),
    )
    scale = np.maximum(np.arange(1, -(-max_ctx // 16) * 16 + 1) / cfg["log_scaling_n_floor"], 1)
    tau_shp = (len(scale) // 16, 1, 16)
    self.tau = _abs(tau_shp, F32, "tau") if offline else tt(1 + cfg["log_scaling_alpha"] * np.log(scale), shape=tau_shp)
    self.reset([])
    if not offline: print(f"Loaded {len(self.layers)} layers in {time.perf_counter() - t0:.2f}s", flush=True)

  def _abstract_layer(self, i:int) -> SimpleNamespace:
    full, bits = i not in self.cfg["local_layer_ids"], (8 if i >= 20 else 4)
    wdt, wr = (BFP8, stored_rows(64, BFP8)) if bits == 8 else (BFP4, stored_rows(64, BFP4))
    o_in_l1, r_in_l1 = i in range(self.loop.start, self.loop.stop - 2), i in self.loop
    _l1, _abs = self._l1, self._abs
    l: dict[str, Tensor] = dict(
      bias=_l1((1, 8, 16), F32, f"l{i}.bias"),
      router=_l1((9, 1, 16, 16), BF16, f"l{i}.router_l1") if r_in_l1 else _abs((8, 16, 9, 1, 16, 16), BF16, f"l{i}.router"),
      o=_l1((3, 24, 3, 16, 16), BF16, f"l{i}.o_l1") if o_in_l1 else _abs((144, 24, 8, 1, 16, 16), BF16, f"l{i}.o"),
      qkv=_abs((QKV_BLOCKS[full], 36, 4, 2, 16, 16), BF16, f"l{i}.qkv"),
      q_scale=_abs((24, 1, 8, 16), F32, f"l{i}.q_scale"),
      r_scale=_abs((24, 1, 1, 16), F32, f"l{i}.r_scale"),
      rel=_abs((16, 4, 16, 16), BF16, f"l{i}.rel"),
      attn_conv=_abs((16, 4, 9, 1, 16) if o_in_l1 else (144, 4, 1, 1, 16), F32, f"l{i}.attn_conv"),
      mlp_conv=_abs((72, 4, 2, 1, 16), F32, f"l{i}.mlp_conv"),
      kv_conv=_abs((2, 8, 4, 1, 8, 16), F32, f"l{i}.kv_conv"),
      qkv_norms=_abs((3, NT, 1, 16, 16), F32, f"l{i}.qkv_norms"),
      mlp_norm=_abs((1, NT, 1, 16, 16), F32, f"l{i}.mlp_norm"),
      w13=_abs((128, 2, 18, 12, 12, wr, 16), wdt, f"l{i}.w13"),
      w2=_abs((128, 36, 6, 12, wr, 16), wdt, f"l{i}.w2"),
      mlp_query=_abs((1, NT, 1, 16, 16), F32, f"l{i}.mlp_query"),
    )
    if i: l["attn_query"] = _abs((3 if full else 1, NT, 1, 16, 16), F32, f"l{i}.attn_query")
    if i in self.loop:
      for who, n in (("akv", 3), ("mlp", 1)):
        l[who + "_down"] = _abs((n * 36, 8, 4, 16, 16), BF16, f"l{i}.{who}_down")
        l[who + "_fg"] = _abs((n * 36, 2, 4, 4, 16, 16), BF16, f"l{i}.{who}_fg")
    return SimpleNamespace(full=full, bits=bits, o_l1=o_in_l1, r_l1=r_in_l1, **l)

  @classmethod
  def trace_offline(cls, max_ctx:int=1024, compile_kernels:bool=True) -> tuple[CommandGraph, CommandGraph, Inkling2Mini]:
    m = cls(max_ctx=max_ctx, offline=True)
    body_g = CommandGraph(l1_limit=m.l1_floor, compile_kernels=compile_kernels)
    m.body(body_g, Param("pos", "i"))
    head_g = CommandGraph(l1_limit=m.l1_floor, compile_kernels=compile_kernels)
    m.head(head_g, Param("pos", "i"))
    return body_g, head_g, m

  def get(self, name:str) -> torch.Tensor: return self.f.get_tensor("model.llm." + name).float()
  def load_layer(self, i:int) -> SimpleNamespace:
    def get(name:str) -> torch.Tensor: return self.f.get_tensor(f"model.llm.layers.{i}.{name}")
    def f32(name:str) -> torch.Tensor: return get(name).float()
    def taps(name:str) -> torch.Tensor: return f32(name + ".weight")[:, 0].flip(-1).T
    full = i not in self.cfg["local_layer_ids"]
    proj = [faces(get(f"attn.{n}.weight"), 2) for n in ("wq_du", "gate_attn", "wr_du", "wk_dv", "wv_dv", "attn_sink_proj")]
    if full: proj += [faces(get(f"attn.{n}_sconv.weight_proj"), 2) for n in "kv"]
    w13, w2 = (get(f"mlp.experts.{n}_weight") for n in ("w13", "w2"))
    bits = 8 if w13.shape[-1] == 1088 else 4
    wdt, wr = (BFP8, stored_rows(64, BFP8)) if bits == 8 else (BFP4, stored_rows(64, BFP4))
    o_in_l1, r_in_l1 = i in range(self.loop.start, self.loop.stop - 2), i in self.loop
    bias = Tensor.l1((1, 8, 16), dtype=F32)
    load_bias(tt(f32("mlp.gate.bias"), shape=(1, 8, 16)), bias)
    l1_weights: dict[str, Tensor] = dict(bias=bias)
    if r_in_l1:
      router_l1 = Tensor.l1((9, 1, 16, 16), dtype=BF16)
      load_router_l1(tt(faces(get("mlp.gate.weight"), 1), dtype=BF16, shape=(8, 16, 9, 1, 16, 16)), router_l1)
      l1_weights["router"] = router_l1
    if o_in_l1:
      o_w = faces(get("attn.wo_ud.weight"), 3).reshape(16, 3, 8, 24, 3, 16, 16).transpose(0, 2, 1, 3, 4, 5, 6)
      o_l1 = Tensor.l1((3, 24, 3, 16, 16), dtype=BF16)
      load_attn_out_l1(tt(o_w, dtype=BF16, shape=(16, 8, 3, 24, 3, 16, 16)), o_l1)
      l1_weights["o"] = o_l1
    l: dict[str, Tensor] = dict(
      qkv=tt(np.concatenate(proj), dtype=BF16, shape=(QKV_BLOCKS[full], 36, 4, 2, 16, 16)),
      q_scale=tt(f32("attn.q_l2_clip.scale"), shape=(24, 1, 8, 16)),
      r_scale=tt(f32("attn.rel_l2_clip.scale"), shape=(24, 1, 1, 16)),
      rel=tt(faces(get("attn.rel_logits_proj.proj").T).swapaxes(0, 1), dtype=BF16, shape=(16, 4, 16, 16)),
      attn_conv=tt(taps("attn_sconv").reshape(4, 16, 9, 16).transpose(0, 1) if o_in_l1 else taps("attn_sconv").reshape(4, 144, 16).transpose(0, 1),
                   shape=(16, 4, 9, 1, 16) if o_in_l1 else (144, 4, 1, 1, 16)),
      mlp_conv=tt(taps("mlp_sconv").reshape(4, 72, 32).transpose(0, 1), shape=(72, 4, 2, 1, 16)),
      kv_conv=tt(torch.stack([f32(f"attn.{n}_sconv.static_w") if full else taps(f"attn.{n}_sconv") for n in "kv"], 0).reshape(2, 4, 8, 128).transpose(1, 2),
                 shape=(2, 8, 4, 1, 8, 16)),
      qkv_norms=tt(torch.stack([f32(f"{n}_input_norm.weight" if full else "attn_norm.weight") for n in "qkv"]), shape=(3, NT, 1, 16, 16)),
      mlp_norm=tt(f32("mlp_norm.weight"), shape=(1, NT, 1, 16, 16)),
      w13=tt(w13, dtype=wdt, shape=(128, 2, 18, 12, 12, wr, 16)),
      w2=tt(w2, dtype=wdt, shape=(128, 36, 6, 12, wr, 16)),
      mlp_query=tt(self.get(f"attn_res.mlp_queries.{i}"), shape=(1, NT, 1, 16, 16)),
    )
    if not o_in_l1: l["o"] = tt(faces(get("attn.wo_ud.weight"), 1), dtype=BF16, shape=(144, 24, 8, 1, 16, 16))
    if not r_in_l1: l["router"] = tt(faces(get("mlp.gate.weight"), 1), dtype=BF16, shape=(8, 16, 9, 1, 16, 16))
    if i: l["attn_query"] = tt(self.get(f"attn_res.attn_queries.{i-1}"), shape=(3 if full else 1, NT, 1, 16, 16))
    if i in self.loop:
      for who, names, w_cols in (("akv", ("attn", "k", "v"), 4), ("mlp", ("mlp",), 4)):
        group = w_cols * 9
        k_down, n_out = 288 // group, 144 // group
        l[who + "_down"] = tt(np.concatenate([faces(get(f"controllers.{c}.down_weight"), 4).reshape(group, k_down, 4, 16, 16) for c in names]),
                              dtype=BF16, shape=(len(names) * group, k_down, 4, 16, 16))
        l[who + "_fg"] = tt(np.concatenate([np.stack([faces(get(f"controllers.{c}.{w}_weight"), n_out) for w in ("forget", "gain")], 1) for c in names]),
                            dtype=BF16, shape=(len(names) * group, 2, 4, n_out, 16, 16))
    return SimpleNamespace(full=full, bits=bits, o_l1=o_in_l1, r_l1=r_in_l1, **l1_weights, **l)

  def reset(self, prompt:list[int]):
    self.caches = {}
    t_shp = (self.max_ctx + 1, 1, 16)
    if self.offline: self.s.tokens = self._abs(t_shp, I32, "tokens")
    else: self.s.tokens = tt(np.array([[t]*16 for t in prompt + [0]*(self.max_ctx + 1 - len(prompt))], np.int32), dtype=I32, shape=t_shp)
    if len(self.layers) == self.n_layers:
      for i in self.layers:
        for p in range(self.passes if i in self.loop else 1): self.cache(i, p)

  def cache(self, i:int, p:int) -> SimpleNamespace:
    if (i, p) not in self.caches:
      ctx = self.max_ctx if self.layers[i].full else self.cfg["sliding_window_size"]
      mk = (lambda shp, nm: self._abs(shp, F32, f"l{i}_p{p}.{nm}")) if self.offline else (lambda shp, nm: zeros(shp, F32))
      o_l1 = self.layers[i].o_l1
      self.caches[i, p] = SimpleNamespace(
        ctx=ctx,
        kv=mk((8, ctx, 2, 1, 8, 16), "kv"),
        kv_ring=mk((2, 8, 4, 1, 8, 16), "kv_ring"),
        attn_ring=mk((16, 4, 9, 1, 16) if o_l1 else (144, 4, 1, 1, 16), "attn_ring"),
        mlp_ring=mk((72, 4, 2, 1, 16), "mlp_ring"),
      )
    return self.caches[i, p]

  def control(self, graph:CommandGraph, l:SimpleNamespace, who:str, query:Tensor, n:int, first:int, n_s:int):
    s = self.s
    msgs = s.messages.view(12, 4, NT, 1, 16, 16) if n == 3 else s.messages
    graph.launch(controller(n), s.streams, query, msgs, getattr(l, f"{who}_down"), getattr(l, f"{who}_fg"),
                 s.gated.view(3, 36, 4, 1, 16), first, n_s=n_s)

  def attention(self, graph:CommandGraph, i:int, row:int, pos:int|Param, p:int=0) -> int:
    s, l, c, n = self.s, self.layers[i], self.cache(i, p), QKV_BLOCKS[self.layers[i].full]
    inputs = ((0, 0), (204, 1), (236, 2), (268, 0), (269, 1), (270, 2))
    if p:
      self.control(graph, l, "akv", l.attn_query, 3, 4 * (i - self.loop.start), row + 1)
      graph.launch(qkv_project, s.gated, l.qkv_norms, l.qkv, s.qkv, n=n, n_s=3, x_map=inputs if l.full else inputs[:4])
    else:
      graph.launch(qkv_project, s.streams, l.qkv_norms, l.qkv, s.qkv, *([l.attn_query] if i else []), n=n, n_s=row + 1, x_map=inputs if l.full else inputs[:1])
    graph.launch(kv_attend, s.qkv.view(-1, 1, 8, 16), c.kv_ring, l.kv_conv, l.q_scale, l.r_scale, l.rel, self.tau,
                 c.kv, s.attn, s.attn_l1, pos, ctx=c.ctx, full=l.full)
    boundary = i % self.cfg["n_layers_per_attn_res_block"] == 0
    if l.o_l1:
      graph.launch(attn_out_l1, s.attn_l1, l.o, c.attn_ring, l.attn_conv, s.streams.view(9, 16, 9, 1, 16), pos, row + boundary, boundary=boundary)
    else:
      graph.launch(attn_out, s.attn_l1, l.o, c.attn_ring, l.attn_conv, s.streams.view(9, 144, 1, 1, 16), pos, row + boundary, boundary=boundary)
    return row + boundary

  def mlp(self, graph:CommandGraph, i:int, row:int, pos:int|Param, p:int=0):
    s, l, c = self.s, self.layers[i], self.cache(i, p)
    if p:
      self.control(graph, l, "mlp", l.mlp_query, 1, 4 * (i - self.loop.start) + 3, row + 1)
      graph.launch(route_topk8, s.gated, l.mlp_norm, l.router, l.bias, s.hn, s.router, s.ids, s.wts, s.hn_l1, s.ids_l1, s.wts_l1,
                   scale=self.cfg["route_scale"], in_l1=l.r_l1)
    else:
      graph.launch(route_topk8, s.streams, l.mlp_norm, l.router, l.bias, s.hn, s.router, s.ids, s.wts, s.hn_l1, s.ids_l1, s.wts_l1,
                   l.mlp_query, n_s=row + 1, scale=self.cfg["route_scale"], in_l1=l.r_l1)
    graph.launch(moe_up, s.hn_l1, l.w13, s.ids_l1, s.wts_l1, s.act_l1)
    graph.launch(moe_down, s.act_l1, l.w2, s.ids_l1, s.parts)
    graph.launch(moe_add, s.parts.view(8, 72, 2, 1, 16), c.mlp_ring, l.mlp_conv, s.streams.view(9, 72, 2, 1, 16), pos, row)

  def body(self, graph:CommandGraph, pos:int|Param):
    s, row = self.s, 0
    graph.launch(embed, self.embed, s.tokens, self.embed_norm, s.streams, pos)
    for p, i in [(0, i) for i in range(self.loop.stop)] + [(p, i) for p in range(1, self.passes) for i in self.loop] + \
                [(0, i) for i in range(self.loop.stop, self.n_layers)]:
      if i == self.loop.start:
        graph.launch(copy_rows, s.streams, moves=((2, 5), (3, 6), (7, 0), (8, 1)) if p else ((0, 7), (1, 8)))
        if p: graph.launch(mix_messages, s.streams, self.message_queries, s.messages, row=5)
        row = 1
      row = self.attention(graph, i, row, pos, p)
      self.mlp(graph, i, row, pos, p)

  def head(self, graph:CommandGraph, pos:int|Param):
    s = self.s
    graph.launch(unembed, s.streams, self.norm.view(1, NT, 1, 16, 16), self.output_query.view(1, NT, 1, 16, 16),
                 self.unembed, s.logits, s.best_v, s.best_i, n_s=5, cap=self.cfg["final_logit_softcapping"])
    graph.launch(next_token, s.best_v.view(CORES, 1, 4, 16), s.best_i.view(CORES, 1, 4, 16),
                 s.tokens.view(-1, 1, 1, 16), s.out, pos)

  def generate(self, prompt:list[int], n:int) -> Iterator[int]:
    self.reset(prompt)
    if not prompt or len(prompt) + n - 1 > self.max_ctx: raise ValueError("invalid prompt or context length")
    graph = CommandGraph(); self.body(graph, Param("pos", "i")); body = graph.compile()
    graph = CommandGraph(); self.head(graph, Param("pos", "i")); head = graph.compile()
    for i in range(len(prompt) + n - 1):
      if i == len(prompt) - 1: profile_marker("decode")
      body.run({"pos": i}, wait=True)
      if i < len(prompt) - 1: continue
      head.run({"pos": i}, wait=True)
      yield int(self.s.out.numpy().ravel()[0])


# =============================================================================
# Golden verification & CLI
# =============================================================================

def check_golden(model:Inkling2Mini, layer:int, p:int, n_tokens:int):
  g = np.load(WEIGHTS / f"golden/{layer}_{p}_decode.npz")
  streams, s, errs, hits = g["streams"], model.s, dict[str, list[float]](), 0
  n_tokens, t0 = min(n_tokens, streams.shape[1]), time.perf_counter()
  model.reset([])
  for i in range(n_tokens):
    pos, was = i, np.pad(streams[:, i], ((0, 9 - len(streams)), (0, 0)))
    s.streams = tt(was, shape=(9, NT, 1, 16, 16))
    if p: s.messages = tt(np.pad(g["messages"][:, i], ((first := 4 * (layer - model.loop.start), 44 - first), (0, 0))), shape=(48, NT, 1, 16, 16))
    graph = CommandGraph()
    row = model.attention(graph, layer, len(streams) - 1, pos, p)
    graph.compile().run(wait=True)
    qkv, res = s.qkv.numpy().ravel(), s.streams.numpy().reshape(9, WIDTH)[row]
    graph = CommandGraph()
    model.mlp(graph, layer, row, pos, p)
    graph.compile().run(wait=True)
    out = s.streams.numpy().reshape(9, WIDTH)[row]
    got = dict(sink=qkv[QKV_SINK_ROW*16:][:24], gate=1 / (1 + np.exp(-qkv[3072:6144])), attn=bf16_np(s.attn), a=res - was[row], hn=bf16_np(s.hn),
               logits=s.router.numpy().ravel(), weights=s.wts.numpy().ravel()[:8], moe=s.parts.numpy().reshape(8, WIDTH).sum(0), out=out)
    ids = s.ids.numpy().ravel()[:8]
    hits += np.isin(ids, g["ids"][i]).sum()
    for k, v in got.items():
      want = g[k][i].astype(np.float64)
      if k != "weights" or np.array_equal(ids, g["ids"][i]): errs.setdefault(k, []).append(np.linalg.norm(v - want) / np.linalg.norm(want))
  print(f"\n=== Golden {layer}_{p}: {n_tokens} tokens in {time.perf_counter() - t0:.2f}s, {hits}/{8*n_tokens} experts the same ===")
  for k, v in errs.items():
    print(f"  {k:8s} mean={np.mean(v):.4e} max={np.max(v):.4e}", flush=True)
    assert np.mean(v) < 1.5e-2, f"layer {layer}_{p}: {k} is off by {np.mean(v):.4e}"

def load_tokenizer():
  import tiktoken
  lines = (WEIGHTS / "nvfp4/tiktoken/tokenizer.model").read_text().split()
  special = json.loads((WEIGHTS / "nvfp4/tokenizer_config.json").read_text())["added_tokens_decoder"]
  pat = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
  return tiktoken.Encoding(name="inkling2", pat_str=pat, mergeable_ranks={base64.b64decode(t): int(r) for t, r in zip(lines[::2], lines[1::2])},
                           special_tokens={v["content"]: int(k) for k, v in special.items()})

def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--check", action="store_true", help="trace and compile all kernels offline (no Card, no weights)")
  ap.add_argument("--golden", action="store_true", help="check layers 0, 1, 5 and pass 1 of 6 against golden activations")
  ap.add_argument("--prompt", default="The capital of France is")
  ap.add_argument("--tokens", type=int, help="to generate (default 24), or golden steps (default 31)")
  ap.add_argument("--max-ctx", type=int, default=1024)
  args = ap.parse_args()
  t0 = time.perf_counter()
  body_g, head_g, m_off = Inkling2Mini.trace_offline(max_ctx=args.max_ctx)
  all_l = body_g.launches + head_g.launches
  uniq = {l.prog.pid: l for l in all_l if l.prog is not None}
  peak = max((l.prog.l1_end for l in uniq.values() if l.prog is not None), default=0)
  print(f"Offline compile OK in {time.perf_counter() - t0:.2f}s: {len(all_l)} launches, {len(uniq)} unique kernels, "
        f"peak L1 {peak:#x} <= floor {m_off.l1_floor:#x}", flush=True)
  if args.check: return
  if args.golden:
    model = Inkling2Mini(max_ctx=128, layers=[0, 1, 5, 6], head=False)
    for layer, p in ((0, 0), (1, 0), (5, 0), (6, 1)): check_golden(model, layer, p, args.tokens or 31)
    return print("\nALL GOLDEN LAYERS PASSED")

  enc, model = load_tokenizer(), Inkling2Mini(max_ctx=args.max_ctx)
  prompt, out, times = enc.encode(args.prompt, allowed_special="all"), [], [time.perf_counter()]
  print(args.prompt, end="", flush=True)
  for tok in model.generate(prompt, args.tokens or 24):
    if tok == model.cfg.get("eos_token_id", 200006): break
    out.append(tok)
    times.append(time.perf_counter())
    print(enc.decode([tok]), end="", flush=True)
  profile_marker("done")
  if len(times) > 4: print(f"\n\n{len(out)} tokens, {(ms:=np.median(np.diff(times)[2:])*1e3):.2f} ms each ({1e3/ms:.1f} tok/s)")

if __name__ == "__main__": main()
