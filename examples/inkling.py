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
from tinybh import (CommandGraph, Gather, Param, Row, SRAM, Send, Spec, Tensor, Tile, all_cores, bf16, bfp4, bfp8,
                    coord, copy, core, dtypes, exp, f32, full, i32, kernel, lane, load, loop, maximum, minimum,
                    mm, on, pack, partition, rect, reg, rsqrt, scalar, shard, sigmoid, sram, stored_rows, tanh, where)
from tinybh.helpers import prod, round_up
from tinybh.hw.program import L1_END
from tinybh.viz import profile_marker

CORES = 138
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
  return functools.reduce(lambda x, r: where(i >= r[0], r[1], x), pairs[1:], pairs[0][1])

def gemv(W, x, *, stages=None, phases=None):
  outer, inner = W.shape[:2]
  W = W.reshape(Tile[W.dtype, outer, inner, -1])
  x = x.reshape(Row[x.dtype, outer, inner])
  acc = full(Row[f32, W.tiles[2]], 0.)
  for o in loop(outer):
    w = load(W[o], stages=stages)
    for i in loop(inner):
      acc += mm(x[o, i], w[i].T if W.dtype in dtypes.bfps else w[i], phases=phases)
  return acc

VECTOR = Tile[f32, NT, 1]
SCALAR = Row[f32, 1]
Streams = Tile[f32, "streams", NT, 1]
Queries = Tile[f32, "queries", NT, 1]

def inv_rms(x):
  return rsqrt((x * x).sum() / WIDTH + 1e-6)

def mix(rows, query):
  """Softmax attention over the RMS-normalized residual streams."""
  n, q = rows.tiles[0], reg(query)
  scores, inv = full(SCALAR, -1e30), full(SCALAR, 0.)
  for i in loop(n):
    x = reg(rows[i])
    r = reg(inv_rms(x))
    score = (x * q).sum() * r / math.sqrt(WIDTH)
    scores[...] = where(lane() == i, score, scores)
    inv[...] = where(lane() == i, r, inv)
  scores[...] = where(lane() < n, exp(scores - scores.max()), 0.)
  weights = pack(scores / scores.sum() * inv)
  out = full(VECTOR, 0.)
  for i in loop(n): out += rows[i] * weights[0, 0, i]
  return out

def clip(v, limit, *scale):
  s = (v * v).sum()
  return reg(functools.reduce(operator.mul, scale, v * minimum(rsqrt(s + 1e-12) * limit, 1.)))

def sconv(x, old, w, pos, scale=1/math.sqrt(5), dyn=None):
  """Four-tap convolution over a circular history, with optional dynamic weights."""
  def tap(k): return w[k] if dyn is None else w[k] + dyn[k]
  x = reg(x * (tap(0) + 1.))
  for k in (1, 2, 3):
    y = x + old[(pos + 4 - k) & 3] * tap(k)
    x = reg(y * scale if k == 3 else y)
  return x

@kernel(cores=1)
def embed(table:Tile[bf16,"vocab",NT,1], tokens:Row[i32,"ctx"], gamma:VECTOR, streams:Streams, pos:int):
  index = load(tokens[pos.clamp(0, tokens.tiles[0]-1)])
  tok = scalar(index[0, 0]).clamp(0, table.tiles[0]-1)
  src, gl = load(table[tok]), load(gamma)
  v = full(VECTOR, 0.)
  for i in range(0, NT, 3): v[i:i+3] = src[i:i+3]
  streams[0] = v * inv_rms(v) * gl

@kernel(cores=NT)
def copy_rows(streams:Streams, *, moves):
  for a, b in moves: streams[b, core.id] = load(streams[a, core.id])

@kernel(cores=48)
def mix_messages(streams:Streams, queries:Tile[f32,48,NT,1], out:Tile[f32,48,NT,1], *, row):
  rows = load(streams[row:row+2], route=all_cores())
  out[core.id] = mix(rows, load(queries[core.id]))

@functools.cache
def controller(n, w=4):
  @kernel(cores=(n*w, 9))
  def control_fused(streams:Streams, queries:Queries, messages:Tile[f32,48,NT,1],
                    W_down:Tile[bf16,"jobs","k",4], W_fg:Tile[bf16,"jobs",2,4,"width"],
                    out:Row[f32,3,"group","width"], first:int, *, n_s):
    """Each controller splits its rectangle between mixing and message processing."""
    group, half = w * 9, w * 9 // 2
    k_down, n_out = 144 // half, 144 // group
    j, lx = core.x // w, core.x % w
    local, lead_x = lx * 9 + core.y, j * w
    idx = j * group + local
    is_mix, is_lead = lx < (w // 2), local == 0
    first = first.clamp(0, messages.tiles[0] - 1)
    rows = load(streams[:n_s], route=all_cores())
    q = load(queries, route=all_cores())
    start = first // 4 * 4
    msg = load(messages[start:start+3] if n == 3 else messages[first], route=all_cores())
    down, fg = load(W_down[idx]), load(W_fg[idx])
    row = sram(VECTOR)
    with on(is_mix): row[...] = mix(rows, q[j % queries.tiles[0]])
    with on(~is_mix): row[...] = msg[j] if n == 3 else msg

    partner = (lx + w // 2) % w
    peer = coord(lead_x + partner, core.y)
    slices = row.reshape(Row[f32, group, n_out])
    other = sram(Row[f32, n_out])
    copy(slices[partner * 9 + core.y], other, route=Send(peer, peer))
    x = reg(row)
    xb = pack(x * inv_rms(x), dtype=bf16).reshape(Row[bf16, half, k_down])[local % half]
    part = full(Row[f32, 4], 0.)
    for k in loop(k_down): part += mm(xb[k], down[k])
    parts = sram(Row[f32, group, 4])
    copy(pack(part), parts[local], route=Gather(coord(lead_x, 0)))
    reduced = sram(Row[bf16, 4])
    with on(is_lead):
      acc = full(Tile[f32,1](rows=4), 0.)
      p = parts.reshape(Tile[f32,group//4,4,1](rows=4))
      for i in loop(group // 4): acc[...] = sum((p[i, k] for k in range(4)), acc)
      reduced.reshape(Tile[bf16,1](rows=4))[...] = acc
    copy(reduced, reduced, route=rect(lead_x, 0, w, 9, lead_x, 0, 1))

    def project(i):
      acc = full(Row[f32, n_out], 0.)
      for k in loop(4): acc += mm(reduced[k], fg[i, k])
      return reg(tanh(acc))
    f, g = project(0), project(1)
    a, b = reg(slices[local]), reg(other)
    out[j, local] = (1. - f) * where(is_mix, a, b) + g * where(is_mix, b, a)
  return control_fused

def prepared_all(src, gamma, query, n_s, rows):
  s = load(src[:n_s], route=all_cores())
  g = load(gamma[:rows], route=all_cores())
  q = load(query[:rows], route=all_cores()) if query is not None else None
  out = sram(Tile[bf16, rows, NT, 1])
  for r in loop(rows):
    x = reg(s[r]) if q is None else mix(s, q[r])
    out[r] = x * inv_rms(x) * g[r]
  return out.reshape(Row[bf16, rows, 16 * NT])

@kernel(cores=CORES)
def qkv_project(src:Streams, gamma:Tile[f32,3,NT,1], W:Tile[bf16,"n",36,4,2], y:Row[f32,272,2],
                query:Queries=None, *, x_map, n_s):
  n = W.tiles[0]
  rows = len({r for _, r in x_map})
  xs = prepared_all(src, gamma, query, n_s, rows)
  for job in shard(n, skew=ROW_271 if n == 271 else ROW_269):
    y[job] = gemv(W[job], xs[select(job, x_map)] if rows > 1 else xs[0])


def rel_faces(w:torch.Tensor) -> np.ndarray:
  """One row of 16 relative projections in ascending key order for each query alignment and block distance."""
  dist = torch.arange(16)[:, None, None] + 16 * torch.arange(68)[None, :, None] - torch.arange(16)
  # The last block is the zero projection for keys beyond the relative extent.
  a = torch.nn.functional.pad(w, (0, 1)).T[dist.masked_fill((dist < 0) | (dist >= 1024), 1024)]
  return a.transpose(-1, -2).to(torch.bfloat16).view(torch.uint16).numpy()

Qkv = Tile[f32, 68, 1](rows=8)
KVHistory = Tile[f32, 2, 8, 4, 1](rows=8)
Cache = Tile[bf16, 8, "blocks", 2, 8]
Attention = SRAM[Row[bf16, 192]]

@kernel(cores=16)
def kv_append(qkv:Qkv, kv_ring:KVHistory, kv_w:KVHistory, cache:Cache, pos:int, *, full):
  """One producer per KV head and stream. Complete the new cache row before the attention readers launch."""
  i, kv = core.id // 8, core.id % 8
  raw = load(qkv[QKV_K_T8 + core.id])
  old, w = load(kv_ring[i, kv]), load(kv_w[i, kv])
  dyn = None
  if full:
    coeff = load(qkv.reshape(Row[f32, -1])[QKV_DYN_ROW + 2*i + kv // 4])
    dyn = [coeff[0, kv % 4 * 4 + k] for k in range(4)]
  kv_ring[i, kv, pos & 3] = raw
  v = sconv(reg(raw), old, w, pos, 1/3 if full else 1/math.sqrt(5), dyn)
  norm = minimum(rsqrt((v*v).sum() + 1e-12) * math.sqrt(512), 1.)
  v *= where(i == 0, norm, rsqrt((v*v).sum() / 128 + 1e-6))
  cache[kv, (pos // 16) % cache.tiles[1], i, :, pos % 16] = pack(v, dtype=bf16).reshape(8, 16)

SPLITS = 5

@kernel(cores=CORES)
def kv_attend(qkv:Qkv, q_scale:Tile[f32,24,1](rows=8), r_scale:Row[f32,24,1], rel:Tile[bf16,16,68],
              tau:Row[f32,"ctx"], cache:Cache, y:Tile[bf16,24,1](rows=8), attn:Attention, pos:int,
              *, global_attn, extent=1024):
  """Split the key blocks of each head across workers, then merge online softmax statistics in L1."""
  heads = q_scale.tiles[0]
  h, part = core.id % heads, core.id // heads
  active, leader = core.id < heads * SPLITS, core.id < heads
  pos = pos.clamp(0, tau.tiles[0] * 16 - 1)
  head_out = sram(Row[bf16, 8])
  partial, gathered = sram(Row[f32, 10]), sram(Row[f32, SPLITS, 10])
  with on(active):
    qkv_r = qkv.reshape(Row[f32, -1, 1])
    scale = [load(tau[pos // 16])[0, pos % 16]] if global_attn else []
    sink = load(qkv_r[QKV_SINK_ROW + h // 16])
    r = reg(load(qkv_r[QKV_R_ROW + h]) * load(r_scale[h]))
    rb = pack(clip(r, 8., *scale), dtype=bf16)
    q = clip(reg(load(qkv[h]) * load(q_scale[h])), math.sqrt(512), *scale)
    qb = pack(q, dtype=bf16).reshape(Row[bf16, 8])
    m = reg(sink[0, 0, h % 16])
    # Divide the attention sink between shards, including empty shards.
    l, o = full(SCALAR, 1./SPLITS), full(Row[f32, 8], 0.)
    last = pos // 16
    first = 0 if global_attn else maximum(pos + 1 - extent, 0) // 16
    for t in loop(part, last - first + 1, SPLITS):
      block = last - t
      pair = load(cache[h // 3, block % cache.tiles[1]], stages=4)
      weights = load(rel[pos % 16, minimum(t, 65)], stages=4)
      bias = reg(mm(rb, weights))
      dot = full(SCALAR, 0.)
      for i in loop(8): dot += mm(qb[i], pair[0, i].T)
      back = -lane() + (pos % 16 + 16 * t)
      valid = back >= 0 if global_attn else (back >= 0) & (back < extent)
      s = reg(where(valid, dot * (128**-0.5) + bias, -1e30))
      new = reg(maximum(m, s.max()))
      alpha, p = reg(exp(m - new)), reg(exp(s - new))
      l[...] = l * alpha + p.sum()
      m[...] = new
      o *= alpha
      prob = pack(p, dtype=bf16)
      for j in (0, 4): o[j:j+4] += mm(prob, pair[1, j:j+4])
    partial[:1] = m
    partial[1:2] = l
    partial[2:] = o
  copy(partial, gathered[part], route=Gather(coord(h // 10, h % 10)), where=active)
  with on(leader):
    ms = reg(gathered[0, :1])
    for i in range(1, SPLITS): ms = reg(maximum(ms, gathered[i, :1]))
    l, o = full(SCALAR, 0.), full(Row[f32, 8], 0.)
    for i in loop(SPLITS):
      factor = reg(exp(gathered[i, :1] - ms))
      l += gathered[i, 1:2] * factor
      o += gathered[i, 2:] * factor
    gate = load(qkv[heads + h]).reshape(Row[f32, 8])
    head_out[...] = o / l * sigmoid(gate)
    y[h] = head_out
  copy(head_out, attn.reshape(Row[bf16, heads, 8])[h], route=Gather(coord(0, 0)), where=leader)
  copy(attn, attn, route=all_cores())

@kernel(cores=128)
def load_attn_out_l1(weights:Tile[bf16,16,8,3,24,3], local:SRAM[Tile[bf16,3,24,3]]):
  local[...] = weights[core.id % 16, core.id // 16]

def residual(x, ring, w, stream, pos, boundary=False):
  old, taps = load(ring), load(w)
  if not boundary: res = load(stream)
  ring[pos & 3] = x
  y = sconv(x, old, taps, pos)
  stream[...] = y if boundary else y + res

@kernel(cores=128)
def attn_out_l1(attn:Attention, W:SRAM[Tile[bf16,3,24,3]], ring:Row[f32,16,4,9], w:Row[f32,16,4,9],
                streams:Row[f32,9,16,9], pos:int, row:int, *, boundary):
  """16 output groups of nine tiles each, with eight K splits sharing a gather."""
  out_g, kp = core.id % 16, core.id // 16
  xk = attn.reshape(Row[bf16, 8, 24])[kp]
  part = sram(Row[f32, 3, 3])
  for j in range(3):
    acc = full(Row[f32, 3], 0.)
    for k in loop(24): acc += mm(xk[k], W[j, k])
    part[j] = acc
  parts = sram(Row[f32, 8, 9])
  copy(part.reshape(Row[f32, 9]), parts[kp], route=Gather(coord(out_g // 10, out_g % 10)))
  with on(kp == 0):
    acc = reg(parts[0])
    for k in loop(1, 8): acc += parts[k]
    residual(acc, ring[out_g], w[out_g], streams[row.clamp(0, 8), out_g], pos, boundary)

@kernel(cores=CORES)
def attn_out(attn:Attention, W:Tile[bf16,144,24,8,1], ring:Row[f32,144,4,1], w:Row[f32,144,4,1],
             streams:Row[f32,9,144,1], pos:int, row:int, *, boundary):
  for job in shard(144, skew=ROW_144):
    residual(gemv(W[job], attn), ring[job], w[job], streams[row.clamp(0, 8), job], pos, boundary)

@kernel(cores=128)
def load_router_l1(weights:Tile[bf16,8,16,9,1], local:SRAM[Tile[bf16,9,1]]):
  local[...] = weights[core.id % 8, core.id // 8]


def topk8(acc, bias, ids, weights, scale):
  sc = reg(sigmoid(acc))
  key, scores = reg(sc + bias), pack(sc).reshape(-1)
  ln = lane().cast(f32)
  chosen = full(Row[i32,1], 0)
  for k in loop(8):
    best = where(key < key.max(), -999., -ln).max()
    chosen[...] = where(lane() == k, (-best).cast(i32), chosen)
    key[...] = where(ln == -best, -1e30, key)
  ids[...] = chosen
  expert = ids.reshape(-1)
  w = full(SCALAR, 0.)
  for k in loop(8): w[...] = where(lane() == k, scores[scalar(expert[k]).clamp(0, 127)], w)
  weights[...] = w / (w.sum() + 1e-20) * scale
  return key

Hidden = SRAM[Row[bf16, 144]]
ExpertIds = SRAM[Row[i32, 1]]
ExpertWeights = SRAM[Row[f32, 1]]
Activations = SRAM[Row[bf16, 8, 72]]

@kernel(cores=CORES)
def route_topk8(src:Streams, gamma:Tile[f32,1,NT,1], W:Spec, bias:SRAM[Tile[f32,1](rows=8)],
                hn:Row[bf16,144], logits:Tile[f32,1,1](rows=8), ids:Row[i32,1,1], wts:Row[f32,1,1],
                hidden:Hidden, expert_ids:ExpertIds, weights:ExpertWeights, query:Queries=None, *,
                n_s=1, scale=8., in_l1=True):
  """128 cores compute the router projection. Core 0 selects and broadcasts eight experts."""
  active, kp, out_i = core.id < 128, core.id // 8, core.id % 8
  s, g = load(src[:n_s], route=all_cores()), load(gamma[:1], route=all_cores())
  x = reg(s[0]) if query is None else mix(s, load(query[:1], route=all_cores())[0])
  hidden.reshape(Tile[bf16, NT, 1])[...] = x * inv_rms(x) * g[0]
  copy(hidden, hn, where=core.id == 0)
  part = sram(SCALAR)
  with on(active):
    wt = W if in_l1 else load(W[out_i, kp])
    xk = hidden.reshape(Row[bf16, 16, 9])[kp]
    acc = full(SCALAR, 0.)
    for k in loop(9): acc += mm(xk[k], wt[k])
    part[...] = acc
  lg = sram(Row[f32, 16, 8, 1])
  copy(part, lg[kp, out_i], route=Gather(coord(0, 0)), where=active)
  with on(core.id == 0):
    lgt = lg.reshape(Tile[f32, 16, 1](rows=8))
    acc = full(Tile[f32, 1](rows=8), 0.)
    for p in range(0, 16, 4): acc = reg(sum((lgt[p+i] for i in range(4)), acc))
    logits[0] = acc
    topk8(acc, bias, expert_ids, weights, scale)
    ids[0] = expert_ids
    wts[0] = weights
  copy(expert_ids, expert_ids, route=all_cores())
  copy(weights, weights, route=all_cores())

@kernel(cores=CORES)
def moe_up(hn:Hidden, W:Spec, ids:ExpertIds, wts:ExpertWeights, activations:Activations, *, gate_cap=4., up_cap=25.):
  """Reuse SrcB for the gate and up projections, then gather the weighted activations."""
  W = W.reshape(Tile[W.dtype, -1, 2, 18, 12, 12, 4])
  base, cnt = partition(144, skew=ROW_144)
  out = sram(Row[bf16, 2, 4])
  for step in loop(cnt):
    e, nb = (base + step) // 18, (base + step) % 18
    expert = scalar(ids[0, 0, e]).clamp(0, W.tiles[0]-1)
    g, u = full(Row[f32, 4], 0.), full(Row[f32, 4], 0.)
    for o in loop(12):
      wg, wu = load(W[expert, 0, nb, o], stages=4), load(W[expert, 1, nb, o], stages=4)
      for i in loop(12):
        xi = hn[o * 12 + i]
        g += mm(xi, wg[i].T, phases=3)
        u += mm(xi, wu[i].T, phases=3)
    up = reg(tanh(u / up_cap) * wts[0, 0, e])
    out[step] = tanh(g / gate_cap) * up * sigmoid(g) * (gate_cap * up_cap)
  act = activations.reshape(Row[bf16, 144, 4])
  copy(out[0], act[base], route=Gather(coord(0, 0)))
  copy(out[1], act[base+1], route=Gather(coord(0, 0)), where=cnt == 2)
  copy(activations, activations, route=all_cores())

@kernel(cores=CORES)
def moe_down(act:Activations, W:Spec, ids:ExpertIds, y:Row[f32,8,36,4]):
  for e, nb in shard(8, 36, skew=ROW_288):
    expert = scalar(ids[0, 0, e]).clamp(0, W.tiles[0]-1)
    y[e, nb] = gemv(W[expert, nb], act[e], stages=3, phases=3)

@kernel(cores=72)
def moe_add(parts:Row[f32,8,72,2], ring:Row[f32,72,4,2], w:Row[f32,72,4,2],
            streams:Row[f32,9,72,2], pos:int, row:int):
  c = core.id
  p = load(parts[:, c])
  x = reg(p[0] + p[1] + p[2] + p[3])
  x = reg(sum((p[i] for i in range(4, 8)), x))
  residual(x, ring[c], w[c], streams[row.clamp(0, 8), c], pos)

@kernel(cores=CORES)
def unembed(src:Streams, gamma:Tile[f32,1,NT,1], query:Queries, W:Tile[bf16,"blocks",18,8,4],
            logits:Row[f32,"blocks",4], best_v:Row[f32,CORES,4], best_i:Row[i32,CORES,4], *, n_s, cap):
  """Give the extra jobs to the bottom rows for DRAM bandwidth."""
  cx, cy, (base, more) = core.x, core.y, divmod(W.tiles[0], CORES)
  fast_id = where(cy >= 8, (9 - cy) * 13 + cx, 26 + (7 - cy) * 14 + cx)
  x = prepared_all(src, gamma, query, n_s, 1)[0]
  top, at = full(Row[f32, 4], -1e30), full(Row[i32, 4], 0)
  for step in loop(where(fast_id < more, base + 1, base)):
    job = fast_id + step * CORES
    v = reg(tanh(gemv(W[job], x) / cap) * cap)
    at[...] = where(top < v, job, at)
    top[...] = maximum(top, v)
    logits[job] = pack(v, stages=2)
  best_v[core.id] = top
  best_i[core.id] = at

@kernel(cores=1)
def next_token(best_v:Tile[f32,CORES,1](rows=4), best_i:Tile[i32,CORES,1](rows=4),
               tokens:Row[i32,"ctx",1], out:Row[i32,1,1], pos:int):
  tops, ats = load(best_v), load(best_i)
  top, at = full(Tile[f32,1](rows=4), -1e30), full(Tile[i32,1](rows=4), 0)
  for i in loop(CORES):
    v, av = reg(tops[i]), reg(ats[i])
    at[...] = where(top < v, av, at)
    top[...] = maximum(top, v)
  best = where(top < top.max(), -1e30, -((at << 6) + lane()).cast(f32)).max()
  tok = pack((-best).cast(i32))
  tokens[pos.clamp(0, tokens.tiles[0]-2) + 1] = tok
  out[0] = tok

@kernel(cores=CORES)
def load_bias(x:Tile[f32,1](rows=8), bias:SRAM[Tile[f32,1](rows=8)]):
  bias[...] = x


def tt(a:np.ndarray|torch.Tensor, *, dtype=None, shape:tuple[int, ...]|None=None) -> Tensor:
  if isinstance(a, torch.Tensor): a = (a.view(torch.uint16) if a.dtype is torch.bfloat16 else a).numpy()
  arr = np.ascontiguousarray(a, np.float32 if (a.dtype.kind == "f" and dtype is None) else a.dtype)
  return Tensor.from_numpy(arr, dtype=dtype, shape=shape)

def zeros(shape:tuple[int, ...], dtype=f32) -> Tensor: return Tensor.zeros(shape, dtype=dtype)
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
    def _abs(shape, dtype=f32, name=""): return Tensor.abstract(shape, dtype=dtype, name=name)
    self._l1, self._abs = _l1, _abs
    if offline:
      self.embed_norm, self.norm, self.output_query = (_abs((NT, 1, 16, 16), f32, n) for n in ("embed_norm", "norm", "output_query"))
      self.message_queries = _abs((48, NT, 1, 16, 16), f32, "message_queries")
      if head:
        self.embed = _abs((cfg["vocab_size"], NT, 1, 16, 16), bf16, "embed")
        self.unembed = _abs((3126, 18, 8, 4, 16, 16), bf16, "unembed")
      self.layers = {i: self._abstract_layer(i) for i in (range(self.n_layers) if layers is None else layers)}
    else:
      self.f = safe_open(str(WEIGHTS / "tt.safetensors"), framework="pt")
      self.embed_norm, self.norm, self.output_query = (tt(self.get(n), shape=(NT, 1, 16, 16)) for n in ("embed_norm.weight", "norm.weight", "attn_res.output_query"))
      q, kv = (self.get(f"middle_cycle_cross_pass_{n}").reshape(-1, 2, WIDTH) for n in ("queries", "kv_queries"))
      self.message_queries = tt(torch.cat([q[:, :1], kv, q[:, 1:]], 1), shape=(48, NT, 1, 16, 16))
      if head:
        self.embed = tt(self.f.get_tensor("model.llm.embed.weight"), dtype=bf16, shape=(cfg["vocab_size"], NT, 1, 16, 16))
        self.unembed = tt(faces(self.f.get_tensor("model.llm.unembed.weight")[:cfg["unpadded_vocab_size"]]), dtype=bf16, shape=(3126, 18, 8, 4, 16, 16))
      self.layers = {i: self.load_layer(i) for i in (range(self.n_layers) if layers is None else layers)}
    mk = (lambda shp, dt=f32, k="": _abs(shp, dt, k)) if offline else (lambda shp, dt=f32, k="": zeros(shp, dt))
    self.s = SimpleNamespace(
      triangle=_abs((1,16,16),bf16,"triangle") if offline else tt(torch.tril(torch.ones((1,16,16))).bfloat16(),dtype=bf16),
      ends=_l1((8,1,1,16),i32,"ends"),
      plan=_l1((CORES,1,1,16),i32,"plan"),
      parts=mk((8, 36, 4, 1, 16), f32, "parts"),
      streams=mk((9, NT, 1, 16, 16), f32, "streams"),
      messages=mk((48, NT, 1, 16, 16), f32, "messages"),
      gated=mk((3, NT, 1, 16, 16), f32, "gated"),
      qkv=mk((QKV_BLOCKS[1] + 1, 2, 1, 16), f32, "qkv"),
      router=mk((1, 1, 8, 16), f32, "router"),
      wts=mk((1, 1, 1, 16), f32, "wts"),
      logits=mk((3126, 4, 1, 16), f32, "logits"),
      best_v=mk((CORES, 4, 1, 16), f32, "best_v"),
      best_i=mk((CORES, 4, 1, 16), i32, "best_i"),
      attn=mk((24, 1, 8, 16), bf16, "attn"),
      hn=mk((16 * NT, 1, 16), bf16, "hn"),
      ids=mk((1, 1, 1, 16), i32, "ids"),
      out=mk((1, 1, 1, 16), i32, "out"),
      attn_l1=_l1((192, 1, 16), bf16, "attn_l1"),
      hn_l1=_l1((144, 1, 16), bf16, "hn_l1"),
      ids_l1=_l1((1, 1, 16), i32, "ids_l1"),
      wts_l1=_l1((1, 1, 16), f32, "wts_l1"),
      act_l1=_l1((8, 72, 1, 16), bf16, "act_l1"),
    )
    scale = np.maximum(np.arange(1, -(-max_ctx // 16) * 16 + 1) / cfg["log_scaling_n_floor"], 1)
    tau_shp = (len(scale) // 16, 1, 16)
    self.tau = _abs(tau_shp, f32, "tau") if offline else tt(1 + cfg["log_scaling_alpha"] * np.log(scale), shape=tau_shp)
    self.reset([])
    if not offline: print(f"Loaded {len(self.layers)} layers in {time.perf_counter() - t0:.2f}s", flush=True)

  def _abstract_layer(self, i:int) -> SimpleNamespace:
    full, bits = i not in self.cfg["local_layer_ids"], (8 if i >= 20 else 4)
    wdt, wr = (bfp8, stored_rows(64, bfp8)) if bits == 8 else (bfp4, stored_rows(64, bfp4))
    o_in_l1, r_in_l1 = i in range(self.loop.start, self.loop.stop - 2), i in self.loop
    _l1, _abs = self._l1, self._abs
    l: dict[str, Tensor] = dict(
      bias=_l1((1, 8, 16), f32, f"l{i}.bias"),
      router=_l1((9, 1, 16, 16), bf16, f"l{i}.router_l1") if r_in_l1 else _abs((8, 16, 9, 1, 16, 16), bf16, f"l{i}.router"),
      o=_l1((3, 24, 3, 16, 16), bf16, f"l{i}.o_l1") if o_in_l1 else _abs((144, 24, 8, 1, 16, 16), bf16, f"l{i}.o"),
      o_prompt=_abs((72,192,2,16,16),bf16,f"l{i}.o_prompt"),
      router_prompt=_abs((8,144,1,16,16),bf16,f"l{i}.router_prompt"),
      qkv=_abs((QKV_BLOCKS[full], 36, 4, 2, 16, 16), bf16, f"l{i}.qkv"),
      q_scale=_abs((24, 1, 8, 16), f32, f"l{i}.q_scale"),
      r_scale=_abs((24, 1, 1, 16), f32, f"l{i}.r_scale"),
      rel=_abs((16, 68, 16, 16), bf16, f"l{i}.rel"),
      attn_conv=_abs((16, 4, 9, 1, 16) if o_in_l1 else (144, 4, 1, 1, 16), f32, f"l{i}.attn_conv"),
      mlp_conv=_abs((72, 4, 2, 1, 16), f32, f"l{i}.mlp_conv"),
      kv_conv=_abs((2, 8, 4, 1, 8, 16), f32, f"l{i}.kv_conv"),
      qkv_norms=_abs((3, NT, 1, 16, 16), f32, f"l{i}.qkv_norms"),
      mlp_norm=_abs((1, NT, 1, 16, 16), f32, f"l{i}.mlp_norm"),
      w13=_abs((128, 2, 18, 12, 12, wr, 16), wdt, f"l{i}.w13"),
      w2=_abs((128, 36, 6, 12, wr, 16), wdt, f"l{i}.w2"),
      mlp_query=_abs((1, NT, 1, 16, 16), f32, f"l{i}.mlp_query"),
    )
    if i: l["attn_query"] = _abs((3 if full else 1, NT, 1, 16, 16), f32, f"l{i}.attn_query")
    if i in self.loop:
      for who, n in (("akv", 3), ("mlp", 1)):
        l[who + "_down"] = _abs((n * 36, 8, 4, 16, 16), bf16, f"l{i}.{who}_down")
        l[who + "_fg"] = _abs((n * 36, 2, 4, 4, 16, 16), bf16, f"l{i}.{who}_fg")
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
    def weight_f32(name:str) -> torch.Tensor: return get(name).float()
    def taps(name:str) -> torch.Tensor: return weight_f32(name + ".weight")[:, 0].flip(-1).T
    full = i not in self.cfg["local_layer_ids"]
    proj = [faces(get(f"attn.{n}.weight"), 2) for n in ("wq_du", "gate_attn", "wr_du", "wk_dv", "wv_dv", "attn_sink_proj")]
    if full: proj += [faces(get(f"attn.{n}_sconv.weight_proj"), 2) for n in "kv"]
    w13, w2 = (get(f"mlp.experts.{n}_weight") for n in ("w13", "w2"))
    bits = 8 if w13.shape[-1] == 1088 else 4
    wdt, wr = (bfp8, stored_rows(64, bfp8)) if bits == 8 else (bfp4, stored_rows(64, bfp4))
    o_in_l1, r_in_l1 = i in range(self.loop.start, self.loop.stop - 2), i in self.loop
    bias = Tensor.l1((1, 8, 16), dtype=f32)
    load_bias(tt(weight_f32("mlp.gate.bias"), shape=(1, 8, 16)), bias)
    l1_weights: dict[str, Tensor] = dict(bias=bias)
    if r_in_l1:
      router_l1 = Tensor.l1((9, 1, 16, 16), dtype=bf16)
      load_router_l1(tt(faces(get("mlp.gate.weight"), 1), dtype=bf16, shape=(8, 16, 9, 1, 16, 16)), router_l1)
      l1_weights["router"] = router_l1
    if o_in_l1:
      o_w = faces(get("attn.wo_ud.weight"), 3).reshape(16, 3, 8, 24, 3, 16, 16).transpose(0, 2, 1, 3, 4, 5, 6)
      o_l1 = Tensor.l1((3, 24, 3, 16, 16), dtype=bf16)
      load_attn_out_l1(tt(o_w, dtype=bf16, shape=(16, 8, 3, 24, 3, 16, 16)), o_l1)
      l1_weights["o"] = o_l1
    l: dict[str, Tensor] = dict(
      o_prompt=tt(faces(get("attn.wo_ud.weight"),2),dtype=bf16),
      router_prompt=tt(faces(get("mlp.gate.weight"),1),dtype=bf16),
      qkv=tt(np.concatenate(proj), dtype=bf16, shape=(QKV_BLOCKS[full], 36, 4, 2, 16, 16)),
      q_scale=tt(weight_f32("attn.q_l2_clip.scale"), shape=(24, 1, 8, 16)),
      r_scale=tt(weight_f32("attn.rel_l2_clip.scale"), shape=(24, 1, 1, 16)),
      rel=tt(rel_faces(get("attn.rel_logits_proj.proj")), dtype=bf16),
      attn_conv=tt(taps("attn_sconv").reshape(4, 16, 9, 16).transpose(0, 1) if o_in_l1 else taps("attn_sconv").reshape(4, 144, 16).transpose(0, 1),
                   shape=(16, 4, 9, 1, 16) if o_in_l1 else (144, 4, 1, 1, 16)),
      mlp_conv=tt(taps("mlp_sconv").reshape(4, 72, 32).transpose(0, 1), shape=(72, 4, 2, 1, 16)),
      kv_conv=tt(torch.stack([weight_f32(f"attn.{n}_sconv.static_w") if full else taps(f"attn.{n}_sconv") for n in "kv"], 0).reshape(2, 4, 8, 128).transpose(1, 2),
                 shape=(2, 8, 4, 1, 8, 16)),
      qkv_norms=tt(torch.stack([weight_f32(f"{n}_input_norm.weight" if full else "attn_norm.weight") for n in "qkv"]), shape=(3, NT, 1, 16, 16)),
      mlp_norm=tt(weight_f32("mlp_norm.weight"), shape=(1, NT, 1, 16, 16)),
      w13=tt(w13, dtype=wdt, shape=(128, 2, 18, 12, 12, wr, 16)),
      w2=tt(w2, dtype=wdt, shape=(128, 36, 6, 12, wr, 16)),
      mlp_query=tt(self.get(f"attn_res.mlp_queries.{i}"), shape=(1, NT, 1, 16, 16)),
    )
    if not o_in_l1: l["o"] = tt(faces(get("attn.wo_ud.weight"), 1), dtype=bf16, shape=(144, 24, 8, 1, 16, 16))
    if not r_in_l1: l["router"] = tt(faces(get("mlp.gate.weight"), 1), dtype=bf16, shape=(8, 16, 9, 1, 16, 16))
    if i: l["attn_query"] = tt(self.get(f"attn_res.attn_queries.{i-1}"), shape=(3 if full else 1, NT, 1, 16, 16))
    if i in self.loop:
      for who, names, w_cols in (("akv", ("attn", "k", "v"), 4), ("mlp", ("mlp",), 4)):
        group = w_cols * 9
        k_down, n_out = 288 // group, 144 // group
        l[who + "_down"] = tt(np.concatenate([faces(get(f"controllers.{c}.down_weight"), 4).reshape(group, k_down, 4, 16, 16) for c in names]),
                              dtype=bf16, shape=(len(names) * group, k_down, 4, 16, 16))
        l[who + "_fg"] = tt(np.concatenate([np.stack([faces(get(f"controllers.{c}.{w}_weight"), n_out) for w in ("forget", "gain")], 1) for c in names]),
                            dtype=bf16, shape=(len(names) * group, 2, 4, n_out, 16, 16))
    return SimpleNamespace(full=full, bits=bits, o_l1=o_in_l1, r_l1=r_in_l1, **l1_weights, **l)

  def reset(self, prompt:list[int]):
    self.caches = {}
    t_shp = (self.max_ctx + 1, 1, 16)
    if self.offline: self.s.tokens = self._abs(t_shp, i32, "tokens")
    else: self.s.tokens = tt(np.array([[t]*16 for t in prompt + [0]*(self.max_ctx + 1 - len(prompt))], np.int32), dtype=i32, shape=t_shp)
    if len(self.layers) == self.n_layers:
      for i in self.layers:
        for p in range(self.passes if i in self.loop else 1): self.cache(i, p)

  def cache(self, i:int, p:int) -> SimpleNamespace:
    if (i, p) not in self.caches:
      ctx = self.max_ctx if self.layers[i].full else min(self.max_ctx, self.cfg["sliding_window_size"] + 512)
      mk = (lambda shp, nm: self._abs(shp, f32, f"l{i}_p{p}.{nm}")) if self.offline else (lambda shp, nm: zeros(shp, f32))
      o_l1 = self.layers[i].o_l1
      self.caches[i, p] = SimpleNamespace(
        ctx=ctx,
        kv=self._abs((8, -(-ctx // 16), 2, 8, 16, 16), bf16, f"l{i}_p{p}.kv") if self.offline else zeros((8, -(-ctx // 16), 2, 8, 16, 16), bf16),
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
    qkv = s.qkv.view(-1, 1, 8, 16)
    graph.launch(kv_append, qkv, c.kv_ring, l.kv_conv, c.kv, pos, full=l.full)
    graph.launch(kv_attend, qkv, l.q_scale, l.r_scale, l.rel, self.tau, c.kv, s.attn, s.attn_l1, pos, global_attn=l.full)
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

  def stages(self):
    yield from ((0,i) for i in range(self.loop.stop))
    yield from ((p,i) for p in range(1,self.passes) for i in self.loop)
    yield from ((0,i) for i in range(self.loop.stop,self.n_layers))

  def body(self, graph:CommandGraph, pos:int|Param):
    s, row = self.s, 0
    graph.launch(embed, self.embed, s.tokens, self.embed_norm, s.streams, pos)
    for p, i in self.stages():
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
