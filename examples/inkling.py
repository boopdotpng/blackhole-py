"""Inkling 2 Mini, a looped MoE transformer, on Blackhole: 1-card and 2-card (TP=2 over 2x400G Ethernet),
batched decode (slots=1..16), chunked prefill, offline trace/compile, golden check, CLI.

Generate:  python3 -m examples.inkling --prompt "The capital of France is" --tokens 24 [--tp 2]
Check:     python3 -m examples.inkling --golden [--tp 2]
Offline:   python3 -m examples.inkling --check [--tp 2]"""
from __future__ import annotations
import argparse, base64, functools, json, math, operator, time
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator
import numpy as np
import torch
from safetensors import safe_open
from tinybh import (CommandGraph, L1, Mut, Param, Row, Spec, Tensor, Tile, all_cores, bf16, bfp4, bfp8, blocks, cols,
                    coord, core, dst, dtypes, exp, f32, fpu, get_card, get_cluster, i32, kernel, l1, lane, loop,
                    maximum, minimum, noc, on, pack, partition, rect, rsqrt, scalar, sfpu, shard, sigmoid, tanh,
                    unpack, where, zip_tiles)
from tinybh.helpers import prod, round_up
from tinybh.hw.program import L1_END
from tinybh.viz import profile_marker

CORES = 138
WIDTH, NT = 2304, 9
WEIGHTS = Path(__file__).resolve().parents[2] / "weights/inkling-2-mini"

def qkv_layout(tp:int=1) -> SimpleNamespace:
  """Fused q/gate/k/v/r/sink(/dyn) output layout in blocks of 32 floats (GEMV job), 8-row tiles, and 16-float rows.
  Ordering q, gate, k, v first keeps q, gate, k, v all 8-row (128-element) aligned for both tp=1 and tp=2."""
  hq, hkv = 24 // tp, 8 // tp
  b_gate = 4 * hq
  b_k = b_gate + 4 * hq
  b_v = b_k + 4 * hkv
  b_r = b_v + 4 * hkv
  b_sink = b_r + hq // 2
  b_kdyn, b_vdyn = b_sink + 1, b_sink + 2
  n_blocks = (b_sink + 1, b_vdyn + 1)               # (269, 271) for tp=1; (135, 137) for tp=2
  buf_blocks = round_up(n_blocks[1], 4)             # 272 (68 t8) for tp=1; 140 (35 t8) for tp=2
  return SimpleNamespace(
    tp=tp, hq=hq, hkv=hkv, blocks=n_blocks, buf_blocks=buf_blocks, t8=buf_blocks // 4,
    k_t8=2 * hq, r_row=b_r * 2, sink_row=b_sink * 2, dyn_row=b_kdyn * 2,
    b_gate=b_gate, b_k=b_k, b_v=b_v, b_r=b_r, b_sink=b_sink, b_kdyn=b_kdyn, b_vdyn=b_vdyn,
    inputs=((0, 0), (b_k, 1), (b_v, 2), (b_r, 0), (b_kdyn, 1), (b_vdyn, 2)),
  )

_L1 = qkv_layout(1)
QKV_BLOCKS = _L1.blocks
QKV_K_T8, QKV_R_ROW, QKV_SINK_ROW, QKV_DYN_ROW = _L1.k_t8, _L1.r_row, _L1.sink_row, _L1.dyn_row

# Row-balanced job schedules across Blackhole's 14x10-2 worker grid (bottom rows have higher NoC0 DRAM BW)
ROW_144 = (14, 14, 14, 14, 14, 14, 14, 14, 13, 19)
ROW_269 = (14, 14, 14, 14, 24, 28, 32, 39, 44, 46)
ROW_271 = (14, 14, 14, 14, 24, 28, 32, 40, 44, 47)
ROW_288 = (28, 28, 28, 28, 28, 28, 28, 28, 32, 32)

def select(i, pairs):
  return functools.reduce(lambda x, r: where(i >= r[0], r[1], x), pairs[1:], pairs[0][1])

def gemv(W, x, *, slab=4, stages=4, fidelity=3):
  K, N = W.tiles
  acc = dst.alloc(Row[f32, N])
  for span in blocks(K, slab):
    weights = noc.read(W[span], stages=stages)
    for xi, wi in zip_tiles(x[span], weights):
      b = unpack.b(xi)
      a = unpack.a(wi, T=W.dtype in dtypes.bfps)
      fpu.mvmul(acc, b, a, fidelity=fidelity)
  return acc

VECTOR = Tile[f32, NT]
SCALAR = Row[f32]
Streams = Tile[f32, "streams", NT]
Queries = Tile[f32, "queries", NT]

def inv_rms(x):
  return rsqrt(sfpu.sum(x * x, over=all) / WIDTH + 1e-6)

def mix(rows, query):
  n = rows.tiles[0]
  q = unpack.dst(query)
  scores = dst.alloc(Row[f32], -1e30)
  inv    = dst.alloc(Row[f32])

  for i in loop(n):
    x = unpack.dst(rows[i])
    r = inv_rms(x)
    score = sfpu.sum(x * q, over=all) * r / math.sqrt(WIDTH)
    scores.set_lane(i, score)
    inv.set_lane(i, r)

  scores.set(where(lane() < n, exp(scores - sfpu.max(scores, over=cols)), 0.))
  weights = pack(scores / sfpu.sum(scores, over=cols) * inv)

  out = dst.alloc(Tile[f32, NT])
  for i in loop(n):
    out += unpack.dst(rows[i]) * weights.elem[i]
  return out

def clip(v, limit, *scale):
  s = sfpu.sum(v * v, over=all)
  return functools.reduce(operator.mul, scale, v * minimum(rsqrt(s + 1e-12) * limit, 1.))

def sconv(x, old, w, pos, scale=1/math.sqrt(5), dyn=None):
  """Four-tap convolution over a circular history, with optional dynamic weights."""
  def tap(k):
    a = unpack.dst(w[k])
    return a if dyn is None else a + dyn[k]
  acc = dst.alloc(x.spec, x * (tap(0) + 1.))
  for k in (1, 2, 3): acc += unpack.dst(old[(pos + 4 - k) & 3]) * tap(k)
  return acc * scale

@kernel(cores=1)
def embed(table:Tile[bf16,"vocab",NT], tokens:Row[i32,"ctx"], gamma:VECTOR, streams:Mut[Streams], pos:int):
  index = noc.read(tokens[pos.clamp(0, tokens.tiles[0]-1)])
  tok = scalar(index.elem[0], clamp=(0, table.tiles[0]-1))
  v = unpack.dst(noc.read(table[tok]))
  gl = unpack.dst(noc.read(gamma))
  noc.write(pack(v * inv_rms(v) * gl), to=streams[0])

@kernel(cores=NT)
def copy_rows(streams:Mut[Streams], *, moves):
  for a, b in moves: noc.write(noc.read(streams[a, core.id]), to=streams[b, core.id])

@kernel(cores=48)
def mix_messages(streams:Streams, queries:Tile[f32,48,NT], out:Mut[Tile[f32,48,NT]], *, row):
  rows = noc.read(streams[row:row+2], multicast=all_cores())
  noc.write(pack(mix(rows, noc.read(queries[core.id]))), to=out[core.id])

@functools.cache
def controller(n, w=4):
  @kernel(cores=(n*w, 9))
  def control_fused(streams:Streams, queries:Queries, messages:Tile[f32,48,NT],
                    W_down:Tile[bf16,"jobs","k",4], W_fg:Tile[bf16,"jobs",2,4,"width"],
                    out:Mut[Row[f32,3,"group","width"]], first:int, *, n_s):
    """Each controller splits its rectangle between mixing and message processing."""
    group, half = w * 9, w * 9 // 2
    k_down, n_out = 144 // half, 144 // group
    j, lx = core.x // w, core.x % w
    local, lead_x = lx * 9 + core.y, j * w
    idx = j * group + local
    is_mix, is_lead = lx < (w // 2), local == 0
    first = first.clamp(0, messages.tiles[0] - 1)
    rows = noc.read(streams[:n_s], multicast=all_cores())
    q = noc.read(queries, multicast=all_cores())
    start = first // 4 * 4
    msg = noc.read(messages[start:start+3] if n == 3 else messages[first], multicast=all_cores())
    down, fg = noc.read(W_down[idx]), noc.read(W_fg[idx])
    row = l1.alloc(VECTOR)
    with on(is_mix): pack(mix(rows, q[j % queries.tiles[0]]), to=row)
    with on(~is_mix): pack(unpack.dst(msg[j] if n == 3 else msg), to=row)

    partner = (lx + w // 2) % w
    slices = row.as_rows().chunk(n_out)
    other = l1.alloc(Row[f32, n_out])
    noc.send(slices[partner * 9 + core.y], to=other, peer=core.offset(dx=partner-lx))
    x = unpack.dst(row)
    xb = pack(x * inv_rms(x), dtype=bf16).as_rows().chunk(k_down)[local % half]
    part = dst.alloc(Row[f32, 4])
    for k in loop(k_down): fpu.mvmul(part, unpack.b(xb[k]), unpack.a(down[k]))
    parts = l1.alloc(Row[f32, group, 4])
    noc.gather(pack(part), to=parts[local], root=coord(lead_x, 0))
    reduced = l1.alloc(Row[bf16, 4])
    with on(is_lead):
      acc = dst.alloc(Tile[f32,1](rows=4))
      p = parts.as_faces(rows=4).chunk(4)
      for i in loop(group // 4):
        for k in range(4): acc += unpack.dst(p[i, k])
      pack(acc, to=reduced.as_faces(rows=4))
    noc.broadcast(reduced, group=rect(lead_x, 0, w, 9, root=coord(lead_x, 0), noc=1))

    def project(i):
      acc = dst.alloc(Row[f32, n_out])
      for k in loop(4): fpu.mvmul(acc, unpack.b(reduced[k]), unpack.a(fg[i, k]))
      return tanh(acc)
    f, g = project(0), project(1)
    a, b = unpack.dst(slices[local]), unpack.dst(other)
    noc.write(pack((1. - f) * where(is_mix, a, b) + g * where(is_mix, b, a)), to=out[j, local])
  return control_fused

def prepared_all(src, gamma, query, n_s, rows):
  s = noc.read(src[:n_s], multicast=all_cores())
  g = noc.read(gamma[:rows], multicast=all_cores())
  q = noc.read(query[:rows], multicast=all_cores()) if query is not None else None
  out = l1.alloc(Tile[bf16, rows, NT])
  for r in loop(rows):
    x = unpack.dst(s[r]) if q is None else mix(s, q[r])
    pack(x * inv_rms(x) * unpack.dst(g[r]), to=out[r])
  return out.as_rows()

@kernel(cores=CORES)
def bf16_to_bfp8(src:Tile[bf16,"n","width"], out:Mut[Tile[bfp8,"n","width"]]):
  """Hardware BF16 -> BFP8 weight packer (transposed for unpack.a(T=True) in gemv)."""
  for i in shard(src.tiles[0]):
    noc.write(pack(unpack.dst(noc.read(src[i]), T=True), dtype=bfp8), to=out[i])

@kernel(cores=CORES)
def qkv_project(src:Streams, gamma:Tile[f32,3,NT], W:Tile[bf16 | bfp8,"n",144,2], y:Mut[Row[f32,"y_n",2]],
                query:Queries=None, *, x_map, n_s, fidelity=2):
  n = W.tiles[0]
  rows = len({r for _, r in x_map})
  xs = prepared_all(src, gamma, query, n_s, rows)
  if n <= CORES:
    cx, cy = core.x, core.y
    fast_id = where(cy >= 8, (9 - cy) * 13 + cx, 26 + (7 - cy) * 14 + cx)
    with on(fast_id < n):
      job = fast_id.clamp(0, n - 1)
      v = gemv(W[job], xs[select(job, x_map)] if rows > 1 else xs[0], slab=8, stages=4, fidelity=fidelity)
      noc.write(pack(v), to=y[job])
  else:
    for job in shard(n, per_row=ROW_271 if n == 271 else ROW_269):
      v = gemv(W[job], xs[select(job, x_map)] if rows > 1 else xs[0], slab=4, stages=4, fidelity=fidelity)
      noc.write(pack(v), to=y[job])

def rel_faces(w:torch.Tensor) -> np.ndarray:
  """One row of 16 relative projections in ascending key order for each query alignment and block distance."""
  dist = torch.arange(16)[:, None, None] + 16 * torch.arange(68)[None, :, None] - torch.arange(16)
  # The last block is the zero projection for keys beyond the relative extent.
  a = torch.nn.functional.pad(w, (0, 1)).T[dist.masked_fill((dist < 0) | (dist >= 1024), 1024)]
  return a.transpose(-1, -2).to(torch.bfloat16).view(torch.uint16).numpy()

Qkv = Tile[f32, "t8"](rows=8)
KVHistory = Tile[f32, 2, "hkv", 4](rows=8)
Cache = Tile[bf16, "hkv", "blocks", 2, 8]
Attention = L1[Row[bf16, "hq", 8]]

@functools.cache
def kv_append_kernel(hkv:int):
  @kernel(cores=2 * hkv)
  def kv_append(qkv:Qkv, kv_ring:Mut[KVHistory], kv_w:KVHistory, cache:Mut[Cache], pos:int, *, full, k_t8, dyn_row):
    """One producer per KV head and stream. Complete the new cache row before the attention readers launch."""
    i, kv = core.id // hkv, core.id % hkv
    raw = noc.read(qkv[k_t8 + core.id])
    old, w = noc.read(kv_ring[i, kv]), noc.read(kv_w[i, kv])
    dyn = None
    if full:
      coeff = noc.read(qkv.as_rows()[dyn_row + 2*i + kv // 4])
      dyn = [coeff.elem[kv % 4 * 4 + k] for k in range(4)]
    noc.write(raw, to=kv_ring[i, kv, pos & 3])
    v = sconv(unpack.dst(raw), old, w, pos, 1/3 if full else 1/math.sqrt(5), dyn)
    ss = sfpu.sum(v*v, over=all)
    norm = minimum(rsqrt(ss + 1e-12) * math.sqrt(512), 1.)
    v = v * where(i == 0, norm, rsqrt(ss / 128 + 1e-6))
    noc.write(pack(v, dtype=bf16).as_rows(), to=cache[kv, (pos // 16) % cache.tiles[1], i].row[pos % 16])
  return kv_append

@kernel(cores=CORES)
def kv_attend(qkv: Tile[f32, "t8"](rows=8), q_scale: Tile[f32, "hq"](rows=8), r_scale: Row[f32, "hq"],
              rel: Tile[bf16, 16, 68], tau: Row[f32, "ctx"], cache: Tile[bf16, "hkv", "blocks", 2, 8],
              y: Mut[Tile[bf16, "hq"](rows=8)], attn: Mut[L1[Row[bf16, "hq", 8]]], pos: int,
              *, global_attn, extent=1024, splits=5, r_row=QKV_R_ROW, sink_row=QKV_SINK_ROW):
  hq = q_scale.tiles[0]
  workers = core.map(split=splits, head=hq)
  pos = pos.clamp(0, tau.tiles[0] * 16 - 1)
  head_out = l1.alloc(Row[bf16, 8])
  partial  = l1.alloc(Row[f32, 10])
  gathered = l1.alloc(Row[f32, splits, 10])

  with on(workers.active):
    h, part = workers.head, workers.split
    qkv_rows = qkv.as_rows()
    scale = [noc.read(tau[pos // 16]).elem[pos % 16]] if global_attn else []
    sink = noc.read(qkv_rows[sink_row + h // 16])
    r  = unpack.dst(noc.read(qkv_rows[r_row + h])) * unpack.dst(noc.read(r_scale[h]))
    rb = pack(clip(r, 8., *scale), dtype=bf16)
    q  = clip(unpack.dst(noc.read(qkv[h])) * unpack.dst(noc.read(q_scale[h])), math.sqrt(512), *scale)
    qb = pack(q, dtype=bf16).as_rows()

    m = dst.alloc(Row[f32], sink.elem[h % 16])
    l = dst.alloc(Row[f32], 1. / splits)
    o = dst.alloc(Row[f32, 8])
    last  = pos // 16
    first = 0 if global_attn else maximum(pos + 1 - extent, 0) // 16

    for t in loop(part, last - first + 1, splits):
      pair    = noc.read(cache[h // 3, (last - t) % cache.tiles[1]], stages=4)
      weights = noc.read(rel[pos % 16, minimum(t, 65)], stages=4)

      bias = dst.alloc(Row[f32])
      fpu.mvmul(bias, unpack.b(rb), unpack.a(weights), fidelity=2)

      dot = dst.alloc(Row[f32])
      for q_i, k_i in zip_tiles(qb, pair[0]):
        fpu.mvmul(dot, unpack.b(q_i), unpack.a(k_i, T=True), fidelity=2)

      back  = -lane() + (pos % 16 + 16 * t)
      valid = back >= 0 if global_attn else (back >= 0) & (back < extent)
      s     = where(valid, dot * (128**-0.5) + bias, -1e30)
      peak  = maximum(m, sfpu.max(s, over=cols))
      alpha = exp(m - peak)
      p     = exp(s - peak)
      l.set(l * alpha + sfpu.sum(p, over=cols))
      m.set(peak)
      o *= alpha

      prob = pack(p, dtype=bf16)
      pb = unpack.b(prob)
      for j in range(0, 8, 4):                         # 2-trip unroll: Dst slice offsets must be static
        fpu.mvmul(o[j:j+4], pb, unpack.a(pair[1, j:j+4]), fidelity=2)

    pack(m, to=partial[0])
    pack(l, to=partial[1])
    pack(o, to=partial[2:10])

  noc.gather(partial, to=gathered[workers.split], root=workers.at(split=0), where=workers.active)

  with on(workers.split == 0):
    h = workers.head
    ms = dst.alloc(Row[f32], -1e30)
    for i in range(splits): ms.set(maximum(ms, unpack.dst(gathered[i, 0])))
    l, o = dst.alloc(Row[f32]), dst.alloc(Row[f32, 8])
    for i in loop(splits):
      factor = exp(unpack.dst(gathered[i, 0]) - ms)
      l += unpack.dst(gathered[i, 1]) * factor
      o += unpack.dst(gathered[i, 2:10]) * factor
    gate = unpack.dst(noc.read(qkv[hq + h]).as_rows())
    pack(o / l * sigmoid(gate), to=head_out)
    noc.write(head_out, to=y[h])

  noc.gather(head_out, to=attn[workers.head], root=workers.at(head=0, split=0), where=workers.split == 0)
  noc.broadcast(attn, group=all_cores())

@kernel(cores=128)
def load_attn_out_l1(weights:Tile[bf16,16,8,3,"k_per",3], local:Mut[L1[Tile[bf16,3,"k_per",3]]]):
  noc.read(weights[core.id % 16, core.id // 16], to=local)

def residual(x, ring, w, stream, pos, boundary=False):
  old, taps = noc.read(ring), noc.read(w)
  if not boundary: res = noc.read(stream)
  noc.write(pack(x), to=ring[pos & 3])
  y = sconv(x, old, taps, pos)
  noc.write(pack(y if boundary else y + unpack.dst(res)), to=stream)

@kernel(cores=128)
def attn_out_l1(attn:Attention, W:L1[Tile[bf16,3,"k_per",3]], ring:Mut[Row[f32,16,4,9]], w:Row[f32,16,4,9],
                streams:Mut[Row[f32,9,16,9]], ar_l1:Mut[L1[Row[f32,9]]], pos:int, row:int, *, boundary, tp=1):
  """16 output groups of nine tiles each, with eight K splits sharing a gather."""
  k_per = W.tiles[1]
  workers = core.map(k=8, output=16)
  out_g, kp = workers.output, workers.k
  xk = attn.flatten().chunk(k_per)[kp]
  part = l1.alloc(Row[f32, 3, 3])
  for j in range(3):
    acc = dst.alloc(Row[f32, 3])
    for k in loop(k_per): fpu.mvmul(acc, unpack.b(xk[k]), unpack.a(W[j, k]), fidelity=2)
    pack(acc, to=part[j])
  parts = l1.alloc(Row[f32, 8, 9])
  noc.gather(part.flatten(), to=parts[kp], root=workers.at(k=0))
  with on(kp == 0):
    acc = unpack.dst(parts[0])
    for k in loop(1, 8): acc += unpack.dst(parts[k])
    if tp > 1:
      pack(acc, to=ar_l1)
    else:
      residual(acc, ring[out_g], w[out_g], streams[row.clamp(0, 8), out_g], pos, boundary)

@kernel(cores=16)
def attn_ar_residual(ar_l1:L1[Row[f32,9]], ring:Mut[Row[f32,16,4,9]], w:Row[f32,16,4,9],
                     streams:Mut[Row[f32,9,16,9]], pos:int, row:int, *, boundary):
  """16-core 2x400G Ethernet AllReduce (3.5 us, zero DRAM roundtrip) + sconv residual."""
  c = core.id
  peer = l1.alloc(Row[f32, 9])
  noc.send(ar_l1, to=peer, peer=core.remote())
  x = unpack.dst(ar_l1) + unpack.dst(peer)
  residual(x, ring[c], w[c], streams[row.clamp(0, 8), c], pos, boundary)

@kernel(cores=CORES)
def attn_out(attn:Attention, W:Tile[bf16,144,192,1], ring:Mut[Row[f32,144,4,1]], w:Row[f32,144,4,1],
             streams:Mut[Row[f32,9,144,1]], pos:int, row:int, *, boundary):
  for job in shard(144, per_row=ROW_144):
    x = gemv(W[job], attn.flatten(), slab=8, fidelity=2)
    residual(x, ring[job], w[job], streams[row.clamp(0, 8), job], pos, boundary)

@kernel(cores=128)
def attn_out_tp2(attn:Attention, W:Tile[bf16,16,8,3,12,3], ar_l1:Mut[L1[Row[f32,9]]]):
  """128-core TP=2 DRAM attn_out into persistent L1 (followed by 16-core attn_ar_residual)."""
  workers = core.map(k=8, output=16)
  out_g, kp = workers.output, workers.k
  xk = attn.flatten().chunk(12)[kp]
  wt = noc.read(W[out_g, kp], stages=1)
  part = l1.alloc(Row[f32, 3, 3])
  for j in range(3):
    acc = dst.alloc(Row[f32, 3])
    for k in loop(12): fpu.mvmul(acc, unpack.b(xk[k]), unpack.a(wt[j, k]), fidelity=2)
    pack(acc, to=part[j])
  parts = l1.alloc(Row[f32, 8, 9])
  noc.gather(part.flatten(), to=parts[kp], root=workers.at(k=0))
  with on(kp == 0):
    acc = unpack.dst(parts[0])
    for k in loop(1, 8): acc += unpack.dst(parts[k])
    pack(acc, to=ar_l1)

@kernel(cores=128)
def load_router_l1(weights:Tile[bf16,8,16,9,1], local:Mut[L1[Tile[bf16,9,1]]]):
  noc.read(weights[core.id % 8, core.id // 8], to=local)

def topk8(acc, bias, ids, weights, scale):
  sc = sigmoid(acc)
  key = dst.alloc(acc.spec, sc + unpack.dst(bias))
  scores = pack(sc)
  ln = dst.alloc(acc.spec, lane().cast(f32))
  chosen = dst.alloc(Row[i32])
  for k in loop(8):
    best = sfpu.max(where(key < sfpu.max(key, over=all), -999., -ln), over=all)
    chosen.set_lane(k, (-best).cast(i32))
    key.set(where(ln == -best, -1e30, key))
  pack(chosen, to=ids)
  w = dst.alloc(SCALAR)
  for k in loop(8): w.set_lane(k, scores.elem[scalar(ids.elem[k], clamp=(0, 127))])
  pack(w / (sfpu.sum(w, over=cols) + 1e-20) * scale, to=weights)
  return key

Hidden = L1[Row[bf16, 144]]
ExpertIds = L1[Row[i32]]
ExpertWeights = L1[Row[f32]]
Activations = L1[Row[bf16, 8, "inter_t"]]

@kernel(cores=CORES)
def route_topk8(src:Streams, gamma:Tile[f32,1,NT], W:Spec, bias:L1[Tile[f32,1](rows=8)],
                hn:Mut[Row[bf16,144]], logits:Mut[Tile[f32,1,1](rows=8)], ids:Mut[Row[i32,1,1]], wts:Mut[Row[f32,1,1]],
                hidden:Mut[Hidden], expert_ids:Mut[ExpertIds], weights:Mut[ExpertWeights], query:Queries=None, *,
                n_s=1, scale=8., in_l1=True):
  """128 cores compute the router projection. Core 0 selects and broadcasts eight experts."""
  workers = core.map(k=16, output=8)
  active, kp, out_i = workers.active, workers.k, workers.output
  s, g = noc.read(src[:n_s], multicast=all_cores()), noc.read(gamma[:1], multicast=all_cores())
  x = unpack.dst(s[0]) if query is None else mix(s, noc.read(query[:1], multicast=all_cores())[0])
  pack(x * inv_rms(x) * unpack.dst(g[0]), to=hidden.as_faces())
  noc.write(hidden, to=hn, where=core.id == 0)
  part = l1.alloc(SCALAR)
  with on(active):
    wt = W if in_l1 else noc.read(W[out_i, kp])
    xk = hidden.chunk(9)[kp]
    acc = dst.alloc(SCALAR)
    for k in loop(9): fpu.mvmul(acc, unpack.b(xk[k]), unpack.a(wt[k]), fidelity=2)
    pack(acc, to=part)
  lg = l1.alloc(Row[f32, 16, 8])
  noc.gather(part, to=lg[kp, out_i], root=coord(0, 0), where=active)
  with on(core.id == 0):
    lgt = lg.as_faces(rows=8)
    acc = dst.alloc(Tile[f32, 1](rows=8))
    for p in range(0, 16, 4): acc.set(sum((unpack.dst(lgt[p+i]) for i in range(4)), acc))
    noc.write(pack(acc), to=logits[0])
    topk8(acc, bias, expert_ids, weights, scale)
    noc.write(expert_ids, to=ids[0])
    noc.write(weights, to=wts[0])
  noc.broadcast(expert_ids, group=all_cores())
  noc.broadcast(weights, group=all_cores())

@kernel(cores=CORES)
def moe_up(hn: L1[Row[bf16, 144]], W: Tile[bfp4 | bfp8, "E", 2, "n_blk", 144, 4],
           ids: L1[Row[i32]], wts: L1[Row[f32]], activations: Mut[L1[Row[bf16, 8, "inter_t"]]],
           *, slab=12, gate_cap=4., up_cap=25.):
  n_blk = W.tiles[2]
  fid = 1 if W.dtype is bfp4 else 2
  total_jobs = 8 * n_blk
  act = activations.flatten().chunk(4)
  if total_jobs <= CORES:
    # Spread 72 jobs evenly across all 10 rows (both left & right DRAM edges) to saturate all 8 GDDR6 banks
    base, cnt = partition(total_jobs, per_row=(7, 7, 7, 7, 7, 7, 7, 7, 8, 8))
    active = cnt > 0
    out = l1.alloc(Row[bf16, 4])
    with on(active):
      job = base.clamp(0, total_jobs - 1)
      e, nb = job // n_blk, job % n_blk
      expert = scalar(ids.elem[e], clamp=(0, W.tiles[0] - 1))
      g, u = dst.alloc(Row[f32, 4]), dst.alloc(Row[f32, 4])
      for span in blocks(144, slab):
        wg = noc.read(W[expert, 0, nb, span], stages=4)
        wu = noc.read(W[expert, 1, nb, span], stages=4)
        for xi, g_i, u_i in zip_tiles(hn[span], wg, wu):
          b = unpack.b(xi)
          fpu.mvmul(g, b, unpack.a(g_i, T=True), fidelity=fid)
          fpu.mvmul(u, b, unpack.a(u_i, T=True), fidelity=fid)
      up = tanh(u / up_cap) * wts.elem[e]
      pack(tanh(g / gate_cap) * up * sigmoid(g) * (gate_cap * up_cap), to=out)
    noc.gather(out, to=act[base.clamp(0, total_jobs - 1)], root=coord(0, 0), where=active)
  else:
    base, cnt = partition(total_jobs, per_row=ROW_144)
    out = l1.alloc(Row[bf16, 2, 4])
    for step in loop(cnt):
      e, nb = (base + step) // n_blk, (base + step) % n_blk
      expert = scalar(ids.elem[e], clamp=(0, W.tiles[0] - 1))
      g, u = dst.alloc(Row[f32, 4]), dst.alloc(Row[f32, 4])
      for span in blocks(144, slab):
        wg = noc.read(W[expert, 0, nb, span], stages=4)
        wu = noc.read(W[expert, 1, nb, span], stages=4)
        for xi, g_i, u_i in zip_tiles(hn[span], wg, wu):
          b = unpack.b(xi)                             # pinned in SrcB across both mvmuls
          fpu.mvmul(g, b, unpack.a(g_i, T=True), fidelity=fid)
          fpu.mvmul(u, b, unpack.a(u_i, T=True), fidelity=fid)
      up = tanh(u / up_cap) * wts.elem[e]
      pack(tanh(g / gate_cap) * up * sigmoid(g) * (gate_cap * up_cap), to=out[step])
    noc.gather(out[0], to=act[base], root=coord(0, 0))
    noc.gather(out[1], to=act[base + 1], root=coord(0, 0), where=cnt == 2)
  noc.broadcast(activations, group=all_cores())

@kernel(cores=CORES)
def moe_down(act:Activations, W:Tile[bfp4 | bfp8,"E",36,"inter_t",4], ids:ExpertIds, y:Mut[Row[f32,8,36,4]]):
  fid = 1 if W.dtype is bfp4 else 2
  for e, nb in shard(8, 36, per_row=ROW_288):
    expert = scalar(ids.elem[e], clamp=(0, W.tiles[0]-1))
    noc.write(pack(gemv(W[expert, nb], act[e], slab=12, stages=3, fidelity=fid)), to=y[e, nb])

@kernel(cores=72)
def moe_add(parts:Row[f32,8,72,2], ring:Mut[Row[f32,72,4,2]], w:Row[f32,72,4,2],
            streams:Mut[Row[f32,9,72,2]], pos:int, row:int):
  c = core.id
  p = noc.read(parts[:, c])
  x = sum(unpack.dst(p[i]) for i in range(8))
  residual(x, ring[c], w[c], streams[row.clamp(0, 8), c], pos)

@kernel(cores=16)
def moe_add_tp2(parts:Row[f32,8,16,9], ring:Mut[Row[f32,16,4,9]], w:Row[f32,16,4,9],
                streams:Mut[Row[f32,9,16,9]], pos:int, row:int):
  """16-core TP=2 MoE reduce + 3.5 us Ethernet AllReduce + sconv residual."""
  c = core.id
  p = noc.read(parts[:, c])
  acc = dst.alloc(Row[f32, 9])
  for i in loop(8): acc += unpack.dst(p[i])
  local = pack(acc)
  peer = l1.alloc(Row[f32, 9])
  noc.send(local, to=peer, peer=core.remote())
  x = unpack.dst(local) + unpack.dst(peer)
  residual(x, ring[c], w[c], streams[row.clamp(0, 8), c], pos)

@kernel(cores=CORES)
def unembed(src:Streams, gamma:Tile[f32,1,NT], query:Queries, W:Tile[bf16 | bfp8,"blocks",144,4],
            logits:Mut[Row[f32,"blocks",4]], best_v:Mut[Row[f32,CORES,4]], best_i:Mut[Row[i32,CORES,4]], *, n_s, cap):
  """Give the extra jobs to the bottom rows for DRAM bandwidth."""
  cx, cy, (base, more) = core.x, core.y, divmod(W.tiles[0], CORES)
  fast_id = where(cy >= 8, (9 - cy) * 13 + cx, 26 + (7 - cy) * 14 + cx)
  x = prepared_all(src, gamma, query, n_s, 1)[0]
  top, at = dst.alloc(Row[f32, 4], -1e30), dst.alloc(Row[i32, 4])
  for step in loop(where(fast_id < more, base + 1, base)):
    job = fast_id + step * CORES
    v = tanh(gemv(W[job], x, slab=8, fidelity=2) / cap) * cap
    at.set(where(top < v, job, at))
    top.set(maximum(top, v))
    noc.write(pack(v, stages=2), to=logits[job])
  noc.write(pack(top), to=best_v[core.id])
  noc.write(pack(at), to=best_i[core.id])

@kernel(cores=1)
def next_token(best_v:Tile[f32,CORES,1](rows=4), best_i:Tile[i32,CORES,1](rows=4),
               tokens:Mut[Row[i32,"ctx",1]], out:Mut[Row[i32,1,1]], pos:int, vocab_offset:int, *, tp=1):
  tops, ats = noc.read(best_v), noc.read(best_i)
  top, at = dst.alloc(Tile[f32,1](rows=4), -1e30), dst.alloc(Tile[i32,1](rows=4))
  for i in loop(CORES):
    v, av = unpack.dst(tops[i]), unpack.dst(ats[i])
    at.set(where(top < v, av, at))
    top.set(maximum(top, v))
  max_v = sfpu.max(top, over=all)
  best = sfpu.max(where(top < max_v, -1e30, -((at << 6) + lane()).cast(f32)), over=all)
  local_tok = (-best).cast(i32) + vocab_offset
  if tp > 1:
    lv_l1, lt_l1 = pack(max_v), pack(local_tok)
    pv_l1, pt_l1 = l1.alloc(Row[f32]), l1.alloc(Row[i32])
    noc.send(lv_l1, to=pv_l1, peer=core.remote())
    noc.send(lt_l1, to=pt_l1, peer=core.remote())
    lv, pv = unpack.dst(lv_l1), unpack.dst(pv_l1)
    lt, pt = unpack.dst(lt_l1), unpack.dst(pt_l1)
    tok = pack(where((lv > pv) | ((lv == pv) & (lt < pt)), lt, pt))
  else:
    tok = pack(local_tok)
  noc.write(tok, to=tokens[pos.clamp(0, tokens.tiles[0]-2) + 1])
  noc.write(tok, to=out[0])

@kernel(cores=CORES)
def load_bias(x:Tile[f32,1](rows=8), bias:Mut[L1[Tile[f32,1](rows=8)]]):
  noc.read(x, to=bias)


def tt(a:np.ndarray|torch.Tensor, *, dtype=None, shape:tuple[int, ...]|None=None, device=0, cluster=None) -> Tensor:
  if isinstance(a, torch.Tensor): a = (a.view(torch.uint16) if a.dtype is torch.bfloat16 else a).numpy()
  arr = np.ascontiguousarray(a, np.float32 if (a.dtype.kind == "f" and dtype is None) else a.dtype)
  if cluster is not None and device is not cluster.cards[0] and arr.nbytes >= (4 << 20) and cluster.links.get((cluster.cards[0], device)):
    tmp = Tensor.from_numpy(arr, dtype=dtype, shape=shape, device=cluster.cards[0])
    out = tmp.to(device, via="eth")
    tmp.free()
    return out
  return Tensor.from_numpy(arr, dtype=dtype, shape=shape, device=device)

def zeros(shape:tuple[int, ...], dtype=f32, device=0) -> Tensor: return Tensor.zeros(shape, dtype=dtype, device=device)
def bf16_np(t:Tensor) -> np.ndarray: return (t.numpy().ravel().astype(np.uint32) << 16).view(np.float32)

def faces(w:torch.Tensor, n:int=4) -> np.ndarray:
  """[N, K] -> bf16 [N / (16*n) rounded up, K/16, n, 16 (k), 16 (n)]"""
  a = w.to(torch.bfloat16).view(torch.uint16).numpy()
  a = np.pad(a, ((0, -a.shape[0] % (16 * n)), (0, 0)))
  return a.reshape(-1, n, 16, a.shape[1] // 16, 16).transpose(0, 3, 1, 4, 2)

def quantize_bfp8(t:Tensor) -> Tensor:
  """Convert a tiled BF16 weight tensor (..., width, 16, 16) to BFP8 on-device and free the BF16 source."""
  width = t.shape[-3]
  out = Tensor.empty(t.shape, bfp8, device=t.card)
  g = CommandGraph()
  g.launch(bf16_to_bfp8, t.view(-1, width, 16, 16), out.view(-1, width, 16, 16))
  g.compile().run(wait=True)
  t.free()
  return out

class Inkling2Mini:
  def __init__(self, max_ctx:int=2048, layers:list[int]|None=None, head:bool=True, offline:bool=False, tp:int=1, bfp8_dense:bool=False):
    assert tp in (1, 2), f"tp must be 1 or 2, got {tp}"
    t0, self.offline, self.tp, self.bfp8_dense = time.perf_counter(), offline, tp, bfp8_dense
    self.cfg = json.loads((WEIGHTS / "nvfp4/config.json").read_text())["text_config"]
    cfg, lc = self.cfg, self.cfg["loop_config"]
    self.loop, self.passes, self.n_layers, self.max_ctx = range(lc["core_start"], lc["core_end"]), lc["num_passes"], cfg["num_hidden_layers"], max_ctx
    self.ql = qkv_layout(tp)
    self.hq, self.hkv = self.ql.hq, self.ql.hkv
    self.inter_blk, self.inter_t = 18 // tp, 72 // tp
    self.vocab_blk = 3126 // tp
    self.attn_splits = 4 if tp == 2 else 5
    self.layer_ids = list(range(self.n_layers) if layers is None else layers)

    if offline:
      self.cluster = None
      self.devices = list(range(tp))
    else:
      self.f = safe_open(str(WEIGHTS / "tt.safetensors"), framework="pt")
      if tp == 2:
        self.cluster = get_cluster()
        self.devices = list(self.cluster.cards[:2])
      else:
        self.cluster = None
        self.devices = [get_card(0)]

    self.ranks = [self._init_rank(r, head=head) for r in range(tp)]
    self.l1_floor = min(r.l1_floor for r in self.ranks)
    # Alias rank 0 onto self for single-card compatibility
    r0 = self.ranks[0]
    self.embed_norm, self.norm, self.output_query = r0.embed_norm, r0.norm, r0.output_query
    self.message_queries, self.tau, self.s, self.layers = r0.message_queries, r0.tau, r0.s, r0.layers
    if head: self.embed, self.unembed = r0.embed, r0.unembed
    self.reset([])
    if not offline: print(f"Loaded {len(self.layer_ids)} layers (tp={tp}) in {time.perf_counter() - t0:.2f}s", flush=True)

  def _init_rank(self, rank:int, *, head:bool) -> SimpleNamespace:
    cfg, dev, cl, ql = self.cfg, self.devices[rank], self.cluster, self.ql
    floor = [L1_END]
    def _l1(shape, dtype, name=""):
      if not self.offline: return Tensor.l1(shape, dtype=dtype, device=dev)
      floor[0] -= round_up(max(64, int(prod(shape)) * dtype.itemsize), 64)
      return Tensor.abstract_l1(shape, dtype=dtype, name=f"r{rank}.{name}")
    def _abs(shape, dtype=f32, name=""): return Tensor.abstract(shape, dtype=dtype, name=f"r{rank}.{name}")
    def _tt(a, *, dtype=None, shape=None): return tt(a, dtype=dtype, shape=shape, device=dev, cluster=cl)
    mk = (lambda shp, dt=f32, k="": _abs(shp, dt, k)) if self.offline else (lambda shp, dt=f32, k="": zeros(shp, dt, device=dev))

    if self.offline:
      embed_norm, norm, output_query = (_abs((NT, 1, 16, 16), f32, n) for n in ("embed_norm", "norm", "output_query"))
      message_queries = _abs((48, NT, 1, 16, 16), f32, "message_queries")
      embed = _abs((cfg["vocab_size"], NT, 1, 16, 16), bf16, "embed") if head else None
      unembed = _abs((self.vocab_blk, 18, 8, 4, 16, 16), bfp8 if self.bfp8_dense else bf16, "unembed") if head else None
      layers = {i: self._abstract_layer(i, _l1, _abs) for i in self.layer_ids}
    else:
      embed_norm, norm, output_query = (_tt(self.get(n), shape=(NT, 1, 16, 16)) for n in ("embed_norm.weight", "norm.weight", "attn_res.output_query"))
      q, kv = (self.get(f"middle_cycle_cross_pass_{n}").reshape(-1, 2, WIDTH) for n in ("queries", "kv_queries"))
      message_queries = _tt(torch.cat([q[:, :1], kv, q[:, 1:]], 1), shape=(48, NT, 1, 16, 16))
      if head:
        embed = _tt(self.f.get_tensor("model.llm.embed.weight"), dtype=bf16, shape=(cfg["vocab_size"], NT, 1, 16, 16))
        u_all = self.f.get_tensor("model.llm.unembed.weight")[:cfg["unpadded_vocab_size"]]
        v_per = self.vocab_blk * 64
        u_slice = u_all[rank * v_per : (rank + 1) * v_per]
        unembed = _tt(faces(u_slice, 4), dtype=bf16, shape=(self.vocab_blk, 18, 8, 4, 16, 16))
        if self.bfp8_dense: unembed = quantize_bfp8(unembed)
      else:
        embed, unembed = None, None
      layers = {i: self.load_layer(i, rank, dev, cl) for i in self.layer_ids}

    s = SimpleNamespace(
      triangle=_abs((1,16,16),bf16,"triangle") if self.offline else _tt(torch.tril(torch.ones((1,16,16))).bfloat16(),dtype=bf16),
      ends=_l1((8,1,1,16),i32,"ends"),
      plan=_l1((CORES,1,1,16),i32,"plan"),
      parts=mk((8, 36, 4, 1, 16), f32, "parts"),
      streams=mk((9, NT, 1, 16, 16), f32, "streams"),
      messages=mk((48, NT, 1, 16, 16), f32, "messages"),
      gated=mk((3, NT, 1, 16, 16), f32, "gated"),
      qkv=mk((ql.buf_blocks, 2, 1, 16), f32, "qkv"),
      router=mk((1, 1, 8, 16), f32, "router"),
      wts=mk((1, 1, 1, 16), f32, "wts"),
      logits=mk((self.vocab_blk, 4, 1, 16), f32, "logits"),
      best_v=mk((CORES, 4, 1, 16), f32, "best_v"),
      best_i=mk((CORES, 4, 1, 16), i32, "best_i"),
      attn=mk((self.hq, 1, 8, 16), bf16, "attn"),
      hn=mk((16 * NT, 1, 16), bf16, "hn"),
      ids=mk((1, 1, 1, 16), i32, "ids"),
      out=mk((1, 1, 1, 16), i32, "out"),
      attn_l1=_l1((self.hq * 8, 1, 16), bf16, "attn_l1"),
      hn_l1=_l1((144, 1, 16), bf16, "hn_l1"),
      ids_l1=_l1((1, 1, 16), i32, "ids_l1"),
      wts_l1=_l1((1, 1, 16), f32, "wts_l1"),
      act_l1=_l1((8, self.inter_t, 1, 16), bf16, "act_l1"),
      ar_l1=_l1((9, 1, 16), f32, "ar_l1"),
    )
    scale = np.maximum(np.arange(1, -(-self.max_ctx // 16) * 16 + 1) / cfg["log_scaling_n_floor"], 1)
    tau_shp = (len(scale) // 16, 1, 16)
    tau = _abs(tau_shp, f32, "tau") if self.offline else _tt(1 + cfg["log_scaling_alpha"] * np.log(scale), shape=tau_shp)
    return SimpleNamespace(rank=rank, dev=dev, l1_floor=floor[0], vocab_offset=rank * self.vocab_blk * 64,
                           embed_norm=embed_norm, norm=norm, output_query=output_query, message_queries=message_queries,
                           embed=embed, unembed=unembed, layers=layers, s=s, tau=tau, caches={})

  def _l1_policy(self, i:int) -> tuple[bool, bool]:
    """(o_in_l1, r_in_l1): TP=2 halves wo_ud per card (54 KiB), fitting 18 layers + all 24 routers in L1 with >400 KiB headroom."""
    if self.tp == 2: return i < self.loop.stop, True
    return i in range(self.loop.start, self.loop.stop - 2), i in self.loop

  def _abstract_layer(self, i:int, _l1, _abs) -> SimpleNamespace:
    full, bits = i not in self.cfg["local_layer_ids"], (8 if i >= 20 else 4)
    wdt = bfp8 if bits == 8 else bfp4
    o_in_l1, r_in_l1 = self._l1_policy(i)
    k_per = 24 // self.tp
    o_nonl1_shp = (16, 8, 3, k_per, 3, 16, 16) if self.tp == 2 else (144, 24, 8, 1, 16, 16)
    attn_conv_shp = (16, 4, 9, 1, 16) if (o_in_l1 or self.tp == 2) else (144, 4, 1, 1, 16)
    mlp_conv_shp = (16, 4, 9, 1, 16) if self.tp == 2 else (72, 4, 2, 1, 16)
    l: dict[str, Tensor] = dict(
      bias=_l1((1, 8, 16), f32, f"l{i}.bias"),
      router=_l1((9, 1, 16, 16), bf16, f"l{i}.router_l1") if r_in_l1 else _abs((8, 16, 9, 1, 16, 16), bf16, f"l{i}.router"),
      o=_l1((3, k_per, 3, 16, 16), bf16, f"l{i}.o_l1") if o_in_l1 else _abs(o_nonl1_shp, bf16, f"l{i}.o"),
      o_prompt=_abs((72, self.hq * 8, 2, 16, 16), bf16, f"l{i}.o_prompt"),
      router_prompt=_abs((8, 144, 1, 16, 16), bf16, f"l{i}.router_prompt"),
      qkv=_abs((self.ql.blocks[full], 36, 4, 2, 16, 16), bfp8 if self.bfp8_dense else bf16, f"l{i}.qkv"),
      q_scale=_abs((self.hq, 1, 8, 16), f32, f"l{i}.q_scale"),
      r_scale=_abs((self.hq, 1, 1, 16), f32, f"l{i}.r_scale"),
      rel=_abs((16, 68, 16, 16), bf16, f"l{i}.rel"),
      attn_conv=_abs(attn_conv_shp, f32, f"l{i}.attn_conv"),
      mlp_conv=_abs(mlp_conv_shp, f32, f"l{i}.mlp_conv"),
      kv_conv=_abs((2, self.hkv, 4, 1, 8, 16), f32, f"l{i}.kv_conv"),
      qkv_norms=_abs((3, NT, 1, 16, 16), f32, f"l{i}.qkv_norms"),
      mlp_norm=_abs((1, NT, 1, 16, 16), f32, f"l{i}.mlp_norm"),
      w13=_abs((128, 2, self.inter_blk, 144, 4, 16, 16), wdt, f"l{i}.w13"),
      w2=_abs((128, 36, self.inter_t, 4, 16, 16), wdt, f"l{i}.w2"),
      mlp_query=_abs((1, NT, 1, 16, 16), f32, f"l{i}.mlp_query"),
    )
    if i: l["attn_query"] = _abs((3 if full else 1, NT, 1, 16, 16), f32, f"l{i}.attn_query")
    if i in self.loop:
      for who, n in (("akv", 3), ("mlp", 1)):
        l[who + "_down"] = _abs((n * 36, 8, 4, 16, 16), bf16, f"l{i}.{who}_down")
        l[who + "_fg"] = _abs((n * 36, 2, 4, 4, 16, 16), bf16, f"l{i}.{who}_fg")
    return SimpleNamespace(full=full, bits=bits, o_l1=o_in_l1, r_l1=r_in_l1, **l)

  @classmethod
  def trace_offline(cls, max_ctx:int=1024, compile_kernels:bool=True, tp:int=1, bfp8_dense:bool=False) -> tuple[CommandGraph, CommandGraph, Inkling2Mini]:
    m = cls(max_ctx=max_ctx, offline=True, tp=tp, bfp8_dense=bfp8_dense)
    body_g = CommandGraph(l1_limit=m.l1_floor, compile_kernels=compile_kernels)
    m.body(body_g, Param("pos", "i"))
    head_g = CommandGraph(l1_limit=m.l1_floor, compile_kernels=compile_kernels)
    m.head(head_g, Param("pos", "i"))
    return body_g, head_g, m

  def get(self, name:str) -> torch.Tensor: return self.f.get_tensor("model.llm." + name).float()
  def load_layer(self, i:int, rank:int, dev, cl) -> SimpleNamespace:
    def get(name:str) -> torch.Tensor: return self.f.get_tensor(f"model.llm.layers.{i}.{name}")
    def weight_f32(name:str) -> torch.Tensor: return get(name).float()
    def taps(name:str) -> torch.Tensor: return weight_f32(name + ".weight")[:, 0].flip(-1).T
    def _tt(a, *, dtype=None, shape=None): return tt(a, dtype=dtype, shape=shape, device=dev, cluster=cl)
    def slice0(t:torch.Tensor) -> torch.Tensor:
      n = t.shape[0] // self.tp
      return t[rank * n : (rank + 1) * n]
    full = i not in self.cfg["local_layer_ids"]
    # Order: q, gate, k, v, r, sink (, k_dyn, v_dyn) — keeps q, gate, k, v 8-row aligned for tp=1 and tp=2
    proj = [faces(slice0(get(f"attn.{n}.weight")), 2) for n in ("wq_du", "gate_attn", "wk_dv", "wv_dv", "wr_du", "attn_sink_proj")]
    if full: proj += [faces(slice0(get(f"attn.{n}_sconv.weight_proj")), 2) for n in "kv"]
    w13_raw, w2_raw = (get(f"mlp.experts.{n}_weight") for n in ("w13", "w2"))
    bits = 8 if w13_raw.shape[-1] == 1088 else 4
    wdt = bfp8 if bits == 8 else bfp4
    if self.tp == 2:
      w13_s = w13_raw.reshape(128, 2, 18, 144, -1)[:, :, rank * self.inter_blk : (rank + 1) * self.inter_blk].contiguous()
      w2_s = w2_raw[:, :, rank * self.inter_t : (rank + 1) * self.inter_t].contiguous()
    else:
      w13_s, w2_s = w13_raw, w2_raw
    o_in_l1, r_in_l1 = self._l1_policy(i)
    wo_all = get("attn.wo_ud.weight")
    k_cols = wo_all.shape[1] // self.tp
    wo_s = wo_all[:, rank * k_cols : (rank + 1) * k_cols].contiguous()
    k_per = 24 // self.tp
    bias = Tensor.l1((1, 8, 16), dtype=f32, device=dev)
    load_bias(_tt(weight_f32("mlp.gate.bias"), shape=(1, 8, 16)), bias)
    l1_weights: dict[str, Tensor] = dict(bias=bias)
    if r_in_l1:
      router_l1 = Tensor.l1((9, 1, 16, 16), dtype=bf16, device=dev)
      load_router_l1(_tt(faces(get("mlp.gate.weight"), 1), dtype=bf16, shape=(8, 16, 9, 1, 16, 16)), router_l1)
      l1_weights["router"] = router_l1
    if o_in_l1:
      o_w = faces(wo_s, 3).reshape(16, 3, 8, k_per, 3, 16, 16).transpose(0, 2, 1, 3, 4, 5, 6)
      o_l1 = Tensor.l1((3, k_per, 3, 16, 16), dtype=bf16, device=dev)
      load_attn_out_l1(_tt(o_w, dtype=bf16, shape=(16, 8, 3, k_per, 3, 16, 16)), o_l1)
      l1_weights["o"] = o_l1
    attn_taps = taps("attn_sconv")
    if o_in_l1 or self.tp == 2:
      ac_t, ac_shp = attn_taps.reshape(4, 16, 9, 16).transpose(0, 1), (16, 4, 9, 1, 16)
    else:
      ac_t, ac_shp = attn_taps.reshape(4, 144, 16).transpose(0, 1), (144, 4, 1, 1, 16)
    mlp_taps = taps("mlp_sconv")
    if self.tp == 2:
      mc_t, mc_shp = mlp_taps.reshape(4, 16, 9, 16).transpose(0, 1), (16, 4, 9, 1, 16)
    else:
      mc_t, mc_shp = mlp_taps.reshape(4, 72, 32).transpose(0, 1), (72, 4, 2, 1, 16)
    kv_c_all = torch.stack([weight_f32(f"attn.{n}_sconv.static_w") if full else taps(f"attn.{n}_sconv") for n in "kv"], 0).reshape(2, 4, 8, 128).transpose(1, 2)
    kv_c_s = kv_c_all[:, rank * self.hkv : (rank + 1) * self.hkv].contiguous()
    qkv_t = _tt(np.concatenate(proj), dtype=bf16, shape=(self.ql.blocks[full], 36, 4, 2, 16, 16))
    if self.bfp8_dense: qkv_t = quantize_bfp8(qkv_t)
    l: dict[str, Tensor] = dict(
      o_prompt=_tt(faces(wo_s, 2), dtype=bf16),
      router_prompt=_tt(faces(get("mlp.gate.weight"), 1), dtype=bf16),
      qkv=qkv_t,
      q_scale=_tt(slice0(weight_f32("attn.q_l2_clip.scale")), shape=(self.hq, 1, 8, 16)),
      r_scale=_tt(slice0(weight_f32("attn.rel_l2_clip.scale")), shape=(self.hq, 1, 1, 16)),
      rel=_tt(rel_faces(get("attn.rel_logits_proj.proj")), dtype=bf16),
      attn_conv=_tt(ac_t, shape=ac_shp),
      mlp_conv=_tt(mc_t, shape=mc_shp),
      kv_conv=_tt(kv_c_s, shape=(2, self.hkv, 4, 1, 8, 16)),
      qkv_norms=_tt(torch.stack([weight_f32(f"{n}_input_norm.weight" if full else "attn_norm.weight") for n in "qkv"]), shape=(3, NT, 1, 16, 16)),
      mlp_norm=_tt(weight_f32("mlp_norm.weight"), shape=(1, NT, 1, 16, 16)),
      w13=_tt(w13_s, dtype=wdt, shape=(128, 2, self.inter_blk, 144, 4, 16, 16)),
      w2=_tt(w2_s, dtype=wdt, shape=(128, 36, self.inter_t, 4, 16, 16)),
      mlp_query=_tt(self.get(f"attn_res.mlp_queries.{i}"), shape=(1, NT, 1, 16, 16)),
    )
    if not o_in_l1:
      if self.tp == 2:
        o_w = faces(wo_s, 3).reshape(16, 3, 8, k_per, 3, 16, 16).transpose(0, 2, 1, 3, 4, 5, 6)
        l["o"] = _tt(o_w, dtype=bf16, shape=(16, 8, 3, k_per, 3, 16, 16))
      else:
        l["o"] = _tt(faces(wo_s, 1), dtype=bf16, shape=(144, 24, 8, 1, 16, 16))
    if not r_in_l1: l["router"] = _tt(faces(get("mlp.gate.weight"), 1), dtype=bf16, shape=(8, 16, 9, 1, 16, 16))
    if i: l["attn_query"] = _tt(self.get(f"attn_res.attn_queries.{i-1}"), shape=(3 if full else 1, NT, 1, 16, 16))
    if i in self.loop:
      for who, names, w_cols in (("akv", ("attn", "k", "v"), 4), ("mlp", ("mlp",), 4)):
        group = w_cols * 9
        k_down, n_out = 288 // group, 144 // group
        l[who + "_down"] = _tt(np.concatenate([faces(get(f"controllers.{c}.down_weight"), 4).reshape(group, k_down, 4, 16, 16) for c in names]),
                               dtype=bf16, shape=(len(names) * group, k_down, 4, 16, 16))
        l[who + "_fg"] = _tt(np.concatenate([np.stack([faces(get(f"controllers.{c}.{w}_weight"), n_out) for w in ("forget", "gain")], 1) for c in names]),
                             dtype=bf16, shape=(len(names) * group, 2, 4, n_out, 16, 16))
    return SimpleNamespace(full=full, bits=bits, o_l1=o_in_l1, r_l1=r_in_l1, **l1_weights, **l)

  def reset(self, prompt:list[int]):
    t_shp = (self.max_ctx + 1, 1, 16)
    arr = None if self.offline else np.array([[t]*16 for t in prompt + [0]*(self.max_ctx + 1 - len(prompt))], np.int32)
    for r in self.ranks:
      r.caches = {}
      if self.offline: r.s.tokens = Tensor.abstract(t_shp, dtype=i32, name=f"r{r.rank}.tokens")
      else: r.s.tokens = tt(arr, dtype=i32, shape=t_shp, device=r.dev)
      if len(r.layers) == self.n_layers:
        for i in r.layers:
          for p in range(self.passes if i in self.loop else 1): self.cache(i, p, r)
    self.caches = self.ranks[0].caches

  def cache(self, i:int, p:int, r:SimpleNamespace|None=None) -> SimpleNamespace:
    if r is None: r = self.ranks[0]
    if (i, p) not in r.caches:
      ctx = self.max_ctx if r.layers[i].full else min(self.max_ctx, self.cfg["sliding_window_size"] + 512)
      mk = (lambda shp, nm: Tensor.abstract(shp, dtype=f32, name=f"r{r.rank}.l{i}_p{p}.{nm}")) if self.offline else (lambda shp, nm: zeros(shp, f32, device=r.dev))
      o_l1 = r.layers[i].o_l1
      ar_shp = (16, 4, 9, 1, 16) if (o_l1 or self.tp == 2) else (144, 4, 1, 1, 16)
      mr_shp = (16, 4, 9, 1, 16) if self.tp == 2 else (72, 4, 2, 1, 16)
      r.caches[i, p] = SimpleNamespace(
        ctx=ctx,
        kv=Tensor.abstract((self.hkv, -(-ctx // 16), 2, 8, 16, 16), dtype=bf16, name=f"r{r.rank}.l{i}_p{p}.kv") if self.offline else zeros((self.hkv, -(-ctx // 16), 2, 8, 16, 16), bf16, device=r.dev),
        kv_ring=mk((2, self.hkv, 4, 1, 8, 16), "kv_ring"),
        attn_ring=mk(ar_shp, "attn_ring"),
        mlp_ring=mk(mr_shp, "mlp_ring"),
      )
    return r.caches[i, p]

  def control(self, graph:CommandGraph, r:SimpleNamespace, l:SimpleNamespace, who:str, query:Tensor, n:int, first:int, n_s:int):
    s = r.s
    msgs = s.messages.view(12, 4, NT, 1, 16, 16) if n == 3 else s.messages
    graph.launch(controller(n), s.streams, query, msgs, getattr(l, f"{who}_down"), getattr(l, f"{who}_fg"),
                 s.gated.view(3, 36, 4, 1, 16), first, n_s=n_s)

  def attention(self, graph:CommandGraph, i:int, row:int, pos:int|Param, p:int=0) -> int:
    ql = self.ql
    boundary = i % self.cfg["n_layers_per_attn_res_block"] == 0
    for r in self.ranks:
      s, l, c = r.s, r.layers[i], self.cache(i, p, r)
      n = ql.blocks[l.full]
      if p:
        self.control(graph, r, l, "akv", l.attn_query, 3, 4 * (i - self.loop.start), row + 1)
        graph.launch(qkv_project, s.gated, l.qkv_norms, l.qkv, s.qkv, n=n, n_s=3, x_map=ql.inputs if l.full else ql.inputs[:4])
      else:
        graph.launch(qkv_project, s.streams, l.qkv_norms, l.qkv, s.qkv, *([l.attn_query] if i else []), n=n, n_s=row + 1, x_map=ql.inputs if l.full else ql.inputs[:1])
      qkv = s.qkv.view(-1, 1, 8, 16)
      graph.launch(kv_append_kernel(self.hkv), qkv, c.kv_ring, l.kv_conv, c.kv, pos, full=l.full, k_t8=ql.k_t8, dyn_row=ql.dyn_row)
      graph.launch(kv_attend, qkv, l.q_scale, l.r_scale, l.rel, r.tau, c.kv, s.attn, s.attn_l1, pos,
                   global_attn=l.full, splits=self.attn_splits, r_row=ql.r_row, sink_row=ql.sink_row)
      if l.o_l1:
        graph.launch(attn_out_l1, s.attn_l1, l.o, c.attn_ring, l.attn_conv, s.streams.view(9, 16, 9, 1, 16), s.ar_l1, pos, row + boundary, boundary=boundary, tp=self.tp)
        if self.tp == 2:
          graph.launch(attn_ar_residual, s.ar_l1, c.attn_ring, l.attn_conv, s.streams.view(9, 16, 9, 1, 16), pos, row + boundary, boundary=boundary)
      elif self.tp == 2:
        graph.launch(attn_out_tp2, s.attn_l1, l.o, s.ar_l1)
        graph.launch(attn_ar_residual, s.ar_l1, c.attn_ring, l.attn_conv, s.streams.view(9, 16, 9, 1, 16), pos, row + boundary, boundary=boundary)
      else:
        graph.launch(attn_out, s.attn_l1, l.o, c.attn_ring, l.attn_conv, s.streams.view(9, 144, 1, 1, 16), pos, row + boundary, boundary=boundary)
    return row + boundary

  def mlp(self, graph:CommandGraph, i:int, row:int, pos:int|Param, p:int=0):
    for r in self.ranks:
      s, l, c = r.s, r.layers[i], self.cache(i, p, r)
      if p:
        self.control(graph, r, l, "mlp", l.mlp_query, 1, 4 * (i - self.loop.start) + 3, row + 1)
        graph.launch(route_topk8, s.gated, l.mlp_norm, l.router, l.bias, s.hn, s.router, s.ids, s.wts, s.hn_l1, s.ids_l1, s.wts_l1,
                     scale=self.cfg["route_scale"], in_l1=l.r_l1)
      else:
        graph.launch(route_topk8, s.streams, l.mlp_norm, l.router, l.bias, s.hn, s.router, s.ids, s.wts, s.hn_l1, s.ids_l1, s.wts_l1,
                     l.mlp_query, n_s=row + 1, scale=self.cfg["route_scale"], in_l1=l.r_l1)
      graph.launch(moe_up, s.hn_l1, l.w13, s.ids_l1, s.wts_l1, s.act_l1)
      graph.launch(moe_down, s.act_l1, l.w2, s.ids_l1, s.parts)
      if self.tp == 2:
        graph.launch(moe_add_tp2, s.parts.view(8, 16, 9, 1, 16), c.mlp_ring, l.mlp_conv, s.streams.view(9, 16, 9, 1, 16), pos, row)
      else:
        graph.launch(moe_add, s.parts.view(8, 72, 2, 1, 16), c.mlp_ring, l.mlp_conv, s.streams.view(9, 72, 2, 1, 16), pos, row)

  def stages(self):
    yield from ((0,i) for i in range(self.loop.stop))
    yield from ((p,i) for p in range(1,self.passes) for i in self.loop)
    yield from ((0,i) for i in range(self.loop.stop,self.n_layers))

  def body(self, graph:CommandGraph, pos:int|Param):
    row = 0
    for r in self.ranks: graph.launch(embed, r.embed, r.s.tokens, r.embed_norm, r.s.streams, pos)
    for p, i in self.stages():
      if i == self.loop.start:
        for r in self.ranks:
          graph.launch(copy_rows, r.s.streams, moves=((2, 5), (3, 6), (7, 0), (8, 1)) if p else ((0, 7), (1, 8)))
          if p: graph.launch(mix_messages, r.s.streams, r.message_queries, r.s.messages, row=5)
        row = 1
      row = self.attention(graph, i, row, pos, p)
      self.mlp(graph, i, row, pos, p)

  def head(self, graph:CommandGraph, pos:int|Param):
    for r in self.ranks:
      s = r.s
      graph.launch(unembed, s.streams, r.norm.view(1, NT, 1, 16, 16), r.output_query.view(1, NT, 1, 16, 16),
                   r.unembed, s.logits, s.best_v, s.best_i, n_s=5, cap=self.cfg["final_logit_softcapping"])
      graph.launch(next_token, s.best_v.view(CORES, 1, 4, 16), s.best_i.view(CORES, 1, 4, 16),
                   s.tokens.view(-1, 1, 1, 16), s.out, pos, r.vocab_offset, tp=self.tp)

  def generate(self, prompt:list[int], n:int) -> Iterator[int]:
    self.reset(prompt)
    if not prompt or len(prompt) + n - 1 > self.max_ctx: raise ValueError("invalid prompt or context length")
    graph = CommandGraph(self.cluster); self.body(graph, Param("pos", "i")); body = graph.compile()
    graph = CommandGraph(self.cluster); self.head(graph, Param("pos", "i")); head = graph.compile()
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
  streams, ql, errs, hits = g["streams"], model.ql, dict[str, list[float]](), 0
  n_tokens, t0 = min(n_tokens, streams.shape[1]), time.perf_counter()
  model.reset([])
  for i in range(n_tokens):
    pos, was = i, np.pad(streams[:, i], ((0, 9 - len(streams)), (0, 0)))
    msg_arr = np.pad(g["messages"][:, i], ((first := 4 * (layer - model.loop.start), 44 - first), (0, 0))) if p else None
    for r in model.ranks:
      r.s.streams = tt(was, shape=(9, NT, 1, 16, 16), device=r.dev)
      if p: r.s.messages = tt(msg_arr, shape=(48, NT, 1, 16, 16), device=r.dev)
    graph = CommandGraph(model.cluster)
    row = model.attention(graph, layer, len(streams) - 1, pos, p)
    graph.compile().run(wait=True)
    qkvs = [r.s.qkv.numpy().ravel() for r in model.ranks]
    res = model.ranks[0].s.streams.numpy().reshape(9, WIDTH)[row]
    if model.tp == 2:
      res1 = model.ranks[1].s.streams.numpy().reshape(9, WIDTH)[row]
      assert np.allclose(res, res1, atol=1e-4, rtol=1e-4), f"TP=2 rank mismatch after attention at tok {i}"
    graph = CommandGraph(model.cluster)
    model.mlp(graph, layer, row, pos, p)
    graph.compile().run(wait=True)
    out = model.ranks[0].s.streams.numpy().reshape(9, WIDTH)[row]
    if model.tp == 2:
      out1 = model.ranks[1].s.streams.numpy().reshape(9, WIDTH)[row]
      assert np.allclose(out, out1, atol=1e-4, rtol=1e-4), f"TP=2 rank mismatch after mlp at tok {i}"
    sink = np.concatenate([q[ql.sink_row*16:][:ql.hq] for q in qkvs])
    gate_raw = np.concatenate([q[ql.b_gate*32 : ql.b_gate*32 + ql.hq*128] for q in qkvs])
    attn_cat = np.concatenate([bf16_np(r.s.attn) for r in model.ranks])
    moe_sum = sum(r.s.parts.numpy().reshape(8, WIDTH).sum(0) for r in model.ranks)
    s0 = model.ranks[0].s
    got = dict(sink=sink, gate=1 / (1 + np.exp(-gate_raw)), attn=attn_cat, a=res - was[row], hn=bf16_np(s0.hn),
               logits=s0.router.numpy().ravel(), weights=s0.wts.numpy().ravel()[:8], moe=moe_sum, out=out)
    ids = s0.ids.numpy().ravel()[:8]
    hits += np.isin(ids, g["ids"][i]).sum()
    for k, v in got.items():
      want = g[k][i].astype(np.float64)
      if k != "weights" or np.array_equal(ids, g["ids"][i]): errs.setdefault(k, []).append(np.linalg.norm(v - want) / np.linalg.norm(want))
  print(f"\n=== Golden {layer}_{p} (tp={model.tp}): {n_tokens} tokens in {time.perf_counter() - t0:.2f}s, {hits}/{8*n_tokens} experts the same ===")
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
  ap.add_argument("--tp", type=int, default=1, choices=(1, 2), help="tensor parallelism (1 or 2 P150 cards)")
  ap.add_argument("--bfp8", action="store_true", help="quantize BF16 QKV and unembed weights to BFP8 on-device (~47%% less dense BW)")
  ap.add_argument("--prompt", default="The capital of France is")
  ap.add_argument("--tokens", type=int, help="to generate (default 24), or golden steps (default 31)")
  ap.add_argument("--max-ctx", type=int, default=1024)
  args = ap.parse_args()
  t0 = time.perf_counter()
  body_g, head_g, m_off = Inkling2Mini.trace_offline(max_ctx=args.max_ctx, tp=args.tp, bfp8_dense=args.bfp8)
  all_l = body_g.launches + head_g.launches
  uniq = {l.prog.pid: l for l in all_l if l.prog is not None}
  peak = max((l.prog.l1_end for l in uniq.values() if l.prog is not None), default=0)
  print(f"Offline compile OK (tp={args.tp}, bfp8={args.bfp8}) in {time.perf_counter() - t0:.2f}s: {len(all_l)} launches, {len(uniq)} unique kernels, "
        f"peak L1 {peak:#x} <= floor {m_off.l1_floor:#x}", flush=True)
  if args.check: return
  if args.golden:
    model = Inkling2Mini(max_ctx=128, layers=[0, 1, 5, 6], head=False, tp=args.tp, bfp8_dense=args.bfp8)
    for layer, p in ((0, 0), (1, 0), (5, 0), (6, 1)): check_golden(model, layer, p, args.tokens or 31)
    return print(f"\nALL GOLDEN LAYERS PASSED (tp={args.tp}, bfp8={args.bfp8})")

  enc, model = load_tokenizer(), Inkling2Mini(max_ctx=args.max_ctx, tp=args.tp, bfp8_dense=args.bfp8)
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
