"""Inkling 2 Mini, a looped MoE transformer, on Blackhole: its kernels in tinybh.dsl, the runner, a check against golden activations, a CLI.

Generate:  python3 examples/inkling.py --prompt "The capital of France is" --tokens 24
Check:     python3 examples/inkling.py --golden"""
from __future__ import annotations
import argparse, base64, functools, json, math, operator, time
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator
import numpy as np
import torch
from safetensors import safe_open
from tinybh import Tensor, TinyJit, UOp, Variable, dtypes, empty_like
from tinybh import (coord, core_id, core_x, core_y, dst, exp, fabs, gather, gemv, kernel, l1, l1_tensor, lane, loop, mcast, mcast_rows, mvmul,
                        recip, reduce_max, reduce_sum, rsqrt, scalar, select, send, share, sigmoid, tanh, tiles, when)

F32, BF16, I32, CORES = dtypes.float32, dtypes.bfloat16, dtypes.int32, 138
D, NT = 2304, 9  # the width of the model, and in tiles of 16 x 16
WEIGHTS = Path("/home/boop/tenstorrent/weights/inkling-2-mini")

# The output of the fused q/gate/r/k/v/sink(/dyn) projection, in blocks of 32 floats (a GEMV job), tiles of 8 rows and rows of 16:
#   blocks   0: q [24, 128]   96: gate [24, 128]   192: r [24, 16]   204: k [8, 128]   236: v [8, 128]   268: sink [24]
#   and in full attention layers 269, 270: the dynamic parts [8, 4] of the k and v convolutions
QKV_BLOCKS = (269, 271)  # by whether it's a full attention layer
QKV_K_T8, QKV_R_ROW, QKV_SINK_ROW, QKV_DYN_ROW = 51, 384, 536, 538
CTRL_K, ROUTE_K = 8, 8   # K-splits for controller down-proj and MoE router

# Row-balanced job schedules across Blackhole's 14x10 worker grid (rows y=0..7 have 14 cores, y=8..9 have 13; bottom rows have higher NoC0 DRAM BW)
ROW_144 = (14, 14, 14, 14, 14, 14, 14, 14, 13, 19)
ROW_269 = (14, 14, 14, 14, 24, 28, 32, 39, 44, 46)
ROW_271 = (14, 14, 14, 14, 24, 28, 32, 40, 44, 47)
ROW_288 = (28, 28, 28, 28, 28, 28, 28, 28, 32, 32)

def bcast_138(buf:UOp):
  """Hardware L1 multicast of `buf` from core (0, 0) to all 138 worker cores in 2 parallel rectangles."""
  cx, cy = core_x(), core_y()
  buf[:] = send(buf, (cx.eq(0) & cy.eq(0)).where(coord(0, 8), 0), (cx.eq(0) & cy.eq(8)).where(coord(0, 0), 0))
  with when(cy < 8): buf[:] = share(buf, mcast(0, 0, 14, 8, 0, 0, 1))
  with when(cy >= 8): buf[:] = share(buf, mcast(0, 8, 13, 2, 0, 8, 1))

def row_jobs(per_row:tuple[int, ...]) -> tuple[UOp, UOp]:
  """Assign per_row[y] contiguous jobs to row y, split evenly across that row's cores. Returns (base_job, count)."""
  cx, cy, cols = core_x(), core_y(), (14,)*8 + (13, 13)
  starts = [0]
  for n in per_row[:-1]: starts.append(starts[-1] + n)
  by_row = lambda vals: select(cy, tuple(enumerate(vals)))
  qv = by_row(tuple(n // w for n, w in zip(per_row, cols)))
  rv = by_row(tuple(n % w for n, w in zip(per_row, cols)))
  sv = by_row(tuple(starts))
  return sv + cx * qv + cx.minimum(rv), (cx < rv).where(qv + 1, qv)

# =============================================================================
# Kernels
# =============================================================================

# ***** model-specific building blocks *****

def mix(out:UOp, rows:UOp, query:UOp):
  """out = softmax(s @ query / sqrt(D)) @ s, of s = rows / rms."""
  n, ln, q = rows.shape[0], lane(), dst(query)
  scores, inv, r, d = (dst(1, rows=1) for _ in range(4))
  scores[:] = -1e30
  inv[:] = 0.0
  for i in loop(n):
    x = dst(rows[i])
    r[:] = reduce_sum(x * x, rows=1)
    r[:] = rsqrt(r * (1/D) + 1e-6)
    d[:] = reduce_sum(x * q, rows=1)
    scores[:] = ln.eq(i).where(d * r * (1/math.sqrt(D)), scores)
    inv[:] = ln.eq(i).where(r, inv)
  r[:] = reduce_max(scores)
  scores[:] = (ln < n).where(exp(scores - r), 0.0)
  r[:] = reduce_sum(scores)
  scores *= recip(r) * inv
  w = l1(scores)
  out[:] = 0.0
  for i in loop(n): out += dst(rows[i]) * scalar(w, i)

def norm(x:UOp, gamma:UOp|None=None):
  """x = x / rms * gamma"""
  r = dst(reduce_sum(x * x, rows=1))
  r[:] = rsqrt(r * (1/D) + 1e-6)
  x[:] = x * r if gamma is None else x * r * dst(gamma)

def bf16_rows(x:UOp) -> UOp: return l1(x, dtype=BF16).reshape(16*NT, 1, 16)

def prepared(src:UOp, gamma:UOp, query:UOp|None, n_s:int, row:UOp|int=0, rows:int=1) -> UOp:
  """A projection's input: the mix of src[:n_s] by query[row], or without a query src[row], normed with gamma[row]."""
  s, g, x = l1(mcast_rows(tiles(src, -1, NT, 1)[:n_s])), l1(mcast_rows(tiles(gamma, -1, NT, 1)[:rows])), dst(NT, 1)
  if query is None: x[:] = s[row]
  else: mix(x, s, l1(mcast_rows(tiles(query, -1, NT, 1)[:rows]))[row])
  norm(x, g[row])
  return bf16_rows(x)

def experts(w:UOp, *n:int, bits:int) -> UOp: return tiles(w, 128, *n, rows=64, dtype=dtypes.bfp8 if bits == 8 else dtypes.bfp4)

def clip(v:UOp, limit:float, *scale:UOp):
  """v *= min(1, limit / |v|) * scale"""
  s = dst(reduce_sum(v * v))
  v[:] = functools.reduce(operator.mul, scale, v * (rsqrt(s + 1e-12) * limit).minimum(1.0))

def past(ring:UOp, pos:UOp, i:UOp) -> list[UOp]: return [l1(ring[(pos + 4 - k) & 3, i]) for k in (1, 2, 3)]

def sconv(x:UOp, old:list[UOp], w:list[UOp], scale:float, dyn:list[UOp]|None=None):
  """x = (x + x*w0 + old * w1..3) * scale, with dyn added to w."""
  tap = lambda k: dst(w[k]) if dyn is None else dst(w[k]) + dyn[k]
  x *= tap(0) + 1.0
  for k in (1, 2, 3):
    y = x + dst(old[k - 1]) * tap(k)
    x[:] = y * scale if k == 3 else y

# ***** the stream rows, which the layers read and add to *****

@kernel(cores=1)
def embed(table, tokens, gamma, streams, pos):
  """streams[0] = table[tokens[pos]], RMS normed"""
  tok = scalar(l1(tiles(tokens, -1, rows=1)[pos]), 0)
  v = dst(tiles(table, -1, NT, 1, dtype=BF16)[tok], dtype=F32)
  norm(v, tiles(gamma, NT, 1))
  tiles(streams, -1, NT, 1)[0] = v

@kernel(cores=NT)
def copy_rows(streams, *, moves):
  """9 cores: streams[b] = streams[a] for (a, b) in moves"""
  t, s = core_id(), tiles(streams, -1, NT, 1)
  for a, b in moves: s[b, t] = l1(s[a, t])

@kernel(cores=lambda *, n, **_: n)
def mix_messages(streams, queries, out, *, row, n):
  """n cores: out[n, D], each the mix of streams[row:row+2] by its query"""
  c, x = core_id(), dst(NT, 1)
  mix(x, l1(mcast_rows(tiles(streams, -1, NT, 1)[row:row+2])), l1(tiles(queries, -1, NT, 1)[c]))
  tiles(out, -1, NT, 1)[c] = x

# ***** the loop's controllers: fused mix + down-proj + 1-hop gather + L1 mcast + forget/gain gate *****

@kernel(cores=lambda *, n, w, **_: n * w * 10)
def control_fused(streams, queries, messages, W_down, W_fg, out, first, *, n, w, n_s):
  """n rectangles of w x 9 cores (120 for akv: 3x4x9, 40 for mlp: 1x4x9): DRAM weights overlapped with mix + 1-hop gather + L1 mcast."""
  cx, cy = core_x(), core_y()
  group, half = w * 9, (w // 2) * 9
  k_down, n_out = 144 // half, 144 // group
  j, lx = cx // w, cx % w
  local, lead_x = lx * 9 + cy, j * w
  idx = j * group + local
  active, is_lead, is_mix = cy < 9, lx.eq(0) & cy.eq(0), lx < (w // 2)
  lead_coord = coord(lead_x, 0)
  ls = l1(mcast_rows(tiles(streams, -1, NT, 1)[:n_s]))
  lq = l1(mcast_rows(tiles(queries, -1, NT, 1)[:queries.shape[0] // D]))
  lm = l1(mcast_rows(tiles(messages, 12, 4, NT, 1)[first // 4, :3])) if n == 3 else l1(mcast_rows(tiles(messages, -1, NT, 1)[first]))
  # Prefetch W_down and W_fg from DRAM in parallel with mix()/norm()/gather!
  w_down = l1(k_down, 4, dtype=BF16)
  w_fg = l1(2, 4, n_out, dtype=BF16)
  with when(active):
    w_down[:] = tiles(W_down, n * group, k_down, 4, dtype=BF16)[idx]
    w_fg[:] = tiles(W_fg, n * group, 2, 4, n_out, dtype=BF16)[idx]
  row = l1(NT, 1, dtype=F32)
  part = l1(4, rows=1, dtype=F32)
  other_sl = l1(n_out, rows=1, dtype=F32)
  with when(active):
    with when(is_mix):
      x = dst(NT, 1)
      mix(x, ls, lq[j % (queries.shape[0] // D)])
      row[:] = x
    with when(~is_mix): row[:] = dst(lm[j] if n == 3 else lm)
  with when(active):
    # Swap output slice between mixed half and message half immediately (overlaps with norm + W_down!)
    partner_x = is_mix.where(lx + w // 2, lx - w // 2)
    partner_local = partner_x * 9 + cy
    peer_s = coord(lead_x + partner_x, cy)
    row_sl = row.reshape(group, n_out, 1, 16)
    other_sl[:] = send(row_sl[partner_local], peer_s, peer_s)
    x = dst(row)
    norm(x)
    xb = bf16_rows(x).reshape(half, k_down, 1, 16)[local % half]
    d = dst(4, rows=1)
    d[:] = 0
    for k in loop(k_down): d += mvmul(w_down[k], xb[k])
    part[:] = d
  # 1-hop gather to rectangle leader + sum + 1-hop hardware L1 multicast back to all w x 9 cores
  parts = l1(group, 4, rows=1, dtype=F32)
  parts[active.where(local, 0)] = gather(part, active.where(lead_coord, 0), is_lead.where(group, 0))
  down_bf = l1(4, rows=1, dtype=BF16)
  with when(is_lead):
    acc = dst(4, rows=1)
    acc[:] = 0.0
    p4t = parts.reshape(group // 4, 4, 4, 1, 16)
    for i in loop(group // 4):
      acc += dst(p4t[i, 0]) + dst(p4t[i, 1]) + dst(p4t[i, 2]) + dst(p4t[i, 3])
    down_bf[:] = acc
  with when(active):
    down_bf[:] = share(down_bf, mcast(lead_x, 0, w, 9, lead_x, 0, 1))
    row_sl = row.reshape(group, n_out, 1, 16)
    f, g = dst(n_out, rows=1), dst(n_out, rows=1)
    for fi, acc in enumerate((f, g)):
      acc[:] = 0
      for k in loop(4): acc += mvmul(w_fg[fi, k], down_bf[k])
      acc[:] = tanh(acc)
    own_d, oth_d = dst(row_sl[local]), dst(other_sl)
    mix_d = dst(is_mix.where(own_d, oth_d))
    msg_d = dst(is_mix.where(oth_d, own_d))
    f[:] = (1.0 - f) * mix_d + g * msg_d
    tiles(out, -1, group, n_out, rows=1)[j, local] = f

# ***** attention *****

def prepared_all(src:UOp, gamma:UOp, query:UOp|None, n_s:int, rows:int) -> UOp:
  """Prepare all `rows` projection inputs into L1 [rows, 144, 1, 16] bf16."""
  s, g = l1(mcast_rows(tiles(src, -1, NT, 1)[:n_s])), l1(mcast_rows(tiles(gamma, -1, NT, 1)[:rows]))
  q = None if query is None else l1(mcast_rows(tiles(query, -1, NT, 1)[:rows]))
  out = l1(rows, NT, 1, dtype=BF16)
  for r in range(rows):
    x = dst(NT, 1)
    if q is None: x[:] = s[r]
    else: mix(x, s, q[r])
    norm(x, g[r])
    out[r] = x
  return out.reshape(rows, 16*NT, 1, 16)

@kernel(cores=CORES)
def qkv_project(src, gamma, W, y, query=None, *, n, x_map, n_s):
  """138 cores, row-balanced over n blocks of 32 rows: y = W @ prepared x, see QKV_BLOCKS."""
  rows = len({r for _, r in x_map})
  xs = prepared_all(src, gamma, query, n_s, rows)
  base, cnt = row_jobs(ROW_271 if n == 271 else ROW_269)
  Wt, yt = tiles(W, n, 36, 4, 2, dtype=BF16), tiles(y, -1, 2, rows=1)
  for step in loop(cnt):
    job, d = base + step, dst(2, rows=1)
    gemv(d, Wt[job], xs[select(job, x_map)] if rows > 1 else xs[0], depth=8 if (rows == 1 or n_s <= 3) else (7 if n_s == 4 else 5))
    yt[job] = d

@kernel(cores=CORES)
def kv_attend(qkv, kv_ring, kv_w, q_scale, r_scale, rel, tau, cache, y, attn_l1, pos, *, ctx, full, heads=24, extent=1024):
  """138 cores (24 active for Q heads, all 138 receive attn_l1 via L1 multicast): fused kv_cache + online softmax attention."""
  c = core_id()
  active = c < heads
  h = active.where(c, 0)
  kv, g = h // 3, h % 3
  head_out = l1(1, rows=8, dtype=BF16)
  with when(active):
    R, W = tiles(kv_ring, 2, 8, 4, 1, rows=8), tiles(kv_w, 2, 8, 4, 1, rows=8)
    C = tiles(cache, 8, ctx, 2, 1, rows=8)
    xk, xv = l1(tiles(qkv, -1, 1, rows=8)[QKV_K_T8 + kv]), l1(tiles(qkv, -1, 1, rows=8)[QKV_K_T8 + 8 + kv])
    rk, rv = l1(R[0, kv]), l1(R[1, kv])
    wk, wv = l1(W[0, kv]), l1(W[1, kv])
    dyn_k = dyn_v = None
    if full:
      ldk = l1(tiles(qkv, -1, 1, rows=1)[QKV_DYN_ROW + kv // 4])
      ldv = l1(tiles(qkv, -1, 1, rows=1)[QKV_DYN_ROW + 2 + kv // 4])
      dyn_k = [scalar(ldk, kv % 4 * 4 + i) for i in range(4)]
      dyn_v = [scalar(ldv, kv % 4 * 4 + i) for i in range(4)]
    with when(g.eq(0)): R[0, kv, pos & 3] = xk
    with when(g.eq(1)): R[1, kv, pos & 3] = xv
    scale_kv = 1/3 if full else 1/math.sqrt(5)
    k_cur = dst(xk)
    sconv(k_cur, [rk[(pos + 4 - k) & 3] for k in (1, 2, 3)], [wk[k] for k in range(4)], scale_kv, dyn_k)
    clip(k_cur, math.sqrt(512))
    slot = pos if full else pos & (ctx - 1)
    with when(g.eq(0)): C[kv, slot, 0] = k_cur
    v_cur = dst(xv)
    sconv(v_cur, [rv[(pos + 4 - k) & 3] for k in (1, 2, 3)], [wv[k] for k in range(4)], scale_kv, dyn_v)
    vs = dst(reduce_sum(v_cur * v_cur, rows=1))
    v_cur *= rsqrt(vs * (1/128) + 1e-6)
    with when(g.eq(1)): C[kv, slot, 1] = v_cur

    t = [scalar(l1(tiles(tau, -1, rows=1)[pos // 16]), pos % 16)] if full else []
    row, last = tiles(qkv, -1, 1, rows=1), pos if full else pos.minimum(extent - 1)
    P, ls, lr = tiles(rel, 16, 4, dtype=BF16), l1(row[QKV_SINK_ROW + h // 16]), l1(16, 4, dtype=F32, rows=1)
    r = dst(row[QKV_R_ROW + h])
    r *= dst(tiles(r_scale, heads, 1, rows=1)[h])
    clip(r, 8.0, *t)
    rb = l1(r, dtype=BF16)
    for i in loop((last // 64 + 1).minimum(16)):
      d = dst(4, rows=1)
      d[:] = 0
      d += mvmul(l1(P[i], depth=2), rb[0])
      lr[i] = d

    q = dst(tiles(qkv, -1, 1, rows=8)[h])
    q *= dst(tiles(q_scale, heads, 1, rows=8)[h])
    clip(q, math.sqrt(512), *t)

    m, l, o = dst(1, rows=1), dst(1, rows=1), dst(1, rows=8)
    m[:] = scalar(ls, h % 16)
    l[:] = 1.0
    s0 = dst(reduce_sum(q * k_cur, rows=1))
    s0[:] = s0 * (128**-0.5) + scalar(lr, 0)
    e0 = dst(exp(-fabs(s0 - m)))
    a0, b0 = dst((s0 > m).where(e0, 1.0)), dst((s0 > m).where(1.0, e0))
    o[:] = v_cur * b0
    l[:] = l * a0 + b0
    m[:] = m.maximum(s0)
    for i in loop(last):
      back = last - i
      at, near = i if full else (pos + ctx - back) % ctx, (back < extent).where(back, 0)
      kv_t = l1(C[kv, at], depth=4)
      s = dst(reduce_sum(q * dst(kv_t[0]), rows=1))
      s[:] = s * (128**-0.5) + (back < extent).where(scalar(lr, near), 0.0)
      e = dst(exp(-fabs(s - m)))
      a, b = dst((s > m).where(e, 1.0)), dst((s > m).where(1.0, e))
      o[:] = o * a + dst(kv_t[1]) * b
      l[:] = l * a + b
      m[:] = m.maximum(s)
    gate = dst(tiles(qkv, -1, 1, rows=8)[heads + h])
    o[:] = o * recip(l) * sigmoid(gate)
    head_out[:] = o
    tiles(y, heads, 1, rows=8, dtype=BF16)[h] = head_out
  # Gather 24 heads (6 KiB) to (0,0) and hardware-multicast into persistent attn_l1 on all 138 cores
  attn_l1.reshape(heads, 1, 8, 16)[h] = gather(head_out, active.where(coord(0, 0), 0), c.eq(0).where(heads, 0))
  bcast_138(attn_l1)

@kernel(cores=128)
def load_attn_out_l1(W_dram, W_l1):
  """Copy sharded attn_out weight [16, 8, 3, 24, 3, 16, 16] bf16 from DRAM into persistent L1 (108 KiB/core/layer)."""
  c = core_id()
  W_l1[:] = tiles(W_dram, 16, 8, 3, 24, 3, dtype=BF16)[c % 16, c // 16]

@kernel(cores=128)
def attn_out_l1(attn_l1, W_l1, ring, w, streams, pos, row, *, boundary):
  """128 cores (16 N-groups of 9 tiles x 8 K-splits of 24 tiles): L1-resident attn & W_l1 GEMV + 1-hop gather + sconv + residual."""
  c = core_id()
  out_g, kp = c % 16, c // 16
  R, st = tiles(ring, 16, 4, 9, rows=1), tiles(streams, -1, 16, 9, rows=1)[row]
  wt = tiles(w, 16, 4, 9, rows=1)
  xk = attn_l1.reshape(8, 24, 1, 16)[kp]
  part = l1(3, 3, rows=1, dtype=F32)
  ds = [dst(3, rows=1) for _ in range(3)]
  for b3 in range(3):
    ds[b3][:] = 0
    for k in loop(24): ds[b3] += mvmul(W_l1[b3, k], xk[k])
    part[b3] = ds[b3]
  parts = l1(8, 9, rows=1, dtype=F32)
  parts[kp] = gather(part.reshape(9, 1, 16), coord(out_g // 10, out_g % 10), kp.eq(0).where(8, 0))
  with when(kp.eq(0)):
    old, lw = l1(R[out_g]), l1(wt[out_g])
    if not boundary: res = l1(st[out_g])
    acc = dst(parts[0])
    for k in loop(7): acc += dst(parts[k + 1])
    R[out_g, pos & 3] = acc
    sconv(acc, [old[(pos + 4 - k) & 3] for k in (1, 2, 3)], [lw[k] for k in range(4)], 1/math.sqrt(5))
    if not boundary: acc += dst(res)
    st[out_g] = acc

@kernel(cores=CORES)
def attn_out(attn_l1, W, ring, w, streams, pos, row, *, boundary):
  """138 cores, row-balanced over 144 16-row blocks: a = sconv(W @ attn_l1). streams[row] += a, or at boundary starts the new row"""
  R, st = tiles(ring, 144, 4, 1, rows=1), tiles(streams, -1, 144, 1, rows=1)[row]
  Wt, wt = tiles(W, 144, 24, 8, 1, dtype=BF16), tiles(w, 144, 4, 1, rows=1)
  base, cnt = row_jobs(ROW_144)
  for step in loop(cnt):
    job = base + step
    old, lw = l1(R[job]), l1(wt[job])
    if not boundary: res = l1(st[job])
    d = dst(1, rows=1)
    gemv(d, Wt[job], attn_l1, depth=6)
    R[job, pos & 3] = d
    sconv(d, [old[(pos + 4 - k) & 3] for k in (1, 2, 3)], [lw[k] for k in range(4)], 1/math.sqrt(5))
    if not boundary: d += dst(res)
    st[job] = d

# ***** MoE: router top-8, BFP4/8 gate+up+SiTU, row-balanced BFP4/8 down, sum + sconv + residual *****

@kernel(cores=128)
def load_router_l1(W_dram, W_l1):
  """Copy sharded router weights [8, 16, 9, 1, 16, 16] bf16 from DRAM into persistent per-core L1 (4.5 KiB/core/layer)."""
  c = core_id()
  W_l1[:] = tiles(W_dram, 8, 16, 9, 1, dtype=BF16)[c % 8, c // 8]

@kernel(cores=CORES)
def route_topk8(src, gamma, W, bias_l1, hn, logits, ids, wts, hn_l1, ids_l1, wts_l1, query=None, *, n_s=1, scale=8.0, in_l1=True):
  """138 cores (128 compute router GEMV + 1-hop gather + top-8 on core 0; all 138 receive hn_l1/ids_l1/wts_l1 in L1)."""
  c = core_id()
  active = c < 128
  c128 = active.where(c, 0)
  kp, out_i = c128 // 8, c128 % 8
  s = l1(mcast_rows(tiles(src, -1, NT, 1)[:n_s]))
  g = l1(mcast_rows(tiles(gamma, -1, NT, 1)[:1]))
  q = None if query is None else l1(mcast_rows(tiles(query, -1, NT, 1)[:1]))
  x = dst(NT, 1)
  if q is None: x[:] = s[0]
  else: mix(x, s, q[0])
  norm(x, g[0])
  hn_l1.reshape(NT, 1, 16, 16)[:] = x
  with when(c.eq(0)): tiles(hn, 16*NT, rows=1, dtype=BF16)[:] = hn_l1
  part = l1(1, rows=1, dtype=F32)
  with when(active):
    wt = W if in_l1 else l1(tiles(W, 8, 16, 9, 1, dtype=BF16)[out_i, kp])
    d = dst(1, rows=1)
    d[:] = 0
    xk = hn_l1.reshape(16, 9, 1, 16)[kp]
    for k in loop(9): d += mvmul(wt[k], xk[k])
    part[:] = d
  # 1-hop gather of all 128 partial blocks (8 KiB total) directly into core 0's L1
  lg = l1(16, 8, 1, rows=1, dtype=F32)
  lg[kp, out_i] = gather(part, active.where(coord(0, 0), 0), c.eq(0).where(128, 0))
  with when(c.eq(0)):
    lgt = lg.reshape(16, 1, 8, 16)
    acc = dst(dst(lgt[0]) + dst(lgt[1]) + dst(lgt[2]) + dst(lgt[3]))
    for p4 in (4, 8, 12): acc += dst(lgt[p4]) + dst(lgt[p4+1]) + dst(lgt[p4+2]) + dst(lgt[p4+3])
    tiles(logits, 1, rows=8)[0] = acc
    sc = dst(sigmoid(acc))
    key = dst(sc + dst(bias_l1))
    lsc = l1(sc)
    ln = lane().cast(F32)
    di, best, tmp = dst(1, rows=1, dtype=I32), dst(1, rows=1), dst(1, rows=8)
    di[:] = 0
    for k in loop(8):
      best[:] = reduce_max(key, rows=1)
      tmp[:] = (key < best).where(-999.0, -ln)
      best[:] = reduce_max(tmp, rows=1)
      di[:] = lane().eq(k).where((-best).cast(I32), di)
      key[:] = ln.eq(-best).where(-1e30, key)
    li = l1(di)
    ids_l1[:] = di
    dw = dst(1, rows=1)
    dw[:] = 0.0
    for k in loop(8): dw[:] = lane().eq(k).where(scalar(lsc, scalar(li, k)), dw)
    s_dw = dst(reduce_sum(dw, rows=1))
    dw *= recip(s_dw + 1e-20) * scale
    wts_l1[:] = dw
    tiles(ids, 1, rows=1)[0] = li
    tiles(wts, 1, rows=1)[0] = wts_l1
  # Broadcast ids_l1 and wts_l1 to all 138 cores (hn_l1 is already computed on all 138 cores)
  bcast_138(ids_l1)
  bcast_138(wts_l1)

@kernel(cores=CORES)
def moe_up(hn_l1, W, ids_l1, wts_l1, act_l1, *, bits, gate_cap=4.0, up_cap=25.0):
  """act_l1[8, 1152] bf16 = w * cap(gate) * sigmoid(gate) * cap(up), 144 jobs across 138 cores; inputs & outputs in L1!"""
  c, W = core_id(), experts(W, 2, 18, 12, 12, bits=bits)
  base, cnt = row_jobs(ROW_144)
  out_buf = l1(2, 4, rows=1, dtype=BF16)
  for step in loop(cnt):
    job = base + step
    e, nb = job // 18, job % 18
    g, u = dst(4, rows=1), dst(4, rows=1)
    for half, d in enumerate((g, u)): gemv(d, W[scalar(ids_l1, e), half, nb], hn_l1, depth=4, phases=3)
    u[:] = tanh(u * (1/up_cap)) * scalar(wts_l1, e)
    s = dst(sigmoid(g))
    g[:] = tanh(g * (1/gate_cap))
    g[:] = g * u * s * (gate_cap * up_cap)
    out_buf[step] = g
  act_flat = act_l1.reshape(144, 4, 1, 16)
  act_flat[base] = gather(out_buf[0], coord(0, 0), c.eq(0).where(CORES, 0))
  has2 = cnt.eq(2)
  act_flat[has2.where(base + 1, 0)] = gather(out_buf[1], has2.where(coord(0, 0), 0), c.eq(0).where(6, 0))
  bcast_138(act_l1)

@kernel(cores=CORES, out=lambda x, *_, **kw: empty_like(x, shape=(8,36,4,1,16), dtype=F32))
def moe_down(act_l1, W, ids_l1, y, *, bits):
  """parts[8, D] = W2[e] @ act_l1[e], 288 (expert, block) jobs across 138 cores; act_l1 and ids_l1 already in L1!"""
  W = experts(W, 36, 6, 12, bits=bits)
  base, cnt = row_jobs(ROW_288)
  for step in loop(cnt):
    job = base + step
    e, nb = job // 36, job % 36
    d = dst(4, rows=1)
    gemv(d, W[scalar(ids_l1, e), nb], act_l1[e], depth=3, phases=3)
    tiles(y, 8, 36, 4, rows=1)[e, nb] = d

@kernel(cores=72)
def moe_add(parts, ring, w, streams, pos, row):
  """72 cores: streams[row] += sconv(sum of parts[8, D])"""
  c = core_id()
  R, s, P = tiles(ring, 72, 4, 2, rows=1), tiles(streams, -1, 72, 2, rows=1)[row, c], tiles(parts, 8, 72, 2, rows=1)
  p, old, lw, res = l1(P[:, c]), l1(R[c]), l1(tiles(w, 72, 4, 2, rows=1)[c]), l1(s)
  x = dst(dst(p[0]) + dst(p[1]) + dst(p[2]) + dst(p[3]))
  x += dst(p[4]) + dst(p[5]) + dst(p[6]) + dst(p[7])
  R[c, pos & 3] = x
  sconv(x, [old[(pos + 4 - k) & 3] for k in (1, 2, 3)], [lw[k] for k in range(4)], 1/math.sqrt(5))
  x += dst(res)
  s[:] = x

# ***** the next token *****

@kernel(cores=CORES)
def unembed(src, gamma, query, W, logits, best, *, n_s, cap, blocks=3126):
  """logits = cap * tanh(W @ prepared x / cap). Fastest rows (y=9..3) take the extra 90 blocks so all rows finish together."""
  c, cx, cy, (base, more) = core_id(), core_x(), core_y(), divmod(blocks, CORES)
  fast_id = (cy >= 8).where((9 - cy) * 13 + cx, 26 + (7 - cy) * 14 + cx)
  x = prepared(src, gamma, query, n_s)
  top, at = dst(4, rows=1), dst(4, rows=1, dtype=I32)
  top[:] = -1e30
  at[:] = 0
  for step in loop((fast_id < more).where(base + 1, base)):
    job, d = fast_id + step * CORES, dst(4, rows=1)
    gemv(d, tiles(W, blocks, 18, 8, 4, dtype=BF16)[job], x)
    d[:] = tanh(d * (1/cap)) * cap
    at[:] = (top < d).where(job, at)
    top[:] = top.maximum(d)
    tiles(logits, blocks, 4, rows=1)[job] = l1(d, depth=2)
  for i, (v, dt) in enumerate(((top, F32), (at, I32))): tiles(best, CORES, 2, 4, rows=1, dtype=dt)[c, i] = v

@kernel(cores=1)
def next_token(best, tokens, out, pos):
  """tokens[pos+1] and out = an argmax of the logits"""
  tops, ats = (l1(tiles(best, CORES, 2, 1, rows=4, dtype=dt)[:, i]) for i, dt in enumerate((F32, I32)))
  top, at = dst(1, rows=4), dst(1, rows=4, dtype=I32)
  top[:] = -1e30
  at[:] = 0
  for c in loop(CORES):
    v = dst(tops[c])
    at[:] = (top < v).where(dst(ats[c]), at)
    top[:] = top.maximum(v)
  mx = dst(reduce_max(top))
  v = dst((top < mx).where(-1e30, -((at << 6) + lane()).cast(F32)))
  v[:] = reduce_max(v)
  at[:] = (-v).cast(I32)
  tok = l1(at).reshape(4, 1, 16)[:1]
  tiles(tokens, -1, 1, rows=1)[pos + 1] = tok
  tiles(out, 1, 1, rows=1)[0] = tok

# =============================================================================
# The runner
# =============================================================================

def tt(a:np.ndarray|torch.Tensor) -> Tensor:
  if isinstance(a, torch.Tensor): a = (a.view(torch.uint16) if a.dtype is torch.bfloat16 else a).numpy()
  return Tensor(np.ascontiguousarray(a, np.float32 if a.dtype.kind == "f" else a.dtype).ravel(), device="TT").realize()
def zeros(n:int, dtype=np.float32) -> Tensor: return tt(np.zeros(n, dtype))
def bf16_np(t:Tensor) -> np.ndarray: return (t.numpy().astype(np.uint32) << 16).view(np.float32)
def faces(w:torch.Tensor, n:int=4) -> np.ndarray:
  """[N, K] -> bf16 [N / (16*n) rounded up, K/16, n, 16 (k), 16 (n)], what a gemv of n faces reads"""
  a = w.to(torch.bfloat16).view(torch.uint16).numpy()
  a = np.pad(a, ((0, -a.shape[0] % (16*n)), (0, 0)))
  return a.reshape(-1, n, 16, a.shape[1] // 16, 16).transpose(0, 3, 1, 4, 2)

class Inkling2Mini:
  def __init__(self, max_ctx:int=2048, layers:list[int]|None=None, head:bool=True):
    t0, self.cfg = time.perf_counter(), json.loads((WEIGHTS / "nvfp4/config.json").read_text())["text_config"]
    cfg, lc = self.cfg, self.cfg["loop_config"]
    self.loop, self.passes, self.n_layers, self.max_ctx = range(lc["core_start"], lc["core_end"]), lc["num_passes"], cfg["num_hidden_layers"], max_ctx
    self.f, self.pos = safe_open(str(WEIGHTS / "tt.safetensors"), framework="pt"), Variable("pos", 0, max_ctx - 1)
    self.embed_norm, self.norm, self.output_query = (tt(self.get(n)) for n in ("embed_norm.weight", "norm.weight", "attn_res.output_query"))
    q, kv = (self.get(f"middle_cycle_cross_pass_{n}").reshape(-1, 2, D) for n in ("queries", "kv_queries"))
    self.message_queries = tt(torch.cat([q[:, :1], kv, q[:, 1:]], 1))  # [12 layers, 4 for x, k, v and the MLP, D]
    if head:
      self.embed = tt(self.f.get_tensor("model.llm.embed.weight"))
      self.unembed = tt(faces(self.f.get_tensor("model.llm.unembed.weight")[:cfg["unpadded_vocab_size"]]))
    self.layers = {i: self.load_layer(i) for i in (range(self.n_layers) if layers is None else layers)}
    # what the kernels leave to each other. streams: rows 0 to 4 are the blocks' so far, the last of them what the layers add to, 5 and 6 the
    # last two of the pass before, 7 and 8 the loop's first two
    f32 = dict(streams=9*D, messages=48*D, mixed=3*D, gated=3*D, down=3*CTRL_K*64, qkv=(QKV_BLOCKS[1]+1)*32, router=128, wts=16,
               logits=200064, best=CORES*128)
    self.s = SimpleNamespace(**{k: zeros(n) for k, n in f32.items()}, **{k: zeros(n, np.uint16) for k, n in dict(attn=3072, hn=D).items()},
                             ids=zeros(16, np.int32), out=zeros(16, np.int32),
                             attn_l1=l1_tensor(192, 1, 16, dtype=BF16), hn_l1=l1_tensor(144, 1, 16, dtype=BF16),
                             ids_l1=l1_tensor(1, 1, 16, dtype=I32), wts_l1=l1_tensor(1, 1, 16, dtype=F32),
                             act_l1=l1_tensor(8, 72, 1, 16, dtype=BF16))
    scale = np.maximum(np.arange(1, -(-max_ctx // 16)*16 + 1) / cfg["log_scaling_n_floor"], 1)
    self.tau = tt(1 + cfg["log_scaling_alpha"] * np.log(scale))
    self.reset([])
    print(f"Loaded {len(self.layers)} layers in {time.perf_counter() - t0:.2f}s", flush=True)

  def get(self, name:str) -> torch.Tensor: return self.f.get_tensor("model.llm." + name).float()
  def load_layer(self, i:int) -> SimpleNamespace:
    def get(name:str) -> torch.Tensor: return self.f.get_tensor(f"model.llm.layers.{i}.{name}")
    def f32(name:str) -> torch.Tensor: return get(name).float()
    def taps(name:str) -> torch.Tensor: return f32(name + ".weight")[:, 0].flip(-1).T  # of a depthwise convolution, newest first
    full = i not in self.cfg["local_layer_ids"]
    proj = [faces(get(f"attn.{n}.weight"), 2) for n in ("wq_du", "gate_attn", "wr_du", "wk_dv", "wv_dv", "attn_sink_proj")]
    if full: proj += [faces(get(f"attn.{n}_sconv.weight_proj"), 2) for n in "kv"]
    w13, w2 = (get(f"mlp.experts.{n}_weight") for n in ("w13", "w2"))
    o_in_l1 = i in range(self.loop.start, self.loop.stop - 1)  # 11 looped layers (3x reused) = 1188 KiB/core
    r_in_l1 = i in self.loop                                   # 12 looped layers (3x reused) = 54 KiB/core
    l1_weights = dict(bias=l1_tensor(1, 8, 16, dtype=F32).fill_l1(f32("mlp.gate.bias").numpy().reshape(1, 8, 16)))
    if r_in_l1:
      router_l1 = l1_tensor(9, 1, 16, 16, dtype=BF16)
      load_router_l1(tt(faces(get("mlp.gate.weight"), 1)), router_l1)
      router_l1.realize()
      l1_weights["router"] = router_l1
    if o_in_l1:
      o_w = faces(get("attn.wo_ud.weight"), 3).reshape(16, 3, 8, 24, 3, 16, 16).transpose(0, 2, 1, 3, 4, 5, 6)
      o_l1 = l1_tensor(3, 24, 3, 16, 16, dtype=BF16)
      load_attn_out_l1(tt(o_w), o_l1)
      o_l1.realize()
      l1_weights["o"] = o_l1
    l = dict(qkv=np.concatenate(proj), q_scale=f32("attn.q_l2_clip.scale"), r_scale=f32("attn.rel_l2_clip.scale"),
             rel=faces(get("attn.rel_logits_proj.proj").T).swapaxes(0, 1),
             attn_conv=taps("attn_sconv").reshape(4, 16, 9, 16).transpose(0, 1) if o_in_l1 else taps("attn_sconv").reshape(4, 144, 16).transpose(0, 1),
             mlp_conv=taps("mlp_sconv").reshape(4, 72, 32).transpose(0, 1),
             kv_conv=torch.stack([f32(f"attn.{n}_sconv.static_w") if full else taps(f"attn.{n}_sconv") for n in "kv"], 0).reshape(2, 4, 8, 128).transpose(1, 2),
             qkv_norms=torch.stack([f32(f"{n}_input_norm.weight" if full else "attn_norm.weight") for n in "qkv"]), mlp_norm=f32("mlp_norm.weight"),
             w13=w13, w2=w2, mlp_query=self.get(f"attn_res.mlp_queries.{i}"))
    if not o_in_l1: l["o"] = faces(get("attn.wo_ud.weight"), 1)
    if not r_in_l1: l["router"] = faces(get("mlp.gate.weight"), 1)
    if i: l["attn_query"] = self.get(f"attn_res.attn_queries.{i-1}")
    if i in self.loop:
      for who, names, w_cols in (("akv", ("attn", "k", "v"), 4), ("mlp", ("mlp",), 4)):
        group = w_cols * 9
        k_down, n_out = 288 // group, 144 // group
        l[who + "_down"] = np.concatenate([faces(get(f"controllers.{c}.down_weight"), 4).reshape(group, k_down, 4, 16, 16) for c in names])
        l[who + "_fg"] = np.concatenate([np.stack([faces(get(f"controllers.{c}.{w}_weight"), n_out) for w in ("forget", "gain")], 1) for c in names])
    return SimpleNamespace(full=full, bits=8 if w13.shape[-1] == 1088 else 4, o_l1=o_in_l1, r_l1=r_in_l1, **l1_weights, **{k: tt(v) for k, v in l.items()})

  def reset(self, prompt:list[int]):
    """Forget the context, and start on this one"""
    self.caches = {}
    self.body.reset()
    self.head.reset()
    self.s.tokens = tt(np.array([[t]*16 for t in prompt + [0]*(self.max_ctx + 1 - len(prompt))], np.int32))  # a row each: the least a core writes
    if len(self.layers) == self.n_layers:
      for i in self.layers:
        for p in range(self.passes if i in self.loop else 1): self.cache(i, p)
  def cache(self, i:int, p:int) -> SimpleNamespace:
    if (i, p) not in self.caches:
      ctx = self.max_ctx if self.layers[i].full else self.cfg["sliding_window_size"]
      # k, v = kv, and the last 4 inputs of each convolution
      self.caches[i, p] = SimpleNamespace(ctx=ctx, kv=zeros(16*ctx*128), kv_ring=zeros(4*2048), attn_ring=zeros(4*D), mlp_ring=zeros(4*D))
    return self.caches[i, p]
  def realize(self): Tensor.realize(*(t for n in (self.s, *self.caches.values()) for t in vars(n).values() if isinstance(t, Tensor)))

  def control(self, l:SimpleNamespace, who:str, query:Tensor, n:int, first:int, n_s:int):
    """s.gated = the n mixes of the streams that attention or the MLP would take, with the messages from `first` on gated in"""
    s = self.s
    control_fused(s.streams, query, s.messages, getattr(l, f"{who}_down"), getattr(l, f"{who}_fg"), s.gated, first, n=n, w=4, n_s=n_s)
  def attention(self, i:int, row:int, pos:UOp, p:int=0) -> int:
    """Layer i's attention in pass p, on s.streams[:row+1]. Returns the row it leaves, a new one at a block's boundary"""
    s, l, c, n = self.s, self.layers[i], self.cache(i, p), QKV_BLOCKS[self.layers[i].full]
    inputs = ((0, 0), (204, 1), (236, 2), (268, 0), (269, 1), (270, 2))
    if p:
      self.control(l, "akv", l.attn_query, 3, 4*(i - self.loop.start), row + 1)
      qkv_project(s.gated, l.qkv_norms, l.qkv, s.qkv, n=n, n_s=3, x_map=inputs if l.full else inputs[:4])
    else: qkv_project(s.streams, l.qkv_norms, l.qkv, s.qkv, *([l.attn_query] if i else []), n=n, n_s=row+1, x_map=inputs if l.full else inputs[:1])
    kv_attend(s.qkv, c.kv_ring, l.kv_conv, l.q_scale, l.r_scale, l.rel, self.tau, c.kv, s.attn, s.attn_l1, pos, ctx=c.ctx, full=l.full)
    boundary = i % self.cfg["n_layers_per_attn_res_block"] == 0
    (attn_out_l1 if l.o_l1 else attn_out)(s.attn_l1, l.o, c.attn_ring, l.attn_conv, s.streams, pos, row + boundary, boundary=boundary)
    return row + boundary
  def mlp(self, i:int, row:int, pos:UOp, p:int=0):
    s, l, c = self.s, self.layers[i], self.cache(i, p)
    if p:
      self.control(l, "mlp", l.mlp_query, 1, 4*(i - self.loop.start) + 3, row + 1)
      route_topk8(s.gated, l.mlp_norm, l.router, l.bias, s.hn, s.router, s.ids, s.wts, s.hn_l1, s.ids_l1, s.wts_l1,
                  scale=self.cfg["route_scale"], in_l1=l.r_l1)
    else: route_topk8(s.streams, l.mlp_norm, l.router, l.bias, s.hn, s.router, s.ids, s.wts, s.hn_l1, s.ids_l1, s.wts_l1,
                      l.mlp_query, n_s=row+1, scale=self.cfg["route_scale"], in_l1=l.r_l1)
    moe_up(s.hn_l1, l.w13, s.ids_l1, s.wts_l1, s.act_l1, bits=l.bits)
    s.parts = moe_down(s.act_l1, l.w2, s.ids_l1, bits=l.bits)
    moe_add(s.parts, c.mlp_ring, l.mlp_conv, s.streams, pos, row)

  @TinyJit
  def body(self, pos:UOp):
    """The token at pos through the layers"""
    s, row = self.s, 0
    embed(self.embed, s.tokens, self.embed_norm, s.streams, pos)
    for p, i in [(0, i) for i in range(self.loop.stop)] + [(p, i) for p in range(1, self.passes) for i in self.loop] + \
                [(0, i) for i in range(self.loop.stop, self.n_layers)]:
      if i == self.loop.start:  # each pass starts from the same streams, with messages from the one before it
        copy_rows(s.streams, moves=((2, 5), (3, 6), (7, 0), (8, 1)) if p else ((0, 7), (1, 8)))
        if p: mix_messages(s.streams, self.message_queries, s.messages, row=5, n=48)
        row = 1
      row = self.attention(i, row, pos, p)
      self.mlp(i, row, pos, p)
  @TinyJit
  def head(self, pos:UOp):
    """The token after pos, from what _body left"""
    s = self.s
    unembed(s.streams, self.norm, self.output_query, self.unembed, s.logits, s.best, n_s=5, cap=self.cfg["final_logit_softcapping"])
    next_token(s.best, s.tokens, s.out, pos)
  def generate(self, prompt:list[int], n:int) -> Iterator[int]:
    """The argmax tokens after a prompt"""
    self.reset(prompt)
    for i in range(len(prompt) + n - 1):
      self.body(pos:=self.pos.bind(i))
      if i < len(prompt) - 1: continue
      self.head(pos)
      yield int(self.s.out.numpy()[0])

# =============================================================================
# The check against golden activations, and the CLI
# =============================================================================

def check_golden(model:Inkling2Mini, layer:int, p:int, n_tokens:int):
  g = np.load(WEIGHTS / f"golden/{layer}_{p}_decode.npz")
  streams, s, errs, hits = g["streams"], model.s, dict[str, list[float]](), 0  # streams: [rows, tokens, D]
  n_tokens, t0 = min(n_tokens, streams.shape[1]), time.perf_counter()
  model.reset([])
  for i in range(n_tokens):
    pos, was = model.pos.bind(i), np.pad(streams[:, i], ((0, 9 - len(streams)), (0, 0)))
    s.streams = tt(was)
    if p: s.messages = tt(np.pad(g["messages"][:, i], ((first:=4*(layer - model.loop.start), 44 - first), (0, 0))))
    row = model.attention(layer, len(streams) - 1, pos, p)
    model.realize()
    qkv, res = s.qkv.numpy(), s.streams.numpy().reshape(9, D)[row]
    model.mlp(layer, row, pos, p)
    model.realize()
    out = s.streams.numpy().reshape(9, D)[row]
    got = dict(sink=qkv[QKV_SINK_ROW*16:][:24], gate=1 / (1 + np.exp(-qkv[3072:6144])), attn=bf16_np(s.attn), a=res - was[row], hn=bf16_np(s.hn),
               logits=s.router.numpy(), weights=s.wts.numpy()[:8], moe=s.parts.numpy().reshape(8, D).sum(0), out=out)
    ids = s.ids.numpy()[:8]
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
  ap.add_argument("--golden", action="store_true", help="check layers 0, 1, 5 and pass 1 of 6 against golden activations")
  ap.add_argument("--prompt", default="The capital of France is")
  ap.add_argument("--tokens", type=int, help="to generate (default 24), or golden steps (default 31)")
  ap.add_argument("--max-ctx", type=int, default=1024)
  args = ap.parse_args()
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
  # the first token is after the prompt, the next two while the JIT captures
  if len(times) > 4: print(f"\n\n{len(out)} tokens, {(ms:=np.median(np.diff(times)[2:])*1e3):.2f} ms each ({1e3/ms:.1f} tok/s)")

if __name__ == "__main__": main()
