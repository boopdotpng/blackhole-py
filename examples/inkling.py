"""Inkling 2 Mini, a looped MoE transformer, on Blackhole: its kernels in tinybh.dsl, the runner, a check against golden activations, a CLI.

Generate:  DEV=TT python3 examples/inkling.py --prompt "The capital of France is" --tokens 24
Check:     DEV=TT python3 examples/inkling.py --golden"""
from __future__ import annotations
import argparse, base64, functools, json, math, operator, time
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator
import numpy as np
import torch
from safetensors import safe_open
from tinybh import Device, Tensor, TinyJit, Variable, dtypes
from tinybh.compiler import bfp, core_y, dst_reduce, elwadd, lregs as L, math as M, mcast, mvmul, scalar, sfpu, share, tiles, transpose
from tinybh.dsl import cores, dst, kernel, l1, loop, when
from tinybh.ir.ops import Ops, UOp

F32, BF16, I32, CORES = dtypes.float32, dtypes.bfloat16, dtypes.int32, 138
D, NT = 2304, 9  # the width of the model, and in tiles of 16 x 16
WEIGHTS = Path("/home/boop/tenstorrent/weights/inkling-2-mini")

# The output of the fused q/gate/r/sink/k/v projection, by where each starts in blocks of 64 floats (a GEMV job), tiles of 8 rows and rows of 16:
#   blocks   0: q [24, 128]   48: gate [24, 128]   96: r [24, 16]   102: sink [24], padded to 2 blocks   104: k [8, 128]   120: v [8, 128]
#   and in full attention layers 136, 137: the dynamic parts [8, 4] of the k and v convolutions
QKV_BLOCKS = (136, 138)  # by whether it's a full attention layer
QKV_K_T8, QKV_R_ROW, QKV_SINK_ROW, QKV_DYN_ROW = 52, 384, 408, 544

# =============================================================================
# Kernels
# =============================================================================

# ***** what they are made of: functions that write statements *****

reg = functools.partial(dst, depth=1)  # tiles of Dst that keep their place from one iteration to the next

def fill(d:UOp, v:float|int): d[:] = sfpu(lambda: v, like=d)
def total(d:UOp, x:UOp, op=Ops.ADD): d[:] = dst_reduce(x, op, d)  # of all lanes, in every lane
def pick(i:UOp, rows:tuple[tuple[int, int], ...]) -> UOp|int:
  """The row of the last (start, row) with start <= i"""
  return functools.reduce(lambda x, r: (i >= r[0]).where(r[1], x), rows[1:], rows[0][1])
def grid(x:UOp, n:int=CORES) -> UOp:
  """A DRAM read by one core of each row of the first n cores (130 are 13 whole columns), multicast to its row"""
  return share(x, mcast(0, core_y(), (core_y() < n - 130).where(14, 13), 1, core_y(), core_y(), 0))

def dot(d:UOp, x:UOp, y:UOp):
  """d = x . y, two rows of D numbers in Dst, in every lane"""
  d[:] = sfpu(lambda x, y: functools.reduce(operator.add, (L.at(x, t) * L.at(y, t) for t in range(NT))), x, y, like=d)
  total(d, d)
def rms_inv(d:UOp, x:UOp):
  dot(d, x, x)
  d[:] = M.rsqrt(d * (1/D) + 1e-6)
def mix(out:UOp, rows:UOp, query:UOp):
  """out = softmax(s @ query / sqrt(D)) @ s, of s = rows / rms. out is at Dst slot 0, those after it up to 22 are used"""
  n, lane, q = rows.shape[0], L.lane(), reg(query, at=0)
  scores, inv, r, d = (reg(1, at=2*NT + i) for i in range(4))  # lane i of the first two is row i's
  fill(scores, -1e30)
  fill(inv, 0.0)
  for i in loop(n):
    x = reg(rows[i], at=NT)
    rms_inv(r, x)
    dot(d, x, q)
    scores[:] = lane.eq(i).where(d*r * (1/math.sqrt(D)), scores)
    inv[:] = lane.eq(i).where(r, inv)
  total(r, scores, Ops.MAX)
  scores[:] = (lane < n).where(M.exp(scores - r), 0.0)
  total(r, scores)
  scores[:] = scores * M.recip(r) * inv
  w = l1(scores)
  fill(out, 0.0)
  for i in loop(n): out[:] = out + reg(rows[i], at=NT) * scalar(w[0, 0, i])
def norm(x:UOp, gamma:UOp|None=None):
  """x = x / rms * gamma, a row at Dst slot 0"""
  rms_inv(inv:=reg(1, at=2*NT), x)
  r = scalar(l1(inv)[0, 0, 0])
  x[:] = x*r if gamma is None else x*r * reg(gamma, at=NT)
def bf16_rows(x:UOp) -> UOp: return l1(x, dtype=BF16).reshape(16*NT, 1, 16)  # as project reads them
def prepared(src:UOp, gamma:UOp, query:UOp|None, n_s:int, row:UOp|int=0, rows:int=1, get=lambda x: x) -> UOp:
  """A projection's input: the mix of src[:n_s] by query[row], or without a query src[row], normed with gamma[row]. row: one of so many rows, as
  the cores can differ in it. get: how they come from DRAM, grid if one read is for all"""
  s, g, x = l1(get(tiles(src, -1, NT, 1)[:n_s])), l1(get(tiles(gamma, -1, NT, 1)[:rows])), reg(NT, 1, at=0)
  if query is None: x[:] = s[row]
  else: mix(x, s, l1(get(tiles(query, -1, NT, 1)[:rows]))[row])
  norm(x, g[row])
  return bf16_rows(x)

def accumulate(d:UOp, W:UOp, x:UOp, phases:int=0, bits:int=0):
  """d += W @ x. W[o, i] are tiles in DRAM, read all i at a time, 4 of these ahead. bits: W is block floats, its faces transposed"""
  for o in loop(W.shape[0]):
    w = l1(W[o], depth=min(4, W.shape[0]))
    for i in loop(W.shape[1]): d[:] = mvmul(transpose(bfp(w[i], bits)) if bits else w[i], x[o*W.shape[1] + i], d, phases)
def project(d:UOp, W:UOp, x:UOp, **kw):
  d[:] = 0
  accumulate(d, W, x, **kw)
def experts(w:UOp, *n:int, bits:int) -> UOp: return tiles(w, 128, *n, rows=4 + 8*bits)  # 128 experts' weights, tiles of 64 x 16 block floats

def clip(v:UOp, tmp:UOp, limit:float, *scale:UOp):
  """v *= min(1, limit / |v|) * scale"""
  tmp[:] = v*v
  total(tmp, tmp)
  v[:] = functools.reduce(operator.mul, scale, v * (M.rsqrt(tmp + 1e-12) * limit).minimum(1.0))
def past(ring:UOp, pos:UOp, i:UOp) -> list[UOp]: return [l1(ring[(pos + 4 - k) & 3, i]) for k in (1, 2, 3)]
def sconv(x:UOp, past:list[UOp], w:list[UOp], scale:float, dyn:list[UOp]|None=None):
  """x = (x + x*w0 + past * w1..3) * scale, with dyn added to w. x is at Dst slot 0, as many again and those after them are used"""
  n = x.shape[0]
  def tap(k:int, at:int) -> UOp: return reg(w[k], at=at) if dyn is None else reg(w[k], at=at) + dyn[k]
  x[:] = x * (tap(0, n) + 1.0)
  for k in (1, 2, 3):
    y = x + reg(past[k-1], at=n) * tap(k, 2*n)
    x[:] = y*scale if k == 3 else y

# ***** the stream rows, which the layers read and add to *****

@kernel
def embed(table, tokens, gamma, streams, pos):
  """streams[0] = table[tokens[pos]], RMS normed"""
  cores(1)
  tok = scalar(l1(tiles(tokens, -1, rows=1)[pos])[0, 0])
  e, x, g = l1(tiles(table, -1, 3, 3, dtype=BF16)[tok]), l1(3, 3, dtype=F32), l1(tiles(gamma, NT, 1))
  zero, d = l1(3, dtype=BF16), dst(3)
  d[:] = 0
  zero[:] = d
  for t in loop(3):  # bf16 to f32 is the FPU's to do
    d = dst(3)
    d[:] = 0
    d[:] = elwadd(e[t], zero, d)
    x[t] = d
  v = reg(x.reshape(NT, 1, 16, 16), at=0)
  norm(v, g)
  tiles(streams, -1, NT, 1)[0] = l1(v)

@kernel
def copy_rows(streams, *, moves):
  """9 cores: streams[b] = streams[a] for (a, b) in moves"""
  t, s = cores(NT), tiles(streams, -1, NT, 1)
  for a,b in moves: s[b, t] = l1(s[a, t])

@kernel
def mix_messages(streams, queries, out, *, row, n):
  """n cores: out[n, D], each the mix of streams[row:row+2] by its query"""
  c, x = cores(n), reg(NT, 1, at=0)
  mix(x, l1(tiles(streams, -1, NT, 1)[row:row+2]), l1(tiles(queries, -1, NT, 1)[c]))
  tiles(out, -1, NT, 1)[c] = l1(x)

# ***** the loop's controllers: n inputs mixed as attention or the MLP would, each with a message of the last pass gated in *****

@kernel
def control_down(streams, queries, messages, W, mixed, down, *, n, n_s, first):
  """16n cores: down[j] = W[j] @ [mixed[j] / rms, messages[first + j] / rms], in 4 parts by K, to be added up"""
  c = cores(16*n)
  j, part, nb, row = c // 16, c // 4 % 4, c % 4, l1(NT, 1, dtype=F32)
  with when(part < 2):
    x = reg(NT, 1, at=0)
    mix(x, l1(tiles(streams, -1, NT, 1)[:n_s]), l1(tiles(queries, -1, NT, 1)[j % (queries.shape[0] // D)]))
    row[:] = x
  with when((part // 2).eq(1)): row[:] = tiles(messages, -1, NT, 1)[first + j]
  with when((c % 16).eq(0)): tiles(mixed, -1, NT, 1)[j] = row
  x = reg(row, at=0)
  norm(x)
  d = dst(1, rows=1)
  project(d, tiles(W, n, 4, 4, 2, 36, 1, dtype=BF16)[j, nb, part], bf16_rows(x).reshape(2, 72, 1, 16)[part % 2])
  tiles(down, -1, 4, 4, 1, rows=1)[j, part, nb] = l1(d)

@kernel
def control_gate(mixed, messages, down, F, G, out, *, n, first):
  """36n cores: out[j] = (1 - tanh(F[j] @ down[j])) * mixed[j] + tanh(G[j] @ down[j]) * messages[first + j]"""
  c = cores(36*n)
  j, nb = c // 36, c % 36
  parts = l1(tiles(down, -1, 4, 4, rows=1)[j])
  p = [reg(parts[i], at=4*i) for i in range(4)]
  p[0][:] = p[0] + p[1] + p[2] + p[3]
  x, f, g = l1(p[0], dtype=BF16), reg(4, at=0, rows=1), reg(4, at=4, rows=1)
  for d,W in ((f, F), (g, G)):
    project(d, tiles(W, 36*n, 1, 4, 4, dtype=BF16)[c], x)
    d[:] = M.tanh(d)
  f[:] = (1.0 - f) * reg(l1(tiles(mixed, -1, 36, 4, rows=1)[j, nb]), at=8) + g * reg(l1(tiles(messages, -1, 36, 4, rows=1)[first + j, nb]), at=12)
  tiles(out, -1, 36, 4, rows=1)[j, nb] = l1(f)

# ***** attention *****

@kernel
def qkv_project(src, gamma, W, y, query=None, *, n, x_map, n_s):
  """n cores: y = W @ prepared x, see QKV_BLOCKS. x_map: (first block, row) pairs, as q, k and v can each have an input of their own"""
  c = cores(n)
  x, d = prepared(src, gamma, query, n_s, pick(c, x_map), len({r for _,r in x_map}), lambda x: grid(x, n)), dst(4, rows=1)
  project(d, tiles(W, n, 4, 36, 4, dtype=BF16)[c], x)
  tiles(y, -1, 4, rows=1)[c] = l1(d)

@kernel
def kv_cache(qkv, ring, w, cache, pos, *, ctx, full):
  """16 cores, 8 for k and 8 for v: their static (sliding) or dynamic (full) sconv, l2clip (k) or rms (v) -> cache[kv, pos]"""
  c = cores(16)
  R, W = tiles(ring, 4, 16, 1, rows=8), tiles(w, 4, 16, 1, rows=8)
  x, old, dyn = l1(tiles(qkv, -1, 1, rows=8)[QKV_K_T8 + c]), past(R, pos, c), None
  if full:
    ld = l1(tiles(qkv, -1, 1, rows=1)[QKV_DYN_ROW + c // 8 * 4 + c % 8 // 4])
    dyn = [scalar(ld[0, 0, c % 4 * 4 + i]) for i in range(4)]
  R[pos & 3, c] = x
  v = reg(x, at=0)
  sconv(v, old, [l1(W[k, c]) for k in range(4)], 1/3 if full else 1/math.sqrt(5), dyn)
  tmp = reg(1, at=1, rows=8)
  with when(c < 8): clip(v, tmp, math.sqrt(512))
  with when(c >= 8):
    tmp[:] = v*v
    total(tmp, tmp)
    v[:] = v * M.rsqrt(tmp * (1/128) + 1e-6)
  tiles(cache, 16, ctx, 1, rows=8)[c, pos if full else pos & (ctx-1)] = l1(v)

@kernel
def attend(qkv, q_scale, r_scale, rel, tau, cache, y, pos, *, ctx, full, heads=24, extent=1024):
  """24 cores, a head each: l2clip q and r, then softmax attention over the cache in one pass, with r @ rel, by distance, added to the scores.
  m is the largest score so far, l and o the sums of weights and of weighted v. The sink is a score with v = 0. y = o/l * sigmoid(gate)"""
  h = cores(heads)
  t = [scalar(l1(tiles(tau, -1, rows=1)[pos // 16])[0, pos % 16])] if full else []
  row, last = tiles(qkv, -1, 1, rows=1), pos if full else pos.minimum(extent - 1)
  P, ls, lr = l1(tiles(rel, 16, 4, dtype=BF16)), l1(row[QKV_SINK_ROW + h // 16]), l1(16, 4, dtype=F32, rows=1)
  r = reg(l1(row[QKV_R_ROW + h]), at=0)
  r[:] = r * reg(l1(tiles(r_scale, heads, 1, rows=1)[h]), at=1)
  clip(r, reg(1, at=1, rows=1), 8.0, *t)
  rb = l1(r, dtype=BF16)
  for i in loop(16):
    d = dst(4, rows=1)
    d[:] = 0
    d[:] = mvmul(P[i], rb[0], d)
    lr[i] = d

  q, m, l, o, s, v, a, b = (reg(1, at=i, rows=8) for i in range(8))
  q[:] = l1(tiles(qkv, -1, 1, rows=8)[h])
  m[:] = l1(tiles(q_scale, heads, 1, rows=8)[h])
  q[:] = q*m
  clip(q, m, math.sqrt(512), *t)
  m[:] = sfpu(lambda s: s, scalar(ls[0, 0, h % 16]), like=m)
  fill(l, 1.0)
  fill(o, 0.0)
  K = tiles(cache, 2, 8, ctx, 1, rows=8)
  for i in loop(last + 1):
    back = last - i
    at, near = i if full else (pos + ctx - back) % ctx, (back < extent).where(back, 0)
    s[:] = l1(K[0, h // 3, at], depth=4)
    v[:] = l1(K[1, h // 3, at], depth=4)
    s[:] = q*s
    total(s, s)
    s[:] = sfpu(lambda s, r, far: s * 128**-0.5 + far.ne(0).where(0.0, r), s, scalar(lr[near // 64, near // 16 % 4, 0, near % 16]),
                (back < extent).where(0, 1))
    a[:] = M.exp(m - m.maximum(s))
    b[:] = M.exp(s - m.maximum(s))
    o[:] = o*a + v*b
    l[:] = l*a + b
    m[:] = m.maximum(s)
  q[:] = l1(tiles(qkv, -1, 1, rows=8)[heads + h])
  q[:] = M.sigmoid(q)
  o[:] = o * M.recip(l) * q
  tiles(y, heads, 1, rows=8, dtype=BF16)[h] = l1(o, dtype=BF16)

@kernel
def attn_out(attn, W, ring, w, streams, pos, *, boundary, row):
  """72 cores: a = sconv(W @ attn). streams[row] += a, or at a block's boundary it is the new row's first"""
  c = cores(72)
  R, s = tiles(ring, 4, 72, 2, rows=1), tiles(streams, -1, 72, 2, rows=1)[row, c]
  x, old, lw = l1(tiles(attn, 192, rows=1, dtype=BF16)), past(R, pos, c), l1(tiles(w, 4, 72, 2, rows=1)[:, c])
  if not boundary: res = l1(s)
  d = reg(2, at=0, rows=1)
  project(d, tiles(W, 72, 6, 32, 2, dtype=BF16)[c], x)
  R[pos & 3, c] = l1(d)
  sconv(d, old, [lw[k] for k in range(4)], 1/math.sqrt(5))
  if not boundary: d[:] = d + reg(res, at=2)
  s[:] = l1(d)

# ***** MoE: router top-8, BFP4/8 gate+up+SiTU, BFP4/8 down in 3 parts, their sum + sconv + residual *****

@kernel
def route(src, gamma, W, hn, y, query=None, *, n_s=1):
  """16 cores: hn = prepared x, y = W @ hn in 2 parts by K, to be added up"""
  c = cores(16)
  x, d = prepared(src, gamma, query, n_s), dst(1, rows=1)
  with when(c.eq(0)): tiles(hn, 16*NT, rows=1, dtype=BF16)[:] = x
  project(d, tiles(W, 8, 2, 2, 36, 1, dtype=BF16)[c % 8, c // 8], x.reshape(2, 72, 1, 16)[c // 8])
  tiles(y, 2, 8, 1, rows=1)[c // 8, c % 8] = l1(d)

@kernel
def moe_topk8(logits, bias, ids, wts, *, scale):
  """The 8 largest of 128 sigmoid(logits[0] + logits[1]) + bias -> ids[16] i32, and their sigmoids, normalized * scale -> wts[16]"""
  cores(1)
  lane, parts = L.lane().cast(F32), l1(tiles(logits, 2, 1, rows=8))
  sc, key = reg(parts[0], at=0), reg(parts[1], at=1)
  sc[:] = M.sigmoid(sc + key)
  key[:] = l1(tiles(bias, 1, rows=8))
  key[:] = sc + key
  used, di, dw, a, b = (reg(1, at=2+i, rows=8, dtype=I32 if i == 1 else F32) for i in range(5))
  for d in (used, di, dw): fill(d, 0)
  for k in loop(8):
    a[:] = (used < 0.5).where(key, -1e30)
    total(b, a, Ops.MAX)
    a[:] = (a < b).where(-999.0, -lane)
    total(b, a, Ops.MAX)
    b[:] = -b
    a[:] = lane.eq(b).where(sc, 0.0)
    total(a, a)
    di[:] = L.lane().eq(k).where(b.cast(I32), di)
    dw[:] = L.lane().eq(k).where(a, dw)
    used[:] = lane.eq(b).where(1.0, used)
  total(a, dw)
  dw[:] = dw * M.recip(a + 1e-20) * scale
  for out,d in ((ids, di), (wts, dw)): tiles(out, 1, rows=1)[0] = l1(d).reshape(8, 1, 16)[0]

@kernel
def moe_up(x, W, ids, wts, y, *, bits, gate_cap=4.0, up_cap=25.0):
  """act[8, 1152] bf16 = w * cap(gate) * sigmoid(gate) * cap(up), 144 jobs on 138 cores"""
  c, jobs, W = cores(CORES), 144, experts(W, 2, 18, 6, 24, bits=bits)
  lx, li, lw = (l1(grid(t)) for t in (tiles(x, 144, rows=1, dtype=BF16), tiles(ids, 1, rows=1), tiles(wts, 1, rows=1)))
  for step in loop((c < jobs - CORES).where(2, 1)):
    job = c + step*CORES
    e, nb = job // 18, job % 18
    g, u, s = (dst(4, at=4*i, rows=1) for i in range(3))
    for half,d in enumerate((g, u)): project(d, W[scalar(li[0, 0, e]), half, nb], lx, phases=3, bits=bits)
    u[:] = M.tanh(u * (1/up_cap)) * scalar(lw[0, 0, e])
    s[:] = M.sigmoid(g)
    g[:] = M.tanh(g * (1/gate_cap))
    g[:] = g*u*s * (gate_cap*up_cap)
    tiles(y, 8, 18, 4, rows=1, dtype=BF16)[e, nb] = l1(g, dtype=BF16, depth=2)

@kernel
def moe_down(act, W, ids, y, *, bits):
  """parts[3, D] = sums over experts {0..2}, {3..5}, {6,7} of W2[e] @ act[e], 108 cores"""
  c = cores(108)
  part, nb, W = c // 36, c % 36, experts(W, 36, 3, 24, bits=bits)
  li, d = l1(tiles(ids, 1, rows=1)), dst(4, rows=1)
  d[:] = 0
  for e in loop((part < 2).where(3, 2)):
    x = l1(tiles(act, 8, 72, rows=1, dtype=BF16)[part*3 + e], depth=2)
    accumulate(d, W[scalar(li[0, 0, part*3 + e]), nb], x, phases=3, bits=bits)
  tiles(y, 3, 36, 4, rows=1)[part, nb] = l1(d)

@kernel
def moe_add(parts, ring, w, streams, pos, *, row):
  """9 cores: streams[row] += sconv(the sum of parts[3, D])"""
  t = cores(NT)
  R, s, P = tiles(ring, 4, NT, 1), tiles(streams, -1, NT, 1)[row, t], tiles(parts, 3, NT, 1)
  x, old, res = reg(l1(P[0, t]), at=0), past(R, pos, t), l1(s)
  x[:] = x + reg(l1(P[1, t]), at=1) + reg(l1(P[2, t]), at=2)
  R[pos & 3, t] = l1(x)
  sconv(x, old, [l1(tiles(w, 4, NT, 1)[k, t]) for k in range(4)], 1/math.sqrt(5))
  x[:] = x + reg(res, at=1)
  s[:] = l1(x)

# ***** the next token *****

@kernel
def unembed(src, gamma, query, W, logits, best, *, n_s, cap, blocks=3126):
  """logits = cap * tanh(W @ prepared x / cap). best[core]: the largest of each of 64 columns of what a core made, and in which block"""
  c, (base, more) = cores(CORES), divmod(blocks, CORES)
  x = prepared(src, gamma, query, n_s, get=grid)
  top, at = reg(4, at=0, rows=1), reg(4, at=4, rows=1, dtype=I32)
  fill(top, -1e30)
  fill(at, 0)
  for step in loop((c < more).where(base + 1, base)):
    job, d = c + step*CORES, reg(4, at=8, rows=1)
    project(d, tiles(W, blocks, 4, 36, 4, dtype=BF16)[job], x)
    d[:] = M.tanh(d * (1/cap)) * cap
    at[:] = (top < d).where(job, at)
    top[:] = top.maximum(d)
    tiles(logits, blocks, 4, rows=1)[job] = l1(d, depth=2)
  for i,(v,dt) in enumerate(((top, F32), (at, I32))): tiles(best, CORES, 2, 4, rows=1, dtype=dt)[c, i] = l1(v)

@kernel
def next_token(best, tokens, out, pos):
  """tokens[pos+1] and out = an argmax of the logits"""
  cores(1)
  tops, ats = (l1(tiles(best, CORES, 2, 1, rows=4, dtype=dt)[:, i]) for i,dt in enumerate((F32, I32)))
  top, at = reg(1, at=0, rows=4), reg(1, at=1, rows=4, dtype=I32)
  fill(top, -1e30)
  fill(at, 0)
  for c in loop(CORES):
    v = reg(tops[c], at=2)
    at[:] = (top < v).where(reg(ats[c], at=3), at)
    top[:] = top.maximum(v)
  v = reg(1, at=2, rows=4)
  total(v, top, Ops.MAX)
  v[:] = (top < v).where(-1e30, -((at << 6) + L.lane()).cast(F32))
  total(v, v, Ops.MAX)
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
    f32 = dict(streams=9*D, messages=48*D, mixed=3*D, gated=3*D, down=3*4*64, qkv=QKV_BLOCKS[1]*64, router=256, wts=16, parts=3*D, logits=200064,
               best=CORES*128)
    self.s = SimpleNamespace(**{k: zeros(n) for k,n in f32.items()}, **{k: zeros(n, np.uint16) for k,n in dict(attn=3072, hn=D, act=8*1152).items()},
                             ids=zeros(16, np.int32), out=zeros(16, np.int32))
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
    proj = [faces(get(f"attn.{n}.weight")) for n in ("wq_du", "gate_attn", "wr_du", "attn_sink_proj")]
    proj += [np.zeros_like(proj[-1][:1]), *(faces(get(f"attn.{n}.weight")) for n in ("wk_dv", "wv_dv"))]
    if full: proj += [faces(get(f"attn.{n}_sconv.weight_proj")) for n in "kv"]
    w13, w2 = (get(f"mlp.experts.{n}_weight") for n in ("w13", "w2"))
    l = dict(qkv=np.concatenate(proj), o=faces(get("attn.wo_ud.weight"), 2), q_scale=f32("attn.q_l2_clip.scale"), r_scale=f32("attn.rel_l2_clip.scale"),
             rel=faces(get("attn.rel_logits_proj.proj").T).swapaxes(0, 1), attn_conv=taps("attn_sconv"), mlp_conv=taps("mlp_sconv"),
             kv_conv=torch.cat([f32(f"attn.{n}_sconv.static_w") if full else taps(f"attn.{n}_sconv") for n in "kv"], 1),
             qkv_norms=torch.stack([f32(f"{n}_input_norm.weight" if full else "attn_norm.weight") for n in "qkv"]), mlp_norm=f32("mlp_norm.weight"),
             router=faces(get("mlp.gate.weight"), 1), bias=f32("mlp.gate.bias"), w13=w13, w2=w2, mlp_query=self.get(f"attn_res.mlp_queries.{i}"))
    if i: l["attn_query"] = self.get(f"attn_res.attn_queries.{i-1}")
    if i in self.loop:
      for w,n in (("down", 1), ("forget", 4), ("gain", 4)):
        l["akv_"+w] = np.concatenate([faces(get(f"controllers.{c}.{w}_weight"), n) for c in ("attn", "k", "v")])
        l["mlp_"+w] = faces(get(f"controllers.mlp.{w}_weight"), n)
    return SimpleNamespace(full=full, bits=8 if w13.shape[-1] == 1088 else 4, **{k: tt(v) for k,v in l.items()})

  def reset(self, prompt:list[int]):
    """Forget the context, and start on this one"""
    self.caches, self.body, self.head = {}, TinyJit(self._body), TinyJit(self._head)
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
    s, (down, forget, gain) = self.s, (getattr(l, f"{who}_{w}") for w in ("down", "forget", "gain"))
    control_down(s.streams, query, s.messages, down, s.mixed, s.down, n=n, n_s=n_s, first=first)
    control_gate(s.mixed, s.messages, s.down, forget, gain, s.gated, n=n, first=first)
  def attention(self, i:int, row:int, pos:UOp, p:int=0) -> int:
    """Layer i's attention in pass p, on s.streams[:row+1]. Returns the row it leaves, a new one at a block's boundary"""
    s, l, c, n, inputs = self.s, self.layers[i], self.cache(i, p), QKV_BLOCKS[self.layers[i].full], ((0, 0), (104, 1), (120, 2), (136, 1), (137, 2))
    if p:
      self.control(l, "akv", l.attn_query, 3, 4*(i - self.loop.start), row + 1)
      qkv_project(s.gated, l.qkv_norms, l.qkv, s.qkv, n=n, n_s=3, x_map=inputs if l.full else inputs[:3])
    else: qkv_project(s.streams, l.qkv_norms, l.qkv, s.qkv, *([l.attn_query] if i else []), n=n, n_s=row+1, x_map=inputs if l.full else inputs[:1])
    kv_cache(s.qkv, c.kv_ring, l.kv_conv, c.kv, pos, ctx=c.ctx, full=l.full)
    attend(s.qkv, l.q_scale, l.r_scale, l.rel, self.tau, c.kv, s.attn, pos, ctx=c.ctx, full=l.full)
    boundary = i % self.cfg["n_layers_per_attn_res_block"] == 0
    attn_out(s.attn, l.o, c.attn_ring, l.attn_conv, s.streams, pos, boundary=boundary, row=row+boundary)
    return row + boundary
  def mlp(self, i:int, row:int, pos:UOp, p:int=0):
    s, l, c = self.s, self.layers[i], self.cache(i, p)
    if p:
      self.control(l, "mlp", l.mlp_query, 1, 4*(i - self.loop.start) + 3, row + 1)
      route(s.gated, l.mlp_norm, l.router, s.hn, s.router)
    else: route(s.streams, l.mlp_norm, l.router, s.hn, s.router, l.mlp_query, n_s=row+1)
    moe_topk8(s.router, l.bias, s.ids, s.wts, scale=self.cfg["route_scale"])
    moe_up(s.hn, l.w13, s.ids, s.wts, s.act, bits=l.bits)
    moe_down(s.act, l.w2, s.ids, s.parts, bits=l.bits)
    moe_add(s.parts, c.mlp_ring, l.mlp_conv, s.streams, pos, row=row)

  def _body(self, pos:UOp):
    """The token at pos through the layers"""
    s, row = self.s, 0
    embed(self.embed, s.tokens, self.embed_norm, s.streams, pos)
    for p,i in [(0, i) for i in range(self.loop.stop)] + [(p, i) for p in range(1, self.passes) for i in self.loop] + \
               [(0, i) for i in range(self.loop.stop, self.n_layers)]:
      if i == self.loop.start:  # each pass starts from the same streams, with messages from the one before it
        copy_rows(s.streams, moves=((2, 5), (3, 6), (7, 0), (8, 1)) if p else ((0, 7), (1, 8)))
        if p: mix_messages(s.streams, self.message_queries, s.messages, row=5, n=48)
        row = 1
      row = self.attention(i, row, pos, p)
      self.mlp(i, row, pos, p)
      self.realize()
  def _head(self, pos:UOp):
    """The token after pos, from what _body left"""
    s = self.s
    unembed(s.streams, self.norm, self.output_query, self.unembed, s.logits, s.best, n_s=5, cap=self.cfg["final_logit_softcapping"])
    next_token(s.best, s.tokens, s.out, pos)
    self.realize()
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
               logits=s.router.numpy().reshape(2, 128).sum(0), weights=s.wts.numpy()[:8], moe=s.parts.numpy().reshape(3, D).sum(0), out=out)
    ids = s.ids.numpy()[:8]
    hits += np.isin(ids, g["ids"][i]).sum()
    for k,v in got.items():
      want = g[k][i].astype(np.float64)
      if k != "weights" or np.array_equal(ids, g["ids"][i]): errs.setdefault(k, []).append(np.linalg.norm(v - want) / np.linalg.norm(want))
  print(f"\n=== Golden {layer}_{p}: {n_tokens} tokens in {time.perf_counter() - t0:.2f}s, {hits}/{8*n_tokens} experts the same ===")
  for k,v in errs.items():
    print(f"  {k:8s} mean={np.mean(v):.4e} max={np.max(v):.4e}", flush=True)
    assert np.mean(v) < 1.5e-2, f"layer {layer}_{p}: {k} is off by {np.mean(v):.4e}"

def load_tokenizer():
  import tiktoken
  lines = (WEIGHTS / "nvfp4/tiktoken/tokenizer.model").read_text().split()
  special = json.loads((WEIGHTS / "nvfp4/tokenizer_config.json").read_text())["added_tokens_decoder"]
  pat = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
  return tiktoken.Encoding(name="inkling2", pat_str=pat, mergeable_ranks={base64.b64decode(t): int(r) for t,r in zip(lines[::2], lines[1::2])},
                           special_tokens={v["content"]: int(k) for k,v in special.items()})

def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--golden", action="store_true", help="check layers 0, 1, 5 and pass 1 of 6 against golden activations")
  ap.add_argument("--prompt", default="The capital of France is")
  ap.add_argument("--tokens", type=int, help="to generate (default 24), or golden steps (default 31)")
  ap.add_argument("--max-ctx", type=int, default=1024)
  args = ap.parse_args()
  if args.golden:
    model = Inkling2Mini(max_ctx=128, layers=[0, 1, 5, 6], head=False)
    for layer,p in ((0, 0), (1, 0), (5, 0), (6, 1)): check_golden(model, layer, p, args.tokens or 31)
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
