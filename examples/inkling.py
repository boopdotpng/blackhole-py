"""Inkling 2 Mini looped MoE transformer on Blackhole (single-file kernels, runner, golden check, CLI).

Run generation:  DEV=TT python3 examples/inkling.py --prompt "The capital of France is" --tokens 24
Run golden test: DEV=TT python3 examples/inkling.py --golden
"""
from __future__ import annotations
import argparse, base64, functools, json, math, time
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from tinybh import Device, Tensor, TinyJit, Variable, dtypes
from tinybh.uop.ops import Ops, UOp
from tinybh.renderer.tt import (accumulate, bfp, core_id, core_y, dst, dst_reduce, kernel, l1, lregs as L, math as M, mcast,
                                mvmul, put, run_kernel, scalar, sfpu, share, tiles, transpose, when)

F32, BF16, I32, U8, CORES = dtypes.float32, dtypes.bfloat16, dtypes.int32, dtypes.uint8, 138

WEIGHTS_ROOT = Path("/home/boop/tenstorrent/weights/inkling-2-mini")
DEFAULT_WEIGHTS = WEIGHTS_ROOT / "tt.safetensors"
DEFAULT_CONFIG = WEIGHTS_ROOT / "nvfp4/config.json"
TOKENIZER_DIR = WEIGHTS_ROOT / "nvfp4"
GOLDEN_DIR = WEIGHTS_ROOT / "golden"

# Fused QKV output layout (64-float blocks = 4 rows of 16):
#   [0..48)    blocks (t8 0..24):    q      [24, 128]  (3072 f32, x0)
#   [48..96)   blocks (t8 24..48):   gate   [24, 128]  (3072 f32, x0)
#   [96..102)  blocks (r1 384..408): r      [24, 16]   (384 f32,  x0)
#   [102..104) blocks (r1 408..410): sink   [24] padded to 128 f32 (2 blocks so K/V align to t8!)
#   [104..120) blocks (t8 52..60):   k      [8, 128]   (1024 f32, x1)
#   [120..136) blocks (t8 60..68):   v      [8, 128]   (1024 f32, x2)
#   [136..137) block  (r1 544..546): k_dyn  [8, 4] padded to 64 f32 (global only, x1)
#   [137..138) block  (r1 548..550): v_dyn  [8, 4] padded to 64 f32 (global only, x2)
QKV_BLOCKS_SWA, QKV_BLOCKS_FULL = 136, 138
QKV_LEN_SWA, QKV_LEN_FULL = QKV_BLOCKS_SWA * 64, QKV_BLOCKS_FULL * 64
QKV_R_ROW, QKV_SINK_ROW = 384, 408
QKV_K_T8, QKV_V_T8 = 52, 60
QKV_KDYN_ROW, QKV_VDYN_ROW = 544, 548

# =============================================================================
# Section 1: Blackhole Decode Kernels (`tinybh.renderer.tt`)
# =============================================================================

def row_group():
  """All 138 cores by rows (14 cols on rows 0..7, 13 on rows 8..9), diagonal leaders."""
  return mcast(0, core_y(), (core_y() < 8).where(14, 13), 1, core_y(), core_y(), 0)

def bfp_rows(bits:int) -> int: return 4 * (1 + 2 * bits)  # 36 rows (576 B) for bfp4, 68 rows (1088 B) for bfp8

# ***** 1. Dense BF16 GEMV (QKV, router, O-proj, controllers, LM head) *****

@functools.cache
def gemv(blocks:int, k:int, faces:int=4, chunk:int=36, out=F32, x_map:tuple[tuple[int, int], ...]=((0, 0),), softcap:float|None=None):
  """y[blocks, faces*16] = W @ x (with optional tanh softcap).
  x_map: sorted `(start_block, x_row)` transitions so one launch can mix inputs (e.g. q/k/v/k_dyn/v_dyn on 138 cores)."""
  kf, cores = k // 16, min(blocks, CORES)
  n_x = max(r for _, r in x_map) + 1
  assert kf % chunk == 0 and x_map[0][0] == 0
  def build(x:UOp, W:UOp, y:UOp) -> UOp:
    X, W = tiles(x, n_x, kf, rows=1, dtype=BF16), tiles(W, blocks, kf // chunk, chunk, faces, dtype=BF16)
    Y, core = tiles(y, blocks, faces, rows=1, dtype=BF16 if out is BF16 else None), core_id(cores)
    base, more = divmod(blocks, cores)
    step = UOp.range((core < more).where(base + 1, base) if more else base, 0)
    o, i, job = UOp.range(kf // chunk, 1), UOp.range(chunk, 2), core + step * cores
    x_idx: UOp = UOp.const(x_map[0][1], dtypes.int)
    for b0, xr in x_map[1:]: x_idx = (core >= b0).where(xr, x_idx)
    xl = put(l1(kf, dtype=BF16, rows=1), share(X[x_idx], row_group()) if cores == CORES and n_x == 1 else X[x_idx])
    w = put(l1(chunk, faces, dtype=BF16, depth=4 if chunk * faces * 512 <= 80000 else 2), W[job, o])[i]
    acc = accumulate(dst(faces, rows=1), (o, i), lambda acc: mvmul(w, xl[o * chunk + i], acc), outer=(step,))
    if softcap is not None:
      acc = put(acc, sfpu(lambda v: M.tanh(v * (1.0 / softcap)) * softcap, acc))
    return Y[job].store(put(l1(faces, dtype=out, depth=2, rows=1), acc)).end(step)
  tag = f"gemv_{blocks}x{faces*16}_{k}_{'bf16' if out is BF16 else 'f32'}{f'_cap{int(softcap)}' if softcap else ''}_nx{n_x}"
  return kernel(tag, build, cores)

# ***** 2. MoE: Router Top-8, BFP4/8 Gate+Up+SiTU, BFP4/8 3-way Down, Reduce+SConv+Residual *****

@functools.cache
def moe_topk8(route_scale:float=8.0):
  """1-core exact top-8 selection over 128 router logits + bias -> ids[16] i32, wts[16] f32 (normalized * route_scale)."""
  def build(logits:UOp, bias:UOp, ids:UOp, wts:UOp) -> UOp:
    d_sc = put(dst(1, at=0, rows=8, depth=1), put(l1(1, dtype=F32, rows=8), tiles(logits, 1, rows=8)))
    d_bi = put(dst(1, at=1, rows=8, depth=1), put(l1(1, dtype=F32, rows=8), tiles(bias, 1, rows=8)))
    d_sc = put(d_sc, sfpu(M.sigmoid, d_sc))
    d_bi = put(d_bi, sfpu(lambda s, b: s + b, d_sc, d_bi))
    used = dst(1, at=2, rows=8, depth=1)
    used0 = put(used, sfpu(lambda: 0.0, like=used))
    ids_d = dst(1, at=3, dtype=I32, rows=8, depth=1)
    ids0 = put(ids_d, sfpu(lambda: 0, like=ids_d))
    wts_d = dst(1, at=4, dtype=F32, rows=8, depth=1)
    wts0 = put(wts_d, sfpu(lambda: 0.0, like=wts_d))
    tmp = dst(1, at=5, rows=8, depth=1)
    tmp2 = dst(1, at=6, rows=8, depth=1)

    k = UOp.range(8, 0)
    u_k = used.after(used0, ids0, wts0, k)
    i_k = ids_d.after(used0, ids0, wts0, k)
    w_k = wts_d.after(used0, ids0, wts0, k)
    cand = put(tmp, sfpu(lambda u, b: (u < 0.5).where(b, -1e30), u_k, d_bi))
    mx = put(tmp2, dst_reduce(cand, Ops.MAX, tmp2))
    neg_i = put(tmp, sfpu(lambda c, m: (c < m).where(-999.0, -L.lane().cast(F32)), cand, mx))
    best_f = put(tmp2, sfpu(lambda v: -v, put(tmp2, dst_reduce(neg_i, Ops.MAX, tmp2))))
    bw_lane = put(tmp, sfpu(lambda bf, s: L.lane().cast(F32).eq(bf).where(s, 0.0), best_f, d_sc))
    best_w = put(tmp, dst_reduce(bw_lane, Ops.ADD, tmp))
    i_n = put(ids_d, sfpu(lambda old, bf, kk: L.lane().eq(kk).where(bf.cast(I32), old), i_k, best_f, k))
    w_n = put(wts_d, sfpu(lambda old, bw, kk: L.lane().eq(kk).where(bw, old), w_k, best_w, k))
    done = used.store(sfpu(lambda old, bf: L.lane().cast(F32).eq(bf).where(1.0, old), u_k.after(i_n, w_n), best_f)).end(k)

    w_sum = put(tmp, dst_reduce(wts_d.after(done), Ops.ADD, tmp))
    w_norm = put(wts_d, sfpu(lambda w, s: w * M.recip(s + 1e-20) * route_scale, wts_d.after(done), w_sum))
    l_id = put(l1(1, dtype=I32, rows=8), ids_d.after(done))
    l_wt = put(l1(1, dtype=F32, rows=8), w_norm)
    s0 = tiles(ids, 1, rows=1)[0].store(l_id.reshape(8, 1, 16)[0])
    s1 = tiles(wts, 1, rows=1)[0].store(l_wt.reshape(8, 1, 16)[0])
    return UOp.group(s0, s1)
  return kernel(f"moe_topk8_{int(route_scale)}", build, 1)

@functools.cache
def moe_up(bits:int=4, chunk:int=24, gate_cap:float=4.0, up_cap:float=25.0, phases:int=3):
  """act[8, 1152] bf16 = w * cap(gate) * sigmoid(gate) * cap(up), 144 jobs on 138 cores."""
  jobs, kt = 144, 144
  def build(x:UOp, W:UOp, ids:UOp, wts:UOp, y:UOp) -> UOp:
    W, core, grp = tiles(W, 128, 2, 18, kt // chunk, chunk, rows=bfp_rows(bits)), core_id(CORES), row_group()
    lx = put(l1(kt, dtype=BF16, rows=1), share(tiles(x, kt, rows=1, dtype=BF16), grp))
    li = put(l1(1, dtype=I32, rows=1), share(tiles(ids, 1, rows=1), grp))
    lw = put(l1(1, dtype=F32, rows=1), share(tiles(wts, 1, rows=1), grp))
    step = UOp.range((core < jobs - CORES).where(2, 1), 0)
    job = core + step * CORES
    e, nb = job // 18, job % 18
    def half(h:int) -> UOp:
      o, i = UOp.range(kt // chunk, 1 + 2 * h), UOp.range(chunk, 2 + 2 * h)
      w = put(l1(chunk, dtype=U8, rows=bfp_rows(bits), depth=4), W[scalar(li[0, 0, e]), h, nb, o])[i]
      return accumulate(dst(4, at=4 * h, rows=1), (o, i), lambda acc: mvmul(transpose(bfp(w, bits)), lx[o * chunk + i], acc, phases), outer=(step,))
    g, u = half(0), half(1)
    u = put(u, sfpu(lambda v, w: M.tanh(v * (1.0 / up_cap)) * w, u, scalar(lw[0, 0, e])))
    s = put(dst(4, at=8, rows=1), sfpu(M.sigmoid, g))
    g = put(g, sfpu(lambda v: M.tanh(v * (1.0 / gate_cap)), g.after(s)))
    act = put(g, sfpu(lambda a, b, c: a * b * c * (gate_cap * up_cap), g, u, s))
    return tiles(y, 8, 18, 4, rows=1, dtype=BF16)[e, nb].store(put(l1(4, dtype=BF16, depth=2, rows=1), act)).end(step)
  return kernel(f"moe_up_{bits}", build, CORES)

@functools.cache
def moe_down(bits:int=4, chunk:int=24, phases:int=3):
  """parts[3, 2304] = sums over experts {0..2}, {3..5}, {6,7} of W2[e] @ act[e], 108 cores."""
  kt = 72
  def build(act:UOp, W:UOp, ids:UOp, y:UOp) -> UOp:
    W, core = tiles(W, 128, 36, kt // chunk, chunk, rows=bfp_rows(bits)), core_id(108)
    part, nb = core // 36, core % 36
    li = put(l1(1, dtype=I32, rows=1), tiles(ids, 1, rows=1))
    e, o, i = UOp.range((part < 2).where(3, 2), 0), UOp.range(kt // chunk, 1), UOp.range(chunk, 2)
    la = put(l1(kt, dtype=BF16, rows=1, depth=2), tiles(act, 8, kt, rows=1, dtype=BF16)[part * 3 + e])
    w = put(l1(chunk, dtype=U8, rows=bfp_rows(bits), depth=4), W[scalar(li[0, 0, part * 3 + e]), nb, o])[i]
    acc = accumulate(dst(4, rows=1), (e, o, i), lambda acc: mvmul(transpose(bfp(w, bits)), la[o * chunk + i], acc, phases))
    return tiles(y, 3, 36, 4, rows=1)[part, nb].store(put(l1(4, dtype=F32, rows=1), acc))
  return kernel(f"moe_down_{bits}", build, 108)

@functools.cache
def moe_reduce_sconv_add(dst_stream_row:int, dim:int=2304):
  """9 cores: sum parts[3, dim] -> moe_out, 4-tap static sconv + ring update, add residual -> cur_x & streams[dst_stream_row]."""
  nt = dim // 256
  inv_s5 = 1.0 / math.sqrt(5.0)
  def build(parts:UOp, ring:UOp, w:UOp, res:UOp, moe_out:UOp, cur_x:UOp, streams:UOp, pos:UOp) -> UOp:
    t = core_id(nt)
    P, R, W = tiles(parts, 3, nt, 1), tiles(ring, 4, nt, 1), tiles(w, 4, nt, 1)
    p0 = put(dst(1, at=0, depth=1), put(l1(1, dtype=F32), P[0, t]))
    p1 = put(dst(1, at=1, depth=1), put(l1(1, dtype=F32), P[1, t]))
    p2 = put(dst(1, at=2, depth=1), put(l1(1, dtype=F32), P[2, t]))
    x = put(p0, sfpu(lambda a, b, c: a + b + c, p0, p1, p2))
    lx = put(l1(1, dtype=F32), x)
    l1_r = [put(l1(1, dtype=F32), R[(pos + (4 - k)) & 3, t]) for k in (1, 2, 3)]
    r1 = put(dst(1, at=1, depth=1), l1_r[0].after(p1))
    r2 = put(dst(1, at=2, depth=1), l1_r[1].after(p2))
    r3 = put(dst(1, at=3, depth=1), l1_r[2])
    w0 = put(dst(1, at=4, depth=1), put(l1(1, dtype=F32), W[0, t]))
    w1 = put(dst(1, at=5, depth=1), put(l1(1, dtype=F32), W[1, t]))
    w2 = put(dst(1, at=6, depth=1), put(l1(1, dtype=F32), W[2, t]))
    w3 = put(dst(1, at=7, depth=1), put(l1(1, dtype=F32), W[3, t]))
    acc = put(w0, sfpu(lambda xv, wv: xv * (wv + 1.0), x, w0))
    acc = put(acc, sfpu(lambda a, rv, wv: a + rv * wv, acc, r1, w1))
    acc = put(acc, sfpu(lambda a, rv, wv: a + rv * wv, acc, r2, w2))
    acc = put(acc, sfpu(lambda a, rv, wv: (a + rv * wv) * inv_s5, acc, r3, w3))
    rv = put(dst(1, at=1, depth=1), put(l1(1, dtype=F32), tiles(res, nt, 1)[t]).after(acc))
    out = put(acc, sfpu(lambda a, b: a + b, acc, rv))
    lo = put(l1(1, dtype=F32), out)
    st_moe = tiles(moe_out, nt, 1)[t].store(lx)
    st_ring = R[pos & 3, t].after(*l1_r).store(lx)
    st_cur = tiles(cur_x, nt, 1)[t].store(lo)
    st_str = tiles(streams, 5, nt, 1)[dst_stream_row, t].store(lo)
    return UOp.group(st_moe, st_ring, st_cur, st_str)
  return kernel(f"moe_reduce_sconv_add_r{dst_stream_row}_{dim}", build, nt)

# ***** 3. Q / K / V / R Prep + Short Convs + KV Cache Writes *****

@functools.cache
def q_prep(full:bool=False, heads:int=24, threshold:float=22.627416997969522):
  """24 cores (rows=8): q_ready[h] = l2clip(qkv_out[h] * q_scale[h], threshold) * (tau if full else 1)."""
  def build(qkv_out:UOp, q_scale:UOp, tau:UOp, q_out:UOp) -> UOp:
    h = core_id(heads)
    Q_in = tiles(qkv_out, QKV_BLOCKS_FULL // 2 if full else QKV_BLOCKS_SWA // 2, 1, rows=8)
    d_q = put(dst(1, at=0, rows=8, depth=1), put(l1(1, dtype=F32, rows=8), Q_in[h]))
    d_s = put(dst(1, at=1, rows=8, depth=1), put(l1(1, dtype=F32, rows=8), tiles(q_scale, heads, 1, rows=8)[h]))
    qs = put(d_q, sfpu(lambda q, s: q * s, d_q, d_s))
    sq = put(d_s, sfpu(lambda v: v * v, qs))
    ssq = put(d_s, dst_reduce(sq, Ops.ADD, d_s))
    if full:
      lt = put(l1(1, dtype=F32, rows=1), tiles(tau, 1, rows=1))
      out = put(qs, sfpu(lambda v, s, tv: v * (M.rsqrt(s + 1e-12) * threshold).minimum(1.0) * tv, qs, ssq, scalar(lt[0, 0, 0])))
    else:
      out = put(qs, sfpu(lambda v, s: v * (M.rsqrt(s + 1e-12) * threshold).minimum(1.0), qs, ssq))
    return tiles(q_out, heads, 1, rows=8)[h].store(put(l1(1, dtype=F32, rows=8), out))
  return kernel(f"q_prep_{'full' if full else 'swa'}", build, heads)

@functools.cache
def kv_sconv_cache(ctx:int, sliding:bool, is_v:bool, kvs:int=8, threshold:float=22.627416997969522, eps:float=1e-6):
  """8 cores (rows=8): read K or V directly from qkv_out, run 4-tap static (sliding) or dynamic (global) sconv,
  update 4-row conv ring, apply l2clip (K) or rms (V), write into kv_cache[kv, slot]."""
  full = not sliding
  qkv_t8 = QKV_V_T8 if is_v else QKV_K_T8
  dyn_row = QKV_VDYN_ROW if is_v else QKV_KDYN_ROW
  n_t8 = QKV_BLOCKS_FULL // 2 if full else QKV_BLOCKS_SWA // 2
  n_r1 = QKV_BLOCKS_FULL * 4 if full else QKV_BLOCKS_SWA * 4
  inv_scale = 1.0 / math.sqrt(5.0) if sliding else 1.0 / 3.0
  def build(qkv_out:UOp, ring:UOp, w:UOp, cache:UOp, pos:UOp) -> UOp:
    kv = core_id(kvs)
    Q8, R, W = tiles(qkv_out, n_t8, 1, rows=8), tiles(ring, 4, kvs, 1, rows=8), tiles(w, 4, kvs, 1, rows=8)
    lx = put(l1(1, dtype=F32, rows=8), Q8[qkv_t8 + kv])
    lr = [put(l1(1, dtype=F32, rows=8), R[(pos + (4 - k)) & 3, kv]) for k in (1, 2, 3)]
    x = put(dst(1, at=0, rows=8, depth=1), lx)
    r1 = put(dst(1, at=1, rows=8, depth=1), lr[0])
    r2 = put(dst(1, at=2, rows=8, depth=1), lr[1])
    r3 = put(dst(1, at=3, rows=8, depth=1), lr[2])
    w0 = put(dst(1, at=4, rows=8, depth=1), put(l1(1, dtype=F32, rows=8), W[0, kv]))
    w1 = put(dst(1, at=5, rows=8, depth=1), put(l1(1, dtype=F32, rows=8), W[1, kv]))
    w2 = put(dst(1, at=6, rows=8, depth=1), put(l1(1, dtype=F32, rows=8), W[2, kv]))
    w3 = put(dst(1, at=7, rows=8, depth=1), put(l1(1, dtype=F32, rows=8), W[3, kv]))
    if full:
      ld = put(l1(2, dtype=F32, rows=1), tiles(qkv_out, n_r1, rows=1)[dyn_row:dyn_row + 2])
      d0 = scalar(ld[kv // 4, 0, (kv % 4) * 4 + 0])
      d1 = scalar(ld[kv // 4, 0, (kv % 4) * 4 + 1])
      d2 = scalar(ld[kv // 4, 0, (kv % 4) * 4 + 2])
      d3 = scalar(ld[kv // 4, 0, (kv % 4) * 4 + 3])
      acc = put(w0, sfpu(lambda xv, wv, dv: xv * (wv + dv + 1.0), x, w0, d0))
      acc = put(acc, sfpu(lambda a, rv, wv, dv: a + rv * (wv + dv), acc, r1, w1, d1))
      acc = put(acc, sfpu(lambda a, rv, wv, dv: a + rv * (wv + dv), acc, r2, w2, d2))
      acc = put(acc, sfpu(lambda a, rv, wv, dv: (a + rv * (wv + dv)) * inv_scale, acc, r3, w3, d3))
    else:
      acc = put(w0, sfpu(lambda xv, wv: xv * (wv + 1.0), x, w0))
      acc = put(acc, sfpu(lambda a, rv, wv: a + rv * wv, acc, r1, w1))
      acc = put(acc, sfpu(lambda a, rv, wv: a + rv * wv, acc, r2, w2))
      acc = put(acc, sfpu(lambda a, rv, wv: (a + rv * wv) * inv_scale, acc, r3, w3))
    sq = put(r1, sfpu(lambda v: v * v, acc))
    ssq = put(r1, dst_reduce(sq, Ops.ADD, r1))
    if is_v:
      out = put(acc, sfpu(lambda v, s: v * M.rsqrt(s * (1.0 / 128.0) + eps), acc, ssq))
    else:
      out = put(acc, sfpu(lambda v, s: v * (M.rsqrt(s + 1e-12) * threshold).minimum(1.0), acc, ssq))
    slot = (pos & (ctx - 1)) if sliding else pos
    st_cache = tiles(cache, kvs, ctx, 1, rows=8)[kv, slot].store(put(l1(1, dtype=F32, rows=8), out))
    st_ring = R[pos & 3, kv].after(*lr).store(lx)
    return UOp.group(st_cache, st_ring)
  return kernel(f"{'v' if is_v else 'k'}_sconv_cache_{ctx}_{'swa' if sliding else 'full'}", build, kvs)

@functools.cache
def r_prep_rel(full:bool=False, heads:int=24, threshold:float=8.0):
  """24 cores: l2clip(r_raw[h] * r_scale[h], 8.0) * tau -> BF16 -> @ rel_proj[16, 4, 16, 16] -> rel[24, 1024]."""
  n_r1 = QKV_BLOCKS_FULL * 4 if full else QKV_BLOCKS_SWA * 4
  def build(qkv_out:UOp, r_scale:UOp, tau:UOp, rel_proj:UOp, rel_out:UOp) -> UOp:
    h = core_id(heads)
    d_r = put(dst(1, at=0, rows=1, depth=1), put(l1(1, dtype=F32, rows=1), tiles(qkv_out, n_r1, 1, rows=1)[QKV_R_ROW + h]))
    d_s = put(dst(1, at=1, rows=1, depth=1), put(l1(1, dtype=F32, rows=1), tiles(r_scale, heads, 1, rows=1)[h]))
    rv = put(d_r, sfpu(lambda a, b: a * b, d_r, d_s))
    sq = put(d_s, sfpu(lambda v: v * v, rv))
    ssq = put(d_s, dst_reduce(sq, Ops.ADD, d_s))
    if full:
      lt = put(l1(1, dtype=F32, rows=1), tiles(tau, 1, rows=1))
      r_clip = put(rv, sfpu(lambda v, s, tv: v * (M.rsqrt(s + 1e-12) * threshold).minimum(1.0) * tv, rv, ssq, scalar(lt[0, 0, 0])))
    else:
      r_clip = put(rv, sfpu(lambda v, s: v * (M.rsqrt(s + 1e-12) * threshold).minimum(1.0), rv, ssq))
    l_rb = put(l1(1, dtype=BF16, rows=1), r_clip)
    nb = UOp.range(16, 0)
    lp = put(l1(4, dtype=BF16, depth=2), tiles(rel_proj, 16, 4, dtype=BF16)[nb])
    acc = dst(4, at=2, rows=1, depth=1)
    z = acc.after(nb, l_rb).store(UOp.const(0.0, F32).expand(acc.shape))
    out = put(acc.after(z), mvmul(lp, l_rb[0], acc.after(z)))
    return tiles(rel_out, heads, 16, 4, rows=1)[h, nb].store(put(l1(4, dtype=F32, depth=2, rows=1), out)).end(nb)
  return kernel(f"r_prep_rel_{'full' if full else 'swa'}", build, heads)

# ***** 4. Online-Softmax Attention (reads sink & gate straight from qkv_out!) *****

@functools.cache
def attend(ctx:int, sliding:bool, heads:int=24, kvs:int=8, extent:int=1024):
  """24 cores (rows=8): online softmax attention reading sink & gate directly from qkv_out."""
  full = not sliding
  n_t8 = QKV_BLOCKS_FULL // 2 if full else QKV_BLOCKS_SWA // 2
  n_r1 = QKV_BLOCKS_FULL * 4 if full else QKV_BLOCKS_SWA * 4
  def build(q:UOp, k:UOp, v:UOp, rel:UOp, qkv_out:UOp, y:UOp, pos:UOp) -> UOp:
    h = core_id(heads)
    def one(at:int) -> UOp: return dst(1, at=at, rows=8, depth=1)
    last = pos.minimum(extent - 1) if sliding else pos
    i = UOp.range(last + 1, 0)
    back = last - i
    slot = (pos + ctx - back) % ctx if sliding else i
    lr = put(l1(extent // 256, dtype=F32), tiles(rel, heads, extent // 256)[h])
    ls = put(l1(2, dtype=F32, rows=1), tiles(qkv_out, n_r1, rows=1)[QKV_SINK_ROW:QKV_SINK_ROW + 2])
    qd = put(one(0), put(l1(1, dtype=F32, rows=8), tiles(q, heads, 1, rows=8)[h]))
    m, l, o = one(1), one(2), one(3)
    m0 = put(m, sfpu(lambda s: s, scalar(ls[h // 16, 0, h % 16]), like=m))
    l0, o0 = put(l, sfpu(lambda: 1.0, like=l)), put(o, sfpu(lambda: 0.0, like=o))
    mi, li, oi = m.after(m0, l0, o0, i), l.after(m0, l0, o0, i), o.after(m0, l0, o0, i)
    kd = put(one(4), put(l1(1, dtype=F32, rows=8, depth=4), tiles(k, kvs, ctx, 1, rows=8)[h // (heads // kvs), slot]).after(i))
    vd = put(one(5), put(l1(1, dtype=F32, rows=8, depth=4), tiles(v, kvs, ctx, 1, rows=8)[h // (heads // kvs), slot]).after(i))
    dot = put(kd, dst_reduce(put(kd, sfpu(lambda a, b: a * b, qd, kd)), Ops.ADD, kd))
    near = (back < extent).where(back, 0)
    sc = put(kd, sfpu(lambda d, b, far: d * 128**-0.5 + far.ne(0).where(0.0, b), dot, scalar(lr[near // 256, near // 16 % 16, near % 16]),
                      (back < extent).where(0, 1)))
    a = put(one(6), sfpu(lambda mv, s: M.exp(mv - mv.maximum(s)), mi, sc))
    b = put(one(7), sfpu(lambda mv, s: M.exp(s - mv.maximum(s)), mi, sc))
    on = put(o, sfpu(lambda ov, vv, av, bv: ov * av + vv * bv, oi, vd, a, b))
    ln = put(l, sfpu(lambda lv, av, bv: lv * av + bv, li, a, b))
    done = m.store(sfpu(lambda mv, s: mv.maximum(s), mi.after(a, b, on, ln), sc)).end(i)
    g = put(qd, put(l1(1, dtype=F32, rows=8), tiles(qkv_out, n_t8, 1, rows=8)[24 + h]).after(done))
    g = put(qd, sfpu(M.sigmoid, g))
    out = put(o, sfpu(lambda ov, lv, gv: ov * M.recip(lv) * gv, o.after(done), l.after(done), g))
    return tiles(y, heads, 1, rows=8, dtype=BF16)[h].store(put(l1(1, dtype=BF16, rows=8), out))
  return kernel(f"attend_{ctx}_{'swa' if sliding else 'full'}", build, heads)

# ***** 5. Post-Attention Static SConv + Residual + Stream Write *****

@functools.cache
def attn_sconv_res(is_boundary:bool, dst_stream_row:int, dim:int=2304):
  """9 cores: 4-tap static sconv on o_raw -> a_conv, residual = a_conv (+ cur_x if not boundary), write streams[dst_stream_row]."""
  nt = dim // 256
  inv_s5 = 1.0 / math.sqrt(5.0)
  def build(o_raw:UOp, ring:UOp, w:UOp, cur_x:UOp, a_conv:UOp, res_out:UOp, streams:UOp, pos:UOp) -> UOp:
    t = core_id(nt)
    R, W = tiles(ring, 4, nt, 1), tiles(w, 4, nt, 1)
    lx = put(l1(1, dtype=F32), tiles(o_raw, nt, 1)[t])
    lr = [put(l1(1, dtype=F32), R[(pos + (4 - k)) & 3, t]) for k in (1, 2, 3)]
    x = put(dst(1, at=0, depth=1), lx)
    r1 = put(dst(1, at=1, depth=1), lr[0])
    r2 = put(dst(1, at=2, depth=1), lr[1])
    r3 = put(dst(1, at=3, depth=1), lr[2])
    w0 = put(dst(1, at=4, depth=1), put(l1(1, dtype=F32), W[0, t]))
    w1 = put(dst(1, at=5, depth=1), put(l1(1, dtype=F32), W[1, t]))
    w2 = put(dst(1, at=6, depth=1), put(l1(1, dtype=F32), W[2, t]))
    w3 = put(dst(1, at=7, depth=1), put(l1(1, dtype=F32), W[3, t]))
    acc = put(w0, sfpu(lambda xv, wv: xv * (wv + 1.0), x, w0))
    acc = put(acc, sfpu(lambda a, rv, wv: a + rv * wv, acc, r1, w1))
    acc = put(acc, sfpu(lambda a, rv, wv: a + rv * wv, acc, r2, w2))
    acc = put(acc, sfpu(lambda a, rv, wv: (a + rv * wv) * inv_s5, acc, r3, w3))
    la = put(l1(1, dtype=F32), acc)
    st_a = tiles(a_conv, nt, 1)[t].store(la)
    st_ring = R[pos & 3, t].after(*lr).store(lx)
    if is_boundary:
      st_res = tiles(res_out, nt, 1)[t].store(la)
      st_str = tiles(streams, 5, nt, 1)[dst_stream_row, t].store(la)
    else:
      cx = put(dst(1, at=1, depth=1), put(l1(1, dtype=F32), tiles(cur_x, nt, 1)[t]).after(acc))
      rr = put(acc, sfpu(lambda a, b: a + b, acc, cx))
      lo = put(l1(1, dtype=F32), rr)
      st_res = tiles(res_out, nt, 1)[t].store(lo)
      st_str = tiles(streams, 5, nt, 1)[dst_stream_row, t].store(lo)
    return UOp.group(st_a, st_ring, st_res, st_str)
  return kernel(f"attn_sconv_res_b{int(is_boundary)}_r{dst_stream_row}_{dim}", build, nt)

# ***** 6. RMSNorm, Block Attention Residual Mix, Loop Controllers, Copy *****

@functools.cache
def rms_norm(dim:int=2304, out_bf16:bool=True, n_rows:int=1, eps:float=1e-6):
  """n_rows cores: weighted RMSNorm of x[n_rows, dim] * gamma[n_rows, dim] -> out[n_rows, dim] (bf16 or f32)."""
  nt = dim // 256
  out_dt = BF16 if out_bf16 else F32
  def build(x:UOp, gamma:UOp, out:UOp) -> UOp:
    r = core_id(n_rows)
    lx = put(l1(nt, 1, dtype=F32), tiles(x, n_rows, nt, 1)[r])
    lg = put(l1(nt, 1, dtype=F32), tiles(gamma, n_rows, nt, 1)[r])
    acc = dst(1, at=0, depth=1)
    t0 = UOp.range(nt, 0)
    a0 = put(acc, sfpu(lambda: 0.0, like=acc))
    xt0 = put(dst(1, at=1, depth=1), lx[t0].after(a0))
    st0 = acc.after(a0, t0).store(sfpu(lambda a, v: a + v * v, acc.after(a0, t0), xt0)).end(t0)
    inv = put(acc, sfpu(lambda s: M.rsqrt(s * (1.0 / dim) + eps), put(acc, dst_reduce(acc.after(st0), Ops.ADD, acc))))
    t1 = UOp.range(nt, 1)
    xt1 = put(dst(1, at=1, depth=1), lx[t1].after(inv))
    gt1 = put(dst(1, at=2, depth=1), lg[t1].after(inv))
    y = put(xt1, sfpu(lambda xv, iv, gv: xv * iv * gv, xt1, inv, gt1))
    lo = l1(nt, 1, dtype=out_dt)
    pk = lo[t1].store(y).end(t1)
    return tiles(out, n_rows, nt, 1, dtype=out_dt)[r].store(lo.after(pk))
  return kernel(f"rms_norm_{n_rows}x{dim}_{'bf16' if out_bf16 else 'f32'}", build, n_rows)

@functools.cache
def attn_res_mix(n_s:int, n_q:int, dim:int=2304, out_bf16:bool=False, n_streams:int=5, n_out:int|None=None, eps:float=1e-6):
  """n_q cores: block attention residual mix over n_s streams -> out[n_q, dim].
  If out_bf16=True, also fuses final weighted RMSNorm with gamma[n_q, dim] -> BF16."""
  nt = dim // 256
  n_out_ = n_q if n_out is None else n_out
  inv_sqrt_d = 1.0 / math.sqrt(dim)
  def build(*params:UOp) -> UOp:
    if out_bf16: streams, queries, gamma, out = params
    else: streams, queries, out = params
    q = core_id(n_q)
    S_in = tiles(streams, n_streams, nt, 1)
    lq = put(l1(nt, 1, dtype=F32), tiles(queries, n_q, nt, 1)[q])
    lns = l1(n_s, nt, 1, dtype=F32)
    lraw = l1(nt, 1, dtype=F32)
    dots = dst(1, at=0, depth=1)
    dots0 = put(dots, sfpu(lambda: -1e30, like=dots))

    s_i = UOp.range(n_s, 0)
    rd = lraw.after(dots0, s_i).store(S_in[s_i])
    sr = lraw.after(rd)
    ssq = dst(1, at=1, depth=1)
    ssq0 = put(ssq.after(s_i, rd), sfpu(lambda: 0.0, like=ssq))
    t0 = UOp.range(nt, 1)
    x0 = put(dst(1, at=2, depth=1), sr[t0].after(ssq0))
    st_ssq = ssq.after(ssq0, t0).store(sfpu(lambda a, v: a + v * v, ssq.after(ssq0, t0), x0)).end(t0)
    inv_rms = put(ssq, sfpu(lambda v: M.rsqrt(v * (1.0 / dim) + eps), put(ssq, dst_reduce(ssq.after(st_ssq), Ops.ADD, ssq))))
    dot = dst(1, at=2, depth=1)
    dot0 = put(dot.after(inv_rms), sfpu(lambda: 0.0, like=dot))
    t1 = UOp.range(nt, 2)
    x1 = put(dst(1, at=3, depth=1), sr[t1].after(dot0))
    qv = put(dst(1, at=4, depth=1), lq[t1].after(dot0))
    ns_t = put(x1, sfpu(lambda xv, iv: xv * iv, x1, inv_rms))
    pk_ns = lns[s_i, t1].store(ns_t)
    st_dot = dot.after(dot0, t1).store(sfpu(lambda a, nv, q_: a + nv * q_ * inv_sqrt_d, dot.after(dot0, t1), ns_t.after(pk_ns), qv)).end(t1)
    dot_sc = put(dot, dst_reduce(dot.after(st_dot), Ops.ADD, dot))
    st_dots = dots.after(dots0, s_i).store(sfpu(lambda old, sc, si: L.lane().eq(si).where(sc, old),
                                                dots.after(dots0, s_i), dot_sc, s_i)).end(s_i)

    d1 = dst(1, at=1, depth=1)
    mx = put(d1, dst_reduce(dots.after(st_dots), Ops.MAX, d1))
    ex = put(dots, sfpu(lambda d, m: (L.lane() < n_s).where(M.exp(d - m), 0.0), dots.after(st_dots), mx))
    lsum = put(d1, dst_reduce(ex, Ops.ADD, d1))
    w_d = put(dots, sfpu(lambda e, s: e * M.recip(s), ex, lsum))
    lw = put(l1(1, dtype=F32), w_d)

    l_comb = l1(nt, 1, dtype=F32)
    t2 = UOp.range(nt, 3)
    oa = dst(1, at=1, depth=1)
    oa0 = put(oa.after(lw, t2), sfpu(lambda: 0.0, like=oa))
    s2 = UOp.range(n_s, 4)
    ns2 = put(dst(1, at=2, depth=1), lns.after(st_dots)[s2, t2].after(oa0))
    st_c = oa.after(oa0, s2).store(sfpu(lambda a, v, ws: a + v * ws, oa.after(oa0, s2), ns2, scalar(lw[0, 0, s2]))).end(s2)
    pk_c = l_comb[t2].store(oa.after(st_c)).end(t2)
    if not out_bf16:
      return tiles(out, n_out_, nt, 1)[q].store(l_comb.after(pk_c))

    lg = put(l1(nt, 1, dtype=F32), tiles(gamma, n_q, nt, 1)[q].after(pk_c))
    lc = l_comb.after(pk_c)
    acc = dst(1, at=0, depth=1)
    a0 = put(acc.after(pk_c), sfpu(lambda: 0.0, like=acc))
    t3 = UOp.range(nt, 5)
    xt3 = put(dst(1, at=1, depth=1), lc[t3].after(a0))
    st3 = acc.after(a0, t3).store(sfpu(lambda a, v: a + v * v, acc.after(a0, t3), xt3)).end(t3)
    inv = put(acc, sfpu(lambda s: M.rsqrt(s * (1.0 / dim) + eps), put(acc, dst_reduce(acc.after(st3), Ops.ADD, acc))))
    t4 = UOp.range(nt, 6)
    xt4 = put(dst(1, at=1, depth=1), lc[t4].after(inv))
    gt4 = put(dst(1, at=2, depth=1), lg[t4].after(inv))
    y = put(xt4, sfpu(lambda xv, iv, gv: xv * iv * gv, xt4, inv, gt4))
    lo = l1(nt, 1, dtype=BF16)
    pk_o = lo[t4].store(y).end(t4)
    return tiles(out, n_out_, nt, 1, dtype=BF16)[q].store(lo.after(pk_o))
  return kernel(f"attn_res_mix_s{n_s}_q{n_q}_ns{n_streams}_no{n_out_}_{'bf16' if out_bf16 else 'f32'}", build, n_q)

@functools.cache
def rms_concat2_multi(h_rows:tuple[int, ...], m_rows:tuple[int, ...], n_h:int=3, n_m:int=4, dim:int=2304, eps:float=1e-6):
  """len(h_rows)*2 cores: each pair of cores normalizes h[h_rows[j]] and m[m_rows[j]] -> out[j, 2*dim] bf16."""
  nt = dim // 256
  n_c = len(h_rows)
  def build(h_buf:UOp, m_buf:UOp, out:UOp) -> UOp:
    c = core_id(n_c * 2)
    j, side = c // 2, c % 2
    hr: UOp = UOp.const(h_rows[0], dtypes.int)
    mr: UOp = UOp.const(m_rows[0], dtypes.int)
    for idx in range(1, n_c):
      hr = j.eq(idx).where(h_rows[idx], hr)
      mr = j.eq(idx).where(m_rows[idx], mr)
    H, M_ = tiles(h_buf, n_h, nt, 1), tiles(m_buf, n_m, nt, 1)
    lx = l1(nt, 1, dtype=F32)
    g0 = when(side.eq(0), slot=10)
    rd0 = lx.after(g0).store(H[hr]).end(g0)
    g1 = when(side.eq(1), slot=11)
    rd1 = lx.after(g1).store(M_[mr]).end(g1)
    lxr = lx.after(rd0, rd1)
    acc = dst(1, at=0, depth=1)
    a0 = put(acc, sfpu(lambda: 0.0, like=acc))
    t0 = UOp.range(nt, 0)
    xt0 = put(dst(1, at=1, depth=1), lxr[t0].after(a0))
    st0 = acc.after(a0, t0).store(sfpu(lambda a, v: a + v * v, acc.after(a0, t0), xt0)).end(t0)
    inv = put(acc, sfpu(lambda s: M.rsqrt(s * (1.0 / dim) + eps), put(acc, dst_reduce(acc.after(st0), Ops.ADD, acc))))
    t1 = UOp.range(nt, 1)
    xt1 = put(dst(1, at=1, depth=1), lxr[t1].after(inv))
    y = put(xt1, sfpu(lambda xv, iv: xv * iv, xt1, inv))
    lo = l1(nt, 1, dtype=BF16)
    pk = lo[t1].store(y).end(t1)
    return tiles(out, n_c, 2, nt, 1, dtype=BF16)[j, side].store(lo.after(pk))
  return kernel(f"rms_concat2_{n_c}_{dim}", build, n_c * 2)

@functools.cache
def msg_gate_apply(h_rows:tuple[int, ...]=(0,), m_rows:tuple[int, ...]=(0,), n_h:int=1, n_m:int=1, dim:int=2304):
  """len(h_rows)*9 cores: out[j] = (1 - tanh(f[j])) * h[h_rows[j]] + tanh(g[j]) * m[m_rows[j]]."""
  nt = dim // 256
  n_c = len(h_rows)
  def build(h:UOp, m:UOp, f:UOp, g:UOp, out:UOp) -> UOp:
    c = core_id(n_c * nt)
    j, t = c // nt, c % nt
    hr: UOp = UOp.const(h_rows[0], dtypes.int)
    mr: UOp = UOp.const(m_rows[0], dtypes.int)
    for idx in range(1, n_c):
      hr = j.eq(idx).where(h_rows[idx], hr)
      mr = j.eq(idx).where(m_rows[idx], mr)
    dh = put(dst(1, at=0, depth=1), put(l1(1, dtype=F32), tiles(h, n_h, nt, 1)[hr, t]))
    dm = put(dst(1, at=1, depth=1), put(l1(1, dtype=F32), tiles(m, n_m, nt, 1)[mr, t]))
    df = put(dst(1, at=2, depth=1), put(l1(1, dtype=F32), tiles(f, n_c, nt, 1)[j, t]))
    dg = put(dst(1, at=3, depth=1), put(l1(1, dtype=F32), tiles(g, n_c, nt, 1)[j, t]))
    df = put(df, sfpu(M.tanh, df))
    dg = put(dg, sfpu(M.tanh, dg))
    y = put(dh, sfpu(lambda hv, mv, fv, gv: (1.0 - fv) * hv + gv * mv, dh, dm, df, dg))
    return tiles(out, n_c, nt, 1)[j, t].store(put(l1(1, dtype=F32), y))
  return kernel(f"msg_gate_apply_{n_c}_{dim}", build, n_c * nt)

@functools.cache
def copy_row(dim:int=2304, src_row:int=0, dst_row:int=0, n_src:int=5, n_dst:int=5):
  """9 cores: copy src[src_row] -> dst[dst_row] (f32)."""
  nt = dim // 256
  def build(src:UOp, dst_buf:UOp) -> UOp:
    t = core_id(nt)
    lx = put(l1(1, dtype=F32), tiles(src, n_src, nt, 1)[src_row, t])
    return tiles(dst_buf, n_dst, nt, 1)[dst_row, t].store(lx)
  return kernel(f"copy_row_{dim}_s{src_row}_d{dst_row}_{n_src}_{n_dst}", build, nt)

# =============================================================================
# Section 2: Model Runner, Weight Repacking, KV/Conv Caches
# =============================================================================

def _tt_f32(arr:np.ndarray) -> Tensor: return Tensor(np.ascontiguousarray(arr, np.float32).ravel(), device="TT").realize()
def _tt_i32(arr:np.ndarray) -> Tensor: return Tensor(np.ascontiguousarray(arr, np.int32).ravel(), device="TT").realize()
def _tt_u16(arr:np.ndarray) -> Tensor: return Tensor(np.ascontiguousarray(arr, np.uint16).ravel(), device="TT").realize()
def _tt_u8(arr:np.ndarray) -> Tensor: return Tensor(np.ascontiguousarray(arr).view(np.uint8).ravel(), device="TT").realize()
def _zeros_f32(n:int) -> Tensor: return _tt_f32(np.zeros(n, np.float32))
def _zeros_i32(n:int) -> Tensor: return _tt_i32(np.zeros(n, np.int32))
def _zeros_u16(n:int) -> Tensor: return _tt_u16(np.zeros(n, np.uint16))

def _bf16_u16(t:torch.Tensor) -> np.ndarray:
  return (t if t.dtype is torch.bfloat16 else t.to(torch.bfloat16)).view(torch.uint16).numpy()
def _f32_np(t:torch.Tensor) -> np.ndarray: return t.float().numpy()
def _bf16_to_f32(t:Tensor) -> np.ndarray:
  return (t.numpy().view(np.uint16).astype(np.uint32) << 16).view(np.float32)

def repack_bf16(w_u16:np.ndarray, faces:int=4) -> np.ndarray:
  """[N, K] bf16 (uint16) -> [N_pad // (16*faces), K//16, faces, 16(k), 16(n)] uint16."""
  n, k = w_u16.shape
  assert k % 16 == 0
  pad = (-n) % (16 * faces)
  if pad: w_u16 = np.pad(w_u16, ((0, pad), (0, 0)))
  return np.ascontiguousarray(w_u16.reshape(-1, faces, 16, k // 16, 16).transpose(0, 3, 1, 4, 2))

def _repack_rel_proj(proj_u16:np.ndarray) -> np.ndarray:
  """[16, 1024] bf16 -> [16(nb), 4(faces), 16(k), 16(n)] uint16."""
  assert proj_u16.shape == (16, 1024)
  return np.ascontiguousarray(proj_u16.reshape(16, 16, 4, 16).transpose(1, 2, 0, 3))

@dataclass
class LayerCache:
  k: Tensor     # [8, max_ctx, 128] f32
  v: Tensor     # [8, max_ctx, 128] f32
  kc: Tensor    # [4, 1024] f32
  vc: Tensor    # [4, 1024] f32
  ac: Tensor    # [4, 2304] f32
  mc: Tensor    # [4, 2304] f32
  max_ctx: int

@dataclass
class Scratch:
  streams: Tensor       # [5, 2304] f32
  pre_streams: Tensor   # [2, 2304] f32
  prev_streams: Tensor  # [2, 2304] f32
  cur_x: Tensor         # [2304] f32
  mixed_qkv: Tensor     # [3, 2304] f32
  messages: Tensor      # [4, 2304] f32
  mixed_mlp: Tensor     # [2304] f32
  x_single_bf16: Tensor # [2304] bf16 (u16)
  x_qkv_bf16: Tensor    # [3, 2304] bf16 (u16)
  hn_bf16: Tensor       # [2304] bf16 (u16)
  ctrl_hm3: Tensor      # [3, 4608] bf16 (u16)
  ctrl_g3: Tensor       # [3, 64] bf16 (u16)
  ctrl_f3: Tensor       # [3, 2304] f32
  ctrl_gn3: Tensor      # [3, 2304] f32
  ctrl_out3: Tensor     # [3, 2304] f32
  ctrl_hm1: Tensor      # [4608] bf16 (u16)
  ctrl_g1: Tensor       # [64] bf16 (u16)
  ctrl_f1: Tensor       # [2304] f32
  ctrl_gn1: Tensor      # [2304] f32
  ctrl_out1: Tensor     # [2304] f32
  qkv_out_swa: Tensor   # [QKV_LEN_SWA] f32
  qkv_out: Tensor       # [QKV_LEN_FULL] f32
  q_ready: Tensor       # [3072] f32
  rel: Tensor           # [24, 1024] f32
  attn_bf16: Tensor     # [3072] bf16 (u16)
  o_raw: Tensor         # [2304] f32
  a_conv: Tensor        # [2304] f32
  residual: Tensor      # [2304] f32
  router_logits: Tensor # [128] f32
  expert_ids: Tensor    # [16] i32 (first 8 valid)
  expert_wts: Tensor    # [16] f32 (first 8 valid)
  moe_act: Tensor       # [8, 1152] bf16 (u16)
  moe_parts: Tensor     # [3, 2304] f32
  moe_raw: Tensor       # [2304] f32
  final_h: Tensor       # [2304] bf16 (u16)
  logits: Tensor        # [200064] f32

  @staticmethod
  def alloc() -> "Scratch":
    return Scratch(
      streams=_zeros_f32(5 * 2304), pre_streams=_zeros_f32(2 * 2304), prev_streams=_zeros_f32(2 * 2304),
      cur_x=_zeros_f32(2304), mixed_qkv=_zeros_f32(3 * 2304), messages=_zeros_f32(4 * 2304),
      mixed_mlp=_zeros_f32(2304), x_single_bf16=_zeros_u16(2304), x_qkv_bf16=_zeros_u16(3 * 2304), hn_bf16=_zeros_u16(2304),
      ctrl_hm3=_zeros_u16(3 * 4608), ctrl_g3=_zeros_u16(3 * 64), ctrl_f3=_zeros_f32(3 * 2304),
      ctrl_gn3=_zeros_f32(3 * 2304), ctrl_out3=_zeros_f32(3 * 2304),
      ctrl_hm1=_zeros_u16(4608), ctrl_g1=_zeros_u16(64), ctrl_f1=_zeros_f32(2304),
      ctrl_gn1=_zeros_f32(2304), ctrl_out1=_zeros_f32(2304),
      qkv_out_swa=_zeros_f32(QKV_LEN_SWA), qkv_out=_zeros_f32(QKV_LEN_FULL), q_ready=_zeros_f32(3072), rel=_zeros_f32(24 * 1024),
      attn_bf16=_zeros_u16(3072), o_raw=_zeros_f32(2304), a_conv=_zeros_f32(2304),
      residual=_zeros_f32(2304), router_logits=_zeros_f32(128), expert_ids=_zeros_i32(16),
      expert_wts=_zeros_f32(16), moe_act=_zeros_u16(8 * 1152), moe_parts=_zeros_f32(3 * 2304),
      moe_raw=_zeros_f32(2304), final_h=_zeros_u16(2304), logits=_zeros_f32(200064),
    )

class Inkling2Mini:
  def __init__(self, weights_path:Path=DEFAULT_WEIGHTS, config_path:Path=DEFAULT_CONFIG,
               max_ctx:int=2048, layers_to_load:list[int]|None=None, load_lm_head:bool=True):
    self.cfg = json.loads(config_path.read_text())["text_config"]
    self.D = self.cfg["hidden_size"]
    self.H = self.cfg["num_attention_heads"]
    self.KV = self.cfg["num_key_value_heads"]
    self.HD = self.cfg["head_dim"]
    self.n_layers = self.cfg["num_hidden_layers"]
    lc = self.cfg["loop_config"]
    self.loop = range(lc["core_start"], lc["core_end"])
    self.passes = lc["num_passes"]
    self.block = self.cfg["n_layers_per_attn_res_block"]
    self.sliding = [i in self.cfg["local_layer_ids"] for i in range(self.n_layers)]
    self.window = self.cfg["sliding_window_size"]
    self.unpadded_vocab = self.cfg["unpadded_vocab_size"]
    self.max_ctx = max_ctx
    self.pos_var = Variable("pos", 0, max_ctx - 1)

    layer_ids = list(range(self.n_layers)) if layers_to_load is None else list(layers_to_load)
    t0 = time.perf_counter()
    self._f = safe_open(str(weights_path), framework="pt")
    self.embed_slice = self._f.get_slice("model.llm.embed.weight")
    self.embed_norm = _tt_f32(_f32_np(self._f.get_tensor("model.llm.embed_norm.weight")))
    self.norm = _tt_f32(_f32_np(self._f.get_tensor("model.llm.norm.weight")))
    self.output_query = _tt_f32(_f32_np(self._f.get_tensor("model.llm.attn_res.output_query")))

    q_cp = _f32_np(self._f.get_tensor("model.llm.middle_cycle_cross_pass_queries")).reshape(-1, 2, self.D)
    kv_cp = _f32_np(self._f.get_tensor("model.llm.middle_cycle_cross_pass_kv_queries")).reshape(-1, 2, self.D)
    msg_q = np.concatenate([q_cp[:, :1], kv_cp, q_cp[:, 1:]], axis=1)  # [12, 4, D]
    self.message_queries = [_tt_f32(msg_q[j]) for j in range(msg_q.shape[0])]

    if load_lm_head:
      unembed = _bf16_u16(self._f.get_tensor("model.llm.unembed.weight")[:self.unpadded_vocab])
      self.unembed = _tt_u16(repack_bf16(unembed, faces=4))
    else:
      self.unembed = None

    self.layers: dict[int, dict] = {i: self._load_layer(i) for i in layer_ids}
    self.s = Scratch.alloc()
    self.caches: dict[tuple[int, int], LayerCache] = {}
    self._step_jit = TinyJit(self._step_impl)
    self.reset()
    print(f"Loaded {len(layer_ids)} layers (+head={load_lm_head}) to TT DRAM in {time.perf_counter() - t0:.2f}s", flush=True)

  def _load_layer(self, i:int) -> dict:
    p = f"model.llm.layers.{i}."
    get = self._f.get_tensor
    layer: dict = {}
    wq = _bf16_u16(get(p + "attn.wq_du.weight"))
    gate = _bf16_u16(get(p + "attn.gate_attn.weight"))
    wr = _bf16_u16(get(p + "attn.wr_du.weight"))
    sink = _bf16_u16(get(p + "attn.attn_sink_proj.weight"))
    wk = _bf16_u16(get(p + "attn.wk_dv.weight"))
    wv = _bf16_u16(get(p + "attn.wv_dv.weight"))
    wo = _bf16_u16(get(p + "attn.wo_ud.weight"))

    # Pad sink to 2 blocks (128 f32) so K and V start at exact rows=8 tile boundaries (52 and 60)
    sink_pad = np.zeros((1, self.D // 16, 4, 16, 16), np.uint16)
    qkv_parts = [repack_bf16(wq, 4), repack_bf16(gate, 4), repack_bf16(wr, 4),
                 repack_bf16(sink, 4), sink_pad, repack_bf16(wk, 4), repack_bf16(wv, 4)]
    layer["wo"] = _tt_u16(repack_bf16(wo, faces=2))  # 72 blocks (2 faces/block) -> 72 cores!
    layer["q_scale"] = _tt_f32(_f32_np(get(p + "attn.q_l2_clip.scale")))
    layer["r_scale"] = _tt_f32(_f32_np(get(p + "attn.rel_l2_clip.scale")))
    layer["rel_proj"] = _tt_u16(_repack_rel_proj(_bf16_u16(get(p + "attn.rel_logits_proj.proj"))))

    layer["attn_conv"] = _tt_f32(_f32_np(get(p + "attn_sconv.weight"))[:, 0, ::-1].T)
    layer["mlp_conv"] = _tt_f32(_f32_np(get(p + "mlp_sconv.weight"))[:, 0, ::-1].T)
    layer["mlp_norm"] = _tt_f32(_f32_np(get(p + "mlp_norm.weight")))
    layer["router_w"] = _tt_u16(repack_bf16(_bf16_u16(get(p + "mlp.gate.weight")), faces=1))
    layer["router_b"] = _tt_f32(_f32_np(get(p + "mlp.gate.bias")))

    w13 = get(p + "mlp.experts.w13_weight").numpy()
    w2 = get(p + "mlp.experts.w2_weight").numpy()
    layer["bits"] = 8 if w13.shape[-1] == 1088 else 4
    layer["w13"], layer["w2"] = _tt_u8(w13), _tt_u8(w2)

    if self.sliding[i]:
      an = _f32_np(get(p + "attn_norm.weight"))
      layer["attn_norm"] = _tt_f32(an)
      layer["qkv_norms"] = _tt_f32(np.stack([an, an, an], axis=0))
      layer["k_conv"] = _tt_f32(_f32_np(get(p + "attn.k_sconv.weight"))[:, 0, ::-1].T)
      layer["v_conv"] = _tt_f32(_f32_np(get(p + "attn.v_sconv.weight"))[:, 0, ::-1].T)
    else:
      qkv_n = [_f32_np(get(p + f"{n}_input_norm.weight")) for n in "qkv"]
      layer["qkv_norms"] = _tt_f32(np.stack(qkv_n, axis=0))
      for n in "kv":
        layer[n + "_conv"] = _tt_f32(_f32_np(get(p + f"attn.{n}_sconv.static_w")))
        qkv_parts.append(repack_bf16(_bf16_u16(get(p + f"attn.{n}_sconv.weight_proj")), 4))
    layer["w_qkv"] = _tt_u16(np.concatenate(qkv_parts, axis=0))

    if i > 0: layer["attn_query"] = _tt_f32(_f32_np(get(f"model.llm.attn_res.attn_queries.{i - 1}")))
    layer["mlp_query"] = _tt_f32(_f32_np(get(f"model.llm.attn_res.mlp_queries.{i}")))

    if i in self.loop:
      dw_akv, fw_akv, gw_akv = [], [], []
      for n in ("attn", "k", "v", "mlp"):
        dw = repack_bf16(_bf16_u16(get(p + f"controllers.{n}.down_weight")), faces=1)
        fw = repack_bf16(_bf16_u16(get(p + f"controllers.{n}.forget_weight")), faces=4)
        gw = repack_bf16(_bf16_u16(get(p + f"controllers.{n}.gain_weight")), faces=4)
        if n == "mlp":
          layer["ctrl_mlp_down"], layer["ctrl_mlp_f"], layer["ctrl_mlp_g"] = _tt_u16(dw), _tt_u16(fw), _tt_u16(gw)
        else:
          dw_akv.append(dw); fw_akv.append(fw); gw_akv.append(gw)
      layer["ctrl_akv_down"] = _tt_u16(np.concatenate(dw_akv, axis=0))
      layer["ctrl_akv_f"] = _tt_u16(np.concatenate(fw_akv, axis=0))
      layer["ctrl_akv_g"] = _tt_u16(np.concatenate(gw_akv, axis=0))
    return layer

  def reset(self):
    self.caches.clear()
    self._step_jit.reset()
    if len(self.layers) == self.n_layers:
      for i in range(self.n_layers):
        for p in (range(self.passes) if i in self.loop else (0,)): self.get_cache(i, p)

  def get_cache(self, i:int, p:int) -> LayerCache:
    key = (i, p)
    if key not in self.caches:
      mc = self.window if self.sliding[i] else self.max_ctx
      self.caches[key] = LayerCache(
        k=_zeros_f32(self.KV * mc * self.HD), v=_zeros_f32(self.KV * mc * self.HD),
        kc=_zeros_f32(4 * self.KV * self.HD), vc=_zeros_f32(4 * self.KV * self.HD),
        ac=_zeros_f32(4 * self.D), mc=_zeros_f32(4 * self.D), max_ctx=mc,
      )
    return self.caches[key]

  def _apply_ctrl_akv(self, layer:dict, sliding:bool):
    s = self.s
    h_rows = (0, 0, 0) if sliding else (0, 1, 2)
    s.ctrl_hm3 = run_kernel(rms_concat2_multi(h_rows, (0, 1, 2), n_h=3, n_m=4, dim=self.D), s.mixed_qkv, s.messages, s.ctrl_hm3)[2]
    s.ctrl_g3 = run_kernel(gemv(12, 4608, faces=1, chunk=36, out=dtypes.bfloat16, x_map=((0, 0), (4, 1), (8, 2))),
                           s.ctrl_hm3, layer["ctrl_akv_down"], s.ctrl_g3)[2]
    s.ctrl_f3 = run_kernel(gemv(108, 64, faces=4, chunk=4, x_map=((0, 0), (36, 1), (72, 2))), s.ctrl_g3, layer["ctrl_akv_f"], s.ctrl_f3)[2]
    s.ctrl_gn3 = run_kernel(gemv(108, 64, faces=4, chunk=4, x_map=((0, 0), (36, 1), (72, 2))), s.ctrl_g3, layer["ctrl_akv_g"], s.ctrl_gn3)[2]
    s.ctrl_out3 = run_kernel(msg_gate_apply(h_rows, (0, 1, 2), n_h=3, n_m=4, dim=self.D),
                             s.mixed_qkv, s.messages, s.ctrl_f3, s.ctrl_gn3, s.ctrl_out3)[4]
    s.x_qkv_bf16 = run_kernel(rms_norm(self.D, out_bf16=True, n_rows=3), s.ctrl_out3, layer["qkv_norms"], s.x_qkv_bf16)[2]

  def _apply_ctrl_mlp(self, layer:dict):
    s = self.s
    s.ctrl_hm1 = run_kernel(rms_concat2_multi((0,), (3,), n_h=1, n_m=4, dim=self.D), s.mixed_mlp, s.messages, s.ctrl_hm1)[2]
    s.ctrl_g1 = run_kernel(gemv(4, 4608, faces=1, chunk=36, out=dtypes.bfloat16), s.ctrl_hm1, layer["ctrl_mlp_down"], s.ctrl_g1)[2]
    s.ctrl_f1 = run_kernel(gemv(36, 64, faces=4, chunk=4), s.ctrl_g1, layer["ctrl_mlp_f"], s.ctrl_f1)[2]
    s.ctrl_gn1 = run_kernel(gemv(36, 64, faces=4, chunk=4), s.ctrl_g1, layer["ctrl_mlp_g"], s.ctrl_gn1)[2]
    s.ctrl_out1 = run_kernel(msg_gate_apply((0,), (3,), n_h=1, n_m=4, dim=self.D),
                             s.mixed_mlp, s.messages, s.ctrl_f1, s.ctrl_gn1, s.ctrl_out1)[4]
    s.hn_bf16 = run_kernel(rms_norm(self.D, out_bf16=True, n_rows=1), s.ctrl_out1, layer["mlp_norm"], s.hn_bf16)[2]

  def run_layer(self, i:int, n_blocks:int, pos_v:UOp, tau_t:Tensor, p:int=0, has_messages:bool=False,
                capture:dict[str, np.ndarray]|None=None) -> int:
    layer, c, s = self.layers[i], self.get_cache(i, p), self.s
    sliding, full, is_boundary = self.sliding[i], not self.sliding[i], (i % self.block == 0)
    n_s = n_blocks + 1

    # 1. Attention mix + optional controllers + RMSNorm -> x_single_bf16 or x_qkv_bf16
    if sliding:
      if not has_messages:
        if i > 0:
          s.x_single_bf16 = run_kernel(attn_res_mix(n_s, 1, self.D, out_bf16=True), s.streams, layer["attn_query"], layer["attn_norm"], s.x_single_bf16)[3]
        else:
          s.x_single_bf16 = run_kernel(rms_norm(self.D, out_bf16=True, n_rows=1), s.cur_x, layer["attn_norm"], s.x_single_bf16)[2]
        x_map: tuple[tuple[int, int], ...] = ((0, 0),)
      else:
        s.mixed_qkv = run_kernel(attn_res_mix(n_s, 1, self.D, out_bf16=False, n_out=3), s.streams, layer["attn_query"], s.mixed_qkv)[2]
        self._apply_ctrl_akv(layer, sliding=True)
        x_map = ((0, 0), (104, 1), (120, 2))
    else:
      if not has_messages:
        s.x_qkv_bf16 = run_kernel(attn_res_mix(n_s, 3, self.D, out_bf16=True), s.streams, layer["attn_query"], layer["qkv_norms"], s.x_qkv_bf16)[3]
      else:
        s.mixed_qkv = run_kernel(attn_res_mix(n_s, 3, self.D, out_bf16=False), s.streams, layer["attn_query"], s.mixed_qkv)[2]
        self._apply_ctrl_akv(layer, sliding=False)
      x_map = ((0, 0), (104, 1), (120, 2), (136, 1), (137, 2))

    # 2. Single-launch 136/138-core Q/Gate/R/Sink/K/V/(K_dyn/V_dyn) projection
    qkv_blocks = QKV_BLOCKS_FULL if full else QKV_BLOCKS_SWA
    qkv_in = s.x_single_bf16 if len(x_map) == 1 else s.x_qkv_bf16
    if full:
      s.qkv_out = run_kernel(gemv(qkv_blocks, self.D, faces=4, chunk=36, x_map=x_map), qkv_in, layer["w_qkv"], s.qkv_out)[2]
      qkv_dst = s.qkv_out
    else:
      s.qkv_out_swa = run_kernel(gemv(qkv_blocks, self.D, faces=4, chunk=36, x_map=x_map), qkv_in, layer["w_qkv"], s.qkv_out_swa)[2]
      qkv_dst = s.qkv_out_swa

    # 3. Q prep, fused K/V sconv+cache write, R prep + rel_proj
    s.q_ready = run_kernel(q_prep(full), qkv_dst, layer["q_scale"], tau_t, s.q_ready)[3]
    c.kc, c.k = run_kernel(kv_sconv_cache(c.max_ctx, sliding, is_v=False), qkv_dst, c.kc, layer["k_conv"], c.k, pos_v)[1:4:2]
    c.vc, c.v = run_kernel(kv_sconv_cache(c.max_ctx, sliding, is_v=True), qkv_dst, c.vc, layer["v_conv"], c.v, pos_v)[1:4:2]
    s.rel = run_kernel(r_prep_rel(full), qkv_dst, layer["r_scale"], tau_t, layer["rel_proj"], s.rel)[4]

    # 4. Online-softmax attention
    s.attn_bf16 = run_kernel(attend(c.max_ctx, sliding), s.q_ready, c.k, c.v, s.rel, qkv_dst, s.attn_bf16, pos_v)[5]

    # 5. O-projection (72 cores) + post-attention sconv + residual + stream write
    s.o_raw = run_kernel(gemv(72, 3072, faces=2, chunk=32), s.attn_bf16, layer["wo"], s.o_raw)[2]
    new_n_blocks = n_blocks + 1 if is_boundary else n_blocks
    out_a = run_kernel(attn_sconv_res(is_boundary, new_n_blocks, self.D),
                       s.o_raw, c.ac, layer["attn_conv"], s.cur_x, s.a_conv, s.residual, s.streams, pos_v)
    c.ac, s.a_conv, s.residual, s.streams = out_a[1], out_a[4], out_a[5], out_a[6]

    if capture is not None:
      Tensor.realize(qkv_in, qkv_dst, s.q_ready, s.rel, s.attn_bf16, s.a_conv, c.k, c.v, c.kc, c.vc, c.ac)
      Device[Device.DEFAULT].synchronize()
      if len(x_map) == 1:
        x0 = _bf16_to_f32(s.x_single_bf16)
        capture["xq"] = capture["xk"] = capture["xv"] = x0
      else:
        x_all = _bf16_to_f32(s.x_qkv_bf16).reshape(3, self.D)
        capture["xq"], capture["xk"], capture["xv"] = x_all[0], x_all[1], x_all[2]
      qkv_np = qkv_dst.numpy()
      capture["q"] = s.q_ready.numpy().reshape(24, 128)
      capture["rel"] = s.rel.numpy().reshape(24, 1024)
      capture["sink"] = qkv_np[QKV_SINK_ROW * 16 : QKV_SINK_ROW * 16 + 24]
      capture["gate"] = 1.0 / (1.0 + np.exp(-qkv_np[3072:6144]))
      capture["attn"] = _bf16_to_f32(s.attn_bf16)
      capture["a"] = s.a_conv.numpy()

    # 6. MLP mix + optional controller + RMSNorm -> hn_bf16
    if not has_messages:
      s.hn_bf16 = run_kernel(attn_res_mix(new_n_blocks + 1, 1, self.D, out_bf16=True), s.streams, layer["mlp_query"], layer["mlp_norm"], s.hn_bf16)[3]
    else:
      s.mixed_mlp = run_kernel(attn_res_mix(new_n_blocks + 1, 1, self.D, out_bf16=False), s.streams, layer["mlp_query"], s.mixed_mlp)[2]
      self._apply_ctrl_mlp(layer)

    # 7. MoE: router -> top-8 -> BFP4/8 up -> 3-way BFP4/8 down -> fused reduce+sconv+residual+stream
    s.router_logits = run_kernel(gemv(8, self.D, faces=1, chunk=36), s.hn_bf16, layer["router_w"], s.router_logits)[2]
    _, _, s.expert_ids, s.expert_wts = run_kernel(moe_topk8(self.cfg["route_scale"]),
                                                  s.router_logits, layer["router_b"], s.expert_ids, s.expert_wts)
    s.moe_act = run_kernel(moe_up(layer["bits"]), s.hn_bf16, layer["w13"], s.expert_ids, s.expert_wts, s.moe_act)[4]
    s.moe_parts = run_kernel(moe_down(layer["bits"]), s.moe_act, layer["w2"], s.expert_ids, s.moe_parts)[3]
    out_m = run_kernel(moe_reduce_sconv_add(new_n_blocks, self.D),
                       s.moe_parts, c.mc, layer["mlp_conv"], s.residual, s.moe_raw, s.cur_x, s.streams, pos_v)
    c.mc, s.moe_raw, s.cur_x, s.streams = out_m[1], out_m[4], out_m[5], out_m[6]

    Tensor.realize(
      s.cur_x, s.streams, c.k, c.v, c.kc, c.vc, c.ac, c.mc, s.x_qkv_bf16, s.mixed_qkv, s.mixed_mlp,
      qkv_dst, s.q_ready, s.rel, s.attn_bf16, s.o_raw, s.a_conv, s.residual, s.hn_bf16, s.router_logits,
      s.expert_ids, s.expert_wts, s.moe_act, s.moe_parts, s.moe_raw,
      s.ctrl_hm3, s.ctrl_g3, s.ctrl_f3, s.ctrl_gn3, s.ctrl_out3, s.ctrl_hm1, s.ctrl_g1, s.ctrl_f1, s.ctrl_gn1, s.ctrl_out1,
    )
    if capture is not None:
      Device[Device.DEFAULT].synchronize()
      capture["hn"] = _bf16_to_f32(s.hn_bf16)
      capture["logits"] = s.router_logits.numpy()
      capture["ids"] = s.expert_ids.numpy()[:8]
      capture["weights"] = s.expert_wts.numpy()[:8]
      capture["moe"] = s.moe_raw.numpy()
      capture["out"] = s.cur_x.numpy()
    return new_n_blocks

  def _step_impl(self, emb_t:Tensor, pos_v:UOp, tau_t:Tensor) -> Tensor:
    s = self.s
    s.cur_x = run_kernel(rms_norm(self.D, out_bf16=False, n_rows=1), emb_t, self.embed_norm, s.cur_x)[2]
    s.streams = run_kernel(copy_row(self.D, src_row=0, dst_row=0, n_src=1, n_dst=5), s.cur_x, s.streams)[1]
    n_blocks = 0

    for i in range(self.loop.start):
      n_blocks = self.run_layer(i, n_blocks, pos_v, tau_t, p=0, has_messages=False)

    assert n_blocks == 1
    pre_n_blocks = n_blocks
    s.pre_streams = run_kernel(copy_row(self.D, src_row=0, dst_row=0, n_src=5, n_dst=2), s.streams, s.pre_streams)[1]
    s.pre_streams = run_kernel(copy_row(self.D, src_row=0, dst_row=1, n_src=1, n_dst=2), s.cur_x, s.pre_streams)[1]
    Tensor.realize(s.pre_streams)

    for i in self.loop:
      n_blocks = self.run_layer(i, n_blocks, pos_v, tau_t, p=0, has_messages=False)

    for p in range(1, self.passes):
      assert n_blocks == 3
      s.prev_streams = run_kernel(copy_row(self.D, src_row=2, dst_row=0, n_src=5, n_dst=2), s.streams, s.prev_streams)[1]
      s.prev_streams = run_kernel(copy_row(self.D, src_row=0, dst_row=1, n_src=1, n_dst=2), s.cur_x, s.prev_streams)[1]
      Tensor.realize(s.prev_streams)
      n_blocks = pre_n_blocks
      s.streams = run_kernel(copy_row(self.D, src_row=0, dst_row=0, n_src=2, n_dst=5), s.pre_streams, s.streams)[1]
      s.cur_x = run_kernel(copy_row(self.D, src_row=1, dst_row=0, n_src=2, n_dst=1), s.pre_streams, s.cur_x)[1]
      s.streams = run_kernel(copy_row(self.D, src_row=1, dst_row=1, n_src=2, n_dst=5), s.pre_streams, s.streams)[1]

      for j, i in enumerate(self.loop):
        s.messages = run_kernel(attn_res_mix(2, 4, self.D, out_bf16=False, n_streams=2),
                                s.prev_streams, self.message_queries[j], s.messages)[2]
        n_blocks = self.run_layer(i, n_blocks, pos_v, tau_t, p=p, has_messages=True)

    for i in range(self.loop.stop, self.n_layers):
      n_blocks = self.run_layer(i, n_blocks, pos_v, tau_t, p=0, has_messages=False)

    assert n_blocks == 4
    s.final_h = run_kernel(attn_res_mix(n_blocks + 1, 1, self.D, out_bf16=True), s.streams, self.output_query, self.norm, s.final_h)[3]
    assert self.unembed is not None
    cap = self.cfg["final_logit_softcapping"]
    s.logits = run_kernel(gemv(200064 // 64, self.D, faces=4, chunk=36, softcap=cap), s.final_h, self.unembed, s.logits)[2]
    return s.logits.realize()

  def step(self, token_id:int, pos:int, use_jit:bool=True) -> np.ndarray:
    emb_t = _tt_f32(_f32_np(self.embed_slice[token_id : token_id + 1][0]))
    tau_val = 1.0 + self.cfg["log_scaling_alpha"] * math.log(max((pos + 1) / self.cfg["log_scaling_n_floor"], 1.0))
    tau_t = _tt_f32(np.array([tau_val, *([0.0] * 15)], np.float32))
    pos_v = self.pos_var.bind(pos)
    logits_t = self._step_jit(emb_t, pos_v, tau_t) if use_jit else self._step_impl(emb_t, pos_v, tau_t)
    Device[Device.DEFAULT].synchronize()
    return logits_t.numpy()[:self.unpadded_vocab]

# =============================================================================
# Section 3: Golden Layer Validation, Tokenizer & Generation CLI
# =============================================================================

def _rel_err(a:np.ndarray, b:np.ndarray) -> float:
  a, b = a.astype(np.float64), b.astype(np.float64)
  denom = np.linalg.norm(b)
  return float(np.linalg.norm(a - b) / (denom if denom > 0 else 1.0))

def check_golden(model:Inkling2Mini, layer_idx:int, pass_idx:int, n_tokens:int=31):
  g = np.load(GOLDEN_DIR / f"{layer_idx}_{pass_idx}_decode.npz")
  streams = g["streams"]  # [N_s, T, D]
  has_msg = "messages" in g.files
  messages = g["messages"] if has_msg else None
  n_s, T, D = streams.shape
  n_blocks = n_s - 1
  T = min(T, n_tokens)

  model.reset()
  s = model.s
  errs: dict[str, list[float]] = {k: [] for k in ("xq", "xk", "xv", "q", "rel", "sink", "gate", "attn", "a", "hn", "logits", "weights", "moe", "out")}
  id_matches = id_total = 0

  t0 = time.perf_counter()
  for pos in range(T):
    for b in range(n_blocks):
      s.streams = run_kernel(copy_row(D, src_row=0, dst_row=b, n_src=1, n_dst=5), _tt_f32(streams[b, pos]), s.streams)[1]
    s.cur_x = _tt_f32(streams[n_blocks, pos])
    s.streams = run_kernel(copy_row(D, src_row=0, dst_row=n_blocks, n_src=1, n_dst=5), s.cur_x, s.streams)[1]
    if has_msg:
      assert messages is not None
      s.messages = _tt_f32(messages[:, pos])

    tau_val = 1.0 + model.cfg["log_scaling_alpha"] * math.log(max((pos + 1) / model.cfg["log_scaling_n_floor"], 1.0))
    tau_t = _tt_f32(np.array([tau_val, *([0.0] * 15)], np.float32))

    cap: dict[str, np.ndarray] = {}
    model.run_layer(layer_idx, n_blocks, model.pos_var.bind(pos), tau_t, p=pass_idx, has_messages=has_msg, capture=cap)

    for k in errs:
      if k == "weights":
        if np.array_equal(cap["ids"], g["ids"][pos]): errs[k].append(_rel_err(cap[k], g[k][pos]))
      else:
        errs[k].append(_rel_err(cap[k], g[k][pos]))
    id_matches += int(np.sum(np.isin(cap["ids"], g["ids"][pos])))
    id_total += 8

  dt = time.perf_counter() - t0
  print(f"\n=== Golden {layer_idx}_{pass_idx} ({T} tokens in {dt:.2f}s, {dt/T*1000:.1f} ms/tok) ===", flush=True)
  print(f"  expert set overlap: {id_matches}/{id_total} ({100*id_matches/id_total:.1f}%)", flush=True)
  for k, vs in errs.items():
    if vs: print(f"  {k:8s}: mean={np.mean(vs):.4e}  max={np.max(vs):.4e}  pos0={vs[0]:.4e}  last={vs[-1]:.4e}", flush=True)
  for k in ("xq", "xk", "xv", "q", "sink", "gate", "attn", "a", "hn", "logits"):
    assert np.mean(errs[k]) < 1.5e-2, f"Layer {layer_idx}_{pass_idx} stage {k} error too high: {np.mean(errs[k]):.4e}"
  assert np.mean(errs["out"]) < 1.2e-1, f"Layer {layer_idx}_{pass_idx} out error too high: {np.mean(errs['out']):.4e}"

def load_tokenizer(path:Path=TOKENIZER_DIR):
  import tiktoken
  ranks = {}
  for line in (path / "tiktoken/tokenizer.model").read_text().splitlines():
    if line:
      tok, rank = line.split()
      ranks[base64.b64decode(tok)] = int(rank)
  tc = json.loads((path / "tokenizer_config.json").read_text())
  special = {v["content"]: int(k) for k, v in tc["added_tokens_decoder"].items()}
  pat = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
  return tiktoken.Encoding(name="inkling2", pat_str=pat, mergeable_ranks=ranks, special_tokens=special)

def main():
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("--golden", action="store_true", help="validate layers 0_0, 1_0, 5_0, 6_1 against golden npz files")
  ap.add_argument("--prompt", default="The capital of France is")
  ap.add_argument("--tokens", type=int, default=None, help="tokens to generate (default 24) or golden steps (default 31)")
  ap.add_argument("--max-ctx", type=int, default=1024)
  ap.add_argument("--no-jit", action="store_true")
  args = ap.parse_args()

  if args.golden:
    n_tok = 31 if args.tokens is None else args.tokens
    model = Inkling2Mini(layers_to_load=[0, 1, 5, 6], load_lm_head=False, max_ctx=128)
    for li, pi in ((0, 0), (1, 0), (5, 0), (6, 1)):
      check_golden(model, li, pi, n_tokens=n_tok)
    Device[Device.DEFAULT].synchronize()
    print(f"\nALL 4 GOLDEN LAYERS (0_0, 1_0, 5_0, 6_1) PASSED ACROSS ALL {n_tok} TOKENS!")
    return

  n_tok = 24 if args.tokens is None else args.tokens
  enc = load_tokenizer()
  prompt_ids = enc.encode(args.prompt, allowed_special="all")
  print(f"Prompt ({len(prompt_ids)} tokens): {args.prompt!r}", flush=True)

  model = Inkling2Mini(weights_path=DEFAULT_WEIGHTS, config_path=DEFAULT_CONFIG, max_ctx=args.max_ctx)
  eos = model.cfg.get("eos_token_id", 200006)
  seq, gen_ids, jit_times = list(prompt_ids), [], []

  t_start = time.perf_counter()
  for pos in range(len(prompt_ids) + n_tok - 1):
    t0 = time.perf_counter()
    logits = model.step(seq[pos], pos, use_jit=not args.no_jit)
    dt = time.perf_counter() - t0
    if pos >= 2: jit_times.append(dt)
    if pos >= len(prompt_ids) - 1:
      nxt = int(np.argmax(logits))
      seq.append(nxt); gen_ids.append(nxt)
      top5 = np.argsort(-logits)[:5]
      top5_str = ", ".join(f"{enc.decode([int(k)])!r}({logits[k]:.2f})" for k in top5)
      print(f"  pos={pos:3d} ({dt*1000:6.2f} ms) -> {nxt:6d} {enc.decode([nxt])!r:14s} | top5: {top5_str}", flush=True)
      if nxt == eos: break
    else:
      print(f"  prefill pos={pos:3d} ({dt*1000:6.2f} ms) tok={seq[pos]} {enc.decode([seq[pos]])!r}", flush=True)

  if jit_times:
    med, mean = float(np.median(jit_times)), float(np.mean(jit_times))
    print(f"\nDecode speed (pos>=2, n={len(jit_times)}): median={med*1000:.2f} ms/tok ({1/med:.2f} tok/s), mean={mean*1000:.2f} ms/tok ({1/mean:.2f} tok/s)")
  print(f"Generated ({len(gen_ids)} tokens in {time.perf_counter() - t_start:.2f}s):\n{enc.decode(gen_ids)}")

if __name__ == "__main__": main()
