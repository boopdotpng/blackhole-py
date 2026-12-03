"""High-throughput multi-panel (M = 32*P, P >= 8 -> M >= 256) prefill kernels for Inkling 2 Mini on Blackhole.

All activations use panel-major layout [P, CT, 1024] (standard 32x32 tiles).
Dense projections reuse each DRAM weight fetch across PB = 8 panels simultaneously in FP32 Dst (keep_a=True),
Attention uses 32-token-per-head single-pass online FlashAttention with exact relative position bias and fused gate,
and MoE uses token-bucketed grouped GEMM (14 experts in parallel, 1 expert per worker column, channel-major scatter).
"""
from __future__ import annotations

import math
import numpy as np
import tinybh as bh
try:
  from . import collectives
except ImportError:
  import collectives
from tinybh import Cmp, dtypes

try:
  from . import inkling as _ink
except ImportError:  # examples/inkling.py run as a script: reuse the already-executing __main__ module
  import sys
  _ink = sys.modules["__main__"] if hasattr(sys.modules["__main__"], "Inkling") else __import__("inkling")
D, DT, H, KV, GQA, HD, HT, D_REL, REL_EXTENT, WINDOW, EXPERTS, TOP_K, INTER, INTER_T = (
  _ink.D, _ink.DT, _ink.H, _ink.KV, _ink.GQA, _ink.HD, _ink.HT, _ink.D_REL, _ink.REL_EXTENT, _ink.WINDOW, _ink.EXPERTS,
  _ink.TOP_K, _ink.INTER, _ink.INTER_T)
Q_CLIP, R_CLIP, GC, UC, ROUTE_SCALE, EPS, MASK, TILE_BYTES, MM_ROWS, MM_XDEPTH, FID_BF16 = (
  _ink.Q_CLIP, _ink.R_CLIP, _ink.GC, _ink.UC, _ink.ROUTE_SCALE, _ink.EPS, _ink.MASK, _ink.TILE_BYTES, _ink.MM_ROWS,
  _ink.MM_XDEPTH, _ink.FID_BF16)
mix_nstat, copy_row16, zero_row16, zero_l1, f32_to_bf16, tilize_panels = (
  _ink.mix_nstat, _ink.copy_row16, _ink.zero_row16, _ink.zero_l1, _ink.f32_to_bf16, _ink.tilize_panels)
MIX_OUT, MIX_NORMED, MIX_GAMMA, MIX_GAMMA_PER_Q, MAX_NV, MAX_MIX_Q, KV_RMS, KV_DYN = (
  _ink.MIX_OUT, _ink.MIX_NORMED, _ink.MIX_GAMMA, _ink.MIX_GAMMA_PER_Q, _ink.MAX_NV, _ink.MAX_MIX_Q, _ink.KV_RMS, _ink.KV_DYN)
TAB_POOL, TAB_RING = _ink.TAB_POOL, _ink.TAB_RING


def rel_proj_tiles(rp: np.ndarray) -> np.ndarray:
  """Pack reversed columns for the SFPU relative shift, with zero tiles at both ends."""
  rp = np.asarray(rp, dtype=np.float32)
  assert rp.shape == (D_REL, REL_EXTENT)
  n = REL_EXTENT // 32
  out = np.zeros((n + 2, 32, 32), dtype=np.float32)
  out[1:-1, :D_REL] = rp.reshape(D_REL, n, 32).transpose(1, 0, 2)[:, :, (-np.arange(32)) % 32]
  return f32_to_bf16(out.reshape(n + 2, 2, 16, 2, 16).transpose(0, 1, 3, 2, 4).reshape(n + 2, 1024))


# ---- 1. Multi-panel Block Mix / Message Gate / RMSNorm (72 workers, weights loaded ONCE for all P panels) ----

@bh.kernel
def k_copy_p(k, src, dst, *, panels: int, ntiles: int, workers: int):
  buf = k.l1(4096, depth=2)
  with k.for_units(panels * ntiles, workers) as (_, u):
    k.dma_read(buf, src, 4096, ext_off=u * 4096)
    k.dma_write(dst, buf, 4096, ext_off=u * 4096, noc=0)


def _blk_fence_begin(k, sf, blk):
  """BRISC must not refill per-block L1 inputs (lx, ...) for block blk until TRISC finished every use of block blk-1."""
  if isinstance(blk, bh.SVal):
    with k.if_(blk.gt(0)):
      k.wait(sf, blk, role="brisc")


def _blk_fence_end(k, sf, blk):
  if isinstance(blk, bh.SVal):
    k.sync_set(sf, blk + 1, role="trisc2")


@bh.kernel
def k_mix_p(k, blocks, cur, queries, gamma, out, normed, nb, b0, nq, q0, flags, *, panels: int, pair_queries: bool = False):
  """Multi-panel Block Mix / RMSNorm on 8x9=72 workers: batches PB=min(8,P) panels into ONE all_reduce_sum!"""
  gx, gy = 8, 9
  pb = min(8, panels)
  assert panels % pb == 0
  n_blks = panels // pb
  inv_d = 1.0 / D
  has_out = flags & MIX_OUT
  has_normed = flags & MIX_NORMED
  has_gamma = flags & MIX_GAMMA
  gamma_per_q = (flags & MIX_GAMMA_PER_Q).ne(0)

  lx = k.l1(pb * MAX_NV * 4096)
  lq = k.l1(MAX_MIX_Q * 4096)
  lg = k.l1(3 * 4096)
  lst = k.l1(pb * 4096, grid=True)
  lo = k.l1(4096, depth=2)
  ln = k.l1(2048, depth=2)
  sf_blk = k.sflag(grid=True)

  c = k.core_x * gy + k.core_y
  with k.dma_batch():
    with k.loop(0, nq) as q:
      k.dma_read(lq, queries, 4096, l1_off=q * 4096, ext_off=((q0 + q) * DT + c) * 4096)
    with k.if_(has_gamma):
      ng = 1 + (nq - 1) * (gamma_per_q & nq.gt(1))
      with k.loop(0, ng) as q:
        k.dma_read(lg, gamma, 4096, l1_off=q * 4096, ext_off=(q * DT + c) * 4096)

  def do_blk(blk):
    p0 = blk * pb
    ep = 1 if n_blks == 1 else (blk + 1)
    _blk_fence_begin(k, sf_blk, blk)
    with k.if_(nq.eq(0)) as is_rms:
      with k.dma_batch():
        with k.loop(0, pb) as pi:
          k.dma_read(lx, cur, 4096, l1_off=pi * MAX_NV * 4096, ext_off=((p0 + pi) * DT + c) * 4096)
      with k.loop(0, pb) as pi:
        x0 = k.load(lx, dtypes.fp32, faces=8, off=pi * MAX_NV * 4096)
        k.store(lst, k.tile_sum(x0 * x0), dtypes.fp32, off=pi * 4096)
    with k.else_(is_rms):
      with k.dma_batch():
        with k.loop(0, pb) as pi:
          _ink.mix_ops.read_vectors(k, blocks, cur, lx, nb=nb, b0=b0, panels=panels, p=p0 + pi, pi=pi, c=c, max_nv=MAX_NV, batch=False)
      with k.loop(0, pb) as pi:
        _ink.mix_ops.mix_stats(k, lx, lq, lst, nb=1 if pair_queries else nb, nq=nq, pi=pi, max_nv=MAX_NV, pair_queries=pair_queries)
    collectives.all_reduce_sum(k, lst, pb, gx=gx, gy=gy, epoch=ep)
    with k.if_(nq.eq(0)) as is_rms2:
      with k.loop(0, pb) as pi:
        p = p0 + pi
        y = k.load(lx, dtypes.fp32, faces=8, off=pi * MAX_NV * 4096) * k.rsqrt(k.load(lst, dtypes.fp32, faces=8, off=pi * 4096) * inv_d + EPS)
        with k.if_(has_gamma):
          y *= k.load(lg, dtypes.fp32, faces=8)
        with k.if_(has_out):
          k.store(lo, y, dtypes.fp32)
          k.dma_write(out, lo, 4096, ext_off=(p * DT + c) * 4096)
        with k.if_(has_normed):
          k.store(ln, y, dtypes.bf16)
          k.dma_write(normed, ln, 2048, ext_off=(p * DT + c) * 2048)
    with k.else_(is_rms2):
      with k.loop(0, pb) as pi:
        p = p0 + pi
        def write(q, o, y):
          with k.if_(has_out):
            k.store(lo, o, dtypes.fp32)
            k.dma_write(out, lo, 4096, ext_off=(((q0 + q) * panels + p) * DT + c) * 4096)
          with k.if_(has_normed):
            with k.if_(has_gamma):
              y *= k.load(lg, dtypes.fp32, faces=8, off=(q * gamma_per_q) * 4096)
            k.store(ln, y, dtypes.bf16)
            k.dma_write(normed, ln, 2048, ext_off=(((q0 + q) * panels + p) * DT + c) * 2048)
        if pair_queries: _ink.mix_ops.mix_pair_apply(k, lx, lst, nq=nq, pi=pi, max_nv=MAX_NV, emit=write)
        else: _ink.mix_ops.mix_apply(k, lx, lst, nb=nb, nq=nq, pi=pi, gram=True, max_nv=MAX_NV, emit=write)
    _blk_fence_end(k, sf_blk, blk)

  if n_blks == 1:
    do_blk(0)
  else:
    with k.loop(0, n_blks) as blk:
      do_blk(blk)


@bh.kernel
def k_attn_mix_gate_p(k, blocks, cur, queries, gamma, msgs, msgn, gate_w, normed, nb, b0, nq, mi0, *, panels: int):
  """Multi-panel loop-pass attention mix + 3 message gates + 3 RMSNorms: batches PB=4 panels per all_reduce_sum!"""
  gx, gy = 8, 9
  pb = min(8, panels)
  assert panels % pb == 0
  n_blks = panels // pb
  inv_d = 1.0 / D
  c = k.core_x * gy + k.core_y
  multi_q = nq.gt(1)
  lx, lq = k.l1(pb * MAX_NV * 4096), k.l1(3 * 4096)
  lst = k.l1(pb * 4096, grid=True)
  lo_h, lhr = k.l1(pb * 3 * 4096), k.l1(3 * 2048)
  lm, lmr, lwg = k.l1(pb * 3 * 4096), k.l1(pb * 3 * 2048), k.l1(3 * 8 * 2048)
  lg_f32, lg_b16 = k.l1(pb * 6 * 4096, grid=True), k.l1(6 * 2048)
  lgated, lst_rms = k.l1(pb * 3 * 4096), k.l1(pb * 4096, grid=True)
  lgamma = k.l1(3 * 4096)
  ln = k.l1(2048, depth=2)
  sf_blk = k.sflag(grid=True)

  with k.dma_batch():
    with k.loop(0, nq) as q:
      k.dma_read(lq, queries, 4096, l1_off=q * 4096, ext_off=(q * DT + c) * 4096)
    with k.loop(0, 3) as g_i:
      k.dma_read(lwg, gate_w, 8 * 2048, l1_off=g_i * 8 * 2048, ext_off=(g_i * DT + c) * 8 * 2048)
    with k.loop(0, 1 + 2 * multi_q) as q:
      k.dma_read(lgamma, gamma, 4096, l1_off=q * 4096, ext_off=(q * DT + c) * 4096)

  with k.loop(0, n_blks) as blk:
    p0 = blk * pb
    ep = blk + 1
    _blk_fence_begin(k, sf_blk, blk)
    with k.dma_batch():
      with k.loop(0, pb) as pi:
        p = p0 + pi
        _ink.mix_ops.read_vectors(k, blocks, cur, lx, nb=nb, b0=b0, panels=panels, p=p, pi=pi, c=c, max_nv=MAX_NV, batch=False)
        with k.loop(0, 3) as g_i:
          k.dma_read(lm, msgs, 4096, l1_off=(pi * 3 + g_i) * 4096, ext_off=(((mi0 + g_i) * panels + p) * DT + c) * 4096)
          k.dma_read(lmr, msgn, 2048, l1_off=(pi * 3 + g_i) * 2048, ext_off=(((mi0 + g_i) * panels + p) * DT + c) * 2048)
    with k.loop(0, pb) as pi:
      _ink.mix_ops.mix_stats(k, lx, lq, lst, nb=nb, nq=nq, pi=pi, max_nv=MAX_NV)
    collectives.all_reduce_sum(k, lst, pb, gx=gx, gy=gy, epoch=ep)
    with k.loop(0, pb) as pi:
      _ink.mix_ops.mix_to_l1(k, lx, lst, None, None, lo_h, lhr, nb=nb, nq=nq, pi=pi, lo_h_base=pi * 3 * 4096, max_nv=MAX_NV)
      with k.loop(0, 3) as g_i:
        hsrc = g_i * multi_q
        wbase = g_i * 8 * 2048
        g0, g1 = k.dst_zeros(8), k.dst_zeros(8)
        k.mvmul_tile(g0, b=(lhr, hsrc * 2048, dtypes.bf16), a=(lwg, wbase + 0 * 2048, dtypes.bf16), fid=FID_BF16, keep_b=True)
        k.mvmul_tile(g1, a=(lwg, wbase + 1 * 2048, dtypes.bf16), fid=FID_BF16)
        k.mvmul_tile(g0, b=(lmr, (pi * 3 + g_i) * 2048, dtypes.bf16), a=(lwg, wbase + 2 * 2048, dtypes.bf16), fid=FID_BF16, keep_b=True)
        k.mvmul_tile(g1, a=(lwg, wbase + 3 * 2048, dtypes.bf16), fid=FID_BF16)
        k.store(lg_f32, g0, dtypes.fp32, off=(pi * 6 + g_i * 2) * 4096)
        k.store(lg_f32, g1, dtypes.fp32, off=(pi * 6 + g_i * 2 + 1) * 4096)
    collectives.all_reduce_sum(k, lg_f32, pb * 6, gx=gx, gy=gy, epoch=ep)
    with k.loop(0, pb) as pi:
      with k.loop(0, 6) as t:
        k.store(lg_b16, k.load(lg_f32, dtypes.fp32, faces=8, off=(pi * 6 + t) * 4096), dtypes.bf16, off=t * 2048)
      packed = k.dst_zeros(8)
      with k.loop(0, 3) as g_i:
        hsrc = g_i * multi_q
        wbase = g_i * 8 * 2048
        f, a = k.dst_zeros(8), k.dst_zeros(8)
        for k_i in (0, 1):
          k.mvmul_tile(f, b=(lg_b16, (g_i * 2 + k_i) * 2048, dtypes.bf16), a=(lwg, wbase + (4 + k_i) * 2048, dtypes.bf16),
                        fid=FID_BF16, keep_b=True)
          k.mvmul_tile(a, a=(lwg, wbase + (6 + k_i) * 2048, dtypes.bf16), fid=FID_BF16)
        y = (1.0 - k.tanh(f)) * k.load(lo_h, dtypes.fp32, faces=8, off=(pi * 3 + hsrc) * 4096) + k.tanh(a) * k.load(lm, dtypes.fp32, faces=8, off=(pi * 3 + g_i) * 4096)
        k.store(lgated, y, dtypes.fp32, off=(pi * 3 + g_i) * 4096)
        k.col_insert(packed, k.tile_sum(y * y), g_i)
      k.store(lst_rms, packed, dtypes.fp32, off=pi * 4096)
    collectives.all_reduce_sum(k, lst_rms, pb, gx=gx, gy=gy, epoch=ep)
    with k.loop(0, pb) as pi:
      p = p0 + pi
      P_t = k.load(lst_rms, dtypes.fp32, faces=8, off=pi * 4096)
      with k.loop(0, 3) as g_i:
        r_inv = k.rsqrt(k.col_bcast(P_t, g_i) * inv_d + EPS)
        y = k.load(lgated, dtypes.fp32, faces=8, off=(pi * 3 + g_i) * 4096) * r_inv * k.load(lgamma, dtypes.fp32, faces=8, off=(g_i * multi_q) * 4096)
        k.store(ln, y, dtypes.bf16)
        k.dma_write(normed, ln, 2048, ext_off=((g_i * panels + p) * DT + c) * 2048)
    _blk_fence_end(k, sf_blk, blk)


@bh.kernel
def k_mlp_mix_router_p(k, blocks, cur, queries, gamma, msgs, msgn, gate_w, router_w, normed, rlog_out, nb, has_gate, mi, *, panels: int):
  """Multi-panel MLP mix (+ optional gate) + RMSNorm + router logits [P, 4, 1024]: batches PB=8 panels per all_reduce!"""
  gx, gy = 8, 9
  pb = min(8, panels)
  assert panels % pb == 0
  n_blks = panels // pb
  et = EXPERTS // 32
  inv_d = 1.0 / D
  c = k.core_x * gy + k.core_y
  lx, lq = k.l1(pb * MAX_NV * 4096), k.l1(4096)
  lst = k.l1(pb * 4096, grid=True)
  lo_h, lhr = k.l1(pb * 4096), k.l1(2048)
  lgamma, lhm, lwr = k.l1(4096), k.l1(pb * 2048), k.l1(et * 2048)
  sf_blk, sf_rlog = k.sflag(grid=True), k.sflag(grid=True)
  lrlog = k.l1(pb * et * 4096, grid=True)
  lm, lmr, lwg = k.l1(pb * 4096), k.l1(pb * 2048), k.l1(8 * 2048)
  lg_f32, lg_b16 = k.l1(pb * 2 * 4096, grid=True), k.l1(2 * 2048)
  lgated, lst_rms = k.l1(pb * 4096), k.l1(pb * 4096, grid=True)

  with k.dma_batch():
    k.dma_read(lq, queries, 4096, ext_off=c * 4096)
    k.dma_read(lgamma, gamma, 4096, ext_off=c * 4096)
    k.dma_read(lwr, router_w, et * 2048, ext_off=c * et * 2048)
    with k.if_(has_gate):
      k.dma_read(lwg, gate_w, 8 * 2048, ext_off=c * 8 * 2048)

  def do_blk(blk):
    p0 = blk * pb
    ep = 1 if n_blks == 1 else (blk + 1)
    _blk_fence_begin(k, sf_blk, blk)
    with k.dma_batch():
      with k.loop(0, pb) as pi:
        p = p0 + pi
        _ink.mix_ops.read_vectors(k, blocks, cur, lx, nb=nb, b0=0, panels=panels, p=p, pi=pi, c=c, max_nv=MAX_NV, batch=False)
        with k.if_(has_gate):
          k.dma_read(lm, msgs, 4096, l1_off=pi * 4096, ext_off=((mi * panels + p) * DT + c) * 4096)
          k.dma_read(lmr, msgn, 2048, l1_off=pi * 2048, ext_off=((mi * panels + p) * DT + c) * 2048)
    with k.loop(0, pb) as pi:
      _ink.mix_ops.mix_stats(k, lx, lq, lst, nb=nb, nq=1, pi=pi, max_nv=MAX_NV)
    collectives.all_reduce_sum(k, lst, pb, gx=gx, gy=gy, epoch=ep)
    with k.if_(has_gate) as gated:
      with k.loop(0, pb) as pi:
        _ink.mix_ops.mix_to_l1(k, lx, lst, None, None, lo_h, lhr, nb=nb, nq=1, pi=pi, lo_h_base=pi * 4096, max_nv=MAX_NV)
        g0, g1 = k.dst_zeros(8), k.dst_zeros(8)
        k.mvmul_tile(g0, b=(lhr, 0, dtypes.bf16), a=(lwg, 0, dtypes.bf16), fid=FID_BF16, keep_b=True)
        k.mvmul_tile(g1, a=(lwg, 2048, dtypes.bf16), fid=FID_BF16)
        k.mvmul_tile(g0, b=(lmr, pi * 2048, dtypes.bf16), a=(lwg, 2 * 2048, dtypes.bf16), fid=FID_BF16, keep_b=True)
        k.mvmul_tile(g1, a=(lwg, 3 * 2048, dtypes.bf16), fid=FID_BF16)
        k.store(lg_f32, g0, dtypes.fp32, off=(pi * 2) * 4096)
        k.store(lg_f32, g1, dtypes.fp32, off=(pi * 2 + 1) * 4096)
      collectives.all_reduce_sum(k, lg_f32, pb * 2, gx=gx, gy=gy, epoch=ep)
      with k.loop(0, pb) as pi:
        for k_i in (0, 1):
          k.store(lg_b16, k.load(lg_f32, dtypes.fp32, faces=8, off=(pi * 2 + k_i) * 4096), dtypes.bf16, off=k_i * 2048)
        f, a = k.dst_zeros(8), k.dst_zeros(8)
        for k_i in (0, 1):
          k.mvmul_tile(f, b=(lg_b16, k_i * 2048, dtypes.bf16), a=(lwg, (4 + k_i) * 2048, dtypes.bf16), fid=FID_BF16, keep_b=True)
          k.mvmul_tile(a, a=(lwg, (6 + k_i) * 2048, dtypes.bf16), fid=FID_BF16)
        y = (1.0 - k.tanh(f)) * k.load(lo_h, dtypes.fp32, faces=8, off=pi * 4096) + k.tanh(a) * k.load(lm, dtypes.fp32, faces=8, off=pi * 4096)
        k.store(lgated, y, dtypes.fp32, off=pi * 4096)
        k.store(lst_rms, k.tile_sum(y * y), dtypes.fp32, off=pi * 4096)
      collectives.all_reduce_sum(k, lst_rms, pb, gx=gx, gy=gy, epoch=ep)
      with k.loop(0, pb) as pi:
        hm_d = k.load(lgated, dtypes.fp32, faces=8, off=pi * 4096) * k.rsqrt(k.load(lst_rms, dtypes.fp32, faces=8, off=pi * 4096) * inv_d + EPS) * k.load(lgamma, dtypes.fp32, faces=8)
        k.store(lhm, hm_d, dtypes.bf16, off=pi * 2048)
    with k.else_(gated):
      with k.loop(0, pb) as pi:
        _ink.mix_ops.mix_to_l1(k, lx, lst, None, None, lo_h, lhr, nb=nb, nq=1, pi=pi, max_nv=MAX_NV)
        hm_d = k.load(lhr, dtypes.bf16, faces=8) * k.load(lgamma, dtypes.fp32, faces=8)
        k.store(lhm, hm_d, dtypes.bf16, off=pi * 2048)
    with k.loop(0, pb) as pi:
      p = p0 + pi
      k.dma_write(normed, lhm, 2048, l1_off=pi * 2048, ext_off=(p * DT + c) * 2048, noc=0)
      for t in range(et):
        rt = k.dst_zeros(8)
        k.mvmul_tile(rt, b=(lhm, pi * 2048, dtypes.bf16) if t == 0 else None, a=(lwr, t * 2048, dtypes.bf16),
                      fid=FID_BF16, keep_b=(t + 1 < et))
        k.store(lrlog, rt, dtypes.fp32, off=(pi * et + t) * 4096)
    collectives.all_reduce_sum(k, lrlog, pb * et, gx=gx, gy=gy, epoch=ep, broadcast=False)
    with k.if_(c.eq(0)):
      k.dma_write(rlog_out, lrlog, pb * et * 4096, ext_off=p0 * et * 4096, noc=0)
    _blk_fence_end(k, sf_blk, blk)
    if isinstance(blk, bh.SVal):
      # the next block's TRISC2 refills lrlog: wait until BRISC has written this block's logits out
      k.sync_set(sf_rlog, blk + 1, role="brisc")
      k.wait(sf_rlog, blk + 1, role="trisc2")

  if n_blks == 1:
    do_blk(0)
  else:
    with k.loop(0, n_blks) as blk:
      do_blk(blk)


# ---- 2. Multi-panel Dense Projections (PB = 8 panels in Dst -> 1 weight load per 256 tokens!) ----

def _panel_lags(k, llag, ly_p, pi, p_base, meta_p, n_tot, from_history):
  # Within each 16-row face the lagged rows form one contiguous copy.
  # Only the first three rows of a panel can reach the history ring.
  for lag in range(1, 4):
    dst = (lag - 1) * 2048
    src = pi * 2048
    k.l1_copy(llag, dst + lag * 32, ly_p, src, (16 - lag) * 32, stride=512, count=4)
    k.l1_copy(llag, dst + 1024, ly_p, src + (16 - lag) * 32, lag * 32, stride=512, count=2)
    with k.if_(pi.gt(0)) as prev:
      k.l1_copy(llag, dst, ly_p, src - 1024 + (16 - lag) * 32, lag * 32, stride=512, count=2)
    with k.else_(prev):
      with k.loop(0, lag) as lr:
        tok = p_base + lr
        with k.if_(tok.lt(n_tot)):
          from_history(dst + lr * 32, k.sld(meta_p, tok * 64 + 8), k.sld(meta_p, tok * 64), lag)


def _conv_p_epilogue(k, ly_p, col, llag, ltap, lres, row64, lo_f32, meta_p,
                     taps, history, residual, out, *, panels: int, pb_start, pb: int, ct: int,
                     resid, norm: float, is_last_blk: bool):
  """Causal 4-tap depthwise conv across `pb` consecutive prompt panels in L1 `ly_p` [pb*2048 BF16].
  Only panel 0 (when pb_start==0) reads 3 rows from `history`; panels > 0 read lags directly from `ly_p[p-1]` in L1!"""
  with k.loop(0, 4) as l:
    k.dma_read(ltap, taps, 2048, l1_off=l * 2048, ext_off=(l * ct + col) * 2048)

  def from_history(dst_off, slot, pos, lag):
    with k.if_(pos.ge(lag)) as ok:
      k.dma_read(row64, history, 64, ext_off=((slot * 4 + ((pos - lag) & 3)) * ct + col) * 64)
      with k.loop(0, 8) as w:
        k.sst(llag, dst_off + w * 4, k.sld(row64, w * 4))
        k.sst(llag, dst_off + 512 + w * 4, k.sld(row64, 32 + w * 4))
    with k.else_(ok):
      zero_row16(k, llag, dst_off)

  n_tot = k.sld(meta_p, 16)  # total active tokens in this M-token prefill chunk
  with k.loop(0, pb) as pi:
    p = pb_start + pi
    p_base = p * 32
    with k.if_(p_base.lt(n_tot)):
      if isinstance(resid, bh.SVal):
        with k.if_(resid):
          k.dma_read(lres, residual, 4096, ext_off=(p * ct + col) * 4096)
      elif resid:
        k.dma_read(lres, residual, 4096, ext_off=(p * ct + col) * 4096)
      _panel_lags(k, llag, ly_p, pi, p_base, meta_p, n_tot, from_history)
      # Commit the last <=4 active tokens of the entire chunk (and the last 4 of each non-final pb-block for the next block)
      with k.loop(0, 32) as lr:
        tok = p_base + lr
        commit = tok.lt(n_tot) & ((tok + 4).ge(n_tot) if is_last_blk else ((tok + 4).ge(n_tot) | (pi.eq(pb - 1) & lr.ge(28))))
        with k.if_(commit):
          pos, slot = k.sld(meta_p, tok * 64), k.sld(meta_p, tok * 64 + 8)
          src = pi * 2048 + bh.tile_row_off(lr)
          with k.loop(0, 8) as w:
            k.sst(row64, w * 4, k.sld(ly_p, src + w * 4))
            k.sst(row64, 32 + w * 4, k.sld(ly_p, src + 512 + w * 4))
          k.dma_write(history, row64, 64, ext_off=((slot * 4 + (pos & 3)) * ct + col) * 64, noc=0)

      dy = k.load(ly_p, dtypes.bf16, faces=8, off=pi * 2048)
      res = dy + dy * k.load(ltap, dtypes.bf16, faces=8, off=0)
      for l in range(1, 4):
        res += k.mul_bf16_tiles(llag, ltap, a_off=(l - 1) * 2048, b_off=l * 2048)
      res = res * norm
      if isinstance(resid, bh.SVal):
        with k.if_(resid):
          res += k.load(lres, dtypes.fp32, faces=8)
      elif resid:
        res += k.load(lres, dtypes.fp32, faces=8)
      k.store(lo_f32, res, dtypes.fp32)
      k.dma_write(out, lo_f32, 4096, ext_off=(p * ct + col) * 4096)


def _projection_input(k, x, *, kt, group, groups, pb, blocks, workers, units=1, first_group=0):
  """Stream one contiguous K group per panel into a single multicast slot."""
  group_bytes = group * 2048

  def issue(step, buf, base, tid):
    p0 = step // (units * groups) * pb
    kg = first_group + step % groups
    with k.loop(0, pb) as pi:
      k.dma_read(buf, x, group_bytes, l1_off=base + pi * group_bytes,
                  ext_off=((p0 + pi) * kt + kg * group) * 2048, tid=tid)

  return collectives.mcast_ring(k, pb * group_bytes, blocks * units * groups, issue, rows=MM_ROWS,
                       depth=4, ahead=2, workers=workers)


def _project_group(k, acc, wring, aring, step, group, tb, w_dtype, fid):
  with wring.step(step) as woff, aring.step(step) as aoff:
    with k.loop(0, group) as gi:
      for pi, panel in enumerate(acc):
        k.mvmul_tile(panel, a=(wring.buf, woff + gi * tb, w_dtype) if pi == 0 else None,
                      b=(aring.buf, aoff + (pi * group + gi) * 2048, dtypes.bf16),
                      fid=fid, keep_a=pi + 1 < len(acc))


@bh.kernel
def k_q_headnorm_p(k, x0, weights, q_scale, r_scale, q_out, rv_out, gate_out, sink_out, tau, use_tau, *, panels: int, pb: int, k0: int, n: int, group: int, pitch: int, w_dtype: bh.DType, workers: int, depth: int = 4, fid: int | None = None, nh: int = H):
  """Multi-panel fused mm:q + headnorm(q) + headnorm(rv). Reuses each W_q fetch across `pb` (=8) panels in Dst!
  nh local heads: q [0, nh*HT), gate [nh*HT, 2*nh*HT), rv [2*nh*HT, +nh/2), then the sink tile."""
  q_t, rv_t0 = nh * HT, 2 * nh * HT
  rv_t1 = rv_t0 + nh // 2
  assert panels % pb == 0 and 1 <= pb <= 8 and workers >= q_t
  kt, nt = k0 // 32, n // 32
  kgroups = kt // group
  tb = TILE_BYTES[w_dtype]
  gb = group * tb
  max_u = (nt + workers - 1) // workers
  n_blks = panels // pb

  ly_p = k.l1(pb * 2048, grid=True)
  sf_ly = k.sflag(grid=True)
  sf_ly_d = k.sflag(grid=True)
  lq_peer = k.l1(3 * pb * 2048, grid=True)
  sf_q = k.sflag(n_blks, grid=True)
  lqs, lrs = k.l1(HT * 2048), k.l1(2048)
  lo, lo_q = k.l1(2048, depth=2), k.l1(HT * 2048)
  ltau = k.l1(4096)  # per-row log-scaling temperature of the current panel

  def issue_w(i, lw, l1_off, tid):
    rem = i % (max_u * kgroups)
    j_i, kg_i = rem // kgroups, rem % kgroups
    col_i = k.core_id + j_i * workers
    col_c = col_i * col_i.lt(nt)
    k.dma_read(lw, weights, gb, l1_off=l1_off, ext_off=(kg_i * pitch + col_c) * gb, tid=tid)

  wring = collectives.prefetch_ring(k, gb, n_blks * max_u * kgroups, issue_w, depth=depth)
  aring = _projection_input(k, x0, kt=kt, group=group, groups=kgroups, units=max_u, pb=pb, blocks=n_blks, workers=workers)

  with k.loop(0, n_blks * max_u) as bj:
    acc = [k.dst_zeros(8) for _ in range(pb)]
    with k.loop(0, kgroups) as kg:
      _project_group(k, acc, wring, aring, bj * kgroups + kg, group, tb, w_dtype, fid)
    u_step = bj + 1
    with k.if_(bj.gt(0)):
      k.wait(sf_ly_d, bj, role="trisc2")
    for p_i in range(pb):
      k.store(ly_p, acc[p_i], dtypes.bf16, off=p_i * 2048)
    k.sync_set(sf_ly, u_step, role="trisc2")
    k.wait(sf_ly, u_step, role="brisc")
    k.wait(sf_ly, u_step, role="trisc0")

    blk = bj // max_u
    j = bj % max_u
    p0 = blk * pb
    col = k.core_id + j * workers
    with k.if_(col.lt(nt)):
      with k.if_(col.lt(q_t)) as is_q:
        t = col & 3
        with k.if_(t.eq(0)) as is_lead:
          k.dma_read(lqs, q_scale, HT * 2048, ext_off=col * 2048)
          k.wait(sf_q, 3, idx=blk, role="trisc0")
          with k.loop(0, pb) as p_i:
            d0 = k.mul_bf16_tiles(ly_p, lqs, a_off=p_i * 2048)
            d1 = k.mul_bf16_tiles(lq_peer, lqs, a_off=(0 * pb + p_i) * 2048, b_off=2048)
            d2 = k.mul_bf16_tiles(lq_peer, lqs, a_off=(1 * pb + p_i) * 2048, b_off=4096)
            d3 = k.mul_bf16_tiles(lq_peer, lqs, a_off=(2 * pb + p_i) * 2048, b_off=6144)
            sq = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
            f = k.minimum(Q_CLIP * k.rcp(k.sqrt(k.tile_sum(sq) + 1e-30) + EPS), 1.0) * (1.0 / math.sqrt(HD))
            with k.if_(use_tau):
              k.dma_read(ltau, tau, 4096, ext_off=(p0 + p_i) * 4096)
              f *= k.load(ltau, dtypes.fp32, faces=8)
            for ti, di in enumerate((d0, d1, d2, d3)):
              k.store(lo_q, di * f, dtypes.bf16, off=ti * 2048)
            k.dma_write(q_out, lo_q, HT * 2048, ext_off=((p0 + p_i) * q_t + col) * 2048)
        with k.else_(is_lead):
          lead = col - t
          k.dma_put(lq_peer, ly_p, (lead // MM_ROWS, lead % MM_ROWS), pb * 2048, flag=sf_q, idx=blk,
                     dst_off=(t - 1) * pb * 2048, noc=0)
      with k.else_(is_q):
        with k.if_(col.ge(rv_t0) & col.lt(rv_t1)) as is_r:
          rh = col - rv_t0
          k.dma_read(lrs, r_scale, 2048, ext_off=rh * 2048)
          with k.loop(0, pb) as p_i:
            d = k.mul_bf16_tiles(ly_p, lrs, a_off=p_i * 2048)
            f = k.minimum(R_CLIP * k.rcp(k.sqrt(k.face_sum(d * d) + 1e-30) + EPS), 1.0)
            with k.if_(use_tau):
              k.dma_read(ltau, tau, 4096, ext_off=(p0 + p_i) * 4096)
              f *= k.load(ltau, dtypes.fp32, faces=8)
            k.store(lo, d * f, dtypes.bf16)
            k.dma_write(rv_out, lo, 2048, ext_off=((p0 + p_i) * (nh // 2) + rh) * 2048)
        with k.else_(is_r):
          with k.if_(col.lt(rv_t0)) as is_g:
            gcol = col - q_t
            with k.loop(0, pb) as p_i:
              k.dma_write(gate_out, ly_p, 2048, l1_off=p_i * 2048, ext_off=((p0 + p_i) * q_t + gcol) * 2048, noc=0)
          with k.else_(is_g):
            with k.loop(0, pb) as p_i:
              k.dma_write(sink_out, ly_p, 2048, l1_off=p_i * 2048, ext_off=(p0 + p_i) * 2048, noc=0)
    k.sync_set(sf_ly_d, u_step, role="brisc")


def kv_prefill_grid(nkv, ksplit):
  # Reserve complete columns per K slice. The final column may be partial.
  outputs = nkv * HT + 1
  slice_workers = ((outputs + MM_ROWS - 1) // MM_ROWS) * MM_ROWS
  return slice_workers, (ksplit - 1) * slice_workers + outputs


@bh.kernel
def k_kv_fused_p(k, x0, weights, taps, history, sel, table, cache_out, nblk, flags, *, panels: int, pb: int, k0: int, group: int, pitch: int, w_dtype: bh.DType, ksplit: int = 3, depth: int = 4, fid: int | None = None, nkv: int = KV):
  """Multi-panel fused mm(k/v) + L1 sconv + headnorm + bulk 8 KiB KV cache writes! Runtime nblk, mode/dyn.
  nkv local KV heads: output tiles [0, nkv*HT) plus, with KV_DYN, the dynamic-conv gate tile nkv*HT."""
  nkt = nkv * HT
  assert panels % pb == 0 and 1 <= pb <= 8
  kt = k0 // 32
  kgroups = kt // group
  assert kgroups % ksplit == 0
  # Each K slice owns whole multicast columns, including a worker for the dynamic gate.
  slice_workers, workers = kv_prefill_grid(nkv, ksplit)
  kpg = kgroups // ksplit
  tb = TILE_BYTES[w_dtype]
  gb = group * tb
  n_blks = panels // pb
  mode_rms = flags & KV_RMS
  dyn = (flags & KV_DYN).ne(0)
  kcol = TAB_RING - dyn * (TAB_RING - TAB_POOL)  # full-attention (dyn) layers address the shared pool
  nt = nkt + dyn

  lpart = k.l1((ksplit - 1) * panels * 4096, grid=True)
  lo_part = k.l1(pb * 4096, grid=True)
  sf_lp, sf_lp_d = k.sflag(grid=True), k.sflag(grid=True)
  sf_part = k.sflag(n_blks, grid=True)
  ldyn = k.l1(n_blks * pb * 2048, grid=True)
  sf_dyn = k.sflag(n_blks, grid=True)
  lcv_peer = k.l1(3 * panels * 2048, grid=True)
  lcv_tmp = k.l1(pb * 2048, grid=True)
  sf_cv = k.sflag(grid=True)
  sf_hn = k.sflag(n_blks, grid=True)
  ly_p = k.l1(pb * 2048, grid=True)
  sf_ly = k.sflag(grid=True)
  sf_ly_d = k.sflag(grid=True)
  meta_p = k.l1(panels * 2048)
  row64 = k.l1(64)
  llag, ltap = k.l1(3 * 2048), k.l1(4 * 2048)
  lsel = k.l1(4 * 2048)
  lf = k.l1(4096)
  lo_kv = k.l1(HT * 2048)

  col, ks = k.core_id % slice_workers, k.core_id // slice_workers
  active_u = col.lt(nt)

  def issue_w(i, lw, l1_off, tid):
    kg_i = i % kpg
    col_c = col * active_u
    k.dma_read(lw, weights, gb, l1_off=l1_off, ext_off=((ks * kpg + kg_i) * pitch + col_c) * gb, tid=tid)

  wring = collectives.prefetch_ring(k, gb, n_blks * kpg, issue_w, depth=depth)
  aring = _projection_input(k, x0, kt=kt, group=group, groups=kpg, first_group=ks * kpg, pb=pb, blocks=n_blks, workers=workers)

  with k.if_(ks.eq(0) & col.lt(nkt)):
    k.dma_read(meta_p, table, panels * 2048)
    with k.loop(0, 4) as l:
      k.dma_read(ltap, taps, 2048, l1_off=l * 2048, ext_off=(l * nkt + col) * 2048)
    with k.if_(dyn):
      k.dma_read(lsel, sel, 4 * 2048, ext_off=(col >> 2) * 4 * 2048)

  with k.loop(0, n_blks) as blk:
    p0 = blk * pb
    acc = [k.dst_zeros(8) for _ in range(pb)]
    with k.loop(0, kpg) as kg:
      _project_group(k, acc, wring, aring, blk * kpg + kg, group, tb, w_dtype, fid)

    if isinstance(blk, bh.SVal):
      with k.if_(blk.gt(0)):
        k.wait(sf_lp_d, blk, role="trisc2")
    for p_i in range(pb):
      k.store(lo_part, acc[p_i], dtypes.fp32, off=p_i * 4096)
    k.sync_set(sf_lp, blk + 1, role="trisc2")
    k.wait(sf_lp, blk + 1, role="brisc")
    k.wait(sf_lp, blk + 1, role="trisc0")
    with k.if_(active_u):
      with k.if_(ks.eq(0)) as is_lead:
        if isinstance(blk, bh.SVal):
          with k.if_(blk.gt(0)):
            k.wait(sf_ly_d, blk, role="trisc2")
        k.wait(sf_part, ksplit - 1, idx=blk, role="trisc0")
        with k.loop(0, pb) as p_i:
          v = k.load(lo_part, dtypes.fp32, faces=8, off=p_i * 4096)
          with k.loop(0, ksplit - 1) as kp:
            v += k.load(lpart, dtypes.fp32, faces=8, off=(kp * panels + p0 + p_i) * 4096)
          k.store(ly_p, v, dtypes.bf16, off=p_i * 2048)
        k.sync_set(sf_ly, blk + 1, role="trisc2")
        k.wait(sf_ly, blk + 1, role="brisc")
        k.wait(sf_ly, blk + 1, role="trisc0")

        with k.if_(dyn & col.eq(nkt)):
          with k.loop(0, pb) as p_i:
            k.store(ldyn, k.load(ly_p, dtypes.bf16, faces=8, off=p_i * 2048), dtypes.bf16, off=(p0 + p_i) * 2048)
          k.sync_set(sf_dyn, 1, idx=blk, role="trisc2")
          # NoC1 (NCRISC): a NoC0/VC4 rect multicast here overlaps the next block's in-flight mcast_ring column
          # multicasts from other sources and intermittently deadlocks the NoC when n_blks > 1.
          k.wait(sf_dyn, 1, idx=blk, role="ncrisc")
          k.dma_mcast(ldyn, ldyn, bh.Rect(0, 0, slice_workers // MM_ROWS - 1, MM_ROWS - 1), pb * 2048, sf_dyn, 2, idx=blk, noc=1, include_self=False,
                       off=p0 * 2048, dst_off=p0 * 2048)
          k.sync_set(sf_dyn, 2, idx=blk, role="ncrisc")

        with k.if_(col.lt(nkt)):
          with k.if_(dyn):
            k.wait(sf_dyn, 2, idx=blk, role="trisc0")
          n_tot = k.sld(meta_p, 16)
          h, t = col >> 2, col & 3

          def from_history(dst_off, slot, pos, lag):
            with k.if_(pos.ge(lag)) as ok:
              k.dma_read(row64, history, 64, ext_off=((slot * 4 + ((pos - lag) & 3)) * nkt + col) * 64)
              with k.loop(0, 8) as w:
                k.sst(llag, dst_off + w * 4, k.sld(row64, w * 4))
                k.sst(llag, dst_off + 512 + w * 4, k.sld(row64, 32 + w * 4))
            with k.else_(ok):
              zero_row16(k, llag, dst_off)

          with k.loop(0, pb) as p_i:
            p = p0 + p_i
            p_base = p * 32
            with k.if_(p_base.lt(n_tot)):
              _panel_lags(k, llag, ly_p, p_i, p_base, meta_p, n_tot, from_history)
              with k.loop(0, 32) as lr:
                tok = p_base + lr
                is_end = (tok + 4).ge(n_tot) if n_blks == 1 else ((tok + 4).ge(n_tot) | (blk.lt(n_blks - 1) & p_i.eq(pb - 1) & lr.ge(28)))
                with k.if_(tok.lt(n_tot) & is_end):
                  pos, slot = k.sld(meta_p, tok * 64), k.sld(meta_p, tok * 64 + 8)
                  src = p_i * 2048 + bh.tile_row_off(lr)
                  with k.loop(0, 8) as w:
                    k.sst(row64, w * 4, k.sld(ly_p, src + w * 4))
                    k.sst(row64, 32 + w * 4, k.sld(ly_p, src + 512 + w * 4))
                  k.dma_write(history, row64, 64, ext_off=((slot * 4 + (pos & 3)) * nkt + col) * 64, noc=0)

              def tap_val(l):
                tv = k.load(ltap, dtypes.bf16, faces=8, off=l * 2048)
                with k.if_(dyn):
                  k.mvmul_tile(tv, b=(ldyn, (p0 + p_i) * 2048, dtypes.bf16), a=(lsel, l * 2048, dtypes.bf16), fid=4)
                return tv

              dy = k.load(ly_p, dtypes.bf16, faces=8, off=p_i * 2048)
              cv = dy + dy * tap_val(0)
              for l in range(1, 4):
                cv += k.load(llag, dtypes.bf16, faces=8, off=(l - 1) * 2048) * tap_val(l)
              with k.if_(dyn) as is_d:
                cv *= (1.0 / 3.0)
              with k.else_(is_d):
                cv *= (1.0 / math.sqrt(5))
              k.store(lcv_tmp, cv, dtypes.bf16, off=p_i * 2048)
          k.sync_set(sf_cv, blk + 1, role="trisc2")
          k.wait(sf_cv, blk + 1, role="brisc")
          k.wait(sf_cv, blk + 1, role="trisc0")

          with k.if_(t.eq(0)) as is_hlead:
            k.wait(sf_hn, 3, idx=blk, role="trisc0")
            with k.loop(0, pb) as p_i:
              p = p0 + p_i
              p_base = p * 32
              with k.if_(p_base.lt(n_tot)):
                d0 = k.load(lcv_tmp, dtypes.bf16, faces=8, off=p_i * 2048)
                d1 = k.load(lcv_peer, dtypes.bf16, faces=8, off=(0 * panels + p0 + p_i) * 2048)
                d2 = k.load(lcv_peer, dtypes.bf16, faces=8, off=(1 * panels + p0 + p_i) * 2048)
                d3 = k.load(lcv_peer, dtypes.bf16, faces=8, off=(2 * panels + p0 + p_i) * 2048)
                tot = k.tile_sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3)
                with k.if_(mode_rms) as is_rms:
                  k.store(lf, k.rsqrt(tot * (1.0 / (32 * HT)) + EPS), dtypes.fp32)
                with k.else_(is_rms):
                  k.store(lf, k.minimum(Q_CLIP * k.rcp(k.sqrt(tot + 1e-30) + EPS), 1.0), dtypes.fp32)
                f = k.load(lf, dtypes.fp32, faces=8)
                for ti, di in enumerate((d0, d1, d2, d3)):
                  k.store(lo_kv, di * f, dtypes.bf16, off=ti * 2048)
                pos_p = k.sld(meta_p, p_base * 64)
                rem_p = n_tot - p_base
                with k.if_(rem_p.ge(32) & (pos_p & 31).eq(0)) as bulk:
                  base = ((k.sld(meta_p, p_base * 64 + kcol) + (pos_p >> 5) % nblk) * nkv + h) * HT * 2048
                  k.dma_write(cache_out, lo_kv, HT * 2048, ext_off=base, noc=0)
                with k.else_(bulk):
                  with k.loop(0, 32) as r:
                    tok = p_base + r
                    with k.if_(tok.lt(n_tot)):
                      pos = k.sld(meta_p, tok * 64)
                      base = ((k.sld(meta_p, tok * 64 + kcol) + (pos >> 5) % nblk) * nkv + h) * HT * 2048
                      with k.loop(0, HT) as ti:
                        for fc in (0, 512):
                          k.dma_write(cache_out, lo_kv, 32, l1_off=ti * 2048 + bh.tile_row_off(r) + fc,
                                       ext_off=base + ti * 2048 + bh.tile_row_off(pos & 31) + fc, noc=0)
          with k.else_(is_hlead):
            h_lead = h * 4
            k.dma_put(lcv_peer, lcv_tmp, (h_lead // MM_ROWS, h_lead % MM_ROWS), pb * 2048, flag=sf_hn, idx=blk,
                       dst_off=((t - 1) * panels + p0) * 2048, noc=0)
        k.sync_set(sf_ly_d, blk + 1, role="brisc")
      with k.else_(is_lead):
        k.dma_put(lpart, lo_part, (col // MM_ROWS, col % MM_ROWS), pb * 4096, flag=sf_part, idx=blk,
                   dst_off=((ks - 1) * panels + p0) * 4096, noc=0)
    k.sync_set(sf_lp_d, blk + 1, role="brisc")
    with k.if_(dyn & ks.eq(0)):
      k.wait(sf_dyn, 2, idx=blk, role="brisc")


@bh.kernel
def k_o_conv_res_p(k, x0, weights, taps, history, residual, table, out, resid, *, panels: int, pb: int, k0: int, n: int, group: int, pitch: int, w_dtype: bh.DType, norm: float, workers: int, depth: int = 4, fid: int | None = None, tp: int = 1):
  """Multi-panel fused mm:o + L1 attn_sconv + FP32 residual add. Reuses W_o across `pb` (=8) panels in Dst!
  tp=2: row-parallel over two cards (each holds half of K); the pb FP32 partials are all-reduced before the epilogue."""
  assert tp in (1, 2)
  assert panels % pb == 0 and 1 <= pb <= 8
  kt, nt = k0 // 32, n // 32
  kgroups = kt // group
  tb = TILE_BYTES[w_dtype]
  gb = group * tb
  max_u = (nt + workers - 1) // workers
  n_blks = panels // pb

  ly_p = k.l1(pb * 2048, grid=True)
  sf_ly = k.sflag(grid=True)
  sf_ly_d = k.sflag(grid=True)
  meta_p, row64 = k.l1(panels * 2048), k.l1(64)
  llag, ltap = k.l1(3 * 2048), k.l1(4 * 2048)
  lres = k.l1(4096)
  lo_f32 = k.l1(4096, depth=2)
  tps = _ink.TpSum(k, pb) if tp == 2 else None

  def issue_w(i, lw, l1_off, tid):
    rem = i % (max_u * kgroups)
    j_i, kg_i = rem // kgroups, rem % kgroups
    col_i = k.core_id + j_i * workers
    col_c = col_i * col_i.lt(nt)
    k.dma_read(lw, weights, gb, l1_off=l1_off, ext_off=(kg_i * pitch + col_c) * gb, tid=tid)

  wring = collectives.prefetch_ring(k, gb, n_blks * max_u * kgroups, issue_w, depth=depth)
  aring = _projection_input(k, x0, kt=kt, group=group, groups=kgroups, units=max_u, pb=pb, blocks=n_blks, workers=workers)
  k.dma_read(meta_p, table, panels * 2048)

  with k.loop(0, n_blks * max_u) as bj:
    acc = [k.dst_zeros(8) for _ in range(pb)]
    with k.loop(0, kgroups) as kg:
      _project_group(k, acc, wring, aring, bj * kgroups + kg, group, tb, w_dtype, fid)
    u_step = bj + 1
    p0 = (bj // max_u) * pb
    col = k.core_id + (bj % max_u) * workers
    if isinstance(bj, bh.SVal):
      with k.if_(bj.gt(0)):
        k.wait(sf_ly_d, bj, role="trisc2")
    if tps is None:
      for p_i in range(pb):
        k.store(ly_p, acc[p_i], dtypes.bf16, off=p_i * 2048)
    else:
      with k.if_(col.lt(nt)):
        for p_i in range(pb): tps.store(p_i, acc[p_i])
        tps.exchange(bj)
        for p_i in range(pb): k.store(ly_p, tps.total(bj, p_i), dtypes.bf16, off=p_i * 2048)
    k.sync_set(sf_ly, u_step, role="trisc2")
    k.wait(sf_ly, u_step, role="brisc")
    k.wait(sf_ly, u_step, role="trisc0")
    with k.if_(col.lt(nt)):
      _conv_p_epilogue(k, ly_p, col, llag, ltap, lres, row64, lo_f32, meta_p, taps, history, residual, out,
                       panels=panels, pb_start=p0, pb=pb, ct=nt, resid=resid, norm=norm,
                       is_last_blk=(n_blks == 1))
    k.sync_set(sf_ly_d, u_step, role="brisc")


# ---- 3. 32-Token-Per-Head Single-Pass Prefill FlashAttention + Fused Gate + Exact Rel-Bias ----

@bh.kernel
def k_attention_prefill(k, q_p, rv_p, gate_p, sink_p, kcache, vcache, rp_tiles, table, out_p, nblk, sliding, *, panels: int, workers: int, nkv: int = KV):
  """32-token-per-head single-pass online FlashAttention over aligned 32-token prompt panels (100% tile fill!).
  Column workers share KV reads through 3-ahead 16 KiB multicasts. Long full-attention scans hand off
  FP32 state across columns to balance work while visiting keys in order."""
  nh = nkv * GQA
  kvb = HT * 2048
  col_h = MM_ROWS if nkv < KV and panels >= 16 and workers >= 100 else (8 if workers >= 80 else 1)
  depth, ahead = 6, (3 if col_h > 1 else 5)
  meta_p = k.l1(panels * 2048, grid=True)
  lq, lgate = k.l1(kvb), k.l1(kvb)
  lr_raw, lr, lsk_raw, lsk = k.l1(2048), k.l1(2048), k.l1(2048), k.l1(2048)
  lkv = k.l1(depth * 2 * kvb, grid=True)
  lrp, lrm = k.l1(4096), k.l1(4096)
  lm, ll, lp = k.l1(4096), k.l1(4096), k.l1(2048, depth=2)
  lo = k.l1(kvb)
  sf_a, sf_done = k.sflag(grid=True), k.sflag(grid=True)
  sf_cred = k.sflag(col_h, grid=True) if col_h > 1 else None
  tid_base = k.alloc_tids(ahead if col_h > 1 else depth, noc=0)

  with k.if_(k.core_id.eq(0)):
    k.dma_read(meta_p, table, panels * 2048)
  collectives.mcast_all(k, meta_p, panels * 2048, workers=workers, rows=MM_ROWS)
  n_tot = k.sld(meta_p, 16)
  n_pan = (n_tot + 31) >> 5

  def load_q_head(p, h):
    with k.dma_batch():
      k.dma_read(lq, q_p, kvb, ext_off=(p * (nh * HT) + h * HT) * 2048)
      k.dma_read(lgate, gate_p, kvb, ext_off=(p * (nh * HT) + h * HT) * 2048)
      k.dma_read(lr_raw, rv_p, 2048, ext_off=(p * (nh // 2) + (h >> 1)) * 2048)
      k.dma_read(lsk_raw, sink_p, 2048, ext_off=p * 2048)
    f_src = (h & 1) * 512
    with k.loop(0, 32) as r:
      ro = bh.tile_row_off(r)
      with k.loop(0, 8) as w:
        k.sst(lr, ro + w * 4, k.sld(lr_raw, ro + f_src + w * 4))
        k.sst(lr, ro + 512 + w * 4, 0)
    with k.loop(0, 32) as r:
      ro = bh.tile_row_off(r)
      sv = k.sld16(lsk_raw, ro + (h >> 4) * 512 + (h & 15) * 2)
      word = sv | (sv << 16)
      with k.loop(0, 8) as w:
        k.sst(lsk, ro + w * 4, word)
        k.sst(lsk, ro + 512 + w * 4, word)

  def far_step(O, m_cur, l_cur, kv_l1):
    S = k.dst_zeros(8)
    for t in range(HT):
      k.mvmul_tile(S, b=(lq, t * 2048, dtypes.bf16), a=(lkv, kv_l1 + t * 2048, dtypes.bf16), fid=4, xpose_a=True)
    tmp = k.tile_max(S)
    tmp -= m_cur
    k.maximum(tmp, 0.0, out=tmp)
    m_cur += tmp
    k.neg(tmp, out=tmp)
    S -= m_cur
    k.exp(S, out=S)
    k.store(lp, S, dtypes.bf16)
    k.exp(tmp, out=tmp)
    l_cur *= tmp
    k.tile_sum(S, out=S)
    l_cur += S
    for t in range(HT):
      O[t] *= tmp
      k.mvmul_tile(O[t], b=(lp, 0, dtypes.bf16) if t == 0 else None,
                    a=(lkv, kv_l1 + kvb + t * 2048, dtypes.bf16), fid=4, keep_b=t + 1 < HT)

  def near_step(O, kv_l1, m_dist):
    S = k.dst_zeros(8)
    for t in range(HT):
      k.mvmul_tile(S, b=(lq, t * 2048, dtypes.bf16), a=(lkv, kv_l1 + t * 2048, dtypes.bf16), fid=4, xpose_a=True)
    with k.if_(m_dist.le(32)):
      k.dma_read(lrp, rp_tiles, 4096, ext_off=m_dist * 2048)
      prev, curr = k.dst_zeros(8), k.dst_zeros(8)
      k.mvmul_tile(prev, b=(lr, 0, dtypes.bf16), a=(lrp, 0, dtypes.bf16), fid=4, keep_b=True)
      k.mvmul_tile(curr, a=(lrp, 2048, dtypes.bf16), fid=4)
      k.store(lrm, prev, dtypes.bf16)
      k.store(lrm, curr, dtypes.bf16, off=2048)
      S += k.relative_shift(k.load(lrm, dtypes.bf16, faces=8, off=2048), k.load(lrm, dtypes.bf16, faces=8))
    with k.if_(m_dist.eq(0)):
      k.col_mask(S, Cmp.GT, 0, MASK, causal=True)
    with k.if_(sliding & m_dist.eq(32)):
      k.col_mask(S, Cmp.LE, 0, MASK, causal=True)
    m_old = k.load(lm, dtypes.fp32, faces=8)
    d = k.minimum(m_old - k.tile_max(S), 0.0)
    m_new = m_old - d
    k.store(lm, m_new, dtypes.fp32)
    P_w = k.exp(S - m_new)
    k.store(lp, P_w, dtypes.bf16)
    ps = k.tile_sum(P_w)
    alpha = k.exp(d)
    k.store(ll, k.load(ll, dtypes.fp32, faces=8) * alpha + ps, dtypes.fp32)
    for t in range(HT):
      O[t] *= alpha
      k.mvmul_tile(O[t], b=(lp, 0, dtypes.bf16) if t == 0 else None,
                    a=(lkv, kv_l1 + kvb + t * 2048, dtypes.bf16), fid=4, keep_b=t + 1 < HT)

  def finish_out(O, p, h):
    rl = k.rcp(k.load(ll, dtypes.fp32, faces=8))
    for t in range(HT):
      k.store(lo, O[t] * rl * k.sigmoid(k.load(lgate, dtypes.bf16, faces=8, off=t * 2048)), dtypes.bf16, off=t * 2048)
    k.dma_write(out_p, lo, kvb, ext_off=(p * (nh * HT) + h * HT) * 2048, noc=0)

  if col_h > 1:
    assert sf_cred is not None
    n_cols = workers // MM_ROWS + int(workers % MM_ROWS >= col_h)
    col_rect = bh.Rect(k.core_x, 1, k.core_x, col_h - 1)
    lead = k.core_y.eq(0)
    with k.if_(k.core_x.lt(n_cols) & k.core_y.lt(col_h)):
      n_ug = n_pan * GQA
      n_ct_g = (n_ug + col_h - 1) // col_h
      n_ct = nkv * n_ct_g
      s_base = k.var(0)
      # Divide the ordered KV scan of each head group into n_cols equal shares.
      # A column owns n_ct consecutive shares. Process its groups in reverse so
      # a group crossing a column boundary sends its prefix before its suffix waits.
      split = sliding.eq(0) & k.sld(meta_p, 0).ge(4096) & n_ct.gt(n_cols) & (n_ct % n_cols).ne(0)
      left = k.core_x * n_ct
      right = left + n_ct
      first, last = left // n_cols, (right - 1) // n_cols
      waves = (n_ct + n_cols - 1) // n_cols
      n_rounds = waves + split * (last - first + 1 - waves)
      state_bytes = (2 + HT) * 4096
      state_in = k.l1(state_bytes, grid=True)
      state_out = k.l1(state_bytes)
      sf_state = k.sflag(grid=True)
      with k.loop(0, n_rounds) as rnd:
        rem = n_ct - rnd * n_cols
        cnt = n_cols + (rem - n_cols) * rem.lt(n_cols)
        with k.if_(split | k.core_x.lt(cnt)):
          odd = rnd & 1
          normal = rnd * n_cols + k.core_x + odd * (cnt - 1 - 2 * k.core_x)
          ct = normal + split * (last - rnd - normal)
          g = ct // n_ct_g
          cg = ct % n_ct_g
          u0 = cg * col_h
          u_my = u0 + k.core_y
          u_act = u_my.lt(n_ug)
          u_last = u0 + (col_h - 1)
          u_last = u_last - (u_last - (n_ug - 1)) * u_last.gt(n_ug - 1)
          p_lo, p_hi = u0 // GQA, u_last // GQA
          b_q_min = k.sld(meta_p, (p_lo * 32) * 64) >> 5
          b_q_max = k.sld(meta_p, (p_hi * 32) * 64) >> 5
          kv_base = k.sld(meta_p, (p_lo * 32) * 64 + TAB_POOL + sliding * (TAB_RING - TAB_POOL))
          b_lo_col = ((b_q_min - 32) * b_q_min.gt(32)) * sliding
          nb_col = b_q_max - b_lo_col + 1
          nb_far = (b_q_min - 32 - b_lo_col) * b_q_min.gt(b_lo_col + 32)

          start_share = split * (left - ct * n_cols) * left.gt(ct * n_cols)
          end_share = n_cols - split * ((ct + 1) * n_cols - right) * right.lt((ct + 1) * n_cols)
          skip = (nb_col * start_share) // n_cols
          stop = (nb_col * end_share) // n_cols
          b_lo_col = b_lo_col + skip
          nb_col = stop - skip
          nb_far = nb_far - (nb_far - stop) * nb_far.gt(stop)
          nb_far = (nb_far - skip) * nb_far.gt(skip)

          def issue_col_kv(bi, s_abs):
            B = b_lo_col + bi
            slot = s_abs % depth
            tid = tid_base + (s_abs % ahead)
            with k.if_(s_abs.ge(depth)):
              for y_i in range(1, col_h):
                k.wait(sf_cred, s_abs + 1 - depth, idx=y_i, role="brisc")
              k.wait(sf_done, s_abs + 1 - depth, role="brisc")
            kv_off = ((kv_base + B % nblk) * (nkv * HT) + g * HT) * 2048
            k.dma_read(lkv, kcache, kvb, l1_off=slot * 2 * kvb, ext_off=kv_off, tid=tid)
            k.dma_read(lkv, vcache, kvb, l1_off=slot * 2 * kvb + kvb, ext_off=kv_off, tid=tid)

          def step_col_begin(bi):
            s = s_base + bi
            slot = s % depth
            with k.if_(lead) as is_ld:
              k.dma_wait(tid_base + (s % ahead), noc=0)
              k.dma_mcast(lkv, lkv, col_rect, 2 * kvb, sf_a, s + 1, noc=0, off=slot * 2 * kvb, include_self=False)
              k.sync_set(sf_a, s + 1, role="brisc")
              with k.if_((bi + ahead).lt(nb_col)):
                issue_col_kv(bi + ahead, s + ahead)
            with k.else_(is_ld):
              with k.if_(s.gt(0)):
                k.wait(sf_done, s, role="brisc")
                k.sync_add(sf_cred, 1, idx=k.core_y, remote=(k.core_x, 0), noc=0)
            k.wait(sf_a, s + 1, role="trisc0")
            return slot * 2 * kvb

          def step_col_end(bi):
            k.sync_set(sf_done, s_base + bi + 1, role="trisc0")

          with k.if_(lead):
            with k.loop(0, ahead) as i0:
              with k.if_(i0.lt(nb_col)):
                issue_col_kv(i0, s_base + i0)

          with k.if_(u_act) as active_u:
            p = u_my // GQA
            h = g * GQA + (u_my % GQA)
            b_q = k.sld(meta_p, (p * 32) * 64) >> 5
            b_lo = ((b_q - 32) * b_q.gt(32)) * sliding
            load_q_head(p, h)
            m_cur = k.load(lsk, dtypes.bf16, faces=8)
            l_cur = k.vimm(1.0, 8)
            O = [k.dst_zeros(8) for _ in range(HT)]
            with k.if_(start_share.gt(0)):
              k.wait(sf_state, 1, role="trisc0")
              for i, val in enumerate([m_cur, l_cur, *O]):
                k.load(state_in, dtypes.fp32, faces=8, off=i * 4096, out=val)
            with k.loop(0, nb_far) as bi:
              kv_l1 = step_col_begin(bi)
              far_step(O, m_cur, l_cur, kv_l1)
              step_col_end(bi)
            k.store(lm, m_cur, dtypes.fp32)
            k.store(ll, l_cur, dtypes.fp32)
            with k.loop(nb_far, nb_col) as bi:
              kv_l1 = step_col_begin(bi)
              B = b_lo_col + bi
              with k.if_(B.ge(b_lo) & B.le(b_q)):
                near_step(O, kv_l1, b_q - B)
              step_col_end(bi)
            with k.if_(end_share.lt(n_cols)) as continues:
              # Send the online state at its original FP32 precision in KV order.
              for i, val in enumerate([k.load(lm, dtypes.fp32, faces=8), k.load(ll, dtypes.fp32, faces=8), *O]):
                k.store(state_out, val, dtypes.fp32, off=i * 4096)
              k.dma_put(state_in, state_out, (k.core_x + 1, k.core_y), state_bytes, flag=sf_state)
            with k.else_(continues):
              finish_out(O, p, h)
          with k.else_(active_u):
            with k.loop(0, nb_col) as bi:
              step_col_begin(bi)
              step_col_end(bi)
          s_base.set(s_base + nb_col)

      with k.if_(s_base.gt(0)):
        with k.if_(lead) as is_ld:
          for y_i in range(1, col_h):
            k.wait(sf_cred, s_base, idx=y_i, role="brisc")
        with k.else_(is_ld):
          k.wait(sf_done, s_base, role="brisc")
          k.sync_add(sf_cred, 1, idx=k.core_y, remote=(k.core_x, 0), noc=0)
        k.wait(sf_a, s_base, role="brisc")
  else:
    s_base = k.var(0)
    n_units = n_pan * nh
    with k.for_units(n_units, workers) as (uj, u_raw):
      rem = n_units - uj * workers
      cnt = workers + (rem - workers) * rem.lt(workers)
      odd = uj & 1
      u = u_raw + odd * (cnt - 1 - 2 * k.core_id)
      p, h = u // nh, u % nh
      g = h // GQA
      pos0 = k.sld(meta_p, (p * 32) * 64)
      kv_base = k.sld(meta_p, (p * 32) * 64 + TAB_POOL + sliding * (TAB_RING - TAB_POOL))
      b_q = pos0 >> 5
      b_lo = ((b_q - 32) * b_q.gt(32)) * sliding
      nb = b_q - b_lo + 1
      nb_far = (b_q - 32 - b_lo) * b_q.gt(b_lo + 32)
      load_q_head(p, h)

      def issue_solo(bi, s_abs):
        B = b_lo + bi
        slot = s_abs % depth
        tid = tid_base + slot
        with k.if_(s_abs.ge(depth)):
          k.wait(sf_done, s_abs + 1 - depth, role="brisc")
        kv_off = ((kv_base + B % nblk) * (nkv * HT) + g * HT) * 2048
        k.dma_read(lkv, kcache, kvb, l1_off=slot * 2 * kvb, ext_off=kv_off, tid=tid)
        k.dma_read(lkv, vcache, kvb, l1_off=slot * 2 * kvb + kvb, ext_off=kv_off, tid=tid)

      with k.loop(0, ahead) as i0:
        with k.if_(i0.lt(nb)):
          issue_solo(i0, s_base + i0)

      m_cur = k.load(lsk, dtypes.bf16, faces=8)
      l_cur = k.vimm(1.0, 8)
      O = [k.dst_zeros(8) for _ in range(HT)]
      with k.loop(0, nb_far) as bi:
        s = s_base + bi
        slot = s % depth
        k.dma_wait(tid_base + slot, noc=0)
        k.sync_set(sf_a, s + 1, role="brisc")
        with k.if_((bi + ahead).lt(nb)):
          issue_solo(bi + ahead, s + ahead)
        k.wait(sf_a, s + 1, role="trisc0")
        far_step(O, m_cur, l_cur, slot * 2 * kvb)
        k.sync_set(sf_done, s + 1, role="trisc0")
      k.store(lm, m_cur, dtypes.fp32)
      k.store(ll, l_cur, dtypes.fp32)
      with k.loop(nb_far, nb) as bi:
        s = s_base + bi
        slot = s % depth
        k.dma_wait(tid_base + slot, noc=0)
        k.sync_set(sf_a, s + 1, role="brisc")
        with k.if_((bi + ahead).lt(nb)):
          issue_solo(bi + ahead, s + ahead)
        k.wait(sf_a, s + 1, role="trisc0")
        near_step(O, slot * 2 * kvb, b_q - (b_lo + bi))
        k.sync_set(sf_done, s + 1, role="trisc0")
      s_base.set(s_base + nb)
      finish_out(O, p, h)


# ---- 4. Token-Bucketed Grouped MoE for M >= 256 Prefill (14 Experts in Parallel, Channel-Major Scatter) ----

EXP_PLAN_BYTES = 64 + EXPERTS * 16  # [n_used, total_panels, ...] + 128 x (e, pbase, npan, pad)


@bh.kernel
def k_moe_topk_p(k, rlog_p, bias, table, sel_p, *, panels: int, workers: int):
  """Parallel top-8 + normalized FP32 route weights across all M = 32*P tokens.
  sel_p[tok] = (8 expert ids u32, 8 normalized route weights fp32 bits) = 64 B/tok."""
  et = EXPERTS // 32
  rows = 4
  meta = k.l1(64)
  ll, lbias, ls, lsb = (k.l1(et * 4096) for _ in range(4))
  lsc_in, lsc_out, picks = k.l1(4096), k.l1(4096), k.l1(rows * 64)
  k.dma_read(meta, table, 64)
  k.dma_read(lbias, bias, et * 4096)
  n_tot = k.sld(meta, 16)
  with k.for_units(panels * (32 // rows), workers) as (_, unit):
    tok = unit * rows
    with k.if_(tok.lt(n_tot)):
      remaining = n_tot - tok
      count = remaining - (remaining - rows) * remaining.gt(rows)
      with k.dma_batch():
        with k.loop(0, et) as t:
          for face in (0, 1024):
            k.dma_read(ll, rlog_p, rows * 64, l1_off=t * 4096 + face,
                        ext_off=((tok >> 5) * et + t) * 4096 + bh.tile_row_off(tok & 31, dtypes.fp32) + face)
      for t in range(et):
        sg = k.sigmoid(k.load(ll, dtypes.fp32, faces=8, off=t * 4096))
        k.store(ls, sg, dtypes.fp32, off=t * 4096)
        k.store(lsb, sg + k.load(lbias, dtypes.fp32, faces=8, off=t * 4096), dtypes.fp32, off=t * 4096)
      k.l1_zero(lsc_in, 0, 2048)
      with k.loop(0, count) as row:
        _ink._router_top8(k, row, ls, lsb, picks, out_off=row * 64)
        k.l1_copy(lsc_in, row * 64, picks, row * 64 + 32, 32)
      sc = k.load(lsc_in, dtypes.fp32, faces=8)
      k.store(lsc_out, sc * k.rcp(k.tile_sum(sc) + 1e-20) * ROUTE_SCALE, dtypes.fp32)
      with k.loop(0, count) as row:
        k.l1_copy(picks, row * 64 + 32, lsc_out, row * 64, 32)
      k.dma_write(sel_p, picks, count * 64, ext_off=tok * 64, noc=0)


@bh.kernel
def k_moe_bucket_plan(k, sel_p, table, exp_plan, pan_meta, tok_scatter, *, panels: int, max_pan: int, workers: int = 1):
  """Stable token bucketing over contiguous token shards. exp_plan holds (expert, first panel, panel count, 0)
  after its 64-byte header. pan_meta maps expert slots to (token or 0xFFFF, weight), and tok_scatter is the inverse."""
  shard = (panels * 32 + workers - 1) // workers
  base = k.core_id * shard
  meta_p = k.l1(64)
  lsel = k.l1(shard * 64)
  counts = k.l1(EXPERTS * 4)
  all_counts = k.l1(workers * EXPERTS * 4, grid=True)
  ready = k.sflag(grid=True)
  starts, cursors, ends = (k.l1(EXPERTS * 4) for _ in range(3))
  lplan = k.l1(EXP_PLAN_BYTES)
  lpmeta = k.l1(max_pan * 256)
  lscat = k.l1(shard * 32)

  k.dma_read(meta_p, table, 64)
  n_tot = k.sld(meta_p, 16)
  n = (n_tot - base) * n_tot.gt(base)
  n = n - (n - shard) * n.gt(shard)
  k.l1_zero(counts, 0, EXPERTS * 4)
  with k.if_(n.gt(0)):
    k.dma_read(lsel, sel_p, n * 64, ext_off=base * 64)
  with k.loop(0, n) as t:
    for ki in range(TOP_K):
      off = k.sld(lsel, t * 64 + ki * 4) * 4
      k.sst(counts, off, k.sld(counts, off) + 1)
  k.dma_put(all_counts, counts, (0, 0), EXPERTS * 4, dst_off=k.core_id * EXPERTS * 4, flag=ready)
  with k.if_(k.core_id.eq(0)):
    k.wait(ready, workers, role="brisc")
  collectives.mcast_all(k, all_counts, workers * EXPERTS * 4, workers=workers, rows=MM_ROWS, wait_roles=("brisc",))

  n_used, pbase = k.var(0), k.var(0)
  with k.loop(0, EXPERTS) as e:
    before, total = k.var(0), k.var(0)
    for w in range(workers):
      cnt = k.sld(all_counts, (w * EXPERTS + e) * 4)
      before.set(before + cnt * k.core_id.gt(w))
      total.set(total + cnt)
    start = pbase * 32 + before
    k.sst(starts, e * 4, start)
    k.sst(cursors, e * 4, start)
    with k.if_(total.gt(0)):
      npan = (total + 31) >> 5
      off = 64 + n_used * 16
      k.sst(lplan, off, e)
      k.sst(lplan, off + 4, pbase)
      k.sst(lplan, off + 8, npan)
      k.sst(lplan, off + 12, 0)
      pbase.set(pbase + npan)
      n_used.set(n_used + 1)
    local = k.sld(counts, e * 4)
    end = start + local
    # The worker holding the final token for this expert also writes its padding.
    end = end + (pbase * 32 - end) * (local.gt(0) & (before + local).eq(total))
    k.sst(ends, e * 4, end)

  with k.if_(k.core_id.eq(0)):
    k.sst(lplan, 0, n_used)
    k.sst(lplan, 4, pbase)
    k.dma_write(exp_plan, lplan, EXP_PLAN_BYTES, noc=0)
  with k.loop(0, n) as t:
    for ki in range(TOP_K):
      off = k.sld(lsel, t * 64 + ki * 4) * 4
      slot = k.sld(cursors, off)
      k.sst(cursors, off, slot + 1)
      k.sst(lpmeta, slot * 8, base + t)
      k.sst(lpmeta, slot * 8 + 4, k.sld(lsel, t * 64 + 32 + ki * 4))
      k.sst(lscat, t * 32 + ki * 4, slot)
  with k.if_(n.gt(0)):
    k.dma_write(tok_scatter, lscat, n * 32, ext_off=base * 32, noc=0)
    with k.loop(0, EXPERTS) as e:
      start, end = k.sld(starts, e * 4), k.sld(ends, e * 4)
      with k.if_(end.gt(start)):
        with k.loop(k.sld(cursors, e * 4), end) as pad:
          k.sst(lpmeta, pad * 8, 0xFFFF)
          k.sst(lpmeta, pad * 8 + 4, 0)
        k.dma_write(pan_meta, lpmeta, (end - start) * 8, l1_off=start * 8, ext_off=start * 8, noc=0)


@bh.kernel
def k_moe_gather_x(k, hm_p, exp_plan, pan_meta, x_exp, *, panels: int, max_pan: int, workers: int):
  """Gather hm_p [P, DT, 1024] into compact expert-grouped panels x_exp [total_pan, DT, 1024].
  Splits DT=72 channels into 7 panel slices (504 units across 138 workers -> max 4/7 per core!) and
  overlaps BRISC L1 gather with NCRISC (noc=1) double-buffered DRAM writes."""
  lplan = k.l1(64)
  lpmeta = k.l1(max_pan * 256)
  lsrc = k.l1(panels * 2048)
  ldst = k.l1(2048, depth=2)

  k.dma_read(lplan, exp_plan, 64)
  total_pan = k.sld(lplan, 4)

  SLICES = 7
  with k.for_units(DT * SLICES, workers) as (_, u):
    c, sl = u // SLICES, u % SLICES
    p_lo = (sl * total_pan) // SLICES
    p_hi = ((sl + 1) * total_pan) // SLICES
    with k.if_(p_lo.lt(p_hi)):
      with k.dma_batch():
        k.dma_read(lpmeta, pan_meta, (p_hi - p_lo) * 256, l1_off=p_lo * 256, ext_off=p_lo * 256)
        with k.loop(0, panels) as p:
          k.dma_read(lsrc, hm_p, 2048, l1_off=p * 2048, ext_off=(p * DT + c) * 2048)
      with k.loop(p_lo, p_hi) as pan:
        with k.loop(0, 32) as lr:
          tok = k.sld(lpmeta, (pan * 32 + lr) * 8)
          dst_off = bh.tile_row_off(lr)
          with k.if_(tok.lt(panels * 32)) as valid:
            copy_row16(k, ldst, dst_off, lsrc, (tok >> 5) * 2048 + bh.tile_row_off(tok & 31))
          with k.else_(valid):
            zero_row16(k, ldst, dst_off)
        k.dma_write(x_exp, ldst, 2048, ext_off=(pan * DT + c) * 2048, noc=1)


@bh.kernel
def k_moe_w13_prefill(k, x_exp, w13, exp_plan, pan_meta, act_exp, *, e_stride: int, pitch: int, group: int, w_dtype: bh.DType, max_pan: int, workers: int, depth: int = 4, inter_t: int = INTER_T):
  """Token-bucketed MoE W13 on all 138 workers: 14 experts in parallel (1 expert per column!).
  Each column reads its expert's compact panels (batches of up to 4) ONCE into L1, streams W13_e with 4-deep async
  prefetch reusing each weight tile across all panels in Dst, applies SwiGLU * route_w, and writes act_exp."""
  tb, kgroups = TILE_BYTES[w_dtype], DT // group
  gb = group * tb
  ncols = (workers + MM_ROWS - 1) // MM_ROWS
  last_rows = workers % MM_ROWS if (workers % MM_ROWS) else MM_ROWS
  last_x = workers // MM_ROWS
  PB_E = 4  # 4 gate + 4 up = 8 FP32 Dst tiles (100% Dst fill!)
  nslots = 2 * depth  # 8 slots for 4-deep async prefetch: slot (kg+depth)&7 is 4 steps past TRISC0!

  lplan = k.l1(EXP_PLAN_BYTES)
  lpmeta = k.l1(max_pan * 256)
  lx = k.l1(PB_E * DT * 2048, grid=True)  # 4 * 72 * 2048 = 576 KiB
  sf_x = k.sflag(grid=True)
  sf_done = k.sflag(grid=True)
  sf_cred = k.sflag(MM_ROWS, grid=True)
  lw = k.l1(nslots * 2 * gb, grid=True)
  sf_w = k.sflag(grid=True)
  sf_wd = k.sflag(grid=True)
  lgu_tmp = k.l1(2 * PB_E * 4096)         # spill FP32 gate/up tiles (32 KiB) so SwiGLU has full Dst headroom
  lwb = k.l1(4096)
  lo = k.l1(2048, depth=2)

  k.dma_read(lplan, exp_plan, EXP_PLAN_BYTES)
  k.dma_read(lpmeta, pan_meta, max_pan * 256)
  cx, cy = k.core_x, k.core_y
  epoch = k.var(0)
  x_seq = k.var(0)
  w_seq = k.var(0)
  tid_base = 4  # 4..7 for 4-deep async weight prefetch

  def wait_col_credits(target):
    for y in range(1, last_rows):
      k.wait(sf_cred, target, idx=y, role="brisc")
    if last_rows < MM_ROWS:
      with k.if_(cx.lt(last_x)):
        for y in range(last_rows, MM_ROWS):
          k.wait(sf_cred, target, idx=y, role="brisc")

  def emit_swiglu_store(g_dst, u_dst, pan, c):
    with k.loop(0, 32) as lr:
      k.sst(lwb, bh.tile_elem_off(lr, 0, dtypes.fp32), k.sld(lpmeta, (pan * 32 + lr) * 8 + 4))
    wb = k.col_bcast(k.load(lwb, dtypes.fp32, faces=8), 0)
    hg = k.tanh(g_dst * (1.0 / GC)) * GC * k.sigmoid(g_dst)
    hu = k.tanh(u_dst * (1.0 / UC)) * UC * wb
    k.store(lo, hg * hu, dtypes.bf16)
    k.dma_write(act_exp, lo, 2048, ext_off=(pan * inter_t + c) * 2048)

  n_local = (k.sld(lplan, 0) + ncols - 1 - cx) // ncols
  with k.loop(0, n_local) as i_e:
    np_e = k.sld(lplan, 64 + (cx + i_e * ncols) * 16 + 8)
    with k.loop(0, (np_e + PB_E - 1) // PB_E) as i_b:
      rem = np_e - i_b * PB_E
      cur_np = rem * rem.lt(PB_E) + PB_E * rem.ge(PB_E)
      with k.if_(epoch.gt(0) & cy.eq(0)):
        wait_col_credits(epoch)
      epoch.set(epoch + 1)
      x_end = x_seq + cur_np * kgroups
      with k.if_(cy.eq(0)):
        col_rect = bh.Rect(cx, 1, cx, (MM_ROWS - 1) - (MM_ROWS - last_rows) * cx.eq(last_x))
        pbase0 = k.sld(lplan, 64 + (cx + i_e * ncols) * 16 + 4) + i_b * PB_E
        k.dma_read(lx, x_exp, cur_np * DT * 2048, ext_off=pbase0 * DT * 2048)
        with k.loop(0, cur_np) as pi:
          with k.loop(0, kgroups) as kg:
            off_b = (pi * DT + kg * group) * 2048
            k.dma_mcast(lx, lx, col_rect, group * 2048, sf_x, x_seq + pi * kgroups + kg + 1,
                         noc=0, off=off_b, include_self=False)
        k.sync_set(sf_x, x_end, role="brisc")
      x_seq.set(x_end)
      k.wait(sf_x, x_seq, role="trisc0")

      with k.loop(0, (inter_t + last_rows - 1) // last_rows) as i_c:
        c = cy + i_c * (MM_ROWS - (MM_ROWS - last_rows) * cx.eq(last_x))
        with k.if_(c.lt(inter_t)):
          with k.loop(0, depth) as kg0:
            ext0 = k.sld(lplan, 64 + (cx + i_e * ncols) * 16) * e_stride + (kg0 * pitch + c) * gb
            k.dma_read(lw, w13, gb, l1_off=kg0 * 2 * gb, ext_off=ext0, tid=tid_base + kg0)
            k.dma_read(lw, w13, gb, l1_off=kg0 * 2 * gb + gb, ext_off=ext0 + inter_t * gb, tid=tid_base + kg0)

          def project_panels(count):
            acc_g = [k.dst_zeros(8) for _ in range(count)]
            acc_u = [k.dst_zeros(8) for _ in range(count)]
            with k.loop(0, kgroups) as kg:
              k.dma_wait(tid_base + (kg & (depth - 1)))
              w_seq.set(w_seq + 1)
              k.sync_set(sf_w, w_seq, role="brisc")
              with k.if_((kg + depth).lt(kgroups)):
                with k.if_(w_seq.gt(depth)):
                  k.wait(sf_wd, w_seq - depth, role="brisc")
                ext_n = k.sld(lplan, 64 + (cx + i_e * ncols) * 16) * e_stride + ((kg + depth) * pitch + c) * gb
                nslot = ((kg + depth) & (nslots - 1)) * 2 * gb
                k.dma_read(lw, w13, gb, l1_off=nslot, ext_off=ext_n, tid=tid_base + ((kg + depth) & (depth - 1)))
                k.dma_read(lw, w13, gb, l1_off=nslot + gb, ext_off=ext_n + inter_t * gb, tid=tid_base + ((kg + depth) & (depth - 1)))
              k.wait(sf_w, w_seq, role="trisc0")
              slot_off = (kg & (nslots - 1)) * 2 * gb
              with k.loop(0, group) as gi:
                x_k = kg * group + gi
                if count == 1:
                  k.mvmul_tile(acc_g[0], b=(lx, x_k * 2048, dtypes.bf16), a=(lw, slot_off + gi * tb, w_dtype), keep_b=True)
                  k.mvmul_tile(acc_u[0], a=(lw, slot_off + gb + gi * tb, w_dtype))
                else:
                  for p_i in range(count):
                    k.mvmul_tile(acc_g[p_i],
                                  a=(lw, slot_off + gi * tb, w_dtype) if p_i == 0 else None,
                                  b=(lx, (p_i * DT + x_k) * 2048, dtypes.bf16),
                                  keep_a=(p_i + 1 < count))
                  for p_i in range(count):
                    k.mvmul_tile(acc_u[p_i],
                                  a=(lw, slot_off + gb + gi * tb, w_dtype) if p_i == 0 else None,
                                  b=(lx, (p_i * DT + x_k) * 2048, dtypes.bf16),
                                  keep_a=(p_i + 1 < count))
              k.sync_set(sf_wd, w_seq, role="trisc0")
            first = k.sld(lplan, 64 + (cx + i_e * ncols) * 16 + 4) + i_b * PB_E
            if count == 1:
              emit_swiglu_store(acc_g[0], acc_u[0], first, c)
            else:
              for p_i in range(count):
                k.store(lgu_tmp, acc_g[p_i], dtypes.fp32, off=(p_i * 2) * 4096)
                k.store(lgu_tmp, acc_u[p_i], dtypes.fp32, off=(p_i * 2 + 1) * 4096)
              with k.loop(0, cur_np) as p_i:
                g_d = k.load(lgu_tmp, dtypes.fp32, faces=8, off=(p_i * 2) * 4096)
                u_d = k.load(lgu_tmp, dtypes.fp32, faces=8, off=(p_i * 2 + 1) * 4096)
                emit_swiglu_store(g_d, u_d, first + p_i, c)

          with k.if_(cur_np.eq(1)) as single:
            project_panels(1)
          with k.else_(single):
            with k.if_(cur_np.eq(2)) as pair:
              project_panels(2)
            with k.else_(pair):
              project_panels(PB_E)
          k.wait(sf_wd, w_seq, role="brisc")

      k.sync_set(sf_done, epoch, role="trisc0")
      k.wait(sf_done, epoch, role="brisc")
      with k.if_(cy.gt(0)):
        k.sync_add(sf_cred, 1, idx=cy, remote=(cx, 0), noc=0)

  with k.if_(epoch.gt(0) & cy.eq(0)):
    wait_col_credits(epoch)
  k.wait(sf_x, x_seq, role="brisc")


def _scatter_panels(k, max_pan):
  # W2 deposits channel c directly on the worker that scatters c in the next launch.
  size = max_pan * 2048
  return k.l1(size, at=bh.fw.L1_SIZE - size, grid=True)


@bh.kernel
def k_moe_w2_prefill(k, act_exp, w2, exp_plan, *, e_stride: int, pitch: int, group: int, w_dtype: bh.DType, max_pan: int, workers: int, depth: int = 4, inter_t: int = INTER_T):
  """Token-bucketed MoE W2 on all 138 workers: 14 experts in parallel (1 expert per column!).
  Sends compact BF16 panels to the scatter worker for each output channel."""
  tb, kgroups = TILE_BYTES[w_dtype], inter_t // group
  assert inter_t % group == 0 and kgroups >= depth, "the initial weight prefetch issues `depth` K-groups"
  gb = group * tb
  ncols = (workers + MM_ROWS - 1) // MM_ROWS
  last_rows = workers % MM_ROWS if (workers % MM_ROWS) else MM_ROWS
  last_x = workers // MM_ROWS
  PB_W2 = 4  # 4 * 36 * 2048 = 288 KiB L1 for act_exp
  nslots = 2 * depth

  lplan = k.l1(EXP_PLAN_BYTES)
  la = k.l1(PB_W2 * inter_t * 2048, grid=True)  # 288 KiB
  sf_a = k.sflag(grid=True)
  sf_done = k.sflag(grid=True)
  sf_cred = k.sflag(MM_ROWS, grid=True)
  lw = k.l1(nslots * gb, grid=True)
  sf_w = k.sflag(grid=True)
  sf_wd = k.sflag(grid=True)
  lo_p = k.l1(PB_W2 * 2048)
  scatter = _scatter_panels(k, max_pan)

  k.dma_read(lplan, exp_plan, EXP_PLAN_BYTES)
  cx, cy = k.core_x, k.core_y
  epoch = k.var(0)
  a_seq = k.var(0)
  w_seq = k.var(0)
  tid_base = 4

  def wait_col_credits(target):
    for y in range(1, last_rows):
      k.wait(sf_cred, target, idx=y, role="brisc")
    if last_rows < MM_ROWS:
      with k.if_(cx.lt(last_x)):
        for y in range(last_rows, MM_ROWS):
          k.wait(sf_cred, target, idx=y, role="brisc")

  n_local = (k.sld(lplan, 0) + ncols - 1 - cx) // ncols
  with k.loop(0, n_local) as i_e:
    np_e = k.sld(lplan, 64 + (cx + i_e * ncols) * 16 + 8)
    with k.loop(0, (np_e + PB_W2 - 1) // PB_W2) as i_b:
      rem = np_e - i_b * PB_W2
      cur_np = rem * rem.lt(PB_W2) + PB_W2 * rem.ge(PB_W2)
      with k.if_(epoch.gt(0) & cy.eq(0)):
        wait_col_credits(epoch)
      epoch.set(epoch + 1)
      a_end = a_seq + cur_np * kgroups
      with k.if_(cy.eq(0)):
        col_rect = bh.Rect(cx, 1, cx, (MM_ROWS - 1) - (MM_ROWS - last_rows) * cx.eq(last_x))
        pbase0 = k.sld(lplan, 64 + (cx + i_e * ncols) * 16 + 4) + i_b * PB_W2
        k.dma_read(la, act_exp, cur_np * inter_t * 2048, ext_off=pbase0 * inter_t * 2048)
        with k.loop(0, cur_np) as pi:
          with k.loop(0, kgroups) as kg:
            off_b = (pi * inter_t + kg * group) * 2048
            k.dma_mcast(la, la, col_rect, group * 2048, sf_a, a_seq + pi * kgroups + kg + 1,
                         noc=0, off=off_b, include_self=False)
        k.sync_set(sf_a, a_end, role="brisc")
      a_seq.set(a_end)
      k.wait(sf_a, a_seq, role="trisc0")

      with k.loop(0, (DT + last_rows - 1) // last_rows) as i_c:
        c = cy + i_c * (MM_ROWS - (MM_ROWS - last_rows) * cx.eq(last_x))
        with k.if_(c.lt(DT)):
          with k.loop(0, depth) as kg0:
            ext0 = k.sld(lplan, 64 + (cx + i_e * ncols) * 16) * e_stride + (kg0 * pitch + c) * gb
            k.dma_read(lw, w2, gb, l1_off=kg0 * gb, ext_off=ext0, tid=tid_base + kg0)
          def project_panels(count):
            acc = [k.dst_zeros(8) for _ in range(count)]
            with k.loop(0, kgroups) as kg:
              k.dma_wait(tid_base + (kg & (depth - 1)))
              w_seq.set(w_seq + 1)
              k.sync_set(sf_w, w_seq, role="brisc")
              with k.if_((kg + depth).lt(kgroups)):
                with k.if_(w_seq.gt(depth)):
                  k.wait(sf_wd, w_seq - depth, role="brisc")
                ext_n = k.sld(lplan, 64 + (cx + i_e * ncols) * 16) * e_stride + ((kg + depth) * pitch + c) * gb
                k.dma_read(lw, w2, gb, l1_off=((kg + depth) & (nslots - 1)) * gb, ext_off=ext_n, tid=tid_base + ((kg + depth) & (depth - 1)))
              k.wait(sf_w, w_seq, role="trisc0")
              slot = kg & (nslots - 1)
              with k.loop(0, group) as gi:
                a_k = kg * group + gi
                for p_i in range(count):
                  k.mvmul_tile(acc[p_i],
                                a=(lw, slot * gb + gi * tb, w_dtype) if p_i == 0 else None,
                                b=(la, (p_i * inter_t + a_k) * 2048, dtypes.bf16),
                                keep_a=(p_i + 1 < count))
              k.sync_set(sf_wd, w_seq, role="trisc0")
            for p_i in range(count):
              k.store(lo_p, acc[p_i], dtypes.bf16, off=p_i * 2048)

          with k.if_(cur_np.eq(1)) as single:
            project_panels(1)
          with k.else_(single):
            with k.if_(cur_np.eq(2)) as pair:
              project_panels(2)
            with k.else_(pair):
              project_panels(PB_W2)
          first_panel = k.sld(lplan, 64 + (cx + i_e * ncols) * 16 + 4) + i_b * PB_W2
          k.dma_put(scatter, lo_p, (c // MM_ROWS, c % MM_ROWS), cur_np * 2048, dst_off=first_panel * 2048, noc=1)
          k.wait(sf_wd, w_seq, role="brisc")

      k.sync_set(sf_done, epoch, role="trisc0")
      k.wait(sf_done, epoch, role="brisc")
      with k.if_(cy.gt(0)):
        k.sync_add(sf_cred, 1, idx=cy, remote=(cx, 0), noc=0)

  with k.if_(epoch.gt(0) & cy.eq(0)):
    wait_col_credits(epoch)
  k.wait(sf_a, a_seq, role="brisc")


@bh.kernel
def k_moe_scatter_conv_res(k, tok_scatter, taps, history, residual, table, out_x, *, panels: int, max_pan: int, norm: float, workers: int = DT, tp: int = 1):
  """72-core channel-major scatter + 8-expert TRISC1 sum + L1 mlp_sconv + FP32 residual add.
  Gathers eight expert rows per token from resident BF16 panels, sums them in Dst and applies the causal convolution.
  tp=2: each card's experts hold half of INTER, so the per-token FP32 sums are all-reduced across cards first."""
  assert tp in (1, 2) and workers == DT
  M = panels * 32
  lscat = k.l1(M * 32)
  meta_p = k.l1(panels * 2048)
  l_oexp = _scatter_panels(k, max_pan)
  l8 = k.l1(TOP_K * 2048)        # 8 tiles for TRISC1 sum
  ly_p = k.l1(panels * 2048, grid=True)     # all P summed BF16 panels in L1 for zero-DRAM-history sconv!
  sf_ly = k.sflag(grid=True)
  llag, ltap, lres = k.l1(3 * 2048), k.l1(4 * 2048), k.l1(4096)
  row64, lo_f32 = k.l1(64), k.l1(4096, depth=2)
  tps = _ink.TpSum(k, panels) if tp == 2 else None

  k.dma_read(lscat, tok_scatter, M * 32)
  k.dma_read(meta_p, table, panels * 2048)
  n_tot = k.sld(meta_p, 16)

  c = k.core_id
  with k.loop(0, panels) as p:
    p_base = p * 32
    with k.if_(p_base.lt(n_tot)):
      with k.loop(0, 32) as lr:
        tok = p_base + lr
        dst_ro = bh.tile_row_off(lr)
        with k.if_(tok.lt(n_tot)) as act:
          with k.loop(0, TOP_K) as kk:
            slot = k.sld(lscat, (tok * TOP_K + kk) * 4)
            copy_row16(k, l8, kk * 2048 + dst_ro, l_oexp, (slot >> 5) * 2048 + bh.tile_row_off(slot & 31))
        with k.else_(act):
          with k.loop(0, TOP_K) as kk:
            zero_row16(k, l8, kk * 2048 + dst_ro)
      acc = k.load(l8, dtypes.bf16, faces=8, off=0)
      for kk in range(1, TOP_K):
        acc += k.load(l8, dtypes.bf16, faces=8, off=kk * 2048)
      if tps is None: k.store(ly_p, acc, dtypes.bf16, off=p * 2048)
      else: tps.store(p, acc)
  if tps is not None:
    tps.exchange(0, nbytes=((n_tot + 31) >> 5) * 4096)
    with k.loop(0, panels) as p:
      with k.if_((p * 32).lt(n_tot)):
        k.store(ly_p, tps.total(0, p), dtypes.bf16, off=p * 2048)
  k.sync_set(sf_ly, 1, role="trisc2")
  k.wait(sf_ly, 1, role="brisc")
  k.wait(sf_ly, 1, role="trisc0")

  # Apply causal mlp_sconv + residual directly from resident ly_p
  _conv_p_epilogue(k, ly_p, c, llag, ltap, lres, row64, lo_f32, meta_p, taps, history, residual, out_x,
                   panels=panels, pb_start=0, pb=panels, ct=DT, resid=True, norm=norm, is_last_blk=True)


@bh.kernel
def k_extract_last_panel(k, blocks_p, x_p, ptab, dst_blocks, dst_x, dst_tab, *, panels: int, nblocks: int, workers: int = DT):
  """Copy only the single panel holding the last active token into 1-panel (dst_blocks, dst_x, dst_tab) for LM head."""
  meta_p = k.l1(panels * 2048)
  buf = k.l1(4096)
  out_tab = k.l1(2048)
  k.dma_read(meta_p, ptab, panels * 2048)
  last_tok = k.sld(meta_p, 16) - 1
  last_p = last_tok >> 5
  last_r = last_tok & 31
  with k.for_units(DT, workers) as (_, c):
    for b in range(nblocks):
      k.dma_read(buf, blocks_p, 4096, ext_off=((b * panels + last_p) * DT + c) * 4096)
      k.dma_write(dst_blocks, buf, 4096, ext_off=(b * DT + c) * 4096, noc=0)
    k.dma_read(buf, x_p, 4096, ext_off=(last_p * DT + c) * 4096)
    k.dma_write(dst_x, buf, 4096, ext_off=c * 4096, noc=0)
  with k.if_(k.core_id.eq(0)):
    with k.loop(0, 512) as w:
      k.sst(out_tab, w * 4, 0)
    src_off = last_tok * 64
    dst_off = last_r * 64
    k.sst(out_tab, dst_off + 0, k.sld(meta_p, src_off + 0))
    k.sst(out_tab, dst_off + 4, 1)
    k.sst(out_tab, dst_off + 8, k.sld(meta_p, src_off + 8))
    k.sst(out_tab, dst_off + 12, k.sld(meta_p, src_off + 12))
    k.sst(out_tab, 16, last_r + 1)
    k.dma_write(dst_tab, out_tab, 2048, noc=0)

