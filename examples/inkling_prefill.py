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
from tinybh import Cmp, DRAM, Host, dtypes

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


def rel_proj_tiles(rp: np.ndarray) -> np.ndarray:
  """Pack rel_logits_proj [16, 1024] into 32 BF16 tiles [32, 1024]: tile m holds rp[:, 32*m : 32*(m+1)] in rows 0..15."""
  rp = np.asarray(rp, dtype=np.float32)
  assert rp.shape == (D_REL, REL_EXTENT)
  out = np.zeros((32, 32, 32), dtype=np.float32)
  for m in range(32):
    out[m, :D_REL, :] = rp[:, m * 32:(m + 1) * 32]
  return f32_to_bf16(out.reshape(32, 2, 16, 2, 16).transpose(0, 1, 3, 2, 4).reshape(32, 1024))


# ---- 1. Multi-panel Block Mix / Message Gate / RMSNorm (72 workers, weights loaded ONCE for all P panels) ----

def k_copy_p(src: DRAM[dtypes.fp32], dst: DRAM[dtypes.fp32], *, panels: int, ntiles: int, workers: int):
  buf = bh.l1(4096, depth=2)
  with bh.for_units(panels * ntiles, workers) as (_, u):
    bh.dma_read(buf, src, 4096, ext_off=u * 4096)
    bh.dma_write(dst, buf, 4096, ext_off=u * 4096, noc=0)


def _mix_stats_into_lst(blocks, cur, lq, lx, lst, *,
                        nb: int, b0: int, nq: int, panels: int, p, pi, c, cur_dtype=dtypes.fp32):
  """Read panel `p` of blocks & cur into lx[pi*nv ..] and pack all <=32 mix stats into lst[pi*4096]."""
  nv = nb + 1
  nstat = mix_nstat(nb, nq, True)
  assert nstat <= 32
  cur_tb = TILE_BYTES[cur_dtype]
  xbase = pi * nv * 4096

  for j in range(nv):
    if j < nb:
      bh.dma_read(lx, blocks, 4096, l1_off=xbase + j * 4096, ext_off=(((b0 + j) * panels + p) * DT + c) * 4096)
    else:
      bh.dma_read(lx, cur, cur_tb, l1_off=xbase + j * 4096, ext_off=(p * DT + c) * cur_tb)

  def load_x(j: int):
    return bh.load(lx, dtypes.fp32 if j < nb else cur_dtype, faces=8, off=xbase + j * 4096)

  packed = bh.zeros(8)
  s = 0
  for j in range(nv):
    xj = load_x(j)
    bh.col_insert(packed, bh.tile_sum(xj * xj), s); s += 1
  for j in range(nv):
    for k2 in range(j + 1, nv):
      bh.col_insert(packed, bh.tile_sum(load_x(j) * load_x(k2)), s); s += 1
  for q in range(nq):
    for j in range(nv):
      bh.col_insert(packed, bh.tile_sum(bh.load(lq, dtypes.fp32, faces=8, off=q * 4096) * load_x(j)), s); s += 1
  bh.store(lst, packed, dtypes.fp32, off=pi * 4096)


def _mix_apply_from_l1(lx, lst, lrk, lc, lo_h, lhr, *,
                       nb: int, nq: int, pi, cur_dtype=dtypes.fp32, lo_h_base=0):
  """Apply block mix for panel slot `pi` using reduced lst[pi*4096] and resident lx[pi*nv..].
  Writes FP32 outputs to lo_h[lo_h_base + q*4096] and BF16 unit-RMS to lhr[q*2048]."""
  nv = nb + 1
  npair = nv * (nv - 1) // 2
  inv_d, inv_sqrt_d = 1.0 / D, 1.0 / math.sqrt(D)
  xbase = pi * nv * 4096
  st_off = pi * 4096

  def load_x(j: int):
    return bh.load(lx, dtypes.fp32 if j < nb else cur_dtype, faces=8, off=xbase + j * 4096)

  CO = lambda i: bh.load(lc, dtypes.fp32, faces=8, off=i * 4096)  # noqa: E731
  P_t = bh.load(lst, dtypes.fp32, faces=8, off=st_off)
  for k2 in range(nv):
    bh.store(lrk, bh.rsqrt(bh.col_bcast(P_t, k2) * inv_d + EPS), dtypes.fp32, off=k2 * 4096)

  for q in range(nq):
    qbase = nv + npair + q * nv
    P_q = bh.load(lst, dtypes.fp32, faces=8, off=st_off)
    m = None
    for k2 in range(nv):
      lk = bh.col_bcast(P_q, qbase + k2) * bh.load(lrk, dtypes.fp32, faces=8, off=k2 * 4096) * inv_sqrt_d
      bh.store(lc, lk, dtypes.fp32, off=k2 * 4096)
      m = lk if m is None else bh.maximum(m, lk)
    tot = None
    for k2 in range(nv):
      ek = bh.exp(CO(k2) - m)
      bh.store(lc, ek, dtypes.fp32, off=k2 * 4096)
      tot = ek if tot is None else tot + ek
    inv = bh.rcp(tot)
    o = None
    for k2 in range(nv):
      ck = CO(k2) * inv * bh.load(lrk, dtypes.fp32, faces=8, off=k2 * 4096)
      bh.store(lc, ck, dtypes.fp32, off=k2 * 4096)
      t = load_x(k2) * ck
      o = t if o is None else o + t
    bh.store(lo_h, o, dtypes.fp32, off=lo_h_base + q * 4096)
    P_g = bh.load(lst, dtypes.fp32, faces=8, off=st_off)
    n2 = None
    for k2 in range(nv):
      ck = CO(k2)
      t = ck * ck * bh.col_bcast(P_g, k2)
      n2 = t if n2 is None else n2 + t
    pii = 0
    for a in range(nv):
      for b2 in range(a + 1, nv):
        n2 = n2 + CO(a) * CO(b2) * bh.col_bcast(P_g, nv + pii) * 2.0
        pii += 1
    bh.store(lhr, bh.load(lo_h, dtypes.fp32, faces=8, off=lo_h_base + q * 4096) * bh.rsqrt(n2 * inv_d + EPS),
             dtypes.bf16, off=q * 2048)


def _blk_fence_begin(sf, blk):
  """BRISC must not refill per-block L1 inputs (lx, ...) for block blk until TRISC finished every use of block blk-1."""
  if isinstance(blk, bh.SVal):
    with bh.if_(blk.gt(0)):
      bh.wait(sf, blk, role="brisc")


def _blk_fence_end(sf, blk):
  if isinstance(blk, bh.SVal):
    bh.sync_set(sf, blk + 1, role="trisc2")


def k_mix_p(blocks: DRAM[dtypes.fp32], cur: DRAM[dtypes.fp32], queries: DRAM[dtypes.fp32], gamma: DRAM[dtypes.fp32],
            out: DRAM[dtypes.fp32], normed: DRAM[dtypes.bf16],
            *, panels: int, nb: int, b0: int, nq: int, has_out: bool, has_normed: bool, has_gamma: bool,
            gamma_per_q: bool, cur_dtype: bh.DType = dtypes.fp32, q0: int = 0):
  """Multi-panel Block Mix / RMSNorm on 8x9=72 workers: batches PB=min(8,P) panels into ONE all_reduce_sum!"""
  gx, gy = 8, 9
  pb = min(8, panels)
  assert panels % pb == 0
  n_blks = panels // pb
  nv = nb + 1
  nqq = max(nq, 1)
  inv_d = 1.0 / D
  cur_tb = TILE_BYTES[cur_dtype]
  lx = bh.l1(pb * nv * 4096)
  lq = bh.l1(nq * 4096) if nq else None
  lg = bh.l1((nqq if gamma_per_q else 1) * 4096) if has_gamma else None
  lst = bh.l1(pb * 4096, grid=True)
  lrk = bh.l1(nv * 4096) if nq else None
  lc = bh.l1(nv * 4096) if nq else None
  lo_h = bh.l1(nqq * 4096) if nq else None
  lhr = bh.l1(nqq * 2048) if nq else None
  lo = bh.l1(4096, depth=2) if has_out else None
  ln = bh.l1(2048, depth=2) if has_normed else None
  sf_blk = bh.sflag(grid=True)

  c = bh.core.x * gy + bh.core.y
  if nq:
    assert lq is not None
    for q in range(nq):
      bh.dma_read(lq, queries, 4096, l1_off=q * 4096, ext_off=((q0 + q) * DT + c) * 4096)
  if has_gamma:
    assert lg is not None
    for q in range(nqq if gamma_per_q else 1):
      bh.dma_read(lg, gamma, 4096, l1_off=q * 4096, ext_off=(q * DT + c) * 4096)

  def do_blk(blk):
    p0 = blk * pb
    ep = 1 if n_blks == 1 else (blk + 1)
    _blk_fence_begin(sf_blk, blk)
    if nq == 0:
      with bh.loop(0, pb) as pi:
        p = p0 + pi
        bh.dma_read(lx, cur, cur_tb, l1_off=pi * 4096, ext_off=(p * DT + c) * cur_tb)
        x0 = bh.load(lx, cur_dtype, faces=8, off=pi * 4096)
        bh.store(lst, bh.tile_sum(x0 * x0), dtypes.fp32, off=pi * 4096)
      bh.all_reduce_sum(lst, pb, gx=gx, gy=gy, epoch=ep)
      with bh.loop(0, pb) as pi:
        p = p0 + pi
        y = bh.load(lx, cur_dtype, faces=8, off=pi * 4096) * bh.rsqrt(bh.load(lst, dtypes.fp32, faces=8, off=pi * 4096) * inv_d + EPS)
        if has_gamma:
          assert lg is not None
          y = y * bh.load(lg, dtypes.fp32, faces=8)
        if has_out:
          assert lo is not None
          bh.store(lo, y, dtypes.fp32)
          bh.dma_write(out, lo, 4096, ext_off=(p * DT + c) * 4096)
        if has_normed:
          assert ln is not None
          bh.store(ln, y, dtypes.bf16)
          bh.dma_write(normed, ln, 2048, ext_off=(p * DT + c) * 2048)
    else:
      assert lq is not None and lrk is not None and lc is not None and lo_h is not None and lhr is not None
      with bh.loop(0, pb) as pi:
        _mix_stats_into_lst(blocks, cur, lq, lx, lst, nb=nb, b0=b0, nq=nq, panels=panels, p=p0 + pi, pi=pi, c=c, cur_dtype=cur_dtype)
      bh.all_reduce_sum(lst, pb, gx=gx, gy=gy, epoch=ep)
      with bh.loop(0, pb) as pi:
        p = p0 + pi
        _mix_apply_from_l1(lx, lst, lrk, lc, lo_h, lhr, nb=nb, nq=nq, pi=pi, cur_dtype=cur_dtype)
        for q in range(nq):
          if has_out:
            assert lo is not None
            bh.store(lo, bh.load(lo_h, dtypes.fp32, faces=8, off=q * 4096), dtypes.fp32)
            bh.dma_write(out, lo, 4096, ext_off=(((q0 + q) * panels + p) * DT + c) * 4096)
          if has_normed:
            assert ln is not None
            y = bh.load(lhr, dtypes.bf16, faces=8, off=q * 2048)
            if has_gamma:
              assert lg is not None
              y = y * bh.load(lg, dtypes.fp32, faces=8, off=(q if gamma_per_q else 0) * 4096)
            bh.store(ln, y, dtypes.bf16)
            bh.dma_write(normed, ln, 2048, ext_off=(((q0 + q) * panels + p) * DT + c) * 2048)
    _blk_fence_end(sf_blk, blk)

  if n_blks == 1:
    do_blk(0)
  else:
    with bh.loop(0, n_blks) as blk:
      do_blk(blk)


def k_attn_mix_gate_p(blocks: DRAM[dtypes.fp32], cur: DRAM[dtypes.fp32], queries: DRAM[dtypes.fp32], gamma: DRAM[dtypes.fp32],
                      msgs: DRAM[dtypes.fp32], msgn: DRAM[dtypes.bf16], gate_w: DRAM[dtypes.bf16], normed: DRAM[dtypes.bf16],
                      *, panels: int, nb: int, b0: int, nq: int, mi0: int):
  """Multi-panel loop-pass attention mix + 3 message gates + 3 RMSNorms: batches PB=4 panels per all_reduce_sum!"""
  gx, gy = 8, 9
  pb = min(4, panels)
  assert panels % pb == 0
  n_blks = panels // pb
  nv = nb + 1
  inv_d = 1.0 / D
  c = bh.core.x * gy + bh.core.y
  lx, lq = bh.l1(pb * nv * 4096), bh.l1(nq * 4096)
  lst, lrk, lc = bh.l1(pb * 4096, grid=True), bh.l1(nv * 4096), bh.l1(nv * 4096)
  lo_h, lhr = bh.l1(pb * nq * 4096), bh.l1(nq * 2048)
  lm, lmr, lwg = bh.l1(pb * 3 * 4096), bh.l1(3 * 2048), bh.l1(3 * 8 * 2048)
  lg_f32, lg_b16 = bh.l1(pb * 6 * 4096, grid=True), bh.l1(6 * 2048)
  lgated, lst_rms = bh.l1(pb * 3 * 4096), bh.l1(pb * 4096, grid=True)
  lgamma = bh.l1((3 if nq > 1 else 1) * 4096)
  ln = bh.l1(2048, depth=2)
  sf_blk = bh.sflag(grid=True)

  for q in range(nq):
    bh.dma_read(lq, queries, 4096, l1_off=q * 4096, ext_off=(q * DT + c) * 4096)
  for g_i in range(3):
    bh.dma_read(lwg, gate_w, 8 * 2048, l1_off=g_i * 8 * 2048, ext_off=(g_i * DT + c) * 8 * 2048)
  for q in range(3 if nq > 1 else 1):
    bh.dma_read(lgamma, gamma, 4096, l1_off=q * 4096, ext_off=(q * DT + c) * 4096)

  with bh.loop(0, n_blks) as blk:
    p0 = blk * pb
    ep = blk + 1
    _blk_fence_begin(sf_blk, blk)
    with bh.loop(0, pb) as pi:
      _mix_stats_into_lst(blocks, cur, lq, lx, lst, nb=nb, b0=b0, nq=nq, panels=panels, p=p0 + pi, pi=pi, c=c)
    bh.all_reduce_sum(lst, pb, gx=gx, gy=gy, epoch=ep)
    with bh.loop(0, pb) as pi:
      p = p0 + pi
      _mix_apply_from_l1(lx, lst, lrk, lc, lo_h, lhr, nb=nb, nq=nq, pi=pi, lo_h_base=pi * nq * 4096)
      for g_i in range(3):
        bh.dma_read(lm, msgs, 4096, l1_off=(pi * 3 + g_i) * 4096, ext_off=(((mi0 + g_i) * panels + p) * DT + c) * 4096)
        bh.dma_read(lmr, msgn, 2048, l1_off=g_i * 2048, ext_off=(((mi0 + g_i) * panels + p) * DT + c) * 2048)
      for g_i in range(3):
        hsrc = 0 if nq == 1 else g_i
        wbase = g_i * 8 * 2048
        g0, g1 = bh.zeros(8), bh.zeros(8)
        bh.mvmul_tile(g0, b=(lhr, hsrc * 2048, dtypes.bf16), a=(lwg, wbase + 0 * 2048, dtypes.bf16), fid=FID_BF16, keep_b=True)
        bh.mvmul_tile(g1, a=(lwg, wbase + 1 * 2048, dtypes.bf16), fid=FID_BF16)
        bh.mvmul_tile(g0, b=(lmr, g_i * 2048, dtypes.bf16), a=(lwg, wbase + 2 * 2048, dtypes.bf16), fid=FID_BF16, keep_b=True)
        bh.mvmul_tile(g1, a=(lwg, wbase + 3 * 2048, dtypes.bf16), fid=FID_BF16)
        bh.store(lg_f32, g0, dtypes.fp32, off=(pi * 6 + g_i * 2) * 4096)
        bh.store(lg_f32, g1, dtypes.fp32, off=(pi * 6 + g_i * 2 + 1) * 4096)
    bh.all_reduce_sum(lg_f32, pb * 6, gx=gx, gy=gy, epoch=ep)
    with bh.loop(0, pb) as pi:
      for t in range(6):
        bh.store(lg_b16, bh.load(lg_f32, dtypes.fp32, faces=8, off=(pi * 6 + t) * 4096), dtypes.bf16, off=t * 2048)
      packed = bh.zeros(8)
      for g_i in range(3):
        hsrc = 0 if nq == 1 else g_i
        wbase = g_i * 8 * 2048
        f, a = bh.zeros(8), bh.zeros(8)
        for k_i in (0, 1):
          bh.mvmul_tile(f, b=(lg_b16, (g_i * 2 + k_i) * 2048, dtypes.bf16), a=(lwg, wbase + (4 + k_i) * 2048, dtypes.bf16),
                        fid=FID_BF16, keep_b=True)
          bh.mvmul_tile(a, a=(lwg, wbase + (6 + k_i) * 2048, dtypes.bf16), fid=FID_BF16)
        y = (1.0 - bh.tanh(f)) * bh.load(lo_h, dtypes.fp32, faces=8, off=(pi * nq + hsrc) * 4096) + bh.tanh(a) * bh.load(lm, dtypes.fp32, faces=8, off=(pi * 3 + g_i) * 4096)
        bh.store(lgated, y, dtypes.fp32, off=(pi * 3 + g_i) * 4096)
        bh.col_insert(packed, bh.tile_sum(y * y), g_i)
      bh.store(lst_rms, packed, dtypes.fp32, off=pi * 4096)
    bh.all_reduce_sum(lst_rms, pb, gx=gx, gy=gy, epoch=ep)
    with bh.loop(0, pb) as pi:
      p = p0 + pi
      P_t = bh.load(lst_rms, dtypes.fp32, faces=8, off=pi * 4096)
      for g_i in range(3):
        r_inv = bh.rsqrt(bh.col_bcast(P_t, g_i) * inv_d + EPS)
        y = bh.load(lgated, dtypes.fp32, faces=8, off=(pi * 3 + g_i) * 4096) * r_inv * bh.load(lgamma, dtypes.fp32, faces=8, off=(0 if nq == 1 else g_i) * 4096)
        bh.store(ln, y, dtypes.bf16)
        bh.dma_write(normed, ln, 2048, ext_off=((g_i * panels + p) * DT + c) * 2048)
    _blk_fence_end(sf_blk, blk)


def k_mlp_mix_router_p(blocks: DRAM[dtypes.fp32], cur: DRAM[dtypes.fp32], queries: DRAM[dtypes.fp32], gamma: DRAM[dtypes.fp32],
                       msgs: DRAM[dtypes.fp32], msgn: DRAM[dtypes.bf16], gate_w: DRAM[dtypes.bf16],
                       router_w: DRAM[dtypes.bf16], normed: DRAM[dtypes.bf16], rlog_out: DRAM[dtypes.fp32],
                       *, panels: int, nb: int, b0: int, has_gate: bool, mi: int = 0):
  """Multi-panel MLP mix (+ optional gate) + RMSNorm + router logits [P, 4, 1024]: batches PB=8 panels per all_reduce!"""
  gx, gy = 8, 9
  pb = min(8, panels)
  assert panels % pb == 0
  n_blks = panels // pb
  nv = nb + 1
  et = EXPERTS // 32
  inv_d = 1.0 / D
  c = bh.core.x * gy + bh.core.y
  lx, lq = bh.l1(pb * nv * 4096), bh.l1(4096)
  lst, lrk, lc = bh.l1(pb * 4096, grid=True), bh.l1(nv * 4096), bh.l1(nv * 4096)
  lo_h, lhr = bh.l1(pb * 4096), bh.l1(2048)
  lgamma, lhm, lwr = bh.l1(4096), bh.l1(2048, grid=True), bh.l1(et * 2048)
  sf_hm, sf_hm_d = bh.sflag(grid=True), bh.sflag(grid=True)
  sf_blk, sf_rlog = bh.sflag(grid=True), bh.sflag(grid=True)
  lrlog = bh.l1(pb * et * 4096, grid=True)
  lm = bh.l1(pb * 4096) if has_gate else None
  lmr = bh.l1(2048) if has_gate else None
  lwg = bh.l1(8 * 2048) if has_gate else None
  lg_f32 = bh.l1(pb * 2 * 4096, grid=True) if has_gate else None
  lg_b16 = bh.l1(2 * 2048) if has_gate else None
  lst_rms = bh.l1(pb * 4096, grid=True) if has_gate else None

  bh.dma_read(lq, queries, 4096, ext_off=c * 4096)
  bh.dma_read(lgamma, gamma, 4096, ext_off=c * 4096)
  bh.dma_read(lwr, router_w, et * 2048, ext_off=c * et * 2048)
  if has_gate:
    assert lwg is not None
    bh.dma_read(lwg, gate_w, 8 * 2048, ext_off=c * 8 * 2048)

  def do_blk(blk):
    p0 = blk * pb
    ep = 1 if n_blks == 1 else (blk + 1)
    _blk_fence_begin(sf_blk, blk)
    with bh.loop(0, pb) as pi:
      _mix_stats_into_lst(blocks, cur, lq, lx, lst, nb=nb, b0=b0, nq=1, panels=panels, p=p0 + pi, pi=pi, c=c)
    bh.all_reduce_sum(lst, pb, gx=gx, gy=gy, epoch=ep)
    if has_gate:
      assert lm is not None and lmr is not None and lwg is not None and lg_f32 is not None and lg_b16 is not None and lst_rms is not None
      with bh.loop(0, pb) as pi:
        p = p0 + pi
        _mix_apply_from_l1(lx, lst, lrk, lc, lo_h, lhr, nb=nb, nq=1, pi=pi, lo_h_base=pi * 4096)
        bh.dma_read(lm, msgs, 4096, l1_off=pi * 4096, ext_off=((mi * panels + p) * DT + c) * 4096)
        bh.dma_read(lmr, msgn, 2048, ext_off=((mi * panels + p) * DT + c) * 2048)
        g0, g1 = bh.zeros(8), bh.zeros(8)
        bh.mvmul_tile(g0, b=(lhr, 0, dtypes.bf16), a=(lwg, 0, dtypes.bf16), fid=FID_BF16, keep_b=True)
        bh.mvmul_tile(g1, a=(lwg, 2048, dtypes.bf16), fid=FID_BF16)
        bh.mvmul_tile(g0, b=(lmr, 0, dtypes.bf16), a=(lwg, 2 * 2048, dtypes.bf16), fid=FID_BF16, keep_b=True)
        bh.mvmul_tile(g1, a=(lwg, 3 * 2048, dtypes.bf16), fid=FID_BF16)
        bh.store(lg_f32, g0, dtypes.fp32, off=(pi * 2) * 4096)
        bh.store(lg_f32, g1, dtypes.fp32, off=(pi * 2 + 1) * 4096)
      bh.all_reduce_sum(lg_f32, pb * 2, gx=gx, gy=gy, epoch=ep)
      with bh.loop(0, pb) as pi:
        for k_i in (0, 1):
          bh.store(lg_b16, bh.load(lg_f32, dtypes.fp32, faces=8, off=(pi * 2 + k_i) * 4096), dtypes.bf16, off=k_i * 2048)
        f, a = bh.zeros(8), bh.zeros(8)
        for k_i in (0, 1):
          bh.mvmul_tile(f, b=(lg_b16, k_i * 2048, dtypes.bf16), a=(lwg, (4 + k_i) * 2048, dtypes.bf16), fid=FID_BF16, keep_b=True)
          bh.mvmul_tile(a, a=(lwg, (6 + k_i) * 2048, dtypes.bf16), fid=FID_BF16)
        y = (1.0 - bh.tanh(f)) * bh.load(lo_h, dtypes.fp32, faces=8, off=pi * 4096) + bh.tanh(a) * bh.load(lm, dtypes.fp32, faces=8, off=pi * 4096)
        bh.store(lo_h, y, dtypes.fp32, off=pi * 4096)
        bh.store(lst_rms, bh.tile_sum(y * y), dtypes.fp32, off=pi * 4096)
      bh.all_reduce_sum(lst_rms, pb, gx=gx, gy=gy, epoch=ep)
      with bh.loop(0, pb) as pi:
        p = p0 + pi
        hm_d = bh.load(lo_h, dtypes.fp32, faces=8, off=pi * 4096) * bh.rsqrt(bh.load(lst_rms, dtypes.fp32, faces=8, off=pi * 4096) * inv_d + EPS) * bh.load(lgamma, dtypes.fp32, faces=8)
        with bh.if_(p.gt(0)):
          bh.wait(sf_hm_d, p, role="trisc2")
        bh.store(lhm, hm_d, dtypes.bf16)
        bh.sync_set(sf_hm, p + 1, role="trisc2")
        bh.wait(sf_hm, p + 1, role="brisc")
        bh.wait(sf_hm, p + 1, role="trisc0")
        bh.dma_write(normed, lhm, 2048, ext_off=(p * DT + c) * 2048, noc=0)
        for t in range(et):
          rt = bh.zeros(8)
          bh.mvmul_tile(rt, b=(lhm, 0, dtypes.bf16) if t == 0 else None, a=(lwr, t * 2048, dtypes.bf16),
                        fid=FID_BF16, keep_b=(t + 1 < et))
          bh.store(lrlog, rt, dtypes.fp32, off=(pi * et + t) * 4096)
        bh.sync_set(sf_hm_d, p + 1, role="brisc")
    else:
      with bh.loop(0, pb) as pi:
        p = p0 + pi
        _mix_apply_from_l1(lx, lst, lrk, lc, lo_h, lhr, nb=nb, nq=1, pi=pi)
        hm_d = bh.load(lhr, dtypes.bf16, faces=8) * bh.load(lgamma, dtypes.fp32, faces=8)
        with bh.if_(p.gt(0)):
          bh.wait(sf_hm_d, p, role="trisc2")
        bh.store(lhm, hm_d, dtypes.bf16)
        bh.sync_set(sf_hm, p + 1, role="trisc2")
        bh.wait(sf_hm, p + 1, role="brisc")
        bh.wait(sf_hm, p + 1, role="trisc0")
        bh.dma_write(normed, lhm, 2048, ext_off=(p * DT + c) * 2048, noc=0)
        for t in range(et):
          rt = bh.zeros(8)
          bh.mvmul_tile(rt, b=(lhm, 0, dtypes.bf16) if t == 0 else None, a=(lwr, t * 2048, dtypes.bf16),
                        fid=FID_BF16, keep_b=(t + 1 < et))
          bh.store(lrlog, rt, dtypes.fp32, off=(pi * et + t) * 4096)
        bh.sync_set(sf_hm_d, p + 1, role="brisc")
    bh.all_reduce_sum(lrlog, pb * et, gx=gx, gy=gy, epoch=ep)
    with bh.if_(c.eq(0)):
      bh.dma_write(rlog_out, lrlog, pb * et * 4096, ext_off=p0 * et * 4096, noc=0)
    _blk_fence_end(sf_blk, blk)
    if isinstance(blk, bh.SVal):
      # the next block's TRISC2 refills lrlog: wait until BRISC has written this block's logits out
      bh.sync_set(sf_rlog, blk + 1, role="brisc")
      bh.wait(sf_rlog, blk + 1, role="trisc2")

  if n_blks == 1:
    do_blk(0)
  else:
    with bh.loop(0, n_blks) as blk:
      do_blk(blk)


# ---- 2. Multi-panel Dense Projections (PB = 8 panels in Dst -> 1 weight load per 256 tokens!) ----

def _conv_p_epilogue(ly_p, col, llag, ltap, lres, row64, lo_f32, meta_p,
                     taps, history, residual, out, *, panels: int, pb_start, pb: int, ct: int,
                     resid: bool, norm: float, is_last_blk: bool):
  """Causal 4-tap depthwise conv across `pb` consecutive prompt panels in L1 `ly_p` [pb*2048 BF16].
  Only panel 0 (when pb_start==0) reads 3 rows from `history`; panels > 0 read lags directly from `ly_p[p-1]` in L1!"""
  with bh.loop(0, 4) as l:
    bh.dma_read(ltap, taps, 2048, l1_off=l * 2048, ext_off=(l * ct + col) * 2048)

  def from_history(dst_off, slot, pos, lag):
    with bh.if_(pos.ge(lag)) as ok:
      bh.dma_read(row64, history, 64, ext_off=((slot * 4 + ((pos - lag) & 3)) * ct + col) * 64)
      with bh.loop(0, 8) as w:
        bh.sst(llag, dst_off + w * 4, bh.sld(row64, w * 4))
        bh.sst(llag, dst_off + 512 + w * 4, bh.sld(row64, 32 + w * 4))
    with bh.else_(ok):
      zero_row16(llag, dst_off)

  n_tot = bh.sld(meta_p, 16)  # total active tokens in this M-token prefill chunk
  with bh.loop(0, pb) as pi:
    p = pb_start + pi
    p_base = p * 32
    with bh.if_(p_base.lt(n_tot)):
      if resid:
        assert lres is not None
        bh.dma_read(lres, residual, 4096, ext_off=(p * ct + col) * 4096)
      with bh.loop(0, 32) as lr:
        tok = p_base + lr
        with bh.if_(tok.lt(n_tot)):
          dst = bh.tile_row_off(lr)
          pos, slot = bh.sld(meta_p, tok * 64), bh.sld(meta_p, tok * 64 + 8)
          with bh.loop(1, 4) as lag:
            dst_off = (lag - 1) * 2048 + dst
            with bh.if_(lr.ge(lag)) as in_pan:
              copy_row16(llag, dst_off, ly_p, pi * 2048 + bh.tile_row_off(lr - lag))
            with bh.else_(in_pan):
              with bh.if_(pi.gt(0)) as in_prev:
                copy_row16(llag, dst_off, ly_p, (pi - 1) * 2048 + bh.tile_row_off(32 + lr - lag))
              with bh.else_(in_prev):
                from_history(dst_off, slot, pos, lag)
      # Commit the last <=4 active tokens of the entire chunk (and the last 4 of each non-final pb-block for the next block)
      with bh.loop(0, 32) as lr:
        tok = p_base + lr
        commit = tok.lt(n_tot) & ((tok + 4).ge(n_tot) if is_last_blk else ((tok + 4).ge(n_tot) | (pi.eq(pb - 1) & lr.ge(28))))
        with bh.if_(commit):
          pos, slot = bh.sld(meta_p, tok * 64), bh.sld(meta_p, tok * 64 + 8)
          src = pi * 2048 + bh.tile_row_off(lr)
          with bh.loop(0, 8) as w:
            bh.sst(row64, w * 4, bh.sld(ly_p, src + w * 4))
            bh.sst(row64, 32 + w * 4, bh.sld(ly_p, src + 512 + w * 4))
          bh.dma_write(history, row64, 64, ext_off=((slot * 4 + (pos & 3)) * ct + col) * 64, noc=0)

      dy = bh.load(ly_p, dtypes.bf16, faces=8, off=pi * 2048)
      res = dy + dy * bh.load(ltap, dtypes.bf16, faces=8, off=0)
      for l in range(1, 4):
        res += bh.load(llag, dtypes.bf16, faces=8, off=(l - 1) * 2048) * bh.load(ltap, dtypes.bf16, faces=8, off=l * 2048)
      res = res * norm
      if resid:
        assert lres is not None
        res += bh.load(lres, dtypes.fp32, faces=8)
      bh.store(lo_f32, res, dtypes.fp32)
      bh.dma_write(out, lo_f32, 4096, ext_off=(p * ct + col) * 4096)


def k_q_headnorm_p(x0: DRAM[dtypes.bf16], weights: DRAM[dtypes.u8], q_scale: DRAM[dtypes.bf16], r_scale: DRAM[dtypes.bf16],
                   q_out: DRAM[dtypes.bf16], rv_out: DRAM[dtypes.bf16], gate_out: DRAM[dtypes.bf16], sink_out: DRAM[dtypes.bf16],
                   tau: Host[dtypes.fp32],
                   *, panels: int, pb: int, k0: int, n: int, group: int, pitch: int, w_dtype: bh.DType,
                   workers: int, depth: int = 4, fid: int | None = None, use_tau: bool = False):
  """Multi-panel fused mm:q + headnorm(q) + headnorm(rv). Reuses each W_q fetch across `pb` (=8) panels in Dst!"""
  assert panels % pb == 0 and 1 <= pb <= 8 and workers >= H * HT
  kt, nt = k0 // 32, n // 32
  kgroups = kt // group
  tb = TILE_BYTES[w_dtype]
  gb = group * tb
  max_u = (nt + workers - 1) // workers
  n_blks = panels // pb

  ly_p = bh.l1(pb * 2048, grid=True)
  sf_ly = bh.sflag(grid=True)
  sf_ly_d = bh.sflag(grid=True)
  lq_peer = bh.l1(3 * pb * 2048, grid=True)
  sf_q = bh.sflag(n_blks, grid=True)
  lqs, lrs = bh.l1(HT * 2048), bh.l1(2048)
  lo, lo_q = bh.l1(2048, depth=2), bh.l1(HT * 2048)
  ltau = bh.l1(4096) if use_tau else None  # per-row log-scaling temperature of the current panel

  def issue_w(i, lw, l1_off, tid):
    rem = i % (max_u * kgroups)
    j_i, kg_i = rem // kgroups, rem % kgroups
    col_i = bh.core.id + j_i * workers
    col_c = col_i * col_i.lt(nt)
    bh.dma_read(lw, weights, gb, l1_off=l1_off, ext_off=(kg_i * pitch + col_c) * gb, tid=tid)

  def issue_a(s, la, l1_off, tid):
    k_s = s % kt
    p0_s = (s // (max_u * kt)) * pb
    with bh.loop(0, pb) as p_i:
      bh.dma_read(la, x0, 2048, l1_off=l1_off + p_i * 2048, ext_off=((p0_s + p_i) * kt + k_s) * 2048, tid=tid)

  wring = bh.prefetch_ring(gb, n_blks * max_u * kgroups, issue_w, depth=depth)
  aring = bh.mcast_ring(pb * 2048, n_blks * max_u * kt, issue_a, rows=MM_ROWS, depth=8, ahead=4, workers=workers)

  with bh.loop(0, n_blks * max_u) as bj:
    acc = [bh.zeros(8) for _ in range(pb)]
    with bh.loop(0, kgroups) as kg:
      w_idx = bj * kgroups + kg
      with wring.step(w_idx) as woff:
        with bh.loop(0, group) as gi:
          with aring.step(w_idx * group + gi) as aoff:
            for p_i in range(pb):
              bh.mvmul_tile(acc[p_i],
                            a=(wring.buf, woff + gi * tb, w_dtype) if p_i == 0 else None,
                            b=(aring.buf, aoff + p_i * 2048, dtypes.bf16),
                            fid=fid, keep_a=(p_i + 1 < pb))
    u_step = bj + 1
    with bh.if_(bj.gt(0)):
      bh.wait(sf_ly_d, bj, role="trisc2")
    for p_i in range(pb):
      bh.store(ly_p, acc[p_i], dtypes.bf16, off=p_i * 2048)
    bh.sync_set(sf_ly, u_step, role="trisc2")
    bh.wait(sf_ly, u_step, role="brisc")
    bh.wait(sf_ly, u_step, role="trisc0")

    blk = bj // max_u
    j = bj % max_u
    p0 = blk * pb
    col = bh.core.id + j * workers
    with bh.if_(col.lt(nt)):
      with bh.if_(col.lt(H * HT)) as is_q:
        t = col & 3
        with bh.if_(t.eq(0)) as is_lead:
          bh.dma_read(lqs, q_scale, HT * 2048, ext_off=col * 2048)
          bh.wait(sf_q, 3, idx=blk, role="trisc0")
          with bh.loop(0, pb) as p_i:
            d0 = bh.load(ly_p, dtypes.bf16, faces=8, off=p_i * 2048) * bh.load(lqs, dtypes.bf16, faces=8, off=0)
            d1 = bh.load(lq_peer, dtypes.bf16, faces=8, off=(0 * pb + p_i) * 2048) * bh.load(lqs, dtypes.bf16, faces=8, off=2048)
            d2 = bh.load(lq_peer, dtypes.bf16, faces=8, off=(1 * pb + p_i) * 2048) * bh.load(lqs, dtypes.bf16, faces=8, off=4096)
            d3 = bh.load(lq_peer, dtypes.bf16, faces=8, off=(2 * pb + p_i) * 2048) * bh.load(lqs, dtypes.bf16, faces=8, off=6144)
            sq = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
            f = bh.minimum(Q_CLIP * bh.rcp(bh.sqrt(bh.tile_sum(sq) + 1e-30) + EPS), 1.0) * (1.0 / math.sqrt(HD))
            if ltau is not None:
              bh.dma_read(ltau, tau, 4096, ext_off=(p0 + p_i) * 4096)
              f = f * bh.load(ltau, dtypes.fp32, faces=8)
            for ti, di in enumerate((d0, d1, d2, d3)):
              bh.store(lo_q, di * f, dtypes.bf16, off=ti * 2048)
            bh.dma_write(q_out, lo_q, HT * 2048, ext_off=((p0 + p_i) * (H * HT) + col) * 2048)
        with bh.else_(is_lead):
          lead = col - t
          bh.dma_put(lq_peer, ly_p, (lead // MM_ROWS, lead % MM_ROWS), pb * 2048, flag=sf_q, idx=blk,
                     dst_off=(t - 1) * pb * 2048, noc=0)
      with bh.else_(is_q):
        with bh.if_(col.ge(192) & col.lt(204)) as is_r:
          rh = col - 192
          bh.dma_read(lrs, r_scale, 2048, ext_off=rh * 2048)
          with bh.loop(0, pb) as p_i:
            d = bh.load(ly_p, dtypes.bf16, faces=8, off=p_i * 2048) * bh.load(lrs, dtypes.bf16, faces=8)
            f = bh.minimum(R_CLIP * bh.rcp(bh.sqrt(bh.face_sum(d * d) + 1e-30) + EPS), 1.0)
            if ltau is not None:
              bh.dma_read(ltau, tau, 4096, ext_off=(p0 + p_i) * 4096)
              f = f * bh.load(ltau, dtypes.fp32, faces=8)
            bh.store(lo, d * f, dtypes.bf16)
            bh.dma_write(rv_out, lo, 2048, ext_off=((p0 + p_i) * 12 + rh) * 2048)
        with bh.else_(is_r):
          with bh.if_(col.lt(192)) as is_g:
            gcol = col - 96
            with bh.loop(0, pb) as p_i:
              bh.dma_write(gate_out, ly_p, 2048, l1_off=p_i * 2048, ext_off=((p0 + p_i) * (H * HT) + gcol) * 2048, noc=0)
          with bh.else_(is_g):
            with bh.loop(0, pb) as p_i:
              bh.dma_write(sink_out, ly_p, 2048, l1_off=p_i * 2048, ext_off=(p0 + p_i) * 2048, noc=0)
    bh.sync_set(sf_ly_d, u_step, role="brisc")


def k_kv_fused_p(x0: DRAM[dtypes.bf16], weights: DRAM[dtypes.u8], taps: DRAM[dtypes.bf16], history: DRAM[dtypes.bf16],
                 sel: DRAM[dtypes.bf16], table: DRAM[dtypes.u32], cache_out: DRAM[dtypes.bf16],
                 *, panels: int, pb: int, k0: int, n: int, group: int, pitch: int, w_dtype: bh.DType,
                 mode: str, nblk: int, dyn: bool, norm: float, workers: int = 100, ksplit: int = 3,
                 depth: int = 4, fid: int | None = None):
  """Multi-panel fused mm(k/v) + L1 sconv + headnorm + bulk 8 KiB KV cache writes!"""
  assert panels % pb == 0 and 1 <= pb <= 8
  kt, nt = k0 // 32, n // 32
  kgroups = kt // group
  assert kgroups % ksplit == 0 and nt * ksplit <= workers
  kpg = kgroups // ksplit
  tb = TILE_BYTES[w_dtype]
  gb = group * tb
  n_blks = panels // pb

  lpart = bh.l1((ksplit - 1) * pb * 4096, grid=True)
  lo_part = bh.l1(pb * 4096, grid=True)
  sf_lp, sf_lp_d = bh.sflag(grid=True), bh.sflag(grid=True)
  sf_part = bh.sflag(n_blks, grid=True)
  # one ldyn slot per 8-panel block: block b+1's multicast must not overwrite block b's taps while peers still read them
  ldyn = bh.l1(n_blks * pb * 2048, grid=True) if dyn else None
  sf_dyn = bh.sflag(n_blks, grid=True) if dyn else None
  lcv_peer = bh.l1(3 * pb * 2048, grid=True)
  lcv_tmp = bh.l1(pb * 2048, grid=True)
  sf_cv = bh.sflag(grid=True)
  sf_cv_d = bh.sflag(grid=True)
  sf_hn = bh.sflag(n_blks, grid=True)
  ly_p = bh.l1(pb * 2048, grid=True)
  sf_ly = bh.sflag(grid=True)
  sf_ly_d = bh.sflag(grid=True)
  meta_p = bh.l1(panels * 2048)
  row64 = bh.l1(64)
  llag, ltap = bh.l1(3 * 2048), bh.l1(4 * 2048)
  lsel = bh.l1(4 * 2048) if dyn else None
  lo_kv = bh.l1(HT * 2048)

  col, ks = bh.core.id // ksplit, bh.core.id % ksplit
  active_u = bh.core.id.lt(nt * ksplit)

  def issue_w(i, lw, l1_off, tid):
    kg_i = i % kpg
    col_c = col * active_u
    bh.dma_read(lw, weights, gb, l1_off=l1_off, ext_off=((ks * kpg + kg_i) * pitch + col_c) * gb, tid=tid)

  def issue_a(s, la, l1_off, tid):
    blk_s = s // kt
    k_s = s % kt
    p0 = blk_s * pb
    with bh.loop(0, pb) as p_i:
      bh.dma_read(la, x0, 2048, l1_off=l1_off + p_i * 2048, ext_off=((p0 + p_i) * kt + k_s) * 2048, tid=tid)

  wring = bh.prefetch_ring(gb, n_blks * kpg, issue_w, depth=depth)
  aring = bh.mcast_ring(pb * 2048, n_blks * kt, issue_a, rows=MM_ROWS, depth=8, ahead=4, workers=workers)

  with bh.if_(ks.eq(0) & col.lt(32)):
    bh.dma_read(meta_p, table, panels * 2048)
    with bh.loop(0, 4) as l:
      bh.dma_read(ltap, taps, 2048, l1_off=l * 2048, ext_off=(l * 32 + col) * 2048)
    if dyn:
      assert lsel is not None
      bh.dma_read(lsel, sel, 4 * 2048, ext_off=(col >> 2) * 4 * 2048)

  with bh.loop(0, n_blks) as blk:
    p0 = blk * pb
    acc = [bh.zeros(8) for _ in range(pb)]
    # All cores step aring over ALL kt tiles in lockstep; each core consumes its own k-slice [ks*kpg .. (ks+1)*kpg)
    with bh.loop(0, kgroups) as kg:
      in_my_k = kg.ge(ks * kpg) & kg.lt((ks + 1) * kpg)
      with bh.if_(in_my_k) as myk:
        with wring.step(blk * kpg + (kg - ks * kpg)) as woff:
          with bh.loop(0, group) as gi:
            with aring.step((blk * kgroups + kg) * group + gi) as aoff:
              with bh.if_(active_u):
                for p_i in range(pb):
                  bh.mvmul_tile(acc[p_i],
                                a=(wring.buf, woff + gi * tb, w_dtype) if p_i == 0 else None,
                                b=(aring.buf, aoff + p_i * 2048, dtypes.bf16),
                                fid=fid, keep_a=(p_i + 1 < pb))
      with bh.else_(myk):
        with bh.loop(0, group) as gi:
          with aring.step((blk * kgroups + kg) * group + gi):
            pass

    if isinstance(blk, bh.SVal):
      with bh.if_(blk.gt(0)):
        bh.wait(sf_lp_d, blk, role="trisc2")
    for p_i in range(pb):
      bh.store(lo_part, acc[p_i], dtypes.fp32, off=p_i * 4096)
    bh.sync_set(sf_lp, blk + 1, role="trisc2")
    bh.wait(sf_lp, blk + 1, role="brisc")
    bh.wait(sf_lp, blk + 1, role="trisc0")
    with bh.if_(active_u):
      with bh.if_(ks.eq(0)) as is_lead:
        if isinstance(blk, bh.SVal):
          with bh.if_(blk.gt(0)):
            bh.wait(sf_ly_d, blk, role="trisc2")
        bh.wait(sf_part, ksplit - 1, idx=blk, role="trisc0")
        with bh.loop(0, pb) as p_i:
          v = bh.load(lo_part, dtypes.fp32, faces=8, off=p_i * 4096)
          with bh.loop(0, ksplit - 1) as kp:
            v += bh.load(lpart, dtypes.fp32, faces=8, off=(kp * pb + p_i) * 4096)
          bh.store(ly_p, v, dtypes.bf16, off=p_i * 2048)
        bh.sync_set(sf_ly, blk + 1, role="trisc2")
        bh.wait(sf_ly, blk + 1, role="brisc")
        bh.wait(sf_ly, blk + 1, role="trisc0")

        if dyn:
          assert ldyn is not None and sf_dyn is not None
          with bh.if_(col.eq(32)):
            with bh.loop(0, pb) as p_i:
              bh.store(ldyn, bh.load(ly_p, dtypes.bf16, faces=8, off=p_i * 2048), dtypes.bf16, off=(p0 + p_i) * 2048)
            bh.sync_set(sf_dyn, 1, idx=blk, role="trisc2")
            # NoC1 (NCRISC): a NoC0/VC4 rect multicast here overlaps the next block's in-flight mcast_ring column
            # multicasts from other sources and intermittently deadlocks the NoC when n_blks > 1.
            bh.wait(sf_dyn, 1, idx=blk, role="ncrisc")
            bh.dma_mcast(ldyn, ldyn, bh.Rect(0, 0, 6, 9), pb * 2048, sf_dyn, 2, idx=blk, noc=1, include_self=False,
                         off=p0 * 2048, dst_off=p0 * 2048)
            bh.dma_mcast(ldyn, ldyn, bh.Rect(7, 0, 9, 9), pb * 2048, sf_dyn, 2, idx=blk, noc=1, include_self=False,
                         off=p0 * 2048, dst_off=p0 * 2048)
            bh.sync_set(sf_dyn, 2, idx=blk, role="ncrisc")

        with bh.if_(col.lt(32)):
          if dyn:
            assert sf_dyn is not None
            bh.wait(sf_dyn, 2, idx=blk, role="trisc0")
          n_tot = bh.sld(meta_p, 16)
          h, t = col >> 2, col & 3

          def from_history(dst_off, slot, pos, lag):
            with bh.if_(pos.ge(lag)) as ok:
              bh.dma_read(row64, history, 64, ext_off=((slot * 4 + ((pos - lag) & 3)) * 32 + col) * 64)
              with bh.loop(0, 8) as w:
                bh.sst(llag, dst_off + w * 4, bh.sld(row64, w * 4))
                bh.sst(llag, dst_off + 512 + w * 4, bh.sld(row64, 32 + w * 4))
            with bh.else_(ok):
              zero_row16(llag, dst_off)

          with bh.loop(0, pb) as p_i:
            p = p0 + p_i
            p_base = p * 32
            with bh.if_(p_base.lt(n_tot)):
              with bh.loop(0, 32) as lr:
                tok = p_base + lr
                with bh.if_(tok.lt(n_tot)):
                  dst = bh.tile_row_off(lr)
                  pos, slot = bh.sld(meta_p, tok * 64), bh.sld(meta_p, tok * 64 + 8)
                  with bh.loop(1, 4) as lag:
                    dst_off = (lag - 1) * 2048 + dst
                    with bh.if_(lr.ge(lag)) as in_pan:
                      copy_row16(llag, dst_off, ly_p, p_i * 2048 + bh.tile_row_off(lr - lag))
                    with bh.else_(in_pan):
                      with bh.if_(p_i.gt(0)) as in_prev:
                        copy_row16(llag, dst_off, ly_p, (p_i - 1) * 2048 + bh.tile_row_off(32 + lr - lag))
                      with bh.else_(in_prev):
                        from_history(dst_off, slot, pos, lag)
              with bh.loop(0, 32) as lr:
                tok = p_base + lr
                is_end = (tok + 4).ge(n_tot) if n_blks == 1 else ((tok + 4).ge(n_tot) | (blk.lt(n_blks - 1) & p_i.eq(pb - 1) & lr.ge(28)))
                with bh.if_(tok.lt(n_tot) & is_end):
                  pos, slot = bh.sld(meta_p, tok * 64), bh.sld(meta_p, tok * 64 + 8)
                  src = p_i * 2048 + bh.tile_row_off(lr)
                  with bh.loop(0, 8) as w:
                    bh.sst(row64, w * 4, bh.sld(ly_p, src + w * 4))
                    bh.sst(row64, 32 + w * 4, bh.sld(ly_p, src + 512 + w * 4))
                  bh.dma_write(history, row64, 64, ext_off=((slot * 4 + (pos & 3)) * 32 + col) * 64, noc=0)

              def tap_val(l):
                tv = bh.load(ltap, dtypes.bf16, faces=8, off=l * 2048)
                if not dyn: return tv
                assert ldyn is not None and lsel is not None
                dd = bh.zeros(8)
                bh.mvmul_tile(dd, b=(ldyn, (p0 + p_i) * 2048, dtypes.bf16), a=(lsel, l * 2048, dtypes.bf16), fid=4)
                return tv + dd

              dy = bh.load(ly_p, dtypes.bf16, faces=8, off=p_i * 2048)
              cv = dy + dy * tap_val(0)
              for l in range(1, 4):
                cv += bh.load(llag, dtypes.bf16, faces=8, off=(l - 1) * 2048) * tap_val(l)
              bh.store(lcv_tmp, cv * norm, dtypes.bf16, off=p_i * 2048)
          bh.sync_set(sf_cv, blk + 1, role="trisc2")
          bh.wait(sf_cv, blk + 1, role="brisc")
          bh.wait(sf_cv, blk + 1, role="trisc0")

          with bh.if_(t.eq(0)) as is_hlead:
            bh.wait(sf_hn, 3, idx=blk, role="trisc0")
            with bh.loop(0, pb) as p_i:
              p = p0 + p_i
              p_base = p * 32
              with bh.if_(p_base.lt(n_tot)):
                d0 = bh.load(lcv_tmp, dtypes.bf16, faces=8, off=p_i * 2048)
                d1 = bh.load(lcv_peer, dtypes.bf16, faces=8, off=(0 * pb + p_i) * 2048)
                d2 = bh.load(lcv_peer, dtypes.bf16, faces=8, off=(1 * pb + p_i) * 2048)
                d3 = bh.load(lcv_peer, dtypes.bf16, faces=8, off=(2 * pb + p_i) * 2048)
                tot = bh.tile_sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3)
                if mode == "clip":
                  f = bh.minimum(Q_CLIP * bh.rcp(bh.sqrt(tot + 1e-30) + EPS), 1.0)
                else:
                  f = bh.rsqrt(tot * (1.0 / (32 * HT)) + EPS)
                for ti, di in enumerate((d0, d1, d2, d3)):
                  bh.store(lo_kv, di * f, dtypes.bf16, off=ti * 2048)
                pos_p, slot_p = bh.sld(meta_p, p_base * 64), bh.sld(meta_p, p_base * 64 + 8)
                rem_p = n_tot - p_base
                with bh.if_(rem_p.ge(32) & (pos_p & 31).eq(0)) as bulk:
                  base = ((slot_p * nblk + (pos_p >> 5) % nblk) * KV + h) * HT * 2048
                  bh.dma_write(cache_out, lo_kv, HT * 2048, ext_off=base, noc=0)
                with bh.else_(bulk):
                  with bh.loop(0, 32) as r:
                    tok = p_base + r
                    with bh.if_(tok.lt(n_tot)):
                      pos, slot = bh.sld(meta_p, tok * 64), bh.sld(meta_p, tok * 64 + 8)
                      base = ((slot * nblk + (pos >> 5) % nblk) * KV + h) * HT * 2048
                      with bh.loop(0, HT) as ti:
                        for fc in (0, 512):
                          bh.dma_write(cache_out, lo_kv, 32, l1_off=ti * 2048 + bh.tile_row_off(r) + fc,
                                       ext_off=base + ti * 2048 + bh.tile_row_off(pos & 31) + fc, noc=0)
          with bh.else_(is_hlead):
            h_lead = (h * 4) * ksplit
            bh.dma_put(lcv_peer, lcv_tmp, (h_lead // MM_ROWS, h_lead % MM_ROWS), pb * 2048, flag=sf_hn, idx=blk,
                       dst_off=(t - 1) * pb * 2048, noc=0)
        bh.sync_set(sf_ly_d, blk + 1, role="brisc")
      with bh.else_(is_lead):
        u0 = col * ksplit
        bh.dma_put(lpart, lo_part, (u0 // MM_ROWS, u0 % MM_ROWS), pb * 4096, flag=sf_part, idx=blk,
                   dst_off=(ks - 1) * pb * 4096, noc=0)
    bh.sync_set(sf_lp_d, blk + 1, role="brisc")
    if dyn:
      assert sf_dyn is not None
      bh.wait(sf_dyn, 2, idx=blk, role="brisc")


def k_o_conv_res_p(x0: DRAM[dtypes.bf16], weights: DRAM[dtypes.u8], taps: DRAM[dtypes.bf16],
                   history: DRAM[dtypes.bf16], residual: DRAM[dtypes.fp32], table: DRAM[dtypes.u32],
                   out: DRAM[dtypes.fp32],
                   *, panels: int, pb: int, k0: int, n: int, group: int, pitch: int, w_dtype: bh.DType,
                   resid: bool, norm: float, workers: int, depth: int = 4, fid: int | None = None):
  """Multi-panel fused mm:o + L1 attn_sconv + FP32 residual add. Reuses W_o across `pb` (=8) panels in Dst!"""
  assert panels % pb == 0 and 1 <= pb <= 8
  kt, nt = k0 // 32, n // 32
  kgroups = kt // group
  tb = TILE_BYTES[w_dtype]
  gb = group * tb
  max_u = (nt + workers - 1) // workers
  n_blks = panels // pb

  ly_p = bh.l1(pb * 2048, grid=True)
  sf_ly = bh.sflag(grid=True)
  sf_ly_d = bh.sflag(grid=True)
  meta_p, row64 = bh.l1(panels * 2048), bh.l1(64)
  llag, ltap = bh.l1(3 * 2048), bh.l1(4 * 2048)
  lres = bh.l1(4096) if resid else None
  lo_f32 = bh.l1(4096, depth=2)

  def issue_w(i, lw, l1_off, tid):
    rem = i % (max_u * kgroups)
    j_i, kg_i = rem // kgroups, rem % kgroups
    col_i = bh.core.id + j_i * workers
    col_c = col_i * col_i.lt(nt)
    bh.dma_read(lw, weights, gb, l1_off=l1_off, ext_off=(kg_i * pitch + col_c) * gb, tid=tid)

  def issue_a(s, la, l1_off, tid):
    k_s = s % kt
    p0_s = (s // (max_u * kt)) * pb
    with bh.loop(0, pb) as p_i:
      bh.dma_read(la, x0, 2048, l1_off=l1_off + p_i * 2048, ext_off=((p0_s + p_i) * kt + k_s) * 2048, tid=tid)

  wring = bh.prefetch_ring(gb, n_blks * max_u * kgroups, issue_w, depth=depth)
  aring = bh.mcast_ring(pb * 2048, n_blks * max_u * kt, issue_a, rows=MM_ROWS, depth=8, ahead=4, workers=workers)
  bh.dma_read(meta_p, table, panels * 2048)

  with bh.loop(0, n_blks * max_u) as bj:
    acc = [bh.zeros(8) for _ in range(pb)]
    with bh.loop(0, kgroups) as kg:
      w_idx = bj * kgroups + kg
      with wring.step(w_idx) as woff:
        with bh.loop(0, group) as gi:
          with aring.step(w_idx * group + gi) as aoff:
            for p_i in range(pb):
              bh.mvmul_tile(acc[p_i],
                            a=(wring.buf, woff + gi * tb, w_dtype) if p_i == 0 else None,
                            b=(aring.buf, aoff + p_i * 2048, dtypes.bf16),
                            fid=fid, keep_a=(p_i + 1 < pb))
    u_step = bj + 1
    if isinstance(bj, bh.SVal):
      with bh.if_(bj.gt(0)):
        bh.wait(sf_ly_d, bj, role="trisc2")
    for p_i in range(pb):
      bh.store(ly_p, acc[p_i], dtypes.bf16, off=p_i * 2048)
    bh.sync_set(sf_ly, u_step, role="trisc2")
    bh.wait(sf_ly, u_step, role="brisc")
    bh.wait(sf_ly, u_step, role="trisc0")
    p0 = (bj // max_u) * pb
    col = bh.core.id + (bj % max_u) * workers
    with bh.if_(col.lt(nt)):
      _conv_p_epilogue(ly_p, col, llag, ltap, lres, row64, lo_f32, meta_p, taps, history, residual, out,
                       panels=panels, pb_start=p0, pb=pb, ct=nt, resid=resid, norm=norm,
                       is_last_blk=(n_blks == 1))
    bh.sync_set(sf_ly_d, u_step, role="brisc")


# ---- 3. 32-Token-Per-Head Single-Pass Prefill FlashAttention + Fused Gate + Exact Rel-Bias ----

def k_attention_prefill(q_p: DRAM[dtypes.bf16], rv_p: DRAM[dtypes.bf16], gate_p: DRAM[dtypes.bf16], sink_p: DRAM[dtypes.bf16],
                        kcache: DRAM[dtypes.bf16], vcache: DRAM[dtypes.bf16], rp_tiles: DRAM[dtypes.bf16],
                        table: DRAM[dtypes.u32], out_p: DRAM[dtypes.bf16],
                        *, panels: int, nblk: int, sliding: bool, workers: int):
  """32-token-per-head single-pass online FlashAttention over aligned 32-token prompt panels (100% tile fill!).
  Units: (panel p, query head h) across all 138 workers. Computes exact R@RPS relative bias, sink, causal/window mask,
  and fused sigmoid(gate) epilogue writing directly to ao_p [P, H*HT, 1024]."""
  kvb = HT * 2048
  meta_p = bh.l1(panels * 2048)
  lq, lgate = bh.l1(kvb), bh.l1(kvb)
  lr_raw, lr, lsk_raw, lsk = bh.l1(2048), bh.l1(2048), bh.l1(2048), bh.l1(2048)
  lk, lv = bh.l1(kvb, depth=2), bh.l1(kvb, depth=2)
  lrp0, lrp1 = bh.l1(2048), bh.l1(2048)
  lrm0, lrm1 = bh.l1(2048), bh.l1(2048)  # adjacent rel_mat tiles: slice m and slice m-1
  lbias = bh.l1(2048, grid=True)
  sf_bias, sf_bias_d = bh.sflag(grid=True), bh.sflag(grid=True)
  bias_seq = bh.var(0)
  lm, ll, lp = bh.l1(4096), bh.l1(4096), bh.l1(2048, depth=2)
  lo = bh.l1(kvb)

  bh.dma_read(meta_p, table, panels * 2048)
  n_tot = bh.sld(meta_p, 16)
  n_units = panels * H
  with bh.for_units(n_units, workers) as (uj, u_raw):
    # Balance causal KV-block work: boustrophedon order (odd rounds reversed within that round's unit count) so each
    # core pairs early panels with late ones. Bijective for any number of rounds (P > 8 needs > 2 rounds).
    rem = n_units - uj * workers
    cnt = workers + (rem - workers) * rem.lt(workers)
    odd = uj & 1
    u = u_raw + odd * (cnt - 1 - 2 * bh.core.id)
    p, h = u // H, u % H
    p_base = p * 32
    with bh.if_(p_base.lt(n_tot)):
      g = h // GQA
      pos0 = bh.sld(meta_p, p_base * 64)
      slot = bh.sld(meta_p, p_base * 64 + 8)
      b_q = pos0 >> 5
      # Load full 32x128 Q and gate tiles for (p, h) in 2 contiguous 8 KiB bursts!
      bh.dma_read(lq, q_p, kvb, ext_off=(p * (H * HT) + h * HT) * 2048)
      bh.dma_read(lgate, gate_p, kvb, ext_off=(p * (H * HT) + h * HT) * 2048)
      # Extract 32x16 head h from packed rv_p[p, h>>1] into left half of lr (right half = 0)
      bh.dma_read(lr_raw, rv_p, 2048, ext_off=(p * 12 + (h >> 1)) * 2048)
      f_src = (h & 1) * 512
      with bh.loop(0, 32) as r:
        ro = bh.tile_row_off(r)
        with bh.loop(0, 8) as w:
          bh.sst(lr, ro + w * 4, bh.sld(lr_raw, ro + f_src + w * 4))
          bh.sst(lr, ro + 512 + w * 4, 0)
      # Broadcast head h's per-row sink scalar from sink_p[p] across all 32 cols of lsk
      bh.dma_read(lsk_raw, sink_p, 2048, ext_off=p * 2048)
      with bh.loop(0, 32) as r:
        ro = bh.tile_row_off(r)
        sv = bh.sld16(lsk_raw, ro + (h >> 4) * 512 + (h & 15) * 2)
        word = sv | (sv << 16)
        with bh.loop(0, 8) as w:
          bh.sst(lsk, ro + w * 4, word)
          bh.sst(lsk, ro + 512 + w * 4, word)

      b_lo = (b_q - 32) * b_q.gt(32) if sliding else 0
      nb = b_q - b_lo + 1

      bh.store(lm, bh.load(lsk, dtypes.bf16, faces=8), dtypes.fp32)
      bh.store(ll, bh.vimm(1.0, 8), dtypes.fp32)
      O = [bh.zeros(8) for _ in range(HT)]

      with bh.loop(0, nb) as b:
        B = b_lo + b
        m_dist = b_q - B  # block distance 0..b_q
        kv_off = ((slot * nblk + B % nblk) * (KV * HT) + g * HT) * 2048
        bh.dma_read(lk, kcache, kvb, ext_off=kv_off)
        bh.dma_read(lv, vcache, kvb, ext_off=kv_off)

        S = bh.zeros(8)
        for t in range(HT):
          bh.mvmul_tile(S, b=(lq, t * 2048, dtypes.bf16), a=(lk, t * 2048, dtypes.bf16), fid=4, xpose_a=True)

        # Exact Toeplitz relative bias for m_dist <= 32 (zero for m_dist >= 33!)
        with bh.if_(m_dist.le(32)):
          # Compute rel_mat[m_dist] (if m_dist < 32) and rel_mat[m_dist-1] (if m_dist > 0)
          with bh.if_(m_dist.lt(32)):
            bh.dma_read(lrp0, rp_tiles, 2048, ext_off=m_dist * 2048)
            rm0 = bh.zeros(8)
            bh.mvmul_tile(rm0, b=(lr, 0, dtypes.bf16), a=(lrp0, 0, dtypes.bf16), fid=4)
            bh.store(lrm0, rm0, dtypes.bf16)
          with bh.if_(m_dist.gt(0)):
            bh.dma_read(lrp1, rp_tiles, 2048, ext_off=(m_dist - 1) * 2048)
            rm1 = bh.zeros(8)
            bh.mvmul_tile(rm1, b=(lr, 0, dtypes.bf16), a=(lrp1, 0, dtypes.bf16), fid=4)
            bh.store(lrm1, rm1, dtypes.bf16)
          # Fast face-split Toeplitz shift on BRISC (no >>4 / &15 / tile_row_off in inner loops!)
          with bh.if_(bias_seq.gt(0)):
            bh.wait(sf_bias_d, bias_seq, role="brisc")
          bias_seq.set(bias_seq + 1)
          with bh.if_(m_dist.lt(32)) as has_hi:
            # Face 0 (s=0..15, j=0..s): dst = s*32 + j*2, src = s*32 + (s-j)*2
            with bh.loop(0, 16) as s:
              sb = s * 32
              with bh.loop(0, s + 1) as j:
                bh.sst16(lbias, sb + j * 2, bh.sld16(lrm0, sb + (s - j) * 2))
            # Face 2 & Face 3 (s=16..31): s_ro = 1024 + (s-16)*32
            with bh.loop(0, 16) as sr:
              sb = 1024 + sr * 32
              # j = 0..15 -> d_off = 16 + sr - j: for j <= sr, d_off in 16..31 (face 3); for j > sr, d_off in 1..15 (face 2)
              with bh.loop(0, sr + 1) as j:
                bh.sst16(lbias, sb + j * 2, bh.sld16(lrm0, sb + 512 + (sr - j) * 2))
              with bh.loop(sr + 1, 16) as j:
                bh.sst16(lbias, sb + j * 2, bh.sld16(lrm0, sb + (16 + sr - j) * 2))
              # j = 16..16+sr (jr = 0..sr) -> d_off = sr - jr in 0..15 (face 2)
              with bh.loop(0, sr + 1) as jr:
                bh.sst16(lbias, sb + 512 + jr * 2, bh.sld16(lrm0, sb + (sr - jr) * 2))
          with bh.else_(has_hi):
            with bh.loop(0, 16) as s:
              sb = s * 32
              with bh.loop(0, s + 1) as j:
                bh.sst16(lbias, sb + j * 2, 0)
            with bh.loop(0, 16) as sr:
              sb = 1024 + sr * 32
              for w in range(8):
                bh.sst(lbias, sb + w * 4, 0)
              with bh.loop(0, sr + 1) as jr:
                bh.sst16(lbias, sb + 512 + jr * 2, 0)
          with bh.if_(m_dist.gt(0)) as has_lo:
            # s=0..15, j=s+1..15 -> d_off = 32+s-j in 17..31 (face 1); j=16..31 (jr=0..15) -> d_off = 16+s-jr
            with bh.loop(0, 16) as s:
              sb = s * 32
              with bh.loop(s + 1, 16) as j:
                bh.sst16(lbias, sb + j * 2, bh.sld16(lrm1, sb + 512 + (16 + s - j) * 2))
              with bh.loop(0, s + 1) as jr:
                bh.sst16(lbias, sb + 512 + jr * 2, bh.sld16(lrm1, sb + 512 + (s - jr) * 2))
              with bh.loop(s + 1, 16) as jr:
                bh.sst16(lbias, sb + 512 + jr * 2, bh.sld16(lrm1, sb + (16 + s - jr) * 2))
            # s=16..31 (sr=0..15), j=16+sr+1..31 (jr=sr+1..15) -> d_off = 32+sr-jr in 17..31 (face 3)
            with bh.loop(0, 16) as sr:
              sb = 1024 + sr * 32
              with bh.loop(sr + 1, 16) as jr:
                bh.sst16(lbias, sb + 512 + jr * 2, bh.sld16(lrm1, sb + 512 + (16 + sr - jr) * 2))
          # Note: when m_dist == 0 (has_lo is False), j > s is masked to MASK by causal col_mask right below!
          bh.sync_set(sf_bias, bias_seq, role="brisc")
          bh.wait(sf_bias, bias_seq, role="trisc0")
          S += bh.load(lbias, dtypes.bf16, faces=8)
          bh.sync_set(sf_bias_d, bias_seq, role="trisc0")

        # Causal mask on diagonal block (m_dist == 0); sliding window mask on m_dist == 32 (dist < 1024 -> col > row)
        with bh.if_(m_dist.eq(0)):
          bh.col_mask(S, Cmp.GT, 0, MASK, causal=True)
        if sliding:
          with bh.if_(m_dist.eq(32)):
            bh.col_mask(S, Cmp.LE, 0, MASK, causal=True)

        m_old = bh.load(lm, dtypes.fp32, faces=8)
        d = bh.minimum(m_old - bh.tile_max(S), 0.0)
        m_new = m_old - d
        bh.store(lm, m_new, dtypes.fp32)
        P_w = bh.exp(S - m_new)
        bh.store(lp, P_w, dtypes.bf16)
        ps = bh.tile_sum(P_w)
        alpha = bh.exp(d)
        bh.store(ll, bh.load(ll, dtypes.fp32, faces=8) * alpha + ps, dtypes.fp32)
        for t in range(HT):
          O[t] *= alpha
          bh.mvmul_tile(O[t], b=(lp, 0, dtypes.bf16) if t == 0 else None, a=(lv, t * 2048, dtypes.bf16),
                        fid=4, keep_b=t + 1 < HT)

      rl = bh.rcp(bh.load(ll, dtypes.fp32, faces=8))
      for t in range(HT):
        bh.store(lo, O[t] * rl * bh.sigmoid(bh.load(lgate, dtypes.bf16, faces=8, off=t * 2048)), dtypes.bf16, off=t * 2048)
      bh.dma_write(out_p, lo, kvb, ext_off=(p * (H * HT) + h * HT) * 2048, noc=0)


# ---- 4. Token-Bucketed Grouped MoE for M >= 256 Prefill (14 Experts in Parallel, Channel-Major Scatter) ----

EXP_PLAN_BYTES = 64 + EXPERTS * 16  # [n_used, total_panels, ...] + 128 x (e, pbase, npan, pad)


def k_moe_topk_p(rlog_p: DRAM[dtypes.fp32], bias: DRAM[dtypes.fp32], table: DRAM[dtypes.u32], sel_p: DRAM[dtypes.u32],
                 *, panels: int, workers: int):
  """Parallel top-8 + normalized FP32 route weights across all M = 32*P tokens.
  sel_p[tok] = (8 expert ids u32, 8 normalized route weights fp32 bits) = 64 B/tok."""
  et = EXPERTS // 32
  meta_p = bh.l1(panels * 2048)
  ll, lbias, ls, lsb = (bh.l1(et * 4096) for _ in range(4))
  keys, lsc_in, lsc_out, orow = bh.l1(EXPERTS * 4), bh.l1(4096), bh.l1(4096), bh.l1(64)
  bh.dma_read(meta_p, table, panels * 2048)
  bh.dma_read(lbias, bias, et * 4096)
  n_tot = bh.sld(meta_p, 16)
  with bh.for_units(panels * 32, workers) as (_, tok):
    with bh.if_(tok.lt(n_tot)):
      p, r = tok >> 5, tok & 31
      bh.dma_read(ll, rlog_p, et * 4096, ext_off=p * et * 4096)
      for t in range(et):
        sg = bh.sigmoid(bh.load(ll, dtypes.fp32, faces=8, off=t * 4096))
        bh.store(ls, sg, dtypes.fp32, off=t * 4096)
        bh.store(lsb, sg + bh.load(lbias, dtypes.fp32, faces=8, off=t * 4096), dtypes.fp32, off=t * 4096)
      with bh.loop(0, EXPERTS) as e:
        fb = bh.sld(lsb, bh.tile_elem_off(r, e, dtypes.fp32))
        bh.sst(keys, e * 4, fb ^ ((0 - (fb >> 31)) & 0x7FFFFFFF))
      # Zero row 0 of lsc_in (32 words = 0.05 us), fill cols 0..7 with selected sigmoid scores, normalize via SFPU -> lsc_out
      with bh.loop(0, 16) as w:
        bh.sst(lsc_in, w * 4, 0)
        bh.sst(lsc_in, 1024 + w * 4, 0)
      with bh.loop(0, TOP_K) as kk:
        bk, be = bh.var(0x80000000), bh.var(0)
        with bh.loop(0, EXPERTS) as e:
          key = bh.sld(keys, e * 4)
          with bh.if_(bk.lt(key)):
            bk.set(key); be.set(e)
        bh.sst(keys, be * 4, 0x80000000)
        bh.sst(orow, kk * 4, be)
        bh.sst(lsc_in, kk * 4, bh.sld(ls, bh.tile_elem_off(r, be, dtypes.fp32)))
      sc = bh.load(lsc_in, dtypes.fp32, faces=8)
      bh.store(lsc_out, sc * bh.rcp(bh.tile_sum(sc) + 1e-20) * ROUTE_SCALE, dtypes.fp32)
      with bh.loop(0, TOP_K) as kk:
        bh.sst(orow, 32 + kk * 4, bh.sld(lsc_out, kk * 4))
      bh.dma_write(sel_p, orow, 64, ext_off=tok * 64, noc=0)


def k_moe_bucket_plan(sel_p: DRAM[dtypes.u32], table: DRAM[dtypes.u32],
                      exp_plan: DRAM[dtypes.u32], pan_meta: DRAM[dtypes.u32], tok_scatter: DRAM[dtypes.u32],
                      *, panels: int, max_pan: int):
  """1-core token bucketing (~25 us for M=256):
  - exp_plan: [n_used, total_pan, 0..0 (64B)] + n_used * (e, pbase, npan, 0)
  - pan_meta[pan, lr] = (tok_idx u32 | 0xFFFF, route_w fp32 bits) = 256 B/panel
  - tok_scatter[tok, kk] = (pan << 5) | lr (32 B/tok)"""
  M = panels * 32
  meta_p = bh.l1(64)
  lsel = bh.l1(M * 64)
  ecnt, cur_pos = bh.l1(EXPERTS * 4), bh.l1(EXPERTS * 4)
  lplan = bh.l1(EXP_PLAN_BYTES)
  lpmeta = bh.l1(max_pan * 256)
  lscat = bh.l1(M * 32)

  bh.dma_read(meta_p, table, 64)
  n_tot = bh.sld(meta_p, 16)
  bh.dma_read(lsel, sel_p, M * 64)
  zero_l1(ecnt, EXPERTS * 4)
  with bh.loop(0, n_tot) as tok:
    tb = tok * 64
    for kk in range(TOP_K):
      e = bh.sld(lsel, tb + kk * 4)
      bh.sst(ecnt, e * 4, bh.sld(ecnt, e * 4) + 1)

  n_used, pbase = bh.var(0), bh.var(0)
  with bh.loop(0, EXPERTS) as e:
    cnt = bh.sld(ecnt, e * 4)
    with bh.if_(cnt.gt(0)):
      np_e = (cnt + 31) >> 5
      off = 64 + n_used * 16
      bh.sst(lplan, off, e)
      bh.sst(lplan, off + 4, pbase)
      bh.sst(lplan, off + 8, np_e)
      bh.sst(lplan, off + 12, 0)
      bh.sst(cur_pos, e * 4, pbase << 5)
      pbase.set(pbase + np_e)
      n_used.set(n_used + 1)
  bh.sst(lplan, 0, n_used)
  bh.sst(lplan, 4, pbase)
  bh.dma_write(exp_plan, lplan, EXP_PLAN_BYTES, noc=0)

  # Initialize pan_meta[0..pbase-1]: tok = 0xFFFF, weight = 0.0 (unrolled 4x)
  with bh.loop(0, pbase << 3) as q:
    qb = q * 32
    for s_i in range(4):
      bh.sst(lpmeta, qb + s_i * 8, 0xFFFF)
      bh.sst(lpmeta, qb + s_i * 8 + 4, 0)

  with bh.loop(0, n_tot) as tok:
    tb = tok * 64
    sb = tok * 32
    for kk in range(TOP_K):
      e = bh.sld(lsel, tb + kk * 4)
      wb = bh.sld(lsel, tb + 32 + kk * 4)
      slot = bh.sld(cur_pos, e * 4)
      bh.sst(cur_pos, e * 4, slot + 1)
      bh.sst(lpmeta, slot * 8, tok)
      bh.sst(lpmeta, slot * 8 + 4, wb)
      bh.sst(lscat, sb + kk * 4, slot)

  bh.dma_write(pan_meta, lpmeta, pbase * 256, noc=0)
  bh.dma_write(tok_scatter, lscat, n_tot * 32, noc=0)


def k_moe_gather_x(hm_p: DRAM[dtypes.bf16], exp_plan: DRAM[dtypes.u32], pan_meta: DRAM[dtypes.u32],
                   x_exp: DRAM[dtypes.bf16], *, panels: int, max_pan: int, workers: int):
  """Gather hm_p [P, DT, 1024] into compact expert-grouped panels x_exp [total_pan, DT, 1024].
  Splits DT=72 channels into 7 panel slices (504 units across 138 workers -> max 4/7 per core!) and
  overlaps BRISC L1 gather with NCRISC (noc=1) double-buffered DRAM writes."""
  lplan = bh.l1(64)
  lpmeta = bh.l1(max_pan * 256)
  lsrc = bh.l1(panels * 2048)
  ldst = bh.l1(2048, depth=2)

  bh.dma_read(lplan, exp_plan, 64)
  total_pan = bh.sld(lplan, 4)
  bh.dma_read(lpmeta, pan_meta, total_pan * 256)

  SLICES = 7
  with bh.for_units(DT * SLICES, workers) as (_, u):
    c, sl = u // SLICES, u % SLICES
    p_lo = (sl * total_pan) // SLICES
    p_hi = ((sl + 1) * total_pan) // SLICES
    with bh.if_(p_lo.lt(p_hi)):
      with bh.loop(0, panels) as p:
        bh.dma_read(lsrc, hm_p, 2048, l1_off=p * 2048, ext_off=(p * DT + c) * 2048)
      with bh.loop(p_lo, p_hi) as pan:
        with bh.loop(0, 32) as lr:
          tok = bh.sld(lpmeta, (pan * 32 + lr) * 8)
          dst_off = bh.tile_row_off(lr)
          with bh.if_(tok.lt(panels * 32)) as valid:
            copy_row16(ldst, dst_off, lsrc, (tok >> 5) * 2048 + bh.tile_row_off(tok & 31))
          with bh.else_(valid):
            zero_row16(ldst, dst_off)
        bh.dma_write(x_exp, ldst, 2048, ext_off=(pan * DT + c) * 2048, noc=1)


def k_moe_w13_prefill(x_exp: DRAM[dtypes.bf16], w13: DRAM[dtypes.u8], exp_plan: DRAM[dtypes.u32],
                      pan_meta: DRAM[dtypes.u32], act_exp: DRAM[dtypes.bf16],
                      *, e_stride: int, pitch: int, group: int, w_dtype: bh.DType, max_pan: int,
                      workers: int, depth: int = 4):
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

  lplan = bh.l1(EXP_PLAN_BYTES)
  lpmeta = bh.l1(max_pan * 256)
  lx = bh.l1(PB_E * DT * 2048, grid=True)  # 4 * 72 * 2048 = 576 KiB
  sf_x = bh.sflag(grid=True)
  sf_done = bh.sflag(grid=True)
  sf_cred = bh.sflag(MM_ROWS, grid=True)
  lw = bh.l1(nslots * 2 * gb, grid=True)
  sf_w = bh.sflag(grid=True)
  sf_wd = bh.sflag(grid=True)
  lgu_tmp = bh.l1(2 * PB_E * 4096)         # spill FP32 gate/up tiles (32 KiB) so SwiGLU has full Dst headroom
  lwb = bh.l1(4096)
  lo = bh.l1(2048, depth=2)

  bh.dma_read(lplan, exp_plan, EXP_PLAN_BYTES)
  bh.dma_read(lpmeta, pan_meta, max_pan * 256)
  cx, cy = bh.core.x, bh.core.y
  epoch = bh.var(0)
  x_seq = bh.var(0)
  w_seq = bh.var(0)
  tid_base = 4  # 4..7 for 4-deep async weight prefetch

  def wait_col_credits(target):
    for y in range(1, last_rows):
      bh.wait(sf_cred, target, idx=y, role="brisc")
    if last_rows < MM_ROWS:
      with bh.if_(cx.lt(last_x)):
        for y in range(last_rows, MM_ROWS):
          bh.wait(sf_cred, target, idx=y, role="brisc")

  def emit_swiglu_store(g_dst, u_dst, pan, c):
    with bh.loop(0, 32) as lr:
      bh.sst(lwb, bh.tile_elem_off(lr, 0, dtypes.fp32), bh.sld(lpmeta, (pan * 32 + lr) * 8 + 4))
    wb = bh.col_bcast(bh.load(lwb, dtypes.fp32, faces=8), 0)
    hg = bh.tanh(g_dst * (1.0 / GC)) * GC * bh.sigmoid(g_dst)
    hu = bh.tanh(u_dst * (1.0 / UC)) * UC * wb
    bh.store(lo, hg * hu, dtypes.bf16)
    bh.dma_write(act_exp, lo, 2048, ext_off=(pan * INTER_T + c) * 2048)

  with bh.loop(0, (EXPERTS + ncols - 1) // ncols) as i_e:
    with bh.if_((cx + i_e * ncols).lt(bh.sld(lplan, 0))):
      with bh.loop(0, (max_pan + PB_E - 1) // PB_E) as i_b:
        np_e = bh.sld(lplan, 64 + (cx + i_e * ncols) * 16 + 8)
        with bh.if_((i_b * PB_E).lt(np_e)):
          rem = np_e - i_b * PB_E
          cur_np = rem * rem.lt(PB_E) + PB_E * rem.ge(PB_E)
          with bh.if_(epoch.gt(0) & cy.eq(0)):
            wait_col_credits(epoch)
          epoch.set(epoch + 1)
          x_end = x_seq + cur_np * kgroups
          with bh.if_(cy.eq(0)):
            col_rect = bh.Rect(cx, 1, cx, (MM_ROWS - 1) - (MM_ROWS - last_rows) * cx.eq(last_x))
            pbase0 = bh.sld(lplan, 64 + (cx + i_e * ncols) * 16 + 4) + i_b * PB_E
            with bh.loop(0, cur_np) as pi:
              with bh.loop(0, kgroups) as kg:
                off_b = (pi * DT + kg * group) * 2048
                bh.dma_read(lx, x_exp, group * 2048, l1_off=off_b, ext_off=((pbase0 + pi) * DT + kg * group) * 2048)
                bh.dma_mcast(lx, lx, col_rect, group * 2048, sf_x, x_seq + pi * kgroups + kg + 1,
                             noc=0, off=off_b, include_self=False)
            bh.sync_set(sf_x, x_end, role="brisc")
          x_seq.set(x_end)
          bh.wait(sf_x, x_seq, role="trisc0")

          with bh.loop(0, (INTER_T + last_rows - 1) // last_rows) as i_c:
            c = cy + i_c * (MM_ROWS - (MM_ROWS - last_rows) * cx.eq(last_x))
            with bh.if_(c.lt(INTER_T)):
              with bh.loop(0, depth) as kg0:
                ext0 = bh.sld(lplan, 64 + (cx + i_e * ncols) * 16) * e_stride + (kg0 * pitch + c) * gb
                bh.dma_read(lw, w13, gb, l1_off=kg0 * 2 * gb, ext_off=ext0, tid=tid_base + kg0)
                bh.dma_read(lw, w13, gb, l1_off=kg0 * 2 * gb + gb, ext_off=ext0 + INTER_T * gb, tid=tid_base + kg0)

              with bh.if_(cur_np.eq(1)) as single_p:
                ag, au = bh.zeros(8), bh.zeros(8)
                with bh.loop(0, kgroups) as kg:
                  bh.dma_wait(tid_base + (kg & (depth - 1)))
                  w_seq.set(w_seq + 1)
                  bh.sync_set(sf_w, w_seq, role="brisc")
                  with bh.if_((kg + depth).lt(kgroups)):
                    with bh.if_(w_seq.gt(depth)):
                      bh.wait(sf_wd, w_seq - depth, role="brisc")
                    ext_n = bh.sld(lplan, 64 + (cx + i_e * ncols) * 16) * e_stride + ((kg + depth) * pitch + c) * gb
                    nslot = ((kg + depth) & (nslots - 1)) * 2 * gb
                    bh.dma_read(lw, w13, gb, l1_off=nslot, ext_off=ext_n, tid=tid_base + ((kg + depth) & (depth - 1)))
                    bh.dma_read(lw, w13, gb, l1_off=nslot + gb, ext_off=ext_n + INTER_T * gb, tid=tid_base + ((kg + depth) & (depth - 1)))
                  bh.wait(sf_w, w_seq, role="trisc0")
                  slot_off = (kg & (nslots - 1)) * 2 * gb
                  for gi in range(group):
                    x_off = (kg * group + gi) * 2048
                    bh.mvmul_tile(ag, b=(lx, x_off, dtypes.bf16), a=(lw, slot_off + gi * tb, w_dtype), keep_b=True)
                    bh.mvmul_tile(au, a=(lw, slot_off + gb + gi * tb, w_dtype))
                  bh.sync_set(sf_wd, w_seq, role="trisc0")
                emit_swiglu_store(ag, au, bh.sld(lplan, 64 + (cx + i_e * ncols) * 16 + 4) + i_b * PB_E, c)
              with bh.else_(single_p):
                acc_g = [bh.zeros(8) for _ in range(PB_E)]
                acc_u = [bh.zeros(8) for _ in range(PB_E)]
                with bh.loop(0, kgroups) as kg:
                  bh.dma_wait(tid_base + (kg & (depth - 1)))
                  w_seq.set(w_seq + 1)
                  bh.sync_set(sf_w, w_seq, role="brisc")
                  with bh.if_((kg + depth).lt(kgroups)):
                    with bh.if_(w_seq.gt(depth)):
                      bh.wait(sf_wd, w_seq - depth, role="brisc")
                    ext_n = bh.sld(lplan, 64 + (cx + i_e * ncols) * 16) * e_stride + ((kg + depth) * pitch + c) * gb
                    nslot = ((kg + depth) & (nslots - 1)) * 2 * gb
                    bh.dma_read(lw, w13, gb, l1_off=nslot, ext_off=ext_n, tid=tid_base + ((kg + depth) & (depth - 1)))
                    bh.dma_read(lw, w13, gb, l1_off=nslot + gb, ext_off=ext_n + INTER_T * gb, tid=tid_base + ((kg + depth) & (depth - 1)))
                  bh.wait(sf_w, w_seq, role="trisc0")
                  slot_off = (kg & (nslots - 1)) * 2 * gb
                  for gi in range(group):
                    x_k = kg * group + gi
                    for p_i in range(PB_E):
                      bh.mvmul_tile(acc_g[p_i],
                                    a=(lw, slot_off + gi * tb, w_dtype) if p_i == 0 else None,
                                    b=(lx, (p_i * DT + x_k) * 2048, dtypes.bf16),
                                    keep_a=(p_i + 1 < PB_E))
                    for p_i in range(PB_E):
                      bh.mvmul_tile(acc_u[p_i],
                                    a=(lw, slot_off + gb + gi * tb, w_dtype) if p_i == 0 else None,
                                    b=(lx, (p_i * DT + x_k) * 2048, dtypes.bf16),
                                    keep_a=(p_i + 1 < PB_E))
                  bh.sync_set(sf_wd, w_seq, role="trisc0")
                for p_i in range(PB_E):
                  bh.store(lgu_tmp, acc_g[p_i], dtypes.fp32, off=(p_i * 2) * 4096)
                  bh.store(lgu_tmp, acc_u[p_i], dtypes.fp32, off=(p_i * 2 + 1) * 4096)
                with bh.loop(0, cur_np) as p_i:
                  g_d = bh.load(lgu_tmp, dtypes.fp32, faces=8, off=(p_i * 2) * 4096)
                  u_d = bh.load(lgu_tmp, dtypes.fp32, faces=8, off=(p_i * 2 + 1) * 4096)
                  emit_swiglu_store(g_d, u_d, bh.sld(lplan, 64 + (cx + i_e * ncols) * 16 + 4) + i_b * PB_E + p_i, c)
              bh.wait(sf_wd, w_seq, role="brisc")

          bh.sync_set(sf_done, epoch, role="trisc0")
          bh.wait(sf_done, epoch, role="brisc")
          with bh.if_(cy.gt(0)):
            bh.sync_add(sf_cred, 1, idx=cy, remote=(cx, 0), noc=0)

  with bh.if_(epoch.gt(0) & cy.eq(0)):
    wait_col_credits(epoch)
  bh.wait(sf_x, x_seq, role="brisc")


def k_moe_w2_prefill(act_exp: DRAM[dtypes.bf16], w2: DRAM[dtypes.u8], exp_plan: DRAM[dtypes.u32],
                     out_exp: DRAM[dtypes.bf16],
                     *, e_stride: int, pitch: int, group: int, w_dtype: bh.DType, max_pan: int,
                     workers: int, depth: int = 4):
  """Token-bucketed MoE W2 on all 138 workers: 14 experts in parallel (1 expert per column!).
  Writes channel-major out_exp[c, pan] [DT, max_pan, 1024] so k_moe_scatter_conv_res reads all panels in 1 burst!"""
  tb, kgroups = TILE_BYTES[w_dtype], INTER_T // group
  gb = group * tb
  ncols = (workers + MM_ROWS - 1) // MM_ROWS
  last_rows = workers % MM_ROWS if (workers % MM_ROWS) else MM_ROWS
  last_x = workers // MM_ROWS
  PB_W2 = 4  # 4 * 36 * 2048 = 288 KiB L1 for act_exp
  nslots = 2 * depth

  lplan = bh.l1(EXP_PLAN_BYTES)
  la = bh.l1(PB_W2 * INTER_T * 2048, grid=True)  # 288 KiB
  sf_a = bh.sflag(grid=True)
  sf_done = bh.sflag(grid=True)
  sf_cred = bh.sflag(MM_ROWS, grid=True)
  lw = bh.l1(nslots * gb, grid=True)
  sf_w = bh.sflag(grid=True)
  sf_wd = bh.sflag(grid=True)
  lo_p = bh.l1(PB_W2 * 2048)

  bh.dma_read(lplan, exp_plan, EXP_PLAN_BYTES)
  cx, cy = bh.core.x, bh.core.y
  epoch = bh.var(0)
  a_seq = bh.var(0)
  w_seq = bh.var(0)
  tid_base = 4

  def wait_col_credits(target):
    for y in range(1, last_rows):
      bh.wait(sf_cred, target, idx=y, role="brisc")
    if last_rows < MM_ROWS:
      with bh.if_(cx.lt(last_x)):
        for y in range(last_rows, MM_ROWS):
          bh.wait(sf_cred, target, idx=y, role="brisc")

  with bh.loop(0, (EXPERTS + ncols - 1) // ncols) as i_e:
    with bh.if_((cx + i_e * ncols).lt(bh.sld(lplan, 0))):
      with bh.loop(0, (max_pan + PB_W2 - 1) // PB_W2) as i_b:
        np_e = bh.sld(lplan, 64 + (cx + i_e * ncols) * 16 + 8)
        with bh.if_((i_b * PB_W2).lt(np_e)):
          rem = np_e - i_b * PB_W2
          cur_np = rem * rem.lt(PB_W2) + PB_W2 * rem.ge(PB_W2)
          with bh.if_(epoch.gt(0) & cy.eq(0)):
            wait_col_credits(epoch)
          epoch.set(epoch + 1)
          a_end = a_seq + cur_np * kgroups
          with bh.if_(cy.eq(0)):
            col_rect = bh.Rect(cx, 1, cx, (MM_ROWS - 1) - (MM_ROWS - last_rows) * cx.eq(last_x))
            pbase0 = bh.sld(lplan, 64 + (cx + i_e * ncols) * 16 + 4) + i_b * PB_W2
            with bh.loop(0, cur_np) as pi:
              with bh.loop(0, kgroups) as kg:
                off_b = (pi * INTER_T + kg * group) * 2048
                bh.dma_read(la, act_exp, group * 2048, l1_off=off_b, ext_off=((pbase0 + pi) * INTER_T + kg * group) * 2048)
                bh.dma_mcast(la, la, col_rect, group * 2048, sf_a, a_seq + pi * kgroups + kg + 1,
                             noc=0, off=off_b, include_self=False)
            bh.sync_set(sf_a, a_end, role="brisc")
          a_seq.set(a_end)
          bh.wait(sf_a, a_seq, role="trisc0")

          with bh.loop(0, (DT + last_rows - 1) // last_rows) as i_c:
            c = cy + i_c * (MM_ROWS - (MM_ROWS - last_rows) * cx.eq(last_x))
            with bh.if_(c.lt(DT)):
              with bh.loop(0, depth) as kg0:
                ext0 = bh.sld(lplan, 64 + (cx + i_e * ncols) * 16) * e_stride + (kg0 * pitch + c) * gb
                bh.dma_read(lw, w2, gb, l1_off=kg0 * gb, ext_off=ext0, tid=tid_base + kg0)
              with bh.if_(cur_np.eq(1)) as single_p:
                acc = bh.zeros(8)
                with bh.loop(0, kgroups) as kg:
                  bh.dma_wait(tid_base + (kg & (depth - 1)))
                  w_seq.set(w_seq + 1)
                  bh.sync_set(sf_w, w_seq, role="brisc")
                  with bh.if_((kg + depth).lt(kgroups)):
                    with bh.if_(w_seq.gt(depth)):
                      bh.wait(sf_wd, w_seq - depth, role="brisc")
                    ext_n = bh.sld(lplan, 64 + (cx + i_e * ncols) * 16) * e_stride + ((kg + depth) * pitch + c) * gb
                    bh.dma_read(lw, w2, gb, l1_off=((kg + depth) & (nslots - 1)) * gb, ext_off=ext_n, tid=tid_base + ((kg + depth) & (depth - 1)))
                  bh.wait(sf_w, w_seq, role="trisc0")
                  slot = kg & (nslots - 1)
                  for gi in range(group):
                    bh.mvmul_tile(acc, b=(la, (kg * group + gi) * 2048, dtypes.bf16),
                                  a=(lw, slot * gb + gi * tb, w_dtype))
                  bh.sync_set(sf_wd, w_seq, role="trisc0")
                bh.store(lo_p, acc, dtypes.bf16, off=0)
                bh.dma_write(out_exp, lo_p, 2048, l1_off=0, ext_off=(c * max_pan + bh.sld(lplan, 64 + (cx + i_e * ncols) * 16 + 4) + i_b * PB_W2) * 2048)
              with bh.else_(single_p):
                acc = [bh.zeros(8) for _ in range(PB_W2)]
                with bh.loop(0, kgroups) as kg:
                  bh.dma_wait(tid_base + (kg & (depth - 1)))
                  w_seq.set(w_seq + 1)
                  bh.sync_set(sf_w, w_seq, role="brisc")
                  with bh.if_((kg + depth).lt(kgroups)):
                    with bh.if_(w_seq.gt(depth)):
                      bh.wait(sf_wd, w_seq - depth, role="brisc")
                    ext_n = bh.sld(lplan, 64 + (cx + i_e * ncols) * 16) * e_stride + ((kg + depth) * pitch + c) * gb
                    bh.dma_read(lw, w2, gb, l1_off=((kg + depth) & (nslots - 1)) * gb, ext_off=ext_n, tid=tid_base + ((kg + depth) & (depth - 1)))
                  bh.wait(sf_w, w_seq, role="trisc0")
                  slot = kg & (nslots - 1)
                  for gi in range(group):
                    a_k = kg * group + gi
                    for p_i in range(PB_W2):
                      bh.mvmul_tile(acc[p_i],
                                    a=(lw, slot * gb + gi * tb, w_dtype) if p_i == 0 else None,
                                    b=(la, (p_i * INTER_T + a_k) * 2048, dtypes.bf16),
                                    keep_a=(p_i + 1 < PB_W2))
                  bh.sync_set(sf_wd, w_seq, role="trisc0")
                for p_i in range(PB_W2):
                  bh.store(lo_p, acc[p_i], dtypes.bf16, off=p_i * 2048)
                bh.dma_write(out_exp, lo_p, cur_np * 2048, ext_off=(c * max_pan + bh.sld(lplan, 64 + (cx + i_e * ncols) * 16 + 4) + i_b * PB_W2) * 2048)
              bh.wait(sf_wd, w_seq, role="brisc")

          bh.sync_set(sf_done, epoch, role="trisc0")
          bh.wait(sf_done, epoch, role="brisc")
          with bh.if_(cy.gt(0)):
            bh.sync_add(sf_cred, 1, idx=cy, remote=(cx, 0), noc=0)

  with bh.if_(epoch.gt(0) & cy.eq(0)):
    wait_col_credits(epoch)
  bh.wait(sf_a, a_seq, role="brisc")


def k_moe_scatter_conv_res(out_exp: DRAM[dtypes.bf16], exp_plan: DRAM[dtypes.u32], tok_scatter: DRAM[dtypes.u32],
                           taps: DRAM[dtypes.bf16], history: DRAM[dtypes.bf16], residual: DRAM[dtypes.fp32],
                           table: DRAM[dtypes.u32], out_x: DRAM[dtypes.fp32],
                           *, panels: int, max_pan: int, norm: float, workers: int = DT):
  """72-core channel-major scatter + 8-expert TRISC1 sum + L1 mlp_sconv + FP32 residual add.
  Reads ALL `total_pan` compact panels of channel c in ONE contiguous DMA burst (~340 KiB for M=256), gathers 8 rows
  per token purely in L1 into 8 tiles, sums in Dst in 16 cycles, and applies causal conv + residual!"""
  M = panels * 32
  lplan = bh.l1(64)
  lscat = bh.l1(M * 32)
  meta_p = bh.l1(panels * 2048)
  l_oexp = bh.l1(max_pan * 2048)  # 200 * 2048 = 400 KiB for M=256 (fits comfortably in 1,017 KiB L1!)
  l8 = bh.l1(TOP_K * 2048)        # 8 tiles for TRISC1 sum
  ly_p = bh.l1(panels * 2048, grid=True)     # all P summed BF16 panels in L1 for zero-DRAM-history sconv!
  sf_ly = bh.sflag(grid=True)
  llag, ltap, lres = bh.l1(3 * 2048), bh.l1(4 * 2048), bh.l1(4096)
  row64, lo_f32 = bh.l1(64), bh.l1(4096, depth=2)

  bh.dma_read(lplan, exp_plan, 64)
  total_pan = bh.sld(lplan, 4)
  bh.dma_read(lscat, tok_scatter, M * 32)
  bh.dma_read(meta_p, table, panels * 2048)
  n_tot = bh.sld(meta_p, 16)

  with bh.for_units(DT, workers) as (j_c, c):
    # ONE contiguous DMA burst for all compact panels of channel c!
    bh.dma_read(l_oexp, out_exp, total_pan * 2048, ext_off=c * max_pan * 2048)

    with bh.loop(0, panels) as p:
      p_base = p * 32
      with bh.if_(p_base.lt(n_tot)):
        with bh.loop(0, 32) as lr:
          tok = p_base + lr
          dst_ro = bh.tile_row_off(lr)
          with bh.if_(tok.lt(n_tot)) as act:
            with bh.loop(0, TOP_K) as kk:
              slot = bh.sld(lscat, (tok * TOP_K + kk) * 4)
              copy_row16(l8, kk * 2048 + dst_ro, l_oexp, (slot >> 5) * 2048 + bh.tile_row_off(slot & 31))
          with bh.else_(act):
            with bh.loop(0, TOP_K) as kk:
              zero_row16(l8, kk * 2048 + dst_ro)
        acc = bh.load(l8, dtypes.bf16, faces=8, off=0)
        for kk in range(1, TOP_K):
          acc += bh.load(l8, dtypes.bf16, faces=8, off=kk * 2048)
        bh.store(ly_p, acc, dtypes.bf16, off=p * 2048)
    bh.sync_set(sf_ly, j_c + 1, role="trisc2")
    bh.wait(sf_ly, j_c + 1, role="brisc")
    bh.wait(sf_ly, j_c + 1, role="trisc0")

    # Apply causal mlp_sconv + residual directly from resident ly_p
    _conv_p_epilogue(ly_p, c, llag, ltap, lres, row64, lo_f32, meta_p, taps, history, residual, out_x,
                     panels=panels, pb_start=0, pb=panels, ct=DT, resid=True, norm=norm, is_last_blk=True)


def k_extract_last_panel(blocks_p: DRAM[dtypes.fp32], x_p: DRAM[dtypes.fp32], ptab: DRAM[dtypes.u32],
                         dst_blocks: DRAM[dtypes.fp32], dst_x: DRAM[dtypes.fp32], dst_tab: DRAM[dtypes.u32],
                         *, panels: int, nblocks: int, workers: int = DT):
  """Copy only the single panel holding the last active token into 1-panel (dst_blocks, dst_x, dst_tab) for LM head."""
  meta_p = bh.l1(panels * 2048)
  buf = bh.l1(4096)
  out_tab = bh.l1(2048)
  bh.dma_read(meta_p, ptab, panels * 2048)
  last_tok = bh.sld(meta_p, 16) - 1
  last_p = last_tok >> 5
  last_r = last_tok & 31
  with bh.for_units(DT, workers) as (_, c):
    for b in range(nblocks):
      bh.dma_read(buf, blocks_p, 4096, ext_off=((b * panels + last_p) * DT + c) * 4096)
      bh.dma_write(dst_blocks, buf, 4096, ext_off=(b * DT + c) * 4096, noc=0)
    bh.dma_read(buf, x_p, 4096, ext_off=(last_p * DT + c) * 4096)
    bh.dma_write(dst_x, buf, 4096, ext_off=c * 4096, noc=0)
  with bh.if_(bh.core.id.eq(0)):
    with bh.loop(0, 512) as w:
      bh.sst(out_tab, w * 4, 0)
    src_off = last_tok * 64
    dst_off = last_r * 64
    bh.sst(out_tab, dst_off + 0, bh.sld(meta_p, src_off + 0))
    bh.sst(out_tab, dst_off + 4, 1)
    bh.sst(out_tab, dst_off + 8, bh.sld(meta_p, src_off + 8))
    bh.sst(out_tab, dst_off + 12, bh.sld(meta_p, src_off + 12))
    bh.sst(out_tab, 16, last_r + 1)
    bh.dma_write(dst_tab, out_tab, 2048, noc=0)

