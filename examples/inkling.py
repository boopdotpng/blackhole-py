"""Inkling 2 Mini inference on Blackhole. Each step processes a 32-row panel containing
consecutive prompt tokens from one sequence or one decode token per active sequence.
The step table supplies position, slot, and token ID for each active row.
"""
from __future__ import annotations

import json
import math
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import tinybh as bh
from tinybh import Cmp, DRAM, Host, dtypes

# ---- Model constants (Inkling 2 Mini) ----

if __package__:
  from . import inkling_mix as mix_ops
else:
  import inkling_mix as mix_ops

D, DT, EPS, mix_nstat = mix_ops.D, mix_ops.DT, mix_ops.EPS, mix_ops.mix_nstat
H = 24                  # query heads
KV = 8                  # KV heads (GQA group = 3)
GQA = H // KV           # 3
HD = 128                # head dim
HT = HD // 32           # 4 tiles per head
D_REL = 16
REL_EXTENT = 1024
REL_TILES = REL_EXTENT // 32  # 32 tiles
WINDOW = 1024
EXPERTS = 128
TOP_K = 8
SMALL_DECODE_ROWS = 4
# Packed prefix of a face-ordered BF16 tile through the last live row in face 1.
SMALL_BF16_STRIDE = 512 + SMALL_DECODE_ROWS * 32
W2_SPLIT_X = 8  # first worker column accumulating the second K segment
INTER = 1152
INTER_T = INTER // 32   # 36 tiles
Q_CLIP = 22.627416997969522
R_CLIP = 8.0
GC = 4.0
UC = 25.0
ROUTE_SCALE = 8.0
SOFTCAP = 30.0
EOS = 200006
RING = (WINDOW + 64) // 32  # sliding KV ring blocks: the window plus a chunk appended ahead (+1 for alignment)
MASK = -30000.0
# Step table row: pos, active, slot, token, row count, pool base, ring base, dense row limit (counts in row 0).
TAB_POOL, TAB_RING = 20, 24  # byte offsets of the full-attention pool / sliding ring base block of the row's sequence
PLAN_BYTES = 4 + EXPERTS * 4 + 60  # [n_used, ids...] padded to 64 B

TILE_BYTES = mix_ops.TILE_BYTES
FMT_FROM_LAYOUT = {"bfp4_b": dtypes.bfp4, "bfp8_b": dtypes.bfp8, "bf16": dtypes.bf16}


# ---- Host-side tilization & dtype helpers ----

def f32_to_bf16(x: np.ndarray) -> np.ndarray:
  """Round-to-nearest-even float32 -> uint16 BF16 bits."""
  u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
  return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_to_f32(u: np.ndarray) -> np.ndarray:
  return (np.asarray(u, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def tilize_panels(x: np.ndarray) -> np.ndarray:
  """Row-major [R, C] (R, C multiples of 32) -> [R//32, C//32, 1024] standard 32x32 Blackhole tiles."""
  r, c = x.shape
  assert r % 32 == 0 and c % 32 == 0, f"expected multiples of 32, got {x.shape}"
  p, ct = r // 32, c // 32
  return np.ascontiguousarray(
    x.reshape(p, 2, 16, ct, 2, 16).transpose(0, 3, 1, 4, 2, 5).reshape(p, ct, 1024)
  )


def untilize_panels(t: np.ndarray, p: int, ct: int) -> np.ndarray:
  """[P, CT, 1024] standard 32x32 tiles -> row-major [32*P, 32*CT]."""
  return np.ascontiguousarray(
    t.reshape(p, ct, 2, 2, 16, 16).transpose(0, 2, 4, 1, 3, 5).reshape(p * 32, ct * 32)
  )


def bcast_vec_to_tiles(v: np.ndarray, dtype: bh.DType = dtypes.fp32) -> np.ndarray:
  """Broadcast 1D vector [C] (padded to multiple of 32) to [CT, 1024] where all 32 rows equal v."""
  v = np.asarray(v, dtype=np.float32).reshape(-1)
  if len(v) % 32:
    v = np.pad(v, (0, 32 - len(v) % 32))
  rows = np.broadcast_to(v[None, :], (32, len(v))).copy()
  t = tilize_panels(rows)[0]  # [CT, 1024]
  return f32_to_bf16(t) if dtype is dtypes.bf16 else t


def pack_router_c(w: np.ndarray) -> np.ndarray:
  """Pack router W [128, D] into per-channel-tile BF16 [DT, 4, 1024] for fused 72-core L1 all-reduce."""
  t = tilize_panels(f32_to_bf16(np.asarray(w, np.float32).T))  # [DT, 4, 1024]
  return np.ascontiguousarray(t)


def pack_gate_c(down: np.ndarray, forget: np.ndarray, gain: np.ndarray) -> np.ndarray:
  """Pack gate (down [64, 2*D], forget [D, 64], gain [D, 64]) into per-channel-tile BF16 [DT, 8, 1024]:
  [dh0, dh1, dm0, dm1, f0, f1, a0, a1]."""
  dn = tilize_panels(f32_to_bf16(np.asarray(down, np.float32).T))        # [2*DT, 2, 1024]
  dh, dm = dn[:DT], dn[DT:]                                              # [DT, 2, 1024] each
  fg = tilize_panels(f32_to_bf16(np.asarray(forget, np.float32).T)).transpose(1, 0, 2)  # [DT, 2, 1024]
  gn = tilize_panels(f32_to_bf16(np.asarray(gain, np.float32).T)).transpose(1, 0, 2)    # [DT, 2, 1024]
  return np.ascontiguousarray(np.concatenate([dh, dm, fg, gn], axis=1))  # [DT, 8, 1024]


def bf16_weight_image(w: np.ndarray, group: int = 8) -> tuple[np.ndarray, dict[str, Any]]:
  """Pack fp32 W [N, K] into BF16 weight tiles [KT//group, pitch, group, 1024] matching repack.py."""
  w = np.asarray(w, dtype=np.float32)
  n, k = w.shape
  if n % 32:
    w = np.pad(w, ((0, 32 - n % 32), (0, 0)))
    n = w.shape[0]
  assert k % (group * 32) == 0, f"K={k} not divisible by 32*group={32 * group}"
  bits = f32_to_bf16(w.T)  # [K, N]
  kt, nt = k // 32, n // 32
  t = bits.reshape(kt, 2, 16, nt, 2, 16).transpose(0, 3, 1, 4, 2, 5).reshape(kt, nt, 1024)
  pitch = nt + (nt + 1) % 2
  img = np.zeros((kt // group, pitch, group, 1024), dtype=np.uint16)
  img[:, :nt] = t.reshape(kt // group, group, nt, 1024).swapaxes(1, 2)
  return img.reshape(-1), {"K": k, "N": n, "GROUP": group, "pitch": pitch, "format": "bf16"}


def k_embedding(weights: DRAM[dtypes.bf16], output: DRAM[dtypes.bf16],
                host_table: Host[dtypes.u32], table: DRAM[dtypes.u32],
                host_tau: Host[dtypes.fp32], tau: DRAM[dtypes.fp32],
                *, panels: int, workers: int, use_tau: bh.U32 = 0):
  """Stage host_table -> DRAM table (and host_tau -> DRAM tau when use_tau) and gather active token rows directly into tilized [P, 72, 32x32] BF16."""
  meta, row64, tile, ltau = bh.l1(32 * 64), bh.l1(64), bh.l1(2048), bh.l1(4096)
  with bh.for_units(panels * DT, workers) as (_, u):
    p, c = u // DT, u % DT
    bh.dma_read(meta, host_table, 32 * 64, ext_off=p * 32 * 64)
    with bh.if_(c.eq(0)):
      bh.dma_write(table, meta, 32 * 64, ext_off=p * 32 * 64, noc=0)
      with bh.if_(use_tau):
        bh.dma_read(ltau, host_tau, 4096, ext_off=p * 4096)
        bh.dma_write(tau, ltau, 4096, ext_off=p * 4096, noc=0)
    with bh.loop(0, 32) as lr:
      half_off = bh.tile_row_off(lr)
      with bh.if_(bh.sld(meta, lr * 64 + 4)) as act:
        tok = bh.sld(meta, lr * 64 + 12)
        bh.dma_read(row64, weights, 64, ext_off=(tok * DT + c) * 64)
        with bh.loop(0, 8) as w:
          bh.sst(tile, half_off + w * 4, bh.sld(row64, w * 4))
          bh.sst(tile, half_off + 512 + w * 4, bh.sld(row64, 32 + w * 4))
      with bh.else_(act):
        zero_row16(tile, half_off)
    bh.dma_write(output, tile, 2048, ext_off=(p * DT + c) * 2048, noc=0)


# ---- Kernel 2: Unified Tilized Batched Matmul (BF16/BFP8/BFP4 weights -> BF16/FP32) ----

MM_ROWS = 10   # worker grid column height: activations are multicast down each column of MM_ROWS cores
MM_XDEPTH = 6  # activation chunks in flight on a column leader


@contextmanager
def _mm_partials(x0, x1, weights, k0, k1, n, group, pitch, w_dtype, ksplit, workers, depth, fid):
  kt0, kt, nt = k0 // 32, (k0 + k1) // 32, n // 32
  kgroups = kt // group
  assert kgroups % ksplit == 0 and kt0 % group == 0
  kpg, kg0 = kgroups // ksplit, kt0 // group
  tb, xb = TILE_BYTES[w_dtype], group * 2048
  gb = group * tb
  lx = bh.l1(kt * 2048, grid=True)
  units = (nt * ksplit + workers - 1 - bh.core.id) // workers

  def read_x(g, buf, l1_off, tid):
    if k1 == 0:
      bh.dma_read(buf, x0, xb, l1_off=l1_off, ext_off=g * xb, tid=tid)
    else:
      with bh.if_(g.lt(kg0)) as first:
        bh.dma_read(buf, x0, xb, l1_off=l1_off, ext_off=g * xb, tid=tid)
      with bh.else_(first):
        bh.dma_read(buf, x1, xb, l1_off=l1_off, ext_off=(g - kg0) * xb, tid=tid)

  def issue_w(i, lw, l1_off, tid):
    u = bh.core.id + (i // kpg) * workers
    ext = (((u % ksplit) * kpg + i % kpg) * pitch + u // ksplit) * gb
    bh.dma_read(lw, weights, gb, l1_off=l1_off, ext_off=ext, tid=tid)

  wring = bh.prefetch_ring(gb, units * kpg, issue_w, depth=depth)
  xbcast = bh.column_bcast(lx, kgroups, xb, read_x, rows=MM_ROWS, depth=MM_XDEPTH, workers=workers)
  with bh.for_units(nt * ksplit, workers) as (j, u):
    col, ks = u // ksplit, u % ksplit
    acc = bh.zeros(8)
    with bh.loop(0, kpg) as kg:
      with wring.step(j * kpg + kg) as woff:
        xbcast.wait(ks * kpg + kg)
        xoff = (ks * kpg + kg) * xb
        with bh.loop(0, group) as g:
          bh.mvmul_tile(acc, b=(lx, xoff + g * 2048, dtypes.bf16), a=(wring.buf, woff + g * tb, w_dtype), fid=fid)
    yield j, col, ks, acc


def k_mm(x0: DRAM[dtypes.bf16], x1: DRAM[dtypes.bf16], weights: DRAM[dtypes.u8], out: DRAM[dtypes.bf16],
         *, k0: int, k1: int, n: int, group: int, pitch: int, w_dtype: bh.DType, out_dtype: bh.DType, ksplit: int,
         workers: int, depth: int = 4, fid: int | None = None):
  """One 32-row panel [x0 | x1] (K = k0 + k1) @ W -> [N/32] tiles over units (column, K chunk).
  Activations broadcast down each grid column (supporting 138 workers = 13x10 + 1x8); weights stream through a
  compiler-managed prefetch ring. When ksplit > 1, K-split partials reduce directly in L1 via dma_put."""
  max_u = (n // 32 * ksplit + workers - 1) // workers
  ob = TILE_BYTES[out_dtype]
  lo = bh.l1(ob, depth=2)
  lpart = bh.l1(max_u * (ksplit - 1) * 4096, grid=True) if ksplit > 1 else None
  lo_f32 = bh.l1(4096) if ksplit > 1 else None
  sf_part = bh.sflag(max_u, grid=True) if ksplit > 1 else None
  with _mm_partials(x0, x1, weights, k0, k1, n, group, pitch, w_dtype, ksplit, workers, depth, fid) as (j, col, ks, acc):
    if ksplit > 1:
      assert lpart is not None and lo_f32 is not None and sf_part is not None
      with bh.if_(ks.eq(0)) as is_lead:
        bh.wait(sf_part, ksplit - 1, idx=j, role="trisc0")
        with bh.loop(0, ksplit - 1) as p:
          acc += bh.load(lpart, dtypes.fp32, faces=8, off=(j * (ksplit - 1) + p) * 4096)
        bh.store(lo, acc, out_dtype)
        bh.dma_write(out, lo, ob, ext_off=col * ob)
      with bh.else_(is_lead):
        bh.store(lo_f32, acc, dtypes.fp32)
        u0 = col * ksplit
        lead = u0 % workers
        lead_j = u0 // workers
        bh.dma_put(lpart, lo_f32, (lead // MM_ROWS, lead % MM_ROWS), 4096, flag=sf_part, idx=lead_j,
                   dst_off=(lead_j * (ksplit - 1) + (ks - 1)) * 4096, noc=0)
    else:
      bh.store(lo, acc, out_dtype)
      bh.dma_write(out, lo, ob, ext_off=col * ob)


def k_sum_parts(part: DRAM[dtypes.fp32], out: DRAM[dtypes.bf16], *, nt: int, nparts: int, out_dtype: bh.DType, workers: int):
  """out[c] = sum_k part[k, c] for split projections and block-mix statistics."""
  li, lo = bh.l1(4096, depth=2), bh.l1(TILE_BYTES[out_dtype], depth=2)
  with bh.for_units(nt, workers) as (_, c):
    acc = bh.zeros(8)
    with bh.loop(0, nparts) as k2:
      bh.dma_read(li, part, 4096, ext_off=(k2 * nt + c) * 4096)
      acc += bh.load(li, dtypes.fp32, faces=8)
    bh.store(lo, acc, out_dtype)
    bh.dma_write(out, lo, TILE_BYTES[out_dtype], ext_off=c * TILE_BYTES[out_dtype])


def k_embed_norm(cur: DRAM[dtypes.bf16], gamma: DRAM[dtypes.fp32], out: DRAM[dtypes.fp32]):
  """Normalize one panel of gathered embeddings into the FP32 residual stream."""
  lx, lg, lo = bh.l1(2048, depth=2), bh.l1(4096, depth=2), bh.l1(4096, depth=2)
  sq = bh.zeros(8)
  with bh.loop(0, DT) as c:
    bh.dma_read(lx, cur, 2048, ext_off=c * 2048)
    x = bh.load(lx, dtypes.bf16, faces=8)
    sq += x * x
  inv = bh.rsqrt(bh.tile_sum(sq) * (1.0 / D) + EPS)
  with bh.loop(0, DT) as c:
    bh.dma_read(lx, cur, 2048, ext_off=c * 2048)
    bh.dma_read(lg, gamma, 4096, ext_off=c * 4096)
    bh.store(lo, bh.load(lx, dtypes.bf16, faces=8) * inv * bh.load(lg, dtypes.fp32, faces=8), dtypes.fp32)
    bh.dma_write(out, lo, 4096, ext_off=c * 4096)


def k_embed_norm_grid(cur: DRAM[dtypes.bf16], gamma: DRAM[dtypes.fp32], out: DRAM[dtypes.fp32], *, panels: bh.U32):
  """72-worker BF16->FP32 RMSNorm over `panels` consecutive 32-row panels (shared by decode and prefill)."""
  gx, gy = 8, 9
  inv_d = 1.0 / D
  lx, lg = bh.l1(2048), bh.l1(4096)
  lst = bh.l1(4096, grid=True)
  lo = bh.l1(4096, depth=2)
  sf_blk = bh.sflag(grid=True)
  c = bh.core.x * gy + bh.core.y
  bh.dma_read(lg, gamma, 4096, ext_off=c * 4096)
  with bh.loop(0, panels) as p:
    with bh.if_(p.gt(0)):
      bh.wait(sf_blk, p, role="trisc2")
    bh.dma_read(lx, cur, 2048, ext_off=(p * DT + c) * 2048)
    x = bh.load(lx, dtypes.bf16, faces=8)
    bh.store(lst, bh.tile_sum(x * x), dtypes.fp32)
    bh.all_reduce_sum(lst, 1, gx=gx, gy=gy, epoch=p + 1)
    y = bh.load(lx, dtypes.bf16, faces=8) * bh.rsqrt(bh.load(lst, dtypes.fp32, faces=8) * inv_d + EPS) * bh.load(lg, dtypes.fp32, faces=8)
    bh.sync_set(sf_blk, p + 1, role="trisc0")
    bh.store(lo, y, dtypes.fp32)
    bh.dma_write(out, lo, 4096, ext_off=(p * DT + c) * 4096)


# ---- Kernel 3b: Runtime-parameterized single-launch Block Mix / RMSNorm / Message Gate / Router ----
# Flags for k_mix_fused / k_mix_p: bit 0 = has_out, bit 1 = has_normed, bit 2 = has_gamma, bit 3 = gamma_per_q.
MIX_OUT, MIX_NORMED, MIX_GAMMA, MIX_GAMMA_PER_Q = 1, 2, 4, 8
MAX_NV = 5
MAX_MIX_Q = 12


def k_mix_fused(blocks: DRAM[dtypes.fp32], cur: DRAM[dtypes.fp32], queries: DRAM[dtypes.fp32], gamma: DRAM[dtypes.fp32],
                out: DRAM[dtypes.fp32], normed: DRAM[dtypes.bf16],
                *, nb: bh.U32, b0: bh.U32, nq: bh.U32, q0: bh.U32, flags: bh.U32, norm_stride: int = 2048, pair_queries: bool = False):
  """Single-launch Block Mix / RMSNorm on an 8x9=72-worker grid (1 worker per channel tile). Runtime nb, b0, nq, q0, flags."""
  gx, gy = 8, 9
  inv_d = 1.0 / D
  has_out = flags & MIX_OUT
  has_normed = flags & MIX_NORMED
  has_gamma = flags & MIX_GAMMA
  gamma_per_q = (flags & MIX_GAMMA_PER_Q).ne(0)

  lx = bh.l1(MAX_NV * 4096)
  lq = bh.l1(MAX_MIX_Q * 4096)
  lg = bh.l1(3 * 4096)
  lst = bh.l1(4096, grid=True)  # 1 packed FP32 tile holding up to 32 row-scalars (col s = stat s)
  lo = bh.l1(4096, depth=2)
  ln = bh.l1(2048, depth=2)

  c = bh.core.x * gy + bh.core.y
  with bh.dma_batch():
    mix_ops.read_vectors(blocks, cur, lx, nb=nb, b0=b0, panels=1, p=0, pi=0, c=c, max_nv=MAX_NV, batch=False)
    with bh.loop(0, nq) as q:
      bh.dma_read(lq, queries, 4096, l1_off=q * 4096, ext_off=((q0 + q) * DT + c) * 4096)
    with bh.if_(has_gamma):
      ng = 1 + (nq - 1) * (gamma_per_q & nq.gt(1))
      with bh.loop(0, ng) as q:
        bh.dma_read(lg, gamma, 4096, l1_off=q * 4096, ext_off=(q * DT + c) * 4096)

  with bh.if_(nq.eq(0)) as is_rms:
    x = bh.load(lx, dtypes.fp32, faces=8)
    bh.store(lst, bh.tile_sum(x * x), dtypes.fp32)
  with bh.else_(is_rms):
    mix_ops.mix_stats(lx, lq, lst, nb=1 if pair_queries else nb, nq=nq, gram=True, max_nv=MAX_NV, pair_queries=pair_queries)
  bh.all_reduce_sum(lst, 1, gx=gx, gy=gy)

  with bh.if_(nq.eq(0)) as is_rms2:
    y = bh.load(lx, dtypes.fp32, faces=8) * bh.rsqrt(bh.load(lst, dtypes.fp32, faces=8) * inv_d + EPS)
    with bh.if_(has_gamma):
      y *= bh.load(lg, dtypes.fp32, faces=8)
    with bh.if_(has_out):
      bh.store(lo, y, dtypes.fp32)
      bh.dma_write(out, lo, 4096, ext_off=c * 4096)
    with bh.if_(has_normed):
      bh.store(ln, y, dtypes.bf16)
      bh.dma_write(normed, ln, norm_stride, ext_off=c * norm_stride)
  with bh.else_(is_rms2):
    def write(q, o, y):
      with bh.if_(has_out):
        bh.store(lo, o, dtypes.fp32)
        bh.dma_write(out, lo, 4096, ext_off=((q0 + q) * DT + c) * 4096)
      with bh.if_(has_normed):
        with bh.if_(has_gamma):
          y *= bh.load(lg, dtypes.fp32, faces=8, off=(q * gamma_per_q) * 4096)
        bh.store(ln, y, dtypes.bf16)
        bh.dma_write(normed, ln, norm_stride, ext_off=(q0 + q) * DT * 2048 + c * norm_stride)
    if pair_queries: mix_ops.mix_pair_apply(lx, lst, nq=nq, max_nv=MAX_NV, emit=write)
    else: mix_ops.mix_apply(lx, lst, nb=nb, nq=nq, gram=True, max_nv=MAX_NV, emit=write)


def _mix_block_to_l1(blocks, cur, queries, *, nb, b0, nq, c, gx, gy, max_nq=3, resident_res=False):
  lx, lq = bh.l1(MAX_NV * 4096), bh.l1(max_nq * 4096)
  lst = bh.l1(4096, grid=True)
  lo_h, lhr = bh.l1(max_nq * 4096), bh.l1(max_nq * 2048)
  with bh.dma_batch():
    if resident_res:
      with bh.loop(0, nb) as j:
        bh.dma_read(lx, blocks, 4096, l1_off=j * 4096, ext_off=((b0 + j) * DT + c) * 4096)
    else:
      mix_ops.read_vectors(blocks, cur, lx, nb=nb, b0=b0, panels=1, p=0, pi=0, c=c, max_nv=MAX_NV, batch=False)
    for q in mix_ops.indices(nq):
      bh.dma_read(lq, queries, 4096, l1_off=q * 4096, ext_off=(q * DT + c) * 4096)
  if resident_res:
    bh.l1_copy(lx, nb * 4096, _o_res_l1(), 4096, SMALL_DECODE_ROWS * 64, count=2, stride=1024)
  mix_ops.mix_stats(lx, lq, lst, nb=nb, nq=nq, max_nv=MAX_NV)
  bh.all_reduce_sum(lst, 1, gx=gx, gy=gy)
  mix_ops.mix_to_l1(lx, lst, None, None, lo_h, lhr, nb=nb, nq=nq, max_nv=MAX_NV)
  return lo_h, lhr


def k_attn_mix_gate(blocks: DRAM[dtypes.fp32], cur: DRAM[dtypes.fp32], queries: DRAM[dtypes.fp32], gamma: DRAM[dtypes.fp32],
                    msgs: DRAM[dtypes.fp32], msgn: DRAM[dtypes.bf16], gate_w: DRAM[dtypes.bf16], normed: DRAM[dtypes.bf16],
                    *, nb: bh.U32, b0: bh.U32, nq: bh.U32, mi0: bh.U32, norm_stride: int = 2048):
  """Single-launch loop-pass attention input: mix(nb, nq) -> 3 message gates (batched 6-tile all-reduce) ->
  3 RMSNorms (packed 1-tile all-reduce) -> BF16 hn[0..2]. Runtime nb, b0, nq, mi0."""
  gx, gy = 8, 9
  inv_d = 1.0 / D
  c = bh.core.x * gy + bh.core.y
  multi_q = nq.gt(1)
  lo_h, lhr = _mix_block_to_l1(blocks, cur, queries, nb=nb, b0=b0, nq=nq, c=c, gx=gx, gy=gy, max_nq=3)

  lm, lmr, lwg = bh.l1(3 * 4096), bh.l1(3 * 2048), bh.l1(3 * 8 * 2048)
  lg_f32, lg_b16 = bh.l1(6 * 4096, grid=True), bh.l1(6 * 2048)
  lgated, lst_rms = bh.l1(3 * 4096), bh.l1(4096, grid=True)
  lgamma = bh.l1(3 * 4096)
  ln = bh.l1(2048, depth=2)

  with bh.dma_batch():
    with bh.loop(0, 3) as g_i:
      bh.dma_read(lm, msgs, 4096, l1_off=g_i * 4096, ext_off=((mi0 + g_i) * DT + c) * 4096)
      bh.dma_read(lmr, msgn, 2048, l1_off=g_i * 2048, ext_off=((mi0 + g_i) * DT + c) * 2048)
      bh.dma_read(lwg, gate_w, 8 * 2048, l1_off=g_i * 8 * 2048, ext_off=(g_i * DT + c) * 8 * 2048)
    with bh.loop(0, 1 + 2 * multi_q) as q:
      bh.dma_read(lgamma, gamma, 4096, l1_off=q * 4096, ext_off=(q * DT + c) * 4096)

  # Batched 3x gate_down -> ONE 6-tile L1 all-reduce
  with bh.loop(0, 3) as g_i:
    hsrc = g_i * multi_q
    wbase = g_i * 8 * 2048
    g0, g1 = bh.zeros(8), bh.zeros(8)
    bh.mvmul_tile(g0, b=(lhr, hsrc * 2048, dtypes.bf16), a=(lwg, wbase + 0 * 2048, dtypes.bf16), fid=FID_BF16, keep_b=True)
    bh.mvmul_tile(g1, a=(lwg, wbase + 1 * 2048, dtypes.bf16), fid=FID_BF16)
    bh.mvmul_tile(g0, b=(lmr, g_i * 2048, dtypes.bf16), a=(lwg, wbase + 2 * 2048, dtypes.bf16), fid=FID_BF16, keep_b=True)
    bh.mvmul_tile(g1, a=(lwg, wbase + 3 * 2048, dtypes.bf16), fid=FID_BF16)
    bh.store(lg_f32, g0, dtypes.fp32, off=(g_i * 2) * 4096)
    bh.store(lg_f32, g1, dtypes.fp32, off=(g_i * 2 + 1) * 4096)
  bh.all_reduce_sum(lg_f32, 6, gx=gx, gy=gy)

  with bh.loop(0, 6) as t:
    bh.store(lg_b16, bh.load(lg_f32, dtypes.fp32, faces=8, off=t * 4096), dtypes.bf16, off=t * 2048)

  # 3x forget/gain + packed 1-tile RMS all-reduce
  packed = bh.zeros(8)
  with bh.loop(0, 3) as g_i:
    hsrc = g_i * multi_q
    wbase = g_i * 8 * 2048
    f, a = bh.zeros(8), bh.zeros(8)
    for k_i in (0, 1):
      bh.mvmul_tile(f, b=(lg_b16, (g_i * 2 + k_i) * 2048, dtypes.bf16), a=(lwg, wbase + (4 + k_i) * 2048, dtypes.bf16),
                    fid=FID_BF16, keep_b=True)
      bh.mvmul_tile(a, a=(lwg, wbase + (6 + k_i) * 2048, dtypes.bf16), fid=FID_BF16)
    y = (1.0 - bh.tanh(f)) * bh.load(lo_h, dtypes.fp32, faces=8, off=hsrc * 4096) + bh.tanh(a) * bh.load(lm, dtypes.fp32, faces=8, off=g_i * 4096)
    bh.store(lgated, y, dtypes.fp32, off=g_i * 4096)
    bh.col_insert(packed, bh.tile_sum(y * y), g_i)
  bh.store(lst_rms, packed, dtypes.fp32)
  bh.all_reduce_sum(lst_rms, 1, gx=gx, gy=gy)

  P = bh.load(lst_rms, dtypes.fp32, faces=8)
  with bh.loop(0, 3) as g_i:
    r_inv = bh.rsqrt(bh.col_bcast(P, g_i) * inv_d + EPS)
    y = bh.load(lgated, dtypes.fp32, faces=8, off=g_i * 4096) * r_inv * bh.load(lgamma, dtypes.fp32, faces=8, off=(g_i * multi_q) * 4096)
    bh.store(ln, y, dtypes.bf16)
    bh.dma_write(normed, ln, norm_stride, ext_off=g_i * DT * 2048 + c * norm_stride)


# Live from the fused router through W13 to W2, which execute consecutively in one graph.
# W13 broadcasts the plan and route weights together. W2 reuses its local copy of the plan.
ROUTE_BYTES = PLAN_BYTES + (EXPERTS // 32) * 2048
ROUTE_L1 = bh.fw.L1_SIZE - ROUTE_BYTES


def _o_res_l1():
  # Tile 0 stays on its O worker until W2. Tile 1 is addressed using the
  # router's nine-row grid, which gives each channel a different owner.
  return bh.l1(8192, at=ROUTE_L1 - 8192, grid=True)


MOE_INPUT_SPLIT_X = 7


def _moe_input_l1(stride):
  # Router and W13 share this buffer on the two activation broadcast leaders.
  guard = max(0, 1024 - stride)
  return bh.l1(DT * stride + guard, at=bh.Device.kernel_data_base, grid=True)


def _moe_route_l1():
  return bh.l1(ROUTE_BYTES, at=ROUTE_L1, grid=True)


def _router_top8(row, scores, biased, orow, out_off=0):
  """Cache one winner per eight experts. Only the winning group changes after a pick."""
  width = 8
  groups = EXPERTS // width
  keys, best_keys, best_ids = bh.l1(EXPERTS * 4), bh.l1(groups * 4), bh.l1(groups * 4)
  def group_best(g, initialize):
    bk, be = bh.var(0x80000000), bh.var(g * width)
    with bh.loop(0, width) as i:
      e = g * width + i
      if initialize:
        bits = bh.sld(biased, bh.tile_elem_off(row, e, dtypes.fp32))
        key = bits ^ ((0 - (bits >> 31)) & 0x7FFFFFFF)
        bh.sst(keys, e * 4, key)
      else:
        key = bh.sld(keys, e * 4)
      with bh.if_(bk.lt(key)):
        bk.set(key); be.set(e)
    bh.sst(best_keys, g * 4, bk)
    bh.sst(best_ids, g * 4, be)

  with bh.loop(0, groups) as g:
    group_best(g, True)
  with bh.loop(0, TOP_K) as k:
    bk, winner = bh.var(0x80000000), bh.var(0)
    with bh.loop(0, groups) as g:
      key = bh.sld(best_keys, g * 4)
      with bh.if_(bk.lt(key)):
        bk.set(key); winner.set(g)
    e = bh.sld(best_ids, winner * 4)
    bh.sst(orow, out_off + k * 4, e)
    bh.sst(orow, out_off + 32 + k * 4, bh.sld(scores, bh.tile_elem_off(row, e, dtypes.fp32)))
    bh.sst(keys, e * 4, 0x80000000)
    group_best(winner, False)


def k_mlp_mix_router(blocks: DRAM[dtypes.fp32], cur: DRAM[dtypes.fp32], queries: DRAM[dtypes.fp32], gamma: DRAM[dtypes.fp32],
                     msgs: DRAM[dtypes.fp32], msgn: DRAM[dtypes.bf16], gate_w: DRAM[dtypes.bf16],
                     router_w: DRAM[dtypes.bf16], router_bias: DRAM[dtypes.fp32], table: DRAM[dtypes.u32],
                     normed: DRAM[dtypes.bf16], wn: DRAM[dtypes.bf16], plan: DRAM[dtypes.u32],
                     *, nb: bh.U32, has_gate: bh.U32, mi: bh.U32, resident_route: bool = False, resident_res: bool = False, norm_stride: int = 2048):
  """Single-launch MLP entry: mix(nb, nq=1) -> optional message gate + RMSNorm -> BF16 hm -> router matmul
  (4-tile L1 all-reduce) -> active-row parallel top-8 -> core-0 moe_plan + wn. Runtime nb, has_gate, mi."""
  gx, gy = 8, 9
  et = EXPERTS // 32
  inv_d = 1.0 / D
  c = bh.core.x * gy + bh.core.y
  lo_h, lhr = _mix_block_to_l1(blocks, cur, queries, nb=nb, b0=0, nq=1, c=c, gx=gx, gy=gy, max_nq=1, resident_res=resident_res)

  lgamma, lhm, lwr = bh.l1(4096), bh.l1(2048), bh.l1(et * 2048)
  lrlog = bh.l1(et * 4096, grid=True)
  lm, lmr, lwg = bh.l1(4096), bh.l1(2048), bh.l1(8 * 2048)
  lg_f32, lg_b16, lgated, lst_rms = bh.l1(2 * 4096, grid=True), bh.l1(2 * 2048), bh.l1(4096), bh.l1(4096, grid=True)
  with bh.dma_batch():
    bh.dma_read(lgamma, gamma, 4096, ext_off=c * 4096)
    bh.dma_read(lwr, router_w, et * 2048, ext_off=c * et * 2048)
    with bh.if_(has_gate):
      bh.dma_read(lm, msgs, 4096, ext_off=(mi * DT + c) * 4096)
      bh.dma_read(lmr, msgn, 2048, ext_off=(mi * DT + c) * 2048)
      bh.dma_read(lwg, gate_w, 8 * 2048, ext_off=c * 8 * 2048)

  with bh.if_(has_gate) as gated:
    g0, g1 = bh.zeros(8), bh.zeros(8)
    bh.mvmul_tile(g0, b=(lhr, 0, dtypes.bf16), a=(lwg, 0, dtypes.bf16), fid=FID_BF16, keep_b=True)
    bh.mvmul_tile(g1, a=(lwg, 2048, dtypes.bf16), fid=FID_BF16)
    bh.mvmul_tile(g0, b=(lmr, 0, dtypes.bf16), a=(lwg, 2 * 2048, dtypes.bf16), fid=FID_BF16, keep_b=True)
    bh.mvmul_tile(g1, a=(lwg, 3 * 2048, dtypes.bf16), fid=FID_BF16)
    bh.store(lg_f32, g0, dtypes.fp32, off=0)
    bh.store(lg_f32, g1, dtypes.fp32, off=4096)
    bh.all_reduce_sum(lg_f32, 2, gx=gx, gy=gy)
    for k_i in (0, 1):
      bh.store(lg_b16, bh.load(lg_f32, dtypes.fp32, faces=8, off=k_i * 4096), dtypes.bf16, off=k_i * 2048)
    f, a = bh.zeros(8), bh.zeros(8)
    for k_i in (0, 1):
      bh.mvmul_tile(f, b=(lg_b16, k_i * 2048, dtypes.bf16), a=(lwg, (4 + k_i) * 2048, dtypes.bf16), fid=FID_BF16, keep_b=True)
      bh.mvmul_tile(a, a=(lwg, (6 + k_i) * 2048, dtypes.bf16), fid=FID_BF16)
    y = (1.0 - bh.tanh(f)) * bh.load(lo_h, dtypes.fp32, faces=8) + bh.tanh(a) * bh.load(lm, dtypes.fp32, faces=8)
    bh.store(lgated, y, dtypes.fp32)
    bh.store(lst_rms, bh.tile_sum(y * y), dtypes.fp32)
    bh.all_reduce_sum(lst_rms, 1, gx=gx, gy=gy)
    hm_g = bh.load(lgated, dtypes.fp32, faces=8) * bh.rsqrt(bh.load(lst_rms, dtypes.fp32, faces=8) * inv_d + EPS) * bh.load(lgamma, dtypes.fp32, faces=8)
    bh.store(lhm, hm_g, dtypes.bf16)
  with bh.else_(gated):
    hm_u = bh.load(lhr, dtypes.bf16, faces=8) * bh.load(lgamma, dtypes.fp32, faces=8)
    bh.store(lhm, hm_u, dtypes.bf16)

  if resident_route:
    inputs = _moe_input_l1(norm_stride)
    for x in (0, MOE_INPUT_SPLIT_X):
      bh.dma_put(inputs, lhm, (x, 0), norm_stride, dst_off=c * norm_stride, noc=1)
  else:
    bh.dma_write(normed, lhm, norm_stride, ext_off=c * norm_stride)

  # Local partial router logits -> 4-tile L1 all-reduce
  for t in range(et):
    rt = bh.zeros(8)
    bh.mvmul_tile(rt, b=(lhm, 0, dtypes.bf16) if t == 0 else None, a=(lwr, t * 2048, dtypes.bf16),
                  fid=FID_BF16, keep_b=(t + 1 < et))
    bh.store(lrlog, rt, dtypes.fp32, off=t * 4096)
  bh.all_reduce_sum(lrlog, et, gx=gx, gy=gy)

  # Active-row parallel top-8 -> dma_put 64B to core (0,0), then core 0 builds plan + wn (zero DRAM round-trips)
  meta = bh.l1(2048)
  lbias, ls, lsb = bh.l1(et * 4096), bh.l1(et * 4096), bh.l1(et * 4096)
  orow = bh.l1(64)
  lsel = bh.l1(2048, grid=True)
  sf_topk = bh.sflag(grid=True)
  wf, used = bh.l1(et * 2048), bh.l1(EXPERTS * 4)
  lplan = _moe_route_l1() if resident_route else bh.l1(PLAN_BYTES)
  lwn_o = lplan if resident_route else bh.l1(2048, depth=2)

  with bh.if_(c.lt(32)):
    bh.dma_read(meta, table, 2048)
    with bh.if_(bh.sld(meta, c * 64 + 4)):
      bh.dma_read(lbias, router_bias, et * 4096)
      for t in range(et):
        sg = bh.sigmoid(bh.load(lrlog, dtypes.fp32, faces=8, off=t * 4096))
        bh.store(ls, sg, dtypes.fp32, off=t * 4096)
        bh.store(lsb, sg + bh.load(lbias, dtypes.fp32, faces=8, off=t * 4096), dtypes.fp32, off=t * 4096)
      _router_top8(c, ls, lsb, orow)
      with bh.if_(c.gt(0)) as is_rem:
        bh.dma_put(lsel, orow, (0, 0), 64, flag=sf_topk, dst_off=c * 64, noc=0)
      with bh.else_(is_rem):
        bh.l1_copy(lsel, 0, orow, 0, 64)

  with bh.if_(c.eq(0)):
    n_rem = bh.var(0)
    with bh.loop(1, _panel_row_limit(meta)) as r_i:
      with bh.if_(bh.sld(meta, r_i * 64 + 4)):
        n_rem.set(n_rem + 1)
    # Zero wf via TRISC2 (~0.2 us vs 2048 BRISC stores!) while waiting on remote top-k results
    z0 = bh.zeros(8)
    for t in range(et):
      bh.store(wf, z0, dtypes.bf16, off=t * 2048)
    bh.l1_zero(used, 0, EXPERTS * 4)
    bh.wait(sf_topk, n_rem, role="brisc")
    with bh.loop(0, _panel_row_limit(meta)) as r_i:
      with bh.if_(bh.sld(meta, r_i * 64 + 4)):
        with bh.loop(0, TOP_K) as kk:
          e = bh.sld(lsel, r_i * 64 + kk * 4)
          sb = bh.sld(lsel, r_i * 64 + 32 + kk * 4)
          bf = (sb + 0x7FFF + ((sb >> 16) & 1)) >> 16
          bh.sst16(wf, bh.tile_elem_off(r_i, e, dtypes.bf16), bf)
          bh.sst(used, e * 4, 1)
    cnt = bh.var(0)
    with bh.loop(0, EXPERTS) as e:
      with bh.if_(bh.sld(used, e * 4)):
        bh.sst(lplan, 4 + cnt * 4, e)
        cnt.set(cnt + 1)
    bh.sst(lplan, 0, cnt)
    if not resident_route: bh.dma_write(plan, lplan, PLAN_BYTES, noc=0)
    rs = bh.load(wf, dtypes.bf16, faces=8, off=0)
    for t in range(1, et):
      rs += bh.load(wf, dtypes.bf16, faces=8, off=t * 2048)
    f_sc = bh.rcp(bh.tile_sum(rs) + 1e-20) * ROUTE_SCALE
    for t in range(et):
      bh.store(lwn_o, bh.load(wf, dtypes.bf16, faces=8, off=t * 2048) * f_sc, dtypes.bf16,
               off=PLAN_BYTES + t * 2048 if resident_route else 0)
      if not resident_route: bh.dma_write(wn, lwn_o, 2048, ext_off=t * 2048)


def k_mix_stats(blocks: DRAM[dtypes.fp32], cur: DRAM[dtypes.fp32], queries: DRAM[dtypes.fp32], parts: DRAM[dtypes.fp32],
                *, nb: int, b0: int, nq: int, gram: bool, tpc: int):
  """parts[core, s]: statistic s summed over this core's tpc channel tiles (grid DT // tpc)."""
  nv, nstat = nb + 1, mix_nstat(nb, nq, gram)
  lx = bh.l1(tpc * nv * 4096)
  lq = bh.l1(tpc * nq * 4096) if nq else None
  lo = bh.l1(4096, depth=2)
  core = bh.core.id
  c0 = core * tpc
  for j in range(nv):
    src, base = (blocks, (b0 + j) * DT) if j < nb else (cur, 0)
    bh.dma_read(lx, src, tpc * 4096, l1_off=j * tpc * 4096, ext_off=(base + c0) * 4096)
  if nq:
    assert lq is not None
    with bh.loop(0, nq) as q:
      bh.dma_read(lq, queries, tpc * 4096, l1_off=q * tpc * 4096, ext_off=(q * DT + c0) * 4096)

  def emit(st, prods):
    acc = None
    for (ba, oa), (bb, ob) in prods:
      da = bh.load(ba, dtypes.fp32, faces=8, off=oa)
      db = da if (bb, ob) == (ba, oa) else bh.load(bb, dtypes.fp32, faces=8, off=ob)
      acc = da * db if acc is None else acc + da * db
    bh.store(lo, bh.tile_sum(acc), dtypes.fp32)
    bh.dma_write(parts, lo, 4096, ext_off=(core * nstat + st) * 4096)

  X = lambda j, t: (lx, (j * tpc + t) * 4096)  # noqa: E731
  s = 0
  for j in range(nv):
    emit(s, [(X(j, t), X(j, t)) for t in range(tpc)]); s += 1
  if gram:
    for j in range(nv):
      for k2 in range(j + 1, nv):
        emit(s, [(X(j, t), X(k2, t)) for t in range(tpc)]); s += 1
  if nq:
    with bh.loop(0, nq) as q:
      for j in range(nv):
        emit(s + q * nv + j, [((lq, (q * tpc + t) * 4096), X(j, t)) for t in range(tpc)])


def k_mix_apply(blocks: DRAM[dtypes.fp32], cur: DRAM[dtypes.fp32], stats: DRAM[dtypes.fp32], gamma: DRAM[dtypes.fp32],
                out: DRAM[dtypes.fp32], normed: DRAM[dtypes.bf16],
                *, nb: int, b0: int, nq: int, has_out: bool, has_normed: bool, has_gamma: bool, gamma_per_q: bool,
                workers: int):
  """Units (q, c): coef_j = softmax_j(q . x_j r_j / sqrt(D)) r_j with r_j = rsqrt(|x_j|^2 / D + eps); out = sum_j coef_j
  x_j[c]; normed = out * rsqrt(|out|^2 / D + eps) (* gamma). nq = 0: plain RMSNorm of cur."""
  nv = nb + 1
  gram = has_normed and nq > 0
  npair = nv * (nv - 1) // 2 if gram else 0
  nqq = max(nq, 1)
  inv_d, inv_sqrt_d = 1.0 / D, 1.0 / math.sqrt(D)
  lst = bh.l1((2 * nv + npair) * 4096)
  lx = bh.l1(nv * 4096)
  lg = bh.l1(4096) if has_gamma else None
  lc = bh.l1(nv * 4096)
  lo = bh.l1(4096, depth=2) if has_out else None
  ln = bh.l1(2048, depth=2) if has_normed else None
  with bh.for_units(DT * nqq, workers) as (_, u):
    q, c = u // DT, u % DT
    for k2 in range(nv):
      bh.dma_read(lst, stats, 4096, l1_off=k2 * 4096, ext_off=k2 * 4096)
    if nq:
      bh.dma_read(lst, stats, nv * 4096, l1_off=nv * 4096, ext_off=(nv + npair + q * nv) * 4096)
    if npair:
      bh.dma_read(lst, stats, npair * 4096, l1_off=2 * nv * 4096, ext_off=nv * 4096)
    for k2 in range(nv):
      src, base = (blocks, (b0 + k2) * DT) if k2 < nb else (cur, 0)
      bh.dma_read(lx, src, 4096, l1_off=k2 * 4096, ext_off=(base + c) * 4096)
    if has_gamma:
      assert lg is not None
      bh.dma_read(lg, gamma, 4096, ext_off=((q if gamma_per_q else 0) * DT + c) * 4096)
    ST = lambda i: bh.load(lst, dtypes.fp32, faces=8, off=i * 4096)  # noqa: E731
    if nq == 0:
      bh.store(lc, bh.rsqrt(ST(0) * inv_d + EPS), dtypes.fp32)
    else:
      ls = []
      for k2 in range(nv):
        rk = bh.rsqrt(ST(k2) * inv_d + EPS)
        bh.store(lc, rk, dtypes.fp32, off=k2 * 4096)
        ls.append(ST(nv + k2) * rk * inv_sqrt_d)
      m = ls[0]
      for k2 in range(1, nv): m = bh.maximum(m, ls[k2])
      es = [bh.exp(lk - m) for lk in ls]
      tot = es[0]
      for e in es[1:]: tot = tot + e
      inv = bh.rcp(tot)
      cs = [es[k2] * inv * bh.load(lc, dtypes.fp32, faces=8, off=k2 * 4096) for k2 in range(nv)]
      for k2 in range(nv): bh.store(lc, cs[k2], dtypes.fp32, off=k2 * 4096)
    CO = lambda i: bh.load(lc, dtypes.fp32, faces=8, off=i * 4096)  # noqa: E731
    o = None
    for k2 in range(nv):
      t = bh.load(lx, dtypes.fp32, faces=8, off=k2 * 4096) * CO(k2)
      o = t if o is None else o + t
    if has_out:
      assert lo is not None
      bh.store(lo, o, dtypes.fp32)
      bh.dma_write(out, lo, 4096, ext_off=(q * DT + c) * 4096)
    if has_normed:
      assert ln is not None
      y = o
      if gram:
        n2 = None
        for k2 in range(nv):
          ck = CO(k2)
          t = ck * ck * ST(k2)
          n2 = t if n2 is None else n2 + t
        pi = 0
        for a in range(nv):
          for b2 in range(a + 1, nv):
            n2 = n2 + CO(a) * CO(b2) * ST(2 * nv + pi) * 2.0
            pi += 1
        y = y * bh.rsqrt(n2 * inv_d + EPS)
      if has_gamma:
        assert lg is not None
        y = y * bh.load(lg, dtypes.fp32, faces=8)
      bh.store(ln, y, dtypes.bf16)
      bh.dma_write(normed, ln, 2048, ext_off=(q * DT + c) * 2048)


def k_lm_head(x: DRAM[dtypes.bf16], weights: DRAM[dtypes.u8], logits: DRAM[dtypes.bf16],
              table: DRAM[dtypes.u32], out: Host[dtypes.u32], *, k: int, n: int, group: int, pitch: int, vocab: int, workers: int):
  """Project logits and select each worker's greedy token from the same BF16 tiles in L1."""
  nt = n // 32
  max_units = (nt + workers - 1) // workers
  tiles, maxima = (bh.l1(max_units * 2048, grid=True) for _ in range(2))
  meta, best = bh.l1(2048), bh.l1(256)
  ready = bh.sflag(grid=True)
  bh.dma_read(meta, table, 2048)
  with _mm_partials(x, x, weights, k, 0, n, group, pitch, dtypes.bf16, 1, workers, 4, FID_BF16) as (j, col, _, acc):
    bh.store(tiles, acc, dtypes.bf16, off=j * 2048)
    if vocab % 32:
      with bh.if_(col.eq(vocab // 32)):
        bh.col_mask(acc, Cmp.GE, vocab % 32, float("-inf"))
    bh.store(maxima, bh.tile_max(acc), dtypes.bf16, off=j * 2048)
  bh.sync_set(ready, 1, role="trisc2")
  bh.wait(ready, 1, role="ncrisc")
  with bh.dma_batch(noc=1):
    with bh.for_units(nt, workers) as (j, col):
      bh.dma_write(logits, tiles, 2048, l1_off=j * 2048, ext_off=col * 2048)
  bh.wait(ready, 1, role="brisc")
  with bh.loop(0, _panel_row_limit(meta)) as row:
    with bh.if_(bh.sld(meta, row * 64 + 4)):
      rb = bh.tile_row_off(row)
      best_key, best_tile = bh.var(0x80000000), bh.var(0)
      with bh.for_units((vocab + 31) // 32, workers) as (j, _):
        bits = bh.sld16(maxima, j * 2048 + rb) << 16
        key = bits ^ ((0 - (bits >> 31)) & 0x7fffffff)
        with bh.if_(best_key.lt(key)):
          best_key.set(key)
          best_tile.set(j)
      first = (bh.core.id + best_tile * workers) * 32
      idx = bh.var(0)
      # Scan backwards so a BF16 tie selects the first valid column in this tile.
      with bh.loop(0, 32) as i:
        col = 31 - i
        bits = bh.sld16(tiles, best_tile * 2048 + rb + (col >> 4) * 512 + (col & 15) * 2) << 16
        key = bits ^ ((0 - (bits >> 31)) & 0x7fffffff)
        with bh.if_(key.eq(best_key) & (first + col).lt(vocab)): idx.set(first + col)
      bh.sst(best, row * 8, best_key)
      bh.sst(best, row * 8 + 4, idx)
  bh.dma_write(out, best, 256, ext_off=bh.core.id * 256, noc=0)


def k_message_gate(g: DRAM[dtypes.bf16], weights: DRAM[dtypes.u8], h: DRAM[dtypes.fp32], m: DRAM[dtypes.fp32],
                   out: DRAM[dtypes.fp32]):
  """One worker per output tile. Project the rank-64 state into forget and gain, then apply both gates in Dst."""
  c = bh.core.id
  x, forget, gain, lh, lm, lo = (bh.l1(4096) for _ in range(6))
  bh.dma_read(x, g, 4096)
  bh.dma_read(forget, weights, 4096, ext_off=c * 4096)
  bh.dma_read(gain, weights, 4096, ext_off=(DT + c) * 4096)
  f, a = bh.zeros(8), bh.zeros(8)
  for off in (0, 2048):
    bh.mvmul_tile(f, b=(x, off, dtypes.bf16), a=(forget, off, dtypes.bf16), fid=FID_BF16, keep_b=True)
    bh.mvmul_tile(a, a=(gain, off, dtypes.bf16), fid=FID_BF16)
  bh.dma_read(lh, h, 4096, ext_off=c * 4096)
  bh.dma_read(lm, m, 4096, ext_off=c * 4096)
  y = (1.0 - bh.tanh(f)) * bh.load(lh, dtypes.fp32, faces=8) + bh.tanh(a) * bh.load(lm, dtypes.fp32, faces=8)
  bh.store(lo, y, dtypes.fp32)
  bh.dma_write(out, lo, 4096, ext_off=c * 4096)


# ---- Scalar tile-row helpers (BF16 32x32 tile: row r cols 0..15 at row16(r), cols 16..31 at row16(r) + 512) ----

def copy_row16(dst, dst_off, src, src_off):
  """Copy one BF16 tile row (2 x 32 B) between L1 tiles on BRISC via 4-wide pipelined l1_copy."""
  bh.l1_copy(dst, dst_off, src, src_off, 32, stride=512, count=2)


def zero_row16(dst, dst_off):
  bh.l1_zero(dst, dst_off, 32, stride=512, count=2)


def zero_l1(buf, nbytes: int, off=0):
  with bh.loop(0, nbytes // 4) as w:
    bh.sst(buf, off + w * 4, 0)


def k_conv(y: DRAM[dtypes.bf16], taps: DRAM[dtypes.bf16], history: DRAM[dtypes.bf16], residual: DRAM[dtypes.fp32],
           sel: DRAM[dtypes.bf16], out: DRAM[dtypes.fp32], table: DRAM[dtypes.u32],
           *, ct: int, resid: bool, prompt: bool, dyn: bool, norm: float, out_dtype: bh.DType, workers: int):
  """out[:, c] = (y + sum_l lag_l(y) * (taps_l + dyn_l)) * norm (+ residual) for channel tiles c < ct of one 32-row panel."""
  meta, row64, ly = bh.l1(2048), bh.l1(64), bh.l1(2048)
  llag, ltap = bh.l1(3 * 2048), bh.l1(4 * 2048)
  lres = bh.l1(4096) if resid else None
  ldyn = bh.l1(2048) if dyn else None
  lsel = bh.l1(4 * 2048) if dyn else None
  ob = TILE_BYTES[out_dtype]
  lo = bh.l1(ob, depth=2)

  bh.dma_read(meta, table, 2048)
  with bh.for_units(ct, workers) as (_, c):
    bh.dma_read(ly, y, 2048, ext_off=c * 2048)
    with bh.loop(0, 4) as l:
      bh.dma_read(ltap, taps, 2048, l1_off=l * 2048, ext_off=(l * ct + c) * 2048)
    if resid:
      assert lres is not None
      bh.dma_read(lres, residual, 4096, ext_off=c * 4096)
    if dyn:
      assert ldyn is not None and lsel is not None
      bh.dma_read(ldyn, y, 2048, ext_off=ct * 2048)
      bh.dma_read(lsel, sel, 4 * 2048, ext_off=(c >> 2) * 4 * 2048)

    def from_history(dst_off, slot, pos, lag):
      with bh.if_(pos.ge(lag)) as ok:
        bh.dma_read(row64, history, 64, ext_off=((slot * 4 + ((pos - lag) & 3)) * ct + c) * 64)
        with bh.loop(0, 8) as w:
          bh.sst(llag, dst_off + w * 4, bh.sld(row64, w * 4))
          bh.sst(llag, dst_off + 512 + w * 4, bh.sld(row64, 32 + w * 4))
      with bh.else_(ok):
        zero_row16(llag, dst_off)

    with bh.loop(0, 32) as lr:
      dst = bh.tile_row_off(lr)
      with bh.if_(bh.sld(meta, lr * 64 + 4)) as act:
        pos, slot = bh.sld(meta, lr * 64), bh.sld(meta, lr * 64 + 8)
        with bh.loop(1, 4) as lag:
          dst_off = (lag - 1) * 2048 + dst
          if prompt:
            with bh.if_(lr.ge(lag)) as in_chunk:
              copy_row16(llag, dst_off, ly, bh.tile_row_off(lr - lag))
            with bh.else_(in_chunk):
              from_history(dst_off, slot, pos, lag)
          else:
            from_history(dst_off, slot, pos, lag)
      with bh.else_(act):
        with bh.loop(0, 3) as l:
          zero_row16(llag, l * 2048 + dst)

    n_chunk = bh.sld(meta, 16)
    with bh.loop(0, 32) as lr:
      commit = bh.sld(meta, lr * 64 + 4)
      if prompt:
        commit = commit & (lr + 4).ge(n_chunk)
      with bh.if_(commit):
        pos, slot = bh.sld(meta, lr * 64), bh.sld(meta, lr * 64 + 8)
        src = bh.tile_row_off(lr)
        bh.l1_copy(row64, 0, ly, src, 32)
        bh.l1_copy(row64, 32, ly, src + 512, 32)
        bh.dma_write(history, row64, 64, ext_off=((slot * 4 + (pos & 3)) * ct + c) * 64, noc=0)

    def tap(l):
      t = bh.load(ltap, dtypes.bf16, faces=8, off=l * 2048)
      if not dyn: return t
      d = bh.zeros(8)
      bh.mvmul_tile(d, b=(ldyn, 0, dtypes.bf16), a=(lsel, l * 2048, dtypes.bf16), fid=4)
      return t + d

    dy = bh.load(ly, dtypes.bf16, faces=8)
    acc = dy + dy * tap(0)
    for l in range(1, 4):
      acc += bh.load(llag, dtypes.bf16, faces=8, off=(l - 1) * 2048) * tap(l)
    acc = acc * norm
    if resid:
      assert lres is not None
      acc += bh.load(lres, dtypes.fp32, faces=8)
    bh.store(lo, acc, out_dtype)
    bh.dma_write(out, lo, ob, ext_off=c * ob)


def k_headnorm(x: DRAM[dtypes.bf16], scale: DRAM[dtypes.bf16], out: DRAM[dtypes.bf16], table: DRAM[dtypes.u32],
               *, x_dtype: bh.DType, x_c0: int, hw: int, mode: str, clip: float, post: float,
               has_scale: bool, face: bool, nblk: int = 0):
  """Per head h (hw tiles of x starting at tile x_c0 + h * hw; face: two 16-wide heads per tile):
  y = x * scale; clip: y * min(clip / (|y| + 1e-6), 1) * post; rms: y * rsqrt(mean(y^2) + eps) * post. BF16 out."""
  tb = TILE_BYTES[x_dtype]
  lx = [bh.l1(tb, depth=2) for _ in range(hw)]
  ls = [bh.l1(2048, depth=2) for _ in range(hw)] if has_scale else None
  lo = bh.l1(hw * 2048)
  h = bh.core.id
  for t in range(hw):
    bh.dma_read(lx[t], x, tb, ext_off=(x_c0 + h * hw + t) * tb)
    if has_scale:
      assert ls is not None
      bh.dma_read(ls[t], scale, 2048, ext_off=(h * hw + t) * 2048)
  ds = []
  for t in range(hw):
    d = bh.load(lx[t], x_dtype, faces=8)
    if has_scale:
      assert ls is not None
      d = d * bh.load(ls[t], dtypes.bf16, faces=8)
    ds.append(d)
  sq = ds[0] * ds[0]
  for d in ds[1:]:
    sq += d * d
  tot = bh.face_sum(sq) if face else bh.tile_sum(sq)
  if mode == "clip":
    f = bh.minimum(clip * bh.rcp(bh.sqrt(tot + 1e-30) + EPS), 1.0)
  else:
    f = bh.rsqrt(tot * (1.0 / ((16 if face else 32) * hw)) + EPS)
  if post != 1.0:
    f = f * post
  for t in range(hw):
    bh.store(lo, ds[t] * f, dtypes.bf16, off=t * 2048)
  if nblk:
    meta = bh.l1(2048)
    bh.dma_read(meta, table, 2048)
    with bh.loop(0, 32) as r:
      with bh.if_(bh.sld(meta, r * 64 + 4)):
        pos, slot = bh.sld(meta, r * 64), bh.sld(meta, r * 64 + 8)
        base = ((slot * nblk + (pos >> 5) % nblk) * KV + h) * hw * 2048
        with bh.loop(0, hw) as t:
          for fc in (0, 512):
            bh.dma_write(out, lo, 32, l1_off=t * 2048 + bh.tile_row_off(r) + fc,
                         ext_off=base + t * 2048 + bh.tile_row_off(pos & 31) + fc, noc=0)
  else:
    bh.dma_write(out, lo, hw * 2048, ext_off=h * hw * 2048, noc=0)


def decode_tile_rows(prompt: bool, nrows: int) -> int:
  return 32 if prompt else max(SMALL_DECODE_ROWS, 1 << (nrows - 1).bit_length())


def _panel_row_limit(meta):
  # Single-panel model launches pack live rows first. Standalone kernels may use sparse row masks.
  end = bh.sld(meta, 28)
  return end + end.eq(0) * 32


def _tp_column_sum(acc, rows, columns):
  """Gather live FP32 rows per worker column, exchange them over TT-Link, and distribute the peer partials."""
  x, y = bh.core.x, bh.core.y
  last_column = (columns - 1) // MM_ROWS
  height = MM_ROWS - (MM_ROWS - (columns - last_column * MM_ROWS)) * x.eq(last_column)
  root = (x & 1) * height.gt(1)  # alternate leader rows to stripe columns across the two links
  tile, payload = bh.l1(4096), bh.l1(SMALL_DECODE_ROWS * 128)
  column_bytes = MM_ROWS * SMALL_DECODE_ROWS * 128
  gathered, peer = bh.l1(column_bytes, grid=True), bh.l1(column_bytes, grid=True)
  ready, received, broadcast = bh.sflag(grid=True), bh.sflag(grid=True), bh.sflag(grid=True)

  bh.store(tile, acc, dtypes.fp32)
  with bh.loop(0, rows) as r:
    bh.l1_copy(payload, r * 128, tile, r * 64, 64)
    bh.l1_copy(payload, r * 128 + 64, tile, 1024 + r * 64, 64)
  size = rows * 128
  bh.dma_put(gathered, payload, (x, root), size, flag=ready, dst_off=y * size, noc=0)
  with bh.if_(y.eq(root)):
    bh.wait(ready, height, role="brisc")
    bh.dma_put(peer, gathered, (x, root), height * size, flag=received, device=1 - bh.core.device, noc=0)
    bh.wait(received, 1, role="brisc")
    with bh.if_(height.gt(1)):
      bh.dma_mcast(peer, peer, bh.Rect(x, 0, x, height - 1), height * size, broadcast, 1, include_self=False, noc=0)
    bh.sync_set(broadcast, 1, role="brisc")
  bh.wait(broadcast, 1, role="brisc")

  remote = bh.l1(4096)
  with bh.loop(0, rows) as r:
    bh.l1_copy(remote, r * 64, peer, y * size + r * 128, 64)
    bh.l1_copy(remote, 1024 + r * 64, peer, y * size + r * 128 + 64, 64)
  return acc + bh.load(remote, dtypes.fp32, faces=8)


class TpSum:
  """Tensor-parallel (TP=2) all-reduce of FP32 partial tiles between the same worker on both cards.

  Each card holds half of a row-parallel matmul's K dimension, so every output tile is the sum of two FP32 partials.
  The worker stores its partials, puts them into the same worker's `recv` on the peer card (the cross-device dma_put
  goes over the ERISC bridge), waits for the peer's, and returns mine + peer. FP32 addition is commutative, so both
  cards get bit-identical sums and stay in lockstep. `recv` is double-buffered by step parity with cumulative per-slot
  flags: a card only sends step s + 2 into a slot after the peer sent step s + 1, which its packer could only do after
  its unpacker consumed step s from that slot.
  """
  def __init__(self, ntiles: int):
    self.n = ntiles
    self.send = bh.l1(ntiles * 4096)
    self.recv = bh.l1(2 * ntiles * 4096, grid=True)
    self.sf = bh.sflag(2, grid=True)

  def exchange(self, step, nbytes=None):
    """Send this step's stored partials and wait for the peer's. Call after store() of every tile."""
    par = step & 1
    bh.dma_put(self.recv, self.send, (bh.core.x, bh.core.y), self.n * 4096 if nbytes is None else nbytes,
               flag=self.sf, idx=par, dst_off=par * (self.n * 4096), noc=0, device=1 - bh.core.device)
    bh.wait(self.sf, (step >> 1) + 1, idx=par, role="trisc0")

  def store(self, i, acc): bh.store(self.send, acc, dtypes.fp32, off=i * 4096)

  def total(self, step, i):
    """mine + peer for tile i (after exchange)."""
    return (bh.load(self.send, dtypes.fp32, faces=8, off=i * 4096) +
            bh.load(self.recv, dtypes.fp32, faces=8, off=((step & 1) * self.n + i) * 4096))

  def __call__(self, acc, step=0, *, meta=None):
    """Single-tile all-reduce: returns the summed tile as a new Dst value."""
    self.store(0, acc)
    nbytes = None if meta is None else bh.tile_row_off(_panel_row_limit(meta) - 1, dtypes.fp32) + 1024 + 64
    self.exchange(step, nbytes)
    return self.total(step, 0)


def _preload_conv(ltap, lres, taps, residual, col, ct, resid, *, resident_res=False):
  # Stage the epilogue inputs before the matmul and its cross-card reduction.
  with bh.dma_batch():
    with bh.loop(0, 4) as l:
      bh.dma_read(ltap, taps, 2048, l1_off=l * 2048, ext_off=(l * ct + col) * 2048)
  if resident_res: return
  if isinstance(resid, bh.SVal):
    with bh.if_(resid):
      bh.dma_read(lres, residual, 4096, ext_off=col * 4096)
  elif resid:
    bh.dma_read(lres, residual, 4096, ext_off=col * 4096)


def _conv_history(ly, llag, meta, col, ct, prompt, read, write):
  """Gather all causal taps before updating the four-entry history ring."""
  end = _panel_row_limit(meta)
  n_chunk = bh.sld(meta, 16)
  # DRAM reads must land at the same offset modulo 64 as their source.
  rows = bh.l1(32 * 3 * 64)
  with bh.dma_batch():
    with bh.loop(0, end) as row:
      with bh.if_(bh.sld(meta, row * 64 + 4)):
        pos, slot = bh.sld(meta, row * 64), bh.sld(meta, row * 64 + 8)
        with bh.loop(1, 4) as lag:
          with bh.if_(pos.ge(lag) & ((1 - prompt) | row.lt(lag))):
            ext = ((slot * 4 + ((pos - lag) & 3)) * ct + col) * 64
            read(rows, (row * 3 + lag - 1) * 64, ext)
  with bh.loop(0, end) as row:
    with bh.if_(bh.sld(meta, row * 64 + 4)):
      pos = bh.sld(meta, row * 64)
      with bh.loop(1, 4) as lag:
        dst = (lag - 1) * 2048 + bh.tile_row_off(row)
        with bh.if_(prompt & row.ge(lag)) as in_panel:
          copy_row16(llag, dst, ly, bh.tile_row_off(row - lag))
        with bh.else_(in_panel):
          with bh.if_(pos.ge(lag)) as in_history:
            src = (row * 3 + lag - 1) * 64
            bh.l1_copy(llag, dst, rows, src, 32)
            bh.l1_copy(llag, dst + 512, rows, src + 32, 32)
          with bh.else_(in_history):
            zero_row16(llag, dst)

  with bh.dma_batch():
    with bh.loop(0, end) as row:
      with bh.if_(bh.sld(meta, row * 64 + 4) & ((1 - prompt) | (row + 4).ge(n_chunk))):
        pos, slot = bh.sld(meta, row * 64), bh.sld(meta, row * 64 + 8)
        write(bh.tile_row_off(row), ((slot * 4 + (pos & 3)) * ct + col) * 64)


def _conv_epilogue(acc, col, ly, llag, ltap, lres, lo_f32, meta,
                   history, out, *, ct: int, resid, prompt, norm: float, handoff=False):
  """Fused causal 4-tap depthwise conv + history update + optional FP32 residual add on one output tile `acc`."""
  dy = bh.rnd_bf16(acc)
  bh.store(ly, dy, dtypes.bf16)

  def read(rows, dst, ext):
    bh.dma_read(rows, history, 64, l1_off=dst, ext_off=ext)

  def write(src, ext):
    for face in range(2):
      bh.dma_write(history, ly, 32, l1_off=src + face * 512, ext_off=ext + face * 32, noc=0)

  _conv_history(ly, llag, meta, col, ct, prompt, read, write)

  res = dy + dy * bh.load(ltap, dtypes.bf16, faces=8, off=0)
  for l in range(1, 4):
    res += bh.mul_bf16_tiles(llag, ltap, a_off=(l - 1) * 2048, b_off=l * 2048)
  res = res * norm
  if isinstance(resid, bh.SVal):
    assert lres is not None
    with bh.if_(resid):
      res += bh.load(lres, dtypes.fp32, faces=8)
  elif resid:
    assert lres is not None
    res += bh.load(lres, dtypes.fp32, faces=8)
  bh.store(lo_f32, res, dtypes.fp32)
  if handoff:
    ready = bh.sflag(grid=True)
    bh.sync_set(ready, 1, role="trisc2")
    bh.wait(ready, 1, role="brisc")
    bh.dma_put(lo_f32, lo_f32, (col // 9, col % 9), 1024 + SMALL_DECODE_ROWS * 64, dst_off=4096)
  else:
    bh.dma_write(out, lo_f32, 4096, ext_off=col * 4096)


CONV_RESID, CONV_PROMPT = 1, 2
KV_RMS, KV_DYN, KV_PROMPT = 1, 2, 4


def k_mm_conv_res(x0: DRAM[dtypes.bf16], weights: DRAM[dtypes.u8], taps: DRAM[dtypes.bf16],
                  history: DRAM[dtypes.bf16], residual: DRAM[dtypes.fp32], table: DRAM[dtypes.u32],
                  out: DRAM[dtypes.fp32],
                  *, k0: int, n: int, group: int, pitch: int, w_dtype: bh.DType,
                  norm: float, workers: int, ksplit: int = 1, depth: int = 5, fid: int | None = None, tp: int = 1,
                  grouped_tp: bool = False, resident_res: bool = False, flags: bh.U32, x_stride: int = 2048):
  """Fused matmul + 4-tap depthwise conv + history update + optional FP32 residual add (for mm:o + attn_sconv).
  tp=2: row-parallel over two cards (each holds half of K); partials are all-reduced before the epilogue."""
  kt, nt = k0 // 32, n // 32
  kgroups = kt // group
  assert kgroups % ksplit == 0 and (ksplit == 1 or workers >= nt)
  kpg = kgroups // ksplit
  tb, xb = TILE_BYTES[w_dtype], group * x_stride
  gb = group * tb
  resid = flags & CONV_RESID
  prompt = (flags & CONV_PROMPT).ne(0)
  lx = bh.l1(kt * 2048, grid=True)
  lpart = bh.l1((ksplit - 1) * 4096, grid=True) if ksplit > 1 else None
  lo_part = bh.l1(4096) if ksplit > 1 else None
  sf_part = bh.sflag(grid=True) if ksplit > 1 else None
  meta = bh.l1(2048, grid=True)
  ly = bh.l1(2048)
  llag, ltap = bh.l1(3 * 2048), bh.l1(4 * 2048)
  lres = bh.l1(4096)
  assert not resident_res or (grouped_tp and workers >= nt and ksplit == 1)
  lo_f32 = _o_res_l1() if resident_res else bh.l1(4096, depth=2)
  assert tp in (1, 2) and (tp == 1 or ksplit == 1), "TpSum steps must be every unit (ksplit=1)"
  tps = TpSum(1) if tp == 2 and not grouped_tp else None
  total_u = nt * ksplit
  units = (total_u + workers - 1 - bh.core.id) // workers

  with bh.if_(bh.core.id.eq(0)):
    bh.dma_read(meta, table, 2048)
  bh.mcast_all(meta, 2048, workers=workers, rows=MM_ROWS)

  def issue_w(i, lw, l1_off, tid):
    u = bh.core.id + (i // kpg) * workers
    k_seg = u // nt if ksplit > 1 else 0
    col = u % nt if ksplit > 1 else u
    ext = ((k_seg * kpg + (i % kpg)) * pitch + col) * gb
    bh.dma_read(lw, weights, gb, l1_off=l1_off, ext_off=ext, tid=tid)

  wring = bh.prefetch_ring(gb, units * kpg, issue_w, depth=depth)
  xbcast = bh.grid_bcast(lx, kgroups, xb, lambda g, b, o, t: bh.dma_read(b, x0, xb, l1_off=o, ext_off=g * xb, tid=t),
                         workers=workers, rows=MM_ROWS, depth=5)
  with bh.for_units(total_u, workers) as (j, u):
    k_seg = u // nt if ksplit > 1 else 0
    col = u % nt if ksplit > 1 else u
    if ksplit == 1:
      _preload_conv(ltap, lres, taps, residual, col, nt, resid)
    else:
      with bh.if_(k_seg.eq(ksplit - 1)):
        _preload_conv(ltap, lres, taps, residual, col, nt, resid)
    acc = bh.zeros(8)
    with bh.loop(0, kpg) as k:
      kg = k_seg * kpg + k if ksplit > 1 else k
      with wring.step(j * kpg + k) as woff:
        xbcast.wait(kg)
        xoff = kg * xb
        with bh.loop(0, group) as g:
          bh.mvmul_tile(acc, b=(lx, xoff + g * x_stride, dtypes.bf16), a=(wring.buf, woff + g * tb, w_dtype), fid=fid)
    if ksplit == 1:
      if grouped_tp:
        assert tp == 2 and workers >= nt
        acc = _tp_column_sum(acc, bh.sld(meta, 16), nt)
      elif tps is not None: acc = tps(acc, j, meta=meta)
      _conv_epilogue(acc, col, ly, llag, ltap, lres, lo_f32, meta, history, out,
                     ct=nt, resid=resid, prompt=prompt, norm=norm, handoff=resident_res)
    else:
      assert lpart is not None and lo_part is not None and sf_part is not None
      with bh.if_(k_seg.eq(ksplit - 1)) as is_lead:
        bh.wait(sf_part, ksplit - 1, role="trisc0")
        with bh.loop(0, ksplit - 1) as p:
          acc += bh.load(lpart, dtypes.fp32, faces=8, off=p * 4096)
        _conv_epilogue(acc, col, ly, llag, ltap, lres, lo_f32, meta, history, out,
                       ct=nt, resid=resid, prompt=prompt, norm=norm)
      with bh.else_(is_lead):
        bh.store(lo_part, acc, dtypes.fp32)
        lead = ((ksplit - 1) * nt + col) % workers
        bh.dma_put(lpart, lo_part, (lead // MM_ROWS, lead % MM_ROWS), 4096, flag=sf_part,
                   dst_off=k_seg * 4096, noc=0)


def _q_epilogue(acc, col, q_scale, r_scale, q_out, rv_out, qp_out, tau, use_tau, *, nh, workers, lead_base):
  q_t, rv_t0 = nh * HT, 2 * nh * HT
  rv_t1 = rv_t0 + nh // 2
  lq_peer = bh.l1(3 * 2048, grid=True)
  sf_q = bh.sflag(grid=True)
  lqs = bh.l1(HT * 2048)
  lrs = bh.l1(2048)
  lo = bh.l1(2048, depth=2)
  lo_q = bh.l1(HT * 2048)
  lq_tmp = bh.l1(2048)
  ltau = bh.l1(4096)
  with bh.if_(col.lt(q_t)) as is_q:
    t = col & 3
    with bh.if_(t.eq(0)) as is_lead:
      bh.dma_read(lqs, q_scale, HT * 2048, ext_off=col * 2048)
      bh.wait(sf_q, 3, role="trisc0")
      d0 = bh.rnd_bf16(acc) * bh.load(lqs, dtypes.bf16, faces=8, off=0)
      d1 = bh.mul_bf16_tiles(lq_peer, lqs, b_off=2048)
      d2 = bh.mul_bf16_tiles(lq_peer, lqs, a_off=2048, b_off=4096)
      d3 = bh.mul_bf16_tiles(lq_peer, lqs, a_off=4096, b_off=6144)
      sq = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
      f = bh.minimum(Q_CLIP * bh.rcp(bh.sqrt(bh.tile_sum(sq) + 1e-30) + EPS), 1.0) * (1.0 / math.sqrt(HD))
      with bh.if_(use_tau):
        bh.dma_read(ltau, tau, 4096)
        f *= bh.load(ltau, dtypes.fp32, faces=8)
      for ti, di in enumerate((d0, d1, d2, d3)):
        bh.store(lo_q, di * f, dtypes.bf16, off=ti * 2048)
      bh.dma_write(q_out, lo_q, HT * 2048, ext_off=col * 2048)
    with bh.else_(is_lead):
      bh.store(lq_tmp, acc, dtypes.bf16)
      lead = (lead_base + col - t) % workers
      bh.dma_put(lq_peer, lq_tmp, (lead // MM_ROWS, lead % MM_ROWS), 2048, flag=sf_q, dst_off=(t - 1) * 2048, noc=0)
  with bh.else_(is_q):
    with bh.if_(col.ge(rv_t0) & col.lt(rv_t1)) as is_r:
      rh = col - rv_t0
      bh.dma_read(lrs, r_scale, 2048, ext_off=rh * 2048)
      d = bh.rnd_bf16(acc) * bh.load(lrs, dtypes.bf16, faces=8)
      f = bh.minimum(R_CLIP * bh.rcp(bh.sqrt(bh.face_sum(d * d) + 1e-30) + EPS), 1.0)
      with bh.if_(use_tau):
        bh.dma_read(ltau, tau, 4096)
        f *= bh.load(ltau, dtypes.fp32, faces=8)
      bh.store(lo, d * f, dtypes.bf16)
      bh.dma_write(rv_out, lo, 2048, ext_off=rh * 2048)
    with bh.else_(is_r):
      bh.store(lo, acc, dtypes.bf16)
      bh.dma_write(qp_out, lo, 2048, ext_off=col * 2048)


def k_q_headnorm(x0: DRAM[dtypes.bf16], weights: DRAM[dtypes.u8], q_scale: DRAM[dtypes.bf16], r_scale: DRAM[dtypes.bf16],
                 q_out: DRAM[dtypes.bf16], rv_out: DRAM[dtypes.bf16], qp_out: DRAM[dtypes.bf16], tau: DRAM[dtypes.fp32],
                 *, k0: int, n: int, group: int, pitch: int, w_dtype: bh.DType, workers: int,
                 ksplit: int = 2, depth: int = 6, fid: int | None = None, nh: int = H, use_tau: bh.U32, x_stride: int = 2048):
  """Fused K-split mm:q + headnorm(q) + headnorm(rv). ksplit=2 splits K into 4-tile half-groups (410 units / 138 cores = 99% balance).
  Output columns (nh local heads): q [0, nh*HT), gate [nh*HT, 2*nh*HT) -> qp, rv [2*nh*HT, +nh/2), then sink -> qp."""
  kt, nt = k0 // 32, n // 32
  kgroups = kt // group
  q_t, rv_t0 = nh * HT, 2 * nh * HT
  rv_t1 = rv_t0 + nh // 2
  assert ksplit in (1, 2) and workers >= q_t and nt == rv_t1 + 1
  hgroup = group // 2 if ksplit == 2 else group
  assert group % hgroup == 0 and (kt // hgroup) % ksplit == 0
  kpg = (kt // hgroup) // ksplit
  tb, xb = TILE_BYTES[w_dtype], group * x_stride
  hgb, hxb = hgroup * tb, hgroup * x_stride
  max_lead_slots = (nt + workers - 1) // workers
  lx = bh.l1(kt * 2048, grid=True)
  lpart = bh.l1(max_lead_slots * 4096, grid=True) if ksplit == 2 else None
  lo_part = bh.l1(4096) if ksplit == 2 else None
  sf_part = bh.sflag(max_lead_slots, grid=True) if ksplit == 2 else None
  total_u = nt * ksplit
  units = (total_u + workers - 1 - bh.core.id) // workers

  def issue_w(i, lw, l1_off, tid):
    u = bh.core.id + (i // kpg) * workers
    if ksplit == 2:
      k_seg = u // nt
      col = u % nt
      hg = k_seg * kpg + (i % kpg)
      ext = (((hg >> 1) * pitch + col) * group + (hg & 1) * hgroup) * tb
    else:
      ext = ((i % kpg) * pitch + u) * hgb
    bh.dma_read(lw, weights, hgb, l1_off=l1_off, ext_off=ext, tid=tid)

  wring = bh.prefetch_ring(hgb, units * kpg, issue_w, depth=depth)
  xbcast = bh.grid_bcast(lx, kgroups, xb, lambda g, b, o, t: bh.dma_read(b, x0, xb, l1_off=o, ext_off=g * xb, tid=t),
                         workers=workers, rows=MM_ROWS, depth=MM_XDEPTH)

  with bh.for_units(total_u, workers) as (j, u):
    k_seg = u // nt if ksplit == 2 else 0
    col = u % nt if ksplit == 2 else u
    acc = bh.zeros(8)
    with bh.loop(0, kpg) as k:
      hg = k_seg * kpg + k if ksplit == 2 else k
      with wring.step(j * kpg + k) as woff:
        xbcast.wait(hg >> 1 if ksplit == 2 else hg)
        xoff = hg * hxb
        with bh.loop(0, hgroup) as g:
          bh.mvmul_tile(acc, b=(lx, xoff + g * x_stride, dtypes.bf16), a=(wring.buf, woff + g * tb, w_dtype), fid=fid)
    if ksplit == 1:
      _q_epilogue(acc, col, q_scale, r_scale, q_out, rv_out, qp_out, tau, use_tau,
                  nh=nh, workers=workers, lead_base=(ksplit - 1) * nt)
    else:
      assert lpart is not None and lo_part is not None and sf_part is not None
      lead_slot = col // workers
      with bh.if_(k_seg.eq(1)) as is_lead:
        bh.wait(sf_part, 1, idx=lead_slot, role="trisc0")
        acc += bh.load(lpart, dtypes.fp32, faces=8, off=lead_slot * 4096)
        _q_epilogue(acc, col, q_scale, r_scale, q_out, rv_out, qp_out, tau, use_tau,
                  nh=nh, workers=workers, lead_base=(ksplit - 1) * nt)
      with bh.else_(is_lead):
        bh.store(lo_part, acc, dtypes.fp32)
        lead = (nt + col) % workers
        bh.dma_put(lpart, lo_part, (lead // MM_ROWS, lead % MM_ROWS), 4096, flag=sf_part, idx=lead_slot,
                   dst_off=lead_slot * 4096, noc=0)


def _projected_kv_l1():
  # One FP32 tile per KV epilogue worker, live across two adjacent kernel launches.
  return bh.l1(4096, at=bh.fw.L1_SIZE - 4096, grid=True)


def k_qkv_project(xq: DRAM[dtypes.bf16], xk: DRAM[dtypes.bf16], xv: DRAM[dtypes.bf16],
                  wq: DRAM[dtypes.u8], wk: DRAM[dtypes.u8], wv: DRAM[dtypes.u8],
                  q_scale: DRAM[dtypes.bf16], r_scale: DRAM[dtypes.bf16], q_out: DRAM[dtypes.bf16],
                  rv_out: DRAM[dtypes.bf16], qp_out: DRAM[dtypes.bf16], tau: DRAM[dtypes.fp32],
                  *, nh: int, kv_tiles: int, q_pitch: int, kv_pitch: int, group: int,
                  w_dtype: bh.DType, workers: int, shared_x: bool, use_tau: bh.U32, x_stride: int = 2048):
  """One TP2 worker per projection column. Accumulate both K halves independently on the same worker."""
  nq = 2 * nh * HT + nh // 2 + 1
  assert nq + 2 * kv_tiles <= workers and group % 2 == 0 and DT % group == 0
  c = bh.core.id
  is_kv, is_v = c.ge(nq), c.ge(nq + kv_tiles)
  col = c - is_kv * nq - is_v * kv_tiles
  active = c.lt(nq + 2 * kv_tiles)
  kgroups = DT // group
  tb = TILE_BYTES[w_dtype]
  lx = bh.l1(DT * 2048, grid=True)

  def issue_w(i, buf, off, tid):
    common = col * group * tb
    with bh.if_(is_kv) as kv_side:
      ext = i * kv_pitch * group * tb + common
      with bh.if_(is_v) as v_side:
        bh.dma_read(buf, wv, group * tb, l1_off=off, ext_off=ext, tid=tid)
      with bh.else_(v_side):
        bh.dma_read(buf, wk, group * tb, l1_off=off, ext_off=ext, tid=tid)
    with bh.else_(kv_side):
      bh.dma_read(buf, wq, group * tb, l1_off=off, ext_off=i * q_pitch * group * tb + common, tid=tid)

  def read_x(i, buf, off, tid):
    def read(src): bh.dma_read(buf, src, group * x_stride, l1_off=off, ext_off=i * group * x_stride, tid=tid)
    if shared_x:
      read(xq)
    else:
      with bh.if_(is_kv) as kv_side:
        with bh.if_(is_v) as v_side: read(xv)
        with bh.else_(v_side): read(xk)
      with bh.else_(kv_side): read(xq)

  wring = bh.prefetch_ring(group * tb, active * kgroups, issue_w, depth=6)
  xb = bh.grid_bcast(lx, DT // group, group * x_stride, read_x, workers=workers, rows=MM_ROWS,
                     starts=None if shared_x else (0, 70, nq, nq + kv_tiles))
  with bh.if_(active):
    low, high = bh.zeros(8), bh.zeros(8)
    def accumulate(acc, k, woff, start, end):
      with bh.loop(start, end) as g:
        bh.mvmul_tile(acc, b=(lx, (k * group + g) * x_stride, dtypes.bf16),
                      a=(wring.buf, woff + g * tb, w_dtype), fid=FID_BF16)
    middle, tail = divmod(DT // 2, group)
    with bh.loop(0, middle) as k:
      with wring.step(k) as woff:
        xb.wait(k)
        accumulate(low, k, woff, 0, group)
    if tail:
      with wring.step(bh.imm(middle)) as woff:
        xb.wait(middle)
        accumulate(low, middle, woff, 0, tail)
        accumulate(high, middle, woff, tail, group)
    with bh.loop(middle + bool(tail), kgroups) as k:
      with wring.step(k) as woff:
        xb.wait(k)
        accumulate(high, k, woff, 0, group)
    with bh.if_(is_kv) as kv_side:
      tile = bh.l1(4096)
      bh.store(tile, low + high, dtypes.fp32)
      dst = is_v * ((workers // MM_ROWS // 2) * MM_ROWS) + 2 * col
      bh.dma_put(_projected_kv_l1(), tile, (dst // MM_ROWS, dst % MM_ROWS), 4096, noc=0)
    with bh.else_(kv_side):
      _q_epilogue(high + low, col, q_scale, r_scale, q_out, rv_out, qp_out, tau, use_tau,
                  nh=nh, workers=workers, lead_base=0)


def k_kv_fused(xk: DRAM[dtypes.bf16], xv: DRAM[dtypes.bf16], wk: DRAM[dtypes.u8], wv: DRAM[dtypes.u8],
               k_taps: DRAM[dtypes.bf16], v_taps: DRAM[dtypes.bf16],
               k_hist: DRAM[dtypes.bf16], v_hist: DRAM[dtypes.bf16],
               sel: DRAM[dtypes.bf16], table: DRAM[dtypes.u32],
               k_cache: DRAM[dtypes.bf16], v_cache: DRAM[dtypes.bf16],
               *, k0: int, group: int, pitch: int, w_dtype: bh.DType,
               workers: int, depth: int = 6, fid: int | None = None, nkv: int = KV,
               nblk: bh.U32, flags: bh.U32, projected: bool = False, x_stride: int = 2048, parallel_append: bool = False):
  """Fused K+V projection + 4-tap sconv (optional dyn) + headnorm (K: L2-clip, V: RMS) + KV cache append in 1 launch.
  Left columns (x < k_cols) compute K; right columns (x >= k_cols) compute V; ksplit=2 half-groups when both halves >= 66 cores.
  nkv local KV heads: output tiles [0, nkv*HT) plus, with KV_DYN, the dynamic-conv gate tile nkv*HT."""
  nkt = nkv * HT
  kt = k0 // 32
  kgroups = kt // group
  n_cols = (workers + MM_ROWS - 1) // MM_ROWS
  k_cols = (workers // MM_ROWS) // 2
  k_w = k_cols * MM_ROWS
  v_w = workers - k_w
  last_rows = workers % MM_ROWS or MM_ROWS
  ksplit = 2 if min(k_w, v_w) >= 2 * (nkt + 1) else 1
  assert min(k_w, v_w) >= (nkt + 1) * ksplit
  hgroup = group // 2 if ksplit == 2 else group
  assert group % hgroup == 0 and (kt // hgroup) % ksplit == 0
  kpg = (kt // hgroup) // ksplit
  tb, xb = TILE_BYTES[w_dtype], group * x_stride
  hgb, hxb = hgroup * tb, hgroup * x_stride
  dyn = (flags & KV_DYN).ne(0)
  prompt = (flags & KV_PROMPT).ne(0)
  kcol = TAB_RING - dyn * (TAB_RING - TAB_POOL)  # full-attention (dyn) layers address the shared pool
  nt = nkt + dyn

  lx = bh.l1(kt * 2048, grid=True)
  lpart = bh.l1(4096, grid=True) if ksplit == 2 else None
  lo_part = bh.l1(4096) if ksplit == 2 else None
  sf_part = bh.sflag(grid=True) if ksplit == 2 else None
  ldyn = bh.l1(2048, grid=True)
  sf_dyn = bh.sflag(grid=True)
  lcv_peer = bh.l1(3 * 2048, grid=True)
  lcv_tmp = bh.l1(2048)
  sf_hn = bh.sflag(grid=True)
  meta = bh.l1(2048, grid=True)
  ly = bh.l1(2048)
  llag, ltap = bh.l1(3 * 2048), bh.l1(4 * 2048)
  lsel = bh.l1(4 * 2048)
  lf = bh.l1(4096)
  lo_kv = bh.l1(HT * 2048, grid=parallel_append)
  sf_append = bh.sflag(grid=True) if parallel_append else None

  is_v = bh.core.x.ge(k_cols)
  base_id = is_v * k_w
  lid = bh.core.id - base_id
  col = lid // ksplit if ksplit == 2 else lid
  ks = lid % ksplit if ksplit == 2 else 0
  active_u = lid.lt(nt * ksplit)
  units = active_u

  with bh.if_(bh.core.id.eq(0)):
    bh.dma_read(meta, table, 2048)
  bh.mcast_all(meta, 2048, workers=workers, rows=MM_ROWS)

  def issue_w(i, lw, l1_off, tid):
    if ksplit == 2:
      hg = ks * kpg + i
      ext = (((hg >> 1) * pitch + col) * group + (hg & 1) * hgroup) * tb
    else:
      ext = (i * pitch + col) * hgb
    with bh.if_(is_v) as v_side:
      bh.dma_read(lw, wv, hgb, l1_off=l1_off, ext_off=ext, tid=tid)
    with bh.else_(v_side):
      bh.dma_read(lw, wk, hgb, l1_off=l1_off, ext_off=ext, tid=tid)

  def read_x(g, b, o, t):
    with bh.if_(is_v) as v_side:
      bh.dma_read(b, xv, xb, l1_off=o, ext_off=g * xb, tid=t)
    with bh.else_(v_side):
      bh.dma_read(b, xk, xb, l1_off=o, ext_off=g * xb, tid=t)

  if not projected:
    wring = bh.prefetch_ring(hgb, units * kpg, issue_w, depth=depth)
    xbcast = bh.grid_bcast(lx, kgroups, xb, read_x, workers=workers, rows=MM_ROWS, depth=5, split_x=k_cols)
  with bh.if_(active_u & ks.eq(0) if projected else active_u):
    if projected:
      assert ksplit == 2
      acc = bh.load(_projected_kv_l1(), dtypes.fp32, faces=8)
    else:
      acc = bh.zeros(8)
      with bh.loop(0, kpg) as k:
        hg = ks * kpg + k if ksplit == 2 else k
        with wring.step(k) as woff:
          xbcast.wait(hg >> 1 if ksplit == 2 else hg)
          xoff = hg * hxb
          with bh.loop(0, hgroup) as g:
            bh.mvmul_tile(acc, b=(lx, xoff + g * x_stride, dtypes.bf16), a=(wring.buf, woff + g * tb, w_dtype), fid=fid)

    def finish_kv(acc):
      with bh.if_(dyn & col.eq(nkt)):
        bh.store(ldyn, acc, dtypes.bf16)
        bh.sync_set(sf_dyn, 1, role="trisc2")
        bh.wait(sf_dyn, 1, role="brisc")
        with bh.if_(is_v) as v_side:
          if n_cols - 2 >= k_cols:
            bh.dma_mcast(ldyn, ldyn, bh.Rect(k_cols, 0, n_cols - 2, MM_ROWS - 1), 2048, sf_dyn, 2, noc=0, include_self=False)
          bh.dma_mcast(ldyn, ldyn, bh.Rect(n_cols - 1, 0, n_cols - 1, last_rows - 1), 2048, sf_dyn, 2, noc=0, include_self=False)
        with bh.else_(v_side):
          bh.dma_mcast(ldyn, ldyn, bh.Rect(0, 0, k_cols - 1, MM_ROWS - 1), 2048, sf_dyn, 2, noc=0, include_self=False)
        bh.sync_set(sf_dyn, 2, role="brisc")
      with bh.if_(col.lt(nkt)):
        dy = bh.rnd_bf16(acc)
        bh.store(ly, dy, dtypes.bf16)
        with bh.dma_batch():
          with bh.if_(is_v) as v_side:
            with bh.loop(0, 4) as l:
              bh.dma_read(ltap, v_taps, 2048, l1_off=l * 2048, ext_off=(l * nkt + col) * 2048)
          with bh.else_(v_side):
            with bh.loop(0, 4) as l:
              bh.dma_read(ltap, k_taps, 2048, l1_off=l * 2048, ext_off=(l * nkt + col) * 2048)
        with bh.if_(dyn):
          bh.dma_read(lsel, sel, 4 * 2048, ext_off=(col >> 2) * 4 * 2048)
          bh.wait(sf_dyn, 2, role="trisc0")

        def read(rows, dst, ext):
          with bh.if_(is_v) as v_side:
            bh.dma_read(rows, v_hist, 64, l1_off=dst, ext_off=ext)
          with bh.else_(v_side):
            bh.dma_read(rows, k_hist, 64, l1_off=dst, ext_off=ext)

        def write(src, ext):
          with bh.if_(is_v) as v_side:
            for face in range(2):
              bh.dma_write(v_hist, ly, 32, l1_off=src + face * 512, ext_off=ext + face * 32, noc=0)
          with bh.else_(v_side):
            for face in range(2):
              bh.dma_write(k_hist, ly, 32, l1_off=src + face * 512, ext_off=ext + face * 32, noc=0)

        _conv_history(ly, llag, meta, col, nkt, prompt, read, write)
        n_chunk = bh.sld(meta, 16)

        def tap_val(l):
          tv = bh.load(ltap, dtypes.bf16, faces=8, off=l * 2048)
          with bh.if_(dyn):
            bh.mvmul_tile(tv, b=(ldyn, 0, dtypes.bf16), a=(lsel, l * 2048, dtypes.bf16), fid=4)
          return tv

        cv = dy + dy * tap_val(0)
        for l in range(1, 4):
          cv += bh.load(llag, dtypes.bf16, faces=8, off=(l - 1) * 2048) * tap_val(l)
        with bh.if_(dyn) as is_d:
          cv *= (1.0 / 3.0)
        with bh.else_(is_d):
          cv *= (1.0 / math.sqrt(5))
        h, t = col >> 2, col & 3
        def append_rows(first_tile, tile_count):
          with bh.dma_batch(noc=0):
            with bh.loop(0, _panel_row_limit(meta)) as r:
              with bh.if_(bh.sld(meta, r * 64 + 4)):
                pos = bh.sld(meta, r * 64)
                base = ((bh.sld(meta, r * 64 + kcol) + (pos >> 5) % nblk) * nkv + h) * HT * 2048
                with bh.loop(0, tile_count) as ti:
                  for fc in (0, 512):
                    l1o = ti * 2048 + bh.tile_row_off(r) + fc
                    exo = base + (first_tile + ti) * 2048 + bh.tile_row_off(pos & 31) + fc
                    with bh.if_(is_v) as v_side:
                      bh.dma_write(v_cache, lo_kv, 32, l1_off=l1o, ext_off=exo, noc=0)
                    with bh.else_(v_side):
                      bh.dma_write(k_cache, lo_kv, 32, l1_off=l1o, ext_off=exo, noc=0)

        with bh.if_(t.eq(0)) as is_hlead:
          bh.wait(sf_hn, 3, role="trisc0")
          d0 = bh.rnd_bf16(cv)
          d1 = bh.load(lcv_peer, dtypes.bf16, faces=8, off=0)
          d2 = bh.load(lcv_peer, dtypes.bf16, faces=8, off=2048)
          d3 = bh.load(lcv_peer, dtypes.bf16, faces=8, off=4096)
          sq = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
          tot = bh.tile_sum(sq)
          with bh.if_(is_v) as is_rms:
            bh.store(lf, bh.rsqrt(tot * (1.0 / (32 * HT)) + EPS), dtypes.fp32)
          with bh.else_(is_rms):
            bh.store(lf, bh.minimum(Q_CLIP * bh.rcp(bh.sqrt(tot + 1e-30) + EPS), 1.0), dtypes.fp32)
          f = bh.load(lf, dtypes.fp32, faces=8)
          for ti, di in enumerate((d0, d1, d2, d3)):
            bh.store(lo_kv, di * f, dtypes.bf16, off=ti * 2048)
          if parallel_append:
            # Return each normalized tile to its owner so the four workers append concurrently.
            bh.sync_set(sf_append, 1, role="trisc2")
            bh.wait(sf_append, 1, role="brisc")
            for ti in range(1, HT):
              peer = base_id + (col + ti) * ksplit
              bh.dma_put(lo_kv, lo_kv, (peer // MM_ROWS, peer % MM_ROWS), 2048, off=ti * 2048, dst_off=0, flag=sf_append)
          else:
            pos0 = bh.sld(meta, 0)
            with bh.if_(prompt & n_chunk.eq(32) & (pos0 & 31).eq(0)) as bulk:
              base = ((bh.sld(meta, kcol) + (pos0 >> 5) % nblk) * nkv + h) * HT * 2048
              with bh.if_(is_v) as v_side:
                bh.dma_write(v_cache, lo_kv, HT * 2048, ext_off=base, noc=0)
              with bh.else_(v_side):
                bh.dma_write(k_cache, lo_kv, HT * 2048, ext_off=base, noc=0)
            with bh.else_(bulk):
              append_rows(0, HT)
        with bh.else_(is_hlead):
          bh.store(lcv_tmp, cv, dtypes.bf16)
          h_lead = base_id + (h * 4) * ksplit
          bh.dma_put(lcv_peer, lcv_tmp, (h_lead // MM_ROWS, h_lead % MM_ROWS), 2048, flag=sf_hn,
                     dst_off=(t - 1) * 2048, noc=0)
        if parallel_append:
          bh.wait(sf_append, 1, role="brisc")
          append_rows(t, 1)

    if projected or ksplit == 1:
      finish_kv(acc)
    else:
      assert lpart is not None and lo_part is not None and sf_part is not None
      with bh.if_(ks.eq(0)) as is_lead:
        bh.wait(sf_part, 1, role="trisc0")
        acc += bh.load(lpart, dtypes.fp32, faces=8)
        finish_kv(acc)
      with bh.else_(is_lead):
        bh.store(lo_part, acc, dtypes.fp32)
        u0 = base_id + col * ksplit
        bh.dma_put(lpart, lo_part, (u0 // MM_ROWS, u0 % MM_ROWS), 4096, flag=sf_part, dst_off=0, noc=0)
  with bh.if_(dyn):
    bh.wait(sf_dyn, 2, role="brisc")


def k_attention_fused(q: DRAM[dtypes.bf16], rv: DRAM[dtypes.bf16], qp: DRAM[dtypes.bf16], kcache: DRAM[dtypes.bf16],
                      vcache: DRAM[dtypes.bf16], rps: DRAM[dtypes.bf16], table: DRAM[dtypes.u32], out: DRAM[dtypes.bf16],
                      *, sink_tile: int, gate_t0: int, workers: int, nkv: int = KV, nblk: bh.U32, sliding: bh.U32, out_stride: int = 2048):
  """SplitKV online FlashDecoding with 5-deep async (K,V) prefetch, Far/Near loop split (skipping zero rps past 1024),
  Dst-resident m/l (zero L1 spills in the hot loop), binary-tree reduction + fused sigmoid(gate) epilogue."""
  assert nkv & (nkv - 1) == 0
  kvb = HT * 2048
  depth, ahead = 6, 5
  meta, act_rows = bh.l1(2048, grid=True), bh.l1(32 * 4)
  hq_buf, hr_buf, hs_buf = bh.l1(GQA * HT * 1024), bh.l1(GQA * 1024), bh.l1(1024)
  lq, lgate, lr, lsk = bh.l1(kvb), bh.l1(kvb), bh.l1(2048), bh.l1(2048)
  lkv = bh.l1(depth * 2 * kvb, grid=True)
  lb_ring = bh.l1(depth * 2048, grid=True)
  lp, lo = bh.l1(2048, depth=2), bh.l1(kvb)
  lstate = bh.l1(6 * 4096, grid=True)          # [m, l, O0..O3] FP32
  lpeer = bh.l1(5 * 6 * 4096, grid=True)       # 5 race-free binary-tree receive slots (up to S <= 32)
  sf_ml = bh.sflag(grid=True)
  sf_rx = bh.sflag(5, grid=True)
  sf_kv_in, sf_kv_done = bh.sflag(grid=True), bh.sflag(grid=True)
  tid_base = bh.alloc_tids(depth, noc=0)

  with bh.if_(bh.core.id.eq(0)):
    bh.dma_read(meta, table, 2048)
  bh.mcast_all(meta, 2048, workers=workers, rows=MM_ROWS)
  n_act = bh.var(0)
  with bh.loop(0, _panel_row_limit(meta)) as r_i:
    with bh.if_(bh.sld(meta, r_i * 64 + 4)):
      bh.sst(act_rows, n_act * 4, r_i)
      n_act.set(n_act + 1)

  ml_ver = bh.var(0)
  kv_step_base = bh.var(0)
  with bh.if_(n_act.gt(0)):
    n_tasks = n_act * nkv
    raw_s = (bh.imm(workers) // n_tasks) * n_tasks.le(workers) + n_tasks.gt(workers)
    S_max = raw_s - (raw_s - 32) * raw_s.gt(32)
    with bh.for_units(n_tasks * S_max, workers) as (_, u):
      task, sp = u // S_max, u % S_max
      lead_id = task * S_max
      r, g = bh.sld(act_rows, (task >> (nkv.bit_length() - 1)) * 4), task & (nkv - 1)
      pos, kv_base = bh.sld(meta, r * 64), bh.sld(meta, r * 64 + TAB_POOL + sliding * (TAB_RING - TAB_POOL))
      s_pos, b_hi = pos & 31, pos >> 5
      lo_pos = ((pos - (WINDOW - 1)) * pos.ge(WINDOW - 1)) * sliding
      b_lo = lo_pos >> 5
      lo_j = lo_pos & 31
      nb = b_hi - b_lo + 1
      S_tgt = (nb + 3) >> 2
      S_eff = S_max - (S_max - S_tgt) * S_max.gt(S_tgt)

      with bh.if_(sp.lt(S_eff)):
        rh, rw = (r >> 4) * 1024, (r & 15) * 32
        with bh.dma_batch():
          with bh.loop(0, GQA) as i:
            h = g * GQA + i
            with bh.loop(0, HT) as t:
              bh.dma_read(hq_buf, q, 1024, l1_off=(i * HT + t) * 1024, ext_off=(h * HT + t) * 2048 + rh)
            bh.dma_read(hr_buf, rv, 1024, l1_off=i * 1024, ext_off=(h >> 1) * 2048 + rh)
          with bh.if_(sp.eq(0)):
            bh.dma_read(hs_buf, qp, 1024, ext_off=sink_tile * 2048 + rh)
        with bh.loop(0, GQA) as i:
          h = g * GQA + i
          with bh.loop(0, HT) as t:
            copy_row16(lq, t * 2048 + i * 32, hq_buf, (i * HT + t) * 1024 + rw)
          with bh.loop(0, 8) as w:
            bh.sst(lr, i * 32 + w * 4, bh.sld(hr_buf, i * 1024 + (h & 1) * 512 + rw + w * 4))
            bh.sst(lr, 512 + i * 32 + w * 4, 0)

        m_cur, l_cur = bh.zeros(8), bh.zeros(8)
        with bh.if_(sp.eq(0)) as is_lead:
          with bh.loop(0, GQA) as i:
            h = g * GQA + i
            sv = bh.sld16(hs_buf, (h >> 4) * 512 + rw + (h & 15) * 2)
            word = sv | (sv << 16)
            with bh.loop(0, 8) as w:
              bh.sst(lsk, i * 32 + w * 4, word)
              bh.sst(lsk, 512 + i * 32 + w * 4, word)
          bh.load(lsk, dtypes.bf16, faces=8, out=m_cur)
          bh.vimm(1.0, 8, out=l_cur)
        with bh.else_(is_lead):
          bh.vimm(MASK, 8, out=m_cur)
          bh.vimm(0.0, 8, out=l_cur)

        b_start = (sp * nb) // S_eff
        b_end = ((sp + 1) * nb) // S_eff
        nb_u = b_end - b_start
        # Far blocks have mi = b_hi - B >= 33 (zero rel-bias, never b_hi, never sliding): branch-free hot loop!
        far_rel = (b_hi - b_lo - 32) * b_hi.gt(b_lo + 32)
        b_split = b_start + (far_rel - b_start) * far_rel.gt(b_start)
        b_split = b_split - (b_split - b_end) * b_split.gt(b_end)
        nb_far = b_split - b_start

        def issue_kv(bi, s_abs):
          B = b_lo + b_start + bi
          slot = s_abs % depth
          tid = tid_base + slot
          with bh.if_(s_abs.ge(depth)):
            bh.wait(sf_kv_done, s_abs + 1 - depth, role="brisc")
          kv_off = ((kv_base + B % nblk) * (nkv * HT) + g * HT) * 2048
          bh.dma_read(lkv, kcache, kvb, l1_off=slot * 2 * kvb, ext_off=kv_off, tid=tid)
          bh.dma_read(lkv, vcache, kvb, l1_off=slot * 2 * kvb + kvb, ext_off=kv_off, tid=tid)
          mi = b_hi - B
          with bh.if_(mi.le(32)):
            bh.dma_read(lb_ring, rps, 2048, l1_off=slot * 2048, ext_off=(s_pos * 34 + mi) * 2048, tid=tid)

        with bh.loop(0, ahead) as i0:
          with bh.if_(i0.lt(nb_u)):
            issue_kv(i0, kv_step_base + i0)

        O = [bh.zeros(8) for _ in range(HT)]

        def online_step(S, kv_l1, m_cur, l_cur):
          tmp = bh.tile_max(S)
          tmp -= m_cur
          bh.maximum(tmp, 0.0, out=tmp)
          m_cur += tmp
          bh.neg(tmp, out=tmp)
          S -= m_cur
          bh.exp(S, out=S)
          bh.store(lp, S, dtypes.bf16)
          bh.exp(tmp, out=tmp)
          l_cur *= tmp
          bh.tile_sum(S, out=S)
          l_cur += S
          for t in range(HT):
            O[t] *= tmp
            bh.mvmul_tile(O[t], b=(lp, 0, dtypes.bf16) if t == 0 else None,
                          a=(lkv, kv_l1 + kvb + t * 2048, dtypes.bf16), fid=4, keep_b=t + 1 < HT)

        # Hot branch-free far loop (97%+ of blocks at 32k context): no rps, no col_mask, no L1 spills!
        with bh.loop(0, nb_far) as bi:
          s = kv_step_base + bi
          slot = s % depth
          bh.dma_wait(tid_base + slot, noc=0)
          bh.sync_set(sf_kv_in, s + 1, role="brisc")
          with bh.if_((bi + ahead).lt(nb_u)):
            issue_kv(bi + ahead, s + ahead)
          bh.wait(sf_kv_in, s + 1, role="trisc0")
          kv_l1 = slot * 2 * kvb
          S = bh.zeros(8)
          for t in range(HT):
            bh.mvmul_tile(S, b=(lq, t * 2048, dtypes.bf16), a=(lkv, kv_l1 + t * 2048, dtypes.bf16), fid=4, xpose_a=True)
          online_step(S, kv_l1, m_cur, l_cur)
          bh.sync_set(sf_kv_done, s + 1, role="trisc0")

        # Near tail (<= 33 blocks): rel-bias + causal/sliding masks
        with bh.loop(nb_far, nb_u) as bi:
          s = kv_step_base + bi
          slot = s % depth
          B = b_lo + b_start + bi
          bh.dma_wait(tid_base + slot, noc=0)
          bh.sync_set(sf_kv_in, s + 1, role="brisc")
          with bh.if_((bi + ahead).lt(nb_u)):
            issue_kv(bi + ahead, s + ahead)
          bh.wait(sf_kv_in, s + 1, role="trisc0")
          kv_l1 = slot * 2 * kvb
          S = bh.zeros(8)
          for t in range(HT):
            bh.mvmul_tile(S, b=(lq, t * 2048, dtypes.bf16), a=(lkv, kv_l1 + t * 2048, dtypes.bf16), fid=4, xpose_a=True)
          bh.mvmul_tile(S, b=(lr, 0, dtypes.bf16), a=(lb_ring, slot * 2048, dtypes.bf16), fid=4)
          bh.col_mask(S, Cmp.GT, 31 - (31 - s_pos) * B.eq(b_hi), MASK)
          with bh.if_(sliding & (b_start + bi).eq(0) & lo_j.gt(0)):
            bh.col_mask(S, Cmp.LT, lo_j, MASK)
          online_step(S, kv_l1, m_cur, l_cur)
          bh.sync_set(sf_kv_done, s + 1, role="trisc0")

        kv_step_base.set(kv_step_base + nb_u)
        with bh.if_(S_eff.gt(1)):
          bh.store(lstate, m_cur, dtypes.fp32, off=0)
          bh.store(lstate, l_cur, dtypes.fp32, off=4096)
          ml_ver.set(ml_ver + 1)
          bh.sync_set(sf_ml, ml_ver, role="trisc2")

          stride = bh.var(1)
          with bh.loop(0, 5) as st:
            with bh.if_(stride.lt(S_eff)):
              mask = (stride << 1) - 1
              with bh.if_((sp & mask).eq(0) & (sp + stride).lt(S_eff)) as is_rx:
                bh.wait(sf_rx, 1, idx=st, role="trisc0")
                bh.wait(sf_ml, ml_ver, role="trisc0")
                base = st * (6 * 4096)
                m_old = bh.load(lstate, dtypes.fp32, faces=8, off=0)
                m_p = bh.load(lpeer, dtypes.fp32, faces=8, off=base)
                d0 = bh.minimum(m_old - m_p, 0.0)
                m_old -= d0
                bh.store(lstate, m_old, dtypes.fp32, off=0)
                m_p -= m_old
                a0 = bh.exp(d0)
                a1 = bh.exp(m_p)
                l_p = bh.load(lpeer, dtypes.fp32, faces=8, off=base + 4096)
                l_p *= a1
                bh.load(lstate, dtypes.fp32, faces=8, off=4096, out=l_cur)
                l_cur *= a0
                l_cur += l_p
                bh.store(lstate, l_cur, dtypes.fp32, off=4096)
                ml_ver.set(ml_ver + 1)
                bh.sync_set(sf_ml, ml_ver, role="trisc2")
                for t in range(HT):
                  O[t] *= a0
                  op = bh.load(lpeer, dtypes.fp32, faces=8, off=base + (2 + t) * 4096)
                  op *= a1
                  O[t] += op
              with bh.else_(is_rx):
                with bh.if_((sp & mask).eq(stride)):
                  for t in range(HT):
                    bh.store(lstate, O[t], dtypes.fp32, off=(2 + t) * 4096)
                  ml_ver.set(ml_ver + 1)
                  bh.sync_set(sf_ml, ml_ver, role="trisc2")
                  bh.wait(sf_ml, ml_ver, role="brisc")
                  dst_core = lead_id + sp - stride
                  bh.dma_put(lpeer, lstate, (dst_core // MM_ROWS, dst_core % MM_ROWS), 6 * 4096,
                             flag=sf_rx, idx=st, dst_off=st * (6 * 4096), noc=0)
            stride.set(stride << 1)

        with bh.if_(sp.eq(0)):
          with bh.dma_batch():
            with bh.loop(0, GQA) as i:
              h = g * GQA + i
              with bh.loop(0, HT) as t:
                bh.dma_read(hq_buf, qp, 1024, l1_off=(i * HT + t) * 1024, ext_off=(gate_t0 + h * HT + t) * 2048 + rh)
          with bh.loop(0, GQA) as i:
            with bh.loop(0, HT) as t:
              copy_row16(lgate, t * 2048 + i * 32, hq_buf, (i * HT + t) * 1024 + rw)
          rl = bh.rcp(l_cur)
          for t in range(HT):
            bh.store(lo, O[t] * rl * bh.sigmoid(bh.load(lgate, dtypes.bf16, faces=8, off=t * 2048)), dtypes.bf16, off=t * 2048)
          ro = bh.tile_row_off(r)
          with bh.dma_batch(noc=0):
            with bh.loop(0, GQA) as i:
              h = g * GQA + i
              with bh.loop(0, HT) as t:
                for fc in (0, 512):
                  bh.dma_write(out, lo, 32, l1_off=t * 2048 + i * 32 + fc,
                               ext_off=(h * HT + t) * out_stride + ro + fc, noc=0)


def k_attention(q: DRAM[dtypes.bf16], rv: DRAM[dtypes.bf16], qp: DRAM[dtypes.bf16], kcache: DRAM[dtypes.bf16],
                vcache: DRAM[dtypes.bf16], rps: DRAM[dtypes.bf16], table: DRAM[dtypes.u32], out: DRAM[dtypes.bf16],
                *, nblk: int, sliding: bool, sink_tile: int, workers: int):
  """One unit per (active row r, KV head g): Q @ K^T + R @ RPS two-pass attention with double-buffered KV CBs."""
  kvb = HT * 2048
  meta, half = bh.l1(2048), bh.l1(1024)
  lq, lr, lsk = bh.l1(kvb), bh.l1(2048), bh.l1(2048)
  lk, lv, lb = bh.l1(kvb, depth=2), bh.l1(kvb, depth=2), bh.l1(2048, depth=2)
  lp, lo = bh.l1(2048, depth=2), bh.l1(2048, depth=2)

  zero_l1(lq, kvb)
  zero_l1(lr, 2048)
  zero_l1(lsk, 2048)
  bh.dma_read(meta, table, 2048)
  with bh.for_units(32 * KV, workers) as (_, u):
    r, g = u >> 3, u & 7
    with bh.if_(bh.sld(meta, r * 64 + 4)):
      pos, slot = bh.sld(meta, r * 64), bh.sld(meta, r * 64 + 8)
      rh, rw = (r >> 4) * 1024, (r & 15) * 32
      with bh.loop(0, GQA) as i:
        h = g * GQA + i
        with bh.loop(0, HT) as t:
          bh.dma_read(half, q, 1024, ext_off=(h * HT + t) * 2048 + rh)
          copy_row16(lq, t * 2048 + i * 32, half, rw)
        bh.dma_read(half, rv, 1024, ext_off=(h >> 1) * 2048 + rh)
        with bh.loop(0, 8) as w:
          bh.sst(lr, i * 32 + w * 4, bh.sld(half, (h & 1) * 512 + rw + w * 4))
        bh.dma_read(half, qp, 1024, ext_off=sink_tile * 2048 + rh)
        sv = bh.sld16(half, (h >> 4) * 512 + rw + (h & 15) * 2)
        word = sv | (sv << 16)
        with bh.loop(0, 8) as w:
          bh.sst(lsk, i * 32 + w * 4, word)
          bh.sst(lsk, 512 + i * 32 + w * 4, word)

      s, b_hi = pos & 31, pos >> 5
      lo_pos = (pos - (WINDOW - 1)) * pos.ge(WINDOW - 1) if sliding else 0
      b_lo = lo_pos >> 5 if sliding else 0
      lo_j = lo_pos & 31 if sliding else 0
      nb = b_hi - b_lo + 1

      def scores(b, second: bool):
        B = b_lo + b
        mi = b_hi - B
        mc = mi + (33 - mi) * mi.gt(33)
        kv_off = ((slot * nblk + B % nblk) * (KV * HT) + g * HT) * 2048
        bh.dma_read(lk, kcache, kvb, ext_off=kv_off)
        if second:
          bh.dma_read(lv, vcache, kvb, ext_off=kv_off)
        bh.dma_read(lb, rps, 2048, ext_off=(s * 34 + mc) * 2048)
        S = bh.zeros(8)
        for t in range(HT):
          bh.mvmul_tile(S, b=(lq, t * 2048, dtypes.bf16), a=(lk, t * 2048, dtypes.bf16), fid=4, xpose_a=True)
        bh.mvmul_tile(S, b=(lr, 0, dtypes.bf16), a=(lb, 0, dtypes.bf16), fid=4)
        bh.col_mask(S, Cmp.GT, 31 - (31 - s) * B.eq(b_hi), MASK)
        if sliding:
          bh.col_mask(S, Cmp.LT, lo_j * b.eq(0), MASK)
        return S

      m = bh.load(lsk, dtypes.bf16, faces=8)
      l = bh.vimm(1.0, 8)
      with bh.loop(0, nb) as b:
        S = scores(b, False)
        d = bh.minimum(m - bh.tile_max(S), 0.0)
        alpha = bh.exp(d)
        m -= d
        l *= alpha
        l += bh.tile_sum(bh.exp(S - m))
      rl = bh.rcp(l)
      O = [bh.zeros(8) for _ in range(HT)]
      with bh.loop(0, nb) as b:
        S = scores(b, True)
        bh.store(lp, bh.exp(S - m) * rl, dtypes.bf16)
        for t in range(HT):
          bh.mvmul_tile(O[t], b=(lp, 0, dtypes.bf16) if t == 0 else None, a=(lv, t * 2048, dtypes.bf16),
                        fid=4, keep_b=t + 1 < HT)
      for t in range(HT):
        bh.store(lo, O[t], dtypes.bf16)
        bh.dma_write(out, lo, 2048, ext_off=((r * KV + g) * HT + t) * 2048)


def k_attn_out(att: DRAM[dtypes.bf16], qp: DRAM[dtypes.bf16], out: DRAM[dtypes.bf16], table: DRAM[dtypes.u32],
               *, gate_t0: int, workers: int):
  """out[:, ct] = gather(att rows) * sigmoid(gate[:, ct]) for the H*HT = 96 head-dim tiles (gate at qp tile gate_t0+ct)."""
  meta, half, tile = bh.l1(2048), bh.l1(1024), bh.l1(2048)
  lg, lo = bh.l1(2048, depth=2), bh.l1(2048, depth=2)
  bh.dma_read(meta, table, 2048)
  with bh.for_units(H * HT, workers) as (_, ct):
    h, t = ct >> 2, ct & 3
    g = h // GQA
    i = h - g * GQA
    with bh.loop(0, 32) as lr:
      with bh.if_(bh.sld(meta, lr * 64 + 4)) as act:
        bh.dma_read(half, att, 1024, ext_off=((lr * KV + g) * HT + t) * 2048)
        copy_row16(tile, bh.tile_row_off(lr), half, i * 32)
      with bh.else_(act):
        zero_row16(tile, bh.tile_row_off(lr))
    bh.dma_read(lg, qp, 2048, ext_off=(gate_t0 + ct) * 2048)
    y = bh.load(tile, dtypes.bf16, faces=8)
    gt = bh.load(lg, dtypes.bf16, faces=8)
    bh.store(lo, y * bh.sigmoid(gt), dtypes.bf16)
    bh.dma_write(out, lo, 2048, ext_off=ct * 2048)


def k_topk(logits: DRAM[dtypes.fp32], bias: DRAM[dtypes.fp32], table: DRAM[dtypes.u32], sel: DRAM[dtypes.u32]):
  """sel[r] = (8 expert ids, 8 sigmoid scores as fp32 bits) of row r: top-8 of sigmoid(logits) + bias (64 B per row)."""
  et = EXPERTS // 32
  meta = bh.l1(2048)
  ll, lbias, ls, lsb = (bh.l1(et * 4096) for _ in range(4))
  orow = bh.l1(64)
  bh.dma_read(meta, table, 2048)
  bh.dma_read(ll, logits, et * 4096)
  bh.dma_read(lbias, bias, et * 4096)
  for t in range(et):
    sg = bh.sigmoid(bh.load(ll, dtypes.fp32, faces=8, off=t * 4096))
    bh.store(ls, sg, dtypes.fp32, off=t * 4096)
    bh.store(lsb, sg + bh.load(lbias, dtypes.fp32, faces=8, off=t * 4096), dtypes.fp32, off=t * 4096)
  r = bh.core.id
  with bh.if_(bh.sld(meta, r * 64 + 4)):
    _router_top8(r, ls, lsb, orow)
    bh.dma_write(sel, orow, 64, ext_off=r * 64, noc=0)


def k_moe_plan(sel: DRAM[dtypes.u32], table: DRAM[dtypes.u32], wn: DRAM[dtypes.bf16], plan: DRAM[dtypes.u32]):
  """plan = [n_used, used expert ids...]; wn: [32 rows x 128 experts] BF16 tiles of normalized route weights."""
  et = EXPERTS // 32
  meta, lsel, wf, ones = bh.l1(2048), bh.l1(2048), bh.l1(et * 2048), bh.l1(2048)
  used, lst, lo = bh.l1(EXPERTS * 4), bh.l1(PLAN_BYTES), bh.l1(2048, depth=2)
  bh.dma_read(meta, table, 2048)
  bh.dma_read(lsel, sel, 2048)
  zero_l1(wf, et * 2048)
  zero_l1(used, EXPERTS * 4)
  with bh.loop(0, 512) as w:
    bh.sst(ones, w * 4, 0x3F803F80)
  with bh.loop(0, 32) as r:
    with bh.if_(bh.sld(meta, r * 64 + 4)):
      with bh.loop(0, TOP_K) as kk:
        e = bh.sld(lsel, r * 64 + kk * 4)
        sb = bh.sld(lsel, r * 64 + 32 + kk * 4)
        bf = (sb + 0x7FFF + ((sb >> 16) & 1)) >> 16
        bh.sst16(wf, bh.tile_elem_off(r, e, dtypes.bf16), bf)
        bh.sst(used, e * 4, 1)
  cnt = bh.var(0)
  with bh.loop(0, EXPERTS) as e:
    with bh.if_(bh.sld(used, e * 4)):
      bh.sst(lst, 4 + cnt * 4, e)
      cnt.set(cnt + 1)
  bh.sst(lst, 0, cnt)
  bh.dma_write(plan, lst, PLAN_BYTES, noc=0)
  rs = bh.zeros(8)
  for t in range(et):
    bh.mvmul_tile(rs, b=(wf, t * 2048, dtypes.bf16), a=(ones, 0, dtypes.bf16), fid=4)
  f = bh.rcp(rs + 1e-20) * ROUTE_SCALE
  for t in range(et):
    bh.store(lo, bh.load(wf, dtypes.bf16, faces=8, off=t * 2048) * f, dtypes.bf16)
    bh.dma_write(wn, lo, 2048, ext_off=t * 2048)


def _moe_act_l1(inter_t, group):
  # W13 and W2 are adjacent graph launches. In a <=4-row panel at most 4*TOP_K experts
  # are live. Segment 0 gets floor(2*n/3) groups, segment 1 gets the remainder.
  groups = SMALL_DECODE_ROWS * TOP_K * (inter_t // group)
  # The SrcB unpacker reads the top two 16x16 faces. Its unused suffix may overlap
  # the following tile, with a guard after the final tile.
  size = max(groups * 2 // 3, groups - groups * 2 // 3) * group * SMALL_BF16_STRIDE + (1024 - SMALL_BF16_STRIDE)
  residual_bytes = 8192 if inter_t < INTER_T else 0
  return bh.l1(size, at=ROUTE_L1 - residual_bytes - size, grid=True)


def k_moe_w13(x: DRAM[dtypes.bf16], w13: DRAM[dtypes.u8], plan: DRAM[dtypes.u32], wn: DRAM[dtypes.bf16],
              sel: DRAM[dtypes.bf16], act: DRAM[dtypes.bf16],
              *, e_stride: int, pitch: int, group: int, w_dtype: bh.DType, workers: int, depth: int = 5,
              inter_t: int = INTER_T, resident_group: int = 0, resident_route: bool = False, x_stride: int = 2048, act_stride: int = 2048):
  """act[e, :, c] = swiglu(x @ W13_e[:, c], x @ W13_e[:, inter_t + c]) * wn[:, e] for used experts e, c < inter_t
  (36, or 18 per card under TP=2: W13_e columns are [gate inter_t | up inter_t]).
  Splits gate/up into 2*n_used*36 single-tile units (576 for bs=1) with Core-0 mcast of plan/wn, 2-leader grid_bcast
  for x, and SFPU col_bcast(lwn) (zero sel DRAM reads)."""
  tb, kgroups = TILE_BYTES[w_dtype], DT // group
  gb, xb = group * tb, group * x_stride
  lplan = _moe_route_l1() if resident_route else bh.l1(PLAN_BYTES, grid=True)
  lwn = lplan if resident_route else bh.l1(4 * 2048, grid=True)
  lx = _moe_input_l1(x_stride) if resident_route else bh.l1(DT * 2048, grid=True)
  resident = _moe_act_l1(inter_t, resident_group) if resident_group else None
  if resident_group and inter_t < INTER_T: _o_res_l1()  # reserve the O residual until W2
  max_slots = (EXPERTS * inter_t + workers - 1) // workers
  lpart = bh.l1(max_slots * 2048, grid=True)
  lo_part = bh.l1(2048)
  sf_part = bh.sflag(max_slots, grid=True)
  lo = bh.l1(2048, depth=2)
  if resident_route:
    bh.mcast_all(lplan, ROUTE_BYTES, workers=workers, rows=MM_ROWS)
  else:
    with bh.if_(bh.core.id.eq(0)):
      with bh.dma_batch():
        bh.dma_read(lplan, plan, PLAN_BYTES)
        bh.dma_read(lwn, wn, 4 * 2048)
    bh.mcast_all(lplan, PLAN_BYTES, workers=workers, rows=MM_ROWS)
    bh.mcast_all(lwn, 4 * 2048, workers=workers, rows=MM_ROWS, wait_roles=("brisc", "trisc0"))
  n_out = bh.sld(lplan, 0) * inter_t
  total_u = n_out * 2
  units = (total_u + workers - 1 - bh.core.id) // workers

  def issue_w(i, lw, base, tid):
    u = bh.core.id + (i // kgroups) * workers
    is_g, oc = u // n_out, u % n_out
    col = oc % inter_t + (1 - is_g) * inter_t
    ext = bh.sld(lplan, 4 + (oc // inter_t) * 4) * e_stride + ((i % kgroups) * pitch + col) * gb
    bh.dma_read(lw, w13, gb, l1_off=base, ext_off=ext, tid=tid)

  wring = bh.prefetch_ring(gb, units * kgroups, issue_w, depth=depth)
  def read_x(g, b, o, t): bh.dma_read(b, x, xb, l1_off=o, ext_off=g * xb, tid=t)
  xbcast = bh.grid_bcast(lx, kgroups, xb, None if resident_route else read_x,
                         workers=workers, rows=MM_ROWS, depth=5, split_x=MOE_INPUT_SPLIT_X)
  with bh.for_units(total_u, workers) as (j, u):
    is_g, oc = u // n_out, u % n_out
    e, c = bh.sld(lplan, 4 + (oc // inter_t) * 4), oc % inter_t
    acc = bh.zeros(8)
    with bh.loop(0, kgroups) as kg:
      with wring.step(j * kgroups + kg) as base:
        xbcast.wait(kg)
        with bh.loop(0, group) as gi:
          bh.mvmul_tile(acc, b=(lx, (kg * group + gi) * x_stride, dtypes.bf16), a=(wring.buf, base + gi * tb, w_dtype))
    slot = oc // workers
    with bh.if_(is_g.eq(1)) as is_lead:
      bh.wait(sf_part, 1, idx=slot, role="trisc0")
      hu = bh.load(lpart, dtypes.bf16, faces=8, off=slot * 2048)
      wb = bh.col_bcast(bh.load(lwn, dtypes.bf16, faces=8, off=(PLAN_BYTES if resident_route else 0) + (e >> 5) * 2048), e & 31)
      hg = bh.tanh(acc * (1.0 / GC)) * GC * bh.sigmoid(acc)
      bh.store(lo, hg * hu * wb, dtypes.bf16)
      if resident is None:
        bh.dma_write(act, lo, act_stride, ext_off=(e * inter_t + c) * act_stride)
      else:
        mid = ((2 * (n_out // resident_group)) // 3) * resident_group
        seg = oc.ge(mid)
        # The last word of row 3 in the second BF16 face ends at byte 640.
        bh.dma_put(resident, lo, (seg * W2_SPLIT_X, 0), SMALL_BF16_STRIDE, dst_off=(oc - seg * mid) * SMALL_BF16_STRIDE, noc=0)
    with bh.else_(is_lead):
      bh.store(lo_part, bh.tanh(acc * (1.0 / UC)) * UC, dtypes.bf16)
      lead = (n_out + oc) % workers
      bh.dma_put(lpart, lo_part, (lead // MM_ROWS, lead % MM_ROWS), 2048, flag=sf_part, idx=slot,
                 dst_off=slot * 2048, noc=0)


def k_moe_w2(act: DRAM[dtypes.bf16], w2: DRAM[dtypes.u8], plan: DRAM[dtypes.u32], out: DRAM[dtypes.bf16],
             *, e_stride: int, pitch: int, group: int, w_dtype: bh.DType, workers: int, ksplit: int = 1,
             depth: int = 4, adepth: int = 8, aread: int = 4):
  """out[:, c] = sum_{used e} act[e] @ W2_e[:, c] split across `ksplit` segments of the expert*kgroup stream
  using all `workers` (138) cores, reducing partials in L1 via dma_put."""
  tb, kgroups = TILE_BYTES[w_dtype], INTER_T // group
  gb, ab = group * tb, group * 2048
  lplan, lo = bh.l1(PLAN_BYTES), bh.l1(2048, depth=2)
  bh.dma_read(lplan, plan, PLAN_BYTES)
  total = bh.sld(lplan, 0) * kgroups
  if ksplit == 1:
    col = bh.core.id % DT
    def issue_w(i, lw, off, tid):
      ext = bh.sld(lplan, 4 + (i // kgroups) * 4) * e_stride + ((i % kgroups) * pitch + col) * gb
      bh.dma_read(lw, w2, gb, l1_off=off, ext_off=ext, tid=tid)
    def issue_a(t, la, off, tid):
      e = bh.sld(lplan, 4 + (t // kgroups) * 4)
      bh.dma_read(la, act, ab, l1_off=off, ext_off=(e * INTER_T + (t % kgroups) * group) * 2048, tid=tid)
    wring = bh.prefetch_ring(gb, total, issue_w, depth=depth)
    aring = bh.mcast_ring(ab, total, issue_a, rows=MM_ROWS, depth=adepth, ahead=aread, workers=workers)
    acc = bh.zeros(8)
    with bh.loop(0, total) as s:
      with aring.step(s) as aoff, wring.step(s) as woff:
        with bh.loop(0, group) as gi:
          bh.mvmul_tile(acc, b=(aring.buf, aoff + gi * 2048, dtypes.bf16), a=(wring.buf, woff + gi * tb, w_dtype))
    bh.store(lo, acc, dtypes.bf16)
    with bh.if_(bh.core.id.lt(DT)):
      bh.dma_write(out, lo, 2048, ext_off=col * 2048)
    return

  # Split 14 columns into ksplit=3 column groups: cols 0..4 (50c, seg 0), cols 5..9 (50c, seg 1), cols 10..13 (38c, seg 2).
  # Every column in group `seg` broadcasts only its own segment [s_lo, s_hi) of `act` via mcast_ring, and each core in the
  # group handles 1 or 2 output columns (max 2 * 1/3 = 66.7% work across all 138 workers!).
  assert ksplit == 3 and workers >= 118
  g0_cols, g1_cols = (5, 5) if workers >= 130 else (4, 4)
  g0_w, g1_w = g0_cols * MM_ROWS, g1_cols * MM_ROWS
  g2_w = workers - g0_w - g1_w
  x = bh.core.x
  seg = x.ge(g0_cols) + x.ge(g0_cols + g1_cols)
  lid = bh.core.id - seg.eq(1) * g0_w - seg.eq(2) * (g0_w + g1_w)
  gw = g0_w + seg.eq(2) * (g2_w - g0_w)
  s_lo = (seg * total) // 3
  s_hi = ((seg + 1) * total) // 3
  seg_n = s_hi - s_lo
  max_j = (DT + g2_w - 1) // g2_w
  units = (DT + gw - 1 - lid) // gw

  lpart = bh.l1(max_j * 2 * 4096, grid=True)
  lo_f32 = bh.l1(4096)
  sf_part = bh.sflag(max_j, grid=True)

  def issue_a(t, la, off, tid):
    s = s_lo + t
    e = bh.sld(lplan, 4 + (s // kgroups) * 4)
    bh.dma_read(la, act, ab, l1_off=off, ext_off=(e * INTER_T + (s % kgroups) * group) * 2048, tid=tid)

  def issue_w(i, lw, off, tid):
    j_i, t_i = i // seg_n, i % seg_n
    c_i = lid + j_i * gw
    s = s_lo + t_i
    ext = bh.sld(lplan, 4 + (s // kgroups) * 4) * e_stride + ((s % kgroups) * pitch + c_i) * gb
    bh.dma_read(lw, w2, gb, l1_off=off, ext_off=ext, tid=tid)

  # Each core in a column can have 1 or 2 output columns (units = 1 or 2). To keep mcast_ring lockstep across all rows of
  # a column, run `max_j` passes of `seg_n` steps over aring? Even simpler: keep `units` tile accumulators in Dst at once!
  # Since max_j == 2, every core computes BOTH its <=2 output columns in ONE single pass over aring (2x act reuse in L1!!)!
  assert max_j == 2
  has_2 = (lid + gw).lt(DT)
  n_out = 1 + has_2
  wring = bh.prefetch_ring(gb, seg_n * n_out, lambda i, lw, off, tid: (
      bh.dma_read(lw, w2, gb, l1_off=off, ext_off=bh.sld(lplan, 4 + ((s_lo + i // n_out) // kgroups) * 4) * e_stride +
                  (((s_lo + i // n_out) % kgroups) * pitch + (lid + (i % n_out) * gw)) * gb, tid=tid)
  ), depth=depth)
  aring = bh.mcast_ring(ab, seg_n, issue_a, rows=MM_ROWS, depth=adepth, ahead=aread, workers=workers)
  acc0, acc1 = bh.zeros(8), bh.zeros(8)
  with bh.loop(0, seg_n) as t:
    with aring.step(t) as aoff:
      with wring.step(t * n_out) as woff0:
        with bh.loop(0, group) as gi:
          bh.mvmul_tile(acc0, b=(aring.buf, aoff + gi * 2048, dtypes.bf16), a=(wring.buf, woff0 + gi * tb, w_dtype))
      with bh.if_(has_2):
        with wring.step(t * n_out + 1) as woff1:
          with bh.loop(0, group) as gi:
            bh.mvmul_tile(acc1, b=(aring.buf, aoff + gi * 2048, dtypes.bf16), a=(wring.buf, woff1 + gi * tb, w_dtype))

  def finish_col(acc, j_idx, col):
    with bh.if_(seg.eq(0)) as is_lead:
      bh.wait(sf_part, 2, idx=j_idx, role="trisc0")
      acc += bh.load(lpart, dtypes.fp32, faces=8, off=(j_idx * 2) * 4096)
      acc += bh.load(lpart, dtypes.fp32, faces=8, off=(j_idx * 2 + 1) * 4096)
      bh.store(lo, acc, dtypes.bf16)
      bh.dma_write(out, lo, 2048, ext_off=col * 2048)
    with bh.else_(is_lead):
      bh.store(lo_f32, acc, dtypes.fp32)
      lead = col % g0_w
      lead_j = col // g0_w
      bh.dma_put(lpart, lo_f32, (lead // MM_ROWS, lead % MM_ROWS), 4096, flag=sf_part, idx=lead_j,
                 dst_off=(lead_j * 2 + (seg - 1)) * 4096, noc=0)

  finish_col(acc0, 0, lid)
  with bh.if_(has_2):
    finish_col(acc1, 1, lid + gw)


def k_moe_w2_conv_res(act: DRAM[dtypes.bf16], w2: DRAM[dtypes.u8], plan: DRAM[dtypes.u32],
                      taps: DRAM[dtypes.bf16], history: DRAM[dtypes.bf16], residual: DRAM[dtypes.fp32],
                      table: DRAM[dtypes.u32], out: DRAM[dtypes.fp32],
                      *, e_stride: int, pitch: int, group: int, w_dtype: bh.DType, workers: int,
                      norm: float, depth: int = 7, inter_t: int = INTER_T,
                      tp: int = 1, resident_act: bool = False, resident_route: bool = False, grouped_tp: bool = False,
                      resident_res: bool = False, act_stride: int = 2048, prompt: bh.U32):
  """Fused 138-core proportional ksplit=2 MoE W2 + mlp_sconv + FP32 residual add with 2-leader 2D act ring (7x less act DRAM).
  tp=2: each card holds inter_t of every expert's K rows; output partials are all-reduced before the epilogue."""
  assert inter_t % group == 0 and tp in (1, 2)
  tb, kgroups = TILE_BYTES[w_dtype], inter_t // group
  if resident_act: act_stride = SMALL_BF16_STRIDE
  gb, ab = group * tb, group * act_stride
  lplan = _moe_route_l1() if resident_route else bh.l1(PLAN_BYTES, grid=True)
  meta = bh.l1(2048, grid=True)
  with bh.if_(bh.core.id.eq(0)):
    with bh.dma_batch():
      if not resident_route: bh.dma_read(lplan, plan, PLAN_BYTES)
      bh.dma_read(meta, table, 2048)
  if not resident_route: bh.mcast_all(lplan, PLAN_BYTES, workers=workers, rows=MM_ROWS)
  bh.mcast_all(meta, 2048, workers=workers, rows=MM_ROWS)
  total = bh.sld(lplan, 0) * kgroups

  assert workers >= 118
  g0_cols = W2_SPLIT_X
  g0_w = g0_cols * MM_ROWS
  g1_w = workers - g0_w
  n_cols = (workers + MM_ROWS - 1) // MM_ROWS
  last_rows = workers % MM_ROWS or MM_ROWS
  assert (DT + g1_w - 1) // g1_w <= 2
  seg = bh.core.x.ge(g0_cols)
  lid = bh.core.id - seg * g0_w
  seg_w = g0_w + seg * (g1_w - g0_w)
  # Resident tiles use the W13 handoff boundary. Streamed tiles circulate one expert per slot.
  steps = 1 if resident_act else kgroups
  s_mid = ((2 * (total // steps)) // 3) * steps
  s_lo = seg * s_mid
  s_hi = s_mid + seg * (total - s_mid)
  seg_n = s_hi - s_lo
  has_0 = lid.lt(DT)
  has_2 = seg & (lid + g1_w).lt(DT)
  n_out = has_0 + has_2

  lpart = bh.l1(4096, grid=True)
  lo_part = bh.l1(4096)
  sf_part = bh.sflag(grid=True)
  tps = TpSum(1) if tp == 2 and not grouped_tp else None
  ly = bh.l1(2048)
  llag, ltap = bh.l1(3 * 2048), bh.l1(4 * 2048)
  lres = _o_res_l1() if resident_res else bh.l1(4096)
  lo_f32 = bh.l1(4096, depth=2)

  with bh.if_(seg.eq(0) & has_0):
    _preload_conv(ltap, lres, taps, residual, lid, DT, True, resident_res=resident_res)

  slot_bytes = steps * ab
  abuf = _moe_act_l1(inter_t, group) if resident_act else bh.l1(2 * slot_bytes + max(0, 1024 - act_stride), grid=True)
  sf_a = bh.sflag(grid=True)
  is_seg_lead = bh.core.id.eq(0) | bh.core.id.eq(g0_w)
  slots = seg_n // steps
  if not resident_act:
    sf_done, sf_cred = bh.sflag(grid=True), bh.sflag(2, grid=True)
    tid = bh.alloc_tids(2, noc=0)

    def read_expert(i):
      e = bh.sld(lplan, 4 + (s_lo // kgroups + i) * 4)
      bh.dma_read(abuf, act, slot_bytes, l1_off=(i % 2) * slot_bytes, ext_off=e * slot_bytes, tid=tid + i % 2)

    with bh.if_(is_seg_lead):
      with bh.loop(0, 2) as i:
        with bh.if_(i.lt(slots)): read_expert(i)

  def issue_w(i, lw, off, tid):
    s = s_lo + i // n_out
    col = lid + (i % n_out) * g1_w
    ext = bh.sld(lplan, 4 + (s // kgroups) * 4) * e_stride + ((s % kgroups) * pitch + col) * gb
    bh.dma_read(lw, w2, gb, l1_off=off, ext_off=ext, tid=tid)

  wring = bh.prefetch_ring(gb, seg_n * n_out, issue_w, depth=depth)
  acc0, acc1 = bh.zeros(8), bh.zeros(8)
  burst = bh.fw.NOC_MAX_BURST
  packets = (slot_bytes + burst - 1) // burst
  with bh.loop(0, slots) as i:
    base = i * slot_bytes if resident_act else (i % 2) * slot_bytes
    with bh.if_(is_seg_lead):
      if not resident_act:
        bh.dma_wait(tid + i % 2)
      for packet in range(packets):
        off = base + packet * burst
        size = min(burst, slot_bytes - packet * burst)
        epoch = i * packets + packet + 1
        with bh.if_(seg.eq(0)) as first_segment:
          bh.dma_mcast(abuf, abuf, bh.Rect(0, 0, g0_cols - 1, MM_ROWS - 1), size, sf_a, epoch, off=off, include_self=False)
        with bh.else_(first_segment):
          if n_cols - 2 >= g0_cols:
            bh.dma_mcast(abuf, abuf, bh.Rect(g0_cols, 0, n_cols - 2, MM_ROWS - 1), size, sf_a, epoch, off=off, include_self=False)
          bh.dma_mcast(abuf, abuf, bh.Rect(n_cols - 1, 0, n_cols - 1, last_rows - 1), size, sf_a, epoch, off=off, include_self=False)
      bh.sync_set(sf_a, (i + 1) * packets, role="brisc")
    bh.wait(sf_a, (i + 1) * packets, role="trisc0")
    with bh.loop(0, steps) as g:
      t = i * steps + g
      with bh.if_(has_0):
        with wring.step(t * n_out) as woff:
          with bh.loop(0, group) as gi:
            bh.mvmul_tile(acc0, b=(abuf, base + g * ab + gi * act_stride, dtypes.bf16), a=(wring.buf, woff + gi * tb, w_dtype))
      with bh.if_(has_2):
        with wring.step(t * n_out + 1) as woff:
          with bh.loop(0, group) as gi:
            bh.mvmul_tile(acc1, b=(abuf, base + g * ab + gi * act_stride, dtypes.bf16), a=(wring.buf, woff + gi * tb, w_dtype))
    if not resident_act:
      bh.sync_set(sf_done, i + 1, role="trisc0")
      with bh.if_(is_seg_lead) as leader:
        # Refill the slot freed by the previous iteration while this expert computes.
        with bh.if_(i.gt(0) & (i + 1).lt(slots)):
          bh.wait(sf_cred, ((i + 1) // 2) * (seg_w - 1), idx=(i + 1) % 2, role="brisc")
          bh.wait(sf_done, i, role="brisc")
          read_expert(i + 1)
      with bh.else_(leader):
        # Only reused slots need a credit. The graph boundary drains the last multicast.
        with bh.if_((i + 2).lt(slots)):
          bh.wait(sf_done, i + 1, role="ncrisc")
          bh.sync_add(sf_cred, 1, idx=i % 2, remote=(seg * g0_cols, 0), noc=1)
  bh.wait(sf_a, slots * packets, role="brisc")

  with bh.if_(seg.eq(0)) as is_lead:
    with bh.if_(has_0):
      bh.wait(sf_part, 1, role="trisc0")
      acc0 += bh.load(lpart, dtypes.fp32, faces=8)
      if grouped_tp: acc0 = _tp_column_sum(acc0, bh.sld(meta, 16), DT)
      elif tps is not None: acc0 = tps(acc0, meta=meta)
      _conv_epilogue(acc0, lid, ly, llag, ltap, lres, lo_f32, meta, history, out,
                     ct=DT, resid=True, prompt=prompt, norm=norm)
  with bh.else_(is_lead):
    bh.store(lo_part, acc0, dtypes.fp32)
    bh.dma_put(lpart, lo_part, (lid // MM_ROWS, lid % MM_ROWS), 4096, flag=sf_part, noc=0)
    with bh.if_(has_2):
      col1 = lid + g1_w
      bh.store(lo_part, acc1, dtypes.fp32)
      bh.dma_put(lpart, lo_part, (col1 // MM_ROWS, col1 % MM_ROWS), 4096, flag=sf_part, noc=0)


def k_copy(src: DRAM[dtypes.fp32], dst: DRAM[dtypes.fp32], *, ntiles: int, workers: int):
  buf = bh.l1(4096)
  with bh.for_units(ntiles, workers) as (_, t):
    bh.dma_read(buf, src, 4096, ext_off=t * 4096)
    bh.dma_write(dst, buf, 4096, ext_off=t * 4096, noc=0)


# ---- Host-side constant tiles ----

def selector_tiles() -> np.ndarray:
  """[32, 1024] BF16 tiles S_j (row j all ones): x @ S_j broadcasts column j of x across a tile."""
  s = np.zeros((32, 32, 32), np.float32)
  s[np.arange(32), np.arange(32), :] = 1.0
  return np.stack([f32_to_bf16(tilize_panels(s[j])[0, 0]) for j in range(32)])


def rel_shift_tiles(rp: np.ndarray) -> np.ndarray:
  """rel_logits_proj [16, 1024] -> [32 s, 34 m, 1024] BF16 tiles: tile[d, j] = rp[d, 32m + s - j] (0 outside the extent)."""
  s = np.arange(32)[:, None, None]
  m = np.arange(34)[None, :, None]
  j = np.arange(32)[None, None, :]
  dist = 32 * m + s - j
  valid = (dist >= 0) & (dist < REL_EXTENT)
  vals = np.where(valid[None], np.asarray(rp, np.float32)[:, np.clip(dist, 0, REL_EXTENT - 1)], 0.0)  # [16, 32, 34, 32]
  t = np.zeros((32, 34, 32, 32), np.float32)
  t[:, :, :D_REL, :] = vals.transpose(1, 2, 0, 3)
  return f32_to_bf16(t.reshape(32, 34, 2, 16, 2, 16).transpose(0, 1, 2, 4, 3, 5).reshape(32, 34, 1024))


# ---- Host driver ----

WEIGHTS = Path(__file__).resolve().parents[2] / "weights/inkling-2-mini"
FID_BF16 = 4   # BF16 x BF16 projections at full fidelity (HiFi2 loses ~0.5% per dot product)


def safe_open(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
  """(memory-mapped data section, header) of a safetensors file."""
  raw = np.memmap(path, np.uint8, mode="r")
  n = int(raw[:8].view(np.uint64)[0])
  hdr = json.loads(bytes(raw[8:8 + n]))
  hdr.pop("__metadata__", None)
  return raw[8 + n:], hdr


def st_raw(data: np.ndarray, hdr: dict[str, Any], name: str) -> np.ndarray:
  a, b = hdr[name]["data_offsets"]
  return data[a:b]


def st_f32(data: np.ndarray, hdr: dict[str, Any], name: str) -> np.ndarray:
  info, raw = hdr[name], st_raw(data, hdr, name)
  if info["dtype"] == "BF16": return bf16_to_f32(raw.view(np.uint16)).reshape(info["shape"])
  if info["dtype"] == "F32": return np.array(raw.view(np.float32)).reshape(info["shape"])
  raise TypeError(f"{name}: {info['dtype']}")


class Inkling:
  """Inkling 2 Mini on one Blackhole: batched decode over up to 32 rows (one per slot) and M >= 256 multi-panel prefill.
  tp=(rank, 2) loads this card's tensor-parallel shard; run both ranks in lockstep with inkling_tp.InklingTP."""

  def __init__(self, dev: bh.Device, root: Path = WEIGHTS, *, slots: int = 4, max_ctx: int = 4096,
               prefill_chunk: int = 256, experts: str = "bfp8", verbose: bool = True, pool_tokens: int | None = None,
               reserve_bytes: int = 256 << 20, tp: tuple[int, int] = (0, 1)):
    """slots: sequences resident at once (each owns a sliding-window ring and conv histories). Full-attention KV lives
    in one pool of 32-token blocks shared by every slot; a slot's sequence uses blocks [kv_base[slot], +ceil(n/32)).
    pool_tokens: pool size; default slots * max_ctx (slot s at s * max_ctx, the classic layout), or 0 for all DRAM
    left after reserve_bytes."""
    try: from . import inkling_prefill as pf
    except ImportError: import inkling_prefill as pf
    self._pf = pf
    self.tp_rank, self.tp = tp
    if self.tp not in (1, 2) or not 0 <= self.tp_rank < self.tp: raise ValueError(f"unsupported tp={tp}")
    if self.tp > 1 and dev.num_devices != self.tp: raise ValueError("connect the cards (bh.connect) before loading a TP shard")
    if self.tp > 1:
      try: from . import inkling_tp as tpm
      except ImportError: import inkling_tp as tpm
    self.nh, self.nkv, self.inter_t = H // self.tp, KV // self.tp, INTER_T // self.tp   # local heads / KV heads / tiles
    r = self.tp_rank
    def shard(fn, raw, lay):
      if self.tp == 1: return np.asarray(raw), lay
      return getattr(tpm, fn)(raw, lay, r)
    t0 = time.time()
    self.dev, self.verbose, self.profile = dev, verbose, False
    self.t_wait = 0.0  # seconds spent waiting for step graphs (~ device busy time)
    self.graphs: dict[tuple[bool, bool, int], Any] = {}          # (prompt, tau, tile_rows) -> graph
    self.prefill_graphs: dict[tuple[bool, bool], Any] = {}  # (with_head, tau) -> graph
    if prefill_chunk < 256 or prefill_chunk % 32 != 0:
      raise ValueError("prefill_chunk must be a multiple of 32 and >= 256")
    self.prefill_chunk = prefill_chunk
    self.prefill_panels = prefill_chunk // 32
    self.prefill_pb = min(8, self.prefill_panels)
    self.max_pan = EXPERTS + self.prefill_panels * TOP_K
    self.nw = min(len(dev.workers), 128)
    self.mmw = len(dev.workers)   # full worker grid (138 on p150a = 13x10 + 1x8, 118 on p100a)
    cfg = self.cfg = json.loads((root / "base/config.json").read_text())["text_config"]
    self.n_layers = cfg["num_hidden_layers"]
    self.sliding = [i in cfg["local_layer_ids"] for i in range(self.n_layers)]
    lc = cfg["loop_config"]
    self.loop, self.passes = range(lc["core_start"], lc["core_end"]), lc["num_passes"]
    self.block = cfg["n_layers_per_attn_res_block"]
    if self.loop.start % self.block or self.loop.stop % self.block: raise ValueError("loop must contain whole residual blocks")
    self.vocab = cfg["unpadded_vocab_size"]
    if not 1 <= max_ctx <= 1 << 20: raise ValueError("max_ctx must be within 1..1048576")
    self.slots, self.max_ctx = slots, (max_ctx + 31) // 32 * 32
    # attention temperature tau = 1 + alpha * log(max((pos + 1) / n_floor, 1)) on q and rv; exactly 1 below n_floor
    # steps with every position below n_floor replay the tau-free graphs; only steps past it use the tau variant
    self.tau_floor, self.tau_alpha = cfg["log_scaling_n_floor"], cfg["log_scaling_alpha"]
    self.tau_on = False  # variant being recorded
    base, bhdr = safe_open(root / "base/model-00001-of-00001.safetensors")
    W = lambda n: st_f32(base, bhdr, "model.llm." + n)  # noqa: E731
    f32t = lambda *vs: dev.array(np.stack([bcast_vec_to_tiles(v) for v in vs]))  # noqa: E731
    b16t = lambda *vs: dev.array(np.stack([bcast_vec_to_tiles(v, dtypes.bf16) for v in vs]), dtypes.bf16)  # noqa: E731

    def bf16_img(w, group=8):
      img, lay = bf16_weight_image(w, group)
      return dev.array(img.view(np.uint8), dtypes.u8), lay

    self.embed = dev.array(st_raw(base, bhdr, "model.llm.embed.weight").view(np.uint16), dtypes.bf16)
    self.embed_norm, self.final_norm = f32t(W("embed_norm.weight")), f32t(W("norm.weight"))
    self.output_query = f32t(W("attn_res.output_query"))
    q, kvq = W("middle_cycle_cross_pass_queries").reshape(-1, 2, D), W("middle_cycle_cross_pass_kv_queries").reshape(-1, 2, D)
    self.message_queries = f32t(*np.concatenate([q[:, :1], kvq, q[:, 1:]], 1).reshape(-1, D))  # [loop layer * 4, DT]
    self.selector = dev.array(selector_tiles(), dtypes.bf16)

    lag = lambda w: w[:, 0, ::-1].T  # noqa: E731  conv1d taps [C, 1, 4] (tap 3 = current) -> lag order [4, C]
    kv_ch = slice(r * self.nkv * HD, (r + 1) * self.nkv * HD)   # this rank's K/V channels
    q_ch = slice(r * self.nh * HD, (r + 1) * self.nh * HD)
    rel_ch = slice(r * self.nh * D_REL, (r + 1) * self.nh * D_REL)
    self.layers: list[dict[str, Any]] = []
    for i in range(self.n_layers):
      p, L = f"layers.{i}.", {}
      if i > 0: L["attn_query"] = f32t(*W(f"attn_res.attn_queries.{i - 1}").reshape(-1, D))
      L["mlp_query"], L["mlp_norm"] = f32t(W(f"attn_res.mlp_queries.{i}")), f32t(W(p + "mlp_norm.weight"))
      if self.sliding[i]:
        L["attn_norm"] = f32t(W(p + "attn_norm.weight"))
        L["k_taps"], L["v_taps"] = (b16t(*lag(W(p + f"attn.{n}_sconv.weight"))[:, kv_ch]) for n in "kv")
      else:
        L["attn_norm"] = f32t(*(W(p + f"{n}_input_norm.weight") for n in "qkv"))
        L["k_taps"], L["v_taps"] = (b16t(*W(p + f"attn.{n}_sconv.static_w")[:, kv_ch]) for n in "kv")
      L["attn_taps"], L["mlp_taps"] = b16t(*lag(W(p + "attn_sconv.weight"))), b16t(*lag(W(p + "mlp_sconv.weight")))
      L["q_scale"] = b16t(W(p + "attn.q_l2_clip.scale").reshape(-1)[q_ch])
      L["r_scale"] = b16t(W(p + "attn.rel_l2_clip.scale").reshape(-1)[rel_ch])
      rp = W(p + "attn.rel_logits_proj.proj")
      L["rps"] = dev.array(rel_shift_tiles(rp), dtypes.bf16)
      L["rp_tiles"] = dev.array(pf.rel_proj_tiles(rp), dtypes.bf16)
      L["router"] = bf16_img(W(p + "mlp.gate.weight"))
      L["router_c"] = dev.array(pack_router_c(W(p + "mlp.gate.weight")), dtypes.bf16)
      L["router_bias"] = dev.array(bcast_vec_to_tiles(W(p + "mlp.gate.bias")))
      if i in self.loop:
        akv_c = []
        for n in ("attn", "k", "v", "mlp"):
          down, forget, gain = (W(p + f"controllers.{n}.{m}_weight") for m in ("down", "forget", "gain"))
          L["gate_" + n] = bf16_img(down), bf16_img(np.concatenate([forget, gain]), group=2)
          packed_c = pack_gate_c(down, forget, gain)
          if n == "mlp": L["gate_mlp_c"] = dev.array(packed_c, dtypes.bf16)
          else: akv_c.append(packed_c)
        L["gate_akv_c"] = dev.array(np.stack(akv_c), dtypes.bf16)
      self.layers.append(L)

    # qkvo (bf16) always come from mixed/; routed experts from mixed/ (bfp4) or bfp8/ (closer to the NVFP4 checkpoint)
    if experts not in ("bfp4", "bfp8"): raise ValueError("experts must be 'bfp4' or 'bfp8'")
    edir = "mixed" if experts == "bfp4" else "bfp8"
    layout = json.loads((root / "mixed/layout.json").read_text())
    elayout = json.loads((root / f"{edir}/layout.json").read_text())
    for i in range(self.n_layers):
      data, hdr = safe_open(root / f"mixed/layer{i:02d}.safetensors")
      lay, L = layout[str(i)], self.layers[i]
      for n in "qkvo":
        img, il = shard({"q": "shard_q", "k": "shard_kv", "v": "shard_kv", "o": "shard_o"}[n], st_raw(data, hdr, n), lay[n])
        L[n] = dev.array(img, dtypes.u8), il
      data, hdr = safe_open(root / f"{edir}/layer{i:02d}.safetensors")
      lay = elayout[str(i)]
      for n in ("w13", "w2"):
        el = lay[f"e0.{n}"]
        img0, el = shard("shard_" + n, st_raw(data, hdr, f"e0.{n}"), el)
        nbytes = img0.nbytes
        stride = -(-nbytes // 4096) * 4096
        buf = dev.empty(EXPERTS * stride, dtypes.u8)
        for e in range(EXPERTS):
          img = img0 if e == 0 else shard("shard_" + n, st_raw(data, hdr, f"e{e}.{n}"), lay[f"e{e}.{n}"])[0]
          buf.page_view(e * stride, nbytes).copy_from(img)
        L[n] = buf, dict(el, stride=stride)
      if verbose: print(f"\rloaded layer {i} ({time.time() - t0:.0f}s)", end="", flush=True)
    data, hdr = safe_open(root / "mixed/head.safetensors")
    head, hl = shard("shard_head", st_raw(data, hdr, "lm_head"), layout["head"]["lm_head"])
    self.head = dev.array(head, dtypes.u8), hl
    self.vocab0 = tpm.head_cols(layout["head"]["lm_head"]["N"] // 32, r).start * 32 if self.tp > 1 else 0
    self.vocab_local = min(self.vocab - self.vocab0, hl["N"])   # vocabulary ids [vocab0, vocab0 + vocab_local) live here
    if verbose: print(f"\rloaded weights in {time.time() - t0:.0f}s", flush=True)

    # Activations (one 32-row panel)
    z = dev.zeros
    self.htab, self.tab = z((32, 16), dtypes.u32, host=True), z((32, 16), dtypes.u32)
    self.htau, self.tau = z((1, 1024), dtypes.fp32, host=True), z((1, 1024), dtypes.fp32)
    self.emb = z((DT, 1024), dtypes.bf16)
    self.x, self.res = z((DT, 1024), dtypes.fp32), z((DT, 1024), dtypes.fp32)
    self.blocks = z((4, DT, 1024), dtypes.fp32)
    self.hmix, self.gated = z((3, DT, 1024), dtypes.fp32), z((3, DT, 1024), dtypes.fp32)
    self.hn = z((3, DT, 1024), dtypes.bf16)
    self.hr = z((3, DT, 1024), dtypes.bf16)                       # rms(h) of the mixes that feed message gates
    self.msgn = z((4 * len(self.loop), DT, 1024), dtypes.bf16)    # rms(messages)
    self.parts, self.stats = z((DT * 100, 1024), dtypes.fp32), z((128, 1024), dtypes.fp32)
    self.amax = z((self.mmw, 32, 2), dtypes.u32, host=True)
    self.mmpart = z((4096, 1024), dtypes.fp32)
    self.g = z((2, 1024), dtypes.bf16)
    self.msgs = z((4 * len(self.loop), DT, 1024), dtypes.fp32)
    nq_t = self.nh * HT
    self.q_cols = 2 * nq_t + self.nh // 2 + 1               # Q projection tiles: q | gate | rv | sink
    self.qp, self.q, self.rv = z((self.q_cols, 1024), dtypes.bf16), z((nq_t, 1024), dtypes.bf16), z((self.nh // 2, 1024), dtypes.bf16)
    self.kv_proj = z((self.nkv * HT + 1, 1024), dtypes.bf16)
    self.cv = z((32, 1024), dtypes.bf16)
    self.att, self.ao, self.o = z((32, self.nkv, HT, 1024), dtypes.bf16), z((nq_t, 1024), dtypes.bf16), z((DT, 1024), dtypes.bf16)
    self.rlog, self.sel, self.wn = z((4, 1024), dtypes.fp32), z((32, 16), dtypes.u32), z((4, 1024), dtypes.bf16)
    self.plan = z(PLAN_BYTES // 4, dtypes.u32)
    self.act, self.moe = z((EXPERTS, self.inter_t, 1024), dtypes.bf16), z((DT, 1024), dtypes.bf16)
    self.hfin = z((DT, 1024), dtypes.bf16)
    self.logits = z((self.head[1]["N"] // 32, 1024), dtypes.bf16)

    # Multi-panel prefill activations (M = 32 * P tokens, P >= 8)
    P, MP = self.prefill_panels, self.max_pan
    self.hptab, self.ptab = z((P, 32, 16), dtypes.u32, host=True), z((P, 32, 16), dtypes.u32)
    self.hptau, self.ptau = z((P, 1024), dtypes.fp32, host=True), z((P, 1024), dtypes.fp32)
    self.emb_p = z((P, DT, 1024), dtypes.bf16)
    self.x_p, self.res_p = z((P, DT, 1024), dtypes.fp32), z((P, DT, 1024), dtypes.fp32)
    self.blocks_p = z((4, P, DT, 1024), dtypes.fp32)
    self.hn_p = z((3, P, DT, 1024), dtypes.bf16)
    self.msgs_p = z((4 * len(self.loop), P, DT, 1024), dtypes.fp32)
    self.msgn_p = z((4 * len(self.loop), P, DT, 1024), dtypes.bf16)
    self.q_p, self.rv_p = z((P, nq_t, 1024), dtypes.bf16), z((P, self.nh // 2, 1024), dtypes.bf16)
    self.qgate_p, self.qsink_p = z((P, nq_t, 1024), dtypes.bf16), z((P, 1024), dtypes.bf16)
    self.ao_p = z((P, nq_t, 1024), dtypes.bf16)
    self.rlog_p = z((P, 4, 1024), dtypes.fp32)
    self.sel_p = z((P * 32, 16), dtypes.u32)
    self.exp_plan = z(pf.EXP_PLAN_BYTES // 4, dtypes.u32)
    self.pan_meta = z((MP, 32, 2), dtypes.u32)
    self.tok_scatter = z((P * 32, TOP_K), dtypes.u32)
    self.x_exp = z((MP, DT, 1024), dtypes.bf16)
    self.act_exp = z((MP, self.inter_t, 1024), dtypes.bf16)
    # Per (layer, pass) KV caches and convolution histories, allocated last from what DRAM is left.
    # Sliding ring must hold 32 window blocks + P newly written prefill panels without overwriting panel 0's window.
    self.ring_nblk = ring_nblk = max(RING, (WINDOW // 32) + 2 + self.prefill_panels)
    keys = [(i, p) for i in range(self.n_layers) for p in range(self.passes if i in self.loop else 1)]
    self.full_keys = [k for k in keys if not self.sliding[k[0]]]
    self.BLOCK_BYTES = blk_bytes = self.nkv * HT * 1024 * 2  # one 32-position block of one K or V cache (this card's heads)
    hist_bytes = 2 * (4 * self.nkv * HT * 32 * 2) + 2 * (4 * DT * 32 * 2)
    per_slot = len(keys) * hist_bytes + (len(keys) - len(self.full_keys)) * 2 * ring_nblk * blk_bytes
    if pool_tokens is None: pool_tokens = slots * self.max_ctx
    elif pool_tokens == 0:
      free = dev.dram_limit - dev.dram_top - reserve_bytes - slots * per_slot
      pool_tokens = free // (len(self.full_keys) * 2 * blk_bytes) * 32
    self.pool_blocks = pool_tokens // 32
    if self.pool_blocks < self.max_ctx // 32: raise MemoryError(f"KV pool of {pool_tokens} tokens < max_ctx {self.max_ctx}")
    self.kv_base = [s * (self.max_ctx // 32) if (s + 1) * self.max_ctx <= pool_tokens else 0 for s in range(slots)]
    self.caches: dict[tuple[int, int], dict[str, Any]] = {}
    for i, p in keys:
      nblk = ring_nblk if self.sliding[i] else self.pool_blocks
      rows = slots if self.sliding[i] else 1
      self.caches[i, p] = dict(
        nblk=nblk, kc=dev.zeros((rows * nblk, self.nkv * HT, 1024), dtypes.bf16),
        vc=dev.zeros((rows * nblk, self.nkv * HT, 1024), dtypes.bf16),
        kh=dev.zeros((slots, 4, self.nkv * HT, 32), dtypes.bf16), vh=dev.zeros((slots, 4, self.nkv * HT, 32), dtypes.bf16),
        ah=dev.zeros((slots, 4, DT, 32), dtypes.bf16), mh=dev.zeros((slots, 4, DT, 32), dtypes.bf16))
    if verbose:
      gib = lambda b: b / 2**30  # noqa: E731
      print(f"KV: {slots} slots x {gib(per_slot):.2f} GiB rings/histories + {pool_tokens} token pool "
            f"({gib(self.pool_blocks * len(self.full_keys) * 2 * blk_bytes):.2f} GiB), DRAM {gib(dev.dram_top):.2f}/"
            f"{gib(dev.dram_limit):.2f} GiB", flush=True)
    if verbose: print(f"ready in {time.time() - t0:.0f}s", flush=True)

  # ---- launch helpers ----
  def k(self, fn, grid: int | tuple[int, ...], **consts):
    return self.dev.compile(fn, grid=(grid,) if isinstance(grid, int) else grid, **consts)

  def view(self, buf, i: int, ntiles: int = DT):
    return buf.page_view(i * ntiles * 1024 * buf.numpy_type.itemsize, (ntiles, 1024))

  def view_p(self, buf, i: int, ntiles: int = DT):
    return buf.page_view(i * self.prefill_panels * ntiles * 1024 * buf.numpy_type.itemsize, (self.prefill_panels, ntiles, 1024))

  def mm(self, x, img, out, out_dtype=dtypes.bf16, fid=FID_BF16, x1=None, tag="mm", tile_rows=32):
    """out = [x | x1] @ W. Splits K across workers while keeping 1 output unit per core (reduced in-kernel via dma_put)."""
    buf, lay = img
    nt, kt, group = lay["N"] // 32, lay["K"] // 32, lay["GROUP"]
    kgroups = kt // group
    k0 = lay["K"] // 2 if x1 is not None else lay["K"]
    mw = self.mmw
    ksplit = 1
    if nt < mw:
      for d in range(2, kgroups + 1):
        if kgroups % d == 0 and nt * d <= mw:
          ksplit = d
    w = min(-(-nt * ksplit // MM_ROWS) * MM_ROWS, mw)
    self.k(k_mm, w, tile_rows=tile_rows, k0=k0, k1=lay["K"] - k0, n=lay["N"], group=group, pitch=lay["pitch"],
           w_dtype=FMT_FROM_LAYOUT[lay["format"]], out_dtype=out_dtype, ksplit=ksplit, workers=w, fid=fid)(
      x0=x, x1=x1 if x1 is not None else x, weights=buf, out=out, tag=f"mm:{tag}")

  def lm_head(self, tile_rows=32):
    weights, lay = self.head
    self.k(k_lm_head, self.mmw, tile_rows=tile_rows, k=lay["K"], n=lay["N"], group=lay["GROUP"],
           pitch=lay["pitch"], vocab=self.vocab_local, workers=self.mmw)(
      x=self.hfin, weights=weights, logits=self.logits, table=self.tab, out=self.amax, tag="mm:lm_head")

  def mix(self, nb, cur, queries=None, *, nq=1, b0=0, out=None, gamma=None, normed=None, cur_dtype=dtypes.fp32, tile_rows=32, norm_stride=2048):
    """Single-binary Block Mix / RMSNorm on 8x9=72 workers; chunks large nq (e.g. 48-query messages) into <=12-query passes."""
    if cur_dtype is dtypes.bf16:
      assert nb == 0 and nq == 0 and out is not None and normed is None and gamma is not None
      self.k(k_embed_norm_grid, (8, 9))(cur=cur, gamma=gamma, out=out, panels=1, tag="embed_norm")
      return
    queries = queries if queries is not None else self.x
    flags = ((MIX_OUT if out is not None else 0) | (MIX_NORMED if normed is not None else 0) |
             (MIX_GAMMA if gamma is not None else 0) | (MIX_GAMMA_PER_Q if gamma is not None and nq > 1 else 0))
    kern = self.k(k_mix_fused, (8, 9), tile_rows=tile_rows, norm_stride=norm_stride, pair_queries=nb == 1 and nq > 3)
    out_b = out if out is not None else self.hmix
    norm_b = normed if normed is not None else self.hn
    gam_b = gamma if gamma is not None else self.x
    if nq == 0:
      kern(blocks=self.blocks, cur=cur, queries=queries, gamma=gam_b, out=out_b, normed=norm_b,
           nb=nb, b0=b0, nq=0, q0=0, flags=flags, tag="mix_fused:nq0")
      return
    nv = nb + 1
    chunk = min(MAX_MIX_Q, max(1, (32 - nv - nv * (nv - 1) // 2) // nv))
    for q0 in range(0, nq, chunk):
      qn = min(chunk, nq - q0)
      kern(blocks=self.blocks, cur=cur, queries=queries, gamma=gam_b, out=out_b, normed=norm_b,
           nb=nb, b0=b0, nq=qn, q0=q0, flags=flags, tag="mix_msg" if nq > 3 else f"mix_fused:nq{nq}")

  def message_gate(self, G, h, hr, m, mr, out):
    """out = (1 - tanh(forget g)) h + tanh(gain g) m with g = down [rms(h); rms(m)] (hr, mr: the BF16 rms inputs)."""
    down, fg = G
    self.mm(hr, down, self.g, x1=mr, tag="gate_down")
    self.k(k_message_gate, DT)(g=self.g, weights=fg[0], h=h, m=m, out=out)

  def conv(self, y, taps, hist, out, *, ct, prompt, dyn=False, residual=None, out_dtype=dtypes.bf16):
    self.k(k_conv, ct, ct=ct, resid=residual is not None, prompt=prompt, dyn=dyn, norm=1 / 3 if dyn else 1 / math.sqrt(5),
           out_dtype=out_dtype, workers=ct)(y=y, taps=taps, history=hist, residual=residual if residual is not None else self.x,
                                            sel=self.selector, out=out, table=self.tab)

  def headnorm(self, x, out, *, c0, hw, nheads, mode, clip=0.0, post=1.0, scale=None, face=False, nblk=0):
    self.k(k_headnorm, nheads, x_dtype=dtypes.bf16, x_c0=c0, hw=hw, mode=mode, clip=clip, post=post,
           has_scale=scale is not None, face=face, nblk=nblk)(x=x, scale=scale if scale is not None else x, out=out, table=self.tab)

  # ---- model ----
  def layer(self, i: int, p: int, j: int | None, prompt: bool, tile_rows: int = 32):
    """One layer pass on self.x (j: index of the loop layer whose messages gate the inputs, None without messages)."""
    L, C, sliding = self.layers[i], self.caches[i, p], self.sliding[i]
    b, first = i // self.block, i % self.block == 0
    stride = 512 + tile_rows * 32 if tile_rows <= 16 else 2048
    x = self.x
    if p and i == self.loop.start:
      x = self.view(self.blocks, b)  # the first pass already saved this block's input
    elif first:
      self.k(k_copy, DT, ntiles=DT, workers=DT)(src=x, dst=self.view(self.blocks, b))
    nq = 1 if sliding else 3
    # attention inputs hq, hk, hv
    if i == 0:
      self.mix(0, x, nq=0, gamma=L["attn_norm"], normed=self.hn, tile_rows=tile_rows, norm_stride=stride)
      hs = [0, 0, 0]
    elif j is None:
      self.mix(b if first else b + 1, x, L["attn_query"], nq=nq, gamma=L["attn_norm"], normed=self.hn, tile_rows=tile_rows, norm_stride=stride)
      hs = [0, 0, 0] if sliding else [0, 1, 2]
    else:
      self.k(k_attn_mix_gate, (8, 9), norm_stride=stride, tile_rows=tile_rows)(
        nb=b if first else b + 1, b0=0, nq=nq, mi0=j * 4,
        blocks=self.blocks, cur=x, queries=L["attn_query"], gamma=L["attn_norm"],
        msgs=self.msgs, msgn=self.msgn, gate_w=L["gate_akv_c"], normed=self.hn,
        tag=f"attn_mix_gate:nq{nq}")
      hs = [0, 1, 2]
    hq, hk, hv = (self.view(self.hn, s) for s in hs)

    wq, lq_lay = L["q"]
    (wk, lk_lay), (wv, lv_lay) = L["k"], L["v"]
    assert lk_lay["K"] == lv_lay["K"] and lk_lay["GROUP"] == lv_lay["GROUP"] and lk_lay["pitch"] == lv_lay["pitch"]
    fused_qkv = (self.tp == 2 and self.mmw >= self.q_cols + 2 * (self.nkv * HT + int(not sliding))
                 and lq_lay["GROUP"] == lk_lay["GROUP"] and lq_lay["format"] == lk_lay["format"] == lv_lay["format"])
    if fused_qkv:
      self.k(k_qkv_project, self.mmw, x_stride=stride, tile_rows=tile_rows, nh=self.nh, kv_tiles=self.nkv * HT + int(not sliding),
             q_pitch=lq_lay["pitch"], kv_pitch=lk_lay["pitch"], group=lq_lay["GROUP"], w_dtype=FMT_FROM_LAYOUT[lq_lay["format"]],
             workers=self.mmw, shared_x=hs == [0, 0, 0])(
        xq=hq, xk=hk, xv=hv, wq=wq, wk=wk, wv=wv, q_scale=L["q_scale"], r_scale=L["r_scale"],
        q_out=self.q, rv_out=self.rv, qp_out=self.qp, tau=self.tau, use_tau=int(self.tau_on), tag="qkv_project")
    else:
      self.k(k_q_headnorm, self.mmw, x_stride=stride, tile_rows=tile_rows, k0=lq_lay["K"], n=lq_lay["N"], group=lq_lay["GROUP"], pitch=lq_lay["pitch"],
             w_dtype=FMT_FROM_LAYOUT[lq_lay["format"]], workers=self.mmw, fid=FID_BF16, nh=self.nh)(
        x0=hq, weights=wq, q_scale=L["q_scale"], r_scale=L["r_scale"],
        q_out=self.q, rv_out=self.rv, qp_out=self.qp, tau=self.tau, use_tau=int(self.tau_on), tag="q_headnorm")
    kv_flags = (0 if sliding else KV_DYN) | (KV_PROMPT if prompt else 0)
    self.k(k_kv_fused, self.mmw, x_stride=stride, projected=fused_qkv, parallel_append=not prompt and tile_rows >= 8,
           tile_rows=tile_rows, k0=lk_lay["K"], group=lk_lay["GROUP"], pitch=lk_lay["pitch"],
           w_dtype=FMT_FROM_LAYOUT[lk_lay["format"]], workers=self.mmw, fid=FID_BF16, nkv=self.nkv)(
      xk=hk, xv=hv, wk=wk, wv=wv, k_taps=L["k_taps"], v_taps=L["v_taps"],
      k_hist=C["kh"], v_hist=C["vh"], sel=self.selector, table=self.tab,
      k_cache=C["kc"], v_cache=C["vc"], nblk=C["nblk"], flags=kv_flags, tag="kv_conv_hn")
    # Each attention work item has one row per GQA query head, independent of the request batch.
    assert GQA <= 4
    self.k(k_attention_fused, self.mmw, out_stride=stride, tile_rows=4, sink_tile=self.q_cols - 1, gate_t0=self.nh * HT, workers=self.mmw, nkv=self.nkv)(
      q=self.q, rv=self.rv, qp=self.qp, kcache=C["kc"], vcache=C["vc"], rps=L["rps"], table=self.tab, out=self.ao,
      nblk=C["nblk"], sliding=int(sliding), tag="attn_fused")
    wo, lo_lay = L["o"]
    grouped_tp = self.tp == 2 and tile_rows == SMALL_DECODE_ROWS
    wo_w = min(-(-(lo_lay["N"] // 32) // MM_ROWS) * MM_ROWS, self.mmw)
    o_flags = (0 if first else CONV_RESID) | (CONV_PROMPT if prompt else 0)
    self.k(k_mm_conv_res, wo_w, x_stride=stride, tile_rows=tile_rows, k0=lo_lay["K"], n=lo_lay["N"], group=lo_lay["GROUP"], pitch=lo_lay["pitch"],
           w_dtype=FMT_FROM_LAYOUT[lo_lay["format"]], norm=1 / math.sqrt(5), workers=wo_w, fid=FID_BF16,
           tp=self.tp, grouped_tp=grouped_tp, resident_res=grouped_tp)(
      x0=self.ao, weights=wo, taps=L["attn_taps"], history=C["ah"], residual=x, table=self.tab, out=self.res,
      flags=o_flags, tag="o_conv_res")

    # MoE
    hm = self.view(self.hn, 0)
    self.k(k_mlp_mix_router, (8, 9), norm_stride=stride, tile_rows=tile_rows, resident_route=True, resident_res=grouped_tp)(
      nb=b + 1, has_gate=int(j is not None), mi=0 if j is None else j * 4 + 3,
      blocks=self.blocks, cur=self.res, queries=L["mlp_query"], gamma=L["mlp_norm"],
      msgs=self.msgs, msgn=self.msgn, gate_w=L["gate_mlp_c"] if j is not None else self.hn,
      router_w=L["router_c"], router_bias=L["router_bias"], table=self.tab,
      normed=hm, wn=self.wn, plan=self.plan, tag="mlp_mix_router:gated" if j is not None else "mlp_mix_router")
    (w13, l13), (w2, l2) = L["w13"], L["w2"]
    resident_act = tile_rows == SMALL_DECODE_ROWS
    self.k(k_moe_w13, self.mmw, x_stride=stride, tile_rows=tile_rows, resident_route=True, e_stride=l13["stride"], pitch=l13["pitch"], group=l13["GROUP"],
           w_dtype=FMT_FROM_LAYOUT[l13["format"]], workers=self.mmw, depth=3 if grouped_tp else 5, inter_t=self.inter_t,
           resident_group=l2["GROUP"] if resident_act else 0, act_stride=stride)(
      x=hm, w13=w13, plan=self.plan, wn=self.wn, sel=self.selector, act=self.act)
    self.k(k_moe_w2_conv_res, self.mmw, tile_rows=tile_rows, resident_route=True, e_stride=l2["stride"], pitch=l2["pitch"], group=l2["GROUP"],
           w_dtype=FMT_FROM_LAYOUT[l2["format"]], workers=self.mmw, norm=1 / math.sqrt(5), inter_t=self.inter_t, tp=self.tp,
           resident_act=resident_act, grouped_tp=grouped_tp, resident_res=grouped_tp, act_stride=stride)(
      act=self.act, w2=w2, plan=self.plan, taps=L["mlp_taps"], history=C["mh"], residual=self.res,
      table=self.tab, out=self.x, prompt=int(prompt), tag="moe_w2_conv_res")

  def forward(self, rows: list[tuple[int, int, int]], *, prompt: bool, logits: bool = False) -> np.ndarray:
    """rows: (pos, slot, token) per active row (prompt: one slot's consecutive positions). Returns each row's greedy
    next token, or with logits=True the softcapped logits [rows, vocab]."""
    t0 = time.monotonic()
    self.launch(rows, prompt=prompt).wait(30)
    self.t_wait += time.monotonic() - t0
    return self.local_logits(range(len(rows))) if logits else self.local_tokens(range(len(rows)))

  def local_tokens(self, rows) -> np.ndarray:
    """Greedy token per panel row over this card's vocabulary (the whole vocabulary unless tensor parallel)."""
    a = self.amax.numpy()[:, list(rows)]                # [cores, rows, (key, column)]
    keys = a[..., 0].view(np.int32)
    return a[keys.argmax(0), np.arange(keys.shape[1]), 1].astype(np.int64) + self.vocab0

  def local_logits(self, rows) -> np.ndarray:
    """Softcapped logits of panel rows over this card's vocabulary [len(rows), vocab_local]."""
    nt = self.head[1]["N"] // 32
    lg = untilize_panels(bf16_to_f32(self.logits.numpy()).reshape(1, nt, 1024), 1, nt)[list(rows), :self.vocab_local]
    return np.tanh(lg / SOFTCAP) * SOFTCAP

  def prepare_step(self, rows: list[tuple[int, int, int]], *, prompt: bool) -> bool:
    """Validate `rows`, populate host table/tau buffers, and return whether log-scaled attention (`tau`) is active."""
    if not 1 <= len(rows) <= 32: raise ValueError("expected 1..32 active rows")
    if any(not (0 <= pos < self.max_ctx and 0 <= slot < self.slots and 0 <= tok < self.vocab
                and self.kv_base[slot] + (pos >> 5) < self.pool_blocks) for pos, slot, tok in rows):
      raise ValueError("position, cache slot, or token outside the model allocation")
    if prompt and any((pos, slot) != (rows[0][0] + r, rows[0][1]) for r, (pos, slot, _) in enumerate(rows)):
      raise ValueError("prompt rows must be consecutive positions in one slot")
    if not prompt and len({slot for _, slot, _ in rows}) != len(rows): raise ValueError("decode requires one row per slot")
    t = self.htab.numpy()
    t[:] = 0
    for r, (pos, slot, tok) in enumerate(rows):
      t[r, :7] = pos, 1, slot, tok, 0, self.kv_base[slot], slot * self.ring_nblk
    t[0, 4] = len(rows)
    t[0, 7] = len(rows)  # dense row prefix for single-panel kernels
    tau = max(pos for pos, _, _ in rows) >= self.tau_floor
    if tau: self.fill_tau(self.htau, [pos for pos, _, _ in rows])
    return tau

  def launch(self, rows: list[tuple[int, int, int]], *, prompt: bool):
    """Start one step over `rows` (see forward) and return its completion event."""
    tau = self.prepare_step(rows, prompt=prompt)
    return self._ensure_graph(prompt, tau, decode_tile_rows(prompt, len(rows)))()

  def _ensure_graph(self, prompt: bool, tau: bool, tile_rows: int):
    key = (prompt, tau, tile_rows)
    g = self.graphs.get(key)
    if g is None:
      self.tau_on = tau
      with self.dev.graph(profile=self.profile) as g: self.enqueue(prompt, tile_rows)
      self.graphs[key] = g
    return g

  def fill_tau(self, buf, positions):
    """Per-row tau tiles (row r of panel p = tau(position of token 32p + r); padding rows 1.0) into a host buffer."""
    t = np.ones(buf.shape[0] * 32, np.float32)
    pos = np.asarray(list(positions), np.float64)
    t[:len(pos)] = 1.0 + self.tau_alpha * np.log(np.maximum((pos + 1) / self.tau_floor, 1.0))
    buf.numpy()[:] = tilize_panels(np.repeat(t[:, None], 32, 1))[:, 0]

  def enqueue(self, prompt: bool, tile_rows: int = 32):
    """Launch one step over the table in self.htab (embedding through LM head)."""
    self.k(k_embedding, DT, panels=1, workers=DT)(
      weights=self.embed, output=self.emb, host_table=self.htab, table=self.tab,
      host_tau=self.htau, tau=self.tau, use_tau=int(self.tau_on))
    self.mix(0, self.emb, nq=0, out=self.x, gamma=self.embed_norm, cur_dtype=dtypes.bf16, tile_rows=tile_rows)
    for i in range(self.loop.start): self.layer(i, 0, None, prompt, tile_rows)
    for i in self.loop: self.layer(i, 0, None, prompt, tile_rows)
    # messages mix the previous pass's output with its blocks after the first loop block (reference: blocks[len(pre) + 1:])
    b0 = self.loop.start // self.block + 1
    nb = len(self.loop) // self.block - 1
    for p in range(1, self.passes):
      self.mix(nb, self.x, self.message_queries, nq=4 * len(self.loop), b0=b0, out=self.msgs, normed=self.msgn, tile_rows=tile_rows)
      for j, i in enumerate(self.loop): self.layer(i, p, j, prompt, tile_rows)
    for i in range(self.loop.stop, self.n_layers): self.layer(i, 0, None, prompt, tile_rows)
    self.mix(self.n_layers // self.block, self.x, self.output_query, gamma=self.final_norm, normed=self.hfin, tile_rows=tile_rows)
    self.lm_head(tile_rows)

  def layer_prefill(self, i: int, p: int, j: int | None):
    """One layer pass over P panels (M = 32*P tokens) on self.x_p."""
    pf, P, PB, MP = self._pf, self.prefill_panels, self.prefill_pb, self.max_pan
    L, C, sliding = self.layers[i], self.caches[i, p], self.sliding[i]
    b, first = i // self.block, i % self.block == 0
    x = self.x_p
    if p and i == self.loop.start:
      x = self.view_p(self.blocks_p, b)
    elif first:
      self.k(pf.k_copy_p, DT, panels=P, ntiles=DT, workers=DT)(src=x, dst=self.view_p(self.blocks_p, b), tag="pf:copy")
    nq = 1 if sliding else 3
    if i == 0:
      self.k(pf.k_mix_p, (8, 9), panels=P)(
        nb=0, b0=0, nq=0, q0=0, flags=MIX_NORMED | MIX_GAMMA,
        blocks=self.blocks_p, cur=x, queries=self.x_p, gamma=L["attn_norm"], out=self.x_p, normed=self.view_p(self.hn_p, 0),
        tag="pf:mix_nq0")
      hs = [0, 0, 0]
    elif j is None:
      self.k(pf.k_mix_p, (8, 9), panels=P)(
        nb=b if first else b + 1, b0=0, nq=nq, q0=0, flags=MIX_NORMED | MIX_GAMMA | (MIX_GAMMA_PER_Q if nq > 1 else 0),
        blocks=self.blocks_p, cur=x, queries=L["attn_query"], gamma=L["attn_norm"], out=self.x_p, normed=self.hn_p,
        tag=f"pf:mix_nq{nq}")
      hs = [0, 0, 0] if sliding else [0, 1, 2]
    else:
      self.k(pf.k_attn_mix_gate_p, (8, 9), panels=P)(
        nb=b if first else b + 1, b0=0, nq=nq, mi0=j * 4,
        blocks=self.blocks_p, cur=x, queries=L["attn_query"], gamma=L["attn_norm"],
        msgs=self.msgs_p, msgn=self.msgn_p, gate_w=L["gate_akv_c"], normed=self.hn_p,
        tag=f"pf:attn_mix_gate:nq{nq}")
      hs = [0, 1, 2]
    hq, hk, hv = (self.view_p(self.hn_p, s) for s in hs)

    wq, lq_lay = L["q"]
    q_dt = FMT_FROM_LAYOUT[lq_lay["format"]]
    self.k(pf.k_q_headnorm_p, self.mmw, panels=P, pb=PB, k0=lq_lay["K"], n=lq_lay["N"], group=lq_lay["GROUP"],
           pitch=lq_lay["pitch"], w_dtype=q_dt, workers=self.mmw,
           fid=FID_BF16 if q_dt is dtypes.bf16 else None, nh=self.nh)(
      x0=hq, weights=wq, q_scale=L["q_scale"], r_scale=L["r_scale"],
      q_out=self.q_p, rv_out=self.rv_p, gate_out=self.qgate_p, sink_out=self.qsink_p, tau=self.ptau,
      use_tau=int(self.tau_on), tag="pf:q_headnorm")
    for hx, n, is_rms in ((hk, "k", 0), (hv, "v", KV_RMS)):
      wkv, lkv_lay = L[n]
      kv_dt = FMT_FROM_LAYOUT[lkv_lay["format"]]
      kv_flags = is_rms | (0 if sliding else KV_DYN)
      _, kv_workers = pf.kv_prefill_grid(self.nkv, 3)
      self.k(pf.k_kv_fused_p, kv_workers, panels=P, pb=PB, k0=lkv_lay["K"], group=lkv_lay["GROUP"],
             pitch=lkv_lay["pitch"], w_dtype=kv_dt, ksplit=3,
             fid=FID_BF16 if kv_dt is dtypes.bf16 else None, nkv=self.nkv)(
        x0=hx, weights=wkv, taps=L[n + "_taps"], history=C[n + "h"], sel=self.selector, table=self.ptab,
        cache_out=C[n + "c"], nblk=C["nblk"], flags=kv_flags, tag=f"pf:{n}_conv_hn")
    self.k(pf.k_attention_prefill, self.mmw, panels=P, workers=self.mmw, nkv=self.nkv)(
      q_p=self.q_p, rv_p=self.rv_p, gate_p=self.qgate_p, sink_p=self.qsink_p,
      kcache=C["kc"], vcache=C["vc"], rp_tiles=L["rp_tiles"], table=self.ptab, out_p=self.ao_p,
      nblk=C["nblk"], sliding=int(sliding), tag="pf:attn_s" if sliding else "pf:attn_f")
    wo, lo_lay = L["o"]
    o_dt = FMT_FROM_LAYOUT[lo_lay["format"]]
    wo_w = min(-(-(lo_lay["N"] // 32) // MM_ROWS) * MM_ROWS, self.mmw)
    self.k(pf.k_o_conv_res_p, wo_w, panels=P, pb=PB, k0=lo_lay["K"], n=lo_lay["N"], group=lo_lay["GROUP"],
           pitch=lo_lay["pitch"], w_dtype=o_dt,
           norm=1 / math.sqrt(5), workers=wo_w, fid=FID_BF16 if o_dt is dtypes.bf16 else None, tp=self.tp)(
      x0=self.ao_p, weights=wo, taps=L["attn_taps"], history=C["ah"], residual=x, table=self.ptab, out=self.res_p,
      resid=int(not first), tag="pf:o_conv_res")

    # MoE: mix + router -> topk -> bucket plan -> gather -> grouped W13 (14 experts/wave) -> grouped W2 -> scatter+conv+res
    hm = self.view_p(self.hn_p, 0)
    self.k(pf.k_mlp_mix_router_p, (8, 9), panels=P)(
      nb=b + 1, has_gate=int(j is not None), mi=0 if j is None else j * 4 + 3,
      blocks=self.blocks_p, cur=self.res_p, queries=L["mlp_query"], gamma=L["mlp_norm"],
      msgs=self.msgs_p, msgn=self.msgn_p, gate_w=L["gate_mlp_c"] if j is not None else self.hn_p,
      router_w=L["router_c"], normed=hm, rlog_out=self.rlog_p,
      tag="pf:mlp_router:gated" if j is not None else "pf:mlp_router")
    self.k(pf.k_moe_topk_p, self.nw, panels=P, workers=self.nw, tile_rows=4)(
      rlog_p=self.rlog_p, bias=L["router_bias"], table=self.ptab, sel_p=self.sel_p, tag="pf:moe_topk")
    plan_workers = min(8, P, self.mmw)
    self.k(pf.k_moe_bucket_plan, plan_workers, panels=P, max_pan=MP, workers=plan_workers)(
      sel_p=self.sel_p, table=self.ptab, exp_plan=self.exp_plan, pan_meta=self.pan_meta, tok_scatter=self.tok_scatter,
      tag="pf:moe_plan")
    self.k(pf.k_moe_gather_x, self.mmw, panels=P, max_pan=MP, workers=self.mmw)(
      hm_p=hm, exp_plan=self.exp_plan, pan_meta=self.pan_meta, x_exp=self.x_exp, tag="pf:moe_gather")
    (w13, l13), (w2, l2) = L["w13"], L["w2"]
    self.k(pf.k_moe_w13_prefill, self.mmw, e_stride=l13["stride"], pitch=l13["pitch"], group=l13["GROUP"],
           w_dtype=FMT_FROM_LAYOUT[l13["format"]], max_pan=MP, workers=self.mmw, inter_t=self.inter_t)(
      x_exp=self.x_exp, w13=w13, exp_plan=self.exp_plan, pan_meta=self.pan_meta, act_exp=self.act_exp,
      tag=f"pf:moe_w13:{l13['format']}")
    self.k(pf.k_moe_w2_prefill, self.mmw, e_stride=l2["stride"], pitch=l2["pitch"], group=l2["GROUP"],
           w_dtype=FMT_FROM_LAYOUT[l2["format"]], max_pan=MP, workers=self.mmw, inter_t=self.inter_t)(
      act_exp=self.act_exp, w2=w2, exp_plan=self.exp_plan,
      tag=f"pf:moe_w2:{l2['format']}")
    self.k(pf.k_moe_scatter_conv_res, DT, panels=P, max_pan=MP, norm=1 / math.sqrt(5), workers=DT, tp=self.tp)(
      tok_scatter=self.tok_scatter,
      taps=L["mlp_taps"], history=C["mh"], residual=self.res_p, table=self.ptab, out_x=self.x_p,
      tag="pf:moe_scatter")

  def enqueue_prefill(self, with_head: bool):
    """Launch one M = 32*P prefill chunk over self.hptab. Skips LM head & argmax when with_head=False."""
    pf, P = self._pf, self.prefill_panels
    self.k(k_embedding, self.mmw, panels=P, workers=self.mmw)(
      weights=self.embed, output=self.emb_p, host_table=self.hptab, table=self.ptab,
      host_tau=self.hptau, tau=self.ptau, use_tau=int(self.tau_on), tag="pf:embed")
    self.k(k_embed_norm_grid, (8, 9))(cur=self.emb_p, gamma=self.embed_norm, out=self.x_p, panels=P, tag="pf:embed_norm")
    for i in range(self.loop.start): self.layer_prefill(i, 0, None)
    for i in self.loop: self.layer_prefill(i, 0, None)
    b0 = self.loop.start // self.block + 1
    nb = len(self.loop) // self.block - 1
    nq_msg = 4 * len(self.loop)
    assert nq_msg % 12 == 0 and mix_nstat(nb, 12, True) <= 32
    for p in range(1, self.passes):
      for q0 in range(0, nq_msg, 12):
        self.k(pf.k_mix_p, (8, 9), panels=P, pair_queries=nb == 1)(
          nb=nb, b0=b0, nq=12, q0=q0, flags=MIX_OUT | MIX_NORMED,
          blocks=self.blocks_p, cur=self.x_p, queries=self.message_queries, gamma=self.x_p,
          out=self.msgs_p, normed=self.msgn_p, tag="pf:mix_msg")
      for j, i in enumerate(self.loop): self.layer_prefill(i, p, j)
    for i in range(self.loop.stop, self.n_layers): self.layer_prefill(i, 0, None)
    if with_head:
      self.k(pf.k_extract_last_panel, DT, panels=P, nblocks=self.n_layers // self.block, workers=DT)(
        blocks_p=self.blocks_p, x_p=self.x_p, ptab=self.ptab,
        dst_blocks=self.blocks, dst_x=self.x, dst_tab=self.tab, tag="pf:extract_last")
      self.mix(self.n_layers // self.block, self.x, self.output_query, gamma=self.final_norm, normed=self.hfin)
      self.lm_head()

  def forward_prefill(self, slot: int, start: int, tokens: list[int], *, with_head: bool, logits: bool = False) -> np.ndarray | None:
    """Run one aligned M <= prefill_chunk prefill chunk (`start % 32 == 0`)."""
    t0 = time.monotonic()
    self.launch_prefill(slot, start, tokens, with_head=with_head).wait(60)
    self.t_wait += time.monotonic() - t0
    if not with_head: return None
    last_r = (len(tokens) - 1) & 31
    return self.local_logits([last_r])[0] if logits else np.int64(self.local_tokens([last_r])[0])

  def prepare_prefill(self, slot: int, start: int, tokens: list[int]) -> bool:
    """Validate prefill chunk, populate host table/tau buffers, and return whether log-scaled attention (`tau`) is active."""
    n_tot = len(tokens)
    if not 1 <= n_tot <= self.prefill_chunk: raise ValueError(f"expected 1..{self.prefill_chunk} tokens")
    if start % 32 != 0: raise ValueError("forward_prefill requires 32-aligned start")
    if not (0 <= slot < self.slots and 0 <= start and start + n_tot <= self.max_ctx
            and self.kv_base[slot] + (start + n_tot + 31) // 32 <= self.pool_blocks):
      raise ValueError("position or slot outside the model allocation")
    if any(not (0 <= tok < self.vocab) for tok in tokens): raise ValueError("token outside vocab")
    t = self.hptab.numpy()
    t[:] = 0
    pool, ring = self.kv_base[slot], slot * self.ring_nblk
    for g, tok in enumerate(tokens):
      t[g >> 5, g & 31, :7] = start + g, 1, slot, tok, 0, pool, ring
    t[0, 0, 4] = n_tot
    tau = start + n_tot > self.tau_floor
    if tau: self.fill_tau(self.hptau, range(start, start + n_tot))
    return tau

  def launch_prefill(self, slot: int, start: int, tokens: list[int], *, with_head: bool):
    """Start one prefill chunk (see forward_prefill) and return its completion event."""
    tau = self.prepare_prefill(slot, start, tokens)
    g = self.prefill_graphs.get((with_head, tau))
    if g is None:
      self.tau_on = tau
      with self.dev.graph(profile=self.profile) as g: self.enqueue_prefill(with_head)
      self.prefill_graphs[with_head, tau] = g
    return g()

  # ---- sequence state (for snapshots, offload and forks) ----
  def full_regions(self, base: int, b0: int, b1: int) -> list[tuple[Any, int, int]]:
    """(buffer, byte offset, bytes) of full-attention KV blocks [b0, b1) of a sequence at pool block `base`."""
    if b1 <= b0: return []
    off, n = (base + b0) * self.BLOCK_BYTES, (b1 - b0) * self.BLOCK_BYTES
    return [(self.caches[k][c], off, n) for k in self.full_keys for c in ("kc", "vc")]

  def tail_regions(self, slot: int, n: int) -> list[tuple[Any, int, int]]:
    """(buffer, byte offset, bytes) of everything besides full-attention KV that continuing a length-n sequence in
    `slot` reads: the sliding rings' last WINDOW positions and every conv history. Sizes depend only on n."""
    out, nb, R = [], (n + 31) // 32, self.ring_nblk
    b0 = max(0, (n - WINDOW) // 32)
    runs, b = [], b0
    while b < nb:  # a ring is circular: one or two contiguous runs
      s0 = b % R
      run = min(nb - b, R - s0)
      runs.append((s0, run))
      b += run
    for k, C in self.caches.items():
      if self.sliding[k[0]]:
        for s0, run in runs:
          out += [(C[c], (slot * R + s0) * self.BLOCK_BYTES, run * self.BLOCK_BYTES) for c in ("kc", "vc")]
      for c in ("kh", "vh", "ah", "mh"):
        per = C[c].nbytes // self.slots
        out.append((C[c], slot * per, per))
    return out

  # ---- generation ----
  def prefill(self, slot: int, tokens: list[int], start: int = 0, logits: bool = False) -> np.ndarray:
    """Feed tokens at positions start.. into slot using M >= 256 multi-panel chunks (skipping LM head on non-final chunks)."""
    if not tokens: raise ValueError("prefill requires at least one token")
    idx = 0
    # If start is not 32-aligned, advance to the next 32-aligned boundary with 1-panel prompt chunks.
    if start % 32 != 0:
      rem = min(32 - (start % 32), len(tokens))
      chunk = tokens[:rem]
      out = self.forward([(start + r, slot, t) for r, t in enumerate(chunk)], prompt=True, logits=logits)
      idx += rem
      start += rem
      if idx == len(tokens): return out[-1]
    while idx < len(tokens):
      chunk = tokens[idx:idx + self.prefill_chunk]
      is_last = (idx + len(chunk) >= len(tokens))
      res = self.forward_prefill(slot, start, chunk, with_head=is_last, logits=logits)
      idx += len(chunk)
      start += len(chunk)
    assert res is not None
    return res

  def decode(self, rows: list[tuple[int, int, int]], logits: bool = False) -> np.ndarray:
    """One batched decode step: rows of (pos, slot, token). Returns each row's greedy next token (or logits)."""
    return self.forward(rows, prompt=False, logits=logits)


def load_tokenizer(root: Path = WEIGHTS):
  from tokenizers import Tokenizer
  return Tokenizer.from_file(str(root / "base/tokenizer.json"))


def chat_prompt(root: Path, prompt: str) -> str:
  import re
  import jinja2
  env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
  env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(ValueError(m))
  source = re.sub(r"{%-?\s*(end)?generation\s*-?%}", "", (root / "base/chat_template.jinja").read_text())
  return env.from_string(source).render(messages=[{"role": "user", "content": prompt}], add_generation_prompt=True,
                                        reasoning_effort="none")


def main():
  import argparse
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--prompt", action="append", help="prompt (repeat for a batch of sequences decoded together)")
  ap.add_argument("--tokens", type=int, default=32)
  ap.add_argument("--chat", action="store_true", help="wrap prompts in the chat template")
  ap.add_argument("--ctx", type=int, default=2048)
  ap.add_argument("--weights", type=Path, default=WEIGHTS)
  ap.add_argument("--device", type=int, default=0)
  ap.add_argument("--tp2", type=int, metavar="PEER", default=None,
                  help="tensor parallel over --device and this TT-Link-connected peer card (examples.inkling_tp)")
  ap.add_argument("--experts", choices=("bfp8", "bfp4"), default="bfp8",
                  help="routed-expert weight format (bfp8 ~ NVFP4 quality; bfp4 halves expert DRAM for more KV slots)")
  ap.add_argument("--prefill-chunk", type=int, default=256, help="tokens per prefill graph launch (256, 512 or 1024)")
  args = ap.parse_args()
  prompts = args.prompt or ["The capital of France is"]
  tok = load_tokenizer(args.weights)
  texts = [chat_prompt(args.weights, p) if args.chat else p for p in prompts]
  ids = [tok.encode(t, add_special_tokens=False).ids for t in texts]
  kw = dict(slots=len(ids), max_ctx=args.ctx, prefill_chunk=args.prefill_chunk, experts=args.experts)
  if args.tp2 is None:
    devs = [bh.Device(args.device)]
    m = Inkling(devs[0], args.weights, **kw)
  else:
    if __package__: from .inkling_tp import InklingTP
    else: from inkling_tp import InklingTP
    devs = [bh.Device(args.device), bh.Device(args.tp2)]
    m = InklingTP(devs, args.weights, **kw)
  t0 = time.time()
  nxt = []
  for s, seq in enumerate(ids):
    nxt.append(int(m.prefill(s, seq)))
  print(f"prefill {sum(map(len, ids))} tokens in {time.time() - t0:.2f}s")
  out = [[t] for t in nxt]
  pos = [len(seq) for seq in ids]
  live = [t != EOS for t in nxt]
  t0, steps = time.time(), 0
  for _ in range(args.tokens - 1):
    rows = [(pos[s], s, out[s][-1]) for s in range(len(ids)) if live[s]]
    if not rows: break
    lg = m.decode(rows)
    steps += 1
    for (p_, s, _), t in zip(rows, lg):
      t = int(t)
      out[s].append(t)
      pos[s] += 1
      live[s] = t != EOS and pos[s] < m.max_ctx
  dt = time.time() - t0
  print(f"decode {steps} steps in {dt:.2f}s ({steps / max(dt, 1e-9):.2f} steps/s, batch {len(ids)})")
  for p, o in zip(prompts, out):
    print(repr(p), "->", repr(tok.decode(o)))
  if args.tp2 is not None: m.close()
  for d in devs: d.close()


if __name__ == "__main__":
  main()
