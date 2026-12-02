"""Inkling 2 Mini inference on Blackhole. Each step processes a 32-row panel containing
consecutive prompt tokens from one sequence or one decode token per active sequence.
The step table supplies position, slot, and token ID for each active row.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import tinybh as bh
from tinybh import Cmp, DRAM, Host, dtypes

# ---- Model constants (Inkling 2 Mini) ----

D = 2304
DT = D // 32            # 72 tiles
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
INTER = 1152
INTER_T = INTER // 32   # 36 tiles
Q_CLIP = 22.627416997969522
R_CLIP = 8.0
GC = 4.0
UC = 25.0
ROUTE_SCALE = 8.0
SOFTCAP = 30.0
EPS = 1e-6
EOS = 200006
RING = (WINDOW + 64) // 32  # sliding KV ring blocks: the window plus a chunk appended ahead (+1 for alignment)
MASK = -30000.0
PLAN_BYTES = 4 + EXPERTS * 4 + 60  # [n_used, ids...] padded to 64 B

TILE_BYTES = {dtypes.bfp4: 576, dtypes.bfp8: 1088, dtypes.bf16: 2048, dtypes.fp32: 4096}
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
                *, panels: int, workers: int):
  """Stage host_table -> DRAM table and gather active token rows directly into tilized [P, 72, 32x32] BF16."""
  meta, row64, tile = bh.l1(32 * 64), bh.l1(64), bh.l1(2048)
  with bh.for_units(panels * DT, workers) as (_, u):
    p, c = u // DT, u % DT
    bh.dma_read(meta, host_table, 32 * 64, ext_off=p * 32 * 64)
    with bh.if_(c.eq(0)):
      bh.dma_write(table, meta, 32 * 64, ext_off=p * 32 * 64, noc=0)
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


def k_mm(x0: DRAM[dtypes.bf16], x1: DRAM[dtypes.bf16], weights: DRAM[dtypes.u8], out: DRAM[dtypes.bf16],
         *, k0: int, k1: int, n: int, group: int, pitch: int, w_dtype: bh.DType, out_dtype: bh.DType, ksplit: int,
         workers: int, depth: int = 4, fid: int | None = None):
  """One 32-row panel [x0 | x1] (K = k0 + k1) @ W -> [N/32] tiles over units (column, K chunk).
  Activations broadcast down each grid column (supporting 138 workers = 13x10 + 1x8); weights stream through a
  compiler-managed prefetch ring. When ksplit > 1, K-split partials reduce directly in L1 via dma_put."""
  kt0, kt, nt = k0 // 32, (k0 + k1) // 32, n // 32
  kgroups = kt // group
  assert kgroups % ksplit == 0 and kt0 % group == 0
  kpg, kg0 = kgroups // ksplit, kt0 // group
  tb, xb = TILE_BYTES[w_dtype], group * 2048
  gb = group * tb
  max_u = (nt * ksplit + workers - 1) // workers
  ob = TILE_BYTES[out_dtype]
  lx, lo = bh.l1(kt * 2048, grid=True), bh.l1(ob, depth=2)
  lpart = bh.l1(max_u * (ksplit - 1) * 4096, grid=True) if ksplit > 1 else None
  lo_f32 = bh.l1(4096) if ksplit > 1 else None
  sf_part = bh.sflag(max_u, grid=True) if ksplit > 1 else None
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
        for g in range(group):
          bh.mvmul_tile(acc, b=(lx, xoff + g * 2048, dtypes.bf16), a=(wring.buf, woff + g * tb, w_dtype), fid=fid)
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


# ---- Kernel 3b: Parallel Block Mix / RMSNorm in three launches (row statistics -> reduce -> apply) ----
# Statistics are row-broadcast FP32 tiles (every column holds the row's value). For nv = nb + 1 vectors x_j (blocks
# b0.. and cur) and nq queries: s < nv: |x_j|^2; then (gram) <x_j, x_k> for j < k; then q . x_j (q-major).

def mix_nstat(nb: int, nq: int, gram: bool) -> int:
  nv = nb + 1
  return nv + (nv * (nv - 1) // 2 if gram else 0) + nq * nv


def k_mix_fused(blocks: DRAM[dtypes.fp32], cur: DRAM[dtypes.fp32], queries: DRAM[dtypes.fp32], gamma: DRAM[dtypes.fp32],
                out: DRAM[dtypes.fp32], normed: DRAM[dtypes.bf16],
                *, nb: int, b0: int, nq: int, has_out: bool, has_normed: bool, has_gamma: bool, gamma_per_q: bool,
                cur_dtype: bh.DType = dtypes.fp32):
  """Single-launch Block Mix / RMSNorm on an 8x9=72-worker grid (1 worker per channel tile): reads x_j[c] ONCE into L1,
  packs all nstat <= 32 row-scalars into 1 FP32 tile for a 1-tile 2D tree all-reduce (~5 us!), then applies softmax/mix/norm."""
  gx, gy = 8, 9
  nv = nb + 1
  gram = has_normed and nq > 0
  npair = nv * (nv - 1) // 2 if gram else 0
  nstat = mix_nstat(nb, nq, gram)
  assert nstat <= 32, f"packed k_mix_fused supports nstat <= 32, got {nstat}"
  nqq = max(nq, 1)
  inv_d, inv_sqrt_d = 1.0 / D, 1.0 / math.sqrt(D)
  cur_tb = TILE_BYTES[cur_dtype]
  lx = bh.l1(nv * 4096)
  lq = bh.l1(nq * 4096) if nq else None
  lg = bh.l1((nqq if gamma_per_q else 1) * 4096) if has_gamma else None
  lst = bh.l1(4096, grid=True)  # 1 packed FP32 tile holding up to 32 row-scalars (col s = stat s)
  lrk = bh.l1(nv * 4096) if nq else None
  lc = bh.l1(nv * 4096) if nq else None
  lo = bh.l1(4096, depth=2) if has_out else None
  ln = bh.l1(2048, depth=2) if has_normed else None

  c = bh.core.x * gy + bh.core.y
  for j in range(nv):
    if j < nb:
      bh.dma_read(lx, blocks, 4096, l1_off=j * 4096, ext_off=((b0 + j) * DT + c) * 4096)
    else:
      bh.dma_read(lx, cur, cur_tb, l1_off=j * 4096, ext_off=c * cur_tb)
  if nq:
    assert lq is not None
    for q in range(nq):
      bh.dma_read(lq, queries, 4096, l1_off=q * 4096, ext_off=(q * DT + c) * 4096)
  if has_gamma:
    assert lg is not None
    for q in range(nqq if gamma_per_q else 1):
      bh.dma_read(lg, gamma, 4096, l1_off=q * 4096, ext_off=(q * DT + c) * 4096)

  def load_x(j: int):
    dt = dtypes.fp32 if j < nb else cur_dtype
    return bh.load(lx, dt, faces=8, off=j * 4096)

  # Pack all nstat row-scalars into 1 FP32 tile -> 1-tile 72-core L1 tree all-reduce
  if nstat == 1:
    xj = load_x(0)
    bh.store(lst, bh.tile_sum(xj * xj), dtypes.fp32)
  else:
    packed = bh.zeros(8)
    s = 0
    for j in range(nv):
      xj = load_x(j)
      bh.col_insert(packed, bh.tile_sum(xj * xj), s); s += 1
    if gram:
      for j in range(nv):
        for k2 in range(j + 1, nv):
          bh.col_insert(packed, bh.tile_sum(load_x(j) * load_x(k2)), s); s += 1
    if nq:
      assert lq is not None
      for q in range(nq):
        for j in range(nv):
          bh.col_insert(packed, bh.tile_sum(bh.load(lq, dtypes.fp32, faces=8, off=q * 4096) * load_x(j)), s); s += 1
    bh.store(lst, packed, dtypes.fp32)
  bh.all_reduce_sum(lst, 1, gx=gx, gy=gy)

  if nq == 0:
    y = load_x(0) * bh.rsqrt(bh.load(lst, dtypes.fp32, faces=8) * inv_d + EPS)
    if has_gamma:
      assert lg is not None
      y = y * bh.load(lg, dtypes.fp32, faces=8)
    if has_out:
      assert lo is not None
      bh.store(lo, y, dtypes.fp32)
      bh.dma_write(out, lo, 4096, ext_off=c * 4096)
    if has_normed:
      assert ln is not None
      bh.store(ln, y, dtypes.bf16)
      bh.dma_write(normed, ln, 2048, ext_off=c * 2048)
    return

  assert lc is not None and lrk is not None
  CO = lambda i: bh.load(lc, dtypes.fp32, faces=8, off=i * 4096)  # noqa: E731
  # Precompute rk = rsqrt(|x_k|^2 / D + EPS) once across all queries
  P = bh.load(lst, dtypes.fp32, faces=8)
  for k2 in range(nv):
    bh.store(lrk, bh.rsqrt(bh.col_bcast(P, k2) * inv_d + EPS), dtypes.fp32, off=k2 * 4096)

  for q in range(nq):
    qbase = nv + npair + q * nv
    P_q = bh.load(lst, dtypes.fp32, faces=8)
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
    if has_out:
      assert lo is not None
      bh.store(lo, o, dtypes.fp32)
      bh.dma_write(out, lo, 4096, ext_off=(q * DT + c) * 4096)
    if has_normed:
      assert ln is not None
      y = o
      if gram:
        P_g = bh.load(lst, dtypes.fp32, faces=8)
        n2 = None
        for k2 in range(nv):
          ck = CO(k2)
          t = ck * ck * bh.col_bcast(P_g, k2)
          n2 = t if n2 is None else n2 + t
        pi = 0
        for a in range(nv):
          for b2 in range(a + 1, nv):
            n2 = n2 + CO(a) * CO(b2) * bh.col_bcast(P_g, nv + pi) * 2.0
            pi += 1
        y = y * bh.rsqrt(n2 * inv_d + EPS)
      if has_gamma:
        assert lg is not None
        y = y * bh.load(lg, dtypes.fp32, faces=8, off=(q if gamma_per_q else 0) * 4096)
      bh.store(ln, y, dtypes.bf16)
      bh.dma_write(normed, ln, 2048, ext_off=(q * DT + c) * 2048)


def _mix_block_to_l1(blocks, cur, queries, *, nb: int, b0: int, nq: int, c, cur_dtype=dtypes.fp32, gx: int = 8, gy: int = 9):
  """Shared 72-core L1-resident block mix helper: returns (lo_h [nq*4096 FP32], lhr [nq*2048 BF16]) in L1 with zero DRAM writes."""
  nv = nb + 1
  npair = nv * (nv - 1) // 2
  nstat = mix_nstat(nb, nq, True)
  assert nstat <= 32
  inv_d, inv_sqrt_d = 1.0 / D, 1.0 / math.sqrt(D)
  cur_tb = TILE_BYTES[cur_dtype]
  lx = bh.l1(nv * 4096)
  lq = bh.l1(nq * 4096)
  lst = bh.l1(4096, grid=True)
  lrk = bh.l1(nv * 4096)
  lc = bh.l1(nv * 4096)
  lo_h = bh.l1(nq * 4096)
  lhr = bh.l1(nq * 2048)

  for j in range(nv):
    if j < nb:
      bh.dma_read(lx, blocks, 4096, l1_off=j * 4096, ext_off=((b0 + j) * DT + c) * 4096)
    else:
      bh.dma_read(lx, cur, cur_tb, l1_off=j * 4096, ext_off=c * cur_tb)
  for q in range(nq):
    bh.dma_read(lq, queries, 4096, l1_off=q * 4096, ext_off=(q * DT + c) * 4096)

  def load_x(j: int):
    return bh.load(lx, dtypes.fp32 if j < nb else cur_dtype, faces=8, off=j * 4096)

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
  bh.store(lst, packed, dtypes.fp32)
  bh.all_reduce_sum(lst, 1, gx=gx, gy=gy)

  CO = lambda i: bh.load(lc, dtypes.fp32, faces=8, off=i * 4096)  # noqa: E731
  P = bh.load(lst, dtypes.fp32, faces=8)
  for k2 in range(nv):
    bh.store(lrk, bh.rsqrt(bh.col_bcast(P, k2) * inv_d + EPS), dtypes.fp32, off=k2 * 4096)

  for q in range(nq):
    qbase = nv + npair + q * nv
    P_q = bh.load(lst, dtypes.fp32, faces=8)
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
    bh.store(lo_h, o, dtypes.fp32, off=q * 4096)
    P_g = bh.load(lst, dtypes.fp32, faces=8)
    n2 = None
    for k2 in range(nv):
      ck = CO(k2)
      t = ck * ck * bh.col_bcast(P_g, k2)
      n2 = t if n2 is None else n2 + t
    pi = 0
    for a in range(nv):
      for b2 in range(a + 1, nv):
        n2 = n2 + CO(a) * CO(b2) * bh.col_bcast(P_g, nv + pi) * 2.0
        pi += 1
    bh.store(lhr, bh.load(lo_h, dtypes.fp32, faces=8, off=q * 4096) * bh.rsqrt(n2 * inv_d + EPS), dtypes.bf16, off=q * 2048)
  return lo_h, lhr


def k_attn_mix_gate(blocks: DRAM[dtypes.fp32], cur: DRAM[dtypes.fp32], queries: DRAM[dtypes.fp32], gamma: DRAM[dtypes.fp32],
                    msgs: DRAM[dtypes.fp32], msgn: DRAM[dtypes.bf16], gate_w: DRAM[dtypes.bf16], normed: DRAM[dtypes.bf16],
                    *, nb: int, b0: int, nq: int, mi0: int):
  """Single-launch loop-pass attention input: mix(nb, nq) -> 3 message gates (batched 6-tile all-reduce) ->
  3 RMSNorms (packed 1-tile all-reduce) -> BF16 hn[0..2]. Replaces 10 separate launches on every loop pass!"""
  gx, gy = 8, 9
  inv_d = 1.0 / D
  c = bh.core.x * gy + bh.core.y
  lo_h, lhr = _mix_block_to_l1(blocks, cur, queries, nb=nb, b0=b0, nq=nq, c=c, gx=gx, gy=gy)

  lm, lmr, lwg = bh.l1(3 * 4096), bh.l1(3 * 2048), bh.l1(3 * 8 * 2048)
  lg_f32, lg_b16 = bh.l1(6 * 4096, grid=True), bh.l1(6 * 2048)
  lgated, lst_rms = bh.l1(3 * 4096), bh.l1(4096, grid=True)
  lgamma = bh.l1((3 if nq > 1 else 1) * 4096)
  ln = bh.l1(2048, depth=2)

  for g_i in range(3):
    bh.dma_read(lm, msgs, 4096, l1_off=g_i * 4096, ext_off=((mi0 + g_i) * DT + c) * 4096)
    bh.dma_read(lmr, msgn, 2048, l1_off=g_i * 2048, ext_off=((mi0 + g_i) * DT + c) * 2048)
    bh.dma_read(lwg, gate_w, 8 * 2048, l1_off=g_i * 8 * 2048, ext_off=(g_i * DT + c) * 8 * 2048)
  for q in range(3 if nq > 1 else 1):
    bh.dma_read(lgamma, gamma, 4096, l1_off=q * 4096, ext_off=(q * DT + c) * 4096)

  # Batched 3x gate_down -> ONE 6-tile L1 all-reduce
  for g_i in range(3):
    hsrc = 0 if nq == 1 else g_i
    wbase = g_i * 8 * 2048
    g0, g1 = bh.zeros(8), bh.zeros(8)
    bh.mvmul_tile(g0, b=(lhr, hsrc * 2048, dtypes.bf16), a=(lwg, wbase + 0 * 2048, dtypes.bf16), fid=FID_BF16, keep_b=True)
    bh.mvmul_tile(g1, a=(lwg, wbase + 1 * 2048, dtypes.bf16), fid=FID_BF16)
    bh.mvmul_tile(g0, b=(lmr, g_i * 2048, dtypes.bf16), a=(lwg, wbase + 2 * 2048, dtypes.bf16), fid=FID_BF16, keep_b=True)
    bh.mvmul_tile(g1, a=(lwg, wbase + 3 * 2048, dtypes.bf16), fid=FID_BF16)
    bh.store(lg_f32, g0, dtypes.fp32, off=(g_i * 2) * 4096)
    bh.store(lg_f32, g1, dtypes.fp32, off=(g_i * 2 + 1) * 4096)
  bh.all_reduce_sum(lg_f32, 6, gx=gx, gy=gy)

  for t in range(6):
    bh.store(lg_b16, bh.load(lg_f32, dtypes.fp32, faces=8, off=t * 4096), dtypes.bf16, off=t * 2048)

  # 3x forget/gain + packed 1-tile RMS all-reduce
  packed = bh.zeros(8)
  for g_i in range(3):
    hsrc = 0 if nq == 1 else g_i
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
  for g_i in range(3):
    r_inv = bh.rsqrt(bh.col_bcast(P, g_i) * inv_d + EPS)
    y = bh.load(lgated, dtypes.fp32, faces=8, off=g_i * 4096) * r_inv * bh.load(lgamma, dtypes.fp32, faces=8, off=(0 if nq == 1 else g_i) * 4096)
    bh.store(ln, y, dtypes.bf16)
    bh.dma_write(normed, ln, 2048, ext_off=(g_i * DT + c) * 2048)


def k_mlp_mix_router(blocks: DRAM[dtypes.fp32], cur: DRAM[dtypes.fp32], queries: DRAM[dtypes.fp32], gamma: DRAM[dtypes.fp32],
                     msgs: DRAM[dtypes.fp32], msgn: DRAM[dtypes.bf16], gate_w: DRAM[dtypes.bf16],
                     router_w: DRAM[dtypes.bf16], router_bias: DRAM[dtypes.fp32], table: DRAM[dtypes.u32],
                     normed: DRAM[dtypes.bf16], wn: DRAM[dtypes.bf16], plan: DRAM[dtypes.u32],
                     *, nb: int, b0: int, has_gate: bool, mi: int = 0):
  """Single-launch MLP entry: mix(nb, nq=1) -> optional message gate + RMSNorm -> BF16 hm -> router matmul
  (4-tile L1 all-reduce) -> active-row parallel top-8 -> core-0 moe_plan + wn. Replaces 4-7 launches!"""
  gx, gy = 8, 9
  et = EXPERTS // 32
  inv_d = 1.0 / D
  c = bh.core.x * gy + bh.core.y
  lo_h, lhr = _mix_block_to_l1(blocks, cur, queries, nb=nb, b0=b0, nq=1, c=c, gx=gx, gy=gy)

  lgamma, lhm, lwr = bh.l1(4096), bh.l1(2048), bh.l1(et * 2048)
  lrlog = bh.l1(et * 4096, grid=True)
  bh.dma_read(lgamma, gamma, 4096, ext_off=c * 4096)
  bh.dma_read(lwr, router_w, et * 2048, ext_off=c * et * 2048)

  if has_gate:
    lm, lmr, lwg = bh.l1(4096), bh.l1(2048), bh.l1(8 * 2048)
    lg_f32, lg_b16, lst_rms = bh.l1(2 * 4096, grid=True), bh.l1(2 * 2048), bh.l1(4096, grid=True)
    bh.dma_read(lm, msgs, 4096, ext_off=(mi * DT + c) * 4096)
    bh.dma_read(lmr, msgn, 2048, ext_off=(mi * DT + c) * 2048)
    bh.dma_read(lwg, gate_w, 8 * 2048, ext_off=c * 8 * 2048)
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
    bh.store(lo_h, y, dtypes.fp32)
    bh.store(lst_rms, bh.tile_sum(y * y), dtypes.fp32)
    bh.all_reduce_sum(lst_rms, 1, gx=gx, gy=gy)
    hm_d = bh.load(lo_h, dtypes.fp32, faces=8) * bh.rsqrt(bh.load(lst_rms, dtypes.fp32, faces=8) * inv_d + EPS) * bh.load(lgamma, dtypes.fp32, faces=8)
  else:
    hm_d = bh.load(lhr, dtypes.bf16, faces=8) * bh.load(lgamma, dtypes.fp32, faces=8)

  bh.store(lhm, hm_d, dtypes.bf16)
  bh.dma_write(normed, lhm, 2048, ext_off=c * 2048)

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
  keys, orow = bh.l1(EXPERTS * 4), bh.l1(64)
  lsel = bh.l1(2048, grid=True)
  sf_topk = bh.sflag(grid=True)
  wf, used, lplan, lwn_o = bh.l1(et * 2048), bh.l1(EXPERTS * 4), bh.l1(PLAN_BYTES), bh.l1(2048, depth=2)

  with bh.if_(c.lt(32)):
    bh.dma_read(meta, table, 2048)
    with bh.if_(bh.sld(meta, c * 64 + 4)):
      bh.dma_read(lbias, router_bias, et * 4096)
      for t in range(et):
        sg = bh.sigmoid(bh.load(lrlog, dtypes.fp32, faces=8, off=t * 4096))
        bh.store(ls, sg, dtypes.fp32, off=t * 4096)
        bh.store(lsb, sg + bh.load(lbias, dtypes.fp32, faces=8, off=t * 4096), dtypes.fp32, off=t * 4096)
      with bh.loop(0, EXPERTS) as e:
        fb = bh.sld(lsb, bh.tile_elem_off(c, e, dtypes.fp32))
        bh.sst(keys, e * 4, fb ^ ((0 - (fb >> 31)) & 0x7FFFFFFF))
      with bh.loop(0, TOP_K) as kk:
        bk, be = bh.var(0x80000000), bh.var(0)
        with bh.loop(0, EXPERTS) as e:
          key = bh.sld(keys, e * 4)
          with bh.if_(bk.lt(key)):
            bk.set(key); be.set(e)
        bh.sst(keys, be * 4, 0x80000000)
        bh.sst(orow, kk * 4, be)
        bh.sst(orow, 32 + kk * 4, bh.sld(ls, bh.tile_elem_off(c, be, dtypes.fp32)))
      with bh.if_(c.gt(0)) as is_rem:
        bh.dma_put(lsel, orow, (0, 0), 64, flag=sf_topk, dst_off=c * 64, noc=0)
      with bh.else_(is_rem):
        with bh.loop(0, 16) as w_i:
          bh.sst(lsel, w_i * 4, bh.sld(orow, w_i * 4))

  with bh.if_(c.eq(0)):
    n_rem = bh.var(0)
    with bh.loop(1, 32) as r_i:
      with bh.if_(bh.sld(meta, r_i * 64 + 4)):
        n_rem.set(n_rem + 1)
    # Zero wf via TRISC2 (~0.2 us vs 2048 BRISC stores!) while waiting on remote top-k results
    z0 = bh.zeros(8)
    for t in range(et):
      bh.store(wf, z0, dtypes.bf16, off=t * 2048)
    zero_l1(used, EXPERTS * 4)
    bh.wait(sf_topk, n_rem, role="brisc")
    with bh.loop(0, 32) as r_i:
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
    bh.dma_write(plan, lplan, PLAN_BYTES, noc=0)
    rs = bh.load(wf, dtypes.bf16, faces=8, off=0)
    for t in range(1, et):
      rs += bh.load(wf, dtypes.bf16, faces=8, off=t * 2048)
    f_sc = bh.rcp(bh.tile_sum(rs) + 1e-20) * ROUTE_SCALE
    for t in range(et):
      bh.store(lwn_o, bh.load(wf, dtypes.bf16, faces=8, off=t * 2048) * f_sc, dtypes.bf16)
      bh.dma_write(wn, lwn_o, 2048, ext_off=t * 2048)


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


def k_argmax(logits: DRAM[dtypes.bf16], table: DRAM[dtypes.u32], out: Host[dtypes.u32], *, nt: int, vocab: int, workers: int):
  """out[core, r] = (best signed-comparable key, column) of row r over this core's column tiles."""
  meta, tile, best = bh.l1(2048), bh.l1(2048), bh.l1(256)
  bh.dma_read(meta, table, 2048)
  with bh.loop(0, 32) as r:
    bh.sst(best, r * 8, 0x80000000)
    bh.sst(best, r * 8 + 4, 0)
  with bh.for_units(nt, workers) as (_, ct):
    bh.dma_read(tile, logits, 2048, ext_off=ct * 2048)
    with bh.loop(0, 32) as r:
      with bh.if_(bh.sld(meta, r * 64 + 4)):
        rb = bh.tile_row_off(r)
        bk, bi = bh.var(bh.sld(best, r * 8)), bh.var(bh.sld(best, r * 8 + 4))
        with bh.loop(0, 32) as col:
          e = ct * 32 + col
          with bh.if_(e.lt(vocab)):
            v = bh.sld16(tile, rb + (col >> 4) * 512 + (col & 15) * 2) << 16
            key = v ^ ((0 - (v >> 31)) & 0x7FFFFFFF)
            with bh.if_(bk.lt(key)):
              bk.set(key); bi.set(e)
        bh.sst(best, r * 8, bk)
        bh.sst(best, r * 8 + 4, bi)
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
        with bh.loop(0, 8) as w:
          bh.sst(row64, w * 4, bh.sld(ly, src + w * 4))
          bh.sst(row64, 32 + w * 4, bh.sld(ly, src + 512 + w * 4))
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


def _conv_epilogue(acc, col, ly, llag, ltap, lres, row64, lo_f32, meta,
                   taps, history, residual, out, *, ct: int, resid: bool, prompt: bool, norm: float):
  """Fused causal 4-tap depthwise conv + history update + optional FP32 residual add on one output tile `acc`."""
  dy = bh.rnd_bf16(acc)
  bh.store(ly, dy, dtypes.bf16)
  with bh.loop(0, 4) as l:
    bh.dma_read(ltap, taps, 2048, l1_off=l * 2048, ext_off=(l * ct + col) * 2048)
  if resid:
    assert lres is not None
    bh.dma_read(lres, residual, 4096, ext_off=col * 4096)

  def from_history(dst_off, slot, pos, lag):
    with bh.if_(pos.ge(lag)) as ok:
      bh.dma_read(row64, history, 64, ext_off=((slot * 4 + ((pos - lag) & 3)) * ct + col) * 64)
      with bh.loop(0, 8) as w:
        bh.sst(llag, dst_off + w * 4, bh.sld(row64, w * 4))
        bh.sst(llag, dst_off + 512 + w * 4, bh.sld(row64, 32 + w * 4))
    with bh.else_(ok):
      zero_row16(llag, dst_off)

  with bh.loop(0, 32) as lr:
    with bh.if_(bh.sld(meta, lr * 64 + 4)):
      dst = bh.tile_row_off(lr)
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

  n_chunk = bh.sld(meta, 16)
  with bh.loop(0, 32) as lr:
    commit = bh.sld(meta, lr * 64 + 4)
    if prompt:
      commit = commit & (lr + 4).ge(n_chunk)
    with bh.if_(commit):
      pos, slot = bh.sld(meta, lr * 64), bh.sld(meta, lr * 64 + 8)
      src = bh.tile_row_off(lr)
      with bh.loop(0, 8) as w:
        bh.sst(row64, w * 4, bh.sld(ly, src + w * 4))
        bh.sst(row64, 32 + w * 4, bh.sld(ly, src + 512 + w * 4))
      bh.dma_write(history, row64, 64, ext_off=((slot * 4 + (pos & 3)) * ct + col) * 64, noc=0)

  res = dy + dy * bh.load(ltap, dtypes.bf16, faces=8, off=0)
  for l in range(1, 4):
    res += bh.load(llag, dtypes.bf16, faces=8, off=(l - 1) * 2048) * bh.load(ltap, dtypes.bf16, faces=8, off=l * 2048)
  res = res * norm
  if resid:
    assert lres is not None
    res += bh.load(lres, dtypes.fp32, faces=8)
  bh.store(lo_f32, res, dtypes.fp32)
  bh.dma_write(out, lo_f32, 4096, ext_off=col * 4096)


def k_mm_conv_res(x0: DRAM[dtypes.bf16], weights: DRAM[dtypes.u8], taps: DRAM[dtypes.bf16],
                  history: DRAM[dtypes.bf16], residual: DRAM[dtypes.fp32], table: DRAM[dtypes.u32],
                  out: DRAM[dtypes.fp32],
                  *, k0: int, n: int, group: int, pitch: int, w_dtype: bh.DType,
                  resid: bool, prompt: bool, norm: float, workers: int, depth: int = 4, fid: int | None = None):
  """Fused matmul + 4-tap depthwise conv + history update + optional FP32 residual add (for mm:o + attn_sconv)."""
  kt, nt = k0 // 32, n // 32
  kgroups = kt // group
  tb, xb = TILE_BYTES[w_dtype], group * 2048
  gb = group * tb
  lx = bh.l1(kt * 2048, grid=True)
  meta, row64, ly = bh.l1(2048), bh.l1(64), bh.l1(2048)
  llag, ltap = bh.l1(3 * 2048), bh.l1(4 * 2048)
  lres = bh.l1(4096) if resid else None
  lo_f32 = bh.l1(4096, depth=2)
  units = (nt + workers - 1 - bh.core.id) // workers

  def issue_w(i, lw, l1_off, tid):
    u = bh.core.id + (i // kgroups) * workers
    ext = ((i % kgroups) * pitch + u) * gb
    bh.dma_read(lw, weights, gb, l1_off=l1_off, ext_off=ext, tid=tid)

  wring = bh.prefetch_ring(gb, units * kgroups, issue_w, depth=depth)
  xbcast = bh.column_bcast(lx, kgroups, xb, lambda g, b, o, t: bh.dma_read(b, x0, xb, l1_off=o, ext_off=g * xb, tid=t),
                           rows=MM_ROWS, depth=MM_XDEPTH, workers=workers)
  bh.dma_read(meta, table, 2048)
  with bh.for_units(nt, workers) as (j, col):
    acc = bh.zeros(8)
    with bh.loop(0, kgroups) as kg:
      with wring.step(j * kgroups + kg) as woff:
        xbcast.wait(kg)
        xoff = kg * xb
        for g in range(group):
          bh.mvmul_tile(acc, b=(lx, xoff + g * 2048, dtypes.bf16), a=(wring.buf, woff + g * tb, w_dtype), fid=fid)
    _conv_epilogue(acc, col, ly, llag, ltap, lres, row64, lo_f32, meta, taps, history, residual, out,
                   ct=nt, resid=resid, prompt=prompt, norm=norm)


def k_q_headnorm(x0: DRAM[dtypes.bf16], weights: DRAM[dtypes.u8], q_scale: DRAM[dtypes.bf16], r_scale: DRAM[dtypes.bf16],
                 q_out: DRAM[dtypes.bf16], rv_out: DRAM[dtypes.bf16], qp_out: DRAM[dtypes.bf16], tau: Host[dtypes.fp32],
                 *, k0: int, n: int, group: int, pitch: int, w_dtype: bh.DType, workers: int,
                 depth: int = 4, fid: int | None = None, use_tau: bool = False):
  """Fused mm:q + headnorm(q) + headnorm(rv): replaces 3 launches and drops DRAM round-trips for Q and R.
  use_tau: scale each row's clipped q and rv by its log-scaling temperature (host tile `tau`, positions >= n_floor)."""
  kt, nt = k0 // 32, n // 32
  kgroups = kt // group
  tb, xb = TILE_BYTES[w_dtype], group * 2048
  gb = group * tb
  assert workers >= H * HT  # cols 0..95 all run on unit j=0 on cores 0..95
  lx = bh.l1(kt * 2048, grid=True)
  lq_peer = bh.l1(3 * 2048, grid=True)
  sf_q = bh.sflag(grid=True)
  lqs = bh.l1(HT * 2048)
  lrs = bh.l1(2048)
  lo = bh.l1(2048, depth=2)
  lo_q = bh.l1(HT * 2048)
  lq_tmp = bh.l1(2048)
  ltau = bh.l1(4096) if use_tau else None
  units = (nt + workers - 1 - bh.core.id) // workers

  def issue_w(i, lw, l1_off, tid):
    u = bh.core.id + (i // kgroups) * workers
    ext = ((i % kgroups) * pitch + u) * gb
    bh.dma_read(lw, weights, gb, l1_off=l1_off, ext_off=ext, tid=tid)

  wring = bh.prefetch_ring(gb, units * kgroups, issue_w, depth=depth)
  xbcast = bh.column_bcast(lx, kgroups, xb, lambda g, b, o, t: bh.dma_read(b, x0, xb, l1_off=o, ext_off=g * xb, tid=t),
                           rows=MM_ROWS, depth=MM_XDEPTH, workers=workers)
  with bh.for_units(nt, workers) as (j, col):
    acc = bh.zeros(8)
    with bh.loop(0, kgroups) as kg:
      with wring.step(j * kgroups + kg) as woff:
        xbcast.wait(kg)
        xoff = kg * xb
        for g in range(group):
          bh.mvmul_tile(acc, b=(lx, xoff + g * 2048, dtypes.bf16), a=(wring.buf, woff + g * tb, w_dtype), fid=fid)
    with bh.if_(col.lt(H * HT)) as is_q:
      t = col & 3
      with bh.if_(t.eq(0)) as is_lead:
        bh.dma_read(lqs, q_scale, HT * 2048, ext_off=col * 2048)
        bh.wait(sf_q, 3, role="trisc0")
        d0 = bh.rnd_bf16(acc) * bh.load(lqs, dtypes.bf16, faces=8, off=0)
        d1 = bh.load(lq_peer, dtypes.bf16, faces=8, off=0) * bh.load(lqs, dtypes.bf16, faces=8, off=2048)
        d2 = bh.load(lq_peer, dtypes.bf16, faces=8, off=2048) * bh.load(lqs, dtypes.bf16, faces=8, off=4096)
        d3 = bh.load(lq_peer, dtypes.bf16, faces=8, off=4096) * bh.load(lqs, dtypes.bf16, faces=8, off=6144)
        sq = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
        f = bh.minimum(Q_CLIP * bh.rcp(bh.sqrt(bh.tile_sum(sq) + 1e-30) + EPS), 1.0) * (1.0 / math.sqrt(HD))
        if ltau is not None:
          bh.dma_read(ltau, tau, 4096)
          f = f * bh.load(ltau, dtypes.fp32, faces=8)
        for ti, di in enumerate((d0, d1, d2, d3)):
          bh.store(lo_q, di * f, dtypes.bf16, off=ti * 2048)
        bh.dma_write(q_out, lo_q, HT * 2048, ext_off=col * 2048)
      with bh.else_(is_lead):
        bh.store(lq_tmp, acc, dtypes.bf16)
        lead = col - t
        bh.dma_put(lq_peer, lq_tmp, (lead // MM_ROWS, lead % MM_ROWS), 2048, flag=sf_q, dst_off=(t - 1) * 2048, noc=0)
    with bh.else_(is_q):
      with bh.if_(col.ge(192) & col.lt(204)) as is_r:
        rh = col - 192
        bh.dma_read(lrs, r_scale, 2048, ext_off=rh * 2048)
        d = bh.rnd_bf16(acc) * bh.load(lrs, dtypes.bf16, faces=8)
        f = bh.minimum(R_CLIP * bh.rcp(bh.sqrt(bh.face_sum(d * d) + 1e-30) + EPS), 1.0)
        if ltau is not None:
          bh.dma_read(ltau, tau, 4096)
          f = f * bh.load(ltau, dtypes.fp32, faces=8)
        bh.store(lo, d * f, dtypes.bf16)
        bh.dma_write(rv_out, lo, 2048, ext_off=rh * 2048)
      with bh.else_(is_r):
        bh.store(lo, acc, dtypes.bf16)
        bh.dma_write(qp_out, lo, 2048, ext_off=col * 2048)


def k_kv_fused(x0: DRAM[dtypes.bf16], weights: DRAM[dtypes.u8], taps: DRAM[dtypes.bf16], history: DRAM[dtypes.bf16],
               sel: DRAM[dtypes.bf16], table: DRAM[dtypes.u32], cache_out: DRAM[dtypes.bf16],
               *, k0: int, n: int, group: int, pitch: int, w_dtype: bh.DType, mode: str, nblk: int,
               prompt: bool, dyn: bool, norm: float, workers: int, ksplit: int = 3, depth: int = 4, fid: int | None = None):
  """Fused mm(k/v) + 4-tap sconv (with optional dyn) + headnorm (clip/rms) + KV cache write. Replaces 3 launches!"""
  kt, nt = k0 // 32, n // 32
  kgroups = kt // group
  assert kgroups % ksplit == 0 and nt * ksplit <= workers
  kpg = kgroups // ksplit
  tb, xb = TILE_BYTES[w_dtype], group * 2048
  gb = group * tb
  lx = bh.l1(kt * 2048, grid=True)
  lpart = bh.l1((ksplit - 1) * 4096, grid=True)
  lo_part = bh.l1(4096)
  sf_part = bh.sflag(grid=True)
  ldyn = bh.l1(2048, grid=True) if dyn else None
  sf_dyn = bh.sflag(grid=True) if dyn else None
  lcv_peer = bh.l1(3 * 2048, grid=True)
  lcv_tmp = bh.l1(2048)
  sf_hn = bh.sflag(grid=True)
  meta, row64, ly = bh.l1(2048), bh.l1(64), bh.l1(2048)
  llag, ltap = bh.l1(3 * 2048), bh.l1(4 * 2048)
  lsel = bh.l1(4 * 2048) if dyn else None
  lo_kv = bh.l1(HT * 2048)

  col, ks = bh.core.id // ksplit, bh.core.id % ksplit
  active_u = bh.core.id.lt(nt * ksplit)
  units = active_u

  def issue_w(i, lw, l1_off, tid):
    ext = ((ks * kpg + i) * pitch + col) * gb
    bh.dma_read(lw, weights, gb, l1_off=l1_off, ext_off=ext, tid=tid)

  wring = bh.prefetch_ring(gb, units * kpg, issue_w, depth=depth)
  xbcast = bh.column_bcast(lx, kgroups, xb, lambda g, b, o, t: bh.dma_read(b, x0, xb, l1_off=o, ext_off=g * xb, tid=t),
                           rows=MM_ROWS, depth=MM_XDEPTH, workers=workers)
  with bh.if_(ks.eq(0) & col.lt(32)):
    bh.dma_read(meta, table, 2048)

  with bh.if_(active_u):
    acc = bh.zeros(8)
    with bh.loop(0, kpg) as kg:
      with wring.step(kg) as woff:
        xbcast.wait(ks * kpg + kg)
        xoff = (ks * kpg + kg) * xb
        for g in range(group):
          bh.mvmul_tile(acc, b=(lx, xoff + g * 2048, dtypes.bf16), a=(wring.buf, woff + g * tb, w_dtype), fid=fid)
    with bh.if_(ks.eq(0)) as is_lead:
      bh.wait(sf_part, ksplit - 1, role="trisc0")
      with bh.loop(0, ksplit - 1) as p:
        acc += bh.load(lpart, dtypes.fp32, faces=8, off=p * 4096)
      if dyn:
        assert ldyn is not None and sf_dyn is not None
        with bh.if_(col.eq(32)):
          bh.store(ldyn, acc, dtypes.bf16)
          bh.sync_set(sf_dyn, 1, role="trisc2")
          bh.wait(sf_dyn, 1, role="brisc")
          # Broadcast dyn tile from core (9,6) to all 100 workers (split at x=6/7 DRAM cols)
          bh.dma_mcast(ldyn, ldyn, bh.Rect(0, 0, 6, 9), 2048, sf_dyn, 2, noc=0, include_self=False)
          bh.dma_mcast(ldyn, ldyn, bh.Rect(7, 0, 9, 9), 2048, sf_dyn, 2, noc=0, include_self=False)
          bh.sync_set(sf_dyn, 2, role="brisc")
      with bh.if_(col.lt(32)):
        dy = bh.rnd_bf16(acc)
        bh.store(ly, dy, dtypes.bf16)
        with bh.loop(0, 4) as l:
          bh.dma_read(ltap, taps, 2048, l1_off=l * 2048, ext_off=(l * 32 + col) * 2048)
        if dyn:
          assert lsel is not None and sf_dyn is not None
          bh.dma_read(lsel, sel, 4 * 2048, ext_off=(col >> 2) * 4 * 2048)
          bh.wait(sf_dyn, 2, role="trisc0")

        def from_history(dst_off, slot, pos, lag):
          with bh.if_(pos.ge(lag)) as ok:
            bh.dma_read(row64, history, 64, ext_off=((slot * 4 + ((pos - lag) & 3)) * 32 + col) * 64)
            with bh.loop(0, 8) as w:
              bh.sst(llag, dst_off + w * 4, bh.sld(row64, w * 4))
              bh.sst(llag, dst_off + 512 + w * 4, bh.sld(row64, 32 + w * 4))
          with bh.else_(ok):
            zero_row16(llag, dst_off)

        with bh.loop(0, 32) as lr:
          with bh.if_(bh.sld(meta, lr * 64 + 4)):
            dst = bh.tile_row_off(lr)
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

        n_chunk = bh.sld(meta, 16)
        with bh.loop(0, 32) as lr:
          commit = bh.sld(meta, lr * 64 + 4)
          if prompt:
            commit = commit & (lr + 4).ge(n_chunk)
          with bh.if_(commit):
            pos, slot = bh.sld(meta, lr * 64), bh.sld(meta, lr * 64 + 8)
            src = bh.tile_row_off(lr)
            with bh.loop(0, 8) as w:
              bh.sst(row64, w * 4, bh.sld(ly, src + w * 4))
              bh.sst(row64, 32 + w * 4, bh.sld(ly, src + 512 + w * 4))
            bh.dma_write(history, row64, 64, ext_off=((slot * 4 + (pos & 3)) * 32 + col) * 64, noc=0)

        def tap_val(l):
          tv = bh.load(ltap, dtypes.bf16, faces=8, off=l * 2048)
          if not dyn: return tv
          assert ldyn is not None and lsel is not None
          dd = bh.zeros(8)
          bh.mvmul_tile(dd, b=(ldyn, 0, dtypes.bf16), a=(lsel, l * 2048, dtypes.bf16), fid=4)
          return tv + dd

        cv = dy + dy * tap_val(0)
        for l in range(1, 4):
          cv += bh.load(llag, dtypes.bf16, faces=8, off=(l - 1) * 2048) * tap_val(l)
        cv = cv * norm
        h, t = col >> 2, col & 3
        with bh.if_(t.eq(0)) as is_hlead:
          bh.wait(sf_hn, 3, role="trisc0")
          d0 = bh.rnd_bf16(cv)
          d1 = bh.load(lcv_peer, dtypes.bf16, faces=8, off=0)
          d2 = bh.load(lcv_peer, dtypes.bf16, faces=8, off=2048)
          d3 = bh.load(lcv_peer, dtypes.bf16, faces=8, off=4096)
          sq = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
          tot = bh.tile_sum(sq)
          if mode == "clip":
            f = bh.minimum(Q_CLIP * bh.rcp(bh.sqrt(tot + 1e-30) + EPS), 1.0)
          else:
            f = bh.rsqrt(tot * (1.0 / (32 * HT)) + EPS)
          for ti, di in enumerate((d0, d1, d2, d3)):
            bh.store(lo_kv, di * f, dtypes.bf16, off=ti * 2048)
          pos0, slot0 = bh.sld(meta, 0), bh.sld(meta, 8)
          if prompt:
            with bh.if_(n_chunk.eq(32) & (pos0 & 31).eq(0)) as bulk:
              base = ((slot0 * nblk + (pos0 >> 5) % nblk) * KV + h) * HT * 2048
              bh.dma_write(cache_out, lo_kv, HT * 2048, ext_off=base, noc=0)
            with bh.else_(bulk):
              with bh.loop(0, 32) as r:
                with bh.if_(bh.sld(meta, r * 64 + 4)):
                  pos, slot = bh.sld(meta, r * 64), bh.sld(meta, r * 64 + 8)
                  base = ((slot * nblk + (pos >> 5) % nblk) * KV + h) * HT * 2048
                  with bh.loop(0, HT) as ti:
                    for fc in (0, 512):
                      bh.dma_write(cache_out, lo_kv, 32, l1_off=ti * 2048 + bh.tile_row_off(r) + fc,
                                   ext_off=base + ti * 2048 + bh.tile_row_off(pos & 31) + fc, noc=0)
          else:
            with bh.loop(0, 32) as r:
              with bh.if_(bh.sld(meta, r * 64 + 4)):
                pos, slot = bh.sld(meta, r * 64), bh.sld(meta, r * 64 + 8)
                base = ((slot * nblk + (pos >> 5) % nblk) * KV + h) * HT * 2048
                with bh.loop(0, HT) as ti:
                  for fc in (0, 512):
                    bh.dma_write(cache_out, lo_kv, 32, l1_off=ti * 2048 + bh.tile_row_off(r) + fc,
                                 ext_off=base + ti * 2048 + bh.tile_row_off(pos & 31) + fc, noc=0)
        with bh.else_(is_hlead):
          bh.store(lcv_tmp, cv, dtypes.bf16)
          h_lead = (h * 4) * ksplit
          bh.dma_put(lcv_peer, lcv_tmp, (h_lead // MM_ROWS, h_lead % MM_ROWS), 2048, flag=sf_hn,
                     dst_off=(t - 1) * 2048, noc=0)
    with bh.else_(is_lead):
      bh.store(lo_part, acc, dtypes.fp32)
      u0 = col * ksplit
      bh.dma_put(lpart, lo_part, (u0 // MM_ROWS, u0 % MM_ROWS), 4096, flag=sf_part, dst_off=(ks - 1) * 4096, noc=0)
  if dyn:
    assert sf_dyn is not None
    bh.wait(sf_dyn, 2, role="brisc")


def k_attention_fused(q: DRAM[dtypes.bf16], rv: DRAM[dtypes.bf16], qp: DRAM[dtypes.bf16], kcache: DRAM[dtypes.bf16],
                      vcache: DRAM[dtypes.bf16], rps: DRAM[dtypes.bf16], table: DRAM[dtypes.u32], out: DRAM[dtypes.bf16],
                      *, nblk: int, sliding: bool, sink_tile: int, gate_t0: int, workers: int):
  """Single-pass online FlashAttention + fused sigmoid(gate) epilogue writing directly to ao [H*HT, 1024]."""
  kvb = HT * 2048
  meta, half = bh.l1(2048), bh.l1(1024)
  lq, lgate, lr, lsk = bh.l1(kvb), bh.l1(kvb), bh.l1(2048), bh.l1(2048)
  lk, lv, lb = bh.l1(kvb, depth=2), bh.l1(kvb, depth=2), bh.l1(2048, depth=2)
  lm, ll, lp = bh.l1(4096), bh.l1(4096), bh.l1(2048, depth=2)
  lo = bh.l1(kvb)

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
          bh.dma_read(half, qp, 1024, ext_off=(gate_t0 + h * HT + t) * 2048 + rh)
          copy_row16(lgate, t * 2048 + i * 32, half, rw)
        bh.dma_read(half, rv, 1024, ext_off=(h >> 1) * 2048 + rh)
        with bh.loop(0, 8) as w:
          bh.sst(lr, i * 32 + w * 4, bh.sld(half, (h & 1) * 512 + rw + w * 4))
          bh.sst(lr, 512 + i * 32 + w * 4, 0)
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

      bh.store(lm, bh.load(lsk, dtypes.bf16, faces=8), dtypes.fp32)
      bh.store(ll, bh.vimm(1.0, 8), dtypes.fp32)
      O = [bh.zeros(8) for _ in range(HT)]
      with bh.loop(0, nb) as b:
        B = b_lo + b
        mi = b_hi - B
        mc = mi + (33 - mi) * mi.gt(33)
        kv_off = ((slot * nblk + B % nblk) * (KV * HT) + g * HT) * 2048
        bh.dma_read(lk, kcache, kvb, ext_off=kv_off)
        bh.dma_read(lv, vcache, kvb, ext_off=kv_off)
        bh.dma_read(lb, rps, 2048, ext_off=(s * 34 + mc) * 2048)
        S = bh.zeros(8)
        for t in range(HT):
          bh.mvmul_tile(S, b=(lq, t * 2048, dtypes.bf16), a=(lk, t * 2048, dtypes.bf16), fid=4, xpose_a=True)
        bh.mvmul_tile(S, b=(lr, 0, dtypes.bf16), a=(lb, 0, dtypes.bf16), fid=4)
        bh.col_mask(S, Cmp.GT, 31 - (31 - s) * B.eq(b_hi), MASK)
        if sliding:
          bh.col_mask(S, Cmp.LT, lo_j * b.eq(0), MASK)
        m_old = bh.load(lm, dtypes.fp32, faces=8)
        d = bh.minimum(m_old - bh.tile_max(S), 0.0)
        m_new = m_old - d
        bh.store(lm, m_new, dtypes.fp32)
        P = bh.exp(S - m_new)
        bh.store(lp, P, dtypes.bf16)
        ps = bh.tile_sum(P)
        alpha = bh.exp(d)
        bh.store(ll, bh.load(ll, dtypes.fp32, faces=8) * alpha + ps, dtypes.fp32)
        for t in range(HT):
          O[t] *= alpha
          bh.mvmul_tile(O[t], b=(lp, 0, dtypes.bf16) if t == 0 else None, a=(lv, t * 2048, dtypes.bf16),
                        fid=4, keep_b=t + 1 < HT)
      rl = bh.rcp(bh.load(ll, dtypes.fp32, faces=8))
      for t in range(HT):
        bh.store(lo, O[t] * rl * bh.sigmoid(bh.load(lgate, dtypes.bf16, faces=8, off=t * 2048)), dtypes.bf16, off=t * 2048)
      ro = bh.tile_row_off(r)
      with bh.loop(0, GQA) as i:
        h = g * GQA + i
        with bh.loop(0, HT) as t:
          for fc in (0, 512):
            bh.dma_write(out, lo, 32, l1_off=t * 2048 + i * 32 + fc,
                         ext_off=(h * HT + t) * 2048 + ro + fc, noc=0)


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
  keys, orow = bh.l1(EXPERTS * 4), bh.l1(64)
  bh.dma_read(meta, table, 2048)
  bh.dma_read(ll, logits, et * 4096)
  bh.dma_read(lbias, bias, et * 4096)
  for t in range(et):
    sg = bh.sigmoid(bh.load(ll, dtypes.fp32, faces=8, off=t * 4096))
    bh.store(ls, sg, dtypes.fp32, off=t * 4096)
    bh.store(lsb, sg + bh.load(lbias, dtypes.fp32, faces=8, off=t * 4096), dtypes.fp32, off=t * 4096)
  r = bh.core.id
  with bh.if_(bh.sld(meta, r * 64 + 4)):
    with bh.loop(0, EXPERTS) as e:
      fb = bh.sld(lsb, bh.tile_elem_off(r, e, dtypes.fp32))
      bh.sst(keys, e * 4, fb ^ ((0 - (fb >> 31)) & 0x7FFFFFFF))
    with bh.loop(0, TOP_K) as kk:
      bk, be = bh.var(0x80000000), bh.var(0)
      with bh.loop(0, EXPERTS) as e:
        key = bh.sld(keys, e * 4)
        with bh.if_(bk.lt(key)):
          bk.set(key); be.set(e)
      bh.sst(keys, be * 4, 0x80000000)
      bh.sst(orow, kk * 4, be)
      bh.sst(orow, 32 + kk * 4, bh.sld(ls, bh.tile_elem_off(r, be, dtypes.fp32)))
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


def k_moe_w13(x: DRAM[dtypes.bf16], w13: DRAM[dtypes.u8], plan: DRAM[dtypes.u32], wn: DRAM[dtypes.bf16],
              sel: DRAM[dtypes.bf16], act: DRAM[dtypes.bf16],
              *, e_stride: int, pitch: int, group: int, w_dtype: bh.DType, workers: int, depth: int = 4):
  """act[e, :, c] = swiglu(x @ W13_e[:, c], x @ W13_e[:, 36 + c]) * wn[:, e] for used experts e, c < 36."""
  tb, kgroups = TILE_BYTES[w_dtype], DT // group
  gb, xb = group * tb, group * 2048
  lplan, lx, lwn = bh.l1(PLAN_BYTES), bh.l1(DT * 2048, grid=True), bh.l1(4 * 2048)
  lsel, lo = bh.l1(2048, depth=2), bh.l1(2048, depth=2)
  bh.dma_read(lplan, plan, PLAN_BYTES)
  bh.dma_read(lwn, wn, 4 * 2048)
  n_units = bh.sld(lplan, 0) * INTER_T
  units = (n_units + workers - 1 - bh.core.id) // workers

  def issue_w(i, lw, base, tid):
    u = bh.core.id + (i // kgroups) * workers
    ext = bh.sld(lplan, 4 + (u // INTER_T) * 4) * e_stride + ((i % kgroups) * pitch + u % INTER_T) * gb
    bh.dma_read(lw, w13, gb, l1_off=base, ext_off=ext, tid=tid)
    bh.dma_read(lw, w13, gb, l1_off=base + gb, ext_off=ext + INTER_T * gb, tid=tid)

  wring = bh.prefetch_ring(2 * gb, units * kgroups, issue_w, depth=depth)
  xbcast = bh.column_bcast(lx, kgroups, xb, lambda g, b, o, t: bh.dma_read(b, x, xb, l1_off=o, ext_off=g * xb, tid=t),
                           rows=MM_ROWS, depth=MM_XDEPTH, workers=workers)
  with bh.for_units(n_units, workers) as (j, u):
    e, c = bh.sld(lplan, 4 + (u // INTER_T) * 4), u % INTER_T
    bh.dma_read(lsel, sel, 2048, ext_off=(e & 31) * 2048)
    acc_g, acc_u = bh.zeros(8), bh.zeros(8)
    with bh.loop(0, kgroups) as kg:
      with wring.step(j * kgroups + kg) as base:
        xbcast.wait(kg)
        for gi in range(group):
          bh.mvmul_tile(acc_g, b=(lx, (kg * group + gi) * 2048, dtypes.bf16), a=(wring.buf, base + gi * tb, w_dtype), keep_b=True)
          bh.mvmul_tile(acc_u, a=(wring.buf, base + gb + gi * tb, w_dtype))
    wb = bh.zeros(8)
    bh.mvmul_tile(wb, b=(lwn, (e >> 5) * 2048, dtypes.bf16), a=(lsel, 0, dtypes.bf16), fid=4)
    hg = bh.tanh(acc_g * (1.0 / GC)) * GC * bh.sigmoid(acc_g)
    hu = bh.tanh(acc_u * (1.0 / UC)) * UC * wb
    bh.store(lo, hg * hu, dtypes.bf16)
    bh.dma_write(act, lo, 2048, ext_off=(e * INTER_T + c) * 2048)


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
        for gi in range(group):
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
        for gi in range(group):
          bh.mvmul_tile(acc0, b=(aring.buf, aoff + gi * 2048, dtypes.bf16), a=(wring.buf, woff0 + gi * tb, w_dtype))
      with bh.if_(has_2):
        with wring.step(t * n_out + 1) as woff1:
          for gi in range(group):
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
                      prompt: bool, norm: float, depth: int = 4, adepth: int = 8, aread: int = 4):
  """Fused 138-core ksplit=3 MoE W2 + mlp_sconv + FP32 residual add (drops self.moe and 48 k_conv launches)."""
  tb, kgroups = TILE_BYTES[w_dtype], INTER_T // group
  gb, ab = group * tb, group * 2048
  lplan = bh.l1(PLAN_BYTES)
  bh.dma_read(lplan, plan, PLAN_BYTES)
  total = bh.sld(lplan, 0) * kgroups

  assert workers >= 118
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
  assert max_j == 2
  has_2 = (lid + gw).lt(DT)
  n_out = 1 + has_2

  lpart = bh.l1(max_j * 2 * 4096, grid=True)
  lo_part = bh.l1(4096)
  sf_part = bh.sflag(max_j, grid=True)
  meta, row64, ly = bh.l1(2048), bh.l1(64), bh.l1(2048)
  llag, ltap, lres, lo_f32 = bh.l1(3 * 2048), bh.l1(4 * 2048), bh.l1(4096), bh.l1(4096, depth=2)

  def issue_a(t, la, off, tid):
    s = s_lo + t
    e = bh.sld(lplan, 4 + (s // kgroups) * 4)
    bh.dma_read(la, act, ab, l1_off=off, ext_off=(e * INTER_T + (s % kgroups) * group) * 2048, tid=tid)

  wring = bh.prefetch_ring(gb, seg_n * n_out, lambda i, lw, off, tid: (
      bh.dma_read(lw, w2, gb, l1_off=off, ext_off=bh.sld(lplan, 4 + ((s_lo + i // n_out) // kgroups) * 4) * e_stride +
                  (((s_lo + i // n_out) % kgroups) * pitch + (lid + (i % n_out) * gw)) * gb, tid=tid)
  ), depth=depth)
  aring = bh.mcast_ring(ab, seg_n, issue_a, rows=MM_ROWS, depth=adepth, ahead=aread, workers=workers)
  with bh.if_(seg.eq(0)):
    bh.dma_read(meta, table, 2048)
  acc0, acc1 = bh.zeros(8), bh.zeros(8)
  with bh.loop(0, seg_n) as t:
    with aring.step(t) as aoff:
      with wring.step(t * n_out) as woff0:
        for gi in range(group):
          bh.mvmul_tile(acc0, b=(aring.buf, aoff + gi * 2048, dtypes.bf16), a=(wring.buf, woff0 + gi * tb, w_dtype))
      with bh.if_(has_2):
        with wring.step(t * n_out + 1) as woff1:
          for gi in range(group):
            bh.mvmul_tile(acc1, b=(aring.buf, aoff + gi * 2048, dtypes.bf16), a=(wring.buf, woff1 + gi * tb, w_dtype))

  def finish_col(acc, j_idx, col):
    with bh.if_(seg.eq(0)) as is_lead:
      bh.wait(sf_part, 2, idx=j_idx, role="trisc0")
      acc += bh.load(lpart, dtypes.fp32, faces=8, off=(j_idx * 2) * 4096)
      acc += bh.load(lpart, dtypes.fp32, faces=8, off=(j_idx * 2 + 1) * 4096)
      _conv_epilogue(acc, col, ly, llag, ltap, lres, row64, lo_f32, meta, taps, history, residual, out,
                     ct=DT, resid=True, prompt=prompt, norm=norm)
    with bh.else_(is_lead):
      bh.store(lo_part, acc, dtypes.fp32)
      lead = col % g0_w
      lead_j = col // g0_w
      bh.dma_put(lpart, lo_part, (lead // MM_ROWS, lead % MM_ROWS), 4096, flag=sf_part, idx=lead_j,
                 dst_off=(lead_j * 2 + (seg - 1)) * 4096, noc=0)

  finish_col(acc0, 0, lid)
  with bh.if_(has_2):
    finish_col(acc1, 1, lid + gw)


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
  """Inkling 2 Mini on one Blackhole: batched decode over up to 32 rows (one per slot) and M >= 256 multi-panel prefill."""

  def __init__(self, dev: bh.Device, root: Path = WEIGHTS, *, slots: int = 4, max_ctx: int = 4096,
               prefill_chunk: int = 256, experts: str = "bfp8", verbose: bool = True):
    try: from . import inkling_prefill as pf
    except ImportError: import inkling_prefill as pf
    self._pf = pf
    t0 = time.time()
    self.dev, self.verbose, self.profile = dev, verbose, False
    self.graphs: dict[tuple[bool, bool], Any] = {}          # (prompt, tau) -> graph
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
    self.layers: list[dict[str, Any]] = []
    for i in range(self.n_layers):
      p, L = f"layers.{i}.", {}
      if i > 0: L["attn_query"] = f32t(*W(f"attn_res.attn_queries.{i - 1}").reshape(-1, D))
      L["mlp_query"], L["mlp_norm"] = f32t(W(f"attn_res.mlp_queries.{i}")), f32t(W(p + "mlp_norm.weight"))
      if self.sliding[i]:
        L["attn_norm"] = f32t(W(p + "attn_norm.weight"))
        L["k_taps"], L["v_taps"] = (b16t(*lag(W(p + f"attn.{n}_sconv.weight"))) for n in "kv")
      else:
        L["attn_norm"] = f32t(*(W(p + f"{n}_input_norm.weight") for n in "qkv"))
        L["k_taps"], L["v_taps"] = (b16t(*W(p + f"attn.{n}_sconv.static_w")) for n in "kv")
      L["attn_taps"], L["mlp_taps"] = b16t(*lag(W(p + "attn_sconv.weight"))), b16t(*lag(W(p + "mlp_sconv.weight")))
      L["q_scale"], L["r_scale"] = b16t(W(p + "attn.q_l2_clip.scale").reshape(-1)), b16t(W(p + "attn.rel_l2_clip.scale").reshape(-1))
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
      for n in "qkvo": L[n] = dev.array(st_raw(data, hdr, n), dtypes.u8), lay[n]
      data, hdr = safe_open(root / f"{edir}/layer{i:02d}.safetensors")
      lay = elayout[str(i)]
      for n in ("w13", "w2"):
        el = lay[f"e0.{n}"]
        nbytes = hdr[f"e0.{n}"]["data_offsets"][1] - hdr[f"e0.{n}"]["data_offsets"][0]
        stride = -(-nbytes // 4096) * 4096
        buf = dev.empty(EXPERTS * stride, dtypes.u8)
        for e in range(EXPERTS):
          buf.page_view(e * stride, nbytes).copy_from(st_raw(data, hdr, f"e{e}.{n}"))
        L[n] = buf, dict(el, stride=stride)
      if verbose: print(f"\rloaded layer {i} ({time.time() - t0:.0f}s)", end="", flush=True)
    data, hdr = safe_open(root / "mixed/head.safetensors")
    self.head = dev.array(st_raw(data, hdr, "lm_head"), dtypes.u8), layout["head"]["lm_head"]
    if verbose: print(f"\rloaded weights in {time.time() - t0:.0f}s", flush=True)

    # Per (layer, pass) KV caches and convolution histories
    # Sliding ring must hold 32 window blocks + P newly written prefill panels without overwriting panel 0's window.
    ring_nblk = max(RING, (WINDOW // 32) + 2 + self.prefill_panels)
    self.caches: dict[tuple[int, int], dict[str, Any]] = {}
    for i in range(self.n_layers):
      nblk = ring_nblk if self.sliding[i] else self.max_ctx // 32
      for p in range(self.passes if i in self.loop else 1):
        self.caches[i, p] = dict(
          nblk=nblk, kc=dev.zeros((slots, nblk, KV * HT, 1024), dtypes.bf16), vc=dev.zeros((slots, nblk, KV * HT, 1024), dtypes.bf16),
          kh=dev.zeros((slots, 4, 32, 32), dtypes.bf16), vh=dev.zeros((slots, 4, 32, 32), dtypes.bf16),
          ah=dev.zeros((slots, 4, DT, 32), dtypes.bf16), mh=dev.zeros((slots, 4, DT, 32), dtypes.bf16))

    # Activations (one 32-row panel)
    z = dev.zeros
    self.htab, self.tab = z((32, 16), dtypes.u32, host=True), z((32, 16), dtypes.u32)
    self.htau = z((1, 1024), dtypes.fp32, host=True)
    self.emb = z((DT, 1024), dtypes.bf16)
    self.x, self.res = z((DT, 1024), dtypes.fp32), z((DT, 1024), dtypes.fp32)
    self.blocks = z((4, DT, 1024), dtypes.fp32)
    self.hmix, self.gated = z((3, DT, 1024), dtypes.fp32), z((3, DT, 1024), dtypes.fp32)
    self.hn = z((3, DT, 1024), dtypes.bf16)
    self.hr = z((3, DT, 1024), dtypes.bf16)                       # rms(h) of the mixes that feed message gates
    self.msgn = z((4 * len(self.loop), DT, 1024), dtypes.bf16)    # rms(messages)
    self.parts, self.stats = z((DT * 100, 1024), dtypes.fp32), z((128, 1024), dtypes.fp32)
    self.amax = z((self.nw, 32, 2), dtypes.u32, host=True)
    self.mmpart = z((4096, 1024), dtypes.fp32)
    self.g = z((2, 1024), dtypes.bf16)
    self.msgs = z((4 * len(self.loop), DT, 1024), dtypes.fp32)
    self.qp, self.q, self.rv = z((205, 1024), dtypes.bf16), z((H * HT, 1024), dtypes.bf16), z((12, 1024), dtypes.bf16)
    self.kv_proj = z((33, 1024), dtypes.bf16)
    self.cv = z((32, 1024), dtypes.bf16)
    self.att, self.ao, self.o = z((32, KV, HT, 1024), dtypes.bf16), z((H * HT, 1024), dtypes.bf16), z((DT, 1024), dtypes.bf16)
    self.rlog, self.sel, self.wn = z((4, 1024), dtypes.fp32), z((32, 16), dtypes.u32), z((4, 1024), dtypes.bf16)
    self.plan = z(PLAN_BYTES // 4, dtypes.u32)
    self.act, self.moe = z((EXPERTS, INTER_T, 1024), dtypes.bf16), z((DT, 1024), dtypes.bf16)
    self.hfin = z((DT, 1024), dtypes.bf16)
    self.logits = z((self.head[1]["N"] // 32, 1024), dtypes.bf16)

    # Multi-panel prefill activations (M = 32 * P tokens, P >= 8)
    P, MP = self.prefill_panels, self.max_pan
    self.hptab, self.ptab = z((P, 32, 16), dtypes.u32, host=True), z((P, 32, 16), dtypes.u32)
    self.hptau = z((P, 1024), dtypes.fp32, host=True)
    self.emb_p = z((P, DT, 1024), dtypes.bf16)
    self.x_p, self.res_p = z((P, DT, 1024), dtypes.fp32), z((P, DT, 1024), dtypes.fp32)
    self.blocks_p = z((4, P, DT, 1024), dtypes.fp32)
    self.hn_p = z((3, P, DT, 1024), dtypes.bf16)
    self.msgs_p = z((4 * len(self.loop), P, DT, 1024), dtypes.fp32)
    self.msgn_p = z((4 * len(self.loop), P, DT, 1024), dtypes.bf16)
    self.q_p, self.rv_p = z((P, H * HT, 1024), dtypes.bf16), z((P, 12, 1024), dtypes.bf16)
    self.qgate_p, self.qsink_p = z((P, H * HT, 1024), dtypes.bf16), z((P, 1024), dtypes.bf16)
    self.ao_p = z((P, H * HT, 1024), dtypes.bf16)
    self.rlog_p = z((P, 4, 1024), dtypes.fp32)
    self.sel_p = z((P * 32, 16), dtypes.u32)
    self.exp_plan = z(pf.EXP_PLAN_BYTES // 4, dtypes.u32)
    self.pan_meta = z((MP, 32, 2), dtypes.u32)
    self.tok_scatter = z((P * 32, TOP_K), dtypes.u32)
    self.x_exp = z((MP, DT, 1024), dtypes.bf16)
    self.act_exp = z((MP, INTER_T, 1024), dtypes.bf16)
    self.out_exp = z((DT, MP, 1024), dtypes.bf16)  # channel-major [DT, MP, 1024] for contiguous scatter DMA
    if verbose: print(f"ready in {time.time() - t0:.0f}s", flush=True)

  # ---- launch helpers ----
  def k(self, fn, grid: int | tuple[int, ...], **consts):
    return self.dev.compile(fn, grid=(grid,) if isinstance(grid, int) else grid, **consts)

  def view(self, buf, i: int, ntiles: int = DT):
    return buf.page_view(i * ntiles * 1024 * buf.numpy_type.itemsize, (ntiles, 1024))

  def view_p(self, buf, i: int, ntiles: int = DT):
    return buf.page_view(i * self.prefill_panels * ntiles * 1024 * buf.numpy_type.itemsize, (self.prefill_panels, ntiles, 1024))

  def mm(self, x, img, out, out_dtype=dtypes.bf16, fid=FID_BF16, x1=None, tag="mm"):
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
    self.k(k_mm, w, k0=k0, k1=lay["K"] - k0, n=lay["N"], group=group, pitch=lay["pitch"],
           w_dtype=FMT_FROM_LAYOUT[lay["format"]], out_dtype=out_dtype, ksplit=ksplit, workers=w, fid=fid)(
      x0=x, x1=x1 if x1 is not None else x, weights=buf, out=out, tag=f"mm:{tag}")

  def mix(self, nb, cur, queries=None, *, nq=1, b0=0, out=None, gamma=None, normed=None, cur_dtype=dtypes.fp32):
    """Block mix / RMSNorm: single-launch 8x9 L1 tree all-reduce for nq <= 3; 3-launch fallback for 48-query messages."""
    queries = queries if queries is not None else self.x
    if nq <= 3:
      self.k(k_mix_fused, (8, 9), nb=nb, b0=b0, nq=nq, has_out=out is not None, has_normed=normed is not None,
             has_gamma=gamma is not None, gamma_per_q=gamma is not None and nq > 1, cur_dtype=cur_dtype)(
        blocks=self.blocks, cur=cur, queries=queries, gamma=gamma if gamma is not None else self.x,
        out=out if out is not None else self.hmix, normed=normed if normed is not None else self.hn,
        tag=f"mix_fused:nq{nq}")
      return
    gram = normed is not None and nq > 0
    nstat = mix_nstat(nb, nq, gram)
    tpc = 1 if (nb + 1 + nq) * 3 * 4096 > 400_000 else 3
    nparts = DT // tpc
    self.k(k_mix_stats, nparts, nb=nb, b0=b0, nq=nq, gram=gram, tpc=tpc)(blocks=self.blocks, cur=cur, queries=queries,
                                                                         parts=self.parts, tag="mix_msg:stats")
    w = min(nstat, self.nw)
    self.k(k_sum_parts, w, nt=nstat, nparts=nparts, out_dtype=dtypes.fp32, workers=w)(
      part=self.parts, out=self.stats, tag="mix_msg:sum_parts")
    w = min(DT * max(nq, 1), self.nw)
    self.k(k_mix_apply, w, nb=nb, b0=b0, nq=nq, has_out=out is not None, has_normed=normed is not None,
           has_gamma=gamma is not None, gamma_per_q=gamma is not None and nq > 1, workers=w)(
      blocks=self.blocks, cur=cur, stats=self.stats, gamma=gamma if gamma is not None else self.x,
      out=out if out is not None else self.hmix, normed=normed if normed is not None else self.hn, tag="mix_msg:apply")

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
  def layer(self, i: int, p: int, j: int | None, prompt: bool):
    """One layer pass on self.x (j: index of the loop layer whose messages gate the inputs, None without messages)."""
    L, C, sliding = self.layers[i], self.caches[i, p], self.sliding[i]
    b, first = i // self.block, i % self.block == 0
    x = self.x
    if p and i == self.loop.start:
      x = self.view(self.blocks, b)  # the first pass already saved this block's input
    elif first:
      self.k(k_copy, DT, ntiles=DT, workers=DT)(src=x, dst=self.view(self.blocks, b))
    nq = 1 if sliding else 3
    # attention inputs hq, hk, hv
    if i == 0:
      self.mix(0, x, nq=0, gamma=L["attn_norm"], normed=self.hn)
      hs = [0, 0, 0]
    elif j is None:
      self.mix(b if first else b + 1, x, L["attn_query"], nq=nq, gamma=L["attn_norm"], normed=self.hn)
      hs = [0, 0, 0] if sliding else [0, 1, 2]
    else:
      self.k(k_attn_mix_gate, (8, 9), nb=b if first else b + 1, b0=0, nq=nq, mi0=j * 4)(
        blocks=self.blocks, cur=x, queries=L["attn_query"], gamma=L["attn_norm"],
        msgs=self.msgs, msgn=self.msgn, gate_w=L["gate_akv_c"], normed=self.hn,
        tag=f"attn_mix_gate:nq{nq}")
      hs = [0, 1, 2]
    hq, hk, hv = (self.view(self.hn, s) for s in hs)

    wq, lq_lay = L["q"]
    self.k(k_q_headnorm, self.mmw, k0=lq_lay["K"], n=lq_lay["N"], group=lq_lay["GROUP"], pitch=lq_lay["pitch"],
           w_dtype=FMT_FROM_LAYOUT[lq_lay["format"]], workers=self.mmw, fid=FID_BF16, use_tau=self.tau_on)(
      x0=hq, weights=wq, q_scale=L["q_scale"], r_scale=L["r_scale"],
      q_out=self.q, rv_out=self.rv, qp_out=self.qp, tau=self.htau, tag="q_headnorm")
    for hx, n, mode in ((hk, "k", "clip"), (hv, "v", "rms")):
      wkv, lkv_lay = L[n]
      self.k(k_kv_fused, 100, k0=lkv_lay["K"], n=lkv_lay["N"], group=lkv_lay["GROUP"], pitch=lkv_lay["pitch"],
             w_dtype=FMT_FROM_LAYOUT[lkv_lay["format"]], mode=mode, nblk=C["nblk"], prompt=prompt, dyn=not sliding,
             norm=1 / 3 if not sliding else 1 / math.sqrt(5), workers=100, ksplit=3, fid=FID_BF16)(
        x0=hx, weights=wkv, taps=L[n + "_taps"], history=C[n + "h"], sel=self.selector, table=self.tab,
        cache_out=C[n + "c"], tag=f"{n}_conv_hn")
    self.k(k_attention_fused, self.nw, nblk=C["nblk"], sliding=sliding, sink_tile=204, gate_t0=96, workers=self.nw)(
      q=self.q, rv=self.rv, qp=self.qp, kcache=C["kc"], vcache=C["vc"], rps=L["rps"], table=self.tab, out=self.ao,
      tag="attn_fused")
    wo, lo_lay = L["o"]
    wo_w = min(-(-(lo_lay["N"] // 32) // MM_ROWS) * MM_ROWS, self.mmw)
    self.k(k_mm_conv_res, wo_w, k0=lo_lay["K"], n=lo_lay["N"], group=lo_lay["GROUP"], pitch=lo_lay["pitch"],
           w_dtype=FMT_FROM_LAYOUT[lo_lay["format"]], resid=not first, prompt=prompt, norm=1 / math.sqrt(5),
           workers=wo_w, fid=FID_BF16)(
      x0=self.ao, weights=wo, taps=L["attn_taps"], history=C["ah"], residual=x, table=self.tab, out=self.res,
      tag="o_conv_res")

    # MoE
    hm = self.view(self.hn, 0)
    self.k(k_mlp_mix_router, (8, 9), nb=b + 1, b0=0, has_gate=j is not None, mi=0 if j is None else j * 4 + 3)(
      blocks=self.blocks, cur=self.res, queries=L["mlp_query"], gamma=L["mlp_norm"],
      msgs=self.msgs, msgn=self.msgn, gate_w=L["gate_mlp_c"] if j is not None else self.hn,
      router_w=L["router_c"], router_bias=L["router_bias"], table=self.tab,
      normed=hm, wn=self.wn, plan=self.plan, tag="mlp_mix_router:gated" if j is not None else "mlp_mix_router")
    (w13, l13), (w2, l2) = L["w13"], L["w2"]
    self.k(k_moe_w13, self.mmw, e_stride=l13["stride"], pitch=l13["pitch"], group=l13["GROUP"],
           w_dtype=FMT_FROM_LAYOUT[l13["format"]], workers=self.mmw)(
      x=hm, w13=w13, plan=self.plan, wn=self.wn, sel=self.selector, act=self.act)
    self.k(k_moe_w2_conv_res, self.mmw, e_stride=l2["stride"], pitch=l2["pitch"], group=l2["GROUP"],
           w_dtype=FMT_FROM_LAYOUT[l2["format"]], workers=self.mmw, prompt=prompt, norm=1 / math.sqrt(5))(
      act=self.act, w2=w2, plan=self.plan, taps=L["mlp_taps"], history=C["mh"], residual=self.res,
      table=self.tab, out=self.x, tag="moe_w2_conv_res")

  def forward(self, rows: list[tuple[int, int, int]], *, prompt: bool, logits: bool = False) -> np.ndarray:
    """rows: (pos, slot, token) per active row (prompt: one slot's consecutive positions). Returns each row's greedy
    next token, or with logits=True the softcapped logits [rows, vocab]."""
    if not 1 <= len(rows) <= 32: raise ValueError("expected 1..32 active rows")
    if any(not (0 <= pos < self.max_ctx and 0 <= slot < self.slots and 0 <= tok < self.vocab) for pos, slot, tok in rows):
      raise ValueError("position, cache slot, or token outside the model allocation")
    if prompt and any((pos, slot) != (rows[0][0] + r, rows[0][1]) for r, (pos, slot, _) in enumerate(rows)):
      raise ValueError("prompt rows must be consecutive positions in one slot")
    if not prompt and len({slot for _, slot, _ in rows}) != len(rows): raise ValueError("decode requires one row per slot")
    t = self.htab.numpy()
    t[:] = 0
    for r, (pos, slot, tok) in enumerate(rows):
      t[r, :4] = pos, 1, slot, tok
    t[0, 4] = len(rows)
    tau = max(pos for pos, _, _ in rows) >= self.tau_floor
    if tau: self.fill_tau(self.htau, [pos for pos, _, _ in rows])
    g = self.graphs.get((prompt, tau))
    if g is None:
      self.tau_on = tau
      with self.dev.graph(profile=self.profile) as g: self.enqueue(prompt)
      self.graphs[prompt, tau] = g
    g().wait(30)
    if not logits:
      a = self.amax.numpy()[:, :len(rows)]               # [cores, rows, (key, column)]
      keys = a[..., 0].view(np.int32)
      return a[keys.argmax(0), np.arange(len(rows)), 1].astype(np.int64)
    nt = self.head[1]["N"] // 32
    lg = untilize_panels(bf16_to_f32(self.logits.numpy()).reshape(1, nt, 1024), 1, nt)[:len(rows), :self.vocab]
    return np.tanh(lg / SOFTCAP) * SOFTCAP

  def fill_tau(self, buf, positions):
    """Per-row tau tiles (row r of panel p = tau(position of token 32p + r); padding rows 1.0) into a host buffer."""
    t = np.ones(buf.shape[0] * 32, np.float32)
    pos = np.asarray(list(positions), np.float64)
    t[:len(pos)] = 1.0 + self.tau_alpha * np.log(np.maximum((pos + 1) / self.tau_floor, 1.0))
    buf.numpy()[:] = tilize_panels(np.repeat(t[:, None], 32, 1))[:, 0]

  def enqueue(self, prompt: bool):
    """Launch one step over the table in self.htab (embedding through LM head)."""
    self.k(k_embedding, DT, panels=1, workers=DT)(weights=self.embed, output=self.emb, host_table=self.htab, table=self.tab)
    self.mix(0, self.emb, nq=0, out=self.x, gamma=self.embed_norm, cur_dtype=dtypes.bf16)
    for i in range(self.loop.start): self.layer(i, 0, None, prompt)
    for i in self.loop: self.layer(i, 0, None, prompt)
    # messages mix the previous pass's output with its blocks after the first loop block (reference: blocks[len(pre) + 1:])
    b0 = self.loop.start // self.block + 1
    nb = len(self.loop) // self.block - 1
    for p in range(1, self.passes):
      self.mix(nb, self.x, self.message_queries, nq=4 * len(self.loop), b0=b0, out=self.msgs, normed=self.msgn)
      for j, i in enumerate(self.loop): self.layer(i, p, j, prompt)
    for i in range(self.loop.stop, self.n_layers): self.layer(i, 0, None, prompt)
    self.mix(self.n_layers // self.block, self.x, self.output_query, gamma=self.final_norm, normed=self.hfin)
    self.mm(self.hfin, self.head, self.logits, tag="lm_head")
    self.k(k_argmax, self.nw, nt=self.head[1]["N"] // 32, vocab=self.vocab, workers=self.nw)(
      logits=self.logits, table=self.tab, out=self.amax)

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
      self.k(pf.k_mix_p, (8, 9), panels=P, nb=0, b0=0, nq=0, has_out=False, has_normed=True, has_gamma=True, gamma_per_q=False)(
        blocks=self.blocks_p, cur=x, queries=self.x_p, gamma=L["attn_norm"], out=self.x_p, normed=self.view_p(self.hn_p, 0),
        tag="pf:mix_nq0")
      hs = [0, 0, 0]
    elif j is None:
      self.k(pf.k_mix_p, (8, 9), panels=P, nb=b if first else b + 1, b0=0, nq=nq, has_out=False, has_normed=True,
             has_gamma=True, gamma_per_q=nq > 1)(
        blocks=self.blocks_p, cur=x, queries=L["attn_query"], gamma=L["attn_norm"], out=self.x_p, normed=self.hn_p,
        tag=f"pf:mix_nq{nq}")
      hs = [0, 0, 0] if sliding else [0, 1, 2]
    else:
      self.k(pf.k_attn_mix_gate_p, (8, 9), panels=P, nb=b if first else b + 1, b0=0, nq=nq, mi0=j * 4)(
        blocks=self.blocks_p, cur=x, queries=L["attn_query"], gamma=L["attn_norm"],
        msgs=self.msgs_p, msgn=self.msgn_p, gate_w=L["gate_akv_c"], normed=self.hn_p,
        tag=f"pf:attn_mix_gate:nq{nq}")
      hs = [0, 1, 2]
    hq, hk, hv = (self.view_p(self.hn_p, s) for s in hs)

    wq, lq_lay = L["q"]
    q_dt = FMT_FROM_LAYOUT[lq_lay["format"]]
    self.k(pf.k_q_headnorm_p, self.mmw, panels=P, pb=PB, k0=lq_lay["K"], n=lq_lay["N"], group=lq_lay["GROUP"],
           pitch=lq_lay["pitch"], w_dtype=q_dt, workers=self.mmw,
           fid=FID_BF16 if q_dt is dtypes.bf16 else None, use_tau=self.tau_on)(
      x0=hq, weights=wq, q_scale=L["q_scale"], r_scale=L["r_scale"],
      q_out=self.q_p, rv_out=self.rv_p, gate_out=self.qgate_p, sink_out=self.qsink_p, tau=self.hptau, tag="pf:q_headnorm")
    for hx, n, mode in ((hk, "k", "clip"), (hv, "v", "rms")):
      wkv, lkv_lay = L[n]
      kv_dt = FMT_FROM_LAYOUT[lkv_lay["format"]]
      self.k(pf.k_kv_fused_p, 100, panels=P, pb=PB, k0=lkv_lay["K"], n=lkv_lay["N"], group=lkv_lay["GROUP"],
             pitch=lkv_lay["pitch"], w_dtype=kv_dt, mode=mode, nblk=C["nblk"],
             dyn=not sliding, norm=1 / 3 if not sliding else 1 / math.sqrt(5), workers=100, ksplit=3,
             fid=FID_BF16 if kv_dt is dtypes.bf16 else None)(
        x0=hx, weights=wkv, taps=L[n + "_taps"], history=C[n + "h"], sel=self.selector, table=self.ptab,
        cache_out=C[n + "c"], tag=f"pf:{n}_conv_hn")
    self.k(pf.k_attention_prefill, self.mmw, panels=P, nblk=C["nblk"], sliding=sliding, workers=self.mmw)(
      q_p=self.q_p, rv_p=self.rv_p, gate_p=self.qgate_p, sink_p=self.qsink_p,
      kcache=C["kc"], vcache=C["vc"], rp_tiles=L["rp_tiles"], table=self.ptab, out_p=self.ao_p,
      tag="pf:attn_s" if sliding else "pf:attn_f")
    wo, lo_lay = L["o"]
    o_dt = FMT_FROM_LAYOUT[lo_lay["format"]]
    wo_w = min(-(-(lo_lay["N"] // 32) // MM_ROWS) * MM_ROWS, self.mmw)
    self.k(pf.k_o_conv_res_p, wo_w, panels=P, pb=PB, k0=lo_lay["K"], n=lo_lay["N"], group=lo_lay["GROUP"],
           pitch=lo_lay["pitch"], w_dtype=o_dt, resid=not first,
           norm=1 / math.sqrt(5), workers=wo_w, fid=FID_BF16 if o_dt is dtypes.bf16 else None)(
      x0=self.ao_p, weights=wo, taps=L["attn_taps"], history=C["ah"], residual=x, table=self.ptab, out=self.res_p,
      tag="pf:o_conv_res")

    # MoE: mix + router -> topk -> bucket plan -> gather -> grouped W13 (14 experts/wave) -> grouped W2 -> scatter+conv+res
    hm = self.view_p(self.hn_p, 0)
    self.k(pf.k_mlp_mix_router_p, (8, 9), panels=P, nb=b + 1, b0=0, has_gate=j is not None, mi=0 if j is None else j * 4 + 3)(
      blocks=self.blocks_p, cur=self.res_p, queries=L["mlp_query"], gamma=L["mlp_norm"],
      msgs=self.msgs_p, msgn=self.msgn_p, gate_w=L["gate_mlp_c"] if j is not None else self.hn_p,
      router_w=L["router_c"], normed=hm, rlog_out=self.rlog_p,
      tag="pf:mlp_router:gated" if j is not None else "pf:mlp_router")
    self.k(pf.k_moe_topk_p, self.nw, panels=P, workers=self.nw)(
      rlog_p=self.rlog_p, bias=L["router_bias"], table=self.ptab, sel_p=self.sel_p, tag="pf:moe_topk")
    self.k(pf.k_moe_bucket_plan, 1, panels=P, max_pan=MP)(
      sel_p=self.sel_p, table=self.ptab, exp_plan=self.exp_plan, pan_meta=self.pan_meta, tok_scatter=self.tok_scatter,
      tag="pf:moe_plan")
    self.k(pf.k_moe_gather_x, self.mmw, panels=P, max_pan=MP, workers=self.mmw)(
      hm_p=hm, exp_plan=self.exp_plan, pan_meta=self.pan_meta, x_exp=self.x_exp, tag="pf:moe_gather")
    (w13, l13), (w2, l2) = L["w13"], L["w2"]
    self.k(pf.k_moe_w13_prefill, self.mmw, e_stride=l13["stride"], pitch=l13["pitch"], group=l13["GROUP"],
           w_dtype=FMT_FROM_LAYOUT[l13["format"]], max_pan=MP, workers=self.mmw)(
      x_exp=self.x_exp, w13=w13, exp_plan=self.exp_plan, pan_meta=self.pan_meta, act_exp=self.act_exp,
      tag=f"pf:moe_w13:{l13['format']}")
    self.k(pf.k_moe_w2_prefill, self.mmw, e_stride=l2["stride"], pitch=l2["pitch"], group=l2["GROUP"],
           w_dtype=FMT_FROM_LAYOUT[l2["format"]], max_pan=MP, workers=self.mmw)(
      act_exp=self.act_exp, w2=w2, exp_plan=self.exp_plan, out_exp=self.out_exp,
      tag=f"pf:moe_w2:{l2['format']}")
    self.k(pf.k_moe_scatter_conv_res, DT, panels=P, max_pan=MP, norm=1 / math.sqrt(5), workers=DT)(
      out_exp=self.out_exp, exp_plan=self.exp_plan, tok_scatter=self.tok_scatter,
      taps=L["mlp_taps"], history=C["mh"], residual=self.res_p, table=self.ptab, out_x=self.x_p,
      tag="pf:moe_scatter")

  def enqueue_prefill(self, with_head: bool):
    """Launch one M = 32*P prefill chunk over self.hptab. Skips LM head & argmax when with_head=False."""
    pf, P = self._pf, self.prefill_panels
    self.k(k_embedding, self.mmw, panels=P, workers=self.mmw)(
      weights=self.embed, output=self.emb_p, host_table=self.hptab, table=self.ptab, tag="pf:embed")
    self.k(pf.k_mix_p, (8, 9), panels=P, nb=0, b0=0, nq=0, has_out=True, has_normed=False, has_gamma=True,
           gamma_per_q=False, cur_dtype=dtypes.bf16)(
      blocks=self.blocks_p, cur=self.emb_p, queries=self.x_p, gamma=self.embed_norm, out=self.x_p, normed=self.hn_p,
      tag="pf:embed_norm")
    for i in range(self.loop.start): self.layer_prefill(i, 0, None)
    for i in self.loop: self.layer_prefill(i, 0, None)
    b0 = self.loop.start // self.block + 1
    nb = len(self.loop) // self.block - 1
    nq_msg = 4 * len(self.loop)
    assert nq_msg % 12 == 0 and mix_nstat(nb, 12, True) <= 32
    for p in range(1, self.passes):
      for q0 in range(0, nq_msg, 12):
        self.k(pf.k_mix_p, (8, 9), panels=P, nb=nb, b0=b0, nq=12, has_out=True, has_normed=True,
               has_gamma=False, gamma_per_q=False, q0=q0)(
          blocks=self.blocks_p, cur=self.x_p, queries=self.message_queries, gamma=self.x_p,
          out=self.msgs_p, normed=self.msgn_p, tag="pf:mix_msg")
      for j, i in enumerate(self.loop): self.layer_prefill(i, p, j)
    for i in range(self.loop.stop, self.n_layers): self.layer_prefill(i, 0, None)
    if with_head:
      self.k(pf.k_extract_last_panel, DT, panels=P, nblocks=self.n_layers // self.block, workers=DT)(
        blocks_p=self.blocks_p, x_p=self.x_p, ptab=self.ptab,
        dst_blocks=self.blocks, dst_x=self.x, dst_tab=self.tab, tag="pf:extract_last")
      self.mix(self.n_layers // self.block, self.x, self.output_query, gamma=self.final_norm, normed=self.hfin)
      self.mm(self.hfin, self.head, self.logits, tag="lm_head")
      self.k(k_argmax, self.nw, nt=self.head[1]["N"] // 32, vocab=self.vocab, workers=self.nw)(
        logits=self.logits, table=self.tab, out=self.amax, tag="pf:argmax")

  def forward_prefill(self, slot: int, start: int, tokens: list[int], *, with_head: bool, logits: bool = False) -> np.ndarray | None:
    """Run one aligned M <= prefill_chunk prefill chunk (`start % 32 == 0`)."""
    n_tot = len(tokens)
    if not 1 <= n_tot <= self.prefill_chunk: raise ValueError(f"expected 1..{self.prefill_chunk} tokens")
    if start % 32 != 0: raise ValueError("forward_prefill requires 32-aligned start")
    if not (0 <= slot < self.slots and 0 <= start and start + n_tot <= self.max_ctx):
      raise ValueError("position or slot outside the model allocation")
    if any(not (0 <= tok < self.vocab) for tok in tokens): raise ValueError("token outside vocab")
    t = self.hptab.numpy()
    t[:] = 0
    for g, tok in enumerate(tokens):
      t[g >> 5, g & 31, :4] = start + g, 1, slot, tok
    t[0, 0, 4] = n_tot
    tau = start + n_tot > self.tau_floor
    if tau: self.fill_tau(self.hptau, range(start, start + n_tot))
    g = self.prefill_graphs.get((with_head, tau))
    if g is None:
      self.tau_on = tau
      with self.dev.graph(profile=self.profile) as g: self.enqueue_prefill(with_head)
      self.prefill_graphs[with_head, tau] = g
    g().wait(60)
    if not with_head: return None
    last_r = (n_tot - 1) & 31
    if not logits:
      a = self.amax.numpy()[:, last_r]
      keys = a[:, 0].view(np.int32)
      return np.int64(a[keys.argmax(), 1])
    nt = self.head[1]["N"] // 32
    lg = untilize_panels(bf16_to_f32(self.logits.numpy()).reshape(1, nt, 1024), 1, nt)[last_r, :self.vocab]
    return np.tanh(lg / SOFTCAP) * SOFTCAP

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
  ap.add_argument("--experts", choices=("bfp8", "bfp4"), default="bfp8",
                  help="routed-expert weight format (bfp8 ~ NVFP4 quality; bfp4 halves expert DRAM for more KV slots)")
  ap.add_argument("--prefill-chunk", type=int, default=256, help="tokens per prefill graph launch (256, 512 or 1024)")
  args = ap.parse_args()
  prompts = args.prompt or ["The capital of France is"]
  tok = load_tokenizer(args.weights)
  texts = [chat_prompt(args.weights, p) if args.chat else p for p in prompts]
  ids = [tok.encode(t, add_special_tokens=False).ids for t in texts]
  dev = bh.Device(args.device)
  m = Inkling(dev, args.weights, slots=len(ids), max_ctx=args.ctx, prefill_chunk=args.prefill_chunk, experts=args.experts)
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
  dev.close()


if __name__ == "__main__":
  main()
