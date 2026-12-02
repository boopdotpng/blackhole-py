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
  Activations broadcast down each 10-core grid column; weights stream through a compiler-managed prefetch ring."""
  assert workers % MM_ROWS == 0
  kt0, kt, nt = k0 // 32, (k0 + k1) // 32, n // 32
  kgroups = kt // group
  assert kgroups % ksplit == 0 and kt0 % group == 0
  kpg, kg0 = kgroups // ksplit, kt0 // group
  tb, xb = TILE_BYTES[w_dtype], group * 2048
  gb = group * tb
  ob = TILE_BYTES[out_dtype if ksplit == 1 else dtypes.fp32]
  lx, lo = bh.l1(kt * 2048, grid=True), bh.l1(ob, depth=2)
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
  xbcast = bh.column_bcast(lx, kgroups, xb, read_x, rows=MM_ROWS, depth=MM_XDEPTH)
  with bh.for_units(nt * ksplit, workers) as (j, u):
    col, ks = u // ksplit, u % ksplit
    acc = bh.zeros(8)
    with bh.loop(0, kpg) as kg:
      with wring.step(j * kpg + kg) as woff:
        xbcast.wait(ks * kpg + kg)
        xoff = (ks * kpg + kg) * xb
        for g in range(group):
          bh.mvmul_tile(acc, b=(lx, xoff + g * 2048, dtypes.bf16), a=(wring.buf, woff + g * tb, w_dtype), fid=fid)
    bh.store(lo, acc, out_dtype if ksplit == 1 else dtypes.fp32)
    bh.dma_write(out, lo, ob, ext_off=(ks * nt + col) * ob if ksplit > 1 else col * ob)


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


def k_argmax(logits: DRAM[dtypes.bf16], table: DRAM[dtypes.u32], out: DRAM[dtypes.u32], *, nt: int, vocab: int, workers: int):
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
  """Copy one BF16 tile row (2 x 32 B) between L1 tiles on BRISC."""
  with bh.loop(0, 8) as w:
    bh.sst(dst, dst_off + w * 4, bh.sld(src, src_off + w * 4))
    bh.sst(dst, dst_off + 512 + w * 4, bh.sld(src, src_off + 512 + w * 4))


def zero_row16(dst, dst_off):
  with bh.loop(0, 8) as w:
    bh.sst(dst, dst_off + w * 4, 0)
    bh.sst(dst, dst_off + 512 + w * 4, 0)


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
  assert workers % MM_ROWS == 0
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
                           rows=MM_ROWS, depth=MM_XDEPTH)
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
             *, e_stride: int, pitch: int, group: int, w_dtype: bh.DType, workers: int, depth: int = 4, adepth: int = 8,
             aread: int = 4):
  """out[:, c] = sum_{used e} act[e] @ W2_e[:, c] using compiler-managed weight prefetch & multicast activation rings."""
  assert workers % MM_ROWS == 0 and workers >= DT
  tb, kgroups = TILE_BYTES[w_dtype], INTER_T // group
  gb, ab = group * tb, group * 2048
  lplan, lo = bh.l1(PLAN_BYTES), bh.l1(2048, depth=2)
  col = bh.core.id % DT
  bh.dma_read(lplan, plan, PLAN_BYTES)
  total = bh.sld(lplan, 0) * kgroups

  def issue_w(i, lw, off, tid):
    ext = bh.sld(lplan, 4 + (i // kgroups) * 4) * e_stride + ((i % kgroups) * pitch + col) * gb
    bh.dma_read(lw, w2, gb, l1_off=off, ext_off=ext, tid=tid)

  def issue_a(t, la, off, tid):
    e = bh.sld(lplan, 4 + (t // kgroups) * 4)
    bh.dma_read(la, act, ab, l1_off=off, ext_off=(e * INTER_T + (t % kgroups) * group) * 2048, tid=tid)

  wring = bh.prefetch_ring(gb, total, issue_w, depth=depth)
  aring = bh.mcast_ring(ab, total, issue_a, rows=MM_ROWS, depth=adepth, ahead=aread)
  acc = bh.zeros(8)
  with bh.loop(0, total) as s:
    with aring.step(s) as aoff, wring.step(s) as woff:
      for gi in range(group):
        bh.mvmul_tile(acc, b=(aring.buf, aoff + gi * 2048, dtypes.bf16), a=(wring.buf, woff + gi * tb, w_dtype))
  bh.store(lo, acc, dtypes.bf16)
  with bh.if_(bh.core.id.lt(DT)):
    bh.dma_write(out, lo, 2048, ext_off=col * 2048)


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
  """Inkling 2 Mini on one Blackhole: batched decode over up to 32 rows (one per slot) and 32-token prefill chunks."""

  def __init__(self, dev: bh.Device, root: Path = WEIGHTS, *, slots: int = 4, max_ctx: int = 4096, verbose: bool = True):
    t0 = time.time()
    self.dev, self.verbose, self.profile = dev, verbose, False
    self.graphs: dict[bool, Any] = {}
    self.nw = min(len(dev.workers), 128)
    self.mmw = min(len(dev.workers), 130) // MM_ROWS * MM_ROWS   # k_mm grid: whole 10-core columns
    cfg = self.cfg = json.loads((root / "base/config.json").read_text())["text_config"]
    self.n_layers = cfg["num_hidden_layers"]
    self.sliding = [i in cfg["local_layer_ids"] for i in range(self.n_layers)]
    lc = cfg["loop_config"]
    self.loop, self.passes = range(lc["core_start"], lc["core_end"]), lc["num_passes"]
    self.block = cfg["n_layers_per_attn_res_block"]
    if self.loop.start % self.block or self.loop.stop % self.block: raise ValueError("loop must contain whole residual blocks")
    self.vocab = cfg["unpadded_vocab_size"]
    if not 1 <= max_ctx <= cfg["log_scaling_n_floor"]: raise ValueError("max_ctx must be within 1..8192 (tau = 1)")
    self.slots, self.max_ctx = slots, (max_ctx + 31) // 32 * 32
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
      L["rps"] = dev.array(rel_shift_tiles(W(p + "attn.rel_logits_proj.proj")), dtypes.bf16)
      L["router"] = bf16_img(W(p + "mlp.gate.weight"))
      L["router_bias"] = dev.array(bcast_vec_to_tiles(W(p + "mlp.gate.bias")))
      if i in self.loop:
        for n in ("attn", "k", "v", "mlp"):
          down, forget, gain = (W(p + f"controllers.{n}.{m}_weight") for m in ("down", "forget", "gain"))
          L["gate_" + n] = bf16_img(down), bf16_img(np.concatenate([forget, gain]), group=2)
      self.layers.append(L)

    layout = json.loads((root / "mixed/layout.json").read_text())
    for i in range(self.n_layers):
      data, hdr = safe_open(root / f"mixed/layer{i:02d}.safetensors")
      lay, L = layout[str(i)], self.layers[i]
      for n in "qkvo": L[n] = dev.array(st_raw(data, hdr, n), dtypes.u8), lay[n]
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
    self.caches: dict[tuple[int, int], dict[str, Any]] = {}
    for i in range(self.n_layers):
      nblk = RING if self.sliding[i] else self.max_ctx // 32
      for p in range(self.passes if i in self.loop else 1):
        self.caches[i, p] = dict(
          nblk=nblk, kc=dev.zeros((slots, nblk, KV * HT, 1024), dtypes.bf16), vc=dev.zeros((slots, nblk, KV * HT, 1024), dtypes.bf16),
          kh=dev.zeros((slots, 4, 32, 32), dtypes.bf16), vh=dev.zeros((slots, 4, 32, 32), dtypes.bf16),
          ah=dev.zeros((slots, 4, DT, 32), dtypes.bf16), mh=dev.zeros((slots, 4, DT, 32), dtypes.bf16))

    # Activations (one 32-row panel)
    z = dev.zeros
    self.htab, self.tab = z((32, 16), dtypes.u32, host=True), z((32, 16), dtypes.u32)
    self.emb = z((DT, 1024), dtypes.bf16)
    self.x, self.res = z((DT, 1024), dtypes.fp32), z((DT, 1024), dtypes.fp32)
    self.blocks = z((4, DT, 1024), dtypes.fp32)
    self.hmix, self.gated = z((3, DT, 1024), dtypes.fp32), z((3, DT, 1024), dtypes.fp32)
    self.hn = z((3, DT, 1024), dtypes.bf16)
    self.hr = z((3, DT, 1024), dtypes.bf16)                       # rms(h) of the mixes that feed message gates
    self.msgn = z((4 * len(self.loop), DT, 1024), dtypes.bf16)    # rms(messages)
    self.parts, self.stats = z((DT * 100, 1024), dtypes.fp32), z((128, 1024), dtypes.fp32)
    self.amax = z((self.nw, 32, 2), dtypes.u32)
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
    if verbose: print(f"ready in {time.time() - t0:.0f}s", flush=True)

  # ---- launch helpers ----
  def k(self, fn, grid: int, **consts):
    return self.dev.compile(fn, grid=(grid,), **consts)

  def view(self, buf, i: int, ntiles: int = DT):
    return buf.page_view(i * ntiles * 1024 * buf.numpy_type.itemsize, (ntiles, 1024))

  def mm(self, x, img, out, out_dtype=dtypes.bf16, fid=FID_BF16, x1=None):
    """out = [x | x1] @ W. Narrow outputs split K across cores (FP32 partials summed by k_sum_parts)."""
    buf, lay = img
    nt, kt, group = lay["N"] // 32, lay["K"] // 32, lay["GROUP"]
    kgroups = kt // group
    k0 = lay["K"] // 2 if x1 is not None else lay["K"]
    mw = self.mmw
    ksplit = 1
    if nt < mw // 2:
      for d in range(1, kgroups + 1):
        if kgroups % d: continue
        ksplit = d
        if nt * d >= mw // 2: break
    w = min(-(-nt * ksplit // MM_ROWS) * MM_ROWS, mw)
    self.k(k_mm, w, k0=k0, k1=lay["K"] - k0, n=lay["N"], group=group, pitch=lay["pitch"],
           w_dtype=FMT_FROM_LAYOUT[lay["format"]], out_dtype=out_dtype, ksplit=ksplit, workers=w, fid=fid)(
      x0=x, x1=x1 if x1 is not None else x, weights=buf, out=out if ksplit == 1 else self.mmpart)
    if ksplit > 1:
      w = min(nt, self.nw)
      self.k(k_sum_parts, w, nt=nt, nparts=ksplit, out_dtype=out_dtype, workers=w)(part=self.mmpart, out=out)

  def mix(self, nb, cur, queries=None, *, nq=1, b0=0, out=None, gamma=None, normed=None):
    """Block mix (nq queries over blocks b0..b0+nb-1 and cur) or, with nq = 0 and nb = 0, RMSNorm of cur: row statistics
    over DT // tpc cores, a per-statistic reduce, then (query, channel tile) units writing out and/or normed."""
    gram = normed is not None and nq > 0
    nstat = mix_nstat(nb, nq, gram)
    tpc = 1 if (nb + 1 + nq) * 3 * 4096 > 400_000 else 3
    nparts = DT // tpc
    queries = queries if queries is not None else self.x
    self.k(k_mix_stats, nparts, nb=nb, b0=b0, nq=nq, gram=gram, tpc=tpc)(blocks=self.blocks, cur=cur, queries=queries,
                                                                         parts=self.parts)
    w = min(nstat, self.nw)
    self.k(k_sum_parts, w, nt=nstat, nparts=nparts, out_dtype=dtypes.fp32, workers=w)(part=self.parts, out=self.stats)
    w = min(DT * max(nq, 1), self.nw)
    self.k(k_mix_apply, w, nb=nb, b0=b0, nq=nq, has_out=out is not None, has_normed=normed is not None,
           has_gamma=gamma is not None, gamma_per_q=gamma is not None and nq > 1, workers=w)(
      blocks=self.blocks, cur=cur, stats=self.stats, gamma=gamma if gamma is not None else self.x,
      out=out if out is not None else self.hmix, normed=normed if normed is not None else self.hn)

  def message_gate(self, G, h, hr, m, mr, out):
    """out = (1 - tanh(forget g)) h + tanh(gain g) m with g = down [rms(h); rms(m)] (hr, mr: the BF16 rms inputs)."""
    down, fg = G
    self.mm(hr, down, self.g, x1=mr)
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
      self.mix(b if first else b + 1, x, L["attn_query"], nq=nq, out=self.hmix, normed=self.hr)
      for n_idx, n in enumerate(("attn", "k", "v")):
        hsrc, mi = 0 if sliding else n_idx, j * 4 + n_idx
        self.message_gate(L["gate_" + n], self.view(self.hmix, hsrc), self.view(self.hr, hsrc), self.view(self.msgs, mi),
                          self.view(self.msgn, mi), self.view(self.gated, n_idx))
        self.mix(0, self.view(self.gated, n_idx), nq=0, gamma=self.view(L["attn_norm"], 0 if sliding else n_idx),
                 normed=self.view(self.hn, n_idx))
      hs = [0, 1, 2]
    hq, hk, hv = (self.view(self.hn, s) for s in hs)

    self.mm(hq, L["q"], self.qp)
    self.headnorm(self.qp, self.q, c0=0, hw=HT, nheads=H, mode="clip", clip=Q_CLIP, post=1 / math.sqrt(HD), scale=L["q_scale"])
    self.headnorm(self.qp, self.rv, c0=192, hw=1, nheads=12, mode="clip", clip=R_CLIP, scale=L["r_scale"], face=True)
    for hx, n, mode in ((hk, "k", "clip"), (hv, "v", "rms")):
      self.mm(hx, L[n], self.kv_proj)
      self.conv(self.kv_proj, L[n + "_taps"], C[n + "h"], self.cv, ct=32, prompt=prompt, dyn=not sliding)
      self.headnorm(self.cv, C[n + "c"], c0=0, hw=HT, nheads=KV, mode=mode, clip=Q_CLIP, nblk=C["nblk"])
    self.k(k_attention, self.nw, nblk=C["nblk"], sliding=sliding, sink_tile=204, workers=self.nw)(
      q=self.q, rv=self.rv, qp=self.qp, kcache=C["kc"], vcache=C["vc"], rps=L["rps"], table=self.tab, out=self.att)
    self.k(k_attn_out, H * HT, gate_t0=96, workers=H * HT)(att=self.att, qp=self.qp, out=self.ao, table=self.tab)
    self.mm(self.ao, L["o"], self.o)
    self.conv(self.o, L["attn_taps"], C["ah"], self.res, ct=DT, prompt=prompt, residual=None if first else x,
              out_dtype=dtypes.fp32)

    # MoE
    hm = self.view(self.hn, 0)
    if j is None:
      self.mix(b + 1, self.res, L["mlp_query"], gamma=L["mlp_norm"], normed=self.hn)
    else:
      self.mix(b + 1, self.res, L["mlp_query"], out=self.hmix, normed=self.hr)
      self.message_gate(L["gate_mlp"], self.view(self.hmix, 0), self.view(self.hr, 0), self.view(self.msgs, j * 4 + 3),
                        self.view(self.msgn, j * 4 + 3), self.view(self.gated, 0))
      self.mix(0, self.view(self.gated, 0), nq=0, gamma=L["mlp_norm"], normed=hm)
    self.mm(hm, L["router"], self.rlog, out_dtype=dtypes.fp32)
    self.k(k_topk, 32)(logits=self.rlog, bias=L["router_bias"], table=self.tab, sel=self.sel)
    self.k(k_moe_plan, 1)(sel=self.sel, table=self.tab, wn=self.wn, plan=self.plan)
    (w13, l13), (w2, l2) = L["w13"], L["w2"]
    self.k(k_moe_w13, self.mmw, e_stride=l13["stride"], pitch=l13["pitch"], group=l13["GROUP"],
           w_dtype=FMT_FROM_LAYOUT[l13["format"]], workers=self.mmw)(
      x=hm, w13=w13, plan=self.plan, wn=self.wn, sel=self.selector, act=self.act)
    w = -(-DT // MM_ROWS) * MM_ROWS
    self.k(k_moe_w2, w, e_stride=l2["stride"], pitch=l2["pitch"], group=l2["GROUP"],
           w_dtype=FMT_FROM_LAYOUT[l2["format"]], workers=w)(act=self.act, w2=w2, plan=self.plan, out=self.moe)
    self.conv(self.moe, L["mlp_taps"], C["mh"], self.x, ct=DT, prompt=prompt, residual=self.res, out_dtype=dtypes.fp32)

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
    g = self.graphs.get(prompt)
    if g is None:
      with self.dev.graph(profile=self.profile) as g: self.enqueue(prompt)
      self.graphs[prompt] = g
    g().wait(30)
    if not logits:
      a = self.amax.numpy()[:, :len(rows)]               # [cores, rows, (key, column)]
      keys = a[..., 0].view(np.int32)
      return a[keys.argmax(0), np.arange(len(rows)), 1].astype(np.int64)
    nt = self.head[1]["N"] // 32
    lg = untilize_panels(bf16_to_f32(self.logits.numpy()).reshape(1, nt, 1024), 1, nt)[:len(rows), :self.vocab]
    return np.tanh(lg / SOFTCAP) * SOFTCAP

  def enqueue(self, prompt: bool):
    """Launch one step over the table in self.htab (embedding through LM head)."""
    self.k(k_embedding, DT, panels=1, workers=DT)(weights=self.embed, output=self.emb, host_table=self.htab, table=self.tab)
    self.k(k_embed_norm, 1)(cur=self.emb, gamma=self.embed_norm, out=self.x)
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
    self.mm(self.hfin, self.head, self.logits)
    self.k(k_argmax, self.nw, nt=self.head[1]["N"] // 32, vocab=self.vocab, workers=self.nw)(
      logits=self.logits, table=self.tab, out=self.amax)


  # ---- generation ----
  def prefill(self, slot: int, tokens: list[int], start: int = 0, logits: bool = False) -> np.ndarray:
    """Feed tokens at positions start.. into slot in 32-token chunks; returns the last token's greedy next token (or
    logits)."""
    if not tokens: raise ValueError("prefill requires at least one token")
    for c in range(0, len(tokens), 32):
      chunk = tokens[c:c + 32]
      out = self.forward([(start + c + r, slot, t) for r, t in enumerate(chunk)], prompt=True, logits=logits)
    return out[-1]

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
  args = ap.parse_args()
  prompts = args.prompt or ["The capital of France is"]
  tok = load_tokenizer(args.weights)
  texts = [chat_prompt(args.weights, p) if args.chat else p for p in prompts]
  ids = [tok.encode(t, add_special_tokens=False).ids for t in texts]
  dev = bh.Device(args.device)
  m = Inkling(dev, args.weights, slots=len(ids), max_ctx=args.ctx)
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
