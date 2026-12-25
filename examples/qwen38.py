"""Qwen 3.8 27B (Qwen3.5 hybrid Gated DeltaNet + Full Attention) inference on Blackhole.

Supports single-card (TP=1) and two-card 2x400G Ethernet (TP=2), batched decode (up to 16
concurrent sequences using full 16x16 compute tiles), chunked prefill, and up to full 262,144
context length.

Offline compile:  python3 -m examples.qwen38 --check
Layer verify:     python3 -m examples.qwen38 --verify [--tp 2]
Generate:         python3 -m examples.qwen38 --prompt "The capital of France is" --tokens 64 --tp 2
"""
from __future__ import annotations
import argparse, functools, json, math, struct, time
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator
import numpy as np
import torch
from safetensors import safe_open
from tinybh import (Broadcast, CommandGraph, L1, Mut, Param, Row, RowMajor, Spec, Tensor, Tile, all_cores, bf16, bfp4,
                    bfp8, blocks, cols, coord, core, dst, dtypes, exp, f32, fpu, get_card, get_cluster, grid_2d, i32,
                    kernel, l1, lane, log, loop, maximum, minimum, noc, on, pack, rect, rsqrt, scalar, sfpu, shard,
                    sigmoid, silu, tile_idx, unpack, where, zip_tiles)
from tinybh.hw.program import L1_END
from tinybh.viz import profile_marker

# =============================================================================
# Model & Hardware Constants
# =============================================================================

CORES = 138
D, DT, D_BLK = 5120, 320, 80                # hidden_size = 5120 (320 x 16 = 80 x 64)
INTER = 17408                                # intermediate_size = 17408 (1088 x 16 = 272 x 64)
VOCAB, VOCAB_BLK = 248320, 3880             # vocab_size = 248320 (3880 x 64)
N_LAYERS = 64
EPS = 1e-6

# Full attention (layers 3, 7, ..., 63)
H_Q, H_KV, GQA, HD, HD_T = 24, 4, 6, 256, 16
ROPE_DIM, ROPE_HALF_T = 64, 2               # partial_rotary_factor = 0.25 -> first 64 dims (2 x 16 half-tiles)
ROPE_THETA = 10_000_000.0
MAX_MODEL_CTX = 262_144

# Gated DeltaNet (48 linear_attention layers)
KH, VH, GDN_REP, KD, VD = 16, 48, 3, 128, 128
KD_T, VD_T, CONV_K = 8, 8, 4
CONV_DIM = 2 * KH * KD + VH * VD            # 10240 (640 x 16 = 160 x 64)

WEIGHTS_ROOT = Path(__file__).resolve().parents[2] / "weights/qwen3.8-27b"
DEFAULT_WEIGHTS = "mixed_bfp4mlp_bfp8down_bfp8attn"

def is_full_attn(layer_idx:int) -> bool: return (layer_idx + 1) % 4 == 0
def softplus(x): return where(x > 20., x, log(1. + exp(x)))


# =============================================================================
# Weight Repacking & Dequantization Helpers
# =============================================================================

def repack_kn32_to_n64_k16(arr:np.ndarray) -> np.ndarray:
  """Byte-exact repack of kn_tiles_32x32_v1 [Kt32, Nt32, 64+4*M] -> [Nt32//2, Kt32*2, 64+4*M] (4 faces of 16x16)."""
  kt32, nt32, bsz = arr.shape
  assert nt32 % 2 == 0, f"expected even Nt32, got {nt32}"
  m = (bsz - 64) // 4
  exps = arr[:, :, :64].reshape(kt32, nt32 // 2, 2, 2, 2, 16)
  mants = arr[:, :, 64:].reshape(kt32, nt32 // 2, 2, 2, 2, m)
  exps = exps.transpose(1, 0, 3, 2, 4, 5).reshape(nt32 // 2, kt32 * 2, 64)
  mants = mants.transpose(1, 0, 3, 2, 4, 5).reshape(nt32 // 2, kt32 * 2, 4 * m)
  return np.ascontiguousarray(np.concatenate([exps, mants], axis=-1))

def dequant_kn32(arr:np.ndarray, fmt:str) -> np.ndarray:
  """Dequantize kn_tiles_32x32_v1 [Kt32, Nt32, bsz] into float32 [K, N] matching exact chip values."""
  kt32, nt32, bsz = arr.shape
  e = arr[:, :, :64].reshape(kt32, nt32, 2, 2, 16, 1).astype(np.int32)
  if fmt == "bfp8_b":
    m = arr[:, :, 64:].reshape(kt32, nt32, 2, 2, 16, 16)
    sign = np.where((m & 0x80) != 0, -1.0, 1.0).astype(np.float32)
    val = sign * (m & 0x7f).astype(np.float32) * np.ldexp(np.float32(1.0), e - 127 - 6)
  elif fmt == "bfp4_b":
    mp = arr[:, :, 64:].reshape(kt32, nt32, 2, 2, 16, 8)
    m = np.empty((kt32, nt32, 2, 2, 16, 16), dtype=np.uint8)
    m[..., 0::2], m[..., 1::2] = mp & 0xf, (mp >> 4) & 0xf
    sign = np.where((m & 0x8) != 0, -1.0, 1.0).astype(np.float32)
    val = sign * (m & 0x7).astype(np.float32) * np.ldexp(np.float32(1.0), e - 127 - 2)
  else:
    raise ValueError(f"unknown bfp fmt {fmt}")
  # (kt32, nt32, k2, n2, k16, n16) -> (kt32, k2, k16, nt32, n2, n16) -> (K, N)
  return val.transpose(0, 2, 4, 1, 3, 5).reshape(kt32 * 32, nt32 * 32)

def faces_bf16(w_nk:torch.Tensor, n:int=4) -> np.ndarray:
  """[N, K] -> bf16 uint16 [N/(16*n), K/16, n, 16(k), 16(n)] for x @ W."""
  a = w_nk.to(torch.bfloat16).view(torch.uint16).numpy()
  a = np.pad(a, ((0, -a.shape[0] % (16 * n)), (0, 0)))
  return np.ascontiguousarray(a.reshape(-1, n, 16, a.shape[1] // 16, 16).transpose(0, 3, 1, 4, 2))

def rope_tables(max_ctx:int) -> tuple[np.ndarray, np.ndarray]:
  """Precompute partial RoPE cos/sin [max_ctx, 2, 1, 16] float32 for first 64 dims."""
  inv = 1.0 / (ROPE_THETA ** (np.arange(0, ROPE_DIM, 2, dtype=np.float64) / ROPE_DIM))
  angles = np.arange(max_ctx, dtype=np.float64)[:, None] * inv[None, :]
  cos = np.cos(angles).astype(np.float32).reshape(max_ctx, ROPE_HALF_T, 1, 16)
  sin = np.sin(angles).astype(np.float32).reshape(max_ctx, ROPE_HALF_T, 1, 16)
  return np.ascontiguousarray(cos), np.ascontiguousarray(sin)

def tt(a:np.ndarray|torch.Tensor, *, dtype=None, shape=None, device=0) -> Tensor:
  if isinstance(a, torch.Tensor): a = (a.view(torch.uint16) if a.dtype is torch.bfloat16 else a).numpy()
  arr = np.ascontiguousarray(a, np.float32 if (a.dtype.kind == "f" and dtype is None) else a.dtype)
  return Tensor.from_numpy(arr, dtype=dtype, shape=shape, device=device)

def to_bf16_u16(a:np.ndarray) -> np.ndarray:
  return (np.ascontiguousarray(a, np.float32).view(np.uint32) >> 16).astype(np.uint16)

def from_bf16_u16(a:np.ndarray) -> np.ndarray:
  return (a.astype(np.uint32) << 16).view(np.float32)


# =============================================================================
# Core DSL Kernels: Embed, RMSNorm, Linear (TP=1/TP=2), MLP, LM Head
# =============================================================================

@kernel(cores=CORES)
def embed_tokens(table:Row[bf16, VOCAB, DT], tokens:Row[i32, "T"], out:Mut[Tile[f32, "mt", DT]]):
  """Look up T = mt*16 BF16 embeddings into FP32 residual stream Tile[f32, mt, 320]."""
  mt = out.tiles[0]
  for m, r, blk in shard(mt, 16, 20):
    tok = scalar(noc.read(tokens[m * 16 + r]).elem[0], clamp=(0, VOCAB - 1))
    raw = noc.read(table[tok, blk * 16 : (blk + 1) * 16])
    f32_l1 = l1.alloc(Row[f32, 16])
    for j in loop(16): pack(unpack.dst(raw[j]), to=f32_l1[j])
    for j in loop(16): noc.write(f32_l1[j], to=out[m, blk * 16 + j].row[r])

@functools.cache
def rmsnorm_kernel(mt:int):
  """20-way K-split centered RMSNorm (w already stores 1+weight). Exact 2x10 rect per M-tile."""
  assert 1 <= mt <= 6, f"rmsnorm_kernel supports 1 <= mt <= 6, got {mt}"
  @kernel(cores=(2 * mt, 10))
  def rmsnorm(x:Tile[f32, "mt", DT], w:Row[f32, DT], out:Mut[Tile[bf16, "mt", DT]]):
    m = core.x // 2
    kp = (core.x % 2) * 10 + core.y
    k0 = kp * 16
    xl = noc.read(x[m, k0 : k0 + 16])
    wl = noc.read(w[k0 : k0 + 16])
    ss = dst.alloc(Tile[f32])
    for j in loop(16):
      v = unpack.dst(xl[j])
      ss += v * v
    part = pack(sfpu.sum(ss, over=cols))
    gathered = l1.alloc(Tile[f32, 20])
    noc.gather(part, to=gathered[kp], root=coord(m * 2, 0))
    inv_l1 = l1.alloc(Tile[f32])
    with on(kp == 0):
      tot = dst.alloc(Tile[f32])
      for i in loop(20): tot += unpack.dst(gathered[i])
      pack(rsqrt(tot * (1.0 / D) + EPS), to=inv_l1)
    noc.broadcast(inv_l1, group=rect(m * 2, 0, 2, 10, root=coord(m * 2, 0), noc=1))
    inv = unpack.dst(inv_l1)
    out_l1 = l1.alloc(Tile[bf16, 16])
    for j in loop(16):
      pack(unpack.dst(xl[j]) * inv * unpack.dst(wl[j]), to=out_l1[j])
    noc.write(out_l1, to=out[m, k0 : k0 + 16])
  return rmsnorm

@kernel(cores=CORES)
def rmsnorm_prefill(x:Tile[f32, "mt", DT], w:Row[f32, DT], out:Mut[Tile[bf16, "mt", DT]]):
  """4-tile vectorized centered RMSNorm for prefill (mt >= 8): 1 DRAM read, 0 collectives."""
  mt = x.tiles[0]
  wl = noc.read(w, multicast=all_cores()).chunk(4)
  xv, ov = x.chunk(4, axis=1), out.chunk(4, axis=1)
  for m in shard(mt):
    xl = noc.read(xv[m])
    ss = dst.alloc(Tile[f32])
    for j in loop(DT // 4):
      v = unpack.dst(xl[j])
      ss += sfpu.sum(v * v, over=(0, cols))
    inv_l1 = pack(rsqrt(ss * (1.0 / D) + EPS))
    ol = l1.alloc(Tile[bf16, DT // 4, 4])
    for j in loop(DT // 4):
      pack(unpack.dst(xl[j]) * unpack.dst(inv_l1) * unpack.dst(wl[j]), to=ol[j])
    noc.write(ol, to=ov[m])

def gemm_grid(mb, nb, rm, rn, folded):
  if not folded:
    yield from grid_2d(mb, nb, step=(rm, rn))
    return
  # Fit 16 logical rows x 8 logical columns (128 cores) onto the 14x10-2 P150A grid!
  rows, cols_g = mb // (16 * rm), nb // (8 * rn)
  with on(core.x < 8):
    row = rect(0, core.y, 8, 1, root=coord(core.y % 8, core.y))
    col = rect(core.x, 0, 1, 10, root=coord(core.x, core.x + 1), noc=1)
    for i in loop(rows):
      for j in loop(cols_g): yield (16 * i + core.y) * rm, (8 * j + core.x) * rn, row, col
  with on((core.x >= 8) & (core.y < 8)):
    row = rect(core.x, 0, 1, 8, root=coord(core.x, core.x - 8))
    col = rect(8, core.y, 6, 1, root=coord(8 + (core.y + 1) % 6, core.y), noc=1)
    for i in loop(rows):
      for j in loop(cols_g): yield (16 * i + 10 + core.x - 8) * rm, (8 * j + core.y) * rn, row, col
  m0, n0 = rows * 16 * rm, cols_g * 8 * rn
  if m0 < mb:
    for m, n, row, col in grid_2d(mb - m0, nb, step=(rm, rn)): yield m0 + m, n, row, col
  if n0 < nb:
    for m, n, row, col in grid_2d(m0, nb - n0, step=(rm, rn)): yield m, n0 + n, row, col

def product_m(left, weights, fidelity, mh):
  """(mh*16 x K_slab) @ (K_slab x 64) with double-buffered Dst."""
  acc = dst.alloc(Tile[f32, mh, 4], stages=2)
  for k in loop(left.tiles[1]):
    b = unpack.b(left[:, k])
    a = unpack.a(weights[k])
    fpu.mvmul(acc, b, a, fidelity=fidelity)
  return acc

@kernel(cores=CORES)
def gemm_prefill(x:Tile[bf16, "mt", "K"], W:Tile[bfp8 | bfp4 | bf16, "nb", "K", 4],
                 out:Mut[Tile[bf16 | f32, "mt", "nb", 4]], *, mh=4, rm=1, rn=2, slab=32, fidelity=2, add_out=False, folded=False):
  """2D-multicast GEMM: rows share X on NoC0, cols share W on NoC1, double-buffered Dst + L1 acc."""
  (mt, K), nb = x.tiles, W.tiles[0]
  mb = mt // mh
  xv = x.axes(mb, mh, K)
  ov = out.axes(mb, mh, nb, 4)
  x_stages = 2 if mh * slab * 512 * 4 > 192 * 1024 else 4
  for m, n, share_x, share_w in gemm_grid(mb, nb, rm, rn, folded):
    buf = l1.alloc(Tile[out.dtype, rm, rn, mh, 4])
    if add_out:
      for r in loop(rm):
        for j in loop(rn): noc.read(ov[m + r, :, n + j], to=buf[r, j])
    for span in blocks(K, slab):
      ws = noc.read(W[n : n + rn, span], multicast=share_w, stages=2)
      for r in loop(rm):
        xs = noc.read(xv[m + r, :, span], multicast=share_x, stages=x_stages)
        for j in loop(rn):
          acc = product_m(xs, ws[j], fidelity, mh)
          pack(acc, to=buf[r, j], add=True if add_out else span.start > 0)
    for r in loop(rm):
      for j in loop(rn): noc.write(buf[r, j], to=ov[m + r, :, n + j])

@kernel(cores=CORES)
def mlp_gate_up_prefill(x:Tile[bf16, "mt", DT], W_gu:Tile[bfp4, "nb", 2, DT, 4],
                        out:Mut[Tile[bf16, "mt", "nb", 4]], *, mh=4, rm=1, rn=2, slab=32, folded=False):
  """2D-multicast fused SwiGLU (silu(x@Wg) * (x@Wu) -> bf16), sharing X multicast across gate & up."""
  mt, nb = x.tiles[0], W_gu.tiles[0]
  mb = mt // mh
  xv = x.axes(mb, mh, DT)
  ov = out.axes(mb, mh, nb, 4)
  x_stages = 2 if mh * slab * 512 * 4 > 192 * 1024 else 4
  for m, n, share_x, share_w in gemm_grid(mb, nb, rm, rn, folded):
    gb = l1.alloc(Tile[f32, rm, rn, mh, 4])
    ub = l1.alloc(Tile[f32, rm, rn, mh, 4])
    for span in blocks(DT, slab):
      wg = noc.read(W_gu[n : n + rn, 0, span], multicast=share_w, stages=2)
      wu = noc.read(W_gu[n : n + rn, 1, span], multicast=share_w, stages=2)
      for r in loop(rm):
        xs = noc.read(xv[m + r, :, span], multicast=share_x, stages=x_stages)
        for j in loop(rn):
          pack(product_m(xs, wg[j], 1, mh), to=gb[r, j], add=span.start > 0)
          pack(product_m(xs, wu[j], 1, mh), to=ub[r, j], add=span.start > 0)
    ob = l1.alloc(Tile[bf16, mh, 4])
    for r in loop(rm):
      for j in loop(rn):
        for i in loop(mh):
          pack(silu(unpack.dst(gb[r, j, i])) * unpack.dst(ub[r, j, i]), to=ob[i])
        noc.write(ob, to=ov[m + r, :, n + j])

@kernel(cores=CORES)
def rmsnorm_prefill_4(x:Tile[f32, "mt", DT], w:Row[f32, DT], out:Mut[Tile[bf16, "mb", DT, 4]]):
  """100-core centered RMSNorm writing contiguous (mb, DT, 4) layout with 4-tile vectorized SFPU."""
  mt, mb = x.tiles[0], out.tiles[0]
  kp_n = 10 if mb == 10 else 5 if mb == 20 else 2
  k_per = DT // kp_n
  n_cols = 10 if mb in (10, 20) else 8
  wl = noc.read(w, multicast=all_cores())

  with on(core.x < n_cols):
    if kp_n == 10:
      mb_i, kp, y0 = core.x, core.y, 0
    elif kp_n == 5:
      half = core.y // 5
      mb_i, kp, y0 = core.x * 2 + half, core.y % 5, half * 5
    else:
      grp = core.y // 2
      mb_i, kp, y0 = core.x * 5 + grp, core.y % 2, grp * 2
    k0 = kp * k_per
    xl = l1.alloc(Tile[f32, 4, k_per])
    part = l1.alloc(Tile[f32, 4])
    for i in range(4):
      noc.read(x[mb_i * 4 + i, k0 : k0 + k_per], to=xl[i])
      ss = dst.alloc(Tile[f32])
      for j in loop(k_per // 4):
        v = unpack.dst(xl[i, j * 4 : j * 4 + 4])
        ss += sfpu.sum(v * v, over=(0, cols))
      pack(ss, to=part[i])
    gathered = l1.alloc(Tile[f32, kp_n, 4])
    noc.gather(part, to=gathered[kp], root=coord(core.x, y0))
    inv_l1 = l1.alloc(Tile[f32, 4])
    with on(kp == 0):
      tot = dst.alloc(Tile[f32, 4])
      for p in loop(kp_n): tot += unpack.dst(gathered[p])
      pack(rsqrt(tot * (1.0 / D) + EPS), to=inv_l1)
    noc.broadcast(inv_l1, group=rect(core.x, y0, 1, kp_n, root=coord(core.x, y0), noc=1))
    ol = l1.alloc(Tile[bf16, k_per, 4])
    for jb in loop(k_per // 4):
      j0 = jb * 4
      w4 = unpack.dst(wl[k0 + j0 : k0 + j0 + 4])
      for i in range(4):
        res = unpack.dst(xl[i, j0 : j0 + 4]) * unpack.dst(inv_l1[i]) * w4
        for d in range(4): pack(res[d], to=ol[j0 + d, i])
    noc.write(ol, to=out[mb_i, k0 : k0 + k_per])

@kernel(cores=100)
def allreduce_rmsnorm_prefill_4(partial:Tile[bf16, "mt", D_BLK, 4], h:Mut[Tile[f32, "mt", DT]],
                                w:Row[f32, DT], out:Mut[Tile[bf16, "mb", DT, 4]]):
  """Fused TP=2 2x400G Ethernet AllReduce + FP32 residual add + 4-tile centered RMSNorm on 10x10=100 cores."""
  mt = partial.tiles[0]
  mb = mt // 4
  assert mt % 4 == 0 and mb in (10, 20, 40)
  p_flat = partial.flatten(1, 2)
  wl = noc.read(w, multicast=all_cores())
  if mb == 10:
    kp_n, k_per, n_wv = 10, DT // 10, 1
  else:
    kp_n, k_per, n_wv = 5, DT // 5, mb // 20
  chunk_k = 32
  n_ch = k_per // chunk_k

  if kp_n == 10:
    mb_base, kp, y0 = core.x, core.y, 0
  else:
    half = core.y // 5
    mb_base, kp, y0 = core.x * 2 + half, core.y % 5, half * 5
  k0 = kp * k_per
  xl = l1.alloc(Tile[f32, 4, k_per])
  part = l1.alloc(Tile[f32, 4])
  peer = l1.alloc(Tile[bf16, chunk_k], stages=2)
  gathered = l1.alloc(Tile[f32, kp_n, 4])
  inv_l1 = l1.alloc(Tile[f32, 4])
  ol = l1.alloc(Tile[bf16, k_per, 4])

  for wv in loop(n_wv):
    mb_i = wv * 20 + mb_base
    for i in loop(4):
      m = mb_i * 4 + i
      ss = dst.alloc(Tile[f32])
      for ch in loop(n_ch):
        c0 = ch * chunk_k
        loc = noc.read(p_flat[m, k0 + c0 : k0 + c0 + chunk_k], stages=2)
        res = noc.read(h[m, k0 + c0 : k0 + c0 + chunk_k], stages=2)
        noc.send(loc, to=peer, peer=core.remote())
        for jb in loop(chunk_k // 4):
          j0 = jb * 4
          v = unpack.dst(res[j0 : j0 + 4]) + unpack.dst(loc[j0 : j0 + 4]) + unpack.dst(peer[j0 : j0 + 4])
          pack(v, to=xl[i, c0 + j0 : c0 + j0 + 4])
          ss += sfpu.sum(v * v, over=(0, cols))
        noc.write(xl[i, c0 : c0 + chunk_k], to=h[m, k0 + c0 : k0 + c0 + chunk_k])
      pack(ss, to=part[i])
    noc.gather(part, to=gathered[kp], root=coord(core.x, y0))
    with on(kp == 0):
      tot = dst.alloc(Tile[f32, 4])
      for p in loop(kp_n): tot += unpack.dst(gathered[p])
      pack(rsqrt(tot * (1.0 / D) + EPS), to=inv_l1)
    noc.broadcast(inv_l1, group=rect(core.x, y0, 1, kp_n, root=coord(core.x, y0), noc=1))
    for jb in loop(k_per // 4):
      j0 = jb * 4
      w4 = unpack.dst(wl[k0 + j0 : k0 + j0 + 4])
      for i in range(4):
        res = unpack.dst(xl[i, j0 : j0 + 4]) * unpack.dst(inv_l1[i]) * w4
        for d in range(4): pack(res[d], to=ol[j0 + d, i])
    noc.write(ol, to=out[mb_i, k0 : k0 + k_per])

@kernel(cores=CORES)
def gemm_peak_prefill(a:Tile[bf16, 10, "rm", "kt", 4],
                      b:Tile[bfp8 | bfp4 | bf16, "nb", "kt", 4],
                      c:Mut[Tile[bf16 | f32, "mt", "nb", 4]],
                      *, slab:int=16, slab_last:int=48, b_stages:int=2, a_stages:int=4,
                      fidelity:int=2, add_out:bool=False):
  """13x10 matmul_peak-style prefill GEMM: contiguous (10, rm, kt, 4) A, full 4x4 Dst ping-pong, pinned Stage 2."""
  rm, kt = a.tiles[1], a.tiles[2]
  nb = b.tiles[0]
  rn = (nb + 12) // 13
  cols_g = (nb + rn - 1) // rn
  kt_main = kt - slab_last
  n_slabs = kt_main // slab
  cv = c.axes(10, rm, 4, nb, 4)

  with on(core.x < cols_g):
    share_x = rect(0, core.y, cols_g, 1, root=coord(core.y % cols_g, core.y), noc=0)
    share_w = rect(core.x, 0, 1, 10, root=coord(core.x, (core.x + 1) % 10), noc=1)
    n_start = core.x * rn
    n0 = n_start.clamp(0, nb - rn)
    buf = l1.alloc(Tile[c.dtype, rm, rn, 4, 4])
    if add_out:
      for r in loop(rm):
        for j in loop(rn): noc.read(cv[core.y, r, :, n0 + j], to=buf[r, j])
    lb_last_spec = Tile[b.dtype, rn, slab_last, 4]
    la_last_spec = Tile[a.dtype, slab_last, 4]
    lb_last_at = (L1_END - lb_last_spec.nbytes) & ~63
    la_last_at = (lb_last_at - la_last_spec.nbytes * 2) & ~63
    lb_last = l1.alloc(lb_last_spec, at=lb_last_at)
    la_last = l1.alloc(la_last_spec, stages=2, at=la_last_at)

    for s in loop(n_slabs):
      k0 = s * slab
      lb = noc.read(b[n0 : n0 + rn, k0 : k0 + slab], multicast=share_w, stages=b_stages)
      for r in loop(rm):
        la = noc.read(a[core.y, r, k0 : k0 + slab], multicast=share_x, stages=a_stages)
        for j in loop(rn):
          acc = dst.alloc(Tile[f32, 4, 4], stages=2)
          for k in loop(slab): fpu.mvmul(acc, unpack.b(la[k]), unpack.a(lb[j, k]), fidelity=fidelity)
          pack(acc, to=buf[r, j], add=True if add_out else s > 0)

    noc.read(b[n0 : n0 + rn, kt_main:kt], to=lb_last, multicast=share_w)
    for r in loop(rm):
      noc.read(a[core.y, r, kt_main:kt], to=la_last, multicast=share_x)
      for j in loop(rn):
        acc = dst.alloc(Tile[f32, 4, 4], stages=2)
        for k in loop(slab_last): fpu.mvmul(acc, unpack.b(la_last[k]), unpack.a(lb_last[j, k]), fidelity=fidelity)
        pack(acc, to=buf[r, j], add=True)
        noc.write(buf[r, j], to=cv[core.y, r, :, n0 + j], where=(n0 + j) >= n_start)

@kernel(cores=CORES)
def mlp_gu_peak_prefill(a:Tile[bf16, 10, "rm", DT, 4],
                        W_gu:Tile[bfp4, "nb", 2, DT, 4],
                        out:Mut[Tile[bf16, 10, "rm", "nb", 4, 4]],
                        *, slab:int=16, slab_last:int=32, b_stages:int=2, a_stages:int=4):
  """13x10 matmul_peak-style BFP4 SwiGLU: separate <=256 KiB gb/ub rings, full Dst ping-pong, outputs (10, rm, nb*4, 4)."""
  rm, nb = a.tiles[1], W_gu.tiles[0]
  rn = (nb + 12) // 13
  cols_g = (nb + rn - 1) // rn
  kt_main = DT - slab_last
  n_slabs = kt_main // slab

  with on(core.x < cols_g):
    share_x = rect(0, core.y, cols_g, 1, root=coord(core.y % cols_g, core.y), noc=0)
    share_w = rect(core.x, 0, 1, 10, root=coord(core.x, (core.x + 1) % 10), noc=1)
    n_start = core.x * rn
    n0 = n_start.clamp(0, nb - rn)
    gb = l1.alloc(Tile[bf16, rm, rn, 4, 4])
    ub = l1.alloc(Tile[bf16, rm, rn, 4, 4])

    wg_last_spec = Tile[bfp4, rn, slab_last, 4]
    la_last_spec = Tile[bf16, slab_last, 4]
    wg_last_at = (L1_END - wg_last_spec.nbytes) & ~63
    wu_last_at = (wg_last_at - wg_last_spec.nbytes) & ~63
    la_last_at = (wu_last_at - la_last_spec.nbytes * 2) & ~63
    wg_last = l1.alloc(wg_last_spec, at=wg_last_at)
    wu_last = l1.alloc(wg_last_spec, at=wu_last_at)
    la_last = l1.alloc(la_last_spec, stages=2, at=la_last_at)

    for s in loop(n_slabs):
      k0 = s * slab
      wg = noc.read(W_gu[n0 : n0 + rn, 0, k0 : k0 + slab], multicast=share_w, stages=b_stages)
      wu = noc.read(W_gu[n0 : n0 + rn, 1, k0 : k0 + slab], multicast=share_w, stages=b_stages)
      for r in loop(rm):
        la = noc.read(a[core.y, r, k0 : k0 + slab], multicast=share_x, stages=a_stages)
        for j in loop(rn):
          ag = dst.alloc(Tile[f32, 4, 4], stages=2)
          for k in loop(slab): fpu.mvmul(ag, unpack.b(la[k]), unpack.a(wg[j, k]), fidelity=1)
          pack(ag, to=gb[r, j], add=s > 0)
        for j in loop(rn):
          au = dst.alloc(Tile[f32, 4, 4], stages=2)
          for k in loop(slab): fpu.mvmul(au, unpack.b(la[k]), unpack.a(wu[j, k]), fidelity=1)
          pack(au, to=ub[r, j], add=s > 0)

    noc.read(W_gu[n0 : n0 + rn, 0, kt_main:DT], to=wg_last, multicast=share_w)
    noc.read(W_gu[n0 : n0 + rn, 1, kt_main:DT], to=wu_last, multicast=share_w)
    for r in loop(rm):
      noc.read(a[core.y, r, kt_main:DT], to=la_last, multicast=share_x)
      for j in loop(rn):
        ag = dst.alloc(Tile[f32, 4, 4], stages=2)
        for k in loop(slab_last): fpu.mvmul(ag, unpack.b(la_last[k]), unpack.a(wg_last[j, k]), fidelity=1)
        pack(ag, to=gb[r, j], add=True)
      for j in loop(rn):
        au = dst.alloc(Tile[f32, 4, 4], stages=2)
        for k in loop(slab_last): fpu.mvmul(au, unpack.b(la_last[k]), unpack.a(wu_last[j, k]), fidelity=1)
        pack(au, to=ub[r, j], add=True)

    ob = l1.alloc(Tile[bf16, 4, 4], stages=4)
    for r in loop(rm):
      for j in loop(rn):
        for i in loop(4):
          res = silu(unpack.dst(gb[r, j, i])) * unpack.dst(ub[r, j, i])
          for kn in range(4): pack(res[kn], to=ob[kn, i])
        noc.write(ob, to=out[core.y, r, n0 + j], where=(n0 + j) >= n_start)

@kernel(cores=CORES)
def ba_prefill_4(x:Tile[bf16, "mb", DT, 4], W:Tile[bf16, 2, DT, 4], out:Mut[Tile[f32, "mt", 2, 4]]):
  """80-core K-split ba_proj sharing X across both N-blocks (1x X DRAM read, 4x4 Dst ping-pong)."""
  mb = x.tiles[0]
  ov = out.axes(mb, 4, 2, 4)
  ks = 4 if mb <= 20 else 2
  k_per = DT // ks
  n_cols = 10 if mb <= 20 else 8
  max_y = 4 if mb == 10 else 8 if mb == 20 else 10

  with on((core.x < n_cols) & (core.y < max_y)):
    if mb == 10:
      mb_i, kp, y0 = core.x, core.y, 0
    elif mb == 20:
      half = core.y // 4
      mb_i, kp, y0 = core.x * 2 + half, core.y % 4, half * 4
    else:
      grp = core.y // 2
      mb_i, kp, y0 = core.x * 5 + grp, core.y % 2, grp * 2
    k0 = kp * k_per
    part = l1.alloc(Tile[f32, 2, 4, 4])
    for s in loop(k_per // 16):
      la = noc.read(x[mb_i, k0 + s * 16 : k0 + (s + 1) * 16], stages=2)
      lb = noc.read(W[:, k0 + s * 16 : k0 + (s + 1) * 16], stages=2)
      for n in loop(2):
        acc = dst.alloc(Tile[f32, 4, 4], stages=2)
        for k in loop(16): fpu.mvmul(acc, unpack.b(la[k]), unpack.a(lb[n, k]), fidelity=2)
        pack(acc, to=part[n], add=s > 0)
    gathered = l1.alloc(Tile[f32, ks, 2, 4, 4])
    noc.gather(part, to=gathered[kp], root=coord(core.x, y0))
    with on(kp == 0):
      for n in loop(2):
        res = l1.alloc(Tile[f32, 4, 4])
        for i in loop(4):
          tot = dst.alloc(Tile[f32, 4])
          for p in loop(ks): tot += unpack.dst(gathered[p, n, i])
          pack(tot, to=res[i])
        noc.write(res, to=ov[mb_i, :, n])

@kernel(cores=CORES)
def allreduce_add(partial:Tile[bf16 | f32, "mt", D_BLK, 4], out:Mut[Tile[f32, "mt", D_BLK, 4]]):
  """Symmetric 2x400G Ethernet AllReduce (32-tile = 16 KiB BF16 rounds) + FP32 residual add."""
  chunk_t = 32
  p_flat = partial.flatten(0, 2).chunk(chunk_t)
  o_flat = out.flatten(0, 2).chunk(chunk_t)
  n_blks = p_flat.tiles[0]
  for j in shard(n_blks, uniform=True):
    loc = noc.read(p_flat[j], stages=2)
    res = noc.read(o_flat[j], stages=2)
    if partial.dtype is bf16:
      send = loc
    else:
      send = l1.alloc(Tile[bf16, chunk_t], stages=2)
      for k in loop(chunk_t // 4):
        k0 = k * 4
        pack(unpack.dst(loc[k0 : k0 + 4]), to=send[k0 : k0 + 4])
    peer = l1.alloc(Tile[bf16, chunk_t], stages=2)
    noc.send(send, to=peer, peer=core.remote())
    out_l1 = l1.alloc(Tile[f32, chunk_t], stages=2)
    for k in loop(chunk_t // 4):
      k0 = k * 4
      pack(unpack.dst(res[k0 : k0 + 4]) + unpack.dst(send[k0 : k0 + 4]) + unpack.dst(peer[k0 : k0 + 4]),
           to=out_l1[k0 : k0 + 4])
    noc.write(out_l1, to=o_flat[j], where=j.active)

@kernel(cores=CORES)
def linear_proj(x:Tile[bf16, "mt", "K"], W:Tile[bfp8 | bfp4 | bf16, "nb", "K", 4],
                out:Mut[Tile[f32, "mt", "nb", 4]], *, slab=8, fidelity=2, add_res=False, tp=1):
  """Unified BFP8/BFP4/BF16 linear projection with optional TP=2 AllReduce and in-place residual add."""
  (mt, K), nb = x.tiles, W.tiles[0]
  if mt == 1 and x.nbytes <= 600 * 1024:
    x_l1 = noc.read(x[0], multicast=all_cores())
    if tp > 1:
      # Row-major core ordering spreads nb=80 across all 14 columns (both DRAM sides) and skips dummy reads!
      rm_id = where(core.y < 8, core.y * 14 + core.x, 112 + (core.y - 8) * 13 + core.x)
      waves = (nb + CORES - 1) // CORES
      for wave in loop(waves):
        raw = rm_id + wave * CORES
        active = raw < nb
        job = raw.clamp(0, nb - 1)
        local_l1 = l1.alloc(Tile[f32, 4])
        with on(active):
          acc = dst.alloc(Tile[f32, 4])
          for span in blocks(K, slab):
            ws = noc.read(W[job, span], stages=3)
            for xi, wi in zip_tiles(x_l1[span], ws):
              fpu.mvmul(acc, unpack.b(xi), unpack.a(wi), fidelity=fidelity)
          pack(acc, to=local_l1)
        with on(~active):
          pack(dst.alloc(Tile[f32, 4]), to=local_l1)
        peer_l1 = l1.alloc(Tile[f32, 4])
        noc.send(local_l1, to=peer_l1, peer=core.remote())
        with on(active):
          acc2 = unpack.dst(local_l1) + unpack.dst(peer_l1)
          if add_res: acc2 += unpack.dst(noc.read(out[0, job]))
          noc.write(pack(acc2), to=out[0, job])
    else:
      for job in shard(nb):
        acc = dst.alloc(Tile[f32, 4])
        for span in blocks(K, slab):
          ws = noc.read(W[job, span], stages=3)
          for xi, wi in zip_tiles(x_l1[span], ws):
            fpu.mvmul(acc, unpack.b(xi), unpack.a(wi), fidelity=fidelity)
        if add_res:
          acc += unpack.dst(noc.read(out[0, job]))
        noc.write(pack(acc), to=out[0, job])
  else:
    bm = math.gcd(mt, 2)
    for mb, job in shard(mt // bm, nb, uniform=(tp > 1)):
      acc = dst.alloc(Tile[f32, bm, 4])
      for span in blocks(K, slab):
        ws = noc.read(W[job, span], stages=3)
        xs = noc.read(x[mb * bm : (mb + 1) * bm, span], stages=2)
        for k in loop(span.length):
          a = unpack.a(ws[k])
          for i in range(bm):
            fpu.mvmul(acc[i], unpack.b(xs[i, k]), a, fidelity=fidelity)
      if tp > 1:
        local_l1 = pack(acc)
        peer_l1 = l1.alloc(Tile[f32, bm, 4])
        noc.send(local_l1, to=peer_l1, peer=core.remote())
        for i in range(bm): acc[i] += unpack.dst(peer_l1[i])
      if add_res:
        res_l1 = noc.read(out[mb * bm : (mb + 1) * bm, job])
        for i in range(bm): acc[i] += unpack.dst(res_l1[i])
      noc.write(pack(acc), to=out[mb * bm : (mb + 1) * bm, job], where=job.active)

@kernel(cores=CORES)
def mlp_gate_up(x:Tile[bf16, "mt", DT], W_gu:Tile[bfp4, "nb", 2, DT, 4],
                out:Mut[Tile[bf16, "mt", "nb", 4]], *, slab=8):
  """Fused silu(x @ W_gate) * (x @ W_up) sharing SrcB; BFP4 is exact at fidelity=1."""
  mt, nb = x.tiles[0], W_gu.tiles[0]
  if mt == 1:
    x_l1 = noc.read(x[0], multicast=all_cores())
    for job in shard(nb):
      g, u = dst.alloc(Tile[f32, 4]), dst.alloc(Tile[f32, 4])
      for span in blocks(DT, slab):
        wg = noc.read(W_gu[job, 0, span], stages=3)
        wu = noc.read(W_gu[job, 1, span], stages=3)
        for xi, gi, ui in zip_tiles(x_l1[span], wg, wu):
          b = unpack.b(xi)
          fpu.mvmul(g, b, unpack.a(gi), fidelity=1)
          fpu.mvmul(u, b, unpack.a(ui), fidelity=1)
      noc.write(pack(silu(g) * u, dtype=bf16), to=out[0, job])
  else:
    for m, job in shard(mt, nb):
      g, u = dst.alloc(Tile[f32, 4]), dst.alloc(Tile[f32, 4])
      for span in blocks(DT, slab):
        xs = noc.read(x[m, span], stages=2)
        wg = noc.read(W_gu[job, 0, span], stages=3)
        wu = noc.read(W_gu[job, 1, span], stages=3)
        for xi, gi, ui in zip_tiles(xs, wg, wu):
          b = unpack.b(xi)
          fpu.mvmul(g, b, unpack.a(gi), fidelity=1)
          fpu.mvmul(u, b, unpack.a(ui), fidelity=1)
      noc.write(pack(silu(g) * u, dtype=bf16), to=out[m, job])

@kernel(cores=CORES)
def lm_head_argmax(x:Tile[bf16, 1, DT], W:Tile[bf16, "nb", DT, 4],
                   best_v:Mut[Tile[f32, CORES, 4]], best_i:Mut[Tile[i32, CORES, 4]], *, slab=8):
  """Compute vocab logits in BF16 and track per-core argmax across all 16 batch rows."""
  nb = W.tiles[0]
  x_l1 = noc.read(x[0], multicast=all_cores())
  top = dst.alloc(Tile[f32, 4], -1e30)
  at = dst.alloc(Tile[i32, 4], 0)
  for job in shard(nb):
    acc = dst.alloc(Tile[f32, 4])
    for span in blocks(DT, slab):
      ws = noc.read(W[job, span], stages=3)
      for xi, wi in zip_tiles(x_l1[span], ws):
        fpu.mvmul(acc, unpack.b(xi), unpack.a(wi), fidelity=2)
    at.set(where(top < acc, job, at))
    top.set(maximum(top, acc))
  noc.write(pack(top), to=best_v[core.id])
  noc.write(pack(at), to=best_i[core.id])

@kernel(cores=1)
def reduce_argmax(best_v:Tile[f32, CORES, 4], best_i:Tile[i32, CORES, 4],
                  out_v:Mut[Tile[f32, 1]], out_i:Mut[Tile[i32, 1]]):
  """Reduce 138 cores x 4 tiles (64 cols) -> per-row (max_val, token_id) in col 0 of a 16x16 face."""
  _, col = tile_idx()
  top = dst.alloc(Tile[f32, 4], -1e30)
  at = dst.alloc(Tile[i32, 4], 0)
  for c in loop(CORES):
    v = unpack.dst(noc.read(best_v[c], stages=2))
    ai = unpack.dst(noc.read(best_i[c], stages=2))
    at.set(where(top < v, ai, at))
    top.set(maximum(top, v))
  # Combine 4 tiles (64 vocab offsets) per row into 1 tile
  best_val = sfpu.max(top, over=(0, cols))
  best_idx = dst.alloc(Tile[i32], 0x7fffffff)
  for t in range(4):
    cand = (at[t] << 6) + t * 16 + col
    best_idx.set(where(top[t] < best_val, best_idx, minimum(best_idx, cand)))
  # Fold 16 columns via max(-idx) -> smallest winning token id
  win_neg = sfpu.max(-best_idx.cast(f32), over=cols)
  noc.write(pack(best_val), to=out_v[0])
  noc.write(pack((-win_neg).cast(i32)), to=out_i[0])


# =============================================================================
# Gated DeltaNet Kernels (Batched Decode + Chunked WY Prefill)
# =============================================================================

@kernel(cores=CORES)
def gdn_conv_decode(qkvz:Tile[f32, 1, "qkvz_t"], conv_state:Mut[Tile[f32, 3, "conv_t"]],
                    conv_w:Row[f32, 4, "conv_t"], qkv_out:Mut[Tile[f32, 1, "conv_t"]]):
  """4-tap causal depthwise conv1d + SiLU for up to 16 batched decode sequences."""
  conv_t = conv_w.tiles[1]
  for blk in shard(conv_t // 4):
    c0 = blk * 4
    s0 = noc.read(conv_state[0, c0 : c0 + 4])
    s1 = noc.read(conv_state[1, c0 : c0 + 4])
    s2 = noc.read(conv_state[2, c0 : c0 + 4])
    cur = noc.read(qkvz[0, c0 : c0 + 4])
    w = noc.read(conv_w[:, c0 : c0 + 4])
    y = dst.alloc(Tile[f32, 4])
    for src, wk in ((s0, w[0]), (s1, w[1]), (s2, w[2]), (cur, w[3])):
      y += unpack.dst(src) * unpack.dst(wk)
    noc.write(pack(silu(y)), to=qkv_out[0, c0 : c0 + 4])
    noc.write(s1, to=conv_state[0, c0 : c0 + 4])
    noc.write(s2, to=conv_state[1, c0 : c0 + 4])
    noc.write(cur, to=conv_state[2, c0 : c0 + 4])

@kernel(cores=CORES)
def gdn_conv_prefill(qkvz:Tile[bf16 | f32, "mt", "qkvz_t"], conv_state:Mut[Tile[f32, 3, "conv_t"]],
                     conv_w:Row[f32, 4, "conv_t"], conv_shifts:Tile[bf16, 6],
                     qkv_out:Mut[Tile[bf16 | f32, "mt", "conv_t"]], live:int, slot:int):
  """4-tap causal depthwise conv1d + SiLU: 80-core 4-channel LoFi shift-matrix FPU + 2 KiB pipelined DRAM."""
  mt, conv_t = qkv_out.tiles
  M = mt * 16
  slot = slot.clamp(0, 15)
  live = live.clamp(1, M)
  sh_l1 = noc.read(conv_shifts, multicast=all_cores())

  for blk in shard(conv_t // 4):
    c0 = blk * 4
    w = noc.read(conv_w[:, c0 : c0 + 4])
    cs_in = l1.alloc(Row[f32, 3, 4])
    for k in loop(3):
      for ci in range(4): noc.read(conv_state[k, c0 + ci].row[slot], to=cs_in[k, ci])
    prev = l1.alloc(Tile[bf16, 4])
    pack(dst.alloc(Tile[f32, 4]), to=prev)
    for k in range(3):
      for ci in range(4): pack(unpack.dst(cs_in[k, ci]), to=prev[ci].row[13 + k])
    y_l1 = l1.alloc(Tile[f32, 4])
    out_l1 = l1.alloc(Tile[qkv_out.dtype, 4], stages=2)
    for m in loop(mt):
      cur = noc.read(qkvz[m, c0 : c0 + 4], stages=2)
      pack(unpack.dst(cur) * unpack.dst(w[3]), to=y_l1)
      for d in range(3):
        sh = dst.alloc(Tile[f32, 4])
        fpu.mvmul(sh, unpack.b(sh_l1[d]), unpack.a(cur), fidelity=2)
        fpu.mvmul(sh, unpack.b(sh_l1[d + 3]), unpack.a(prev), fidelity=2)
        pack(sh * unpack.dst(w[2 - d]), to=y_l1, add=True)
      pack(silu(unpack.dst(y_l1)), to=out_l1)
      noc.write(out_l1, to=qkv_out[m, c0 : c0 + 4])
      pack(unpack.dst(cur), to=prev)
    from_q = l1.alloc(Row[qkvz.dtype, 4])
    for k in loop(3):
      tok = live - 3 + k
      t_c = tok.clamp(0, M - 1)
      m_i, r_i = t_c // 16, t_c % 16
      for ci in range(4): noc.read(qkvz[m_i, c0 + ci].row[r_i], to=from_q[ci])
      old_k = (3 + tok).clamp(0, 2)
      val = where(tok >= 0, unpack.dst(from_q), unpack.dst(cs_in[old_k]))
      out_cs = pack(val, dtype=f32)
      for ci in range(4): noc.write(out_cs[ci], to=conv_state[k, c0 + ci].row[slot])

@kernel(cores=CORES)
def gdn_decode(S:Mut[Tile[f32, "slots", "vh", VD_T, KD_T]], qkv:Tile[f32, 1, "conv_t"],
               qkvz:Tile[f32, 1, "qkvz_t"], ba:Tile[f32, 1, 2, 4],
               A_neg:Row[f32, 4], dt_bias:Row[f32, 4], norm_w:Row[f32, VD_T],
               out:Mut[Tile[bf16, 1, "z_t"]]):
  """Native SFPU FP32 Gated DeltaNet recurrent step + fused Gated RMSNorm for `slots` sequences."""
  slots, vh = S.tiles[0], S.tiles[1]
  kh_total = vh // GDN_REP
  k_off = kh_total * KD_T
  v_off = 2 * k_off
  z_off = qkv.tiles[1]
  nw_l1 = noc.read(norm_w, multicast=all_cores())
  aneg_l1 = noc.read(A_neg, multicast=all_cores())
  dt_l1 = noc.read(dt_bias, multicast=all_cores())

  for b, h in shard(slots, vh):
    kh = h // GDN_REP
    q_l1, k_l1 = l1.alloc(Row[f32, KD_T]), l1.alloc(Row[f32, KD_T])
    for ki in loop(KD_T):
      noc.read(qkv[0, kh * KD_T + ki].row[b], to=q_l1[ki])
      noc.read(qkv[0, k_off + kh * KD_T + ki].row[b], to=k_l1[ki])
    q, k = unpack.dst(q_l1), unpack.dst(k_l1)
    qn = q * (rsqrt(sfpu.sum(q * q, over=all) + EPS) * (KD ** -0.5))
    kn = k * rsqrt(sfpu.sum(k * k, over=all) + EPS)
    kb, qb = l1.alloc(Tile[f32, KD_T]), l1.alloc(Tile[f32, KD_T])
    for ki in range(KD_T):
      pack(kn[ki].bcast(Broadcast.ROW), to=kb[ki])
      pack(qn[ki].bcast(Broadcast.ROW), to=qb[ki])

    b_row = noc.read(ba[0, 0, h // 16].row[b])
    a_row = noc.read(ba[0, 1, h // 16].row[b])
    h_mod = h % 16
    decay_l1 = pack(exp(aneg_l1[h // 16].elem[h_mod] * softplus(a_row.elem[h_mod] + dt_l1[h // 16].elem[h_mod])).bcast(Broadcast.ROW))
    beta_l1 = pack(sigmoid(b_row.elem[h_mod]).bcast(Broadcast.ROW))

    o_rows = l1.alloc(Row[f32, VD_T])
    v_bcast = l1.alloc(Tile[f32])
    o_col_l1 = l1.alloc(Tile[f32])
    for vi in loop(VD_T):
      v_row = noc.read(qkv[0, v_off + h * VD_T + vi].row[b])
      pack(unpack.dst(v_row).bcast(Broadcast.ROW), to=v_bcast)
      v = unpack.dst(v_bcast, T=True)
      st = unpack.dst(noc.read(S[b, h, vi], stages=2))
      st *= unpack.dst(decay_l1)

      vp_acc = dst.alloc(Tile[f32])
      for ki in range(KD_T): vp_acc += st[ki] * unpack.dst(kb[ki])
      delta = unpack.dst(beta_l1) * (v - sfpu.sum(vp_acc, over=cols))

      o_acc = dst.alloc(Tile[f32])
      for ki in range(KD_T):
        st[ki].set(st[ki] + delta * unpack.dst(kb[ki]))
        o_acc += st[ki] * unpack.dst(qb[ki])

      noc.write(pack(st), to=S[b, h, vi])
      pack(sfpu.sum(o_acc, over=cols), to=o_col_l1)
      o_t = unpack.dst(o_col_l1, T=True)
      pack(o_t.row[0], to=o_rows[vi])

    # Fused Gated RMSNorm: rmsnorm(o, norm_w) * silu(z) -> bf16
    z_l1 = l1.alloc(Row[f32, VD_T])
    for vi in loop(VD_T): noc.read(qkvz[0, z_off + h * VD_T + vi].row[b], to=z_l1[vi])
    o = unpack.dst(o_rows)
    o_norm = o * rsqrt(sfpu.sum(o * o, over=all) * (1.0 / VD) + EPS) * unpack.dst(nw_l1) * silu(unpack.dst(z_l1))
    o_bf16 = pack(o_norm, dtype=bf16)
    for vi in loop(VD_T): noc.write(o_bf16[vi], to=out[0, h * VD_T + vi].row[b])

@kernel(cores=CORES)
def gdn_prep_prefill(qkv:Tile[bf16 | f32, "mt", "conv_t"], ba:Tile[f32, "mt", 2, 4],
                     A_neg:Row[f32, 4], dt_bias:Row[f32, 4], tril:Tile[bf16, 5],
                     wq_out:Mut[Tile[bf16, "vh", "mt", KD_T, 2]], u_out:Mut[Tile[bf16, "vh", "mt", VD_T]],
                     kdec_out:Mut[Tile[bf16, "vh", "mt", KD_T]],
                     qk_out:Mut[Tile[bf16, "vh", "mt"]], exp_last_out:Mut[Tile[f32, "vh", "mt"]],
                     live:int):
  """Stage 1 of chunked WY GDN: 138-core parallel WY prep using dyadic Schur inverse + fused w/qdec layout."""
  vh, mt = wq_out.tiles[0], wq_out.tiles[1]
  kh_total = vh // GDN_REP
  k_off = kh_total * KD_T
  v_off = 2 * k_off
  live = live.clamp(1, mt * 16)
  row, col = tile_idx()

  aneg_l1 = noc.read(A_neg, multicast=all_cores())
  dt_l1 = noc.read(dt_bias, multicast=all_cores())
  tril_l1 = noc.read(tril, multicast=all_cores())

  for h, c in shard(vh, mt):
    kh = h // GDN_REP
    h_blk, h_mod = h // 16, h % 16
    rem = (live - c * 16).clamp(0, 16)
    valid = row < rem

    ba_in = noc.read(ba[c, :, h_blk])
    a_col = sfpu.sum(where(col == h_mod, unpack.dst(ba_in[1]), 0.), over=cols)
    g_l1 = pack(where(valid, aneg_l1[h_blk].elem[h_mod] * softplus(a_col + dt_l1[h_blk].elem[h_mod]), 0.))
    b_col = sfpu.sum(where(col == h_mod, unpack.dst(ba_in[0]), 0.), over=cols)
    beta_l1 = pack(where(valid, sigmoid(b_col), 0.))

    cum_acc = dst.alloc(Tile[f32])
    fpu.mvmul(cum_acc, unpack.b(tril_l1[0]), unpack.a(g_l1), fidelity=2)
    cum_l1 = pack(cum_acc)
    decay_l1 = pack(where(row >= col, exp(minimum(cum_acc - unpack.dst(cum_l1, T=True), 0.)), 0.))
    exp_cum_l1 = pack(exp(unpack.dst(cum_l1)))

    qk_in = l1.alloc(Tile[qkv.dtype, 2, KD_T])
    qk_n = l1.alloc(Tile[f32, 2, KD_T])
    noc.read(qkv[c, kh * KD_T : (kh + 1) * KD_T], to=qk_in[0])
    noc.read(qkv[c, k_off + kh * KD_T : k_off + (kh + 1) * KD_T], to=qk_in[1])
    for qk_i in loop(2):
      ss = dst.alloc(Tile[f32])
      for half in loop(2):
        xh = unpack.dst(qk_in[qk_i, half * 4 : half * 4 + 4])
        ss += sfpu.sum(xh * xh, over=(0, cols))
      inv_l1 = pack(rsqrt(ss + EPS) * where(qk_i == 0, KD ** -0.5, 1.0))
      for half in loop(2):
        h0 = half * 4
        pack(where(valid, unpack.dst(qk_in[qk_i, h0 : h0 + 4]) * unpack.dst(inv_l1), 0.), to=qk_n[qk_i, h0 : h0 + 4])
    q_l1, k_l1 = qk_n[0], qk_n[1]

    kb_l1, w_l1, u_l1 = l1.alloc(Tile[f32, KD_T]), l1.alloc(Tile[f32, KD_T]), l1.alloc(Tile[f32, VD_T])
    v_in = noc.read(qkv[c, v_off + h * VD_T : v_off + (h + 1) * VD_T])
    for half in loop(2):
      h0 = half * 4
      kb_d = unpack.dst(k_l1[h0 : h0 + 4]) * unpack.dst(beta_l1)
      pack(kb_d, to=kb_l1[h0 : h0 + 4])
      pack(kb_d * unpack.dst(exp_cum_l1), to=w_l1[h0 : h0 + 4])
      pack(where(valid, unpack.dst(v_in[h0 : h0 + 4]), 0.) * unpack.dst(beta_l1), to=u_l1[h0 : h0 + 4])

    kk = dst.alloc(Tile[f32])
    for ki in loop(KD_T): fpu.mvmul(kk, unpack.b(kb_l1[ki]), unpack.a(k_l1[ki], T=True), fidelity=2)
    L_l1 = pack(where(row > col, kk * unpack.dst(decay_l1), 0.))

    # 3-level dyadic Schur complement inverse: (I + L)^{-1} with O(1) intermediates (no Neumann cancellation!)
    inv_l1 = pack(where(row == col, 1., -(unpack.dst(L_l1) * unpack.dst(tril_l1[1]))))
    for lvl in loop(3):
      L_off = pack(unpack.dst(L_l1) * unpack.dst(tril_l1[lvl + 2]))
      tmp = dst.alloc(Tile[f32])
      fpu.mvmul(tmp, unpack.b(L_off), unpack.a(inv_l1), fidelity=4)
      tmp_l1 = pack(tmp)
      upd = dst.alloc(Tile[f32])
      fpu.mvmul(upd, unpack.b(inv_l1), unpack.a(tmp_l1), fidelity=4)
      pack(unpack.dst(inv_l1) - upd, to=inv_l1)

    wq_bf, u_bf = l1.alloc(Tile[bf16, KD_T, 2]), l1.alloc(Tile[bf16, VD_T])
    for half in loop(2):
      h0 = half * 4
      wa = dst.alloc(Tile[f32, 4])
      fpu.mvmul(wa, unpack.b(inv_l1), unpack.a(w_l1[h0 : h0 + 4]), fidelity=4)
      for ki in range(4): pack(wa[ki], to=wq_bf[h0 + ki, 0])
      ua = dst.alloc(Tile[f32, 4])
      fpu.mvmul(ua, unpack.b(inv_l1), unpack.a(u_l1[h0 : h0 + 4]), fidelity=4)
      pack(ua, to=u_bf[h0 : h0 + 4])
    noc.write(u_bf, to=u_out[h, c])

    qk = dst.alloc(Tile[f32])
    for ki in loop(KD_T): fpu.mvmul(qk, unpack.b(q_l1[ki]), unpack.a(k_l1[ki], T=True), fidelity=2)
    noc.write(pack(where(row >= col, qk * unpack.dst(decay_l1), 0.), dtype=bf16), to=qk_out[h, c])

    cum_d = unpack.dst(cum_l1)
    cum_last = cum_d.bcast(Broadcast.ROW, row=15)
    noc.write(pack(exp(cum_last)), to=exp_last_out[h, c])
    exp_diff_l1 = pack(exp(minimum(cum_last - cum_d, 0.)))
    kd_bf = l1.alloc(Tile[bf16, KD_T])
    for half in loop(2):
      h0 = half * 4
      qd = unpack.dst(q_l1[h0 : h0 + 4]) * unpack.dst(exp_cum_l1)
      for ki in range(4): pack(qd[ki], to=wq_bf[h0 + ki, 1])
      pack(unpack.dst(k_l1[h0 : h0 + 4]) * unpack.dst(exp_diff_l1), to=k_l1[h0 : h0 + 4])
    noc.write(wq_bf, to=wq_out[h, c])
    for ki in loop(KD_T):
      pack(unpack.dst(k_l1[ki], T=True), to=kd_bf[ki])
    noc.write(kd_bf, to=kdec_out[h, c])

@kernel(cores=CORES)
def gdn_recur_prefill(S:Mut[Tile[f32, "slots", "vh", VD_T, KD_T]],
                      wq_in:Tile[bf16, "vh", "mt", KD_T, 2], u_in:Tile[bf16, "vh", "mt", VD_T],
                      kdec_in:Tile[bf16, "vh", "mt", KD_T],
                      qk_in:Tile[bf16, "vh", "mt"], exp_last_in:Tile[f32, "vh", "mt"],
                      qkvz:Tile[bf16 | f32, "mt", "qkvz_t"], norm_w:Row[f32, VD_T],
                      out:Mut[Tile[bf16, "mt", "z_t"]], slot:int, *, vsplit=4, layout4:bool=False):
  """Stage 2 WY GDN: 96-core V-split recurrence with 4-core multicast, fused zero-stall [w;q]@S_kv, 4-chunk RMSNorm."""
  slots, vh = S.tiles[0], S.tiles[1]
  mt, z_t = wq_in.tiles[1], out.tiles[1]
  out_4 = out.flatten().axes(mt // 4, z_t, 4) if layout4 else out
  vt_per = VD_T // vsplit
  z_off = qkvz.tiles[1] - z_t
  slot = slot.clamp(0, slots - 1)
  # Contiguous vsplit-core vertical rects on 12x8 = 96 cores so w/q/k/qk/el are multicast across all vsplit cores!
  assert (vh == 24 and vsplit == 4) or (vh == 48 and vsplit == 2)
  active = (core.x < 12) & (core.y < 8)
  grp = core.y // vsplit
  vs = core.y % vsplit
  y0 = grp * vsplit
  h = core.x * (8 // vsplit) + grp
  v0 = vs * vt_per

  nw_l1 = noc.read(norm_w, multicast=all_cores())

  with on(active):
    share_h = rect(core.x, y0, 1, vsplit, root=coord(core.x, y0), noc=1)
    S_kv = l1.alloc(Tile[f32, KD_T, vt_per])
    vnew_l1 = l1.alloc(Tile[bf16, vt_per])
    for vi in loop(vt_per):
      strip = noc.read(S[slot, h, v0 + vi], stages=2)
      for ki in loop(KD_T):
        pack(unpack.dst(strip[ki], T=True), to=S_kv[ki, vi])

    o_batch = l1.alloc(Tile[f32, 4, vt_per])
    ss_batch = l1.alloc(Tile[f32, 4])
    ss_peer = l1.alloc(Tile[f32, 4])
    out_4_l1 = l1.alloc(Tile[bf16, vt_per, 4])

    for mb_i in loop(mt // 4):
      for qi in loop(4):
        c = mb_i * 4 + qi
        wq_l1 = noc.read(wq_in[h, c], multicast=share_h, stages=2)
        u_l1 = noc.read(u_in[h, c, v0 : v0 + vt_per], stages=2)
        kdec_l1 = noc.read(kdec_in[h, c], multicast=share_h, stages=2)
        qk_l1 = noc.read(qk_in[h, c], multicast=share_h, stages=2)
        el_l1 = noc.read(exp_last_in[h, c], multicast=share_h, stages=2)

        vp_oa = dst.alloc(Tile[f32, 2, vt_per])
        for ki in loop(KD_T): fpu.mvmul(vp_oa, unpack.b(wq_l1[ki]), unpack.a(S_kv[ki]), fidelity=2)
        pack(unpack.dst(u_l1) - vp_oa[0], to=vnew_l1)
        fpu.mvmul(vp_oa[1], unpack.b(qk_l1), unpack.a(vnew_l1), fidelity=2)
        pack(vp_oa[1], to=o_batch[qi])
        pack(sfpu.sum(vp_oa[1] * vp_oa[1], over=(0, cols)), to=ss_batch[qi])

        # 4xvt_per (=8 or 16 blocks!) zero-stall S_kv update using pre-transposed BF16 kdec_T!
        for half in loop(2):
          k0 = half * 4
          sa = unpack.dst(S_kv[k0 : k0 + 4])
          sa *= unpack.dst(el_l1)
          fpu.mvmul(sa, unpack.b(kdec_l1[k0 : k0 + 4]), unpack.a(vnew_l1), fidelity=2)
          pack(sa, to=S_kv[k0 : k0 + 4])

      if vsplit >= 2:
        noc.send(ss_batch, to=ss_peer, peer=coord(core.x, y0 + (vs ^ 1)))
        pack(unpack.dst(ss_batch) + unpack.dst(ss_peer), to=ss_batch)
      if vsplit >= 4:
        noc.send(ss_batch, to=ss_peer, peer=coord(core.x, y0 + (vs ^ 2)))
        pack(unpack.dst(ss_batch) + unpack.dst(ss_peer), to=ss_batch)

      inv_batch = pack(rsqrt(unpack.dst(ss_batch) * (1.0 / VD) + EPS))
      nw_d = unpack.dst(nw_l1[v0 : v0 + vt_per])
      for qi in loop(4):
        c = mb_i * 4 + qi
        z_d = unpack.dst(noc.read(qkvz[c, z_off + h * VD_T + v0 : z_off + h * VD_T + v0 + vt_per], stages=2))
        res_d = unpack.dst(o_batch[qi]) * unpack.dst(inv_batch[qi]) * nw_d * silu(z_d)
        if layout4:
          for vi in range(vt_per): pack(res_d[vi], to=out_4_l1[vi, qi])
        else:
          noc.write(pack(res_d, dtype=bf16), to=out[c, h * VD_T + v0 : h * VD_T + v0 + vt_per])
      if layout4:
        noc.write(out_4_l1, to=out_4[mb_i, h * VD_T + v0 : h * VD_T + v0 + vt_per])

    s_row = l1.alloc(Tile[f32, KD_T])
    for vi in loop(vt_per):
      for ki in loop(KD_T): pack(unpack.dst(S_kv[ki, vi], T=True), to=s_row[ki])
      noc.write(s_row, to=S[slot, h, v0 + vi])


# =============================================================================
# Full Attention Kernels (Partial RoPE, GQA-6 Batched Decode, Chunked Prefill)
# =============================================================================

@kernel(cores=CORES)
def qk_rope_decode(qkvg:Tile[f32, 1, "qkvg_t"], q_norm_w:Row[f32, HD_T], k_norm_w:Row[f32, HD_T],
                   cos_tab:Row[f32, "max_ctx", ROPE_HALF_T], sin_tab:Row[f32, "max_ctx", ROPE_HALF_T],
                   pos:Row[i32, "slots"], cache:Mut[Tile[bf16, "slots", "h_kv", "max_blk", 2, HD_T]],
                   q_out:Mut[Tile[bf16, "slots", "h_kv", HD_T](rows=8)]):
  """Per-head centered QK-RMSNorm, partial RoPE (64/256), 1/16 Q-scale, and KV cache append."""
  slots, h_kv, max_blk = cache.tiles[0], cache.tiles[1], cache.tiles[2]
  h_q = h_kv * GQA
  k_off = 2 * h_q * HD_T
  v_off = k_off + h_kv * HD_T
  max_ctx = cos_tab.tiles[0]

  qnw = noc.read(q_norm_w, multicast=all_cores())
  knw = noc.read(k_norm_w, multicast=all_cores())

  # Q heads -> packed into 6 active rows of q_out[b, kv, :] (rows=8)
  for b, qh in shard(slots, h_q):
    p = scalar(noc.read(pos[b]).elem[0], clamp=(0, max_ctx - 1))
    cs = noc.read(cos_tab[p])
    sn = noc.read(sin_tab[p])
    ql = l1.alloc(Row[f32, HD_T])
    for d in loop(HD_T): noc.read(qkvg[0, qh * HD_T + d].row[b], to=ql[d])
    # RMSNorm across 16 tiles in 2 halves of 8 to keep Dst <= 12 faces
    ss = dst.alloc(Row[f32])
    for half in range(2):
      xh = unpack.dst(ql[half * 8 : (half + 1) * 8])
      ss += sfpu.sum(xh * xh, over=all)
    inv_l1 = pack(rsqrt(ss * (1.0 / HD) + EPS) * (HD ** -0.5))
    inv = unpack.dst(inv_l1)
    # Apply norm + partial RoPE on tiles 0..3
    x0 = unpack.dst(ql[0:2]) * inv * unpack.dst(qnw[0:2])
    x1 = unpack.dst(ql[2:4]) * inv * unpack.dst(qnw[2:4])
    c_d, s_d = unpack.dst(cs), unpack.dst(sn)
    out_l1 = l1.alloc(Row[bf16, HD_T])
    pack(x0 * c_d - x1 * s_d, to=out_l1[0:2])
    pack(x1 * c_d + x0 * s_d, to=out_l1[2:4])
    for blk in range(1, 4):
      xb = unpack.dst(ql[blk * 4 : (blk + 1) * 4]) * inv * unpack.dst(qnw[blk * 4 : (blk + 1) * 4])
      pack(xb, to=out_l1[blk * 4 : (blk + 1) * 4])
    for d in loop(HD_T): noc.write(out_l1[d], to=q_out[b, qh // GQA, d].row[qh % GQA])

  # K and V heads -> KV cache[b, kv, p // 16, 0/1, :].row[p % 16]
  for b, kv in shard(slots, h_kv):
    p = scalar(noc.read(pos[b]).elem[0], clamp=(0, max_ctx - 1))
    blk_i, row_i = (p // 16).clamp(0, max_blk - 1), p % 16
    cs = noc.read(cos_tab[p])
    sn = noc.read(sin_tab[p])
    kl = l1.alloc(Row[f32, HD_T])
    for d in loop(HD_T): noc.read(qkvg[0, k_off + kv * HD_T + d].row[b], to=kl[d])
    ss = dst.alloc(Row[f32])
    for half in range(2):
      xh = unpack.dst(kl[half * 8 : (half + 1) * 8])
      ss += sfpu.sum(xh * xh, over=all)
    inv_l1 = pack(rsqrt(ss * (1.0 / HD) + EPS))
    inv = unpack.dst(inv_l1)
    x0 = unpack.dst(kl[0:2]) * inv * unpack.dst(knw[0:2])
    x1 = unpack.dst(kl[2:4]) * inv * unpack.dst(knw[2:4])
    c_d, s_d = unpack.dst(cs), unpack.dst(sn)
    k_bf = l1.alloc(Row[bf16, HD_T])
    pack(x0 * c_d - x1 * s_d, to=k_bf[0:2])
    pack(x1 * c_d + x0 * s_d, to=k_bf[2:4])
    for blk in range(1, 4):
      xb = unpack.dst(kl[blk * 4 : (blk + 1) * 4]) * inv * unpack.dst(knw[blk * 4 : (blk + 1) * 4])
      pack(xb, to=k_bf[blk * 4 : (blk + 1) * 4])
    for d in loop(HD_T): noc.write(k_bf[d], to=cache[b, kv, blk_i, 0, d].row[row_i])

    # V head (no norm, no RoPE)
    for d in loop(HD_T):
      vl = noc.read(qkvg[0, v_off + kv * HD_T + d].row[b])
      noc.write(pack(unpack.dst(vl), dtype=bf16), to=cache[b, kv, blk_i, 1, d].row[row_i])

@kernel(cores=CORES)
def attn_decode(q_in:Tile[bf16, "slots", "h_kv", HD_T](rows=8), qkvg:Tile[f32, 1, "qkvg_t"],
                cache:Tile[bf16, "slots", "h_kv", "max_blk", 2, HD_T], pos:Row[i32, "slots"],
                out:Mut[Tile[bf16, 1, "attn_t"]], max_pos:int, *, splits=16):
  """GQA-6 packed split-KV online-softmax Flash Attention + fused sigmoid output gate."""
  slots, h_kv, max_blk = cache.tiles[0], cache.tiles[1], cache.tiles[2]
  h_q = h_kv * GQA
  gate_off = h_q * HD_T
  workers = core.map(split=splits, b=slots, kv=h_kv)
  _, col = tile_idx()
  n_blk = (max_pos.clamp(0, max_blk * 16 - 1) // 16 + 1).clamp(1, max_blk)

  partial = l1.alloc(Tile[f32, 18](rows=8))
  gathered = l1.alloc(Tile[f32, splits, 18](rows=8))

  with on(workers.active):
    sp, b, kv = workers.split, workers.b, workers.kv
    p = scalar(noc.read(pos[b]).elem[0], clamp=(0, max_blk * 16 - 1))
    q_l1 = noc.read(q_in[b, kv])

    m = dst.alloc(Tile[f32](rows=8), -1e30)
    l = dst.alloc(Tile[f32](rows=8), 0.)
    o_l1 = l1.alloc(Tile[f32, 2, 8](rows=8))
    for j in range(2): pack(dst.alloc(Tile[f32, 8](rows=8)), to=o_l1[j])

    for blk in loop(sp, n_blk, splits):
      pair = noc.read(cache[b, kv, blk], stages=2)
      dot = dst.alloc(Tile[f32](rows=8))
      for k in loop(HD_T):
        fpu.mvmul(dot, unpack.b(q_l1[k]), unpack.a(pair[0, k], T=True), fidelity=2)
      rem = (p - blk * 16).clamp(-1, 16)
      s = where(col <= rem, dot, -1e30)
      peak = maximum(m, sfpu.max(s, over=cols))
      alpha = exp(m - peak)
      prob = exp(s - peak)
      l.set(l * alpha + sfpu.sum(prob, over=cols))
      m.set(peak)
      prob_l1 = pack(prob, dtype=bf16)
      for j in range(2):
        oj = unpack.dst(o_l1[j])
        oj *= alpha
        pb = unpack.b(prob_l1)
        for c in (0, 4): fpu.mvmul(oj[c : c + 4], pb, unpack.a(pair[1, j * 8 + c : j * 8 + c + 4]), fidelity=2)
        pack(oj, to=o_l1[j])

    pack(m, to=partial[0])
    pack(l, to=partial[1])
    for j in range(2):
      pack(unpack.dst(o_l1[j]), to=partial[2 + j * 8 : 2 + (j + 1) * 8])

  noc.gather(partial, to=gathered[workers.split], root=workers.at(split=0), where=workers.active)

  with on(workers.active & (workers.split == 0)):
    b, kv = workers.b, workers.kv
    ms = dst.alloc(Tile[f32](rows=8), -1e30)
    for i in loop(splits): ms.set(maximum(ms, unpack.dst(gathered[i, 0])))
    lt = dst.alloc(Tile[f32](rows=8), 0.)
    o_final = l1.alloc(Tile[f32, 2, 8](rows=8))
    for j in range(2): pack(dst.alloc(Tile[f32, 8](rows=8)), to=o_final[j])
    for i in loop(splits):
      fac = exp(unpack.dst(gathered[i, 0]) - ms)
      lt += unpack.dst(gathered[i, 1]) * fac
      for j in range(2):
        acc = unpack.dst(o_final[j]) + unpack.dst(gathered[i, 2 + j * 8 : 2 + (j + 1) * 8]) * fac
        pack(acc, to=o_final[j])
    inv_l = pack(1.0 / lt)
    # Apply sigmoid(gate) and scatter each of the 6 Q heads to out[0, (kv*6+g)*16 + d].row[b]
    for g in loop(GQA):
      qh = kv * GQA + g
      for d in loop(HD_T):
        ov = noc.read(qkvg[0, gate_off + qh * HD_T + d].row[b])
        o_elem = unpack.dst(o_final[d // 8, d % 8].row[g]) * unpack.dst(inv_l.row[g]) * sigmoid(unpack.dst(ov))
        noc.write(pack(o_elem, dtype=bf16), to=out[0, qh * HD_T + d].row[b])

@kernel(cores=CORES)
def qk_rope_prefill(qkvg:Tile[bf16 | f32, "mt", "qkvg_t"], q_norm_w:Row[f32, HD_T], k_norm_w:Row[f32, HD_T],
                    cos_tab:Row[f32, "max_ctx", ROPE_HALF_T], sin_tab:Row[f32, "max_ctx", ROPE_HALF_T],
                    cache:Mut[Tile[bf16, "slots", "h_kv", "max_blk", 2, HD_T]],
                    q_out:Mut[Tile[bf16, "h_q", "mt", HD_T]], base:int, live:int, slot:int):
  """Prefill QK-RMSNorm + partial RoPE + 1/16 Q-scale + KV cache append for M = mt*16 tokens."""
  slots, h_kv, max_blk = cache.tiles[0], cache.tiles[1], cache.tiles[2]
  h_q, mt = q_out.tiles[0], q_out.tiles[1]
  k_off = 2 * h_q * HD_T
  v_off = k_off + h_kv * HD_T
  max_ctx = cos_tab.tiles[0]
  slot = slot.clamp(0, slots - 1)
  base = base.clamp(0, max_ctx - 1)

  qnw = noc.read(q_norm_w, multicast=all_cores())
  knw = noc.read(k_norm_w, multicast=all_cores())

  # Q heads
  for m, qh in shard(mt, h_q):
    cs_l1, sn_l1 = l1.alloc(Tile[f32, ROPE_HALF_T]), l1.alloc(Tile[f32, ROPE_HALF_T])
    for r in loop(16):
      p = (base + m * 16 + r).clamp(0, max_ctx - 1)
      for d in range(ROPE_HALF_T):
        noc.read(cos_tab[p, d], to=cs_l1[d].row[r])
        noc.read(sin_tab[p, d], to=sn_l1[d].row[r])
    ql = noc.read(qkvg[m, qh * HD_T : (qh + 1) * HD_T])
    ss = dst.alloc(Tile[f32])
    for half in range(2):
      xh = unpack.dst(ql[half * 8 : (half + 1) * 8])
      ss += sfpu.sum(xh * xh, over=(0, cols))
    inv = unpack.dst(pack(rsqrt(ss * (1.0 / HD) + EPS) * (HD ** -0.5)))
    x0 = unpack.dst(ql[0:2]) * inv * unpack.dst(qnw[0:2])
    x1 = unpack.dst(ql[2:4]) * inv * unpack.dst(qnw[2:4])
    c_d, s_d = unpack.dst(cs_l1), unpack.dst(sn_l1)
    out_l1 = l1.alloc(Tile[bf16, HD_T])
    pack(x0 * c_d - x1 * s_d, to=out_l1[0:2])
    pack(x1 * c_d + x0 * s_d, to=out_l1[2:4])
    for blk in range(1, 4):
      xb = unpack.dst(ql[blk * 4 : (blk + 1) * 4]) * inv * unpack.dst(qnw[blk * 4 : (blk + 1) * 4])
      pack(xb, to=out_l1[blk * 4 : (blk + 1) * 4])
    noc.write(out_l1, to=q_out[qh, m])

  # K and V heads
  for m, kv in shard(mt, h_kv):
    blk_i = (base // 16 + m).clamp(0, max_blk - 1)
    cs_l1, sn_l1 = l1.alloc(Tile[f32, ROPE_HALF_T]), l1.alloc(Tile[f32, ROPE_HALF_T])
    for r in loop(16):
      p = (base + m * 16 + r).clamp(0, max_ctx - 1)
      for d in range(ROPE_HALF_T):
        noc.read(cos_tab[p, d], to=cs_l1[d].row[r])
        noc.read(sin_tab[p, d], to=sn_l1[d].row[r])
    kl = noc.read(qkvg[m, k_off + kv * HD_T : k_off + (kv + 1) * HD_T])
    ss = dst.alloc(Tile[f32])
    for half in range(2):
      xh = unpack.dst(kl[half * 8 : (half + 1) * 8])
      ss += sfpu.sum(xh * xh, over=(0, cols))
    inv = unpack.dst(pack(rsqrt(ss * (1.0 / HD) + EPS)))
    x0 = unpack.dst(kl[0:2]) * inv * unpack.dst(knw[0:2])
    x1 = unpack.dst(kl[2:4]) * inv * unpack.dst(knw[2:4])
    c_d, s_d = unpack.dst(cs_l1), unpack.dst(sn_l1)
    k_bf = l1.alloc(Tile[bf16, HD_T])
    pack(x0 * c_d - x1 * s_d, to=k_bf[0:2])
    pack(x1 * c_d + x0 * s_d, to=k_bf[2:4])
    for blk in range(1, 4):
      xb = unpack.dst(kl[blk * 4 : (blk + 1) * 4]) * inv * unpack.dst(knw[blk * 4 : (blk + 1) * 4])
      pack(xb, to=k_bf[blk * 4 : (blk + 1) * 4])
    noc.write(k_bf, to=cache[slot, kv, blk_i, 0], where=m * 16 < live)

    vl = noc.read(qkvg[m, v_off + kv * HD_T : v_off + (kv + 1) * HD_T])
    if qkvg.dtype is bf16:
      noc.write(vl, to=cache[slot, kv, blk_i, 1], where=m * 16 < live)
    else:
      v_bf = l1.alloc(Tile[bf16, HD_T])
      for blk in range(4):
        pack(unpack.dst(vl[blk * 4 : (blk + 1) * 4]), to=v_bf[blk * 4 : (blk + 1) * 4])
      noc.write(v_bf, to=cache[slot, kv, blk_i, 1], where=m * 16 < live)

@kernel(cores=CORES)
def attn_prefill(q_in:Tile[bf16, "h_q", "mt", HD_T], qkvg:Tile[bf16 | f32, "mt", "qkvg_t"],
                 cache:Tile[bf16, "slots", "h_kv", "max_blk", 2, HD_T],
                 out:Mut[Tile[bf16, "mt", "attn_t"]], base:int, slot:int, *, layout4:bool=False):
  """64x64 (4-Q x 4-KV) causal Flash Attention with 6-way GQA KV multicast + causal load balancing."""
  slots, h_kv, max_blk = cache.tiles[0], cache.tiles[1], cache.tiles[2]
  h_q, mt, attn_t = q_in.tiles[0], q_in.tiles[1], out.tiles[1]
  qb = 4 if mt >= 4 and mt % 4 == 0 else 1
  mb = mt // qb
  out_4 = out.flatten().axes(mt // 4, attn_t, 4) if layout4 else out
  gate_off = h_q * HD_T
  slot = slot.clamp(0, slots - 1)
  base_blk = (base // 16).clamp(0, max_blk - 1)
  row, col = tile_idx()

  def run_64x64(mb_i, qh, kv, share_kv=None):
    m0 = mb_i * 4
    q_l1 = noc.read(q_in[qh, m0 : m0 + 4])
    n_kv4 = ((base_blk + m0 + 3) // 4 + 1).clamp(1, max_blk // 4)

    mx_l1 = l1.alloc(Tile[f32, 4])
    lt_l1 = l1.alloc(Tile[f32, 4])
    pack(dst.alloc(Tile[f32, 4], -1e30), to=mx_l1)
    pack(dst.alloc(Tile[f32, 4], 0.), to=lt_l1)
    o_l1 = l1.alloc(Tile[f32, 4, 4, 4])
    for db in loop(4):
      for qi in loop(4): pack(dst.alloc(Tile[f32, 4]), to=o_l1[db, qi])
    dot_l1 = l1.alloc(Tile[f32, 4, 4])
    alpha_l1 = l1.alloc(Tile[f32, 4])
    prob_l1 = l1.alloc(Tile[bf16, 4, 4])

    for k4 in loop(n_kv4):
      blk0 = k4 * 4
      pair = noc.read(cache[slot, kv, blk0 : blk0 + 4], multicast=share_kv, stages=2) if share_kv is not None else noc.read(cache[slot, kv, blk0 : blk0 + 4], stages=2)
      dot = dst.alloc(Tile[f32, 4, 4])
      for k in loop(HD_T):
        fpu.mvmul(dot, unpack.b(q_l1[:, k]), unpack.a(pair[:, 0, k], T=True), fidelity=2)
      pack(dot, to=dot_l1)
      for qi in loop(4):
        d4 = unpack.dst(dot_l1[qi])
        s = dst.alloc(Tile[f32, 4])
        for kj in range(4):
          delta = (base_blk + m0 + qi - (blk0 + kj)).clamp(-1, 1) * 16
          s[kj].set(where((row + delta) >= col, d4[kj], -1e30))
        mx_old = unpack.dst(mx_l1[qi])
        peak = maximum(mx_old, sfpu.max(s, over=(0, cols)))
        alpha = exp(mx_old - peak)
        prob = exp(s - peak)
        lt_new = unpack.dst(lt_l1[qi]) * alpha + sfpu.sum(prob, over=(0, cols))
        pack(peak, to=mx_l1[qi])
        pack(lt_new, to=lt_l1[qi])
        pack(alpha, to=alpha_l1[qi])
        for kj in range(4): pack(prob[kj], to=prob_l1[kj, qi])
      for half in loop(2):
        a0, a1 = unpack.dst(alpha_l1[half * 2]), unpack.dst(alpha_l1[half * 2 + 1])
        for db in loop(4):
          od = unpack.dst(o_l1[db, half * 2 : (half + 1) * 2])
          od[0] *= a0
          od[1] *= a1
          for kj in loop(4):
            fpu.mvmul(od, unpack.b(prob_l1[kj, half * 2 : (half + 1) * 2]),
                      unpack.a(pair[kj, 1, db * 4 : (db + 1) * 4]), fidelity=2)
          pack(od, to=o_l1[db, half * 2 : (half + 1) * 2])

    inv_l1 = pack(1.0 / unpack.dst(lt_l1))
    if layout4:
      out_l1 = l1.alloc(Tile[bf16, HD_T, 4])
      for qi in loop(4):
        gate_l1 = noc.read(qkvg[m0 + qi, gate_off + qh * HD_T : gate_off + (qh + 1) * HD_T])
        inv_d = unpack.dst(inv_l1[qi])
        for db in loop(4):
          gv = unpack.dst(gate_l1[db * 4 : (db + 1) * 4])
          ov = unpack.dst(o_l1[db, qi]) * inv_d * sigmoid(gv)
          for di in range(4): pack(ov[di], to=out_l1[db * 4 + di, qi])
      noc.write(out_l1, to=out_4[mb_i, qh * HD_T : (qh + 1) * HD_T])
    else:
      out_l1 = l1.alloc(Tile[bf16, HD_T])
      for qi in loop(4):
        gate_l1 = noc.read(qkvg[m0 + qi, gate_off + qh * HD_T : gate_off + (qh + 1) * HD_T])
        inv_d = unpack.dst(inv_l1[qi])
        for db in loop(4):
          gv = unpack.dst(gate_l1[db * 4 : (db + 1) * 4])
          ov = unpack.dst(o_l1[db, qi]) * inv_d * sigmoid(gv)
          pack(ov, to=out_l1[db * 4 : (db + 1) * 4])
        noc.write(out_l1, to=out[m0 + qi, qh * HD_T : (qh + 1) * HD_T])

  if qb == 4 and h_kv == 2 and mb >= 10 and mb % 10 == 0:
    # 120 cores (12x10): 6-core GQA row multicast per (kv, mb_i) + exact paired causal load balancing
    with on(core.x < 12):
      kv = core.x // 6
      qh = core.x
      share_kv = rect(kv * 6, core.y, 6, 1, root=coord(kv * 6 + core.y % 6, core.y), noc=0)
      for p in loop(mb // 10):
        mb_i = where(p % 2 == 0, p * 10 + core.y, (p + 1) * 10 - 1 - core.y)
        run_64x64(mb_i, qh, kv, share_kv=share_kv)
  elif qb == 4:
    for raw_mb, qh in shard(mb, h_q):
      mb_i = where(raw_mb % 2 == 0, raw_mb // 2, mb - 1 - raw_mb // 2)
      run_64x64(mb_i, qh, qh // GQA)
  else:
    for qh, m0 in shard(h_q, mt):
      kv = qh // GQA
      q_l1 = noc.read(q_in[qh, m0 : m0 + 1])
      last = (base_blk + m0).clamp(0, max_blk - 1)
      mx = dst.alloc(Tile[f32], -1e30)
      lt = dst.alloc(Tile[f32], 0.)
      o_l1 = l1.alloc(Tile[f32, 4, 4])
      for db in loop(4): pack(dst.alloc(Tile[f32, 4]), to=o_l1[db])
      alpha_l1 = l1.alloc(Tile[f32])
      prob_l1 = l1.alloc(Tile[bf16])
      for blk in loop(last + 1):
        pair = noc.read(cache[slot, kv, blk], stages=2)
        dot = dst.alloc(Tile[f32])
        for k in loop(HD_T): fpu.mvmul(dot, unpack.b(q_l1[0, k]), unpack.a(pair[0, k], T=True), fidelity=2)
        delta = (base_blk + m0 - blk).clamp(-1, 1) * 16
        s = where((row + delta) >= col, dot, -1e30)
        peak = maximum(mx, sfpu.max(s, over=cols))
        alpha = exp(mx - peak)
        prob = exp(s - peak)
        lt.set(lt * alpha + sfpu.sum(prob, over=cols))
        mx.set(peak)
        pack(alpha, to=alpha_l1)
        pack(prob, to=prob_l1)
        pb = unpack.b(prob_l1)
        a0 = unpack.dst(alpha_l1)
        for db in loop(4):
          od = unpack.dst(o_l1[db])
          od *= a0
          fpu.mvmul(od, pb, unpack.a(pair[1, db * 4 : (db + 1) * 4]), fidelity=2)
          pack(od, to=o_l1[db])
      inv_l1 = pack(1.0 / lt)
      out_l1 = l1.alloc(Tile[bf16, HD_T])
      gate_l1 = noc.read(qkvg[m0, gate_off + qh * HD_T : gate_off + (qh + 1) * HD_T])
      inv_d = unpack.dst(inv_l1)
      for db in loop(4):
        gv = unpack.dst(gate_l1[db * 4 : (db + 1) * 4])
        pack(unpack.dst(o_l1[db]) * inv_d * sigmoid(gv), to=out_l1[db * 4 : (db + 1) * 4])
      noc.write(out_l1, to=out[m0, qh * HD_T : (qh + 1) * HD_T])

@kernel(cores=CORES)
def zero_buf(out:Mut[Spec]):
  """Zero any dense tiled f32/bf16 tensor in place without reallocating DRAM."""
  tiles = out.flatten().as_faces(rows=16).chunk(4)
  z = pack(dst.alloc(tiles[0].spec))
  for i in shard(tiles.tiles[0]): noc.write(z, to=tiles[i])

@kernel(cores=CORES)
def copy_last_hidden(src:Tile[f32, "mt", DT], dst_buf:Mut[Tile[f32, 1, DT]], live:int, slot:int):
  """Copy the last live token row from prefill hidden state into decode slot `slot`."""
  mt = src.tiles[0]
  idx = live.clamp(1, mt * 16) - 1
  m_i, r_i = idx // 16, idx % 16
  slot = slot.clamp(0, 15)
  for c in shard(DT):
    noc.write(noc.read(src[m_i, c].row[r_i]), to=dst_buf[0, c].row[slot])


# =============================================================================
# Model Container (TP=1 and TP=2, Batched Decode + Chunked Prefill)
# =============================================================================

PREFILL_BUCKETS = (64, 256, 640, 1280)

def prefill_plan(mt:int, nb:int, kt:int) -> tuple[int, int, int, int, bool]:
  """Pick (mh, rm, rn, slab, folded) for 2D-multicast prefill GEMMs (small buckets / TP=1 fallback)."""
  mh = 4 if mt >= 32 and mt % 4 == 0 else 2 if mt >= 16 and mt % 2 == 0 else 1
  mb = mt // mh
  folded = (mb >= 16 and mb % 16 == 0 and nb >= 8 and nb % 8 == 0)
  rn = 2 if nb % 2 == 0 and nb >= 16 else 1
  slab = 32 if kt % 32 == 0 else 16 if kt % 16 == 0 else 8
  return mh, 1, rn, slab, folded

def peak_gemm_cfg(rm:int, nb:int, kt:int, out_bf16:bool) -> dict:
  """Pick (slab, slab_last, b_stages, a_stages) for 13x10 matmul_peak-style prefill GEMM."""
  rn = (nb + 12) // 13
  if rn <= 7 and out_bf16 and rm <= 2:
    return dict(slab=16, slab_last=64, b_stages=3, a_stages=6)
  if out_bf16 and rm <= 2:
    return dict(slab=16, slab_last=48, b_stages=2, a_stages=4)
  return dict(slab=16, slab_last=32, b_stages=2, a_stages=4)

class Qwen38:
  def __init__(self, *, tp:int=1, slots:int=1, max_ctx:int=262144, prefill_buckets:tuple[int, ...]=PREFILL_BUCKETS,
               weights_name:str=DEFAULT_WEIGHTS, layers:list[int]|None=None, head:bool=True, offline:bool=False):
    assert tp in (1, 2), "tp must be 1 or 2"
    assert 1 <= slots <= 16, "slots must be in 1..16"
    assert max_ctx % 16 == 0 and 16 <= max_ctx <= MAX_MODEL_CTX
    self.prefill_buckets = tuple(sorted(set(prefill_buckets)))
    assert all(b % 16 == 0 and 16 <= b <= 2560 for b in self.prefill_buckets)
    self.tp, self.slots, self.max_ctx, self.offline = tp, slots, max_ctx, offline
    self.max_chunk = self.prefill_buckets[-1]
    self.max_blk = max_ctx // 16
    self.mt_max = self.max_chunk // 16
    self.h_q, self.h_kv = H_Q // tp, H_KV // tp
    self.kh, self.vh = KH // tp, VH // tp
    self.conv_t = (2 * self.kh * KD + self.vh * VD) // 16
    self.z_t = (self.vh * VD) // 16
    self.qkvz_blk = (self.conv_t + self.z_t) // 4
    self.qkvg_blk = (2 * self.h_q + 2 * self.h_kv) * HD_T // 4
    self.inter_blk = (INTER // tp) // 64
    self.inter_t = (INTER // tp) // 16
    self.vocab_blk = VOCAB_BLK // tp
    self.attn_splits = max(1, min(32, self.max_blk, CORES // (slots * self.h_kv)))
    self.layer_ids = list(range(N_LAYERS) if layers is None else layers)

    self.weights_dir = WEIGHTS_ROOT / weights_name
    self.safetensors_path = self.weights_dir / "model.safetensors"
    with open(self.safetensors_path, "rb") as f:
      hdr_len = struct.unpack("<Q", f.read(8))[0]
      hdr = json.loads(f.read(hdr_len))
    self.bfp_formats: dict[str, str] = json.loads(hdr["__metadata__"]["blackhole.formats"])

    t0 = time.perf_counter()
    if offline:
      self.cluster = None
      self.devices = list(range(tp))
    else:
      if tp == 2:
        self.cluster = get_cluster()
        self.devices = list(self.cluster.cards[:2])
      else:
        self.cluster = None
        self.devices = [get_card(0)]

    self.ranks = [self._init_rank(r, head=head) for r in range(tp)]
    if not offline:
      print(f"Loaded Qwen3.8-27B ({weights_name}, tp={tp}, slots={slots}, max_ctx={max_ctx}, "
            f"{len(self.layer_ids)} layers) in {time.perf_counter() - t0:.2f}s", flush=True)

  def _alloc(self, shape, dtype=f32, dev=0, name=""):
    if self.offline: return Tensor.abstract(shape, dtype=dtype, name=name)
    return Tensor.zeros(shape, dtype=dtype, device=dev)

  def _init_rank(self, rank:int, *, head:bool) -> SimpleNamespace:
    dev = self.devices[rank]
    tp = self.tp
    def mk(shp, dt=f32, nm=""): return self._alloc(shp, dt, dev, f"r{rank}.{nm}")

    cos_np, sin_np = (None, None) if self.offline else rope_tables(self.max_ctx)
    cos_t = mk((self.max_ctx, ROPE_HALF_T, 1, 16), f32, "cos") if self.offline else tt(cos_np, device=dev)
    sin_t = mk((self.max_ctx, ROPE_HALF_T, 1, 16), f32, "sin") if self.offline else tt(sin_np, device=dev)
    if self.offline:
      tril_t = mk((5, 16, 16), bf16, "tril")
      conv_shifts_t = mk((6, 16, 16), bf16, "conv_shifts")
    else:
      rr, cc = np.arange(16)[:, None], np.arange(16)[None, :]
      masks = np.stack([
        (rr >= cc).astype(np.float32),
        (((rr // 2) == (cc // 2)) & (rr > cc)).astype(np.float32),
        (((rr // 4) == (cc // 4)) & (((rr // 2) % 2) == 1) & (((cc // 2) % 2) == 0)).astype(np.float32),
        (((rr // 8) == (cc // 8)) & (((rr // 4) % 2) == 1) & (((cc // 4) % 2) == 0)).astype(np.float32),
        ((rr >= 8) & (cc < 8)).astype(np.float32),
      ], axis=0)
      tril_t = tt(to_bf16_u16(masks), dtype=bf16, device=dev)
      shifts = np.stack([
        (rr - cc == 1).astype(np.float32),
        (rr - cc == 2).astype(np.float32),
        (rr - cc == 3).astype(np.float32),
        ((rr < 1) & (cc == 15 + rr)).astype(np.float32),
        ((rr < 2) & (cc == 14 + rr)).astype(np.float32),
        ((rr < 3) & (cc == 13 + rr)).astype(np.float32),
      ], axis=0)
      conv_shifts_t = tt(to_bf16_u16(shifts), dtype=bf16, device=dev)

    if self.offline:
      embed_w = mk((VOCAB, DT, 1, 16), bf16, "embed") if head else None
      final_norm = mk((DT, 1, 16), f32, "final_norm")
      lm_head_w = mk((self.vocab_blk, DT, 4, 16, 16), bf16, "lm_head") if head else None
      layers = {i: self._abstract_layer(i, rank) for i in self.layer_ids}
    else:
      f_pt = safe_open(str(self.safetensors_path), framework="pt")
      f_np = safe_open(str(self.safetensors_path), framework="numpy")
      final_norm = tt(1.0 + f_pt.get_tensor("model.language_model.norm.weight").float(), shape=(DT, 1, 16), device=dev)
      if head:
        embed_w = tt(f_pt.get_tensor("model.language_model.embed_tokens.weight"), dtype=bf16, shape=(VOCAB, DT, 1, 16), device=dev)
        v_per = VOCAB // tp
        lm_slice = f_pt.get_tensor("lm_head.weight")[rank * v_per : (rank + 1) * v_per]
        lm_head_w = tt(faces_bf16(lm_slice, 4), dtype=bf16, shape=(self.vocab_blk, DT, 4, 16, 16), device=dev)
      else:
        embed_w, lm_head_w = None, None
      layers = {i: self._load_layer(i, rank, f_pt, f_np, dev) for i in self.layer_ids}

    # Activation & cache buffers (prefill buffers sized for max_chunk, prefix-sliced per bucket)
    mt_p = self.mt_max
    qkv_max_blk = max(self.qkvz_blk, self.qkvg_blk)
    s = SimpleNamespace(
      tokens_dec=mk((16, 1, 16), i32, "tokens_dec"),
      tokens_pre=mk((self.max_chunk, 1, 16), i32, "tokens_pre"),
      pos=mk((self.slots, 1, 16), i32, "pos"),
      # Decode activations (mt=1, full 16x16 faces!)
      h=mk((1, DT, 16, 16), f32, "h"),
      xn=mk((1, DT, 16, 16), bf16, "xn"),
      proj=mk((1, qkv_max_blk, 4, 16, 16), f32, "proj"),
      ba=mk((1, 2, 4, 16, 16), f32, "ba"),
      qkv_conv=mk((1, self.conv_t, 16, 16), f32, "qkv_conv"),
      attn_out=mk((1, max(self.z_t, self.h_q * HD_T), 16, 16), bf16, "attn_out"),
      q_dec=mk((self.slots, self.h_kv, HD_T, 8, 16), bf16, "q_dec"),
      mlp_act=mk((1, self.inter_blk, 4, 16, 16), bf16, "mlp_act"),
      best_v=mk((CORES, 4, 16, 16), f32, "best_v"),
      best_i=mk((CORES, 4, 16, 16), i32, "best_i"),
      out_v=mk((1, 16, 16), f32, "out_v"),
      out_i=mk((1, 16, 16), i32, "out_i"),
      # Prefill activations (sized for max_chunk)
      h_pre=mk((mt_p, DT, 16, 16), f32, "h_pre"),
      h_tmp_pre=mk((mt_p, D_BLK, 4, 16, 16), f32, "h_tmp_pre"),
      h_tmp_pre_bf16=mk((mt_p, D_BLK, 4, 16, 16), bf16, "h_tmp_pre_bf16"),
      xn_pre=mk((mt_p, DT, 16, 16), bf16, "xn_pre"),
      proj_pre=mk((mt_p, qkv_max_blk, 4, 16, 16), bf16, "proj_pre"),
      ba_pre=mk((mt_p, 2, 4, 16, 16), f32, "ba_pre"),
      qkv_conv_pre=mk((mt_p, self.conv_t, 16, 16), bf16, "qkv_conv_pre"),
      attn_out_pre=mk((mt_p, max(self.z_t, self.h_q * HD_T), 16, 16), bf16, "attn_out_pre"),
      q_pre=mk((self.h_q, mt_p, HD_T, 16, 16), bf16, "q_pre"),
      mlp_act_pre=mk((mt_p, self.inter_blk, 4, 16, 16), bf16, "mlp_act_pre"),
      # Stage 1 -> Stage 2 GDN WY prefill scratch (BF16 intermediates, reused across all 48 linear layers)
      gdn_wq=mk((self.vh, mt_p, KD_T, 2, 16, 16), bf16, "gdn_wq"),
      gdn_u=mk((self.vh, mt_p, VD_T, 16, 16), bf16, "gdn_u"),
      gdn_kdec=mk((self.vh, mt_p, KD_T, 16, 16), bf16, "gdn_kdec"),
      gdn_qk=mk((self.vh, mt_p, 16, 16), bf16, "gdn_qk"),
      gdn_el=mk((self.vh, mt_p, 16, 16), f32, "gdn_el"),
    )
    caches = {}
    for i in self.layer_ids:
      if is_full_attn(i):
        caches[i] = SimpleNamespace(kv=mk((self.slots, self.h_kv, self.max_blk, 2, HD_T, 16, 16), bf16, f"l{i}.kv"))
      else:
        caches[i] = SimpleNamespace(
          conv=mk((3, self.conv_t, 16, 16), f32, f"l{i}.conv"),
          S=mk((self.slots, self.vh, VD_T, KD_T, 16, 16), f32, f"l{i}.S"),
        )
    return SimpleNamespace(rank=rank, dev=dev, cos=cos_t, sin=sin_t, tril=tril_t, conv_shifts=conv_shifts_t,
                           embed=embed_w, norm=final_norm, lm_head=lm_head_w,
                           layers=layers, s=s, caches=caches)

  def _down_dtype(self, i:int):
    fmt = self.bfp_formats[f"model.language_model.layers.{i}.mlp.down_proj.weight"]
    return bfp8 if fmt == "bfp8_b" else bfp4

  def _abstract_layer(self, i:int, rank:int) -> SimpleNamespace:
    mk = lambda shp, dt, nm: Tensor.abstract(shp, dtype=dt, name=f"r{rank}.l{i}.{nm}")
    down_dt = self._down_dtype(i)
    base = dict(
      full=is_full_attn(i),
      down_fid=2 if down_dt is bfp8 else 1,
      in_norm=mk((DT, 1, 16), f32, "in_norm"),
      post_norm=mk((DT, 1, 16), f32, "post_norm"),
      w_gu=mk((self.inter_blk, 2, DT, 4, 16, 16), bfp4, "w_gu"),
      w_down=mk((D_BLK, self.inter_t, 4, 16, 16), down_dt, "w_down"),
    )
    if is_full_attn(i):
      base |= dict(
        w_qkvg=mk((self.qkvg_blk, DT, 4, 16, 16), bfp8, "w_qkvg"),
        w_o=mk((D_BLK, self.h_q * HD_T, 4, 16, 16), bfp8, "w_o"),
        q_norm=mk((HD_T, 1, 16), f32, "q_norm"),
        k_norm=mk((HD_T, 1, 16), f32, "k_norm"),
      )
    else:
      base |= dict(
        w_qkvz=mk((self.qkvz_blk, DT, 4, 16, 16), bfp8, "w_qkvz"),
        w_ba=mk((2, DT, 4, 16, 16), bf16, "w_ba"),
        w_out=mk((D_BLK, self.z_t, 4, 16, 16), bfp8, "w_out"),
        conv_w=mk((4, self.conv_t, 1, 16), f32, "conv_w"),
        A_neg=mk((4, 1, 16), f32, "A_neg"),
        dt_bias=mk((4, 1, 16), f32, "dt_bias"),
        gdn_norm=mk((VD_T, 1, 16), f32, "gdn_norm"),
      )
    return SimpleNamespace(**base)

  def _load_layer(self, i:int, rank:int, f_pt, f_np, dev) -> SimpleNamespace:
    tp = self.tp
    pre = f"model.language_model.layers.{i}."
    get_pt = lambda name: f_pt.get_tensor(pre + name)
    get_np = lambda name: f_np.get_tensor(pre + name)

    # MLP: gate + up (col-sharded), down (row-sharded)
    wg_raw = get_np("mlp.gate_proj.weight")  # [160, 544, 576]
    wu_raw = get_np("mlp.up_proj.weight")    # [160, 544, 576]
    n32_mlp = wg_raw.shape[1] // tp
    wg = repack_kn32_to_n64_k16(wg_raw[:, rank * n32_mlp : (rank + 1) * n32_mlp])
    wu = repack_kn32_to_n64_k16(wu_raw[:, rank * n32_mlp : (rank + 1) * n32_mlp])
    w_gu = np.ascontiguousarray(np.stack([wg, wu], axis=1))  # [inter_blk, 2, 320, 576]

    wd_raw = get_np("mlp.down_proj.weight")  # [544, 160, 576|1088]
    k32_mlp = wd_raw.shape[0] // tp
    wd = repack_kn32_to_n64_k16(wd_raw[rank * k32_mlp : (rank + 1) * k32_mlp, :])
    down_dt = self._down_dtype(i)

    base = dict(
      full=is_full_attn(i),
      down_fid=2 if down_dt is bfp8 else 1,
      in_norm=tt(1.0 + get_pt("input_layernorm.weight").float(), shape=(DT, 1, 16), device=dev),
      post_norm=tt(1.0 + get_pt("post_attention_layernorm.weight").float(), shape=(DT, 1, 16), device=dev),
      w_gu=tt(w_gu, dtype=bfp4, shape=(self.inter_blk, 2, DT, 4, 16, 16), device=dev),
      w_down=tt(wd, dtype=down_dt, shape=(D_BLK, self.inter_t, 4, 16, 16), device=dev),
    )

    if is_full_attn(i):
      # q_proj: [160, 384, 1088] = 24 heads * (8 n32_q + 8 n32_gate) = 24 * 16 n32
      q_raw = get_np("self_attn.q_proj.weight")
      k_raw = get_np("self_attn.k_proj.weight")
      v_raw = get_np("self_attn.v_proj.weight")
      o_raw = get_np("self_attn.o_proj.weight")
      # Split q_proj into per-rank Q heads and Gate heads, then separate [Q, Gate]
      q_heads = q_raw.reshape(160, H_Q, 2, 8, 1088)[:, rank * self.h_q : (rank + 1) * self.h_q]
      q_only = q_heads[:, :, 0].reshape(160, self.h_q * 8, 1088)
      g_only = q_heads[:, :, 1].reshape(160, self.h_q * 8, 1088)
      kv_n32 = self.h_kv * 8
      k_sl = k_raw[:, rank * kv_n32 : (rank + 1) * kv_n32]
      v_sl = v_raw[:, rank * kv_n32 : (rank + 1) * kv_n32]
      w_qkvg = np.ascontiguousarray(np.concatenate([
        repack_kn32_to_n64_k16(q_only), repack_kn32_to_n64_k16(g_only),
        repack_kn32_to_n64_k16(k_sl), repack_kn32_to_n64_k16(v_sl),
      ], axis=0))
      o_k32 = o_raw.shape[0] // tp
      w_o = repack_kn32_to_n64_k16(o_raw[rank * o_k32 : (rank + 1) * o_k32, :])
      base |= dict(
        w_qkvg=tt(w_qkvg, dtype=bfp8, shape=(self.qkvg_blk, DT, 4, 16, 16), device=dev),
        w_o=tt(w_o, dtype=bfp8, shape=(D_BLK, self.h_q * HD_T, 4, 16, 16), device=dev),
        q_norm=tt(1.0 + get_pt("self_attn.q_norm.weight").float(), shape=(HD_T, 1, 16), device=dev),
        k_norm=tt(1.0 + get_pt("self_attn.k_norm.weight").float(), shape=(HD_T, 1, 16), device=dev),
      )
    else:
      # in_proj_qkv: [160, 320, 1088] = q(64 n32) + k(64 n32) + v(192 n32)
      qkv_raw = get_np("linear_attn.in_proj_qkv.weight")
      z_raw = get_np("linear_attn.in_proj_z.weight")
      out_raw = get_np("linear_attn.out_proj.weight")
      qk_n32 = self.kh * (KD // 32)   # 64 // tp
      v_n32 = self.vh * (VD // 32)    # 192 // tp
      q_sl = qkv_raw[:, rank * qk_n32 : (rank + 1) * qk_n32]
      k_sl = qkv_raw[:, 64 + rank * qk_n32 : 64 + (rank + 1) * qk_n32]
      v_sl = qkv_raw[:, 128 + rank * v_n32 : 128 + (rank + 1) * v_n32]
      z_sl = z_raw[:, rank * v_n32 : (rank + 1) * v_n32]
      w_qkvz = np.ascontiguousarray(np.concatenate([
        repack_kn32_to_n64_k16(q_sl), repack_kn32_to_n64_k16(k_sl),
        repack_kn32_to_n64_k16(v_sl), repack_kn32_to_n64_k16(z_sl),
      ], axis=0))
      out_k32 = out_raw.shape[0] // tp
      w_out = repack_kn32_to_n64_k16(out_raw[rank * out_k32 : (rank + 1) * out_k32, :])

      # in_proj_b, in_proj_a: BF16 [48, 5120] -> per-rank [vh, 5120] padded to 64 -> [2, 320, 4, 16, 16]
      b_pt = get_pt("linear_attn.in_proj_b.weight")[rank * self.vh : (rank + 1) * self.vh]
      a_pt = get_pt("linear_attn.in_proj_a.weight")[rank * self.vh : (rank + 1) * self.vh]
      w_ba = np.ascontiguousarray(np.concatenate([faces_bf16(b_pt, 4), faces_bf16(a_pt, 4)], axis=0))

      # conv1d.weight: [10240, 1, 4] -> slice q, k, v for this rank -> [4, conv_t, 1, 16]
      cw = get_pt("linear_attn.conv1d.weight").float().squeeze(1).numpy()  # [10240, 4]
      qk_ch, v_ch = self.kh * KD, self.vh * VD
      cw_r = np.concatenate([
        cw[rank * qk_ch : (rank + 1) * qk_ch],
        cw[2048 + rank * qk_ch : 2048 + (rank + 1) * qk_ch],
        cw[4096 + rank * v_ch : 4096 + (rank + 1) * v_ch],
      ], axis=0)  # [conv_dim_r, 4]
      cw_t = np.ascontiguousarray(cw_r.T.reshape(4, self.conv_t, 1, 16))

      a_log = get_pt("linear_attn.A_log").float().numpy()[rank * self.vh : (rank + 1) * self.vh]
      dt_b = get_pt("linear_attn.dt_bias").float().numpy()[rank * self.vh : (rank + 1) * self.vh]
      a_neg = np.pad(-np.exp(a_log), (0, 64 - self.vh)).reshape(4, 1, 16)
      dt_pad = np.pad(dt_b, (0, 64 - self.vh)).reshape(4, 1, 16)
      gnorm = get_pt("linear_attn.norm.weight").float().numpy().reshape(VD_T, 1, 16)

      base |= dict(
        w_qkvz=tt(w_qkvz, dtype=bfp8, shape=(self.qkvz_blk, DT, 4, 16, 16), device=dev),
        w_ba=tt(w_ba, dtype=bf16, shape=(2, DT, 4, 16, 16), device=dev),
        w_out=tt(w_out, dtype=bfp8, shape=(D_BLK, self.z_t, 4, 16, 16), device=dev),
        conv_w=tt(cw_t, shape=(4, self.conv_t, 1, 16), device=dev),
        A_neg=tt(a_neg, shape=(4, 1, 16), device=dev),
        dt_bias=tt(dt_pad, shape=(4, 1, 16), device=dev),
        gdn_norm=tt(gnorm, shape=(VD_T, 1, 16), device=dev),
      )
    return SimpleNamespace(**base)

  def _prefix_view(self, t:Tensor, shape:tuple[int, ...]) -> Tensor:
    nbytes = int(math.prod(shape)) * t.dtype.itemsize
    mem = None if t.is_abstract else t.mem.view(0, nbytes)
    v = Tensor(mem, shape, t.dtype, t.space, t.name)
    v.storage = t.storage
    return v

  def _proj_view(self, proj:Tensor, mt:int, blk:int) -> Tensor:
    return self._prefix_view(proj, (mt, blk, 4, 16, 16))

  def _attn_out_view(self, buf:Tensor, mt:int, tiles:int) -> Tensor:
    return self._prefix_view(buf, (mt, tiles, 16, 16))

  def decode_layer(self, g:CommandGraph, i:int, max_pos:int|Param):
    """Append one decode layer across all TP ranks into CommandGraph `g`."""
    rms = rmsnorm_kernel(1)
    for r in self.ranks:
      l, s, c = r.layers[i], r.s, r.caches[i]
      g.launch(rms, s.h, l.in_norm, s.xn)
      if l.full:
        qkvg = self._proj_view(s.proj, 1, self.qkvg_blk)
        qkvg_flat = qkvg.view(1, self.qkvg_blk * 4, 16, 16)
        a_out = self._attn_out_view(s.attn_out, 1, self.h_q * HD_T)
        g.launch(linear_proj, s.xn, l.w_qkvg, qkvg, fidelity=2, add_res=False, tp=1)
        g.launch(qk_rope_decode, qkvg_flat, l.q_norm, l.k_norm, r.cos, r.sin, s.pos, c.kv, s.q_dec)
        g.launch(attn_decode, s.q_dec, qkvg_flat, c.kv, s.pos, a_out, max_pos, splits=self.attn_splits)
        g.launch(linear_proj, a_out, l.w_o, s.h.view(1, D_BLK, 4, 16, 16), fidelity=2, add_res=True, tp=self.tp)
      else:
        qkvz = self._proj_view(s.proj, 1, self.qkvz_blk)
        qkvz_flat = qkvz.view(1, self.qkvz_blk * 4, 16, 16)
        a_out = self._attn_out_view(s.attn_out, 1, self.z_t)
        g.launch(linear_proj, s.xn, l.w_qkvz, qkvz, fidelity=2, add_res=False, tp=1)
        g.launch(linear_proj, s.xn, l.w_ba, s.ba, fidelity=2, add_res=False, tp=1)
        g.launch(gdn_conv_decode, qkvz_flat, c.conv, l.conv_w, s.qkv_conv)
        g.launch(gdn_decode, c.S, s.qkv_conv, qkvz_flat, s.ba, l.A_neg, l.dt_bias, l.gdn_norm, a_out)
        g.launch(linear_proj, a_out, l.w_out, s.h.view(1, D_BLK, 4, 16, 16), fidelity=2, add_res=True, tp=self.tp)
      g.launch(rms, s.h, l.post_norm, s.xn)
      g.launch(mlp_gate_up, s.xn, l.w_gu, s.mlp_act)
      g.launch(linear_proj, s.mlp_act.view(1, self.inter_t, 16, 16), l.w_down, s.h.view(1, D_BLK, 4, 16, 16),
               fidelity=l.down_fid, add_res=True, tp=self.tp)

  def prefill_layer(self, g:CommandGraph, i:int, chunk_size:int, base:int|Param, live:int|Param, slot:int|Param,
                    *, skip_in_norm:bool=False, next_in_norm_layer:int|None=None):
    """Append one chunked prefill layer (`chunk_size` tokens) using 2D-multicast GEMMs across all TP ranks."""
    mt = chunk_size // 16
    use_peak = (mt >= 40 and mt % 40 == 0 and self.tp == 2)
    rm_p = mt // 40
    rms = rmsnorm_kernel(mt) if mt <= 6 else rmsnorm_prefill
    def launch_gemm(x_t, w_t, out_t, kt, nb, fid, add_out=False):
      if use_peak and nb <= 143:
        cfg = peak_gemm_cfg(rm_p, nb, kt, out_t.dtype is bf16)
        g.launch(gemm_peak_prefill, x_t, w_t, out_t, fidelity=fid, add_out=add_out, **cfg)
      else:
        mh, rm, rn, slab, folded = prefill_plan(mt, nb, kt)
        g.launch(gemm_prefill, x_t, w_t, out_t, mh=mh, rm=rm, rn=rn, slab=slab, fidelity=fid, add_out=add_out, folded=folded)

    for r in self.ranks:
      l, s, c = r.layers[i], r.s, r.caches[i]
      h_pre = self._prefix_view(s.h_pre, (mt, DT, 16, 16))
      h_blk = h_pre.view(mt, D_BLK, 4, 16, 16)
      h_tmp = self._prefix_view(s.h_tmp_pre_bf16 if use_peak else s.h_tmp_pre, (mt, D_BLK, 4, 16, 16))
      xn_pre = self._prefix_view(s.xn_pre, (mt, DT, 16, 16))
      xn_4 = xn_pre.view(mt // 4, DT, 4, 16, 16) if use_peak else None
      xn_10 = xn_pre.view(10, rm_p, DT, 4, 16, 16) if use_peak else xn_pre
      mlp_act = self._prefix_view(s.mlp_act_pre, (mt, self.inter_blk, 4, 16, 16))
      mlp_act_10 = mlp_act.view(10, rm_p, self.inter_blk, 4, 4, 16, 16) if use_peak else mlp_act

      if use_peak:
        if not skip_in_norm: g.launch(rmsnorm_prefill_4, h_pre, l.in_norm, xn_4)
      else:
        g.launch(rms, h_pre, l.in_norm, xn_pre)
      if l.full:
        qkvg = self._proj_view(s.proj_pre, mt, self.qkvg_blk)
        qkvg_flat = qkvg.view(mt, self.qkvg_blk * 4, 16, 16)
        q_pre = self._prefix_view(s.q_pre, (self.h_q, mt, HD_T, 16, 16))
        a_out = self._attn_out_view(s.attn_out_pre, mt, self.h_q * HD_T)
        a_out_10 = a_out.view(10, rm_p, self.h_q * HD_T, 4, 16, 16) if use_peak else a_out
        launch_gemm(xn_10, l.w_qkvg, qkvg, DT, self.qkvg_blk, 2, add_out=False)
        g.launch(qk_rope_prefill, qkvg_flat, l.q_norm, l.k_norm, r.cos, r.sin, c.kv, q_pre, base, live, slot)
        g.launch(attn_prefill, q_pre, qkvg_flat, c.kv, a_out, base, slot, layout4=use_peak)
        if self.tp == 1:
          launch_gemm(a_out_10, l.w_o, h_blk, self.h_q * HD_T, D_BLK, 2, add_out=True)
        elif use_peak:
          launch_gemm(a_out_10, l.w_o, h_tmp, self.h_q * HD_T, D_BLK, 2, add_out=False)
          g.launch(allreduce_rmsnorm_prefill_4, h_tmp, h_pre, l.post_norm, xn_4)
        else:
          launch_gemm(a_out_10, l.w_o, h_tmp, self.h_q * HD_T, D_BLK, 2, add_out=False)
          g.launch(allreduce_add, h_tmp, h_blk)
      else:
        qkvz = self._proj_view(s.proj_pre, mt, self.qkvz_blk)
        qkvz_flat = qkvz.view(mt, self.qkvz_blk * 4, 16, 16)
        ba_pre = self._prefix_view(s.ba_pre, (mt, 2, 4, 16, 16))
        qkv_conv = self._prefix_view(s.qkv_conv_pre, (mt, self.conv_t, 16, 16))
        a_out = self._attn_out_view(s.attn_out_pre, mt, self.z_t)
        a_out_10 = a_out.view(10, rm_p, self.z_t, 4, 16, 16) if use_peak else a_out
        launch_gemm(xn_10, l.w_qkvz, qkvz, DT, self.qkvz_blk, 2, add_out=False)
        if use_peak: g.launch(ba_prefill_4, xn_4, l.w_ba, ba_pre)
        else: g.launch(linear_proj, xn_pre, l.w_ba, ba_pre, fidelity=2, add_res=False, tp=1)
        g.launch(gdn_conv_prefill, qkvz_flat, c.conv, l.conv_w, r.conv_shifts, qkv_conv, live, slot)
        vsplit = 4 if self.vh * 4 <= CORES else 2 if self.vh * 2 <= CORES else 1
        gwq = self._prefix_view(s.gdn_wq, (self.vh, mt, KD_T, 2, 16, 16))
        gu = self._prefix_view(s.gdn_u, (self.vh, mt, VD_T, 16, 16))
        gk = self._prefix_view(s.gdn_kdec, (self.vh, mt, KD_T, 16, 16))
        gqk = self._prefix_view(s.gdn_qk, (self.vh, mt, 16, 16))
        gel = self._prefix_view(s.gdn_el, (self.vh, mt, 16, 16))
        g.launch(gdn_prep_prefill, qkv_conv, ba_pre, l.A_neg, l.dt_bias, r.tril,
                 gwq, gu, gk, gqk, gel, live)
        g.launch(gdn_recur_prefill, c.S, gwq, gu, gk, gqk, gel, qkvz_flat, l.gdn_norm,
                 a_out, slot, vsplit=vsplit, layout4=use_peak)
        if self.tp == 1:
          launch_gemm(a_out_10, l.w_out, h_blk, self.z_t, D_BLK, 2, add_out=True)
        elif use_peak:
          launch_gemm(a_out_10, l.w_out, h_tmp, self.z_t, D_BLK, 2, add_out=False)
          g.launch(allreduce_rmsnorm_prefill_4, h_tmp, h_pre, l.post_norm, xn_4)
        else:
          launch_gemm(a_out_10, l.w_out, h_tmp, self.z_t, D_BLK, 2, add_out=False)
          g.launch(allreduce_add, h_tmp, h_blk)

      if use_peak:
        g.launch(mlp_gu_peak_prefill, xn_10, l.w_gu, mlp_act_10, slab=16, slab_last=32, b_stages=2, a_stages=4)
        mlp_in = mlp_act.view(10, rm_p, self.inter_t, 4, 16, 16)
      else:
        g.launch(rms, h_pre, l.post_norm, xn_pre)
        mh, rm, rn, slab, folded = prefill_plan(mt, self.inter_blk, DT)
        g.launch(mlp_gate_up_prefill, xn_pre, l.w_gu, mlp_act, mh=mh, rm=rm, rn=rn, slab=slab, folded=folded)
        mlp_in = mlp_act.view(mt, self.inter_t, 16, 16)
      if self.tp == 1:
        launch_gemm(mlp_in, l.w_down, h_blk, self.inter_t, D_BLK, l.down_fid, add_out=True)
      elif use_peak and next_in_norm_layer is not None:
        launch_gemm(mlp_in, l.w_down, h_tmp, self.inter_t, D_BLK, l.down_fid, add_out=False)
        g.launch(allreduce_rmsnorm_prefill_4, h_tmp, h_pre, r.layers[next_in_norm_layer].in_norm, xn_4)
      else:
        launch_gemm(mlp_in, l.w_down, h_tmp, self.inter_t, D_BLK, l.down_fid, add_out=False)
        g.launch(allreduce_add, h_tmp, h_blk)

  def build_decode_body(self, g:CommandGraph, max_pos:int|Param):
    for r in self.ranks: g.launch(embed_tokens, r.embed, r.s.tokens_dec, r.s.h)
    for i in self.layer_ids: self.decode_layer(g, i, max_pos)

  def build_head(self, g:CommandGraph):
    rms = rmsnorm_kernel(1)
    for r in self.ranks:
      g.launch(rms, r.s.h, r.norm, r.s.xn)
      g.launch(lm_head_argmax, r.s.xn, r.lm_head, r.s.best_v, r.s.best_i)
      g.launch(reduce_argmax, r.s.best_v, r.s.best_i, r.s.out_v, r.s.out_i)

  def build_prefill_chunk(self, g:CommandGraph, chunk_size:int, base:int|Param, live:int|Param, slot:int|Param):
    mt = chunk_size // 16
    for r in self.ranks:
      tok_v = self._prefix_view(r.s.tokens_pre, (chunk_size, 1, 16))
      h_v = self._prefix_view(r.s.h_pre, (mt, DT, 16, 16))
      g.launch(embed_tokens, r.embed, tok_v, h_v)
    for idx, i in enumerate(self.layer_ids):
      nxt = self.layer_ids[idx + 1] if idx + 1 < len(self.layer_ids) else None
      self.prefill_layer(g, i, chunk_size, base, live, slot, skip_in_norm=(idx > 0), next_in_norm_layer=nxt)
    for r in self.ranks:
      h_v = self._prefix_view(r.s.h_pre, (mt, DT, 16, 16))
      g.launch(copy_last_hidden, h_v, r.s.h, live, slot)

  @classmethod
  def trace_offline(cls, *, tp:int=1, slots:int=1, max_ctx:int=262144, prefill_buckets:tuple[int, ...]=PREFILL_BUCKETS):
    m = cls(tp=tp, slots=slots, max_ctx=max_ctx, prefill_buckets=prefill_buckets, layers=[0, 3], offline=True)
    dec_g = CommandGraph()
    m.build_decode_body(dec_g, Param("max_pos", "i"))
    m.build_head(dec_g)
    pre_gs = {}
    for b in m.prefill_buckets:
      pg = CommandGraph()
      m.build_prefill_chunk(pg, b, Param("base", "i"), Param("live", "i"), Param("slot", "i"))
      pre_gs[b] = pg
    return dec_g, pre_gs, m

  def reset_caches(self):
    g = CommandGraph(self.cluster)
    for r in self.ranks:
      for i, c in r.caches.items():
        if is_full_attn(i):
          g.launch(zero_buf, c.kv.view(-1, 16, 16))
        else:
          g.launch(zero_buf, c.conv.view(-1, 16, 16))
          g.launch(zero_buf, c.S.view(-1, 16, 16))
    g.compile().run(wait=True)

  def _write_i32_rows(self, t:Tensor, vals:list[int]):
    arr = np.zeros((t.shape[0], 1, 16), dtype=np.int32)
    for i, v in enumerate(vals): arr[i, 0, :] = v
    g = CommandGraph(self.cluster)
    g.copy(t.mem, memoryview(arr))
    g.compile().run(wait=True)

  def _pick_tokens(self) -> list[int]:
    """Read per-rank argmax (16 rows) and pick winning token across TP ranks."""
    vals = [r.s.out_v.numpy()[0, :, 0] for r in self.ranks]
    idxs = [r.s.out_i.numpy()[0, :, 0] for r in self.ranks]
    out = []
    for b in range(self.slots):
      if self.tp == 1:
        out.append(int(idxs[0][b]))
      else:
        if vals[0][b] >= vals[1][b]: out.append(int(idxs[0][b]))
        else: out.append(int(idxs[1][b]) + VOCAB // 2)
    return out

  def _plan_chunks(self, n_tokens:int) -> list[tuple[int, int, int]]:
    """Decompose `n_tokens` into (base, bucket_size, live) chunks without huge padding overshoots."""
    chunks, base, rem = [], 0, n_tokens
    desc = sorted(self.prefill_buckets, reverse=True)
    while rem > 0:
      # Use a large bucket only if rem >= half its size; otherwise pick the largest bucket <= rem (or smallest bucket)
      b = self.prefill_buckets[0]
      for cand in desc:
        if rem >= cand // 2:
          b = cand
          break
      live = min(b, rem)
      chunks.append((base, b, live))
      base += live
      rem -= live
    return chunks

  def generate(self, prompts:list[list[int]], max_new_tokens:int) -> tuple[list[list[int]], dict]:
    """Prefill 1..slots prompts using bucketed 2D-multicast chunks and decode `max_new_tokens` steps."""
    assert 1 <= len(prompts) <= self.slots, f"got {len(prompts)} prompts for slots={self.slots}"
    self.reset_caches()
    plans = [self._plan_chunks(len(p)) for p in prompts]
    used_buckets = sorted({b for pl in plans for _, b, _ in pl})
    pre_runs = {}
    for b in used_buckets:
      pre_g = CommandGraph(self.cluster)
      self.build_prefill_chunk(pre_g, b, Param("base", "i"), Param("live", "i"), Param("slot", "i"))
      pre_runs[b] = pre_g.compile()

    dec_g = CommandGraph(self.cluster)
    self.build_decode_body(dec_g, Param("max_pos", "i"))
    self.build_head(dec_g)
    dec_run = dec_g.compile()

    head_g = CommandGraph(self.cluster)
    self.build_head(head_g)
    head_run = head_g.compile()

    t_pre0 = time.perf_counter()
    total_pre_toks = 0
    positions = [0] * self.slots
    profile_marker("prefill")
    for slot, (toks, pl) in enumerate(zip(prompts, plans)):
      assert len(toks) > 0 and len(toks) + max_new_tokens <= self.max_ctx
      total_pre_toks += len(toks)
      for base, b, live in pl:
        chunk = toks[base : base + live]
        for r in self.ranks:
          tok_v = self._prefix_view(r.s.tokens_pre, (b, 1, 16))
          self._write_i32_rows(tok_v, chunk)
        pre_runs[b].run({"base": base, "live": live, "slot": slot}, wait=True)
      positions[slot] = len(toks)
    t_pre = time.perf_counter() - t_pre0

    # First generated token from prefill's final hidden state
    head_run.run(wait=True)
    next_toks = self._pick_tokens()
    generated = [[next_toks[b]] for b in range(len(prompts))]

    step_times = []
    profile_marker("decode")
    for step in range(max_new_tokens - 1):
      cur_pos = [positions[b] + step for b in range(self.slots)]
      for r in self.ranks:
        self._write_i32_rows(r.s.tokens_dec, [generated[b][-1] if b < len(prompts) else 0 for b in range(16)])
        self._write_i32_rows(r.s.pos, cur_pos)
      t0 = time.perf_counter()
      dec_run.run({"max_pos": max(cur_pos)}, wait=True)
      next_toks = self._pick_tokens()
      step_times.append(time.perf_counter() - t0)
      for b in range(len(prompts)): generated[b].append(next_toks[b])
    profile_marker("done")

    stats = dict(
      prefill_tokens=total_pre_toks,
      prefill_s=t_pre,
      prefill_tok_s=total_pre_toks / max(t_pre, 1e-9),
      decode_ms=float(np.median(step_times[1:] or step_times)) * 1e3 if step_times else 0.0,
    )
    return generated, stats


# =============================================================================
# PyTorch Reference Implementation (exact dequantized weights) & Verifier
# =============================================================================

def _ref_rmsnorm(x:torch.Tensor, w_plus_1:torch.Tensor) -> torch.Tensor:
  x_f = x.float()
  return (x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + EPS) * w_plus_1.float()).to(torch.bfloat16).float()

def _ref_rope(x:torch.Tensor, positions:torch.Tensor, cos_np:np.ndarray, sin_np:np.ndarray) -> torch.Tensor:
  # x: [B, T, H, 256], positions: [B, T]
  cos = torch.from_numpy(cos_np.reshape(-1, ROPE_DIM // 2))[positions].unsqueeze(2)  # [B, T, 1, 32]
  sin = torch.from_numpy(sin_np.reshape(-1, ROPE_DIM // 2))[positions].unsqueeze(2)
  x0, x1, x_pass = x[..., :32], x[..., 32:64], x[..., 64:]
  return torch.cat([x0 * cos - x1 * sin, x1 * cos + x0 * sin, x_pass], dim=-1)

class RefLayer:
  """Exact PyTorch FP32 reference for one Qwen 3.8 27B layer using the exact dequantized checkpoint weights."""
  def __init__(self, safetensors_path:Path, bfp_formats:dict[str, str], i:int):
    self.i, self.full = i, is_full_attn(i)
    f_pt = safe_open(str(safetensors_path), framework="pt")
    f_np = safe_open(str(safetensors_path), framework="numpy")
    pre = f"model.language_model.layers.{i}."
    dq = lambda name: torch.from_numpy(dequant_kn32(f_np.get_tensor(pre + name), bfp_formats[pre + name]))
    self.in_norm = 1.0 + f_pt.get_tensor(pre + "input_layernorm.weight").float()
    self.post_norm = 1.0 + f_pt.get_tensor(pre + "post_attention_layernorm.weight").float()
    self.w_gate = dq("mlp.gate_proj.weight")
    self.w_up = dq("mlp.up_proj.weight")
    self.w_down = dq("mlp.down_proj.weight")
    if self.full:
      self.w_q = dq("self_attn.q_proj.weight")
      self.w_k = dq("self_attn.k_proj.weight")
      self.w_v = dq("self_attn.v_proj.weight")
      self.w_o = dq("self_attn.o_proj.weight")
      self.q_norm = 1.0 + f_pt.get_tensor(pre + "self_attn.q_norm.weight").float()
      self.k_norm = 1.0 + f_pt.get_tensor(pre + "self_attn.k_norm.weight").float()
    else:
      self.w_qkv = dq("linear_attn.in_proj_qkv.weight")
      self.w_z = dq("linear_attn.in_proj_z.weight")
      self.w_b = f_pt.get_tensor(pre + "linear_attn.in_proj_b.weight").float().T
      self.w_a = f_pt.get_tensor(pre + "linear_attn.in_proj_a.weight").float().T
      self.w_out = dq("linear_attn.out_proj.weight")
      self.conv_w = f_pt.get_tensor(pre + "linear_attn.conv1d.weight").float().squeeze(1)  # [10240, 4]
      self.A_neg = -torch.exp(f_pt.get_tensor(pre + "linear_attn.A_log").float())
      self.dt_bias = f_pt.get_tensor(pre + "linear_attn.dt_bias").float()
      self.gdn_norm = f_pt.get_tensor(pre + "linear_attn.norm.weight").float()

  def forward(self, x:torch.Tensor, positions:torch.Tensor, state:dict, cos_np:np.ndarray, sin_np:np.ndarray) -> torch.Tensor:
    """x: [B, T, 5120] float32, positions: [B, T] int64. Updates `state` in place."""
    B, T, _ = x.shape
    xn = _ref_rmsnorm(x, self.in_norm)
    if self.full:
      qg = (xn @ self.w_q).view(B, T, H_Q, 2, HD)
      q, gate = qg[:, :, :, 0], qg[:, :, :, 1]
      k = (xn @ self.w_k).view(B, T, H_KV, HD)
      v = (xn @ self.w_v).view(B, T, H_KV, HD).to(torch.bfloat16).float()
      q = _ref_rope(_ref_rmsnorm(q, self.q_norm), positions, cos_np, sin_np).to(torch.bfloat16).float()
      k = _ref_rope(_ref_rmsnorm(k, self.k_norm), positions, cos_np, sin_np).to(torch.bfloat16).float()
      if "k" not in state:
        state["k"] = torch.zeros(B, H_KV, int(positions.max()) + 64, HD)
        state["v"] = torch.zeros(B, H_KV, int(positions.max()) + 64, HD)
      for b in range(B):
        for t in range(T):
          p = int(positions[b, t])
          state["k"][b, :, p] = k[b, t]
          state["v"][b, :, p] = v[b, t]
      outs = []
      for b in range(B):
        b_outs = []
        for t in range(T):
          p = int(positions[b, t])
          kb = state["k"][b, :, :p + 1].repeat_interleave(GQA, dim=0)  # [24, L, 256]
          vb = state["v"][b, :, :p + 1].repeat_interleave(GQA, dim=0)
          scores = torch.einsum("hd,hld->hl", q[b, t] * (HD ** -0.5), kb)
          probs = torch.softmax(scores, dim=-1)
          o_t = torch.einsum("hl,hld->hd", probs, vb) * torch.sigmoid(gate[b, t])
          b_outs.append(o_t.reshape(-1))
        outs.append(torch.stack(b_outs, dim=0))
      attn_out = torch.stack(outs, dim=0).to(torch.bfloat16).float()
      x = x + attn_out @ self.w_o
    else:
      qkv = xn @ self.w_qkv  # [B, T, 10240]
      z = (xn @ self.w_z).view(B, T, VH, VD)
      b_in = xn @ self.w_b   # [B, T, 48]
      a_in = xn @ self.w_a   # [B, T, 48]
      if "conv" not in state:
        state["conv"] = torch.zeros(B, 3, CONV_DIM)
        state["S"] = torch.zeros(B, VH, KD, VD)
      # Causal 4-tap conv1d + silu
      full_seq = torch.cat([state["conv"], qkv], dim=1)  # [B, 3+T, 10240]
      state["conv"] = full_seq[:, -3:].clone()
      conv_y = sum(full_seq[:, k : k + T] * self.conv_w[:, k] for k in range(4))
      conv_y = torch.nn.functional.silu(conv_y)
      q_c = conv_y[..., :KH * KD].view(B, T, KH, KD).repeat_interleave(GDN_REP, dim=2)
      k_c = conv_y[..., KH * KD : 2 * KH * KD].view(B, T, KH, KD).repeat_interleave(GDN_REP, dim=2)
      v_c = conv_y[..., 2 * KH * KD:].view(B, T, VH, VD)
      q_c = q_c * torch.rsqrt((q_c * q_c).sum(-1, keepdim=True) + EPS) * (KD ** -0.5)
      k_c = k_c * torch.rsqrt((k_c * k_c).sum(-1, keepdim=True) + EPS)
      beta = torch.sigmoid(b_in)
      g = self.A_neg * torch.nn.functional.softplus(a_in + self.dt_bias)
      S = state["S"]
      o_list = []
      for t in range(T):
        dec = torch.exp(g[:, t])[:, :, None, None]
        S = S * dec
        v_pred = (S * k_c[:, t, :, :, None]).sum(-2)
        delta = (v_c[:, t] - v_pred) * beta[:, t, :, None]
        S = S + k_c[:, t, :, :, None] * delta[:, :, None, :]
        o_list.append((S * q_c[:, t, :, :, None]).sum(-2))
      state["S"] = S
      o = torch.stack(o_list, dim=1)  # [B, T, VH, VD]
      o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + EPS) * self.gdn_norm * torch.nn.functional.silu(z)
      x = x + o.reshape(B, T, -1).to(torch.bfloat16).float() @ self.w_out
    # MLP
    xn2 = _ref_rmsnorm(x, self.post_norm)
    act = (torch.nn.functional.silu(xn2 @ self.w_gate) * (xn2 @ self.w_up)).to(torch.bfloat16).float()
    return x + act @ self.w_down

def _pack_hidden(x_np:np.ndarray, mt:int) -> np.ndarray:
  """[T, 5120] -> [mt, 320, 16, 16] float32 (zero-padded to mt*16 rows)."""
  T = x_np.shape[0]
  pad = np.zeros((mt * 16, D), dtype=np.float32)
  pad[:T] = x_np
  return np.ascontiguousarray(pad.reshape(mt, 16, DT, 16).transpose(0, 2, 1, 3))

def _unpack_hidden(t:Tensor, T:int) -> np.ndarray:
  return t.numpy().transpose(0, 2, 1, 3).reshape(-1, D)[:T]

def verify_layers(*, tp:int=1, weights_name:str=DEFAULT_WEIGHTS):
  """Verify Layer 0 (GDN) and Layer 3 (Full Attn) on live Blackhole hardware against PyTorch FP32 reference."""
  print(f"\n=== Verifying Qwen 3.8 27B (tp={tp}, weights={weights_name}) ===", flush=True)
  slots, max_ctx = 4, 2048
  buckets = (64, 256, 1280)
  model = Qwen38(tp=tp, slots=slots, max_ctx=max_ctx, prefill_buckets=buckets,
                 weights_name=weights_name, layers=[0, 3], head=False)
  cos_np, sin_np = rope_tables(max_ctx)
  refs = {i: RefLayer(model.safetensors_path, model.bfp_formats, i) for i in (0, 3)}
  rng = np.random.default_rng(1234)

  # --- Test 1: Batched Decode (slots=4, 4 steps) ---
  print(f"\n[1/3] Batched decode (slots={slots}, 4 steps) on layers 0 (GDN) & 3 (Full Attn)...", flush=True)
  model.reset_caches()
  dec_g = CommandGraph(model.cluster)
  for i in (0, 3): model.decode_layer(dec_g, i, Param("max_pos", "i"))
  dec_run = dec_g.compile()
  ref_states = {0: {}, 3: {}}
  for step in range(4):
    x_in = rng.standard_normal((slots, D)).astype(np.float32) * 0.5
    h_tiled = _pack_hidden(x_in, 1)
    for r in model.ranks:
      cg = CommandGraph(model.cluster)
      cg.copy(r.s.h.mem, memoryview(h_tiled))
      cg.compile().run(wait=True)
      model._write_i32_rows(r.s.pos, [step] * slots)
    dec_run.run({"max_pos": step}, wait=True)
    got0 = _unpack_hidden(model.ranks[0].s.h, slots)
    if tp == 2:
      got1 = _unpack_hidden(model.ranks[1].s.h, slots)
      tp_diff = np.max(np.abs(got0 - got1))
      assert tp_diff < 1e-5, f"TP rank mismatch: {tp_diff}"
    x_ref = torch.from_numpy(x_in)[:, None, :]
    pos_t = torch.full((slots, 1), step, dtype=torch.long)
    for i in (0, 3): x_ref = refs[i].forward(x_ref, pos_t, ref_states[i], cos_np, sin_np)
    want = x_ref[:, 0].numpy()
    rel = np.linalg.norm(got0 - want) / np.linalg.norm(want)
    print(f"  decode step {step}: rel_L2={rel:.4e}" + (f" (tp_diff={tp_diff:.2e})" if tp == 2 else ""), flush=True)
    assert rel < 2.5e-2, f"decode step {step} rel error too high: {rel}"

  # --- Test 2: Chunked Prefill across 256 + 64 buckets (275 tokens = 256 + 19) + 2 Decode Steps ---
  print(f"\n[2/3] Bucketed prefill (275 tokens = 256 + 64[live=19]) + 2 decode steps...", flush=True)
  model.reset_caches()
  pre_runs = {}
  for b in (64, 256, 1280):
    pg = CommandGraph(model.cluster)
    for i in (0, 3): model.prefill_layer(pg, i, b, Param("base", "i"), Param("live", "i"), Param("slot", "i"))
    pre_runs[b] = pg.compile()
  ref_states = {0: {}, 3: {}}
  prompt_len = 275
  x_prompt = rng.standard_normal((prompt_len, D)).astype(np.float32) * 0.5
  for base, b, live in model._plan_chunks(prompt_len):
    mt = b // 16
    h_tiled = _pack_hidden(x_prompt[base : base + live], mt)
    for r in model.ranks:
      hv = model._prefix_view(r.s.h_pre, (mt, DT, 16, 16))
      cg = CommandGraph(model.cluster)
      cg.copy(hv.mem, memoryview(h_tiled))
      cg.compile().run(wait=True)
    pre_runs[b].run({"base": base, "live": live, "slot": 0}, wait=True)
    hv0 = model._prefix_view(model.ranks[0].s.h_pre, (mt, DT, 16, 16))
    got = _unpack_hidden(hv0, live)
    x_ref = torch.from_numpy(x_prompt[base : base + live])[None, :, :]
    pos_t = torch.arange(base, base + live, dtype=torch.long)[None, :]
    for i in (0, 3): x_ref = refs[i].forward(x_ref, pos_t, ref_states[i], cos_np, sin_np)
    want = x_ref[0].numpy()
    rel = np.linalg.norm(got - want) / np.linalg.norm(want)
    print(f"  prefill bucket={b:4d} [{base}:{base+live}]: rel_L2={rel:.4e}", flush=True)
    assert rel < 2.5e-2, f"prefill bucket {b} rel error too high: {rel}"

  for step in range(2):
    p = prompt_len + step
    x_in = rng.standard_normal((1, D)).astype(np.float32) * 0.5
    h_tiled = _pack_hidden(x_in, 1)
    for r in model.ranks:
      cg = CommandGraph(model.cluster)
      cg.copy(r.s.h.mem, memoryview(h_tiled))
      cg.compile().run(wait=True)
      model._write_i32_rows(r.s.pos, [p] + [0] * (slots - 1))
    dec_run.run({"max_pos": p}, wait=True)
    got = _unpack_hidden(model.ranks[0].s.h, 1)
    x_ref = torch.from_numpy(x_in)[:, None, :]
    pos_t = torch.tensor([[p]], dtype=torch.long)
    for i in (0, 3): x_ref = refs[i].forward(x_ref, pos_t, ref_states[i], cos_np, sin_np)
    want = x_ref[:, 0].numpy()
    rel = np.linalg.norm(got - want) / np.linalg.norm(want)
    print(f"  post-prefill decode pos={p}: rel_L2={rel:.4e}", flush=True)
    assert rel < 2.5e-2, f"post-prefill decode rel error too high: {rel}"

  # --- Test 3: 1280-token 13x10 matmul_peak prefill bucket ---
  print(f"\n[3/3] 1280-token 13x10 matmul_peak prefill bucket...", flush=True)
  model.reset_caches()
  ref_states = {0: {}, 3: {}}
  x_1k = rng.standard_normal((1280, D)).astype(np.float32) * 0.5
  h_tiled = _pack_hidden(x_1k, 80)
  for r in model.ranks:
    cg = CommandGraph(model.cluster)
    cg.copy(r.s.h_pre.mem, memoryview(h_tiled))
    cg.compile().run(wait=True)
  pre_runs[1280].run({"base": 0, "live": 1280, "slot": 0}, wait=True)
  got = _unpack_hidden(model.ranks[0].s.h_pre, 1280)
  x_ref = torch.from_numpy(x_1k)[None, :, :]
  pos_t = torch.arange(0, 1280, dtype=torch.long)[None, :]
  for i in (0, 3): x_ref = refs[i].forward(x_ref, pos_t, ref_states[i], cos_np, sin_np)
  want = x_ref[0].numpy()
  rel = np.linalg.norm(got - want) / np.linalg.norm(want)
  print(f"  prefill bucket=1280 [0:1280]: rel_L2={rel:.4e}", flush=True)
  assert rel < 2.5e-2, f"prefill 1280 rel error too high: {rel}"
  print(f"\nALL VERIFICATION CHECKS PASSED (tp={tp})!", flush=True)


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--check", action="store_true", help="trace and compile all kernels offline (TP=1 and TP=2)")
  ap.add_argument("--verify", action="store_true", help="verify layers 0 (GDN) & 3 (Full Attn) on silicon vs PyTorch")
  ap.add_argument("--tp", type=int, default=2, choices=(1, 2))
  ap.add_argument("--slots", type=int, default=1)
  ap.add_argument("--max-ctx", type=int, default=MAX_MODEL_CTX)
  ap.add_argument("--buckets", default="64,256,640,1280", help="comma-separated prefill chunk buckets")
  ap.add_argument("--weights", default=DEFAULT_WEIGHTS,
                  choices=("mixed_bfp4mlp_bfp8down_bfp8attn", "mixed_bfp4mlp_bfp8attn"))
  ap.add_argument("--prompt", action="append", help="prompt text (repeat up to --slots times for batched decode)")
  ap.add_argument("--bench-prefill", type=int, default=0, help="benchmark synthetic prompt of N tokens")
  ap.add_argument("--tokens", type=int, default=32, help="new tokens to generate")
  args = ap.parse_args()
  buckets = tuple(int(x) for x in args.buckets.split(",") if x)
  if args.check:
    for tp in (1, 2):
      t0 = time.perf_counter()
      dec_g, pre_gs, _ = Qwen38.trace_offline(tp=tp, slots=args.slots, max_ctx=args.max_ctx, prefill_buckets=buckets)
      all_l = dec_g.launches + [l for pg in pre_gs.values() for l in pg.launches]
      uniq = {l.prog.pid: l for l in all_l if l.prog is not None}
      peak = max((l.prog.l1_end for l in uniq.values() if l.prog is not None), default=0)
      print(f"Offline compile TP={tp} OK in {time.perf_counter() - t0:.2f}s: "
            f"{len(all_l)} launches, {len(uniq)} unique kernels, peak L1 {peak / 1024:.1f} KiB", flush=True)
    return
  if args.verify:
    verify_layers(tp=args.tp, weights_name=args.weights)
    return
  from tokenizers import Tokenizer
  tok = Tokenizer.from_file(str(WEIGHTS_ROOT / "bf16/tokenizer.json"))
  if args.bench_prefill > 0:
    base_ids = tok.encode("The history of computer architecture spans from early vacuum tubes to modern massively parallel AI accelerators. ").ids
    prompt_ids = [(base_ids * (args.bench_prefill // len(base_ids) + 1))[:args.bench_prefill]]
    prompts_txt = [f"<{args.bench_prefill} synthetic tokens>"]
  else:
    prompts_txt = args.prompt or ["The capital of France is"]
    prompt_ids = [tok.encode(p).ids for p in prompts_txt]
  slots = max(args.slots, len(prompts_txt))
  model = Qwen38(tp=args.tp, slots=slots, max_ctx=args.max_ctx, prefill_buckets=buckets, weights_name=args.weights)
  gen_ids, stats = model.generate(prompt_ids, args.tokens)
  for b, (p_txt, g_ids) in enumerate(zip(prompts_txt, gen_ids)):
    if args.bench_prefill == 0:
      print(f"\n--- Slot {b} ---\n{p_txt}{tok.decode(g_ids)}", flush=True)
    else:
      print(f"\n--- Generated ({args.tokens} tok) ---\n{tok.decode(g_ids)}", flush=True)
  print(f"\nPrefill: {stats['prefill_tokens']} tok in {stats['prefill_s']*1e3:.1f} ms ({stats['prefill_tok_s']:.1f} tok/s) | "
        f"Decode: {stats['decode_ms']:.2f} ms/step ({len(prompts_txt)*1e3/max(stats['decode_ms'],1e-6):.1f} agg tok/s)", flush=True)

if __name__ == "__main__": main()
