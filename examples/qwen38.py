"""Qwen 3.8 27B (Qwen3.5 hybrid Gated DeltaNet + Full Attention) inference on Blackhole (v4 SSA).

Supports single-card (TP=1) and two-card 2x400G Ethernet (TP=2) via `noc.exchange`,
zero-reallocation decode graphs via `dram.update`, roofline-tuned double-buffered
K-slab GEMVs with hoisted multicast broadcasts, full sampling (temperature, top-k,
top-p, min-p, repetition penalty, seed), and 100% offline formal verification against
`examples/models/qwen.py`.

Offline check & formal verify:  python3 -m examples.qwen38 --check [--tp 2]
Live silicon layer verify:      python3 -m examples.qwen38 --verify [--tp 2]
Generate:                       python3 -m examples.qwen38 --prompt "The capital of France is" --tokens 64 --tp 2
"""
import argparse
import functools
import json
import math
import struct
import time
from pathlib import Path
from types import SimpleNamespace

import ml_dtypes
import numpy as np

from tinybh import (
  EQUAL,
  PROBED_OK,
  TILED,
  Buffer,
  CommandGraph,
  Param,
  Row,
  Tensor,
  Tile,
  all_cores,
  bf16,
  bfp4,
  bfp8,
  check,
  cols,
  cond,
  coord,
  core,
  dram,
  dst,
  exp,
  f32,
  fold,
  fpu,
  get_card,
  get_cluster,
  i32,
  jit,
  kernel,
  log,
  loop,
  noc,
  on,
  pack,
  rect,
  rows,
  rsqrt,
  sfpu,
  shard,
  sigmoid,
  silu,
  unpack,
  where,
)

# =============================================================================
# Model & Hardware Constants
# =============================================================================

CORES = 138
D, DT, D_BLK = 5120, 320, 80                # hidden_size = 5120 (320 x 16 = 80 x 64)
INTER, INTER_T, INTER_BLK = 17408, 1088, 272  # intermediate_size = 17408 (1088 x 16 = 272 x 64)
VOCAB, VOCAB_BLK = 248320, 3880             # vocab_size = 248320 (3880 x 64)
HALF_VOCAB, HALF_VOCAB_BLK = VOCAB // 2, VOCAB_BLK // 2  # 124160, 1940 (fits < 2 GiB in BF16)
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
CONV_DIM, CONV_T, CONV_BLK = 2 * KH * KD + VH * VD, 640, 160  # 10240 (640 x 16 = 160 x 64)

WEIGHTS_ROOT = Path(__file__).resolve().parents[2] / "weights/qwen3.8-27b"
DEFAULT_WEIGHTS = "mixed_bfp4mlp_bfp8down_bfp8attn"


def is_full_attn(layer_idx: int) -> bool:
  return (layer_idx + 1) % 4 == 0


def softplus(x):
  return where(x > 20.0, x, log(1.0 + exp(x)))


# =============================================================================
# Weight Repacking, Lookup Tables & Sampling Helpers
# =============================================================================

def repack_kn32_to_n64_k16(arr: np.ndarray) -> np.ndarray:
  """Byte-exact repack of kn_tiles_32x32_v1 [Kt32, Nt32, 64+4*M] -> [Nt32//2, Kt32*2, 64+4*M] (4 faces of 16x16)."""
  kt32, nt32, bsz = arr.shape
  assert nt32 % 2 == 0, f"expected even Nt32, got {nt32}"
  m = (bsz - 64) // 4
  exps = arr[:, :, :64].reshape(kt32, nt32 // 2, 2, 2, 2, 16)
  mants = arr[:, :, 64:].reshape(kt32, nt32 // 2, 2, 2, 2, m)
  exps = exps.transpose(1, 0, 3, 2, 4, 5).reshape(nt32 // 2, kt32 * 2, 64)
  mants = mants.transpose(1, 0, 3, 2, 4, 5).reshape(nt32 // 2, kt32 * 2, 4 * m)
  return np.ascontiguousarray(np.concatenate([exps, mants], axis=-1))


def dequant_kn32(arr: np.ndarray, fmt: str) -> np.ndarray:
  """Dequantize kn_tiles_32x32_v1 [Kt32, Nt32, bsz] into float32 [K, N] matching exact chip values."""
  kt32, nt32, _ = arr.shape
  e = arr[:, :, :64].reshape(kt32, nt32, 2, 2, 16, 1).astype(np.int32)
  if fmt == "bfp8_b":
    m = arr[:, :, 64:].reshape(kt32, nt32, 2, 2, 16, 16)
    sign = np.where((m & 0x80) != 0, -1.0, 1.0).astype(np.float32)
    val = sign * (m & 0x7F).astype(np.float32) * np.ldexp(np.float32(1.0), e - 127 - 6)
  elif fmt == "bfp4_b":
    mp = arr[:, :, 64:].reshape(kt32, nt32, 2, 2, 16, 8)
    m = np.empty((kt32, nt32, 2, 2, 16, 16), dtype=np.uint8)
    m[..., 0::2], m[..., 1::2] = mp & 0xF, (mp >> 4) & 0xF
    sign = np.where((m & 0x8) != 0, -1.0, 1.0).astype(np.float32)
    val = sign * (m & 0x7).astype(np.float32) * np.ldexp(np.float32(1.0), e - 127 - 2)
  else:
    raise ValueError(f"unknown bfp fmt {fmt}")
  return val.transpose(0, 2, 4, 1, 3, 5).reshape(kt32 * 32, nt32 * 32)


def faces_bf16(w_nk, n: int = 4) -> np.ndarray:
  """[N, K] torch.Tensor or ndarray -> bf16 uint16 [N/(16*n), K/16, n, 16(k), 16(n)] for x @ W."""
  if hasattr(w_nk, "to"):
    import torch
    a = w_nk.to(torch.bfloat16).view(torch.uint16).numpy()
  else:
    a = np.asarray(w_nk, dtype=ml_dtypes.bfloat16).view(np.uint16)
  a = np.pad(a, ((0, -a.shape[0] % (16 * n)), (0, 0)))
  return np.ascontiguousarray(a.reshape(-1, n, 16, a.shape[1] // 16, 16).transpose(0, 3, 1, 4, 2))


def rope_tables(max_ctx: int) -> tuple[np.ndarray, np.ndarray]:
  """Precompute partial RoPE cos/sin [max_ctx, ROPE_HALF_T, 1, 16] float32 for first 64 dims."""
  inv = 1.0 / (ROPE_THETA ** (np.arange(0, ROPE_DIM, 2, dtype=np.float64) / ROPE_DIM))
  angles = np.arange(max_ctx, dtype=np.float64)[:, None] * inv[None, :]
  cos = np.cos(angles).astype(np.float32).reshape(max_ctx, ROPE_HALF_T, 1, 16)
  sin = np.sin(angles).astype(np.float32).reshape(max_ctx, ROPE_HALF_T, 1, 16)
  return np.ascontiguousarray(cos), np.ascontiguousarray(sin)


def causal_mask_table() -> np.ndarray:
  """17-entry causal mask table [17, 1, 16]: entry `r` has 0.0 for col < r else -1e30."""
  return np.ascontiguousarray(
    np.where(np.arange(16)[None, :] < np.arange(17)[:, None], 0.0, -1e30).astype(np.float32).reshape(17, 1, 16)
  )


def row_select_table() -> np.ndarray:
  """16-entry row-selection table [16, 16, 16]: entry `r` has 1.0 on row `r` else 0.0."""
  tbl = np.zeros((16, 16, 16), dtype=np.float32)
  for r in range(16):
    tbl[r, r, :] = 1.0
  return np.ascontiguousarray(tbl)


def lane_select_table() -> np.ndarray:
  """16-entry 1-hot lane table [16, 1, 16]: entry `c` has 1.0 at col `c` else 0.0."""
  tbl = np.zeros((16, 1, 16), dtype=np.float32)
  for c in range(16):
    tbl[c, 0, c] = 1.0
  return np.ascontiguousarray(tbl)


def _upload(arr, *, dtype=None, shape=None, face: int = 16, device=0) -> Buffer:
  """Upload a NumPy array or PyTorch tensor into a tiled device Buffer."""
  if hasattr(arr, "numpy"):
    import torch
    arr = (arr.view(torch.uint16) if arr.dtype is torch.bfloat16 else arr).numpy()
  arr = np.ascontiguousarray(arr, np.float32 if (arr.dtype.kind == "f" and dtype is None) else arr.dtype)
  return Buffer.from_numpy(arr, dtype=dtype, device=device, shape=shape, layout=TILED, face=face)


def sample_token(
  logits: np.ndarray,
  *,
  temperature: float = 0.0,
  top_k: int = 0,
  top_p: float = 1.0,
  min_p: float = 0.0,
  repetition_penalty: float = 1.0,
  seen_tokens: list[int] | set[int] | None = None,
  rng: np.random.Generator | None = None,
) -> int:
  """Sample next token from 1D logits with exact greedy, repetition penalty, top-k, min-p, and shifted-cumsum top-p."""
  x = np.asarray(logits, dtype=np.float64).reshape(-1).copy()
  vocab = x.shape[0]
  if repetition_penalty != 1.0 and seen_tokens:
    pen = float(repetition_penalty)
    uniq = np.fromiter({int(t) for t in seen_tokens if 0 <= int(t) < vocab}, dtype=np.int64)
    if uniq.size:
      vals = x[uniq]
      x[uniq] = np.where(vals > 0.0, vals / pen, vals * pen)
  if temperature <= 0.0:
    return int(np.argmax(x))

  x /= float(temperature)
  if 0 < top_k < vocab:
    cand_ids = np.argpartition(x, vocab - top_k)[vocab - top_k :]
    cand_logits = x[cand_ids]
  else:
    cand_ids = np.arange(vocab, dtype=np.int64)
    cand_logits = x

  order = np.argsort(-cand_logits, kind="stable")
  cand_ids = cand_ids[order]
  cand_logits = cand_logits[order]

  probs = np.exp(cand_logits - cand_logits[0])
  probs /= probs.sum()

  if 0.0 < min_p < 1.0:
    keep = probs >= (float(min_p) * probs[0])
    keep[0] = True
    cand_ids, probs = cand_ids[keep], probs[keep]
    probs /= probs.sum()

  if 0.0 < top_p < 1.0:
    cumsum_prev = np.cumsum(probs) - probs
    keep = cumsum_prev < float(top_p)
    keep[0] = True
    cand_ids, probs = cand_ids[keep], probs[keep]
    probs /= probs.sum()

  if rng is None:
    rng = np.random.default_rng()
  cdf = np.cumsum(probs)
  cdf[-1] = 1.0
  idx = int(np.searchsorted(cdf, float(rng.random()), side="right"))
  return int(cand_ids[min(idx, cand_ids.shape[0] - 1)])


# =============================================================================
# v4 Functional SSA Kernels: Embed, RMSNorm, Roofline GEMVs, SwiGLU, LM Head
# =============================================================================

@functools.cache
def make_embed_token(half_vocab: int = HALF_VOCAB, d_blk: int = D_BLK, cores: int = 20):
  """Token embedding lookup split across two < 2 GiB BF16 tables, updating residual `h` in place."""
  assert d_blk % cores == 0
  b_per = d_blk // cores
  vocab = half_vocab * 2

  @kernel(cores=cores)
  def embed_token(
    embed_lo: Row[bf16, half_vocab, d_blk, 4],
    embed_hi: Row[bf16, half_vocab, d_blk, 4],
    h: Row[f32, d_blk, 4],
    tok: i32[0:vocab],
  ):
    out = dram.update(h)
    b0 = core.id * b_per
    t_lo = tok.clamp(0, half_vocab - 1)
    t_hi = (tok - half_vocab).clamp(0, half_vocab - 1)
    with on(tok < half_vocab):
      raw = noc.read(embed_lo[t_lo, b0 : b0 + b_per])
      for i in loop(b_per):
        out[b0 + i] = pack(unpack.dst(raw[i]))
    with on(tok >= half_vocab):
      raw = noc.read(embed_hi[t_hi, b0 : b0 + b_per])
      for i in loop(b_per):
        out[b0 + i] = pack(unpack.dst(raw[i]))
    return out

  return embed_token


@functools.cache
def make_centered_rmsnorm(d_blk: int = D_BLK, cores: int = 20):
  """Centered RMSNorm `rms(x) * (1 + w)` using `noc.gather` + `noc.broadcast` across `cores`."""
  assert d_blk % cores == 0
  b_per = d_blk // cores
  dim = d_blk * 64

  @kernel(cores=cores)
  def centered_rmsnorm(x: Row[f32, d_blk, 4], w: Row[f32, d_blk, 4]):
    out = dram.alloc((d_blk, 4), bf16, face=1)
    c = core.id
    b0 = c * b_per
    xl = noc.read(x[b0 : b0 + b_per])
    wl = noc.read(w[b0 : b0 + b_per])
    ss = fold(b_per, dst.zeros((), face=1), lambda i, acc: acc + sfpu.sum(unpack.dst(xl[i]) * unpack.dst(xl[i])))
    g = noc.gather(pack(ss), root=(0, 0), at=c, count=cores)
    inv_l1 = pack(rsqrt(fold(cores, dst.zeros((), face=1), lambda i, acc: acc + unpack.dst(g[i])) * (1.0 / dim) + EPS))
    inv = unpack.dst(noc.broadcast(inv_l1, group=all_cores(root=(0, 0))))
    for i in loop(b_per):
      out[b0 + i] = pack(unpack.dst(xl[i]) * inv * (unpack.dst(wl[i]) + 1.0), dtype=bf16)
    return out

  return centered_rmsnorm


@functools.cache
def make_gemv(cores: int = CORES, slab: int = 16, fidelity: int | None = 2):
  """Roofline DRAM GEMV: hoisted `all_cores()` X broadcast + double-buffered K-slabs (`stages=2`)."""
  assert slab % 4 == 0

  @kernel(cores=cores)
  def gemv(x: Row[bf16, "k_blk", 4], W: Tile[bfp8 | bfp4 | bf16, "nb", "K", 4]):
    nb, K = W.tiles[0], W.tiles[1]
    assert K == x.tiles[0] * 4 and K % slab == 0, f"K={K} incompatible with x={x.tiles} or slab={slab}"
    out = dram.alloc((nb, 4), f32, face=1)
    x_l1 = noc.read(x, multicast=all_cores())
    for j in shard(nb):
      def slab_step(s, acc):
        k0 = s * slab
        ws = noc.read(W[j, k0 : k0 + slab], stages=2)
        return fold(
          slab,
          acc,
          lambda k, a: fpu.mvmul(a, unpack.b(x_l1[(k0 + k) // 4, (k0 + k) % 4]), unpack.a(ws[k]), fidelity=fidelity),
        )

      out[j] = pack(fold(K // slab, dst.zeros((4,), face=1), slab_step))
    return out

  return gemv


@functools.cache
def make_gemv_res(cores: int = D_BLK, slab: int = 16, fidelity: int | None = 2, tp: int = 1):
  """Roofline DRAM GEMV + optional TP=2 `noc.exchange` AllReduce + in-place `dram.update(res)` add."""
  assert tp in (1, 2) and slab % 4 == 0

  @kernel(cores=cores)
  def gemv_res(x: Row[bf16, "k_blk", 4], W: Tile[bfp8 | bfp4 | bf16, "nb", "K", 4], res: Row[f32, "nb", 4]):
    nb, K = W.tiles[0], W.tiles[1]
    assert K == x.tiles[0] * 4 and K % slab == 0 and nb == cores
    out = dram.update(res)
    c = core.id
    x_l1 = noc.read(x, multicast=all_cores())

    def slab_step(s, acc):
      k0 = s * slab
      ws = noc.read(W[c, k0 : k0 + slab], stages=2)
      return fold(
        slab,
        acc,
        lambda k, a: fpu.mvmul(a, unpack.b(x_l1[(k0 + k) // 4, (k0 + k) % 4]), unpack.a(ws[k]), fidelity=fidelity),
      )

    acc = fold(K // slab, dst.zeros((4,), face=1), slab_step)
    if tp == 2:
      local = pack(acc)
      peer = noc.exchange(local)
      out[c] = pack(unpack.dst(local) + unpack.dst(peer) + unpack.dst(noc.read(res[c])))
    else:
      out[c] = pack(acc + unpack.dst(noc.read(res[c])))
    return out

  return gemv_res


@functools.cache
def make_ba_proj(dt: int = DT, k_splits: int = 10, slab: int = 16):
  """K-split BF16 GEMV for GDN (b_in, a_in): `2 * k_splits` cores, hoisted X multicast + `noc.gather`."""
  assert dt % 4 == 0 and dt % k_splits == 0 and (dt // k_splits) % slab == 0 and slab % 4 == 0
  d_blk = dt // 4
  k_per = dt // k_splits
  b_per = k_per // 4

  @kernel(cores=2 * k_splits)
  def ba_proj(x: Row[bf16, d_blk, 4], W: Tile[bf16, 2, dt, 4]):
    out = dram.alloc((2, 4), f32, face=1)
    if k_splits == 10:
      b_idx, ks = core.x, core.y
      root_xy = (b_idx, 0)
      x_l1 = noc.read(x[ks * b_per : ks * b_per + b_per], multicast=rect(0, core.y, 2, 1, root=coord(0, core.y)))
    else:
      b_idx, ks = core.id // k_splits, core.id % k_splits
      root_xy = (0, b_idx * k_splits)
      x_l1 = noc.read(x[ks * b_per : ks * b_per + b_per])
    k0_core = ks * k_per

    def slab_step(s, acc):
      k0 = s * slab
      ws = noc.read(W[b_idx, k0_core + k0 : k0_core + k0 + slab], stages=2)
      return fold(slab, acc, lambda k, a: fpu.mvmul(a, unpack.b(x_l1[(k0 + k) // 4, (k0 + k) % 4]), unpack.a(ws[k])))

    part = pack(fold(k_per // slab, dst.zeros((4,), face=1), slab_step))
    g = noc.gather(part, root=root_xy, at=ks, count=k_splits)
    with on(ks == 0):
      tot = fold(k_splits, dst.zeros((4,), face=1), lambda i, a: a + unpack.dst(g[i]))
      out[b_idx] = pack(tot)
    return out

  return ba_proj


@functools.cache
def make_swiglu_gu(cores: int = 136, slab: int = 16):
  """Roofline fused BFP4 SwiGLU (`silu(x @ Wg) * (x @ Wu)`): hoisted X multicast + double-buffered slabs."""
  assert slab % 4 == 0

  @kernel(cores=cores)
  def swiglu_gu(x: Row[bf16, "k_blk", 4], W_gu: Tile[bfp4, "nb", 2, "K", 4]):
    nb, K = W_gu.tiles[0], W_gu.tiles[2]
    assert K == x.tiles[0] * 4 and K % slab == 0
    out = dram.alloc((nb, 4), bf16, face=1)
    x_l1 = noc.read(x, multicast=all_cores())
    for j in shard(nb):
      def slab_step(s, g, u):
        k0 = s * slab
        wg = noc.read(W_gu[j, 0, k0 : k0 + slab], stages=2)
        wu = noc.read(W_gu[j, 1, k0 : k0 + slab], stages=2)

        def inner(k, ga, ua):
          kk = k0 + k
          b = unpack.b(x_l1[kk // 4, kk % 4])
          return (
            fpu.mvmul(ga, b, unpack.a(wg[k]), fidelity=1),
            fpu.mvmul(ua, b, unpack.a(wu[k]), fidelity=1),
          )

        return fold(slab, (g, u), inner)

      g, u = fold(K // slab, (dst.zeros((4,), face=1), dst.zeros((4,), face=1)), slab_step)
      out[j] = pack(silu(g) * u, dtype=bf16)
    return out

  return swiglu_gu


# =============================================================================
# v4 Functional SSA Kernels: Full Attention (Partial RoPE, KV Update, GQA-6)
# =============================================================================

@functools.cache
def make_qk_centered_partial_rope(h_q: int = H_Q, h_kv: int = H_KV, hd_t: int = HD_T, rope_half_t: int = ROPE_HALF_T):
  """Per-head centered QK-RMSNorm + partial RoPE (`2 * rope_half_t * 16` rotated dims, rest pass-through)."""
  nqk = h_q + h_kv
  nqkvg = 2 * h_q + 2 * h_kv
  hd = hd_t * 16
  n_chunks = hd_t // 4
  qkvg_blk = nqkvg * n_chunks
  assert hd_t % 4 == 0 and rope_half_t in (1, 2)

  @kernel(cores=nqk)
  def qk_centered_partial_rope(
    qkvg: Row[f32, qkvg_blk, 4],
    q_norm: Row[f32, hd_t],
    k_norm: Row[f32, hd_t],
    cos_tab: Row[f32, "max_ctx", rope_half_t],
    sin_tab: Row[f32, "max_ctx", rope_half_t],
    pos: i32[0:"max_ctx"],
  ):
    out = dram.alloc((nqk, n_chunks, 4), bf16, face=1)
    h = core.id
    src_b0 = where(h < h_q, h, h_q + h) * n_chunks
    qn_l1 = noc.read(q_norm, multicast=all_cores())
    kn_l1 = noc.read(k_norm, multicast=all_cores())
    cs_l1 = noc.read(cos_tab[pos], multicast=all_cores())
    sn_l1 = noc.read(sin_tab[pos], multicast=all_cores())
    x_l1 = noc.read(qkvg[src_b0 : src_b0 + n_chunks])

    ss = fold(n_chunks, dst.zeros((), face=1), lambda b, a: a + sfpu.sum(unpack.dst(x_l1[b]) * unpack.dst(x_l1[b])))
    inv_l1 = pack(rsqrt(ss * (1.0 / hd) + EPS))

    def apply_rope(normed):
      cs, sn = unpack.dst(cs_l1), unpack.dst(sn_l1)
      if rope_half_t == 2:
        n0, n1 = normed[0:2], normed[2:4]
        r0, r1 = n0 * cs - n1 * sn, n1 * cs + n0 * sn
        return dst.stack((r0[0], r0[1], r1[0], r1[1]))
      n0, n1 = normed[0], normed[1]
      r0, r1 = n0 * cs - n1 * sn, n1 * cs + n0 * sn
      return dst.stack((r0, r1, normed[2], normed[3]))

    for b in loop(n_chunks):
      d0 = b * 4
      wb = cond(h < h_q, lambda: unpack.dst(qn_l1[d0 : d0 + 4]) + 1.0, lambda: unpack.dst(kn_l1[d0 : d0 + 4]) + 1.0)
      normed = unpack.dst(x_l1[b]) * unpack.dst(inv_l1) * wb
      res = apply_rope(normed) if n_chunks == 1 else cond(b == 0, lambda: apply_rope(normed), lambda: normed)
      out[h, b] = pack(res, dtype=bf16)
    return out

  return qk_centered_partial_rope


@functools.cache
def make_kv_cache_append(h_q: int = H_Q, h_kv: int = H_KV, hd_t: int = HD_T):
  """O(1) sparse in-place KV cache row append via `dram.update` at `(pos // 16, pos % 16)`."""
  nqk = h_q + h_kv
  n_chunks = hd_t // 4
  qkvg_blk = (2 * h_q + 2 * h_kv) * n_chunks
  assert hd_t % 4 == 0

  @kernel(cores=h_kv)
  def kv_cache_append(
    k_cache: Tile[bf16, "max_blk", h_kv, n_chunks, 4],
    v_cache: Tile[bf16, "max_blk", h_kv, n_chunks, 4],
    qk_rot: Row[bf16, nqk, n_chunks, 4],
    qkvg: Row[f32, qkvg_blk, 4],
    row_mask_tab: Tile[f32, 16],
    pos: i32[0:MAX_MODEL_CTX],
  ):
    k_out = dram.update(k_cache)
    v_out = dram.update(v_cache)
    kv = core.id
    blk = (pos // 16).clamp(0, k_cache.tiles[0] - 1)
    m_l1 = noc.read(row_mask_tab[pos % 16], multicast=all_cores())
    k_new_l1 = noc.read(qk_rot[h_q + kv])
    v_b0 = (2 * h_q + h_kv + kv) * n_chunks
    v_new_l1 = noc.read(qkvg[v_b0 : v_b0 + n_chunks])
    for dc in loop(n_chunks):
      m = unpack.dst(m_l1)
      kn = unpack.dst(k_new_l1[dc]).bcast(rows)
      k_old = unpack.dst(noc.read(k_cache[blk, kv, dc]))
      k_out[blk, kv, dc] = pack(k_old * (1.0 - m) + kn * m, dtype=bf16)

      vn = unpack.dst(v_new_l1[dc]).bcast(rows)
      v_old = unpack.dst(noc.read(v_cache[blk, kv, dc]))
      v_out[blk, kv, dc] = pack(v_old * (1.0 - m) + vn * m, dtype=bf16)
    return k_out, v_out

  return kv_cache_append


@functools.cache
def make_gqa_gated_attend(h_q: int = H_Q, h_kv: int = H_KV, hd_t: int = HD_T, *, dynamic_blocks: bool = True):
  """GQA online-softmax decode attention + fused sigmoid output gate (`h_q * (hd_t // 4)` cores)."""
  gqa = h_q // h_kv
  n_chunks = hd_t // 4
  nqk = h_q + h_kv
  qkvg_blk = (2 * h_q + 2 * h_kv) * n_chunks
  hd = hd_t * 16
  assert hd_t % 4 == 0 and h_q % h_kv == 0

  @kernel(cores=h_q * n_chunks)
  def gqa_gated_attend(
    qk_rot: Row[bf16, nqk, n_chunks, 4],
    qkvg: Row[f32, qkvg_blk, 4],
    k_cache: Tile[bf16, "max_blk", h_kv, n_chunks, 4],
    v_cache: Tile[bf16, "max_blk", h_kv, n_chunks, 4],
    mask_tab: Row[f32, 17],
    pos: i32[0:MAX_MODEL_CTX],
  ):
    max_blk = k_cache.tiles[0]
    out = dram.alloc((h_q * n_chunks, 4), bf16, face=1)
    qh = core.id // n_chunks
    dc = core.id % n_chunks
    kv = qh // gqa
    qb = noc.read(qk_rot[qh])
    mask_l1 = noc.read(mask_tab, multicast=all_cores())

    def step(blk, m, l, o):
      kb = noc.read(k_cache[blk, kv], stages=2)
      dot = fold(
        hd_t,
        dst.zeros((), face=1),
        lambda d, a: fpu.mvmul(a, unpack.b(qb[d // 4, d % 4]), unpack.a(kb[d // 4, d % 4], T=True), fidelity=2),
      )
      rem = (pos + 1 - blk * 16).clamp(0, 16)
      s = dot * (hd ** -0.5) + unpack.dst(mask_l1[rem])
      peak = sfpu.maximum(m, sfpu.max(s, over=cols))
      alpha, prob = exp(m - peak), exp(s - peak)
      l_next = l * alpha + sfpu.sum(prob, over=cols)
      pb = unpack.b(pack(prob, dtype=bf16))
      vb = noc.read(v_cache[blk, kv, dc], stages=2)
      o_next = fpu.mvmul(o * alpha, pb, unpack.a(vb), fidelity=2)
      return peak, l_next, o_next

    n_blk = (pos // 16 + 1).clamp(1, max_blk) if dynamic_blocks else max_blk
    _, l, o = fold(n_blk, (dst.zeros((), face=1) + (-1e30), dst.zeros((), face=1), dst.zeros((4,), face=1)), step)
    g_l1 = noc.read(qkvg[(h_q + qh) * n_chunks + dc])
    out[core.id] = pack((o / l) * sigmoid(unpack.dst(g_l1)), dtype=bf16)
    return out

  return gqa_gated_attend


# =============================================================================
# v4 Functional SSA Kernels: Gated DeltaNet (Conv4, State Recurrence, Gated RMS)
# =============================================================================

@functools.cache
def make_gdn_conv4_decode(cores: int = 80):
  """Causal 4-tap depthwise conv1d + SiLU with in-place `dram.update(conv_state)`."""
  @kernel(cores=cores)
  def gdn_conv4_decode(
    qkvz: Row[f32, "qkvz_blk", 4],
    conv_state: Row[f32, 3, "conv_blk", 4],
    conv_w: Row[f32, "conv_blk", 4, 4],
  ):
    conv_blk = conv_state.tiles[1]
    y_out = dram.alloc((conv_blk, 4), f32, face=1)
    st_out = dram.update(conv_state)
    for blk in shard(conv_blk):
      s0 = noc.read(conv_state[0, blk])
      s1 = noc.read(conv_state[1, blk])
      s2 = noc.read(conv_state[2, blk])
      c = noc.read(qkvz[blk])
      w = noc.read(conv_w[blk])
      y = (
        unpack.dst(s0) * unpack.dst(w[0])
        + unpack.dst(s1) * unpack.dst(w[1])
        + unpack.dst(s2) * unpack.dst(w[2])
        + unpack.dst(c) * unpack.dst(w[3])
      )
      y_out[blk] = pack(silu(y))
      # Pass through Dst so MATH consumes s0 before NCRISC overwrites conv_state[0, blk]
      st_out[0, blk] = pack(unpack.dst(s1))
      st_out[1, blk] = pack(unpack.dst(s2))
      st_out[2, blk] = pack(unpack.dst(c))
    return y_out, st_out

  return gdn_conv4_decode


@functools.cache
def make_gdn_state_decode(kh: int = KH, vh: int = VH, kd_t: int = KD_T, vd_t: int = VD_T):
  """GDN recurrent step with single-pass double-buffered DRAM state read + in-place `dram.update(S)`."""
  assert kd_t % 4 == 0 and vd_t % 4 == 0
  rep = vh // kh
  kd = kd_t * 16
  kd_blk, vd_blk = kd_t // 4, vd_t // 4
  k_off_blk = kh * kd_blk
  v_off_blk = 2 * k_off_blk
  conv_blk = v_off_blk + vh * vd_blk

  @kernel(cores=vh)
  def gdn_state_decode(
    S: Tile[f32, vh, vd_t, kd_t],
    qkv: Row[f32, conv_blk, 4],
    ba: Row[f32, 2, 4],
    A_neg: Row[f32, 4],
    dt_bias: Row[f32, 4],
    lane_mask_tab: Row[f32, 16],
  ):
    S_out = dram.update(S)
    o_out = dram.alloc((vh, vd_t), f32, face=1)
    h = core.id
    kh_i = h // rep
    h_blk, h_mod = h // 16, h % 16

    ba_l1 = noc.read(ba, multicast=all_cores())
    aneg_l1 = noc.read(A_neg, multicast=all_cores())
    dt_l1 = noc.read(dt_bias, multicast=all_cores())
    lm_l1 = noc.read(lane_mask_tab, multicast=all_cores())

    qb0 = kh_i * kd_blk
    kb0 = k_off_blk + qb0
    q_l1 = noc.read(qkv[qb0 : qb0 + kd_blk])
    k_l1 = noc.read(qkv[kb0 : kb0 + kd_blk])
    q_ss = fold(kd_blk, dst.zeros((), face=1), lambda b, a: a + sfpu.sum(unpack.dst(q_l1[b]) * unpack.dst(q_l1[b])))
    k_ss = fold(kd_blk, dst.zeros((), face=1), lambda b, a: a + sfpu.sum(unpack.dst(k_l1[b]) * unpack.dst(k_l1[b])))
    q_inv_l1 = pack(rsqrt(q_ss + EPS) * (kd ** -0.5))
    k_inv_l1 = pack(rsqrt(k_ss + EPS))

    lm = unpack.dst(lm_l1[h_mod])
    b_v = sfpu.sum(unpack.dst(ba_l1[0, h_blk]) * lm)
    a_v = sfpu.sum(unpack.dst(ba_l1[1, h_blk]) * lm)
    aneg_v = sfpu.sum(unpack.dst(aneg_l1[h_blk]) * lm)
    dt_v = sfpu.sum(unpack.dst(dt_l1[h_blk]) * lm)
    decay_l1 = pack(exp(aneg_v * softplus(a_v + dt_v)).bcast(rows))
    beta_l1 = pack(sigmoid(b_v).bcast(rows))

    vb0 = v_off_blk + h * vd_blk
    v_l1 = noc.read(qkv[vb0 : vb0 + vd_blk])

    for vi in loop(vd_t):
      # Read state row ONCE from DRAM with double-buffering (zero RAW hazard with S_out!)
      st_l1 = noc.read(S[h, vi], stages=2)

      def vp_step(ki, acc):
        st = unpack.dst(st_l1[ki]) * unpack.dst(decay_l1)
        kn = (unpack.dst(k_l1[ki // 4, ki % 4]) * unpack.dst(k_inv_l1)).bcast(rows)
        return acc + sfpu.row_sum(st * kn)

      vp = fold(kd_t, dst.zeros(()), vp_step)
      v_bcast = pack(unpack.dst(v_l1[vi // 4, vi % 4]).bcast(rows))
      delta_l1 = pack(unpack.dst(beta_l1) * (unpack.dst(v_bcast, T=True) - vp))

      for ki in loop(kd_t):
        st = unpack.dst(st_l1[ki]) * unpack.dst(decay_l1)
        kn = (unpack.dst(k_l1[ki // 4, ki % 4]) * unpack.dst(k_inv_l1)).bcast(rows)
        S_out[h, vi, ki] = pack(st + unpack.dst(delta_l1) * kn)

      def o_step(ki, acc):
        st = unpack.dst(st_l1[ki]) * unpack.dst(decay_l1)
        kn = (unpack.dst(k_l1[ki // 4, ki % 4]) * unpack.dst(k_inv_l1)).bcast(rows)
        qn = (unpack.dst(q_l1[ki // 4, ki % 4]) * unpack.dst(q_inv_l1)).bcast(rows)
        return acc + sfpu.row_sum((st + unpack.dst(delta_l1) * kn) * qn)

      o_col = pack(fold(kd_t, dst.zeros(()), o_step))
      o_out[h, vi] = pack(sfpu.sum(unpack.dst(o_col, T=True), over=rows) * (1.0 / 16.0))
    return S_out, o_out

  return gdn_state_decode


@functools.cache
def make_gdn_gated_rms(vh: int = VH, vd_t: int = VD_T, z_off_blk: int = CONV_BLK):
  """GDN per-head RMSNorm * SiLU(z) -> BF16 `(vh * vd_blk, 4)`."""
  assert vd_t % 4 == 0
  vd = vd_t * 16
  vd_blk = vd_t // 4
  qkvz_blk = z_off_blk + vh * vd_blk

  @kernel(cores=vh)
  def gdn_gated_rms(o_raw: Row[f32, vh, vd_t], qkvz: Row[f32, qkvz_blk, 4], gdn_norm: Row[f32, vd_t]):
    out = dram.alloc((vh * vd_blk, 4), bf16, face=1)
    h = core.id
    nw_l1 = noc.read(gdn_norm, multicast=all_cores())
    o_l1 = noc.read(o_raw[h])
    zb0 = z_off_blk + h * vd_blk
    z_l1 = noc.read(qkvz[zb0 : zb0 + vd_blk])
    ss = fold(vd_t, dst.zeros((), face=1), lambda vi, a: a + sfpu.sum(unpack.dst(o_l1[vi]) * unpack.dst(o_l1[vi])))
    inv_l1 = pack(rsqrt(ss * (1.0 / vd) + EPS))
    for blk in loop(vd_blk):
      v0 = blk * 4
      ov = unpack.dst(o_l1[v0 : v0 + 4]) * unpack.dst(inv_l1) * unpack.dst(nw_l1[v0 : v0 + 4])
      out[h * vd_blk + blk] = pack(ov * silu(unpack.dst(z_l1[blk])), dtype=bf16)
    return out

  return gdn_gated_rms


@kernel(cores=CORES)
def zero_tiles(buf: Tile[f32 | bf16, "N"]):
  """Zero any dense 16x16 tiled f32/bf16 DRAM buffer in place on-device at full DRAM bandwidth."""
  out = dram.update(buf)
  z = pack(dst.zeros(()), dtype=buf.dtype)
  for i in shard(buf.tiles[0]):
    out[i] = z
  return out


# =============================================================================
# Model Container (TP=1 and TP=2, Zero-Reallocation v4 CommandGraph)
# =============================================================================

class Qwen38:
  def __init__(
    self,
    *,
    tp: int = 1,
    max_ctx: int = 4096,
    weights_name: str = DEFAULT_WEIGHTS,
    layers: list[int] | None = None,
    head: bool = True,
  ):
    assert tp in (1, 2), "tp must be 1 or 2"
    assert max_ctx % 16 == 0 and 16 <= max_ctx <= MAX_MODEL_CTX
    self.tp = tp
    self.max_ctx = max_ctx
    self.max_blk = max_ctx // 16
    self.h_q, self.h_kv = H_Q // tp, H_KV // tp
    self.kh, self.vh = KH // tp, VH // tp
    self.conv_t = (2 * self.kh * KD + self.vh * VD) // 16
    self.conv_blk = self.conv_t // 4
    self.z_t = (self.vh * VD) // 16
    self.z_blk = self.z_t // 4
    self.qkvz_blk = self.conv_blk + self.z_blk
    self.qkvg_heads = 2 * self.h_q + 2 * self.h_kv
    self.qkvg_blk = self.qkvg_heads * (HD_T // 4)
    self.inter_blk = (INTER // tp) // 64
    self.inter_t = (INTER // tp) // 16
    self.layer_ids = list(range(N_LAYERS) if layers is None else layers)

    self.weights_dir = WEIGHTS_ROOT / weights_name
    self.safetensors_path = self.weights_dir / "model.safetensors"
    with open(self.safetensors_path, "rb") as f:
      hdr_len = struct.unpack("<Q", f.read(8))[0]
      hdr = json.loads(f.read(hdr_len))
    self.bfp_formats: dict[str, str] = json.loads(hdr["__metadata__"]["blackhole.formats"])

    t0 = time.perf_counter()
    if tp == 2:
      self.cluster = get_cluster()
      self.devices = list(self.cluster.cards[:2])
    else:
      self.cluster = None
      self.devices = [get_card(0)]

    self.ranks = [self._init_rank(r, head=head) for r in range(tp)]
    print(
      f"Loaded Qwen3.8-27B ({weights_name}, tp={tp}, max_ctx={max_ctx}, "
      f"{len(self.layer_ids)} layers) in {time.perf_counter() - t0:.2f}s",
      flush=True,
    )

  def _down_dtype(self, i: int):
    fmt = self.bfp_formats[f"model.language_model.layers.{i}.mlp.down_proj.weight"]
    return bfp8 if fmt == "bfp8_b" else bfp4

  def _init_rank(self, rank: int, *, head: bool) -> SimpleNamespace:
    from safetensors import safe_open

    dev = self.devices[rank]
    tp = self.tp
    cos_np, sin_np = rope_tables(self.max_ctx)
    cos_t = _upload(cos_np, shape=(self.max_ctx, ROPE_HALF_T), face=1, device=dev)
    sin_t = _upload(sin_np, shape=(self.max_ctx, ROPE_HALF_T), face=1, device=dev)
    mask_t = _upload(causal_mask_table(), shape=(17,), face=1, device=dev)
    row_mask_t = _upload(row_select_table(), shape=(16,), face=16, device=dev)
    lane_mask_t = _upload(lane_select_table(), shape=(16,), face=1, device=dev)

    f_pt = safe_open(str(self.safetensors_path), framework="pt")
    f_np = safe_open(str(self.safetensors_path), framework="numpy")
    final_norm = _upload(
      f_pt.get_tensor("model.language_model.norm.weight").float(),
      shape=(D_BLK, 4),
      face=1,
      device=dev,
    )
    if head:
      emb_full = f_pt.get_tensor("model.language_model.embed_tokens.weight")
      embed_lo = _upload(emb_full[:HALF_VOCAB], dtype=bf16, shape=(HALF_VOCAB, D_BLK, 4), face=1, device=dev)
      embed_hi = _upload(emb_full[HALF_VOCAB:], dtype=bf16, shape=(HALF_VOCAB, D_BLK, 4), face=1, device=dev)
      lm_full = f_pt.get_tensor("lm_head.weight")
      if tp == 2:
        lm_slice = lm_full[rank * HALF_VOCAB : (rank + 1) * HALF_VOCAB]
        lm_head = (_upload(faces_bf16(lm_slice, 4), dtype=bf16, shape=(HALF_VOCAB_BLK, DT, 4), face=16, device=dev),)
      else:
        lm_head = (
          _upload(faces_bf16(lm_full[:HALF_VOCAB], 4), dtype=bf16, shape=(HALF_VOCAB_BLK, DT, 4), face=16, device=dev),
          _upload(faces_bf16(lm_full[HALF_VOCAB:], 4), dtype=bf16, shape=(HALF_VOCAB_BLK, DT, 4), face=16, device=dev),
        )
    else:
      embed_lo = embed_hi = lm_head = None

    layers = {i: self._load_layer(i, rank, f_pt, f_np, dev) for i in self.layer_ids}
    h = Buffer.zeros((D_BLK, 4), f32, device=dev, face=1)

    caches = {}
    for i in self.layer_ids:
      if is_full_attn(i):
        caches[i] = SimpleNamespace(
          k=Buffer.zeros((self.max_blk, self.h_kv, HD_T // 4, 4), bf16, device=dev),
          v=Buffer.zeros((self.max_blk, self.h_kv, HD_T // 4, 4), bf16, device=dev),
        )
      else:
        caches[i] = SimpleNamespace(
          conv=Buffer.zeros((3, self.conv_blk, 4), f32, device=dev, face=1),
          S=Buffer.zeros((self.vh, VD_T, KD_T), f32, device=dev),
        )

    return SimpleNamespace(
      rank=rank,
      dev=dev,
      cos=cos_t,
      sin=sin_t,
      mask_tab=mask_t,
      row_mask_tab=row_mask_t,
      lane_mask_tab=lane_mask_t,
      embed_lo=embed_lo,
      embed_hi=embed_hi,
      norm=final_norm,
      lm_head=lm_head,
      layers=layers,
      h=h,
      caches=caches,
    )

  def _load_layer(self, i: int, rank: int, f_pt, f_np, dev) -> SimpleNamespace:
    tp = self.tp
    pre = f"model.language_model.layers.{i}."
    get_pt = lambda name: f_pt.get_tensor(pre + name)
    get_np = lambda name: f_np.get_tensor(pre + name)

    wg_raw = get_np("mlp.gate_proj.weight")
    wu_raw = get_np("mlp.up_proj.weight")
    n32_mlp = wg_raw.shape[1] // tp
    wg = repack_kn32_to_n64_k16(wg_raw[:, rank * n32_mlp : (rank + 1) * n32_mlp])
    wu = repack_kn32_to_n64_k16(wu_raw[:, rank * n32_mlp : (rank + 1) * n32_mlp])
    w_gu = np.ascontiguousarray(np.stack([wg, wu], axis=1))

    wd_raw = get_np("mlp.down_proj.weight")
    k32_mlp = wd_raw.shape[0] // tp
    wd = repack_kn32_to_n64_k16(wd_raw[rank * k32_mlp : (rank + 1) * k32_mlp, :])
    down_dt = self._down_dtype(i)

    base = dict(
      full=is_full_attn(i),
      down_fid=2 if down_dt is bfp8 else 1,
      in_norm=_upload(get_pt("input_layernorm.weight").float(), shape=(D_BLK, 4), face=1, device=dev),
      post_norm=_upload(get_pt("post_attention_layernorm.weight").float(), shape=(D_BLK, 4), face=1, device=dev),
      w_gu=_upload(w_gu, dtype=bfp4, shape=(self.inter_blk, 2, DT, 4), face=16, device=dev),
      w_down=_upload(wd, dtype=down_dt, shape=(D_BLK, self.inter_t, 4), face=16, device=dev),
    )

    if is_full_attn(i):
      q_raw = get_np("self_attn.q_proj.weight")
      k_raw = get_np("self_attn.k_proj.weight")
      v_raw = get_np("self_attn.v_proj.weight")
      o_raw = get_np("self_attn.o_proj.weight")
      q_heads = q_raw.reshape(160, H_Q, 2, 8, 1088)[:, rank * self.h_q : (rank + 1) * self.h_q]
      q_only = q_heads[:, :, 0].reshape(160, self.h_q * 8, 1088)
      g_only = q_heads[:, :, 1].reshape(160, self.h_q * 8, 1088)
      kv_n32 = self.h_kv * 8
      k_sl = k_raw[:, rank * kv_n32 : (rank + 1) * kv_n32]
      v_sl = v_raw[:, rank * kv_n32 : (rank + 1) * kv_n32]
      w_qkvg = np.ascontiguousarray(np.concatenate([
        repack_kn32_to_n64_k16(q_only),
        repack_kn32_to_n64_k16(g_only),
        repack_kn32_to_n64_k16(k_sl),
        repack_kn32_to_n64_k16(v_sl),
      ], axis=0))
      o_k32 = o_raw.shape[0] // tp
      w_o = repack_kn32_to_n64_k16(o_raw[rank * o_k32 : (rank + 1) * o_k32, :])
      base |= dict(
        w_qkvg=_upload(w_qkvg, dtype=bfp8, shape=(self.qkvg_blk, DT, 4), face=16, device=dev),
        w_o=_upload(w_o, dtype=bfp8, shape=(D_BLK, self.h_q * HD_T, 4), face=16, device=dev),
        q_norm=_upload(get_pt("self_attn.q_norm.weight").float(), shape=(HD_T,), face=1, device=dev),
        k_norm=_upload(get_pt("self_attn.k_norm.weight").float(), shape=(HD_T,), face=1, device=dev),
      )
    else:
      qkv_raw = get_np("linear_attn.in_proj_qkv.weight")
      z_raw = get_np("linear_attn.in_proj_z.weight")
      out_raw = get_np("linear_attn.out_proj.weight")
      qk_n32 = self.kh * (KD // 32)
      v_n32 = self.vh * (VD // 32)
      q_sl = qkv_raw[:, rank * qk_n32 : (rank + 1) * qk_n32]
      k_sl = qkv_raw[:, 64 + rank * qk_n32 : 64 + (rank + 1) * qk_n32]
      v_sl = qkv_raw[:, 128 + rank * v_n32 : 128 + (rank + 1) * v_n32]
      z_sl = z_raw[:, rank * v_n32 : (rank + 1) * v_n32]
      w_qkvz = np.ascontiguousarray(np.concatenate([
        repack_kn32_to_n64_k16(q_sl),
        repack_kn32_to_n64_k16(k_sl),
        repack_kn32_to_n64_k16(v_sl),
        repack_kn32_to_n64_k16(z_sl),
      ], axis=0))
      out_k32 = out_raw.shape[0] // tp
      w_out = repack_kn32_to_n64_k16(out_raw[rank * out_k32 : (rank + 1) * out_k32, :])

      b_pt = get_pt("linear_attn.in_proj_b.weight")[rank * self.vh : (rank + 1) * self.vh]
      a_pt = get_pt("linear_attn.in_proj_a.weight")[rank * self.vh : (rank + 1) * self.vh]
      w_ba = np.ascontiguousarray(np.concatenate([faces_bf16(b_pt, 4), faces_bf16(a_pt, 4)], axis=0))

      cw = get_pt("linear_attn.conv1d.weight").float().squeeze(1).numpy()
      qk_ch, v_ch = self.kh * KD, self.vh * VD
      cw_r = np.concatenate([
        cw[rank * qk_ch : (rank + 1) * qk_ch],
        cw[2048 + rank * qk_ch : 2048 + (rank + 1) * qk_ch],
        cw[4096 + rank * v_ch : 4096 + (rank + 1) * v_ch],
      ], axis=0)
      cw_t = np.ascontiguousarray(cw_r.reshape(self.conv_blk, 4, 16, 4).transpose(0, 3, 1, 2).reshape(self.conv_blk, 4, 4, 1, 16))

      a_log = get_pt("linear_attn.A_log").float().numpy()[rank * self.vh : (rank + 1) * self.vh]
      dt_b = get_pt("linear_attn.dt_bias").float().numpy()[rank * self.vh : (rank + 1) * self.vh]
      a_neg = np.pad(-np.exp(a_log), (0, 64 - self.vh)).reshape(4, 1, 16)
      dt_pad = np.pad(dt_b, (0, 64 - self.vh)).reshape(4, 1, 16)
      gnorm = get_pt("linear_attn.norm.weight").float().numpy().reshape(VD_T, 1, 16)

      base |= dict(
        w_qkvz=_upload(w_qkvz, dtype=bfp8, shape=(self.qkvz_blk, DT, 4), face=16, device=dev),
        w_ba=_upload(w_ba, dtype=bf16, shape=(2, DT, 4), face=16, device=dev),
        w_out=_upload(w_out, dtype=bfp8, shape=(D_BLK, self.z_t, 4), face=16, device=dev),
        conv_w=_upload(cw_t, shape=(self.conv_blk, 4, 4), face=1, device=dev),
        A_neg=_upload(a_neg, shape=(4,), face=1, device=dev),
        dt_bias=_upload(dt_pad, shape=(4,), face=1, device=dev),
        gdn_norm=_upload(gnorm, shape=(VD_T,), face=1, device=dev),
      )
    return SimpleNamespace(**base)

  def reset_caches(self):
    g = CommandGraph(self.cluster)
    for r in self.ranks:
      for i, c in r.caches.items():
        if is_full_attn(i):
          zero_tiles.enqueue(g, c.k.view(-1))
          zero_tiles.enqueue(g, c.v.view(-1))
        else:
          c.conv.zero_()
          zero_tiles.enqueue(g, c.S.view(-1))
    g.compile().run(wait=True)

  def enqueue_layer(self, g: CommandGraph, i: int, pos: int | Param, scratch: list[Buffer]):
    """Append one decode layer across all TP ranks into `CommandGraph` `g` (zero-copy state updates)."""
    k_rms = make_centered_rmsnorm(D_BLK, 20)
    k_qkvg = make_gemv(112, slab=16, fidelity=2)
    k_qkvz = make_gemv(128, slab=16, fidelity=2)
    k_ba = make_ba_proj(DT, k_splits=10, slab=16)
    k_out_res = make_gemv_res(D_BLK, slab=16, fidelity=2, tp=self.tp)
    k_gu = make_swiglu_gu(136, slab=16)
    k_qk_rope = make_qk_centered_partial_rope(self.h_q, self.h_kv, HD_T, ROPE_HALF_T)
    k_kv_upd = make_kv_cache_append(self.h_q, self.h_kv, HD_T)
    k_attend = make_gqa_gated_attend(self.h_q, self.h_kv, HD_T, dynamic_blocks=True)
    k_conv = make_gdn_conv4_decode(80)
    k_gdn = make_gdn_state_decode(self.kh, self.vh, KD_T, VD_T)
    k_gdn_rms = make_gdn_gated_rms(self.vh, VD_T, self.conv_blk)

    for r in self.ranks:
      l, c = r.layers[i], r.caches[i]
      xn = k_rms.enqueue(g, r.h, l.in_norm)
      scratch.append(xn)
      if l.full:
        qkvg = k_qkvg.enqueue(g, xn, l.w_qkvg)
        qk_rot = k_qk_rope.enqueue(g, qkvg, l.q_norm, l.k_norm, r.cos, r.sin, pos)
        k_kv_upd.enqueue(g, c.k, c.v, qk_rot, qkvg, r.row_mask_tab, pos)
        attn_out = k_attend.enqueue(g, qk_rot, qkvg, c.k, c.v, r.mask_tab, pos)
        k_out_res.enqueue(g, attn_out, l.w_o, r.h)
        scratch.extend((qkvg, qk_rot, attn_out))
      else:
        qkvz = k_qkvz.enqueue(g, xn, l.w_qkvz)
        ba = k_ba.enqueue(g, xn, l.w_ba)
        qkv_conv, _ = k_conv.enqueue(g, qkvz, c.conv, l.conv_w)
        _, o_raw = k_gdn.enqueue(g, c.S, qkv_conv, ba, l.A_neg, l.dt_bias, r.lane_mask_tab)
        gdn_out = k_gdn_rms.enqueue(g, o_raw, qkvz, l.gdn_norm)
        k_out_res.enqueue(g, gdn_out, l.w_out, r.h)
        scratch.extend((qkvz, ba, qkv_conv, o_raw, gdn_out))

      xn2 = k_rms.enqueue(g, r.h, l.post_norm)
      act = k_gu.enqueue(g, xn2, l.w_gu)
      k_down = make_gemv_res(D_BLK, slab=16, fidelity=l.down_fid, tp=self.tp)
      k_down.enqueue(g, act, l.w_down, r.h)
      scratch.extend((xn2, act))

  def build_decode_body(self, g: CommandGraph, tok: Param, pos: Param) -> list[Buffer]:
    scratch: list[Buffer] = []
    k_emb = make_embed_token(HALF_VOCAB, D_BLK, 20)
    for r in self.ranks:
      k_emb.enqueue(g, r.embed_lo, r.embed_hi, r.h, tok)
    for i in self.layer_ids:
      self.enqueue_layer(g, i, pos, scratch)
    return scratch

  def build_head(self, g: CommandGraph) -> tuple[list[Buffer], list[Buffer]]:
    k_rms = make_centered_rmsnorm(D_BLK, 20)
    k_lm = make_gemv(97, slab=16, fidelity=None)
    scratch: list[Buffer] = []
    logit_bufs: list[Buffer] = []
    for r in self.ranks:
      xn = k_rms.enqueue(g, r.h, r.norm)
      scratch.append(xn)
      for w_part in r.lm_head:
        lg = k_lm.enqueue(g, xn, w_part)
        logit_bufs.append(lg)
    return logit_bufs, scratch

  def _read_logits(self, logit_bufs: list[Buffer]) -> np.ndarray:
    parts = [b.numpy(raw=True).reshape(-1) for b in logit_bufs]
    return np.concatenate(parts, axis=0)

  def generate(
    self,
    prompt_ids: list[int],
    max_new_tokens: int,
    *,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    seed: int | None = None,
  ) -> tuple[list[int], dict]:
    """Run prompt prefill + autoregressive decode using compiled zero-reallocation v4 CommandGraphs."""
    assert len(prompt_ids) > 0 and len(prompt_ids) + max_new_tokens <= self.max_ctx
    self.reset_caches()
    rng = np.random.default_rng(seed)

    tok_p = Param("tok", "i", bounds=(0, VOCAB - 1))
    pos_p = Param("pos", "i", bounds=(0, self.max_ctx - 1))

    # Separate body graph (for prompt tokens 0..P-2) and body+head graph (for last prompt token & decode steps)
    body_g = CommandGraph(self.cluster)
    body_scratch = self.build_decode_body(body_g, tok_p, pos_p)
    body_run = body_g.compile()

    head_g = CommandGraph(self.cluster)
    logit_bufs, head_scratch = self.build_head(head_g)
    head_run = head_g.compile()

    try:
      t_pre0 = time.perf_counter()
      for p, tid in enumerate(prompt_ids):
        body_run.run({"tok": int(tid), "pos": p}, wait=True)
      if max_new_tokens <= 0:
        t_pre = time.perf_counter() - t_pre0
        return [], dict(prefill_tokens=len(prompt_ids), prefill_s=t_pre, prefill_tok_s=len(prompt_ids) / max(t_pre, 1e-9), decode_ms=0.0)
      head_run.run(wait=True)
      t_pre = time.perf_counter() - t_pre0

      seen = list(prompt_ids)
      nxt = sample_token(
        self._read_logits(logit_bufs),
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        repetition_penalty=repetition_penalty,
        seen_tokens=seen,
        rng=rng,
      )
      generated = [nxt]
      seen.append(nxt)

      step_times: list[float] = []
      for step in range(max_new_tokens - 1):
        p = len(prompt_ids) + step
        t0 = time.perf_counter()
        body_run.run({"tok": int(nxt), "pos": p}, wait=True)
        head_run.run(wait=True)
        logits = self._read_logits(logit_bufs)
        nxt = sample_token(
          logits,
          temperature=temperature,
          top_k=top_k,
          top_p=top_p,
          min_p=min_p,
          repetition_penalty=repetition_penalty,
          seen_tokens=seen,
          rng=rng,
        )
        step_times.append(time.perf_counter() - t0)
        generated.append(nxt)
        seen.append(nxt)
    finally:
      for b in (*body_scratch, *head_scratch, *logit_bufs):
        b.free()

    stats = dict(
      prefill_tokens=len(prompt_ids),
      prefill_s=t_pre,
      prefill_tok_s=len(prompt_ids) / max(t_pre, 1e-9),
      decode_ms=float(np.median(step_times[1:] or step_times)) * 1e3 if step_times else 0.0,
    )
    return generated, stats


# =============================================================================
# PyTorch Reference Layer (for live --verify against silicon)
# =============================================================================

class RefLayer:
  """Exact PyTorch FP32 reference for one Qwen 3.8 27B layer using exact dequantized checkpoint weights."""

  def __init__(self, safetensors_path: Path, bfp_formats: dict[str, str], i: int):
    import torch
    from safetensors import safe_open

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
      self.conv_w = f_pt.get_tensor(pre + "linear_attn.conv1d.weight").float().squeeze(1)
      self.A_neg = -torch.exp(f_pt.get_tensor(pre + "linear_attn.A_log").float())
      self.dt_bias = f_pt.get_tensor(pre + "linear_attn.dt_bias").float()
      self.gdn_norm = f_pt.get_tensor(pre + "linear_attn.norm.weight").float()

  def forward(self, x, pos: int, state: dict, cos_np: np.ndarray, sin_np: np.ndarray):
    import torch

    def rms_bf16(v, w):
      vf = v.float()
      return (vf * torch.rsqrt(vf.pow(2).mean(-1, keepdim=True) + EPS) * w.float()).to(torch.bfloat16).float()

    def rope(v):
      c = torch.from_numpy(cos_np.reshape(-1, ROPE_DIM // 2)[pos]).view(1, ROPE_DIM // 2)
      s = torch.from_numpy(sin_np.reshape(-1, ROPE_DIM // 2)[pos]).view(1, ROPE_DIM // 2)
      x0, x1, xp = v[..., :32], v[..., 32:64], v[..., 64:]
      return torch.cat([x0 * c - x1 * s, x1 * c + x0 * s, xp], dim=-1)

    xn = rms_bf16(x, self.in_norm)
    if self.full:
      qg = (xn @ self.w_q).view(H_Q, 2, HD)
      q, gate = qg[:, 0], qg[:, 1]
      k = (xn @ self.w_k).view(H_KV, HD)
      v = (xn @ self.w_v).view(H_KV, HD).to(torch.bfloat16).float()
      q = rope(rms_bf16(q, self.q_norm)).to(torch.bfloat16).float()
      k = rope(rms_bf16(k, self.k_norm)).to(torch.bfloat16).float()
      if "k" not in state:
        state["k"] = torch.zeros(H_KV, pos + 64, HD)
        state["v"] = torch.zeros(H_KV, pos + 64, HD)
      state["k"][:, pos] = k
      state["v"][:, pos] = v
      kb = state["k"][:, : pos + 1].repeat_interleave(GQA, dim=0)
      vb = state["v"][:, : pos + 1].repeat_interleave(GQA, dim=0)
      scores = torch.einsum("hd,hld->hl", q * (HD ** -0.5), kb)
      probs = torch.softmax(scores, dim=-1)
      o = (torch.einsum("hl,hld->hd", probs, vb) * torch.sigmoid(gate)).reshape(1, -1).to(torch.bfloat16).float()
      x = x + o @ self.w_o
    else:
      qkv = xn @ self.w_qkv
      z = (xn @ self.w_z).view(VH, VD)
      b_in = (xn @ self.w_b).view(VH)
      a_in = (xn @ self.w_a).view(VH)
      if "conv" not in state:
        state["conv"] = torch.zeros(3, CONV_DIM)
        state["S"] = torch.zeros(VH, VD, KD)
      full_seq = torch.cat([state["conv"], qkv], dim=0)
      state["conv"] = full_seq[-3:].clone()
      conv_y = torch.nn.functional.silu(sum(full_seq[k : k + 1] * self.conv_w[:, k] for k in range(4)))[0]
      q_c = conv_y[: KH * KD].view(KH, KD).repeat_interleave(GDN_REP, dim=0)
      k_c = conv_y[KH * KD : 2 * KH * KD].view(KH, KD).repeat_interleave(GDN_REP, dim=0)
      v_c = conv_y[2 * KH * KD :].view(VH, VD)
      q_c = q_c * torch.rsqrt((q_c * q_c).sum(-1, keepdim=True) + EPS) * (KD ** -0.5)
      k_c = k_c * torch.rsqrt((k_c * k_c).sum(-1, keepdim=True) + EPS)
      beta = torch.sigmoid(b_in)
      dec = torch.exp(self.A_neg * torch.nn.functional.softplus(a_in + self.dt_bias))
      S = state["S"] * dec[:, None, None]
      v_pred = (S * k_c[:, None, :]).sum(-1)
      delta = beta[:, None] * (v_c - v_pred)
      S = S + delta[:, :, None] * k_c[:, None, :]
      state["S"] = S
      o = (S * q_c[:, None, :]).sum(-1)
      o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + EPS) * self.gdn_norm * torch.nn.functional.silu(z)
      x = x + o.reshape(1, -1).to(torch.bfloat16).float() @ self.w_out

    xn2 = rms_bf16(x, self.post_norm)
    act = (torch.nn.functional.silu(xn2 @ self.w_gate) * (xn2 @ self.w_up)).to(torch.bfloat16).float()
    return x + act @ self.w_down


def verify_layers(*, tp: int = 1, weights_name: str = DEFAULT_WEIGHTS):
  """Verify Layer 0 (GDN) and Layer 3 (Full Attn) on live Blackhole hardware against PyTorch FP32 reference."""
  import torch

  print(f"\n=== Verifying Qwen 3.8 27B v4 (tp={tp}, weights={weights_name}) ===", flush=True)
  max_ctx = 2048
  model = Qwen38(tp=tp, max_ctx=max_ctx, weights_name=weights_name, layers=[0, 3], head=False)
  cos_np, sin_np = rope_tables(max_ctx)
  refs = {i: RefLayer(model.safetensors_path, model.bfp_formats, i) for i in (0, 3)}
  rng = np.random.default_rng(1234)

  model.reset_caches()
  g = CommandGraph(model.cluster)
  pos_p = Param("pos", "i", bounds=(0, max_ctx - 1))
  scratch: list[Buffer] = []
  for i in (0, 3):
    model.enqueue_layer(g, i, pos_p, scratch)
  run = g.compile()

  ref_states = {0: {}, 3: {}}
  try:
    for step in range(4):
      x_in = rng.standard_normal((1, D)).astype(np.float32) * 0.5
      x_tiled = np.ascontiguousarray(x_in.reshape(D_BLK, 4, 1, 16))
      for r in model.ranks:
        r.dev.copy_host(True, r.h.mem.addr, x_tiled)
      run.run({"pos": step}, wait=True)
      got0 = model.ranks[0].h.numpy(raw=True).reshape(1, D)
      if tp == 2:
        got1 = model.ranks[1].h.numpy(raw=True).reshape(1, D)
        tp_diff = float(np.max(np.abs(got0 - got1)))
        assert tp_diff < 1e-5, f"TP rank mismatch: {tp_diff}"
      x_ref = torch.from_numpy(x_in)
      for i in (0, 3):
        x_ref = refs[i].forward(x_ref, step, ref_states[i], cos_np, sin_np)
      want = x_ref.numpy()
      rel = float(np.linalg.norm(got0 - want) / np.linalg.norm(want))
      print(f"  decode step {step}: rel_L2={rel:.4e}" + (f" (tp_diff={tp_diff:.2e})" if tp == 2 else ""), flush=True)
      assert rel < 2.5e-2, f"decode step {step} rel error too high: {rel}"
  finally:
    for b in scratch:
      b.free()
  print(f"\nALL LIVE SILICON VERIFICATION CHECKS PASSED (tp={tp})!", flush=True)


# =============================================================================
# 100% Offline Compiler Emission + Formal Verification Suite (`--check`)
# =============================================================================

def _emit_ok(name: str, k, *args, **kwargs):
  p = k.lower(*args, to="emit", **kwargs)
  p.check()
  assert len(p.binary.image) > 0
  return (name, p.cores, len(p.binary.image), p.binary.l1_end)


def _check_sampling():
  rng = np.random.default_rng(7)
  logits = np.array([-2.0, 1.0, 3.0, 2.5, -0.5], dtype=np.float32)
  # Exact greedy (temperature=0)
  assert sample_token(logits, temperature=0.0) == 2
  # Repetition penalty on positive and negative logits
  assert sample_token(logits, temperature=0.0, repetition_penalty=2.0, seen_tokens=[2]) == 3
  pen_neg = np.array([-1.0, -1.5], dtype=np.float32)
  assert sample_token(pen_neg, temperature=0.0, repetition_penalty=2.0, seen_tokens=[0]) == 1
  # Top-p shifted cumsum always keeps >= 1 token even for tiny top_p
  for _ in range(10):
    assert sample_token(logits, temperature=1.0, top_p=1e-9, rng=rng) == 2
  # Min-p keeps tokens >= min_p * max_prob and always keeps top-1
  for _ in range(10):
    assert sample_token(logits, temperature=1.0, min_p=0.99, rng=rng) == 2
  # Top-k=1 matches greedy
  for _ in range(10):
    assert sample_token(logits, temperature=1.0, top_k=1, rng=rng) == 2
  # Seed determinism
  s1 = [sample_token(logits, temperature=0.8, top_p=0.9, top_k=4, rng=np.random.default_rng(42)) for _ in range(8)]
  s2 = [sample_token(logits, temperature=0.8, top_p=0.9, top_k=4, rng=np.random.default_rng(42)) for _ in range(8)]
  assert s1 == s2


def run_offline_check(tps: tuple[int, ...] = (1, 2), max_ctx: int = 4096):
  """100% offline: (a) lower every driver kernel to RV32+Tensix `to='emit'`, (b) formally verify against `examples/models/qwen.py`."""
  from examples.models import qwen

  t0 = time.perf_counter()
  print("=== [1/3] Offline RV32+Tensix Emission (`to='emit'`) ===", flush=True)
  max_blk = max_ctx // 16
  for tp in tps:
    h_q, h_kv = H_Q // tp, H_KV // tp
    kh, vh = KH // tp, VH // tp
    conv_t = (2 * kh * KD + vh * VD) // 16
    conv_blk = conv_t // 4
    z_t = (vh * VD) // 16
    qkvz_blk = conv_blk + z_t // 4
    qkvg_heads = 2 * h_q + 2 * h_kv
    qkvg_blk = qkvg_heads * (HD_T // 4)
    inter_blk = (INTER // tp) // 64
    inter_t = (INTER // tp) // 16

    emitted = [
      _emit_ok("embed_token", make_embed_token(HALF_VOCAB, D_BLK, 20)),
      _emit_ok("centered_rmsnorm", make_centered_rmsnorm(D_BLK, 20)),
      _emit_ok("qkvg_proj", make_gemv(112, 16, 2), Buffer((D_BLK, 4), bf16, face=1), Buffer((qkvg_blk, DT, 4), bfp8)),
      _emit_ok("qkvz_proj", make_gemv(128, 16, 2), Buffer((D_BLK, 4), bf16, face=1), Buffer((qkvz_blk, DT, 4), bfp8)),
      _emit_ok("ba_proj", make_ba_proj(DT, 10, 16)),
      _emit_ok("o_proj", make_gemv_res(D_BLK, 16, 2, tp), Buffer((h_q * (HD_T // 4), 4), bf16, face=1), Buffer((D_BLK, h_q * HD_T, 4), bfp8), Buffer((D_BLK, 4), f32, face=1)),
      _emit_ok("gdn_out_proj", make_gemv_res(D_BLK, 16, 2, tp), Buffer((z_t // 4, 4), bf16, face=1), Buffer((D_BLK, z_t, 4), bfp8), Buffer((D_BLK, 4), f32, face=1)),
      _emit_ok("swiglu_gu", make_swiglu_gu(136, 16), Buffer((D_BLK, 4), bf16, face=1), Buffer((inter_blk, 2, DT, 4), bfp4)),
      _emit_ok("mlp_down_bfp8", make_gemv_res(D_BLK, 16, 2, tp), Buffer((inter_blk, 4), bf16, face=1), Buffer((D_BLK, inter_t, 4), bfp8), Buffer((D_BLK, 4), f32, face=1)),
      _emit_ok("mlp_down_bfp4", make_gemv_res(D_BLK, 16, 1, tp), Buffer((inter_blk, 4), bf16, face=1), Buffer((D_BLK, inter_t, 4), bfp4), Buffer((D_BLK, 4), f32, face=1)),
      _emit_ok("lm_head_bf16", make_gemv(97, 16, None), Buffer((D_BLK, 4), bf16, face=1), Buffer((HALF_VOCAB_BLK, DT, 4), bf16)),
      _emit_ok("qk_centered_partial_rope", make_qk_centered_partial_rope(h_q, h_kv, HD_T, ROPE_HALF_T), max_ctx=max_ctx),
      _emit_ok("kv_cache_append", make_kv_cache_append(h_q, h_kv, HD_T), max_blk=max_blk),
      _emit_ok("gqa_gated_attend_dyn", make_gqa_gated_attend(h_q, h_kv, HD_T, dynamic_blocks=True), max_blk=max_blk),
      _emit_ok("gqa_gated_attend_static", make_gqa_gated_attend(h_q, h_kv, HD_T, dynamic_blocks=False), max_blk=4),
      _emit_ok("gdn_conv4_decode", make_gdn_conv4_decode(80), qkvz_blk=qkvz_blk, conv_blk=conv_blk),
      _emit_ok("gdn_state_decode", make_gdn_state_decode(kh, vh, KD_T, VD_T)),
      _emit_ok("gdn_gated_rms", make_gdn_gated_rms(vh, VD_T, conv_blk)),
      _emit_ok("zero_tiles_f32", zero_tiles, Buffer((vh * VD_T * KD_T,), f32)),
      _emit_ok("zero_tiles_bf16", zero_tiles, Buffer((h_kv * max_blk * HD_T,), bf16)),
    ]
    peak_l1 = max(l1_end for _, _, _, l1_end in emitted)
    max_bin = max(sz for _, _, sz, _ in emitted)
    print(f"  TP={tp}: {len(emitted)} kernels emitted & checked OK (max binary {max_bin} B, peak L1 {peak_l1 / 1024:.1f} KiB)", flush=True)

  print("\n=== [2/3] Formal Verification (`check()` vs `examples/models/qwen.py`) ===", flush=True)
  rng = np.random.default_rng(13)

  # 1. Embed token (compact vocab so f64 probing stays fast; exact same kernel factory)
  k_emb_v = make_embed_token(half_vocab=16, d_blk=4, cores=4)
  for tok_v in (5, 23):
    r_emb = check(
      k_emb_v,
      lambda elo, ehi, h, _t=tok_v: (elo[_t] if _t < 16 else ehi[_t - 16]).cast(f32).reshape(4, 64),
      probe=True,
      tol=1e-6,
      samples=4,
      data={
        0: rng.standard_normal((16, 4, 64)).astype(np.float32),
        1: rng.standard_normal((16, 4, 64)).astype(np.float32),
        2: rng.standard_normal((4, 64)).astype(np.float32),
        "tok": tok_v,
      },
    )
    assert r_emb.verdict == PROBED_OK
  print("  [OK] embed_token (split <2 GiB tables + dram.update): PROBED_OK", flush=True)

  # 2. Full-scale Centered RMSNorm (D=5120, 20 cores, gather + broadcast)
  k_rms = make_centered_rmsnorm(D_BLK, 20)
  r_rms = check(k_rms, lambda x, w: qwen.rms_centered(x.reshape(D), w.reshape(D)).reshape(D_BLK, 64))
  assert r_rms.verdict == EQUAL and all(n.severity == "info" for n in r_rms.precision)
  print("  [OK] centered_rmsnorm (D=5120, 20 cores): EQUAL", flush=True)

  # 3. Full-scale QKVG proj (D=5120 -> 56 heads x 256, BFP8, double-buffered slabs + hoisted X)
  k_qkvg = make_gemv(112, 16, 2)
  r_qkvg = check(
    k_qkvg,
    lambda x, W: (x.cast(f32).reshape(1, D) @ W.cast(f32).permute(1, 0, 2).reshape(D, 224 * 64)).reshape(224, 64),
    Buffer((D_BLK, 4), bf16, face=1),
    Buffer((224, DT, 4), bfp8),
    fidelity=2,
  )
  assert r_qkvg.verdict == EQUAL
  print("  [OK] qkvg_proj (D=5120 -> 14336, BFP8, 112 cores, slab=16): EQUAL", flush=True)

  # 4. Full-scale BA proj (D=5120 -> 2x64, BF16, 20-core K-split + rect multicast + noc.gather)
  k_ba = make_ba_proj(DT, 10, 16)
  r_ba = check(
    k_ba,
    lambda x, W: (x.cast(f32).reshape(1, D) @ W.cast(f32).permute(1, 0, 2).reshape(D, 128)).reshape(2, 64),
  )
  assert r_ba.verdict == EQUAL and all(n.severity == "info" for n in r_ba.precision)
  print("  [OK] ba_proj (D=5120 -> 2x64, BF16, 20-core K-split): EQUAL", flush=True)

  # 5. Full-scale O-proj + residual (`dram.update(res)`, H_Q*HD=6144 -> D=5120, 80 cores)
  k_o = make_gemv_res(D_BLK, 16, 2, tp=1)
  r_o = check(
    k_o,
    lambda x, W, res: (x.cast(f32).reshape(1, H_Q * HD) @ W.cast(f32).permute(1, 0, 2).reshape(H_Q * HD, D)).reshape(D_BLK, 64) + res,
    Buffer((H_Q * 4, 4), bf16, face=1),
    Buffer((D_BLK, H_Q * HD_T, 4), bfp8),
    Buffer((D_BLK, 4), f32, face=1),
    fidelity=2,
  )
  assert r_o.verdict == EQUAL
  print("  [OK] o_proj + residual (6144 -> 5120, BFP8, 80 cores, dram.update): EQUAL", flush=True)

  # 6. Full-scale SwiGLU MLP composed via @jit (D=5120, INTER=17408, BFP4 gate/up + BFP8 down + dram.update)
  k_gu = make_swiglu_gu(136, 16)
  k_down = make_gemv_res(D_BLK, 16, 2, tp=1)

  @jit
  def swiglu_mlp_jit(x, w_gu, w_down, res):
    return k_down(k_gu(x, w_gu), w_down, res)

  def ref_swiglu(x, w_gu, w_down, res):
    xf = x.cast(f32).reshape(1, D)
    wg = w_gu[:, 0].cast(f32).permute(1, 0, 2).reshape(D, INTER)
    wu = w_gu[:, 1].cast(f32).permute(1, 0, 2).reshape(D, INTER)
    wd = w_down.cast(f32).permute(1, 0, 2).reshape(INTER, D)
    return qwen.mlp(xf, wg, wu, wd).reshape(D_BLK, 64) + res

  r_mlp = check(
    swiglu_mlp_jit,
    ref_swiglu,
    Buffer((D_BLK, 4), bf16, face=1),
    Buffer((INTER_BLK, 2, DT, 4), bfp4),
    Buffer((D_BLK, INTER_T, 4), bfp8),
    Buffer((D_BLK, 4), f32, face=1),
    fidelity=2,
    narrow=True,
  )
  assert r_mlp.verdict == EQUAL
  print("  [OK] swiglu_mlp (D=5120, INTER=17408, BFP4/BFP8 @jit): EQUAL", flush=True)

  # 7. Full-scale LM Head half-vocab shard (D=5120 -> VOCAB/2=124160, BF16, 97 cores)
  k_lm = make_gemv(97, 16, None)
  r_lm = check(
    k_lm,
    lambda x, W: (x.cast(f32).reshape(1, D) @ W.cast(f32).permute(1, 0, 2).reshape(D, HALF_VOCAB)).reshape(HALF_VOCAB_BLK, 64),
    Buffer((D_BLK, 4), bf16, face=1),
    Buffer((HALF_VOCAB_BLK, DT, 4), bf16),
  )
  assert r_lm.verdict == EQUAL and all(n.severity == "info" for n in r_lm.precision)
  print("  [OK] lm_head (D=5120 -> 124160, BF16, 97 cores): EQUAL", flush=True)

  # 8. Full-scale QK centered RMSNorm + partial RoPE (H_Q=24, H_KV=4, HD=256, ROPE_DIM=64)
  k_rope = make_qk_centered_partial_rope(H_Q, H_KV, HD_T, ROPE_HALF_T)
  qkvg_blk_full = (2 * H_Q + 2 * H_KV) * 4
  pos_val = 29
  r_rope = check(
    k_rope,
    lambda qkvg, qn, kn, ct, st: Tensor.cat(
      qwen.partial_rope(
        qwen.rms_centered(qkvg.reshape(2 * H_Q + 2 * H_KV, HD)[:H_Q], qn.reshape(1, HD)),
        ct[pos_val].reshape(1, 32),
        st[pos_val].reshape(1, 32),
      ),
      qwen.partial_rope(
        qwen.rms_centered(qkvg.reshape(2 * H_Q + 2 * H_KV, HD)[2 * H_Q : 2 * H_Q + H_KV], kn.reshape(1, HD)),
        ct[pos_val].reshape(1, 32),
        st[pos_val].reshape(1, 32),
      ),
      dim=0,
    ).reshape(H_Q + H_KV, 4, 64),
    Buffer((qkvg_blk_full, 4), f32, face=1),
    Buffer((HD_T,), f32, face=1),
    Buffer((HD_T,), f32, face=1),
    Buffer((64, ROPE_HALF_T), f32, face=1),
    Buffer((64, ROPE_HALF_T), f32, face=1),
    pos_val,
    probe=True,
    tol=1e-6,
    samples=6,
    data={
      0: rng.standard_normal((qkvg_blk_full, 64)).astype(np.float32),
      1: rng.standard_normal((1, HD)).astype(np.float32),
      2: rng.standard_normal((1, HD)).astype(np.float32),
      3: np.cos(rng.uniform(-3.0, 3.0, size=(64, 32))).astype(np.float32),
      4: np.sin(rng.uniform(-3.0, 3.0, size=(64, 32))).astype(np.float32),
      "pos": pos_val,
    },
  )
  assert r_rope.verdict == PROBED_OK
  print("  [OK] qk_centered_partial_rope (H_Q=24, H_KV=4, HD=256, ROPE=64): PROBED_OK", flush=True)

  # 9. Full-scale sparse in-place KV cache append (`dram.update`, H_KV=4, HD=256)
  k_kv = make_kv_cache_append(H_Q, H_KV, HD_T)

  def _unpack_kv_blk(t, n_blk, h_kv, n_ch):
    # [n_blk, h_kv, n_ch*16, 64] -> [n_blk*16, h_kv, n_ch*64]
    return t.cast(f32).reshape(n_blk, h_kv, n_ch, 16, 64).permute(0, 3, 1, 2, 4).reshape(n_blk * 16, h_kv, n_ch * 64)

  def _pack_kv_blk(t, n_blk, h_kv, n_ch):
    # [n_blk*16, h_kv, n_ch*64] -> [n_blk, h_kv, n_ch*16, 64]
    return t.reshape(n_blk, 16, h_kv, n_ch, 64).permute(0, 2, 3, 1, 4).reshape(n_blk, h_kv, n_ch * 16, 64)

  r_kv = check(
    k_kv,
    lambda kc, vc, qkr, qkvg, rm: (
      _pack_kv_blk(
        (Tensor.arange(64) == pos_val)[:, None, None].where(
          qkr[H_Q:].cast(f32).reshape(1, H_KV, HD).expand(64, H_KV, HD), _unpack_kv_blk(kc, 4, H_KV, 4)
        ),
        4, H_KV, 4,
      ),
      _pack_kv_blk(
        (Tensor.arange(64) == pos_val)[:, None, None].where(
          qkvg.reshape(2 * H_Q + 2 * H_KV, HD)[2 * H_Q + H_KV :].reshape(1, H_KV, HD).expand(64, H_KV, HD),
          _unpack_kv_blk(vc, 4, H_KV, 4),
        ),
        4, H_KV, 4,
      ),
    ),
    Buffer((4, H_KV, 4, 4), bf16),
    Buffer((4, H_KV, 4, 4), bf16),
    Buffer((H_Q + H_KV, 4, 4), bf16, face=1),
    Buffer((qkvg_blk_full, 4), f32, face=1),
    Buffer((16,), f32),
    pos_val,
    probe=True,
    tol=1e-6,
    samples=6,
    data={
      0: rng.standard_normal((4, H_KV, 64, 64)).astype(np.float32),
      1: rng.standard_normal((4, H_KV, 64, 64)).astype(np.float32),
      2: rng.standard_normal((H_Q + H_KV, 4, 64)).astype(np.float32),
      3: rng.standard_normal((qkvg_blk_full, 64)).astype(np.float32),
      4: row_select_table(),
      "pos": pos_val,
    },
  )
  assert r_kv.verdict == PROBED_OK
  print("  [OK] kv_cache_append (H_KV=4, HD=256, O(1) dram.update): PROBED_OK", flush=True)

  # 10. Full-scale GQA-6 gated decode attention (H_Q=24, H_KV=4, HD=256, 96 cores)
  k_att = make_gqa_gated_attend(H_Q, H_KV, HD_T, dynamic_blocks=False)
  att_data = {
    0: rng.standard_normal((H_Q + H_KV, 4, 64)).astype(np.float32) * 0.5,
    1: rng.standard_normal((qkvg_blk_full, 64)).astype(np.float32) * 0.5,
    2: rng.standard_normal((4, H_KV, 64, 64)).astype(np.float32) * 0.5,
    3: rng.standard_normal((4, H_KV, 64, 64)).astype(np.float32) * 0.5,
    4: causal_mask_table(),
  }
  for pv in (0, 15, 37, 63):
    r_att = check(
      k_att,
      lambda qkr, qkvg, kc, vc, mt, _p=pv: qwen.attend(
        qkr[:H_Q].cast(f32).reshape(1, H_Q, HD),
        _unpack_kv_blk(kc, 4, H_KV, 4),
        _unpack_kv_blk(vc, 4, H_KV, 4),
        qkvg.reshape(2 * H_Q + 2 * H_KV, HD)[H_Q : 2 * H_Q].reshape(1, H_Q, HD),
        causal=False,
        mask=(Tensor.arange(64) <= _p)[None, :],
      ).reshape(H_Q * 4, 64),
      Buffer((H_Q + H_KV, 4, 4), bf16, face=1),
      Buffer((qkvg_blk_full, 4), f32, face=1),
      Buffer((4, H_KV, 4, 4), bf16),
      Buffer((4, H_KV, 4, 4), bf16),
      Buffer((17,), f32, face=1),
      pv,
      fidelity=2,
      narrow=True,
      probe=True,
      tol=1e-5,
      samples=4,
      data={**att_data, "pos": pv},
    )
    assert r_att.verdict == PROBED_OK
  print("  [OK] gqa_gated_attend (H_Q=24, H_KV=4, HD=256, 96 cores, pos=0/15/37/63): PROBED_OK", flush=True)

  # 11. Full-scale GDN conv4 + SiLU (`dram.update(conv_state)`, CONV_DIM=10240, 80 cores)
  k_conv = make_gdn_conv4_decode(80)
  qkvz_blk_full = CONV_BLK + (VH * VD) // 64
  r_conv = check(
    k_conv,
    lambda qkvz, st, w: (
      lambda y, sn: (y.reshape(CONV_BLK, 64), sn.reshape(3, CONV_BLK, 64))
    )(*qwen.conv4_silu(qkvz[:CONV_BLK].reshape(1, CONV_DIM), w.permute(1, 0, 2).reshape(4, CONV_DIM), st.reshape(3, CONV_DIM))),
    Buffer((qkvz_blk_full, 4), f32, face=1),
    Buffer((3, CONV_BLK, 4), f32, face=1),
    Buffer((CONV_BLK, 4, 4), f32, face=1),
    probe=True,
    tol=1e-6,
    samples=6,
  )
  assert r_conv.verdict == PROBED_OK
  print("  [OK] gdn_conv4_decode (CONV_DIM=10240, 80 cores, dram.update): PROBED_OK", flush=True)

  # 12. Full-scale GDN state recurrence (`dram.update(S)`) + gated RMSNorm (KH=16, VH=48, KD=VD=128)
  k_gdn = make_gdn_state_decode(KH, VH, KD_T, VD_T)
  k_grms = make_gdn_gated_rms(VH, VD_T, CONV_BLK)

  @jit
  def gdn_full_jit(S, qkv, qkvz, ba, A_neg, dt_bias, lane_mask_tab, gdn_norm):
    S_next, o_raw = k_gdn(S, qkv, ba, A_neg, dt_bias, lane_mask_tab)
    return S_next, k_grms(o_raw, qkvz, gdn_norm)

  def ref_gdn_full(S, qkv, qkvz, ba, A_neg, dt_bias, lane_mask_tab, gdn_norm):
    qkv_flat = qkv.reshape(CONV_DIM)
    q = qkv_flat[: KH * KD].reshape(KH, KD)
    k = qkv_flat[KH * KD : 2 * KH * KD].reshape(KH, KD)
    v = qkv_flat[2 * KH * KD :].reshape(VH, VD)
    z = qkvz[CONV_BLK:].reshape(VH, VD)
    b_in = ba[0].reshape(64)[:VH]
    a_in = ba[1].reshape(64)[:VH]
    an = A_neg.reshape(64)[:VH]
    dt = dt_bias.reshape(64)[:VH]
    S_next, o = qwen.gdn_step(S, q, k, v, b_in, a_in, an, dt)
    return S_next, (qwen.rms(o, gdn_norm.reshape(1, VD)) * z.silu()).reshape(VH * 2, 64)

  aneg_np = np.zeros((4, 1, 16), dtype=np.float32)
  aneg_np.reshape(-1)[:VH] = -np.abs(rng.standard_normal(VH).astype(np.float32)) - 0.1
  r_gdn = check(
    gdn_full_jit,
    ref_gdn_full,
    Buffer((VH, VD_T, KD_T), f32),
    Buffer((CONV_BLK, 4), f32, face=1),
    Buffer((qkvz_blk_full, 4), f32, face=1),
    Buffer((2, 4), f32, face=1),
    Buffer((4,), f32, face=1),
    Buffer((4,), f32, face=1),
    Buffer((16,), f32, face=1),
    Buffer((VD_T,), f32, face=1),
    tf32=True,
    probe=True,
    tol=1e-5,
    samples=4,
    data={
      0: rng.standard_normal((VH, VD, KD)).astype(np.float32) * 0.2,
      1: rng.standard_normal((CONV_BLK, 64)).astype(np.float32),
      2: rng.standard_normal((qkvz_blk_full, 64)).astype(np.float32),
      3: rng.standard_normal((2, 64)).astype(np.float32) * 0.5,
      4: aneg_np,
      5: rng.standard_normal((4, 1, 16)).astype(np.float32) * 0.3,
      6: lane_select_table(),
      7: rng.standard_normal((VD_T, 1, 16)).astype(np.float32),
    },
  )
  assert r_gdn.verdict == PROBED_OK
  print("  [OK] gdn_state_decode + gdn_gated_rms (KH=16, VH=48, KD=VD=128, dram.update): PROBED_OK", flush=True)

  # 13. Composed End-to-End GDN Decode Layer using exact driver factories vs `qwen.gdn_decode_layer`
  LD, LDT, LD_BLK = 256, 16, 4
  LKH, LVH, LKD, LVD = 1, 2, 64, 64
  LKD_T, LVD_T = 4, 4
  LCONV_T, LCONV_BLK = 16, 4
  LZ_T, LZ_BLK = 8, 2
  LQKVZ_BLK = LCONV_BLK + LZ_BLK
  LF, LFT, LF_BLK = 256, 16, 4

  c_rms = make_centered_rmsnorm(LD_BLK, 4)
  c_qkvz = make_gemv(LQKVZ_BLK, 8, 2)
  c_ba = make_ba_proj(LDT, 2, 8)
  c_conv = make_gdn_conv4_decode(4)
  c_gdn = make_gdn_state_decode(LKH, LVH, LKD_T, LVD_T)
  c_grms = make_gdn_gated_rms(LVH, LVD_T, LCONV_BLK)
  c_out = make_gemv_res(LD_BLK, 8, 2, tp=1)
  c_gu = make_swiglu_gu(4, 8)
  c_down = make_gemv_res(LD_BLK, 8, 2, tp=1)

  @jit
  def gdn_layer_driver_jit(x, conv_st, S, in_norm, w_qkvz, w_ba, conv_w, A_neg, dt_bias,
                           lane_tab, gdn_norm, w_out, post_norm, w_gu, w_down):
    h = c_rms(x, in_norm)
    qkvz = c_qkvz(h, w_qkvz)
    ba = c_ba(h, w_ba)
    qkv_y, conv_next = c_conv(qkvz, conv_st, conv_w)
    S_next, o_raw = c_gdn(S, qkv_y, ba, A_neg, dt_bias, lane_tab)
    o_norm = c_grms(o_raw, qkvz, gdn_norm)
    x1 = c_out(o_norm, w_out, x)
    h2 = c_rms(x1, post_norm)
    act = c_gu(h2, w_gu)
    x2 = c_down(act, w_down, x1)
    return x2, conv_next, S_next

  def ref_gdn_layer(x, conv_st, S, in_norm, w_qkvz, w_ba, conv_w, A_neg, dt_bias,
                    lane_tab, gdn_norm, w_out, post_norm, w_gu, w_down):
    w_qkv = w_qkvz[:LCONV_BLK].cast(f32).permute(1, 0, 2).reshape(LD, LCONV_T * 16)
    w_z = w_qkvz[LCONV_BLK:].cast(f32).permute(1, 0, 2).reshape(LD, LVH * LVD)
    w_b = w_ba[0, :, :LVH].cast(f32)
    w_a = w_ba[1, :, :LVH].cast(f32)
    w_o = w_out.cast(f32).permute(1, 0, 2).reshape(LVH * LVD, LD)
    wg = w_gu[:, 0].cast(f32).permute(1, 0, 2).reshape(LD, LF)
    wu = w_gu[:, 1].cast(f32).permute(1, 0, 2).reshape(LD, LF)
    wd = w_down.cast(f32).permute(1, 0, 2).reshape(LF, LD)
    x_out, conv_out, S_out = qwen.gdn_decode_layer.__wrapped__(
      x.reshape(1, LD), conv_st.reshape(3, LCONV_T * 16), S,
      in_norm.reshape(LD), w_qkv, w_z, w_b, w_a, conv_w.permute(1, 0, 2).reshape(4, LCONV_T * 16),
      A_neg.reshape(64)[:LVH], dt_bias.reshape(64)[:LVH], gdn_norm.reshape(LVD), w_o,
      post_norm.reshape(LD), wg, wu, wd,
    )
    return x_out.reshape(LD_BLK, 64), conv_out.reshape(3, LCONV_BLK, 64), S_out

  aneg_c = np.zeros((4, 1, 16), dtype=np.float32)
  aneg_c.reshape(-1)[:LVH] = -np.abs(rng.standard_normal(LVH).astype(np.float32)) - 0.1
  r_gdn_layer = check(
    gdn_layer_driver_jit,
    ref_gdn_layer,
    Buffer((LD_BLK, 4), f32, face=1),
    Buffer((3, LCONV_BLK, 4), f32, face=1),
    Buffer((LVH, LVD_T, LKD_T), f32),
    Buffer((LD_BLK, 4), f32, face=1),
    Buffer((LQKVZ_BLK, LDT, 4), bfp8),
    Buffer((2, LDT, 4), bf16),
    Buffer((LCONV_BLK, 4, 4), f32, face=1),
    Buffer((4,), f32, face=1),
    Buffer((4,), f32, face=1),
    Buffer((16,), f32, face=1),
    Buffer((LVD_T,), f32, face=1),
    Buffer((LD_BLK, LZ_T, 4), bfp8),
    Buffer((LD_BLK, 4), f32, face=1),
    Buffer((LF_BLK, 2, LDT, 4), bfp4),
    Buffer((LD_BLK, LFT, 4), bfp8),
    fidelity=2,
    tf32=True,
    narrow=True,
    probe=True,
    tol=1e-5,
    samples=4,
    data={
      0: rng.standard_normal((LD_BLK, 64)).astype(np.float32) * 0.5,
      1: rng.standard_normal((3, LCONV_BLK, 64)).astype(np.float32) * 0.3,
      2: rng.standard_normal((LVH, LVD, LKD)).astype(np.float32) * 0.2,
      3: rng.standard_normal((LD_BLK, 64)).astype(np.float32) * 0.5,
      4: rng.standard_normal((LQKVZ_BLK, LD, 64)).astype(np.float32) * 0.2,
      5: rng.standard_normal((2, LD, 64)).astype(np.float32) * 0.2,
      6: rng.standard_normal((LCONV_BLK, 4, 64)).astype(np.float32) * 0.3,
      7: aneg_c,
      8: rng.standard_normal((4, 1, 16)).astype(np.float32) * 0.3,
      9: lane_select_table(),
      10: rng.standard_normal((LVD_T, 1, 16)).astype(np.float32),
      11: rng.standard_normal((LD_BLK, LVH * LVD, 64)).astype(np.float32) * 0.2,
      12: rng.standard_normal((LD_BLK, 64)).astype(np.float32) * 0.5,
      13: rng.standard_normal((LF_BLK, 2, LD, 64)).astype(np.float32) * 0.2,
      14: rng.standard_normal((LD_BLK, LF, 64)).astype(np.float32) * 0.2,
    },
  )
  assert r_gdn_layer.verdict == PROBED_OK
  print(f"  [OK] composed GDN decode layer ({len(r_gdn_layer.trace.kernels)} kernels vs qwen.gdn_decode_layer): PROBED_OK", flush=True)

  # 14. Composed End-to-End Full-Attention Decode Layer using exact driver factories vs `qwen.full_attn_decode_layer`
  LH_Q, LH_KV, LHD, LHD_T, LROPE_HALF_T = 2, 1, 64, 4, 1
  LBLK, LCTX = 2, 32
  LNQKVG = 2 * LH_Q + 2 * LH_KV  # 6 heads -> 6 blocks of 4 tiles

  a_qkvg = make_gemv(LNQKVG, 8, 2)
  a_rope = make_qk_centered_partial_rope(LH_Q, LH_KV, LHD_T, LROPE_HALF_T)
  a_kv = make_kv_cache_append(LH_Q, LH_KV, LHD_T)
  a_att = make_gqa_gated_attend(LH_Q, LH_KV, LHD_T, dynamic_blocks=False)
  a_o = make_gemv_res(LD_BLK, 8, 2, tp=1)

  @jit
  def full_attn_layer_driver_jit(x, in_norm, w_qkvg, q_norm, k_norm, w_o, post_norm, w_gu, w_down,
                                 k_cache, v_cache, cos_tab, sin_tab, mask_tab, row_mask_tab, pos):
    h = c_rms(x, in_norm)
    qkvg = a_qkvg(h, w_qkvg)
    qk_rot = a_rope(qkvg, q_norm, k_norm, cos_tab, sin_tab, pos)
    k_next, v_next = a_kv(k_cache, v_cache, qk_rot, qkvg, row_mask_tab, pos)
    attn = a_att(qk_rot, qkvg, k_next, v_next, mask_tab, pos)
    x1 = a_o(attn, w_o, x)
    h2 = c_rms(x1, post_norm)
    act = c_gu(h2, w_gu)
    x2 = c_down(act, w_down, x1)
    return x2, k_next, v_next

  fa_pos = 19

  def ref_full_attn_layer(x, in_norm, w_qkvg, q_norm, k_norm, w_o, post_norm, w_gu, w_down,
                          k_cache, v_cache, cos_tab, sin_tab, mask_tab, row_mask_tab):
    wq = w_qkvg[:2].cast(f32).permute(1, 0, 2).reshape(LD, LH_Q * LHD)
    wg_a = w_qkvg[2:4].cast(f32).permute(1, 0, 2).reshape(LD, LH_Q * LHD)
    wk = w_qkvg[4:5].cast(f32).permute(1, 0, 2).reshape(LD, LH_KV * LHD)
    wv = w_qkvg[5:6].cast(f32).permute(1, 0, 2).reshape(LD, LH_KV * LHD)
    wo = w_o.cast(f32).permute(1, 0, 2).reshape(LH_Q * LHD, LD)
    wg = w_gu[:, 0].cast(f32).permute(1, 0, 2).reshape(LD, LF)
    wu = w_gu[:, 1].cast(f32).permute(1, 0, 2).reshape(LD, LF)
    wd = w_down.cast(f32).permute(1, 0, 2).reshape(LF, LD)
    kc = _unpack_kv_blk(k_cache, LBLK, LH_KV, 1)
    vc = _unpack_kv_blk(v_cache, LBLK, LH_KV, 1)
    x_out, k_out, v_out = qwen.full_attn_decode_layer.__wrapped__(
      x.reshape(1, LD), Tensor(fa_pos, dtype=i32), kc, vc,
      in_norm.reshape(LD), wq, wg_a, wk, wv, q_norm.reshape(LHD), k_norm.reshape(LHD),
      wo, post_norm.reshape(LD), wg, wu, wd,
      cos_tab[fa_pos].reshape(16), sin_tab[fa_pos].reshape(16),
    )
    return (
      x_out.reshape(LD_BLK, 64),
      _pack_kv_blk(k_out, LBLK, LH_KV, 1),
      _pack_kv_blk(v_out, LBLK, LH_KV, 1),
    )

  r_fa_layer = check(
    full_attn_layer_driver_jit,
    ref_full_attn_layer,
    Buffer((LD_BLK, 4), f32, face=1),
    Buffer((LD_BLK, 4), f32, face=1),
    Buffer((LNQKVG, LDT, 4), bfp8),
    Buffer((LHD_T,), f32, face=1),
    Buffer((LHD_T,), f32, face=1),
    Buffer((LD_BLK, LH_Q * LHD_T, 4), bfp8),
    Buffer((LD_BLK, 4), f32, face=1),
    Buffer((LF_BLK, 2, LDT, 4), bfp4),
    Buffer((LD_BLK, LFT, 4), bfp8),
    Buffer((LBLK, LH_KV, 1, 4), bf16),
    Buffer((LBLK, LH_KV, 1, 4), bf16),
    Buffer((LCTX, LROPE_HALF_T), f32, face=1),
    Buffer((LCTX, LROPE_HALF_T), f32, face=1),
    Buffer((17,), f32, face=1),
    Buffer((16,), f32),
    fa_pos,
    fidelity=2,
    narrow=True,
    probe=True,
    tol=1e-5,
    samples=4,
    data={
      0: rng.standard_normal((LD_BLK, 64)).astype(np.float32) * 0.5,
      1: rng.standard_normal((LD_BLK, 64)).astype(np.float32) * 0.5,
      2: rng.standard_normal((LNQKVG, LD, 64)).astype(np.float32) * 0.2,
      3: rng.standard_normal((LHD_T, 1, 16)).astype(np.float32) * 0.5,
      4: rng.standard_normal((LHD_T, 1, 16)).astype(np.float32) * 0.5,
      5: rng.standard_normal((LD_BLK, LH_Q * LHD, 64)).astype(np.float32) * 0.2,
      6: rng.standard_normal((LD_BLK, 64)).astype(np.float32) * 0.5,
      7: rng.standard_normal((LF_BLK, 2, LD, 64)).astype(np.float32) * 0.2,
      8: rng.standard_normal((LD_BLK, LF, 64)).astype(np.float32) * 0.2,
      9: rng.standard_normal((LBLK, LH_KV, 16, 64)).astype(np.float32) * 0.5,
      10: rng.standard_normal((LBLK, LH_KV, 16, 64)).astype(np.float32) * 0.5,
      11: np.cos(rng.uniform(-3.0, 3.0, size=(LCTX, 16))).astype(np.float32),
      12: np.sin(rng.uniform(-3.0, 3.0, size=(LCTX, 16))).astype(np.float32),
      13: causal_mask_table(),
      14: row_select_table(),
      "pos": fa_pos,
    },
  )
  assert r_fa_layer.verdict == PROBED_OK
  print(f"  [OK] composed Full-Attn decode layer ({len(r_fa_layer.trace.kernels)} kernels vs qwen.full_attn_decode_layer): PROBED_OK", flush=True)

  print("\n=== [3/3] Sampling Checks ===", flush=True)
  _check_sampling()
  print("  [OK] greedy / top-k / shifted-cumsum top-p / min-p / repetition-penalty / seed", flush=True)
  print(f"\nALL OFFLINE CHECKS & FORMAL VERIFICATIONS PASSED in {time.perf_counter() - t0:.2f}s!", flush=True)


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--check", action="store_true", help="100%% offline emit + formal verify all v4 kernels")
  ap.add_argument("--verify", action="store_true", help="verify layers 0 (GDN) & 3 (Full Attn) on silicon vs PyTorch")
  ap.add_argument("--tp", type=int, default=None, choices=(1, 2), help="tensor parallel degree (1 or 2)")
  ap.add_argument("--max-ctx", type=int, default=4096, help="maximum context length (multiple of 16, up to 262144)")
  ap.add_argument(
    "--weights",
    default=DEFAULT_WEIGHTS,
    choices=("mixed_bfp4mlp_bfp8down_bfp8attn", "mixed_bfp4mlp_bfp8attn"),
  )
  ap.add_argument("--prompt", default="The capital of France is", help="input prompt text")
  ap.add_argument("--tokens", type=int, default=32, help="new tokens to generate")
  ap.add_argument("--temperature", type=float, default=0.0, help="sampling temperature (0 = exact greedy)")
  ap.add_argument("--top-k", type=int, default=0, help="top-k filtering (0 = disabled)")
  ap.add_argument("--top-p", type=float, default=1.0, help="nucleus top-p filtering (1.0 = disabled)")
  ap.add_argument("--min-p", type=float, default=0.0, help="min-p filtering relative to top-1 prob (0 = disabled)")
  ap.add_argument("--repetition-penalty", type=float, default=1.0, help="repetition penalty (1.0 = disabled)")
  ap.add_argument("--seed", type=int, default=None, help="RNG seed for stochastic sampling")
  args = ap.parse_args()

  if args.check:
    tps = (1, 2) if args.tp is None else (args.tp,)
    run_offline_check(tps=tps, max_ctx=args.max_ctx)
    return

  tp = 2 if args.tp is None else args.tp
  if args.verify:
    verify_layers(tp=tp, weights_name=args.weights)
    return

  from tokenizers import Tokenizer

  tok = Tokenizer.from_file(str(WEIGHTS_ROOT / "bf16/tokenizer.json"))
  prompt_ids = tok.encode(args.prompt).ids
  model = Qwen38(tp=tp, max_ctx=args.max_ctx, weights_name=args.weights)
  gen_ids, stats = model.generate(
    prompt_ids,
    args.tokens,
    temperature=args.temperature,
    top_k=args.top_k,
    top_p=args.top_p,
    min_p=args.min_p,
    repetition_penalty=args.repetition_penalty,
    seed=args.seed,
  )
  print(f"\n{args.prompt}{tok.decode(gen_ids)}", flush=True)
  print(
    f"\nPrefill: {stats['prefill_tokens']} tok in {stats['prefill_s'] * 1e3:.1f} ms ({stats['prefill_tok_s']:.1f} tok/s) | "
    f"Decode: {stats['decode_ms']:.2f} ms/step ({1e3 / max(stats['decode_ms'], 1e-6):.1f} tok/s)",
    flush=True,
  )


if __name__ == "__main__":
  main()
