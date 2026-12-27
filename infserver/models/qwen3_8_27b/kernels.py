"""Qwen 3.8 27B (Qwen3.5 hybrid Gated DeltaNet + Full Attention) constants, tables, and v4 SSA kernels."""
import functools
import numpy as np
from tinybh import (
  Row,
  Tile,
  all_cores,
  bf16,
  bfp4,
  bfp8,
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
  i32,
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
from infserver.models.common import CORES, WEIGHTS_DIR, faces_bf16, zero_tiles

# =============================================================================
# Model & Hardware Constants
# =============================================================================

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

WEIGHTS_ROOT = WEIGHTS_DIR / "qwen3.8-27b"
DEFAULT_WEIGHTS = "mixed_bfp4mlp_bfp8down_bfp8attn"


def is_full_attn(layer_idx: int) -> bool:
  return (layer_idx + 1) % 4 == 0


def softplus(x):
  return where(x > 20.0, x, log(1.0 + exp(x)))


# =============================================================================
# Weight Repacking & Lookup Tables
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


__all__ = [
  "CORES", "D", "DT", "D_BLK", "INTER", "INTER_T", "INTER_BLK", "VOCAB", "VOCAB_BLK",
  "HALF_VOCAB", "HALF_VOCAB_BLK", "N_LAYERS", "EPS", "H_Q", "H_KV", "GQA", "HD", "HD_T",
  "ROPE_DIM", "ROPE_HALF_T", "ROPE_THETA", "MAX_MODEL_CTX", "KH", "VH", "GDN_REP", "KD", "VD",
  "KD_T", "VD_T", "CONV_K", "CONV_DIM", "CONV_T", "CONV_BLK", "WEIGHTS_ROOT", "DEFAULT_WEIGHTS",
  "is_full_attn", "softplus", "repack_kn32_to_n64_k16", "dequant_kn32", "faces_bf16",
  "rope_tables", "causal_mask_table", "row_select_table", "lane_select_table",
  "make_embed_token", "make_centered_rmsnorm", "make_gemv", "make_gemv_res", "make_ba_proj",
  "make_swiglu_gu", "make_qk_centered_partial_rope", "make_kv_cache_append", "make_gqa_gated_attend",
  "make_gdn_conv4_decode", "make_gdn_state_decode", "make_gdn_gated_rms", "zero_tiles",
]
