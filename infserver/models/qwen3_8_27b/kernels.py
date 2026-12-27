"""Qwen 3.8 27B (Qwen3.5 hybrid Gated DeltaNet + Full Attention) constants, tables, and v4 SSA kernels."""
import functools
import numpy as np
from tinybh import (
  dtypes, blocks, cols, core, dram, exp, full, log, loop, maximum, otherwise, rect, rows, rsqrt, shard, sigmoid, silu, stack,
  var, when, where, zeros,
)
from tinybh.compiler.dsl import kernel
from infserver.models.common import CORES, WEIGHTS_DIR, zero_tiles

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
DEFAULT_WEIGHTS = "bh_packed"


def is_full_attn(layer_idx: int) -> bool:
  return (layer_idx + 1) % 4 == 0


def softplus(x):
  return where(x > 20.0, x, log(1.0 + exp(x)))


# =============================================================================
# Dequantization (Reference Verification) & Lookup Tables
# =============================================================================

def dequant_n64_k16(arr: np.ndarray, fmt: str) -> np.ndarray:
  """Dequantize pre-packed Blackhole BFP tiles [Nb, Kt16, 4, 17_or_9, 16] into float32 [K, N]."""
  nb, kt16 = arr.shape[:2]
  raw = arr.reshape(nb, kt16, -1)
  e = raw[:, :, :64].reshape(nb, kt16, 4, 16, 1).astype(np.int32)
  if fmt in ("bfp8", "bfp8_b"):
    m = raw[:, :, 64:].reshape(nb, kt16, 4, 16, 16)
    sign = np.where((m & 0x80) != 0, -1.0, 1.0).astype(np.float32)
    val = sign * (m & 0x7F).astype(np.float32) * np.ldexp(np.float32(1.0), e - 127 - 6)
  elif fmt in ("bfp4", "bfp4_b"):
    mp = raw[:, :, 64:].reshape(nb, kt16, 4, 16, 8)
    m = np.empty((nb, kt16, 4, 16, 16), dtype=np.uint8)
    m[..., 0::2], m[..., 1::2] = mp & 0xF, (mp >> 4) & 0xF
    sign = np.where((m & 0x8) != 0, -1.0, 1.0).astype(np.float32)
    val = sign * (m & 0x7).astype(np.float32) * np.ldexp(np.float32(1.0), e - 127 - 2)
  else:
    raise ValueError(f"unknown bfp fmt {fmt}")
  return np.ascontiguousarray(val.transpose(1, 3, 0, 2, 4).reshape(kt16 * 16, nb * 64))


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
    embed_lo: dram((half_vocab, d_blk, 4, 1, 16), dtypes.bf16),
    embed_hi: dram((half_vocab, d_blk, 4, 1, 16), dtypes.bf16),
    h: dram((d_blk, 4, 1, 16), dtypes.f32),
    tok: dtypes.i32[0:vocab],
  ):
    out = h
    b0 = core.id * b_per
    t_lo = tok.clamp(0, half_vocab - 1)
    t_hi = (tok - half_vocab).clamp(0, half_vocab - 1)
    with when(tok < half_vocab):
      raw = embed_lo[t_lo, b0 : b0 + b_per].read()
      for i in loop(b_per):
        out[b0 + i] = raw[i].unpack_dst().pack()
    with when(tok >= half_vocab):
      raw = embed_hi[t_hi, b0 : b0 + b_per].read()
      for i in loop(b_per):
        out[b0 + i] = raw[i].unpack_dst().pack()
    return out

  return embed_token


@functools.cache
def make_centered_rmsnorm(d_blk: int = D_BLK, cores: int = 20):
  """Centered RMSNorm `rms(x) * (1 + w)` using `gather` + `noc.broadcast` across `cores`."""
  assert d_blk % cores == 0
  b_per = d_blk // cores
  dim = d_blk * 64

  @kernel(cores=cores)
  def centered_rmsnorm(x: dram((d_blk, 4, 1, 16), dtypes.f32), w: dram((d_blk, 4, 1, 16), dtypes.f32)):
    out = dram.empty((d_blk, 4, 1, 16), dtypes.bf16)
    c = core.id
    b0 = c * b_per
    xl = x[b0 : b0 + b_per].read()
    wl = w[b0 : b0 + b_per].read()
    ss = zeros((1, 16))
    for i in loop(b_per): ss += (xl[i].unpack_dst() * xl[i].unpack_dst()).sum()
    g = ss.pack().gather(root=(0, 0), at=c, count=cores)
    total = zeros((1, 16))
    for i in loop(cores): total += g[i].unpack_dst()
    inv = rsqrt(total * (1.0 / dim) + EPS).pack().multicast().unpack_dst()
    for i in loop(b_per):
      out[b0 + i] = (xl[i].unpack_dst() * inv * (wl[i].unpack_dst() + 1.0)).pack(dtypes.bf16)
    return out

  return centered_rmsnorm


def _gemv(x, weights, slab, fidelity):
  acc = zeros((1, 64))
  for span in blocks(weights.shape[0], slab):
    w = weights[span].read(depth=2)
    for k in loop(span.length):
      idx = span.start + k
      acc.mvmul(x[idx // 4, idx % 4].unpack_b(), w[k].unpack_a(), fidelity=fidelity)
  return acc


@functools.cache
def make_gemv(cores: int = CORES, slab: int = 16, fidelity: int | None = 2):
  """Roofline DRAM GEMV: hoisted `core.all` X broadcast + double-buffered K-slabs (`depth=2`)."""
  assert slab % 4 == 0

  @kernel(cores=cores)
  def gemv(x: dram(("k_blk", 4, 1, 16), dtypes.bf16), W: dram(("nb", "K", 4, 16, 16), dtypes.bfp8 | dtypes.bfp4 | dtypes.bf16)):
    nb, K = W.shape[0], W.shape[1]
    assert K == x.shape[0] * 4 and K % slab == 0, f"K={K} incompatible with x={x.shape} or slab={slab}"
    out = dram.empty((nb, 4, 1, 16), dtypes.f32)
    x_l1 = x.multicast(to=core.all)
    for j in shard(nb):
      out[j] = _gemv(x_l1, W[j], slab, fidelity).pack()
    return out

  return gemv


@functools.cache
def make_gemv_res(cores: int = D_BLK, slab: int = 16, fidelity: int | None = 2, tp: int = 1):
  """Roofline DRAM GEMV + optional TP=2 `exchange` AllReduce + in-place residual add."""
  assert tp in (1, 2) and slab % 4 == 0

  @kernel(cores=cores)
  def gemv_res(x: dram(("k_blk", 4, 1, 16), dtypes.bf16), W: dram(("nb", "K", 4, 16, 16), dtypes.bfp8 | dtypes.bfp4 | dtypes.bf16), res: dram(("nb", 4, 1, 16), dtypes.f32)):
    nb, K = W.shape[0], W.shape[1]
    assert K == x.shape[0] * 4 and K % slab == 0 and nb == cores
    c = core.id
    acc = _gemv(x.multicast(), W[c], slab, fidelity)
    if tp == 2:
      local = acc.pack()
      acc = local.unpack_dst() + local.exchange().unpack_dst()
    res[c] = (acc + res[c].read().unpack_dst()).pack()
    return res

  return gemv_res


@functools.cache
def make_ba_proj(dt: int = DT, k_splits: int = 10, slab: int = 16):
  """K-split BF16 GEMV for GDN (b_in, a_in): `2 * k_splits` cores, hoisted X multicast + `gather`."""
  assert dt % 4 == 0 and dt % k_splits == 0 and (dt // k_splits) % slab == 0 and slab % 4 == 0
  d_blk = dt // 4
  k_per = dt // k_splits
  b_per = k_per // 4

  @kernel(cores=2 * k_splits)
  def ba_proj(x: dram((d_blk, 4, 1, 16), dtypes.bf16), W: dram((2, dt, 4, 16, 16), dtypes.bf16)):
    out = dram.empty((2, 4, 1, 16), dtypes.f32)
    if k_splits == 10:
      b_idx, ks = core.x, core.y
      root_xy = (b_idx, 0)
      x_l1 = x[ks * b_per : ks * b_per + b_per].multicast(to=rect(0, core.y, 2, 1, root=(0, core.y)))
    else:
      b_idx, ks = core.id // k_splits, core.id % k_splits
      root_xy = (0, b_idx * k_splits)
      x_l1 = x[ks * b_per : ks * b_per + b_per].read()
    k0_core = ks * k_per
    part = zeros((4, 1, 16))
    for s in loop(k_per // slab):
      k0 = s * slab
      ws = W[b_idx, k0_core + k0 : k0_core + k0 + slab].read(depth=2)
      for k in loop(slab): part.mvmul(x_l1[(k0 + k) // 4, (k0 + k) % 4].unpack_b(), ws[k].unpack_a())
    g = part.pack().gather(root=root_xy, at=ks, count=k_splits)
    with when(ks == 0):
      tot = zeros((4, 1, 16))
      for i in loop(k_splits): tot += g[i].unpack_dst()
      out[b_idx] = tot.pack()
    return out

  return ba_proj


@functools.cache
def make_swiglu_gu(cores: int = 136, slab: int = 16):
  """Roofline fused BFP4 SwiGLU (`silu(x @ Wg) * (x @ Wu)`): hoisted X multicast + double-buffered slabs."""
  assert slab % 4 == 0

  @kernel(cores=cores)
  def swiglu_gu(x: dram(("k_blk", 4, 1, 16), dtypes.bf16), W_gu: dram(("nb", 2, "K", 4, 16, 16), dtypes.bfp4)):
    nb, K = W_gu.shape[0], W_gu.shape[2]
    assert K == x.shape[0] * 4 and K % slab == 0
    out = dram.empty((nb, 4, 1, 16), dtypes.bf16)
    x_l1 = x.multicast(to=core.all)
    for j in shard(nb):
      gate, up = zeros((1, 64)), zeros((1, 64))
      for span in blocks(K, slab):
        wg = W_gu[j, 0, span].read(depth=2)
        wu = W_gu[j, 1, span].read(depth=2)
        for k in loop(span.length):
          idx = span.start + k
          b = x_l1[idx // 4, idx % 4].unpack_b()
          gate.mvmul(b, wg[k].unpack_a(), fidelity=1)
          up.mvmul(b, wu[k].unpack_a(), fidelity=1)
      out[j] = (silu(gate) * up).pack(dtypes.bf16)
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
    qkvg: dram((qkvg_blk, 4, 1, 16), dtypes.f32),
    q_norm: dram((hd_t, 1, 16), dtypes.f32),
    k_norm: dram((hd_t, 1, 16), dtypes.f32),
    cos_tab: dram(("max_ctx", rope_half_t, 1, 16), dtypes.f32),
    sin_tab: dram(("max_ctx", rope_half_t, 1, 16), dtypes.f32),
    pos: dtypes.i32[0:"max_ctx"],  # noqa: F821
  ):
    out = dram.empty((nqk, n_chunks, 4, 1, 16), dtypes.bf16)
    h = core.id
    src_b0 = where(h < h_q, h, h_q + h) * n_chunks
    qn_l1 = q_norm.multicast(to=core.all)
    kn_l1 = k_norm.multicast(to=core.all)
    cs_l1 = cos_tab[pos].multicast(to=core.all)
    sn_l1 = sin_tab[pos].multicast(to=core.all)
    x_l1 = qkvg[src_b0 : src_b0 + n_chunks].read()

    ss = zeros((1, 16))
    for b in loop(n_chunks): ss += (x_l1[b].unpack_dst() * x_l1[b].unpack_dst()).sum()
    inv_l1 = rsqrt(ss * (1.0 / hd) + EPS).pack()

    def apply_rope(normed):
      cs, sn = cs_l1.unpack_dst(), sn_l1.unpack_dst()
      if rope_half_t == 2:
        n0, n1 = normed[0:2], normed[2:4]
        r0, r1 = n0 * cs - n1 * sn, n1 * cs + n0 * sn
        return stack(r0[0], r0[1], r1[0], r1[1])
      n0, n1 = normed[0], normed[1]
      r0, r1 = n0 * cs - n1 * sn, n1 * cs + n0 * sn
      return stack(r0, r1, normed[2], normed[3])

    for b in loop(n_chunks):
      d0 = b * 4
      wb = var()
      with when(h < h_q): wb.set(qn_l1[d0 : d0 + 4].unpack_dst() + 1.0)
      with otherwise(): wb.set(kn_l1[d0 : d0 + 4].unpack_dst() + 1.0)
      normed = var(x_l1[b].unpack_dst() * inv_l1.unpack_dst() * wb)
      if n_chunks == 1: normed.set(apply_rope(normed))
      else:
        with when(b == 0): normed.set(apply_rope(normed))
      out[h, b] = normed.pack(dtypes.bf16)
    return out

  return qk_centered_partial_rope


@functools.cache
def make_kv_cache_append(h_q: int = H_Q, h_kv: int = H_KV, hd_t: int = HD_T):
  """O(1) sparse in-place KV cache row append at `(pos // 16, pos % 16)`."""
  nqk = h_q + h_kv
  n_chunks = hd_t // 4
  qkvg_blk = (2 * h_q + 2 * h_kv) * n_chunks
  assert hd_t % 4 == 0

  @kernel(cores=h_kv)
  def kv_cache_append(
    k_cache: dram(("max_blk", h_kv, n_chunks, 4, 16, 16), dtypes.bf16),
    v_cache: dram(("max_blk", h_kv, n_chunks, 4, 16, 16), dtypes.bf16),
    qk_rot: dram((nqk, n_chunks, 4, 1, 16), dtypes.bf16),
    qkvg: dram((qkvg_blk, 4, 1, 16), dtypes.f32),
    row_mask_tab: dram((16, 16, 16), dtypes.f32),
    pos: dtypes.i32[0:MAX_MODEL_CTX],
  ):
    k_out = k_cache
    v_out = v_cache
    kv = core.id
    blk = (pos // 16).clamp(0, k_cache.shape[0] - 1)
    m_l1 = row_mask_tab[pos % 16].multicast(to=core.all)
    k_new_l1 = qk_rot[h_q + kv].read()
    v_b0 = (2 * h_q + h_kv + kv) * n_chunks
    v_new_l1 = qkvg[v_b0 : v_b0 + n_chunks].read()
    for dc in loop(n_chunks):
      m = m_l1.unpack_dst()
      kn = k_new_l1[dc].unpack_dst().bcast(row=0)
      k_old = k_cache[blk, kv, dc].read().unpack_dst()
      k_out[blk, kv, dc] = (k_old * (1.0 - m) + kn * m).pack(dtypes.bf16)

      vn = v_new_l1[dc].unpack_dst().bcast(row=0)
      v_old = v_cache[blk, kv, dc].read().unpack_dst()
      v_out[blk, kv, dc] = (v_old * (1.0 - m) + vn * m).pack(dtypes.bf16)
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
    qk_rot: dram((nqk, n_chunks, 4, 1, 16), dtypes.bf16),
    qkvg: dram((qkvg_blk, 4, 1, 16), dtypes.f32),
    k_cache: dram(("max_blk", h_kv, n_chunks, 4, 16, 16), dtypes.bf16),
    v_cache: dram(("max_blk", h_kv, n_chunks, 4, 16, 16), dtypes.bf16),
    mask_tab: dram((17, 1, 16), dtypes.f32),
    pos: dtypes.i32[0:MAX_MODEL_CTX],
  ):
    max_blk = k_cache.shape[0]
    out = dram.empty((h_q * n_chunks, 4, 1, 16), dtypes.bf16)
    qh = core.id // n_chunks
    dc = core.id % n_chunks
    kv = qh // gqa
    qb = qk_rot[qh].read()
    mask_l1 = mask_tab.multicast(to=core.all)

    n_blk = (pos // 16 + 1).clamp(1, max_blk) if dynamic_blocks else max_blk
    m, l, o = full((1, 16), -1e30), zeros((1, 16)), zeros((4, 1, 16))
    for blk in loop(n_blk):
      kb = k_cache[blk, kv].read(depth=2)
      dot = zeros((1, 16))
      for d in loop(hd_t): dot.mvmul(qb[d // 4, d % 4].unpack_b(), kb[d // 4, d % 4].unpack_a(T=True), fidelity=2)
      rem = (pos + 1 - blk * 16).clamp(0, 16)
      s = dot * (hd ** -0.5) + mask_l1[rem].unpack_dst()
      peak = maximum(m, s.max(over=cols))
      alpha, prob = exp(m - peak), exp(s - peak)
      m.set(peak)
      l.set(l * alpha + prob.sum(over=cols))
      pb = prob.pack(dtypes.bf16).unpack_b()
      vb = v_cache[blk, kv, dc].read(depth=2)
      o *= alpha
      o.mvmul(pb, vb.unpack_a(), fidelity=2)
    g_l1 = qkvg[(h_q + qh) * n_chunks + dc].read()
    out[core.id] = ((o / l) * sigmoid(g_l1.unpack_dst())).pack(dtypes.bf16)
    return out

  return gqa_gated_attend


# =============================================================================
# v4 Functional SSA Kernels: Gated DeltaNet (Conv4, State Recurrence, Gated RMS)
# =============================================================================

@functools.cache
def make_gdn_conv4_decode(cores: int = 80):
  """Causal 4-tap depthwise conv1d + SiLU with an in-place convolution state update."""
  @kernel(cores=cores)
  def gdn_conv4_decode(
    qkvz: dram(("qkvz_blk", 4, 1, 16), dtypes.f32),
    conv_state: dram((3, "conv_blk", 4, 1, 16), dtypes.f32),
    conv_w: dram(("conv_blk", 4, 4, 1, 16), dtypes.f32),
  ):
    conv_blk = conv_state.shape[1]
    y_out = dram.empty((conv_blk, 4, 1, 16), dtypes.f32)
    st_out = conv_state
    for blk in shard(conv_blk):
      s0 = conv_state[0, blk].read()
      s1 = conv_state[1, blk].read()
      s2 = conv_state[2, blk].read()
      c = qkvz[blk].read()
      w = conv_w[blk].read()
      y = (
        s0.unpack_dst() * w[0].unpack_dst()
        + s1.unpack_dst() * w[1].unpack_dst()
        + s2.unpack_dst() * w[2].unpack_dst()
        + c.unpack_dst() * w[3].unpack_dst()
      )
      y_out[blk] = silu(y).pack()
      # Pass through Dst so MATH consumes s0 before NCRISC overwrites conv_state[0, blk]
      st_out[0, blk] = s1.unpack_dst().pack()
      st_out[1, blk] = s2.unpack_dst().pack()
      st_out[2, blk] = c.unpack_dst().pack()
    return y_out, st_out

  return gdn_conv4_decode


@functools.cache
def make_gdn_state_decode(kh: int = KH, vh: int = VH, kd_t: int = KD_T, vd_t: int = VD_T):
  """GDN recurrent step with single-pass double-buffered DRAM state read + an in-place state update."""
  assert kd_t % 4 == 0 and vd_t % 4 == 0
  rep = vh // kh
  kd = kd_t * 16
  kd_blk, vd_blk = kd_t // 4, vd_t // 4
  k_off_blk = kh * kd_blk
  v_off_blk = 2 * k_off_blk
  conv_blk = v_off_blk + vh * vd_blk

  @kernel(cores=vh)
  def gdn_state_decode(
    S: dram((vh, vd_t, kd_t, 16, 16), dtypes.f32),
    qkv: dram((conv_blk, 4, 1, 16), dtypes.f32),
    ba: dram((2, 4, 1, 16), dtypes.f32),
    A_neg: dram((4, 1, 16), dtypes.f32),
    dt_bias: dram((4, 1, 16), dtypes.f32),
    lane_mask_tab: dram((16, 1, 16), dtypes.f32),
  ):
    S_out = S
    o_out = dram.empty((vh, vd_t, 1, 16), dtypes.f32)
    h = core.id
    kh_i = h // rep
    h_blk, h_mod = h // 16, h % 16

    ba_l1 = ba.multicast(to=core.all)
    aneg_l1 = A_neg.multicast(to=core.all)
    dt_l1 = dt_bias.multicast(to=core.all)
    lm_l1 = lane_mask_tab.multicast(to=core.all)

    qb0 = kh_i * kd_blk
    kb0 = k_off_blk + qb0
    q_l1 = qkv[qb0 : qb0 + kd_blk].read()
    k_l1 = qkv[kb0 : kb0 + kd_blk].read()
    q_ss = zeros((1, 16))
    for b in loop(kd_blk): q_ss += (q_l1[b].unpack_dst() * q_l1[b].unpack_dst()).sum()
    k_ss = zeros((1, 16))
    for b in loop(kd_blk): k_ss += (k_l1[b].unpack_dst() * k_l1[b].unpack_dst()).sum()
    q_inv_l1 = (rsqrt(q_ss + EPS) * (kd ** -0.5)).pack()
    k_inv_l1 = rsqrt(k_ss + EPS).pack()

    lm = lm_l1[h_mod].unpack_dst()
    b_v = (ba_l1[0, h_blk].unpack_dst() * lm).sum()
    a_v = (ba_l1[1, h_blk].unpack_dst() * lm).sum()
    aneg_v = (aneg_l1[h_blk].unpack_dst() * lm).sum()
    dt_v = (dt_l1[h_blk].unpack_dst() * lm).sum()
    decay_l1 = exp(aneg_v * softplus(a_v + dt_v)).bcast(row=0).pack()
    beta_l1 = sigmoid(b_v).bcast(row=0).pack()

    vb0 = v_off_blk + h * vd_blk
    v_l1 = qkv[vb0 : vb0 + vd_blk].read()

    for vi in loop(vd_t):
      st_l1 = S[h, vi].read(depth=2)

      vp = zeros((16, 16))
      for ki in loop(kd_t):
        st = st_l1[ki].unpack_dst() * decay_l1.unpack_dst()
        kn = (k_l1[ki // 4, ki % 4].unpack_dst() * k_inv_l1.unpack_dst()).bcast(row=0)
        vp += (st * kn).sum(over=cols)
      v_bcast = v_l1[vi // 4, vi % 4].unpack_dst().bcast(row=0).pack()
      delta_l1 = (beta_l1.unpack_dst() * (v_bcast.unpack_dst(T=True) - vp)).pack()

      for ki in loop(kd_t):
        st = st_l1[ki].unpack_dst() * decay_l1.unpack_dst()
        kn = (k_l1[ki // 4, ki % 4].unpack_dst() * k_inv_l1.unpack_dst()).bcast(row=0)
        S_out[h, vi, ki] = (st + delta_l1.unpack_dst() * kn).pack()

      o = zeros((16, 16))
      for ki in loop(kd_t):
        st = st_l1[ki].unpack_dst() * decay_l1.unpack_dst()
        kn = (k_l1[ki // 4, ki % 4].unpack_dst() * k_inv_l1.unpack_dst()).bcast(row=0)
        qn = (q_l1[ki // 4, ki % 4].unpack_dst() * q_inv_l1.unpack_dst()).bcast(row=0)
        o += ((st + delta_l1.unpack_dst() * kn) * qn).sum(over=cols)
      o_out[h, vi] = (o.pack().unpack_dst(T=True).sum(over=rows) * (1.0 / 16.0)).pack()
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
  def gdn_gated_rms(o_raw: dram((vh, vd_t, 1, 16), dtypes.f32), qkvz: dram((qkvz_blk, 4, 1, 16), dtypes.f32), gdn_norm: dram((vd_t, 1, 16), dtypes.f32)):
    out = dram.empty((vh * vd_blk, 4, 1, 16), dtypes.bf16)
    h = core.id
    nw_l1 = gdn_norm.multicast(to=core.all)
    o_l1 = o_raw[h].read()
    zb0 = z_off_blk + h * vd_blk
    z_l1 = qkvz[zb0 : zb0 + vd_blk].read()
    ss = zeros((1, 16))
    for vi in loop(vd_t): ss += (o_l1[vi].unpack_dst() * o_l1[vi].unpack_dst()).sum()
    inv_l1 = rsqrt(ss * (1.0 / vd) + EPS).pack()
    for blk in loop(vd_blk):
      v0 = blk * 4
      ov = o_l1[v0 : v0 + 4].unpack_dst() * inv_l1.unpack_dst() * nw_l1[v0 : v0 + 4].unpack_dst()
      out[h * vd_blk + blk] = (ov * silu(z_l1[blk].unpack_dst())).pack(dtypes.bf16)
    return out

  return gdn_gated_rms


__all__ = [
  "CORES", "D", "DT", "D_BLK", "INTER", "INTER_T", "INTER_BLK", "VOCAB", "VOCAB_BLK",
  "HALF_VOCAB", "HALF_VOCAB_BLK", "N_LAYERS", "EPS", "H_Q", "H_KV", "GQA", "HD", "HD_T",
  "ROPE_DIM", "ROPE_HALF_T", "ROPE_THETA", "MAX_MODEL_CTX", "KH", "VH", "GDN_REP", "KD", "VD",
  "KD_T", "VD_T", "CONV_K", "CONV_DIM", "CONV_T", "CONV_BLK", "WEIGHTS_ROOT", "DEFAULT_WEIGHTS",
  "is_full_attn", "softplus", "dequant_n64_k16",
  "rope_tables", "causal_mask_table", "row_select_table", "lane_select_table",
  "make_embed_token", "make_centered_rmsnorm", "make_gemv", "make_gemv_res", "make_ba_proj",
  "make_swiglu_gu", "make_qk_centered_partial_rope", "make_kv_cache_append", "make_gqa_gated_attend",
  "make_gdn_conv4_decode", "make_gdn_state_decode", "make_gdn_gated_rms", "zero_tiles",
]
