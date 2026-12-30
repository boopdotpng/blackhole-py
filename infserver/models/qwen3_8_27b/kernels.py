"""Qwen 3.8 27B (Qwen3.5 hybrid Gated DeltaNet + Full Attention) constants, tables, and worker graph kernels."""
import functools
import numpy as np
import tinybh as bh
from tinybh import dtypes
from tinybh.runtime import P150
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
  return (x > 20.).where(x, (1. + x.exp()).log())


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


@functools.cache
def make_embed_token(half_vocab: int = HALF_VOCAB, d_blk: int = D_BLK, cores: int = 20):
  """Look up a token in either half of the BF16 embedding table and initialize the FP32 residual."""
  assert d_blk % cores == 0
  per = d_blk // cores

  @bh.kernel(cores=cores)
  def embed_token(g, embed_lo, embed_hi, h):
    tok = g.param("tok", 0, 2 * half_vocab)
    b0 = g.core.id * per
    for table, t, hit in ((embed_lo, tok, tok < half_vocab), (embed_hi, tok - half_vocab, tok >= half_vocab)):
      with g.when(hit):
        raw = table[t.clamp(0, half_vocab - 1), b0:b0 + per].read()
        for i in g.loop(per): h[b0 + i] = raw[i]
    return h

  return embed_token


@functools.cache
def make_centered_rmsnorm(d_blk: int = D_BLK, cores: int = 20):
  """Accumulate four faces at a time before the lane reduction. Only the root reads the gathered partials."""
  assert d_blk % cores == 0
  per = d_blk // cores

  @bh.kernel(cores=cores)
  def centered_rmsnorm(g, x, w):
    out = g.dram(x, dtypes.bf16)
    c = g.core.id
    b0 = c * per
    xl, wl = x[b0:b0 + per].read(), w[b0:b0 + per].read()
    for i, s in g.loop(per, carry=dict(ss=bh.zeros((4, 1, 16)))): s.next(ss=s.ss + xl[i] * xl[i])
    sums = s.ss.sum().pack().gather(root=(0, 0), at=c, count=cores)
    inv = g.l1((1, 16))
    with g.when(c == 0):
      for j, s in g.loop(cores, carry=dict(acc=bh.zeros((1, 16)))): s.next(acc=s.acc + sums[j])
      inv[...] = (s.acc * (1.0 / (d_blk * 64)) + EPS).rsqrt()
    scale = inv.mcast()
    for i in g.loop(per): out[b0 + i] = xl[i] * scale * (wl[i] + 1.)
    return out

  return centered_rmsnorm


def _gemv(g, x, weights, slab, fidelity):
  """Stream K slabs of four-face columns into one 64-wide accumulator."""
  k = weights.shape[0]
  assert k == x.shape[0] and k % slab == 0
  for s, acc in g.loop(k // slab, carry=dict(y=bh.zeros((4, 1, 16)))):
    w = weights[s * slab:s * slab + slab].read(depth=3)
    for i, inner in g.loop(slab, carry=acc.result):
      inner.next(y=inner.y + x[s * slab + i].matmul(w[i], fidelity=fidelity))
    acc.next(**inner.result)
  return acc.y


@functools.cache
def make_gemv(cores: int = CORES, slab: int = 16, fidelity: int | None = 2):
  """Read X once over the whole grid, then project a worker's range of output columns."""
  @bh.kernel(cores=cores)
  def gemv(g, x, weights):
    out = g.dram((weights.shape[0], 4, 1, 16))
    xl = x.view(-1, 1, 16).mcast()
    for j in g.shard(weights.shape[0]): out[j] = _gemv(g, xl, weights[j], slab, fidelity)
    return out

  return gemv


@functools.cache
def make_gemv_res(cores: int = D_BLK, slab: int = 16, fidelity: int | None = 2, tp: int = 1):
  """Add the projection to the residual in place, after exchanging the partials on TP=2."""
  assert tp in (1, 2)

  @bh.kernel(cores=cores)
  def gemv_res(g, x, weights, res):
    assert weights.shape[0] == res.shape[0] == cores
    c = g.core.id
    acc = _gemv(g, x.view(-1, 1, 16).mcast(), weights[c], slab, fidelity)
    if tp == 2:
      local = acc.pack()
      acc = local + local.exchange()
    res[c] = acc + res[c].read()
    return res

  return gemv_res


@functools.cache
def make_ba_proj(dt: int = DT, k_splits: int = 10, slab: int = 16):
  """Split the narrow GDN gate projections across K and reduce each column at its own root."""
  assert dt % k_splits == 0 and dt // k_splits % slab == 0
  per = dt // k_splits

  @bh.kernel(cores=2 * k_splits)
  def ba_proj(g, x, weights):
    out = g.dram((2, 4, 1, 16))
    b, k = g.core.id // k_splits, g.core.id % k_splits
    start = k * per
    x_slice = x.view(-1, 1, 16)[start:start + per]
    xl = x_slice.mcast(to=g.core.row) if k_splits == g.core.grid.rows else x_slice.read()
    part = _gemv(g, xl, weights[b, start:start + per], slab, None)
    root = b * k_splits
    pieces = part.pack().gather(root=(root // g.core.grid.rows, root % g.core.grid.rows), at=k, count=k_splits)
    with g.when(k == 0):
      for i, s in g.loop(k_splits, carry=dict(acc=bh.zeros(pieces.shape[1:]))): s.next(acc=s.acc + pieces[i])
      out[b] = s.acc
    return out

  return ba_proj


@functools.cache
def make_swiglu_gu(cores: int = 136, slab: int = 16):
  """SwiGLU with one SrcB load shared by the gate and up products."""
  @bh.kernel(cores=cores)
  def swiglu_gu(g, x, weights):
    nb, _, k = weights.shape[:3]
    assert k == x.shape[0] * 4 and k % slab == 0
    out = g.dram((nb, 4, 1, 16), dtypes.bf16)
    xl = x.view(k, 1, 16).mcast()
    for j in g.shard(nb):
      zero = bh.zeros((4, 1, 16))
      for s, acc in g.loop(k // slab, carry=dict(gate=zero, up=zero)):
        wg, wu = (weights[j, p, s * slab:s * slab + slab].read(depth=3) for p in (0, 1))
        for i, inner in g.loop(slab, carry=acc.result):
          v = xl[s * slab + i]
          inner.next(gate=inner.gate + v.matmul(wg[i], fidelity=1), up=inner.up + v.matmul(wu[i], fidelity=1))
        acc.next(**inner.result)
      out[j] = acc.gate.silu() * acc.up
    return out

  return swiglu_gu


@functools.cache
def make_qk_centered_partial_rope(h_q: int = H_Q, h_kv: int = H_KV, hd_t: int = HD_T, rope_half_t: int = ROPE_HALF_T):
  """Normalize each Q/K head and rotate the first 32 or 64 elements."""
  assert hd_t % 4 == 0 and rope_half_t in (1, 2)
  chunks = hd_t // 4

  @bh.kernel(cores=h_q + h_kv)
  def qk_centered_partial_rope(g, qkvg, q_norm, k_norm, cos_tab, sin_tab):
    out = g.dram((h_q + h_kv, chunks, 4, 1, 16), dtypes.bf16)
    h, pos = g.core.id, g.param("pos", 0, cos_tab.shape[0])
    start = (h < h_q).where(h, h_q + h) * chunks
    qn, kn = q_norm.mcast(), k_norm.mcast()
    cs, sn = cos_tab[pos].mcast(), sin_tab[pos].mcast()
    x = qkvg[start:start + chunks].read()
    for i, s in g.loop(chunks, carry=dict(ss=bh.zeros((4, 1, 16)))): s.next(ss=s.ss + x[i] * x[i])
    inv = (s.ss.sum() * (1. / (16 * hd_t)) + EPS).rsqrt()

    def normed(b):
      d = b * 4
      w = (h < h_q).where(qn[d:d + 4], kn[d:d + 4])
      return x[b] * inv * (w + 1.)

    v = normed(0)
    u0, u1 = v[:rope_half_t], v[rope_half_t:2 * rope_half_t]
    r0, r1 = u0 * cs - u1 * sn, u1 * cs + u0 * sn
    out[h, 0] = bh.stack(*r0, *r1, *(v[2:] if rope_half_t == 1 else ()))
    if chunks > 1:
      for b in g.loop(chunks - 1): out[h, b + 1] = normed(b + 1)
    return out

  return qk_centered_partial_rope


@functools.cache
def make_kv_cache_append(h_q: int = H_Q, h_kv: int = H_KV, hd_t: int = HD_T):
  """Give each worker one cache face so it writes just the selected 32-byte BF16 row."""
  assert hd_t % 4 == 0

  @bh.kernel(cores=h_kv * hd_t)
  def kv_cache_append(g, k_cache, v_cache, qk_rot, qkvg):
    pos = g.param("pos", 0, k_cache.shape[0] * 16)
    kv, face = g.core.id // hd_t, g.core.id % hd_t
    k = qk_rot.view(-1, hd_t, 1, 16)[h_q + kv, face].read()
    v = qkvg.view(-1, hd_t, 1, 16)[2 * h_q + h_kv + kv, face].read()
    for cache, row in ((k_cache, k), (v_cache, v)):
      rows = cache.view(-1, h_kv, hd_t, 16, 1, 16)
      rows[pos // 16, kv, face, pos % 16] = row
    return k_cache, v_cache

  return kv_cache_append


@functools.cache
def make_gqa_gated_attend(h_q: int = H_Q, h_kv: int = H_KV, hd_t: int = HD_T, *, dynamic_blocks: bool = True):
  """Use one worker per short query. For long contexts, pack six Q heads and split the KV blocks six ways."""
  assert hd_t % 4 == 0 and h_q % h_kv == 0
  chunks, group = hd_t // 4, h_q // h_kv
  rows = P150.rows
  workers = ((h_kv * chunks + rows - 1) // rows) * rows * group  # Whole columns for the row multicasts.
  split = group == GQA and workers <= CORES

  @bh.kernel(cores=workers if split else h_q * chunks)
  def gqa_gated_attend(g, qk_rot, qkvg, k_cache, v_cache):
    blocks = k_cache.shape[0]
    pos = g.param("pos", 0, blocks * 16)
    n = pos // 16 + 1 if dynamic_blocks else blocks
    out = g.dram((h_q * chunks, 4, 1, 16), dtypes.bf16)
    cid = g.core.id

    def attend(q, kv, j, part=0, step=1):
      shape = q.shape[-2:]
      initial = dict(m=bh.full(shape, -1e30), l=bh.zeros(shape), o=bh.zeros((4, *shape)))
      for t, c in g.loop((n + step - 1 - part) // step, carry=initial):
        block = (part + t * step).clamp(0, blocks - 1)
        k = k_cache[block, kv].read(depth=2).view(hd_t, 16, 16)
        for d, ds in g.loop(hd_t, carry=dict(dot=bh.zeros(shape))): ds.next(dot=ds.dot + q[d].matmul(k[d], T=True, fidelity=2))
        dot = ds.dot
        s = (bh.splat(pos - block * 16, shape) >= bh.lane_col()).where(dot * (16 * hd_t) ** -0.5, -1e30)
        peak = c.m.maximum(s.max(over=bh.cols))
        alpha, prob = (c.m - peak).exp(), (s - peak).exp()
        v = v_cache[block, kv, j].read(depth=2)
        o = c.o * alpha + prob.pack(dtypes.bf16).matmul(v, fidelity=2)
        c.next(m=peak, l=c.l * alpha + prob.sum(over=bh.cols), o=o)
      return c

    if not split:
      h, j = cid // chunks, cid % chunks
      c = attend(qk_rot[h].read().view(hd_t, 1, 16), h // group, j)
      gate = qkvg[(h_q + h) * chunks + j].read()
      out[cid] = c.o / c.l * gate.sigmoid()
      return out

    # Six workers on a row share a KV head and one output chunk.
    # Keep collectives uniform across all active rows; guard only the final DRAM store.
    rank = g.core.x // group * rows + g.core.y
    part = g.core.x % group
    peers = g.rect(g.core.x // group * group, g.core.y, group, 1)
    rank_c = rank.clamp(0, h_kv * chunks - 1)
    kv, j = rank_c // chunks, rank_c % chunks
    h = kv * group
    y = g.l1((4, 1, 16))
    with g.when(n <= 8):
      c = attend(qk_rot[h + part].read().view(hd_t, 1, 16), kv, j)
      y[...] = c.o / c.l
    with g.otherwise():
      raw = qk_rot[h:h + group].read().view(group, hd_t, 1, 16)
      # The FPU consumes eight rows. Only the first six are read back after the softmax merge.
      q = g.l1((hd_t, 8, 1, 16), dtypes.bf16)
      for d in g.loop(hd_t): q[d] = bh.stack(*(raw[i % group, d] for i in range(8)))
      c = attend(q.view(hd_t, 8, 16), kv, j, part, group)
      parts = bh.stack(c.m, c.l, *c.o).pack().gather(root=peers.root, at=part, count=group)
      result = g.l1((4, 8, 16))
      with g.when(part == 0):
        for a, s in g.loop(group, carry=dict(peak=bh.full((8, 16), float("-inf")))): s.next(peak=s.peak.maximum(parts[a, 0]))
        for b, r in g.loop(group, carry=dict(den=bh.zeros((8, 16)), num=bh.zeros((4, 8, 16)))):
          scale = (parts[b, 0] - s.peak).exp()
          r.next(den=r.den + parts[b, 1] * scale, num=r.num + parts[b, 2:] * scale)
        result[...] = r.num / r.den
      merged = result.mcast(to=peers).view(4, 8, 1, 16)
      y[...] = bh.stack(*(merged[i, part] for i in range(4)))
    with g.when(rank < h_kv * chunks):
      gate = qkvg[(h_q + h + part) * chunks + j].read()
      out[(h + part) * chunks + j] = y * gate.sigmoid()
    return out

  return gqa_gated_attend


@functools.cache
def make_gdn_conv4_decode(cores: int = 80):
  """Batch adjacent blocks for DMA and evaluate one face at a time to keep all four taps in Dst."""
  @bh.kernel(cores=cores)
  def gdn_conv4_decode(g, qkvz, state, weights):
    out = g.dram(state[0])
    width = 2 if state.shape[1] % (2 * cores) == 0 else 1
    for b in g.shard(state.shape[1] // width):
      span = slice(b * width, b * width + width)
      prev = [state[i, span].read() for i in range(3)]
      cur, w = qkvz[span].read(), weights[span].read()
      y = g.l1((width, 4, 1, 16))
      for j in g.loop(width):
        for i in g.loop(4): y[j, i] = sum(x[j, i] * w[j, t, i] for t, x in enumerate((*prev, cur))).silu()
      out[span] = y
      state[0, span], state[1, span], state[2, span] = prev[1], prev[2], cur
    return out, state

  return gdn_conv4_decode


def _gated_rms(g, out, h, o, z, w):
  chunks = o.shape[0] // 4
  o = o.view(chunks, 4, 1, 16)
  w = w.view(chunks, 4, 1, 16)
  for i, s in g.loop(chunks, carry=dict(ss=bh.zeros((4, 1, 16)))): s.next(ss=s.ss + o[i] * o[i])
  inv = (s.ss.sum() * (1. / (64 * chunks)) + EPS).rsqrt()
  for j in g.loop(chunks):
    out[h * chunks + j] = o[j] * inv * w[j] * z[j].silu()


@functools.cache
def make_gdn_state_decode(kh: int = KH, vh: int = VH, kd_t: int = KD_T, vd_t: int = VD_T):
  """Split V rows across workers. Update the state and project onto Q before gathering for gated RMSNorm."""
  assert kd_t % 4 == 0 and vd_t % 4 == 0 and vh % kh == 0
  kd_blk, vd_blk = kd_t // 4, vd_t // 4
  v0 = 2 * kh * kd_blk
  parts = next(n for n in (4, 2, 1) if n * vh <= CORES)
  per = vd_t // parts

  @bh.kernel(cores=vh * parts)
  def gdn_state_decode(g, state, qkv, ba, a_neg, dt_bias, qkvz=None, gdn_norm=None):
    if (qkvz is None) != (gdn_norm is None): raise ValueError("gated RMSNorm requires both qkvz and gdn_norm")
    h, part = g.core.id // parts, g.core.id % parts
    head = h // (vh // kh)
    ba, a_neg, dt_bias = ba.mcast(), a_neg.mcast(), dt_bias.mcast()
    lane, tile = bh.splat(h % 16) == bh.lane_col(), h // 16
    b, a, neg, dt = (lane.where(x, 0.).sum() for x in (ba[0, tile], ba[1, tile], a_neg[tile], dt_bias[tile]))
    decay = (neg * softplus(a + dt)).exp().bcast(row=0)
    beta = b.sigmoid().bcast(row=0)

    def normalize(start, scale):
      x = qkv[start:start + kd_blk].read()
      for i, s in g.loop(kd_blk, carry=dict(ss=bh.zeros((4, 1, 16)))): s.next(ss=s.ss + x[i] * x[i])
      inv = (s.ss.sum() + EPS).rsqrt() * scale
      buf = g.l1((kd_blk, 4, 16, 16))
      for j in g.loop(kd_blk): buf[j] = (x[j] * inv).bcast(row=0)
      return buf.view(kd_t // 2, 2, 16, 16)

    q = normalize(head * kd_blk, (kd_t * 16) ** -0.5)
    k = normalize((kh + head) * kd_blk, 1.)
    start = v0 + h * vd_blk
    v = qkv[start:start + vd_blk].read().view(vd_t, 1, 16).bcast(row=0).pack()
    fused = gdn_norm is not None
    out = g.dram((vh * vd_blk, 4, 1, 16), dtypes.bf16) if fused else g.dram((vh, vd_t, 1, 16))
    if fused: w = gdn_norm.mcast()
    rows = g.l1((per, 1, 16)) if fused else out[h, part * per:part * per + per]
    for i in g.loop(per):
      r = part * per + i
      old = state[h, r].read(depth=2).view(kd_t // 2, 2, 16, 16)
      for j, s in g.loop(kd_t // 2, carry=dict(acc=bh.zeros((2, 16, 16)))): s.next(acc=s.acc + old[j] * k[j])
      pred = sum(s.acc).sum(over=bh.cols)
      delta = beta * (v[r].T - pred * decay)
      for j, c in g.loop(kd_t // 2, carry=dict(o=bh.zeros((2, 16, 16)))):
        new = old[j] * decay + delta * k[j]
        state[h, r, j * 2:j * 2 + 2] = new.pack(depth=2)
        c.next(o=c.o + new * q[j])
      rows[i] = sum(c.o).sum(over=bh.cols).pack().T.sum(over=bh.rows) * (1. / 16.)
    if fused:
      root = h * parts
      z0 = v0 + (vh + h) * vd_blk
      if parts > 1:
        rows = rows.gather(root=(root // g.core.grid.rows, root % g.core.grid.rows), at=part, count=parts).view(vd_t, 1, 16)
      with g.when(part == 0): _gated_rms(g, out, h, rows, qkvz[z0:z0 + vd_blk].read(), w)
    return state, out

  return gdn_state_decode


@functools.cache
def make_gdn_gated_rms(vh: int = VH, vd_t: int = VD_T, z_off_blk: int = CONV_BLK):
  """Standalone gated RMSNorm for an already computed GDN output."""
  assert vd_t % 4 == 0
  chunks = vd_t // 4

  @bh.kernel(cores=vh)
  def gdn_gated_rms(g, o_raw, qkvz, gdn_norm):
    out = g.dram((vh * chunks, 4, 1, 16), dtypes.bf16)
    h = g.core.id
    z0 = z_off_blk + h * chunks
    _gated_rms(g, out, h, o_raw[h].read(), qkvz[z0:z0 + chunks].read(), gdn_norm.mcast())
    return out

  return gdn_gated_rms


__all__ = [
  "CORES", "D", "DT", "D_BLK", "INTER", "INTER_T", "INTER_BLK", "VOCAB", "VOCAB_BLK",
  "HALF_VOCAB", "HALF_VOCAB_BLK", "N_LAYERS", "EPS", "H_Q", "H_KV", "GQA", "HD", "HD_T",
  "ROPE_DIM", "ROPE_HALF_T", "ROPE_THETA", "MAX_MODEL_CTX", "KH", "VH", "GDN_REP", "KD", "VD",
  "KD_T", "VD_T", "CONV_K", "CONV_DIM", "CONV_T", "CONV_BLK", "WEIGHTS_ROOT", "DEFAULT_WEIGHTS",
  "is_full_attn", "softplus", "dequant_n64_k16",
  "rope_tables",
  "make_embed_token", "make_centered_rmsnorm", "make_gemv", "make_gemv_res", "make_ba_proj",
  "make_swiglu_gu", "make_qk_centered_partial_rope", "make_kv_cache_append", "make_gqa_gated_attend",
  "make_gdn_conv4_decode", "make_gdn_state_decode", "make_gdn_gated_rms", "zero_tiles",
]
