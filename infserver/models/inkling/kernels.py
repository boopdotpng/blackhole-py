"""Inkling 2 Mini (looped MoE transformer) constants, layout helpers, and v4 SSA kernels."""
import functools
import math
from types import SimpleNamespace
from tinybh import ( cols, core, dram, dtypes, exp, full, l1, lane, loop, maximum, minimum, otherwise, rsqrt, shard, sigmoid,
  stack, tanh, var, when, where, zeros,
)
from tinybh.compiler.dsl import kernel
from tinybh.helpers import round_up
from infserver.models.common import CORES, WEIGHTS_DIR, zero_tiles

WIDTH, NT = 2304, 9
N_CHUNKS = 36  # 36 * 4 = 144 rows of 16 = 2304
WEIGHTS = WEIGHTS_DIR / "inkling-2-mini"


def qkv_layout(tp: int = 1) -> SimpleNamespace:
  """Fused q/gate/k/v/r/sink(/dyn) output layout in blocks of 32 floats (two FP32 rows per GEMV job).
  Ordering q, gate, k, v first keeps q, gate, k, v 8-row (128-element) aligned for both tp=1 and tp=2."""
  hq, hkv = 24 // tp, 8 // tp
  b_gate = 4 * hq
  b_k = b_gate + 4 * hq
  b_v = b_k + 4 * hkv
  b_r = b_v + 4 * hkv
  b_sink = b_r + hq // 2
  b_kdyn, b_vdyn = b_sink + 1, b_sink + 2
  n_blocks = (b_sink + 1, b_vdyn + 1)               # (269, 271) for tp=1; (135, 137) for tp=2
  buf_blocks = round_up(n_blocks[1], 4)             # 272 for tp=1; 140 for tp=2
  return SimpleNamespace(
    tp=tp, hq=hq, hkv=hkv, blocks=n_blocks, buf_blocks=buf_blocks, t8=buf_blocks // 4,
    k_t8=2 * hq, k_row=b_k * 2, r_row=b_r * 2, sink_row=b_sink * 2, dyn_row=b_kdyn * 2,
    b_gate=b_gate, b_k=b_k, b_v=b_v, b_r=b_r, b_sink=b_sink, b_kdyn=b_kdyn, b_vdyn=b_vdyn,
    inputs=((0, 0), (b_k, 1), (b_v, 2), (b_r, 0), (b_kdyn, 1), (b_vdyn, 2)),
  )


_L1 = qkv_layout(1)
QKV_BLOCKS = _L1.blocks
QKV_K_ROW, QKV_R_ROW, QKV_SINK_ROW, QKV_DYN_ROW = _L1.k_row, _L1.r_row, _L1.sink_row, _L1.dyn_row


# =============================================================================
# Functional v4 SSA Helpers
# =============================================================================

def _select_src(i, pairs):
  return functools.reduce(lambda x, r: where(i >= r[0], r[1], x), pairs[1:], pairs[0][1])


def _fast_core_id():
  """Bottom-rows-first worker order (rows 8..9 sit closer to GDDR6 NoC0 DRAM banks)."""
  cx, cy = core.x, core.y
  return where(cy >= 8, (9 - cy) * 13 + cx, 26 + (7 - cy) * 14 + cx)


def _float_const_from_bits(v, n_bits: int):
  """Materialize a small nonnegative RV32 scalar `v` in [0, 2^n_bits) as a broadcast FP32 Dst row."""
  d = zeros((1, 16))
  for bit in range(n_bits):
    with when((v >> bit) & 1): d += float(1 << bit)
  return d


def _at_lane(i, v):
  """`v` in the lane whose index equals the FP32 row `i`, zero in every other lane."""
  return where(lane().cast(dtypes.f32) == i, v, 0.0)


def _inv_rms_chunks(vec_l1):
  """Compute 1 / sqrt(mean(x^2) + 1e-6) over an FP32 vector in L1 (<= 6 Dst faces)."""
  ss = zeros((1, 16))
  for c in loop(N_CHUNKS): ss += ((v := vec_l1[c].unpack_dst()) * v).sum()
  return rsqrt(ss * (1.0 / WIDTH) + 1e-6)


def _mix_weights(streams_l1, query_l1, n_s: int):
  """Exact AttnRes depth-attention weights `softmax(q . rms(s_i) / sqrt(D)) * inv_rms(s_i)` in L1."""
  scores_row, inv_row = zeros((1, 16)), zeros((1, 16))
  for i in loop(n_s):
    ss, dot = zeros((1, 16)), zeros((1, 16))
    for c in loop(N_CHUNKS):
      for lo, hi in ((0, 2), (2, 4)):
        x = streams_l1[i, c, lo:hi].unpack_dst()
        ss += (x * x).sum()
        dot += (x * query_l1[c, lo:hi].unpack_dst()).sum()
    r = rsqrt(ss * (1.0 / WIDTH) + 1e-6)
    sc = dot * r * (1.0 / math.sqrt(WIDTH))
    i_f = _float_const_from_bits(i, 3)
    scores_row += _at_lane(i_f, sc)
    inv_row += _at_lane(i_f, r)
  scores_m = where(lane() < n_s, scores_row, -1e30)
  mx = scores_m.max(over=cols)
  ex = where(lane() < n_s, exp(scores_m - mx), 0.0)
  return (ex / ex.sum(over=cols) * inv_row).pack()


def _mix_half(streams_l1, w_l1, n_s: int, c, lo: int, hi: int):
  return sum(streams_l1[i, c, lo:hi].unpack_dst() * w_l1.unpack_dst().bcast(col=i) for i in range(n_s))


def _mix_chunk(streams_l1, w_l1, n_s: int, c):
  lo = _mix_half(streams_l1, w_l1, n_s, c, 0, 2)
  hi = _mix_half(streams_l1, w_l1, n_s, c, 2, 4)
  return stack(lo[0], lo[1], hi[0], hi[1])


def _prepare_normed_l1(src_l1, gamma_l1, query_l1, n_s: int, n_rows: int):
  """Prepare `n_rows` RMS-normalized + gamma-scaled BF16 vectors in L1 in 36 chunks of 64 elements."""
  buf = l1.empty((n_rows, N_CHUNKS, 4, 1, 16), dtypes.bf16)
  for r in loop(n_rows):
    if query_l1 is None:
      inv_l1 = _inv_rms_chunks(src_l1[r]).pack()
      for c in loop(N_CHUNKS):
        v = src_l1[r, c].unpack_dst() * inv_l1.unpack_dst() * gamma_l1[r, c].unpack_dst()
        v.pack(round=False, to=buf[r, c])
    else:
      w_l1 = _mix_weights(src_l1, query_l1[r], n_s)
      ss = zeros((1, 16))
      for c in loop(N_CHUNKS):
        for lo, hi in ((0, 2), (2, 4)):
          v = _mix_half(src_l1, w_l1, n_s, c, lo, hi)
          ss += (v * v).sum()
      inv_l1 = rsqrt(ss * (1.0 / WIDTH) + 1e-6).pack()
      for c in loop(N_CHUNKS):
        v_lo = _mix_half(src_l1, w_l1, n_s, c, 0, 2) * inv_l1.unpack_dst() * gamma_l1[r, c, 0:2].unpack_dst()
        v_hi = _mix_half(src_l1, w_l1, n_s, c, 2, 4) * inv_l1.unpack_dst() * gamma_l1[r, c, 2:4].unpack_dst()
        stack(v_lo[0], v_lo[1], v_hi[0], v_hi[1]).pack(round=False, to=buf[r, c])
  return buf


# =============================================================================
# v4 Functional SSA Kernels
# =============================================================================

@kernel(cores=1)
def embed(table: dram(("vocab", N_CHUNKS, 4, 1, 16), dtypes.bf16), tokens: dram(("ctx", 1, 16), dtypes.i32),
          gamma: dram((N_CHUNKS, 4, 1, 16), dtypes.f32), streams: dram((9, N_CHUNKS, 4, 1, 16), dtypes.f32), pos: dtypes.i32):
  """Token embedding lookup + RMSNorm * embed_norm into streams[0] in place."""
  out = streams
  p = pos.clamp(0, tokens.shape[0] - 1)
  tok = tokens[p].read(depth=1).scalar(0, clamp=(0, table.shape[0] - 1))
  row = table[tok].read(depth=1)
  ss = zeros((1, 16))
  for c in loop(N_CHUNKS): ss += ((v := row[c].unpack_dst()) * v).sum()
  inv_l1 = rsqrt(ss * (1.0 / WIDTH) + 1e-6).pack()
  for c in loop(N_CHUNKS):
    out[0, c] = (row[c].unpack_dst() * inv_l1.unpack_dst() * gamma[c].read(depth=1).unpack_dst()).pack()
  return out


@kernel(cores=NT)
def copy_rows(streams: dram((9, NT, 16, 16), dtypes.f32), *, moves):
  """Copy AttnRes stream rows in-place between loop passes."""
  out = streams
  for a, b in moves:
    out[b, core.id] = streams[a, core.id].read(depth=1)
  return out


@kernel(cores=48)
def mix_messages(streams: dram((9, N_CHUNKS, 4, 1, 16), dtypes.f32), queries: dram((48, N_CHUNKS, 4, 1, 16), dtypes.f32),
                 messages: dram((48, N_CHUNKS, 4, 1, 16), dtypes.f32), *, row: int):
  """48-core cross-pass message mixing with hoisted core.all stream multicast."""
  out = messages
  rows_l1 = streams[row : row + 2].multicast(to=core.all)
  q_l1 = queries[core.id].read(depth=1)
  w_l1 = _mix_weights(rows_l1, q_l1, 2)
  for c in loop(N_CHUNKS):
    out[core.id, c] = _mix_chunk(rows_l1, w_l1, 2, c).pack()
  return out


@functools.cache
def controller(n: int):
  """Fused AttnRes cross-pass controller on 36*n cores (n=1 -> 36 cores, n=3 -> 108 cores)."""
  assert n in (1, 3), f"expected n in (1, 3), got {n}"

  @kernel(cores=36 * n)
  def control_fused(
    streams: dram((9, N_CHUNKS, 4, 1, 16), dtypes.f32),
    queries: dram(("qn", N_CHUNKS, 4, 1, 16), dtypes.f32),
    messages: dram((48, N_CHUNKS, 4, 1, 16), dtypes.f32),
    W_down: dram(("jobs", 8, 4, 16, 16), dtypes.bf16),
    W_fg: dram(("jobs", 2, 4, 4, 16, 16), dtypes.bf16),
    gated: dram((3, N_CHUNKS, 4, 1, 16), dtypes.f32),
    *,
    first: int,
    n_s: int,
  ):
    out = gated
    idx = core.id
    j, local = (0, idx) if n == 1 else (idx // 36, idx % 36)
    is_mix = local < 18
    partner = j * 36 + (local + 18) % 36
    partner_chunk = (local + 18) % 36
    root_cid = j * 36
    rx, ry = root_cid // 10, root_cid % 10

    rows_l1 = streams[:n_s].multicast(to=core.all)
    q_l1 = queries.multicast(to=core.all)
    msg_l1 = messages[first : first + n].multicast(to=core.all)

    q_idx = j if queries.shape[0] > 1 else 0
    w_l1 = _mix_weights(rows_l1, q_l1[q_idx], n_s)

    row_l1 = l1.empty((N_CHUNKS, 4, 1, 16), dtypes.f32)
    for c in loop(N_CHUNKS):
      v = var()
      with when(is_mix): v.set(_mix_chunk(rows_l1, w_l1, n_s, c))
      with otherwise(): v.set(msg_l1[j, c].unpack_dst())
      v.pack(to=row_l1[c])
    other = row_l1[partner_chunk].send(to=(partner // 10, partner % 10))

    inv_l1 = _inv_rms_chunks(row_l1).pack()
    c_base = (local % 18) * 2
    wt_down = W_down[idx].read(depth=1)

    down = zeros((4, 1, 16))
    for c2 in loop(2):
      xb = (row_l1[c_base + c2].unpack_dst() * inv_l1.unpack_dst()).pack(dtypes.bf16)
      for k in range(4): down.mvmul(xb[k].unpack_b(), wt_down[c2 * 4 + k].unpack_a(), fidelity=2)
    parts = down.pack().gather(root=(rx, ry), at=local, count=36)

    total = var()
    with when(local == 0):
      acc = zeros((4, 1, 16))
      for i in loop(36): acc += parts[i].unpack_dst()
      total.set(acc)
    with otherwise(): total.set(zeros((4, 1, 16)))
    reduced = total.pack(dtypes.bf16)
    if n == 1:
      hid = reduced.multicast()
    else:
      all_h = reduced.gather(root=(0, 0), at=j, count=3, when=local == 0)
      hid = all_h.multicast()[j]

    wt_fg = W_fg[idx].read(depth=1)

    def gate(i):
      acc = zeros((4, 1, 16))
      for k in loop(4): acc.mvmul(hid[k].unpack_b(), wt_fg[i, k].unpack_a(), fidelity=2)
      return tanh(acc).pack()
    f_l1, g_l1 = gate(0), gate(1)

    a, b = var(), var()
    with when(is_mix): a.set(row_l1[local].unpack_dst())
    with otherwise(): a.set(other.unpack_dst())
    a_l1 = a.pack()
    with when(is_mix): b.set(other.unpack_dst())
    with otherwise(): b.set(row_l1[local].unpack_dst())
    b_l1 = b.pack()
    t1 = ((1.0 - f_l1.unpack_dst()) * a_l1.unpack_dst()).pack()
    t2 = (g_l1.unpack_dst() * b_l1.unpack_dst()).pack()
    out[j, local] = (t1.unpack_dst() + t2.unpack_dst()).pack()
    return out

  return control_fused


@kernel(cores=CORES)
def qkv_project(
  src: dram(("s_rows", N_CHUNKS, 4, 1, 16), dtypes.f32),
  gamma: dram((3, N_CHUNKS, 4, 1, 16), dtypes.f32),
  W: dram(("n", N_CHUNKS, 4, 2, 16, 16), dtypes.bf16 | dtypes.bfp8),
  y: dram(("y_n", 2, 1, 16), dtypes.f32),
  query: dram(("q_rows", N_CHUNKS, 4, 1, 16), dtypes.f32) = None,
  *,
  x_map,
  n_s: int,
  fidelity: int = 2,
):
  """Fused AttnRes prepare + Q/Gate/K/V/R/Sink(/Dyn) GEMV."""
  out = y
  n = W.shape[0]
  n_rows = len({r for _, r in x_map})
  is_bfp = W.dtype in dtypes.bfps

  s_l1 = src[:n_s].multicast(to=core.all)
  g_l1 = gamma[:n_rows].multicast(to=core.all)
  q_l1 = query[:n_rows].multicast(to=core.all) if query is not None else None
  xs = _prepare_normed_l1(s_l1, g_l1, q_l1, n_s, n_rows)

  for job in shard(n):
    src_r = _select_src(job, x_map) if n_rows > 1 else 0
    acc = zeros((2, 1, 16))
    for s in loop(N_CHUNKS):
      wt = W[job, s].read(depth=4)
      for k in range(4): acc.mvmul(xs[src_r, s, k].unpack_b(), wt[k].unpack_a(T=is_bfp), fidelity=fidelity)
    out[job] = acc.pack()
  return out


def _kv_sconv_norm(raw, old, w, p, i, *, dyn_l1=None, scale: float):
  """Core 4-tap KV sconv (static or dynamic) + K L2-clip / V RMSNorm helper."""
  def _conv_half(h_idx: int):
    t0 = w[0, h_idx].unpack_dst() + 1.0
    if dyn_l1 is not None:
      t0 = t0 + dyn_l1[0].unpack_dst()
    acc = raw[h_idx].unpack_dst() * t0
    for k in (1, 2, 3):
      tk = w[k, h_idx].unpack_dst()
      if dyn_l1 is not None:
        tk = tk + dyn_l1[k].unpack_dst()
      acc = acc + old[(p + 4 - k) & 3, h_idx].unpack_dst() * tk
    return acc * scale

  v_lo = _conv_half(0)
  ss_lo_l1 = (v_lo * v_lo).sum().pack()
  v_lo_l1 = v_lo.pack()
  v_hi = _conv_half(1)
  ss = ss_lo_l1.unpack_dst() + (v_hi * v_hi).sum()
  v_hi_l1 = v_hi.pack()

  k_norm = minimum(rsqrt(ss + 1e-12) * math.sqrt(512.0), 1.0)
  v_norm = rsqrt(ss * (1.0 / 128.0) + 1e-6)
  norm = var()
  with when(i == 0): norm.set(k_norm)
  with otherwise(): norm.set(v_norm)
  norm_l1 = norm.pack()
  return (v_lo_l1.unpack_dst() * norm_l1.unpack_dst()).pack(dtypes.bf16), (v_hi_l1.unpack_dst() * norm_l1.unpack_dst()).pack(dtypes.bf16)


@functools.cache
def kv_append_kernel(hkv: int):
  """One worker per (K/V stream, KV head): updates 4-tap sconv ring & appends normalized K/V row."""
  @kernel(cores=2 * hkv)
  def kv_append(
    qkv: dram(("t8", 2, 4, 1, 16), dtypes.f32),
    kv_ring: dram((4, 2, "hkv", 2, 4, 1, 16), dtypes.f32),
    kv_w: dram((2, "hkv", 4, 2, 4, 1, 16), dtypes.f32),
    cache: dram(("hkv", "blocks", 2, 8, 16, 1, 16), dtypes.bf16),
    pos: dtypes.i32,
    *,
    full: bool,
    k_t8: int,
    dyn_row: int,
  ):
    ring_out = kv_ring
    cache_out = cache
    i, kv = core.id // hkv, core.id % hkv
    p = pos.clamp(0, (1 << 24) - 1)
    blk = (p // 16) % cache.shape[1]
    row_in_blk = p % 16

    raw = qkv[k_t8 + core.id].read(depth=1)
    w = kv_w[i, kv].read(depth=1)
    ring_out[p & 3, i, kv] = raw

    old = l1.empty((4, 2, 4, 1, 16), dtypes.f32)
    for s in loop(4):
      for h_idx in loop(2):
        kv_ring[s, i, kv, h_idx].read(depth=1).unpack_dst().pack(to=old[s, h_idx])

    if full:
      d_idx = dyn_row + 2 * i + kv // 4
      coeff_l1 = qkv[d_idx // 8, (d_idx // 4) & 1, d_idx & 3].read(depth=1)
      base_lane = _float_const_from_bits((kv % 4) * 4, 4)
      coeff_v = coeff_l1.unpack_dst()
      dyn_l1 = [_at_lane(base_lane + float(k), coeff_v).sum().pack() for k in range(4)]
      scale = 1.0 / 3.0
    else:
      dyn_l1 = None
      scale = 1.0 / math.sqrt(5.0)

    out_lo, out_hi = _kv_sconv_norm(raw, old, w, p, i, dyn_l1=dyn_l1, scale=scale)
    for d in loop(4):
      cache_out[kv, blk, i, d, row_in_blk] = out_lo[d]
    for d in loop(4):
      cache_out[kv, blk, i, 4 + d, row_in_blk] = out_hi[d]
    return ring_out, cache_out

  return kv_append


@functools.cache
def kv_attend_kernel(hq: int, splits: int):
  """Split-KV FlashAttention with relative bias, sink, causal + sliding-window masking, and sigmoid gate."""
  @kernel(cores=hq * splits)
  def kv_attend(
    qkv: dram(("t8", 2, 4, 1, 16), dtypes.f32),
    q_scale: dram(("hq", 2, 4, 1, 16), dtypes.f32),
    r_scale: dram(("hq", 1, 16), dtypes.f32),
    rel: dram((16, "rel_blk", 16, 16), dtypes.bf16),
    tau: dram(("ctx", 1, 16), dtypes.f32),
    cache: dram(("hkv", "blocks", 2, 8, 16, 16), dtypes.bf16),
    attn_out: dram(("hq", 2, 4, 1, 16), dtypes.bf16),
    pos: dtypes.i32,
    *,
    global_attn: bool,
    extent: int = 1024,
    r_row: int = QKV_R_ROW,
    sink_row: int = QKV_SINK_ROW,
    static_iters: int | None = None,
  ):
    out = attn_out
    h = core.id % hq
    part = core.id // hq
    rx, ry = h // 10, h % 10
    hkv = cache.shape[0]
    blocks = cache.shape[1]
    rel_zero_slot = min(65, rel.shape[1] - 1)
    max_pos = tau.shape[0] * 16 - 1
    p = pos.clamp(0, max_pos)
    last_blk = p // 16
    p_in_blk = p % 16

    p_dst_l1 = _float_const_from_bits(p_in_blk, 4).pack()

    if global_attn:
      tau_row = tau[last_blk].read(depth=1).unpack_dst()
      tau_l1 = _at_lane(p_dst_l1.unpack_dst(), tau_row).sum().pack()
    else:
      tau_l1 = None

    r_idx = r_row + h
    rv = qkv[r_idx // 8, (r_idx // 4) & 1, r_idx & 3].read(depth=1).unpack_dst() * r_scale[h].read(depth=1).unpack_dst()
    r_scaled = rv * minimum(rsqrt((rv * rv).sum() + 1e-12) * 8.0, 1.0)
    if tau_l1 is not None:
      r_scaled = r_scaled * tau_l1.unpack_dst()
    rb = r_scaled.pack(dtype=dtypes.bf16)

    q_lo = qkv[h, 0].read(depth=1).unpack_dst() * q_scale[h, 0].read(depth=1).unpack_dst()
    q_ss_lo = (q_lo * q_lo).sum().pack()
    q_lo_l1 = q_lo.pack()
    q_hi = qkv[h, 1].read(depth=1).unpack_dst() * q_scale[h, 1].read(depth=1).unpack_dst()
    q_ss = q_ss_lo.unpack_dst() + (q_hi * q_hi).sum()
    q_hi_l1 = q_hi.pack()
    q_norm = minimum(rsqrt(q_ss + 1e-12) * math.sqrt(512.0), 1.0)
    if tau_l1 is not None:
      q_norm = q_norm * tau_l1.unpack_dst()
    q_norm_l1 = q_norm.pack()
    qb_lo = (q_lo_l1.unpack_dst() * q_norm_l1.unpack_dst()).pack(dtype=dtypes.bf16)
    qb_hi = (q_hi_l1.unpack_dst() * q_norm_l1.unpack_dst()).pack(dtype=dtypes.bf16)

    h_dst = _float_const_from_bits(h % 16, 4)
    sk_idx = sink_row + h // 16
    sink_v = qkv[sk_idx // 8, (sk_idx // 4) & 1, sk_idx & 3].read(depth=1).unpack_dst()
    sink_val = _at_lane(h_dst, sink_v).sum()

    m_l1 = l1.empty((1, 16))
    sink_val.pack(to=m_l1)
    l_l1 = l1.empty((1, 16))
    (zeros((1, 16)) + (1.0 / splits)).pack(to=l_l1)
    o_lo_l1 = l1.empty((4, 1, 16))
    zeros((4, 1, 16)).pack(to=o_lo_l1)
    o_hi_l1 = l1.empty((4, 1, 16))
    zeros((4, 1, 16)).pack(to=o_hi_l1)

    first_blk = 0 if global_attn else (p + 1 - extent).clamp(0, max_pos) // 16
    n_blk = (last_blk - first_blk + 1).clamp(1, max_pos // 16 + 1)
    n_iters = static_iters if static_iters is not None else ((n_blk - part + splits - 1).clamp(0, max_pos // 16 + splits) // splits)
    win_blk = extent // 16
    kv_h = h // (hq // hkv)

    for s_idx in loop(n_iters):
      t = part + s_idx * splits
      blk = (last_blk - t).clamp(0, max_pos // 16) % blocks
      rel_t = t.clamp(0, rel_zero_slot)
      pair = cache[kv_h, blk].read(depth=2)
      weights = rel[p_in_blk, rel_t].read(depth=2)

      def score():
        bias = zeros((1, 16)).mvmul(rb.unpack_b(), weights.unpack_a(), fidelity=2)
        dot = zeros((1, 16))
        for j in loop(4): dot.mvmul(qb_lo[j].unpack_b(), pair[0, j].unpack_a(T=True), fidelity=2)
        for j in loop(4): dot.mvmul(qb_hi[j].unpack_b(), pair[0, 4 + j].unpack_a(T=True), fidelity=2)
        s = var(dot * (128.0 ** -0.5) + bias)
        with when(t == 0):  # causal mask inside the newest block
          s.set(where(lane().cast(dtypes.f32) <= p_dst_l1.unpack_dst(), s, -1e30))
        if not global_attn:
          with when(t == win_blk):  # sliding-window mask inside the oldest block
            s.set(where(lane().cast(dtypes.f32) > p_dst_l1.unpack_dst(), s, -1e30))
        return s

      if static_iters is None: s_val = score()
      else:
        s_val = var()
        with when(t < n_blk): s_val.set(score())
        with otherwise(): s_val.set(zeros((1, 16)) + (-1e30))
      s_l1 = s_val.pack()
      m_v = m_l1.unpack_dst()
      s_v = s_l1.unpack_dst()
      peak_v = maximum(m_v, s_v.max())
      peak_v.pack(to=m_l1)
      alpha_l1 = exp(m_v - peak_v).pack()
      p_v = exp(s_l1.unpack_dst() - m_l1.unpack_dst())
      (l_l1.unpack_dst() * alpha_l1.unpack_dst() + p_v.sum()).pack(to=l_l1)
      pb_l1 = p_v.pack(dtypes.bf16)
      o_lo = var(o_lo_l1.unpack_dst() * alpha_l1.unpack_dst())
      o_lo.mvmul(pb_l1.unpack_b(), pair[1, 0:4].unpack_a(), fidelity=2).pack(to=o_lo_l1)
      o_hi = var(o_hi_l1.unpack_dst() * alpha_l1.unpack_dst())
      o_hi.mvmul(pb_l1.unpack_b(), pair[1, 4:8].unpack_a(), fidelity=2).pack(to=o_hi_l1)

    gm = m_l1.gather(root=(rx, ry), at=part, count=splits)
    gl = l_l1.gather(root=(rx, ry), at=part, count=splits)
    golo = o_lo_l1.gather(root=(rx, ry), at=part, count=splits)
    gohi = o_hi_l1.gather(root=(rx, ry), at=part, count=splits)

    with when(part == 0):
      hd = core.id
      ms = full((1, 16), -1e30)
      for i in loop(splits): ms.set(maximum(ms, gm[i].unpack_dst()))
      ms_l1 = ms.pack()
      l_tot = zeros((1, 16))
      for i in loop(splits): l_tot += gl[i].unpack_dst() * exp(gm[i].unpack_dst() - ms_l1.unpack_dst())
      inv_l_l1 = (1.0 / l_tot).pack()
      for half in loop(2):
        o_tot = zeros((4, 1, 16))
        for i in loop(splits):
          o = var()
          with when(half == 0): o.set(golo[i].unpack_dst())
          with otherwise(): o.set(gohi[i].unpack_dst())
          o_tot += o * exp(gm[i].unpack_dst() - ms_l1.unpack_dst())
        out[hd, half] = (o_tot * inv_l_l1.unpack_dst() * sigmoid(qkv[hq + hd, half].read(depth=1).unpack_dst())).pack(dtypes.bf16)
    return out

  return kv_attend


@functools.cache
def attn_out_kernel(in_l1: bool, tp: int):
  """128-core (16 output groups x 8 K-splits) attention output projection."""
  if tp == 1:
    if in_l1:
      @kernel(cores=128)
      def attn_out_l1_tp1(
        attn: dram((8, "k_per", 1, 16), dtypes.bf16),
        W: l1((3, "k_per", 3, 16, 16), dtypes.bf16),
        ring: dram((4, 16, 3, 3, 1, 16), dtypes.f32),
        w: dram((16, 4, 3, 3, 1, 16), dtypes.f32),
        streams: dram((9, 16, 3, 3, 1, 16), dtypes.f32),
        pos: dtypes.i32,
        *,
        row: int,
        boundary: bool,
      ):
        ring_out, streams_out = ring, streams
        out_g, kp = core.id % 16, core.id // 16
        rx, ry = out_g // 10, out_g % 10
        k_per = W.shape[1]
        p = pos.clamp(0, (1 << 24) - 1)
        attn_l1 = attn.multicast(to=core.all)

        part = l1.empty((3, 3, 1, 16), dtypes.f32)
        for j in loop(3):
          acc = zeros((3, 1, 16))
          for k in loop(k_per): acc.mvmul(attn_l1[kp, k].unpack_b(), W[j, k].unpack_a(), fidelity=2)
          acc.pack(to=part[j])
        parts = part.gather(root=(rx, ry), at=kp, count=8)
        with when(kp == 0):
          g = core.id
          for j in loop(3):
            x = zeros((3, 1, 16))
            for k in loop(8): x += parts[k, j].unpack_dst()
            ring_out[p & 3, g, j] = x.pack()
            y = x * (w[g, 0, j].read(depth=1).unpack_dst() + 1.0)
            for k in (1, 2, 3):
              y = y + ring[(p + 4 - k) & 3, g, j].read(depth=1).unpack_dst() * w[g, k, j].read(depth=1).unpack_dst()
            y = y * (1.0 / math.sqrt(5.0))
            if not boundary:
              y = y + streams[row, g, j].read(depth=1).unpack_dst()
            streams_out[row, g, j] = y.pack()
        return ring_out, streams_out

      return attn_out_l1_tp1

    @kernel(cores=128)
    def attn_out_dram_tp1(
      attn: dram((8, "k_per", 1, 16), dtypes.bf16),
      W: dram((16, 8, 3, "k_per", 3, 16, 16), dtypes.bf16),
      ring: dram((4, 16, 3, 3, 1, 16), dtypes.f32),
      w: dram((16, 4, 3, 3, 1, 16), dtypes.f32),
      streams: dram((9, 16, 3, 3, 1, 16), dtypes.f32),
      pos: dtypes.i32,
      *,
      row: int,
      boundary: bool,
    ):
      ring_out, streams_out = ring, streams
      out_g, kp = core.id % 16, core.id // 16
      rx, ry = out_g // 10, out_g % 10
      k_per = W.shape[3]
      p = pos.clamp(0, (1 << 24) - 1)
      attn_l1 = attn.multicast(to=core.all)

      part = l1.empty((3, 3, 1, 16), dtypes.f32)
      for j in loop(3):
        wt = W[out_g, kp, j].read(depth=2)
        acc = zeros((3, 1, 16))
        for k in loop(k_per): acc.mvmul(attn_l1[kp, k].unpack_b(), wt[k].unpack_a(), fidelity=2)
        acc.pack(to=part[j])
      parts = part.gather(root=(rx, ry), at=kp, count=8)
      with when(kp == 0):
        g = core.id
        for j in loop(3):
          x = zeros((3, 1, 16))
          for k in loop(8): x += parts[k, j].unpack_dst()
          ring_out[p & 3, g, j] = x.pack()
          y = x * (w[g, 0, j].read(depth=1).unpack_dst() + 1.0)
          for k in (1, 2, 3):
            y = y + ring[(p + 4 - k) & 3, g, j].read(depth=1).unpack_dst() * w[g, k, j].read(depth=1).unpack_dst()
          y = y * (1.0 / math.sqrt(5.0))
          if not boundary:
            y = y + streams[row, g, j].read(depth=1).unpack_dst()
          streams_out[row, g, j] = y.pack()
      return ring_out, streams_out

    return attn_out_dram_tp1

  if in_l1:
    @kernel(cores=128)
    def attn_out_l1_tp2(attn: dram((8, "k_per", 1, 16), dtypes.bf16), W: l1((3, "k_per", 3, 16, 16), dtypes.bf16)):
      out_g, kp = core.id % 16, core.id // 16
      rx, ry = out_g // 10, out_g % 10
      k_per = W.shape[1]
      attn_l1 = attn.multicast(to=core.all)

      part = l1.empty((3, 3, 1, 16), dtypes.f32)
      for j in loop(3):
        acc = zeros((3, 1, 16))
        for k in loop(k_per): acc.mvmul(attn_l1[kp, k].unpack_b(), W[j, k].unpack_a(), fidelity=2)
        acc.pack(to=part[j])
      parts = part.gather(root=(rx, ry), at=kp, count=8)

      buf = l1.empty((3, 3, 1, 16), dtypes.f32)
      for j in loop(3):
        v = var()
        with when(kp == 0):
          x = zeros((3, 1, 16))
          for k in loop(8): x += parts[k, j].unpack_dst()
          v.set(x)
        with otherwise(): v.set(zeros((3, 1, 16)))
        v.pack(to=buf[j])
      return buf

    return attn_out_l1_tp2

  @kernel(cores=128)
  def attn_out_dram_tp2(attn: dram((8, "k_per", 1, 16), dtypes.bf16), W: dram((16, 8, 3, "k_per", 3, 16, 16), dtypes.bf16)):
    out_g, kp = core.id % 16, core.id // 16
    rx, ry = out_g // 10, out_g % 10
    k_per = W.shape[3]
    attn_l1 = attn.multicast(to=core.all)

    part = l1.empty((3, 3, 1, 16), dtypes.f32)
    for j in loop(3):
      wt = W[out_g, kp, j].read(depth=2)
      acc = zeros((3, 1, 16))
      for k in loop(k_per): acc.mvmul(attn_l1[kp, k].unpack_b(), wt[k].unpack_a(), fidelity=2)
      acc.pack(to=part[j])
    parts = part.gather(root=(rx, ry), at=kp, count=8)

    buf = l1.empty((3, 3, 1, 16), dtypes.f32)
    for j in loop(3):
      v = var()
      with when(kp == 0):
        x = zeros((3, 1, 16))
        for k in loop(8): x += parts[k, j].unpack_dst()
        v.set(x)
      with otherwise(): v.set(zeros((3, 1, 16)))
      v.pack(to=buf[j])
    return buf

  return attn_out_dram_tp2


@kernel(cores=16)
def attn_ar_residual(
  ar_l1: l1((3, 3, 1, 16), dtypes.f32),
  ring: dram((4, 16, 3, 3, 1, 16), dtypes.f32),
  w: dram((16, 4, 3, 3, 1, 16), dtypes.f32),
  streams: dram((9, 16, 3, 3, 1, 16), dtypes.f32),
  pos: dtypes.i32,
  *,
  row: int,
  boundary: bool,
):
  """16-core 2x400G Ethernet AllReduce via exchange (zero DRAM roundtrip) + sconv residual."""
  ring_out, streams_out = ring, streams
  c = core.id
  p = pos.clamp(0, (1 << 24) - 1)
  peer = ar_l1.exchange()
  for j in loop(3):
    x = ar_l1[j].unpack_dst() + peer[j].unpack_dst()
    ring_out[p & 3, c, j] = x.pack()
    y = x * (w[c, 0, j].read(depth=1).unpack_dst() + 1.0)
    for k in (1, 2, 3):
      y = y + ring[(p + 4 - k) & 3, c, j].read(depth=1).unpack_dst() * w[c, k, j].read(depth=1).unpack_dst()
    y = y * (1.0 / math.sqrt(5.0))
    if not boundary:
      y = y + streams[row, c, j].read(depth=1).unpack_dst()
    streams_out[row, c, j] = y.pack()
  return ring_out, streams_out


def _topk8_core(scores_l1, bias, scale: float, *, k_steps: int = 8):
  """Exact 128-expert top-k (default k=8) selection + weight normalization on a single worker."""
  ln_l1 = l1.empty((8, 1, 16), dtypes.f32)
  for f in loop(8):
    f_off = _float_const_from_bits(f, 3) * 16.0
    (lane().cast(dtypes.f32) + f_off).pack(to=ln_l1[f])
  key_lo = l1.empty((4, 1, 16))
  (scores_l1[0:4].unpack_dst() + bias[0:4].unpack_dst()).pack(to=key_lo)
  key_hi = l1.empty((4, 1, 16))
  (scores_l1[4:8].unpack_dst() + bias[4:8].unpack_dst()).pack(to=key_hi)
  ids_l1 = l1.empty((1, 16))
  zeros((1, 16)).pack(to=ids_l1)
  wts_l1 = l1.empty((1, 16))
  zeros((1, 16)).pack(to=wts_l1)

  for k in loop(k_steps):
    mx_lo = key_lo.unpack_dst().max()
    mx_hi = key_hi.unpack_dst().max()
    mx_l1 = maximum(mx_lo, mx_hi).pack()

    # Unpack every operand first: the lane math after them is then one SFPU pass.
    def first_at_max(keys, ids):  # minus the lowest id among the lanes that hold the maximum
      key, lane_id, mx = keys.unpack_dst(), ids.unpack_dst(), mx_l1.unpack_dst()
      return where(key < mx, -999.0, -lane_id).max()
    neg_lo_l1 = first_at_max(key_lo, ln_l1[0:4]).pack()
    neg_hi = first_at_max(key_hi, ln_l1[4:8])
    best_id_l1 = (-maximum(neg_lo_l1.unpack_dst(), neg_hi)).max().pack()

    def score_of_best(scores, ids):
      score, lane_id, best = scores.unpack_dst(), ids.unpack_dst(), best_id_l1.unpack_dst()
      return where(lane_id == best, score, 0.0).sum()
    sc_lo_l1 = score_of_best(scores_l1[0:4], ln_l1[0:4]).pack()
    sc_hi = score_of_best(scores_l1[4:8], ln_l1[4:8])
    best_sc_l1 = (sc_lo_l1.unpack_dst() + sc_hi).pack()

    for keys, ids in ((key_lo, ln_l1[0:4]), (key_hi, ln_l1[4:8])):  # retire the winner
      key, lane_id, best = keys.unpack_dst(), ids.unpack_dst(), best_id_l1.unpack_dst()
      where(lane_id == best, -1e30, key).pack(to=keys)
    k_f = _float_const_from_bits(k, 3)
    (ids_l1.unpack_dst() + _at_lane(k_f, best_id_l1.unpack_dst())).pack(to=ids_l1)
    (wts_l1.unpack_dst() + _at_lane(k_f, best_sc_l1.unpack_dst())).pack(to=wts_l1)

  wts_v = wts_l1.unpack_dst()
  wts_norm = wts_v / (wts_v.sum() + 1e-20) * scale
  return ids_l1.unpack_dst().cast(dtypes.i32), wts_norm


@functools.cache
def route_topk8_kernel(in_l1: bool):
  """138-core MoE router + exact top-8 selection + persistent L1 broadcast."""
  def _body(src, gamma, W, bias, hn_dram, logits_dram, ids_dram, wts_dram, query, n_s: int, scale: float):
    hn_out = hn_dram
    logits_out = logits_dram
    ids_out = ids_dram
    wts_out = wts_dram

    s_l1 = src[:n_s].multicast(to=core.all)
    g_l1 = gamma[:1].multicast(to=core.all)
    q_l1 = query[:1].multicast(to=core.all) if query is not None else None
    hn_all = _prepare_normed_l1(s_l1, g_l1, q_l1, n_s, 1)

    with when(core.id == 0):
      for c in loop(N_CHUNKS):
        hn_out[c] = hn_all[0, c]

    active = core.id < 128
    out_i = core.id % 8
    kp = (core.id // 8).clamp(0, 15)

    proj = var()
    with when(active):
      wt = W if in_l1 else W[out_i, kp].read(depth=1)
      acc = zeros((1, 16))
      for k in loop(9):
        idx_k = kp * 9 + k
        acc.mvmul(hn_all[0, idx_k // 4, idx_k % 4].unpack_b(), wt[k, 0].unpack_a(), fidelity=2)
      proj.set(acc)
    with otherwise(): proj.set(zeros((1, 16)))
    lg = proj.pack().gather(root=(0, 0), at=(kp * 8 + out_i).clamp(0, 127), count=128, when=active)

    def logit(f):
      acc = zeros((1, 16))
      for p in loop(16): acc += lg[p * 8 + f].unpack_dst()
      return acc

    with when(core.id == 0):
      for f in loop(8): logits_out[f] = logit(f).pack()

    ids, wts = var(), var()
    with when(core.id == 0):
      scores_l1 = l1.empty((8, 1, 16), dtypes.f32)
      for f in loop(8): sigmoid(logit(f)).pack(to=scores_l1[f])
      top_ids, top_wts = _topk8_core(scores_l1, bias, scale)
      ids.set(top_ids)
      wts.set(top_wts)
    with otherwise():
      ids.set(zeros((1, 16), dtypes.i32))
      wts.set(zeros((1, 16)))
    ids_p = ids.pack(dtypes.i32)
    wts_p = wts.pack()
    with when(core.id == 0):
      ids_out[0] = ids_p
      wts_out[0] = wts_p
    ids_b = ids_p.multicast()
    wts_b = wts_p.multicast()
    return hn_out, logits_out, ids_out, wts_out, ids_b, wts_b

  if in_l1:
    @kernel(cores=CORES)
    def route_topk8_l1(
      src: dram(("s_rows", N_CHUNKS, 4, 1, 16), dtypes.f32), gamma: dram((1, N_CHUNKS, 4, 1, 16), dtypes.f32), W: l1((9, 1, 16, 16), dtypes.bf16),
      bias: l1((8, 1, 16), dtypes.f32), hn_dram: dram((N_CHUNKS, 4, 1, 16), dtypes.bf16), logits_dram: dram((8, 1, 16), dtypes.f32),
      ids_dram: dram((1, 1, 16), dtypes.i32), wts_dram: dram((1, 1, 16), dtypes.f32), query: dram((1, N_CHUNKS, 4, 1, 16), dtypes.f32) = None,
      *, n_s: int = 1, scale: float = 8.0,
    ):
      return _body(src, gamma, W, bias, hn_dram, logits_dram, ids_dram, wts_dram, query, n_s, scale)
    return route_topk8_l1

  @kernel(cores=CORES)
  def route_topk8_dram(
    src: dram(("s_rows", N_CHUNKS, 4, 1, 16), dtypes.f32), gamma: dram((1, N_CHUNKS, 4, 1, 16), dtypes.f32), W: dram((8, 16, 9, 1, 16, 16), dtypes.bf16),
    bias: l1((8, 1, 16), dtypes.f32), hn_dram: dram((N_CHUNKS, 4, 1, 16), dtypes.bf16), logits_dram: dram((8, 1, 16), dtypes.f32),
    ids_dram: dram((1, 1, 16), dtypes.i32), wts_dram: dram((1, 1, 16), dtypes.f32), query: dram((1, N_CHUNKS, 4, 1, 16), dtypes.f32) = None,
    *, n_s: int = 1, scale: float = 8.0,
  ):
    return _body(src, gamma, W, bias, hn_dram, logits_dram, ids_dram, wts_dram, query, n_s, scale)
  return route_topk8_dram


@kernel(cores=CORES)
def moe_up(
  hn: dram((12, 12, 1, 16), dtypes.bf16),
  W: dram(("E", 2, "n_blk", 12, 12, 4, 16, 16), dtypes.bfp4 | dtypes.bfp8),
  ids: l1((1, 16), dtypes.i32),
  wts: l1((1, 16), dtypes.f32),
  act: dram(("jobs", 4, 1, 16), dtypes.bf16),
  *,
  gate_cap: float = 4.0,
  up_cap: float = 25.0,
):
  """138-core MoE gate+up GEMV + SwiGLU softcap."""
  out = act
  n_blk = W.shape[2]
  fid = 1 if W.dtype is dtypes.bfp4 else 2
  total_jobs = 8 * n_blk
  hn_l1 = hn.multicast(to=core.all)

  for job in shard(total_jobs):
    e = (job // n_blk).clamp(0, 7)
    nb = job % n_blk
    expert = ids.scalar(e, clamp=(0, W.shape[0] - 1))
    g, u = zeros((4, 1, 16)), zeros((4, 1, 16))
    for s in loop(12):
      wg = W[expert, 0, nb, s].read(depth=3)
      wu = W[expert, 1, nb, s].read(depth=3)
      for k in range(12):
        b = hn_l1[s, k].unpack_b()
        g.mvmul(b, wg[k].unpack_a(T=True), fidelity=fid)
        u.mvmul(b, wu[k].unpack_a(T=True), fidelity=fid)
    e_dst = _float_const_from_bits(e, 3)
    w_e = _at_lane(e_dst, wts.unpack_dst()).sum()
    up = tanh(u * (1.0 / up_cap)) * w_e
    out[job] = (tanh(g * (1.0 / gate_cap)) * up * sigmoid(g) * (gate_cap * up_cap)).pack(dtypes.bf16)
  return out


@kernel(cores=CORES)
def moe_down(
  act: dram((8, "n_slabs", 12, 1, 16), dtypes.bf16),
  W: dram(("E", 36, "n_slabs", 12, 4, 16, 16), dtypes.bfp4 | dtypes.bfp8),
  ids: l1((1, 16), dtypes.i32),
  parts: dram((288, 4, 1, 16), dtypes.f32),
):
  """138-core MoE down GEMV."""
  out = parts
  n_slabs = W.shape[2]
  fid = 1 if W.dtype is dtypes.bfp4 else 2
  act_l1 = act.multicast(to=core.all)

  for job in shard(8 * 36):
    e = (job // 36).clamp(0, 7)
    nb = job % 36
    expert = ids.scalar(e, clamp=(0, W.shape[0] - 1))

    acc = zeros((4, 1, 16))
    for s in loop(n_slabs):
      wt = W[expert, nb, s].read(depth=3)
      for k in range(12): acc.mvmul(act_l1[e, s, k].unpack_b(), wt[k].unpack_a(T=True), fidelity=fid)
    out[job] = acc.pack()
  return out


@kernel(cores=72)
def moe_add(
  parts: dram((8, 72, 2, 1, 16), dtypes.f32),
  ring: dram((4, 72, 2, 1, 16), dtypes.f32),
  w: dram((72, 4, 2, 1, 16), dtypes.f32),
  streams: dram((9, 72, 2, 1, 16), dtypes.f32),
  pos: dtypes.i32,
  *,
  row: int,
):
  """72-core TP=1 MoE 8-expert reduce + 4-tap sconv residual in place."""
  ring_out, streams_out = ring, streams
  c = core.id
  p = pos.clamp(0, (1 << 24) - 1)
  x = zeros((2, 1, 16))
  for e in loop(8): x += parts[e, c].read(depth=2).unpack_dst()
  ring_out[p & 3, c] = x.pack()
  y = x * (w[c, 0].read(depth=1).unpack_dst() + 1.0)
  for k in (1, 2, 3):
    y = y + ring[(p + 4 - k) & 3, c].read(depth=1).unpack_dst() * w[c, k].read(depth=1).unpack_dst()
  y = y * (1.0 / math.sqrt(5.0)) + streams[row, c].read(depth=1).unpack_dst()
  streams_out[row, c] = y.pack()
  return ring_out, streams_out


@kernel(cores=16)
def moe_add_tp2(
  parts: dram((8, 16, 3, 3, 1, 16), dtypes.f32),
  ring: dram((4, 16, 3, 3, 1, 16), dtypes.f32),
  w: dram((16, 4, 3, 3, 1, 16), dtypes.f32),
  streams: dram((9, 16, 3, 3, 1, 16), dtypes.f32),
  pos: dtypes.i32,
  *,
  row: int,
):
  """16-core TP=2 MoE reduce + 2x400G Ethernet exchange AllReduce + 4-tap sconv residual."""
  ring_out, streams_out = ring, streams
  c = core.id
  p = pos.clamp(0, (1 << 24) - 1)

  local = l1.empty((3, 3, 1, 16), dtypes.f32)
  for j in loop(3):
    acc = zeros((3, 1, 16))
    for e in loop(8): acc += parts[e, c, j].read(depth=2).unpack_dst()
    acc.pack(to=local[j])
  peer = local.exchange()
  for j in loop(3):
    x = local[j].unpack_dst() + peer[j].unpack_dst()
    ring_out[p & 3, c, j] = x.pack()
    y = x * (w[c, 0, j].read(depth=1).unpack_dst() + 1.0)
    for k in (1, 2, 3):
      y = y + ring[(p + 4 - k) & 3, c, j].read(depth=1).unpack_dst() * w[c, k, j].read(depth=1).unpack_dst()
    y = y * (1.0 / math.sqrt(5.0)) + streams[row, c, j].read(depth=1).unpack_dst()
    streams_out[row, c, j] = y.pack()
  return ring_out, streams_out


@kernel(cores=CORES)
def unembed(
  src: dram((9, N_CHUNKS, 4, 1, 16), dtypes.f32),
  gamma: dram((1, N_CHUNKS, 4, 1, 16), dtypes.f32),
  query: dram((1, N_CHUNKS, 4, 1, 16), dtypes.f32),
  W: dram(("blocks", 18, 8, 4, 16, 16), dtypes.bf16 | dtypes.bfp8),
  logits: dram(("blocks", 4, 1, 16), dtypes.f32),
  best_v: dram((CORES, 4, 1, 16), dtypes.f32),
  best_i: dram((CORES, 4, 1, 16), dtypes.i32),
  *,
  n_s: int = 5,
  cap: float = 30.0,
):
  """138-core LM head GEMV with tanh softcapping, full logits output, and per-core argmax tracking."""
  logits_out = logits
  bv_out = best_v
  bi_out = best_i
  is_bfp = W.dtype in dtypes.bfps

  s_l1 = src[:n_s].multicast(to=core.all)
  g_l1 = gamma[:1].multicast(to=core.all)
  q_l1 = query[:1].multicast(to=core.all)
  xs = _prepare_normed_l1(s_l1, g_l1, q_l1, n_s, 1)

  fid = _fast_core_id()
  base, more = divmod(W.shape[0], CORES)
  n_jobs = where(fid < more, base + 1, base)

  top, at = full((4, 1, 16), -1e30), zeros((4, 1, 16))
  for step in loop(n_jobs):
    job = (fid + step * CORES).clamp(0, W.shape[0] - 1)
    raw = zeros((4, 1, 16))
    for s in loop(18):
      wt = W[job, s].read(depth=2)
      for k in range(8):
        idx_k = s * 8 + k
        raw.mvmul(xs[0, idx_k // 4, idx_k % 4].unpack_b(), wt[k].unpack_a(T=is_bfp), fidelity=2)
    v = tanh(raw * (1.0 / cap)) * cap
    logits_out[job] = v.pack(depth=2)
    job_f = _float_const_from_bits(job, 12)
    at.set(where(top < v, job_f, at))
    top.set(maximum(top, v))
  bv_out[core.id] = top.pack()
  bi_out[core.id] = at.cast(dtypes.i32).pack(dtypes.i32)
  return logits_out, bv_out, bi_out


@kernel(cores=1)
def next_token(
  best_v: dram(("n_c", 4, 1, 16), dtypes.f32),
  best_i: dram(("n_c", 4, 1, 16), dtypes.i32),
  tokens: dram(("ctx", 1, 16), dtypes.i32),
  out_tok: dram((1, 1, 16), dtypes.i32),
  pos: dtypes.i32,
  *,
  vocab_offset: int = 0,
  tp: int = 1,
):
  """1-core exact greedy argmax reduction (+ TP=2 Ethernet exchange merge) updating tokens[pos+1]."""
  tokens_out = tokens
  out_upd = out_tok
  n_c = best_v.shape[0]

  top, at = full((4, 1, 16), -1e30), zeros((4, 1, 16))
  for i in loop(n_c):
    v = best_v[i].read(depth=2).unpack_dst()
    av = best_i[i].read(depth=2).unpack_dst().cast(dtypes.f32)
    at.set(where(top < v, av, at))
    top.set(maximum(top, v))
  max_v = top.max()
  best_neg_id = zeros((1, 16)) + (-1e30)
  for f in range(4):
    cand = where(top[f] < max_v, -1e30, -(at[f] * 64.0 + float(f * 16) + lane().cast(dtypes.f32)))
    best_neg_id = maximum(best_neg_id, cand.max())
  local_tok = (-best_neg_id).cast(dtypes.i32) + vocab_offset

  if tp > 1:
    lv_l1 = max_v.pack()
    lt_l1 = local_tok.pack(dtype=dtypes.i32)
    pv_l1 = lv_l1.exchange()
    pt_l1 = lt_l1.exchange()
    lv, pv = lv_l1.unpack_dst(), pv_l1.unpack_dst()
    lt, pt = lt_l1.unpack_dst(), pt_l1.unpack_dst()
    tok = where((lv > pv) | ((lv == pv) & (lt < pt)), lt, pt).pack(dtype=dtypes.i32)
  else:
    tok = local_tok.pack(dtype=dtypes.i32)

  tokens_out[pos.clamp(0, tokens.shape[0] - 2) + 1] = tok
  out_upd[0] = tok
  return tokens_out, out_upd


__all__ = [
  "CORES", "WIDTH", "NT", "N_CHUNKS", "WEIGHTS", "QKV_BLOCKS",
  "QKV_K_ROW", "QKV_R_ROW", "QKV_SINK_ROW", "QKV_DYN_ROW",
  "qkv_layout", "zero_tiles",
  "embed", "copy_rows", "mix_messages", "controller", "qkv_project",
  "kv_append_kernel", "kv_attend_kernel", "attn_out_kernel", "attn_ar_residual",
  "route_topk8_kernel", "moe_up", "moe_down", "moe_add", "moe_add_tp2", "unembed", "next_token",
]
