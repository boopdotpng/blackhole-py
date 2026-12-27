"""Inkling 2 Mini (looped MoE transformer) constants, layout helpers, and v4 SSA kernels."""
import functools
import math
from types import SimpleNamespace
import numpy as np
from tinybh import (
  L1,
  Row,
  Tile,
  all_cores,
  bf16,
  bfp4,
  bfp8,
  cols,
  cond,
  core,
  dram,
  dst,
  dtypes,
  exp,
  f32,
  fold,
  fpu,
  i32,
  kernel,
  lane,
  loop,
  noc,
  on,
  pack,
  rsqrt,
  scalar,
  sfpu,
  shard,
  sigmoid,
  tanh,
  unpack,
  where,
)
from tinybh.helpers import round_up
from infserver.models.common import CORES, WEIGHTS_DIR, bf16_to_bfp8, faces_bf16, quantize_bfp8, zero_tiles

WIDTH, NT = 2304, 9
N_CHUNKS = 36  # 36 * 4 = 144 rows of 16 = 2304
WEIGHTS = WEIGHTS_DIR / "inkling-2-mini"


def qkv_layout(tp: int = 1) -> SimpleNamespace:
  """Fused q/gate/k/v/r/sink(/dyn) output layout in blocks of 32 floats (2 Row[f32]s per GEMV job).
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


def rel_faces(w) -> np.ndarray:
  """One row of 16 relative projections in ascending key order for each query alignment and block distance."""
  import torch
  dist = torch.arange(16)[:, None, None] + 16 * torch.arange(68)[None, :, None] - torch.arange(16)
  a = torch.nn.functional.pad(w, (0, 1)).T[dist.masked_fill((dist < 0) | (dist >= 1024), 1024)]
  return a.transpose(-1, -2).to(torch.bfloat16).view(torch.uint16).numpy()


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
  d = dst.zeros((), face=1)
  for bit in range(n_bits):
    d = cond((v >> bit) & 1, lambda acc=d, b=bit: acc + float(1 << b), lambda acc=d: acc)
  return d


def _inv_rms_chunks(vec_l1):
  """Compute 1 / sqrt(mean(x^2) + 1e-6) over a Row[f32, 36, 4] L1 vector (<= 6 Dst faces)."""
  ss = fold(
    N_CHUNKS,
    dst.zeros((), face=1),
    lambda c, acc: acc + sfpu.sum((v := unpack.dst(vec_l1[c])) * v, over=all),
  )
  return rsqrt(ss * (1.0 / WIDTH) + 1e-6)


def _mix_weights(streams_l1, query_l1, n_s: int):
  """Exact AttnRes depth-attention weights `softmax(q . rms(s_i) / sqrt(D)) * inv_rms(s_i)` in L1."""
  def _row_step(i, scores_row, inv_row):
    def _acc_chunk(c, ss, dot):
      for lo, hi in ((0, 2), (2, 4)):
        x = unpack.dst(streams_l1[i, c, lo:hi])
        ss = ss + sfpu.sum(x * x, over=all)
        dot = dot + sfpu.sum(x * unpack.dst(query_l1[c, lo:hi]), over=all)
      return ss, dot

    ss, dot = fold(N_CHUNKS, (dst.zeros((), face=1), dst.zeros((), face=1)), _acc_chunk)
    r = rsqrt(ss * (1.0 / WIDTH) + 1e-6)
    sc = dot * r * (1.0 / math.sqrt(WIDTH))
    i_f = _float_const_from_bits(i, 3)
    scores_row = scores_row + sfpu.map(lambda v, iv: where(lane().cast(f32) == iv, v, 0.0), sc, i_f)
    inv_row = inv_row + sfpu.map(lambda v, iv: where(lane().cast(f32) == iv, v, 0.0), r, i_f)
    return scores_row, inv_row

  scores_row, inv_row = fold(n_s, (dst.zeros((), face=1), dst.zeros((), face=1)), _row_step)
  scores_m = sfpu.map(lambda s, _n=n_s: where(lane() < _n, s, -1e30), scores_row)
  mx = sfpu.max(scores_m, over=cols)
  ex = sfpu.map(lambda e, _n=n_s: where(lane() < _n, e, 0.0), exp(scores_m - mx))
  return pack(ex / sfpu.sum(ex, over=cols) * inv_row)


def _mix_half(streams_l1, w_l1, n_s: int, c, lo: int, hi: int):
  acc = unpack.dst(streams_l1[0, c, lo:hi]) * w_l1.elem[0]
  for i in range(1, n_s):
    acc = acc + unpack.dst(streams_l1[i, c, lo:hi]) * w_l1.elem[i]
  return acc


def _mix_chunk(streams_l1, w_l1, n_s: int, c):
  lo = _mix_half(streams_l1, w_l1, n_s, c, 0, 2)
  hi = _mix_half(streams_l1, w_l1, n_s, c, 2, 4)
  return dst.stack((lo[0], lo[1], hi[0], hi[1]))


def _prepare_normed_l1(src_l1, gamma_l1, query_l1, n_s: int, n_rows: int):
  """Prepare `n_rows` RMS-normalized + gamma-scaled BF16 vectors in L1 (`Row[bf16, n_rows, 36, 4]`)."""
  def _fill(_, buf):
    for r in loop(n_rows):
      if query_l1 is None:
        inv_l1 = pack(_inv_rms_chunks(src_l1[r]))
        for c in loop(N_CHUNKS):
          v = unpack.dst(src_l1[r, c]) * unpack.dst(inv_l1) * unpack.dst(gamma_l1[r, c])
          yield pack(v, dtype=bf16, add=buf[r, c])
      else:
        w_l1 = _mix_weights(src_l1, query_l1[r], n_s)

        def _ss_step(c, acc):
          for lo, hi in ((0, 2), (2, 4)):
            v = _mix_half(src_l1, w_l1, n_s, c, lo, hi)
            acc = acc + sfpu.sum(v * v, over=all)
          return acc

        inv_l1 = pack(rsqrt(fold(N_CHUNKS, dst.zeros((), face=1), _ss_step) * (1.0 / WIDTH) + 1e-6))
        for c in loop(N_CHUNKS):
          v_lo = _mix_half(src_l1, w_l1, n_s, c, 0, 2) * unpack.dst(inv_l1) * unpack.dst(gamma_l1[r, c, 0:2])
          v_hi = _mix_half(src_l1, w_l1, n_s, c, 2, 4) * unpack.dst(inv_l1) * unpack.dst(gamma_l1[r, c, 2:4])
          yield pack(dst.stack((v_lo[0], v_lo[1], v_hi[0], v_hi[1])), dtype=bf16, add=buf[r, c])

  return fold(1, L1[Row[bf16, n_rows, N_CHUNKS, 4]], _fill)


# =============================================================================
# v4 Functional SSA Kernels
# =============================================================================

@kernel(cores=1)
def embed(table: Row[bf16, "vocab", N_CHUNKS, 4], tokens: Row[i32, "ctx"],
          gamma: Row[f32, N_CHUNKS, 4], streams: Row[f32, 9, N_CHUNKS, 4], pos: i32):
  """Token embedding lookup + RMSNorm * embed_norm into streams[0] via in-place dram.update."""
  out = dram.update(streams)
  p = pos.clamp(0, tokens.tiles[0] - 1)
  tok = scalar(noc.read(tokens[p], stages=1), 0, clamp=(0, table.tiles[0] - 1))
  row = noc.read(table[tok], stages=1)
  ss = fold(
    N_CHUNKS,
    dst.zeros((), face=1),
    lambda c, acc: acc + sfpu.sum((v := unpack.dst(row[c])) * v, over=all),
  )
  inv_l1 = pack(rsqrt(ss * (1.0 / WIDTH) + 1e-6))
  for c in loop(N_CHUNKS):
    out[0, c] = pack(unpack.dst(row[c]) * unpack.dst(inv_l1) * unpack.dst(noc.read(gamma[c], stages=1)))
  return out


@kernel(cores=NT)
def copy_rows(streams: Tile[f32, 9, NT], *, moves):
  """Copy AttnRes stream rows in-place between loop passes."""
  out = dram.update(streams)
  for a, b in moves:
    out[b, core.id] = noc.read(streams[a, core.id], stages=1)
  return out


@kernel(cores=48)
def mix_messages(streams: Row[f32, 9, N_CHUNKS, 4], queries: Row[f32, 48, N_CHUNKS, 4],
                 messages: Row[f32, 48, N_CHUNKS, 4], *, row: int):
  """48-core cross-pass message mixing with hoisted all_cores() stream multicast."""
  out = dram.update(messages)
  rows_l1 = noc.read(streams[row : row + 2], multicast=all_cores())
  q_l1 = noc.read(queries[core.id], stages=1)
  w_l1 = _mix_weights(rows_l1, q_l1, 2)
  for c in loop(N_CHUNKS):
    out[core.id, c] = pack(_mix_chunk(rows_l1, w_l1, 2, c))
  return out


@functools.cache
def controller(n: int):
  """Fused AttnRes cross-pass controller on 36*n cores (n=1 -> 36 cores, n=3 -> 108 cores)."""
  assert n in (1, 3), f"expected n in (1, 3), got {n}"

  @kernel(cores=36 * n)
  def control_fused(
    streams: Row[f32, 9, N_CHUNKS, 4],
    queries: Row[f32, "qn", N_CHUNKS, 4],
    messages: Row[f32, 48, N_CHUNKS, 4],
    W_down: Tile[bf16, "jobs", 8, 4],
    W_fg: Tile[bf16, "jobs", 2, 4, 4],
    gated: Row[f32, 3, N_CHUNKS, 4],
    *,
    first: int,
    n_s: int,
  ):
    out = dram.update(gated)
    idx = core.id
    j, local = (0, idx) if n == 1 else (idx // 36, idx % 36)
    is_mix = local < 18
    partner = j * 36 + (local + 18) % 36
    partner_chunk = (local + 18) % 36
    root_cid = j * 36
    rx, ry = root_cid // 10, root_cid % 10

    rows_l1 = noc.read(streams[:n_s], multicast=all_cores())
    q_l1 = noc.read(queries, multicast=all_cores())
    msg_l1 = noc.read(messages[first : first + n], multicast=all_cores())

    q_idx = j if queries.tiles[0] > 1 else 0
    w_l1 = _mix_weights(rows_l1, q_l1[q_idx], n_s)

    def _fill_row(_, buf):
      for c in loop(N_CHUNKS):
        v = cond(
          is_mix,
          lambda: _mix_chunk(rows_l1, w_l1, n_s, c),
          lambda: unpack.dst(msg_l1[j, c]),
        )
        yield pack(v, add=buf[c])

    row_l1 = fold(1, L1[Row[f32, N_CHUNKS, 4]], _fill_row)
    other = noc.send(row_l1[partner_chunk], peer=(partner // 10, partner % 10))

    inv_l1 = pack(_inv_rms_chunks(row_l1))
    c_base = (local % 18) * 2
    wt_down = noc.read(W_down[idx], stages=1)

    def _down_step(c2, acc):
      xb = pack(unpack.dst(row_l1[c_base + c2]) * unpack.dst(inv_l1), dtype=bf16)
      for k in range(4):
        acc = fpu.mvmul(acc, unpack.b(xb[k]), unpack.a(wt_down[c2 * 4 + k]), fidelity=2)
      return acc

    part = pack(fold(2, dst.zeros((4,), face=1), _down_step))
    parts = noc.gather(part, root=(rx, ry), at=local, count=36)

    reduced = pack(
      cond(
        local == 0,
        lambda: fold(36, dst.zeros((4,), face=1), lambda i, a: a + unpack.dst(parts[i])),
        lambda: dst.zeros((4,), face=1),
      ),
      dtype=bf16,
    )
    if n == 1:
      hid = noc.broadcast(reduced, group=all_cores(root=(0, 0)))
    else:
      all_h = noc.gather(reduced, root=(0, 0), at=j, count=3, where=local == 0)
      all_h_b = noc.broadcast(all_h, group=all_cores(root=(0, 0)))
      hid = all_h_b[j]

    wt_fg = noc.read(W_fg[idx], stages=1)
    f_l1 = pack(tanh(fold(4, dst.zeros((4,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(hid[k]), unpack.a(wt_fg[0, k]), fidelity=2))))
    g_l1 = pack(tanh(fold(4, dst.zeros((4,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(hid[k]), unpack.a(wt_fg[1, k]), fidelity=2))))
    a_l1 = pack(cond(is_mix, lambda: unpack.dst(row_l1[local]), lambda: unpack.dst(other)))
    b_l1 = pack(cond(is_mix, lambda: unpack.dst(other), lambda: unpack.dst(row_l1[local])))
    t1 = pack((1.0 - unpack.dst(f_l1)) * unpack.dst(a_l1))
    t2 = pack(unpack.dst(g_l1) * unpack.dst(b_l1))
    out[j, local] = pack(unpack.dst(t1) + unpack.dst(t2))
    return out

  return control_fused


@kernel(cores=CORES)
def qkv_project(
  src: Row[f32, "s_rows", N_CHUNKS, 4],
  gamma: Row[f32, 3, N_CHUNKS, 4],
  W: Tile[bf16 | bfp8, "n", N_CHUNKS, 4, 2],
  y: Row[f32, "y_n", 2],
  query: Row[f32, "q_rows", N_CHUNKS, 4] = None,
  *,
  x_map,
  n_s: int,
  fidelity: int = 2,
):
  """Fused AttnRes prepare + Q/Gate/K/V/R/Sink(/Dyn) GEMV."""
  out = dram.update(y)
  n = W.tiles[0]
  n_rows = len({r for _, r in x_map})
  is_bfp = W.dtype in dtypes.bfps

  s_l1 = noc.read(src[:n_s], multicast=all_cores())
  g_l1 = noc.read(gamma[:n_rows], multicast=all_cores())
  q_l1 = noc.read(query[:n_rows], multicast=all_cores()) if query is not None else None
  xs = _prepare_normed_l1(s_l1, g_l1, q_l1, n_s, n_rows)

  def _gemv_job(job):
    src_r = _select_src(job, x_map) if n_rows > 1 else 0

    def _slab(s, acc):
      wt = noc.read(W[job, s], stages=4)
      for k in range(4):
        acc = fpu.mvmul(acc, unpack.b(xs[src_r, s, k]), unpack.a(wt[k], T=is_bfp), fidelity=fidelity)
      return acc

    return pack(fold(N_CHUNKS, dst.zeros((2,), face=1), _slab))

  for job in shard(n):
    out[job] = _gemv_job(job)
  return out


def _kv_sconv_norm(raw, old, w, p, i, *, dyn_l1=None, scale: float):
  """Core 4-tap KV sconv (static or dynamic) + K L2-clip / V RMSNorm helper."""
  def _conv_half(h_idx: int):
    t0 = unpack.dst(w[0, h_idx]) + 1.0
    if dyn_l1 is not None:
      t0 = t0 + unpack.dst(dyn_l1[0])
    acc = unpack.dst(raw[h_idx]) * t0
    for k in (1, 2, 3):
      tk = unpack.dst(w[k, h_idx])
      if dyn_l1 is not None:
        tk = tk + unpack.dst(dyn_l1[k])
      acc = acc + unpack.dst(old[(p + 4 - k) & 3, h_idx]) * tk
    return acc * scale

  v_lo = _conv_half(0)
  ss_lo_l1 = pack(sfpu.sum(v_lo * v_lo, over=all))
  v_lo_l1 = pack(v_lo)
  v_hi = _conv_half(1)
  ss = unpack.dst(ss_lo_l1) + sfpu.sum(v_hi * v_hi, over=all)
  v_hi_l1 = pack(v_hi)

  k_norm = sfpu.minimum(rsqrt(ss + 1e-12) * math.sqrt(512.0), 1.0)
  v_norm = rsqrt(ss * (1.0 / 128.0) + 1e-6)
  norm_l1 = pack(cond(i == 0, lambda: k_norm, lambda: v_norm))
  return (
    pack(unpack.dst(v_lo_l1) * unpack.dst(norm_l1), dtype=bf16),
    pack(unpack.dst(v_hi_l1) * unpack.dst(norm_l1), dtype=bf16),
  )


@functools.cache
def kv_append_kernel(hkv: int):
  """One worker per (K/V stream, KV head): updates 4-tap sconv ring & appends normalized K/V row."""
  @kernel(cores=2 * hkv)
  def kv_append(
    qkv: Row[f32, "t8", 2, 4],
    kv_ring: Row[f32, 4, 2, "hkv", 2, 4],
    kv_w: Row[f32, 2, "hkv", 4, 2, 4],
    cache: Row[bf16, "hkv", "blocks", 2, 8, 16],
    pos: i32,
    *,
    full: bool,
    k_t8: int,
    dyn_row: int,
  ):
    ring_out = dram.update(kv_ring)
    cache_out = dram.update(cache)
    i, kv = core.id // hkv, core.id % hkv
    p = pos.clamp(0, (1 << 24) - 1)
    blk = (p // 16) % cache.tiles[1]
    row_in_blk = p % 16

    raw = noc.read(qkv[k_t8 + core.id], stages=1)
    w = noc.read(kv_w[i, kv], stages=1)
    ring_out[p & 3, i, kv] = raw

    def _fill_old(_, buf):
      for s in loop(4):
        for h_idx in loop(2):
          yield pack(unpack.dst(noc.read(kv_ring[s, i, kv, h_idx], stages=1)), add=buf[s, h_idx])

    old = fold(1, L1[Row[f32, 4, 2, 4]], _fill_old)

    if full:
      d_idx = dyn_row + 2 * i + kv // 4
      coeff_l1 = noc.read(qkv[d_idx // 8, (d_idx // 4) & 1, d_idx & 3], stages=1)
      base_lane = _float_const_from_bits((kv % 4) * 4, 4)
      coeff_v = unpack.dst(coeff_l1)
      dyn_l1 = [
        pack(sfpu.sum(sfpu.map(lambda cv, bl, _k=k: where(lane().cast(f32) == bl + float(_k), cv, 0.0), coeff_v, base_lane), over=all))
        for k in range(4)
      ]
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
    qkv: Row[f32, "t8", 2, 4],
    q_scale: Row[f32, "hq", 2, 4],
    r_scale: Row[f32, "hq"],
    rel: Tile[bf16, 16, "rel_blk"],
    tau: Row[f32, "ctx"],
    cache: Tile[bf16, "hkv", "blocks", 2, 8],
    attn_out: Row[bf16, "hq", 2, 4],
    pos: i32,
    *,
    global_attn: bool,
    extent: int = 1024,
    r_row: int = QKV_R_ROW,
    sink_row: int = QKV_SINK_ROW,
    static_iters: int | None = None,
  ):
    out = dram.update(attn_out)
    h = core.id % hq
    part = core.id // hq
    rx, ry = h // 10, h % 10
    hkv = cache.tiles[0]
    blocks = cache.tiles[1]
    rel_zero_slot = min(65, rel.tiles[1] - 1)
    max_pos = tau.tiles[0] * 16 - 1
    p = pos.clamp(0, max_pos)
    last_blk = p // 16
    p_in_blk = p % 16

    p_dst_l1 = pack(_float_const_from_bits(p_in_blk, 4))

    if global_attn:
      tau_row = unpack.dst(noc.read(tau[last_blk], stages=1))
      tau_l1 = pack(sfpu.sum(sfpu.map(lambda tv, pd: where(lane().cast(f32) == pd, tv, 0.0), tau_row, unpack.dst(p_dst_l1)), over=all))
    else:
      tau_l1 = None

    r_idx = r_row + h
    rv = unpack.dst(noc.read(qkv[r_idx // 8, (r_idx // 4) & 1, r_idx & 3], stages=1)) * unpack.dst(noc.read(r_scale[h], stages=1))
    r_scaled = rv * sfpu.minimum(rsqrt(sfpu.sum(rv * rv, over=all) + 1e-12) * 8.0, 1.0)
    if tau_l1 is not None:
      r_scaled = r_scaled * unpack.dst(tau_l1)
    rb = pack(r_scaled, dtype=bf16)

    q_lo = unpack.dst(noc.read(qkv[h, 0], stages=1)) * unpack.dst(noc.read(q_scale[h, 0], stages=1))
    q_ss_lo = pack(sfpu.sum(q_lo * q_lo, over=all))
    q_lo_l1 = pack(q_lo)
    q_hi = unpack.dst(noc.read(qkv[h, 1], stages=1)) * unpack.dst(noc.read(q_scale[h, 1], stages=1))
    q_ss = unpack.dst(q_ss_lo) + sfpu.sum(q_hi * q_hi, over=all)
    q_hi_l1 = pack(q_hi)
    q_norm = sfpu.minimum(rsqrt(q_ss + 1e-12) * math.sqrt(512.0), 1.0)
    if tau_l1 is not None:
      q_norm = q_norm * unpack.dst(tau_l1)
    q_norm_l1 = pack(q_norm)
    qb_lo = pack(unpack.dst(q_lo_l1) * unpack.dst(q_norm_l1), dtype=bf16)
    qb_hi = pack(unpack.dst(q_hi_l1) * unpack.dst(q_norm_l1), dtype=bf16)

    h_dst = _float_const_from_bits(h % 16, 4)
    sk_idx = sink_row + h // 16
    sink_val = sfpu.sum(
      sfpu.map(lambda sv, hd: where(lane().cast(f32) == hd, sv, 0.0), unpack.dst(noc.read(qkv[sk_idx // 8, (sk_idx // 4) & 1, sk_idx & 3], stages=1)), h_dst),
      over=all,
    )

    m0_l1 = pack(sink_val)
    l0_l1 = pack(dst.zeros((), face=1) + (1.0 / splits))
    o_lo0_l1 = pack(dst.zeros((4,), face=1))
    o_hi0_l1 = pack(dst.zeros((4,), face=1))

    first_blk = 0 if global_attn else (p + 1 - extent).clamp(0, max_pos) // 16
    n_blk = (last_blk - first_blk + 1).clamp(1, max_pos // 16 + 1)
    n_iters = static_iters if static_iters is not None else ((n_blk - part + splits - 1).clamp(0, max_pos // 16 + splits) // splits)
    win_blk = extent // 16
    kv_h = h // (hq // hkv)

    def _step(s_idx, m_l1, l_l1, o_lo_l1, o_hi_l1):
      t = part + s_idx * splits
      blk = (last_blk - t).clamp(0, max_pos // 16) % blocks
      rel_t = t.clamp(0, rel_zero_slot)
      pair = noc.read(cache[kv_h, blk], stages=2)
      weights = noc.read(rel[p_in_blk, rel_t], stages=2)

      def _score():
        bias = fpu.mvmul(dst.zeros((), face=1), unpack.b(rb), unpack.a(weights), fidelity=2)
        dot = fold(4, dst.zeros((), face=1), lambda j, a: fpu.mvmul(a, unpack.b(qb_lo[j]), unpack.a(pair[0, j], T=True), fidelity=2))
        dot = fold(4, dot, lambda j, a: fpu.mvmul(a, unpack.b(qb_hi[j]), unpack.a(pair[0, 4 + j], T=True), fidelity=2))
        s = dot * (128.0 ** -0.5) + bias
        s = cond(
          t == 0,
          lambda: sfpu.map(lambda sv, pd: where(lane().cast(f32) <= pd, sv, -1e30), s, unpack.dst(p_dst_l1)),
          lambda: s,
        )
        if not global_attn:
          s = cond(
            t == win_blk,
            lambda: sfpu.map(lambda sv, pd: where(lane().cast(f32) > pd, sv, -1e30), s, unpack.dst(p_dst_l1)),
            lambda: s,
          )
        return s

      s_val = cond(t < n_blk, _score, lambda: dst.zeros((), face=1) + (-1e30)) if static_iters is not None else _score()
      s_l1 = pack(s_val)
      m_v = unpack.dst(m_l1)
      s_v = unpack.dst(s_l1)
      peak_v = sfpu.maximum(m_v, sfpu.max(s_v, over=all))
      peak_l1 = pack(peak_v, add=(m_l1, False))
      alpha_l1 = pack(exp(m_v - peak_v))
      p_v = exp(unpack.dst(s_l1) - unpack.dst(peak_l1))
      l_next_l1 = pack(unpack.dst(l_l1) * unpack.dst(alpha_l1) + sfpu.sum(p_v, over=all), add=(l_l1, False))
      pb_l1 = pack(p_v, dtype=bf16)
      olo_next_l1 = pack(
        fpu.mvmul(unpack.dst(o_lo_l1) * unpack.dst(alpha_l1), unpack.b(pb_l1), unpack.a(pair[1, 0:4]), fidelity=2),
        add=(o_lo_l1, False),
      )
      ohi_next_l1 = pack(
        fpu.mvmul(unpack.dst(o_hi_l1) * unpack.dst(alpha_l1), unpack.b(pb_l1), unpack.a(pair[1, 4:8]), fidelity=2),
        add=(o_hi_l1, False),
      )
      return peak_l1, l_next_l1, olo_next_l1, ohi_next_l1

    m_f, l_f, olo_f, ohi_f = fold(n_iters, (m0_l1, l0_l1, o_lo0_l1, o_hi0_l1), _step)
    gm = noc.gather(m_f, root=(rx, ry), at=part, count=splits)
    gl = noc.gather(l_f, root=(rx, ry), at=part, count=splits)
    golo = noc.gather(olo_f, root=(rx, ry), at=part, count=splits)
    gohi = noc.gather(ohi_f, root=(rx, ry), at=part, count=splits)

    with on(part == 0):
      hd = core.id
      ms = fold(splits, dst.zeros((), face=1) + (-1e30), lambda i, a: sfpu.maximum(a, unpack.dst(gm[i])))
      ms_l1 = pack(ms)
      l_tot = fold(splits, dst.zeros((), face=1), lambda i, a: a + unpack.dst(gl[i]) * exp(unpack.dst(gm[i]) - unpack.dst(ms_l1)))
      inv_l_l1 = pack(1.0 / l_tot)
      for half in loop(2):
        o_tot = fold(
          splits,
          dst.zeros((4,), face=1),
          lambda i, a: a + cond(half == 0, lambda: unpack.dst(golo[i]), lambda: unpack.dst(gohi[i])) * exp(unpack.dst(gm[i]) - unpack.dst(ms_l1)),
        )
        out[hd, half] = pack(o_tot * unpack.dst(inv_l_l1) * sigmoid(unpack.dst(noc.read(qkv[hq + hd, half], stages=1))), dtype=bf16)
    return out

  return kv_attend


@functools.cache
def attn_out_kernel(in_l1: bool, tp: int):
  """128-core (16 output groups x 8 K-splits) attention output projection."""
  if tp == 1:
    if in_l1:
      @kernel(cores=128)
      def attn_out_l1_tp1(
        attn: Row[bf16, 8, "k_per"],
        W: L1[Tile[bf16, 3, "k_per", 3]],
        ring: Row[f32, 4, 16, 3, 3],
        w: Row[f32, 16, 4, 3, 3],
        streams: Row[f32, 9, 16, 3, 3],
        pos: i32,
        *,
        row: int,
        boundary: bool,
      ):
        ring_out, streams_out = dram.update(ring), dram.update(streams)
        out_g, kp = core.id % 16, core.id // 16
        rx, ry = out_g // 10, out_g % 10
        k_per = W.tiles[1]
        p = pos.clamp(0, (1 << 24) - 1)
        attn_l1 = noc.read(attn, multicast=all_cores())

        def _fill(_, buf):
          for j in loop(3):
            acc = fold(k_per, dst.zeros((3,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(attn_l1[kp, k]), unpack.a(W[j, k]), fidelity=2))
            yield pack(acc, add=buf[j])

        part = fold(1, L1[Row[f32, 3, 3]], _fill)
        parts = noc.gather(part, root=(rx, ry), at=kp, count=8)
        with on(kp == 0):
          g = core.id
          for j in loop(3):
            x = fold(8, dst.zeros((3,), face=1), lambda k, a: a + unpack.dst(parts[k, j]))
            ring_out[p & 3, g, j] = pack(x)
            y = x * (unpack.dst(noc.read(w[g, 0, j], stages=1)) + 1.0)
            for k in (1, 2, 3):
              y = y + unpack.dst(noc.read(ring[(p + 4 - k) & 3, g, j], stages=1)) * unpack.dst(noc.read(w[g, k, j], stages=1))
            y = y * (1.0 / math.sqrt(5.0))
            if not boundary:
              y = y + unpack.dst(noc.read(streams[row, g, j], stages=1))
            streams_out[row, g, j] = pack(y)
        return ring_out, streams_out

      return attn_out_l1_tp1

    @kernel(cores=128)
    def attn_out_dram_tp1(
      attn: Row[bf16, 8, "k_per"],
      W: Tile[bf16, 16, 8, 3, "k_per", 3],
      ring: Row[f32, 4, 16, 3, 3],
      w: Row[f32, 16, 4, 3, 3],
      streams: Row[f32, 9, 16, 3, 3],
      pos: i32,
      *,
      row: int,
      boundary: bool,
    ):
      ring_out, streams_out = dram.update(ring), dram.update(streams)
      out_g, kp = core.id % 16, core.id // 16
      rx, ry = out_g // 10, out_g % 10
      k_per = W.tiles[3]
      p = pos.clamp(0, (1 << 24) - 1)
      attn_l1 = noc.read(attn, multicast=all_cores())

      def _fill(_, buf):
        for j in loop(3):
          wt = noc.read(W[out_g, kp, j], stages=2)
          acc = fold(k_per, dst.zeros((3,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(attn_l1[kp, k]), unpack.a(wt[k]), fidelity=2))
          yield pack(acc, add=buf[j])

      part = fold(1, L1[Row[f32, 3, 3]], _fill)
      parts = noc.gather(part, root=(rx, ry), at=kp, count=8)
      with on(kp == 0):
        g = core.id
        for j in loop(3):
          x = fold(8, dst.zeros((3,), face=1), lambda k, a: a + unpack.dst(parts[k, j]))
          ring_out[p & 3, g, j] = pack(x)
          y = x * (unpack.dst(noc.read(w[g, 0, j], stages=1)) + 1.0)
          for k in (1, 2, 3):
            y = y + unpack.dst(noc.read(ring[(p + 4 - k) & 3, g, j], stages=1)) * unpack.dst(noc.read(w[g, k, j], stages=1))
          y = y * (1.0 / math.sqrt(5.0))
          if not boundary:
            y = y + unpack.dst(noc.read(streams[row, g, j], stages=1))
          streams_out[row, g, j] = pack(y)
      return ring_out, streams_out

    return attn_out_dram_tp1

  if in_l1:
    @kernel(cores=128)
    def attn_out_l1_tp2(attn: Row[bf16, 8, "k_per"], W: L1[Tile[bf16, 3, "k_per", 3]]):
      out_g, kp = core.id % 16, core.id // 16
      rx, ry = out_g // 10, out_g % 10
      k_per = W.tiles[1]
      attn_l1 = noc.read(attn, multicast=all_cores())

      def _fill(_, buf):
        for j in loop(3):
          acc = fold(k_per, dst.zeros((3,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(attn_l1[kp, k]), unpack.a(W[j, k]), fidelity=2))
          yield pack(acc, add=buf[j])

      part = fold(1, L1[Row[f32, 3, 3]], _fill)
      parts = noc.gather(part, root=(rx, ry), at=kp, count=8)

      def _reduce(_, buf):
        for j in loop(3):
          v = cond(
            kp == 0,
            lambda: fold(8, dst.zeros((3,), face=1), lambda k, a: a + unpack.dst(parts[k, j])),
            lambda: dst.zeros((3,), face=1),
          )
          yield pack(v, add=buf[j])

      return fold(1, L1[Row[f32, 3, 3]], _reduce)

    return attn_out_l1_tp2

  @kernel(cores=128)
  def attn_out_dram_tp2(attn: Row[bf16, 8, "k_per"], W: Tile[bf16, 16, 8, 3, "k_per", 3]):
    out_g, kp = core.id % 16, core.id // 16
    rx, ry = out_g // 10, out_g % 10
    k_per = W.tiles[3]
    attn_l1 = noc.read(attn, multicast=all_cores())

    def _fill(_, buf):
      for j in loop(3):
        wt = noc.read(W[out_g, kp, j], stages=2)
        acc = fold(k_per, dst.zeros((3,), face=1), lambda k, a: fpu.mvmul(a, unpack.b(attn_l1[kp, k]), unpack.a(wt[k]), fidelity=2))
        yield pack(acc, add=buf[j])

    part = fold(1, L1[Row[f32, 3, 3]], _fill)
    parts = noc.gather(part, root=(rx, ry), at=kp, count=8)

    def _reduce(_, buf):
      for j in loop(3):
        v = cond(
          kp == 0,
          lambda: fold(8, dst.zeros((3,), face=1), lambda k, a: a + unpack.dst(parts[k, j])),
          lambda: dst.zeros((3,), face=1),
        )
        yield pack(v, add=buf[j])

    return fold(1, L1[Row[f32, 3, 3]], _reduce)

  return attn_out_dram_tp2


@kernel(cores=16)
def attn_ar_residual(
  ar_l1: L1[Row[f32, 3, 3]],
  ring: Row[f32, 4, 16, 3, 3],
  w: Row[f32, 16, 4, 3, 3],
  streams: Row[f32, 9, 16, 3, 3],
  pos: i32,
  *,
  row: int,
  boundary: bool,
):
  """16-core 2x400G Ethernet AllReduce via noc.exchange (zero DRAM roundtrip) + sconv residual."""
  ring_out, streams_out = dram.update(ring), dram.update(streams)
  c = core.id
  p = pos.clamp(0, (1 << 24) - 1)
  peer = noc.exchange(ar_l1)
  for j in loop(3):
    x = unpack.dst(ar_l1[j]) + unpack.dst(peer[j])
    ring_out[p & 3, c, j] = pack(x)
    y = x * (unpack.dst(noc.read(w[c, 0, j], stages=1)) + 1.0)
    for k in (1, 2, 3):
      y = y + unpack.dst(noc.read(ring[(p + 4 - k) & 3, c, j], stages=1)) * unpack.dst(noc.read(w[c, k, j], stages=1))
    y = y * (1.0 / math.sqrt(5.0))
    if not boundary:
      y = y + unpack.dst(noc.read(streams[row, c, j], stages=1))
    streams_out[row, c, j] = pack(y)
  return ring_out, streams_out


def _topk8_core(scores_l1, bias, scale: float, *, k_steps: int = 8):
  """Exact 128-expert top-k (default k=8) selection + weight normalization on a single worker."""
  def _fill_ln(_, buf):
    for f in loop(8):
      f_off = _float_const_from_bits(f, 3) * 16.0
      yield pack(sfpu.map(lambda fo: lane().cast(f32) + fo, f_off), add=buf[f])

  ln_l1 = fold(1, L1[Row[f32, 8]], _fill_ln)
  key_lo_init = pack(unpack.dst(scores_l1[0:4]) + unpack.dst(bias[0:4]))
  key_hi_init = pack(unpack.dst(scores_l1[4:8]) + unpack.dst(bias[4:8]))
  ids_init = pack(dst.zeros((), face=1))
  wts_init = pack(dst.zeros((), face=1))

  def _k_step(k, key_lo, key_hi, ids_l1, wts_l1):
    mx_lo = sfpu.max(unpack.dst(key_lo), over=all)
    mx_hi = sfpu.max(unpack.dst(key_hi), over=all)
    mx_l1 = pack(sfpu.maximum(mx_lo, mx_hi))

    neg_lo = sfpu.max(sfpu.map(lambda v, l, m: where(v < m, -999.0, -l), unpack.dst(key_lo), unpack.dst(ln_l1[0:4]), unpack.dst(mx_l1)), over=all)
    neg_lo_l1 = pack(neg_lo)
    neg_hi = sfpu.max(sfpu.map(lambda v, l, m: where(v < m, -999.0, -l), unpack.dst(key_hi), unpack.dst(ln_l1[4:8]), unpack.dst(mx_l1)), over=all)
    best_id_l1 = pack(sfpu.max(-sfpu.maximum(unpack.dst(neg_lo_l1), neg_hi), over=all))

    sc_lo = sfpu.sum(sfpu.map(lambda s, l, bi: where(l == bi, s, 0.0), unpack.dst(scores_l1[0:4]), unpack.dst(ln_l1[0:4]), unpack.dst(best_id_l1)), over=all)
    sc_lo_l1 = pack(sc_lo)
    sc_hi = sfpu.sum(sfpu.map(lambda s, l, bi: where(l == bi, s, 0.0), unpack.dst(scores_l1[4:8]), unpack.dst(ln_l1[4:8]), unpack.dst(best_id_l1)), over=all)
    best_sc_l1 = pack(unpack.dst(sc_lo_l1) + sc_hi)

    key_lo_n = pack(sfpu.map(lambda v, l, bi: where(l == bi, -1e30, v), unpack.dst(key_lo), unpack.dst(ln_l1[0:4]), unpack.dst(best_id_l1)), add=(key_lo, False))
    key_hi_n = pack(sfpu.map(lambda v, l, bi: where(l == bi, -1e30, v), unpack.dst(key_hi), unpack.dst(ln_l1[4:8]), unpack.dst(best_id_l1)), add=(key_hi, False))
    k_f = _float_const_from_bits(k, 3)
    ids_n = pack(unpack.dst(ids_l1) + sfpu.map(lambda bi, kv: where(lane().cast(f32) == kv, bi, 0.0), unpack.dst(best_id_l1), k_f), add=(ids_l1, False))
    wts_n = pack(unpack.dst(wts_l1) + sfpu.map(lambda bs, kv: where(lane().cast(f32) == kv, bs, 0.0), unpack.dst(best_sc_l1), k_f), add=(wts_l1, False))
    return key_lo_n, key_hi_n, ids_n, wts_n

  _, _, ids_f_l1, wts_f_l1 = fold(k_steps, (key_lo_init, key_hi_init, ids_init, wts_init), _k_step)
  wts_v = unpack.dst(wts_f_l1)
  wts_norm = wts_v / (sfpu.sum(wts_v, over=all) + 1e-20) * scale
  return unpack.dst(ids_f_l1).cast(i32), wts_norm


@functools.cache
def route_topk8_kernel(in_l1: bool):
  """138-core MoE router + exact top-8 selection + persistent L1 broadcast."""
  def _body(src, gamma, W, bias, hn_dram, logits_dram, ids_dram, wts_dram, query, n_s: int, scale: float):
    hn_out = dram.update(hn_dram)
    logits_out = dram.update(logits_dram)
    ids_out = dram.update(ids_dram)
    wts_out = dram.update(wts_dram)

    s_l1 = noc.read(src[:n_s], multicast=all_cores())
    g_l1 = noc.read(gamma[:1], multicast=all_cores())
    q_l1 = noc.read(query[:1], multicast=all_cores()) if query is not None else None
    hn_all = _prepare_normed_l1(s_l1, g_l1, q_l1, n_s, 1)

    with on(core.id == 0):
      for c in loop(N_CHUNKS):
        hn_out[c] = hn_all[0, c]

    active = core.id < 128
    out_i = core.id % 8
    kp = (core.id // 8).clamp(0, 15)

    def _proj():
      wt = W if in_l1 else noc.read(W[out_i, kp], stages=1)
      k0 = kp * 9

      def _kstep(k, acc):
        idx_k = k0 + k
        return fpu.mvmul(acc, unpack.b(hn_all[0, idx_k // 4, idx_k % 4]), unpack.a(wt[k, 0]), fidelity=2)

      return fold(9, dst.zeros((), face=1), _kstep)

    part = pack(cond(active, _proj, lambda: dst.zeros((), face=1)))
    lg = noc.gather(part, root=(0, 0), at=(kp * 8 + out_i).clamp(0, 127), count=128, where=active)

    with on(core.id == 0):
      for f in loop(8):
        logits_out[f] = pack(fold(16, dst.zeros((), face=1), lambda p, a: a + unpack.dst(lg[p * 8 + f])))

    def _topk_on_root():
      def _fill_scores(_, buf):
        for f in loop(8):
          acc = fold(16, dst.zeros((), face=1), lambda p, a: a + unpack.dst(lg[p * 8 + f]))
          yield pack(sigmoid(acc), add=buf[f])

      scores_l1 = fold(1, L1[Row[f32, 8]], _fill_scores)
      return _topk8_core(scores_l1, bias, scale)

    ids_dst, wts_dst = cond(
      core.id == 0,
      _topk_on_root,
      lambda: (dst.zeros((), dtype=i32, face=1), dst.zeros((), face=1)),
    )
    ids_p = pack(ids_dst, dtype=i32)
    wts_p = pack(wts_dst)
    with on(core.id == 0):
      ids_out[0] = ids_p
      wts_out[0] = wts_p
    ids_b = noc.broadcast(ids_p, group=all_cores(root=(0, 0)))
    wts_b = noc.broadcast(wts_p, group=all_cores(root=(0, 0)))
    return hn_out, logits_out, ids_out, wts_out, ids_b, wts_b

  if in_l1:
    @kernel(cores=CORES)
    def route_topk8_l1(
      src: Row[f32, "s_rows", N_CHUNKS, 4], gamma: Row[f32, 1, N_CHUNKS, 4], W: L1[Tile[bf16, 9, 1]],
      bias: L1[Row[f32, 8]], hn_dram: Row[bf16, N_CHUNKS, 4], logits_dram: Row[f32, 8],
      ids_dram: Row[i32], wts_dram: Row[f32], query: Row[f32, 1, N_CHUNKS, 4] = None,
      *, n_s: int = 1, scale: float = 8.0,
    ):
      return _body(src, gamma, W, bias, hn_dram, logits_dram, ids_dram, wts_dram, query, n_s, scale)
    return route_topk8_l1

  @kernel(cores=CORES)
  def route_topk8_dram(
    src: Row[f32, "s_rows", N_CHUNKS, 4], gamma: Row[f32, 1, N_CHUNKS, 4], W: Tile[bf16, 8, 16, 9, 1],
    bias: L1[Row[f32, 8]], hn_dram: Row[bf16, N_CHUNKS, 4], logits_dram: Row[f32, 8],
    ids_dram: Row[i32], wts_dram: Row[f32], query: Row[f32, 1, N_CHUNKS, 4] = None,
    *, n_s: int = 1, scale: float = 8.0,
  ):
    return _body(src, gamma, W, bias, hn_dram, logits_dram, ids_dram, wts_dram, query, n_s, scale)
  return route_topk8_dram


@kernel(cores=CORES)
def moe_up(
  hn: Row[bf16, 12, 12],
  W: Tile[bfp4 | bfp8, "E", 2, "n_blk", 12, 12, 4],
  ids: L1[Row[i32]],
  wts: L1[Row[f32]],
  act: Row[bf16, "jobs", 4],
  *,
  gate_cap: float = 4.0,
  up_cap: float = 25.0,
):
  """138-core MoE gate+up GEMV + SwiGLU softcap."""
  out = dram.update(act)
  n_blk = W.tiles[2]
  fid = 1 if W.dtype is bfp4 else 2
  total_jobs = 8 * n_blk
  hn_l1 = noc.read(hn, multicast=all_cores())

  def _run_job(job):
    e = (job // n_blk).clamp(0, 7)
    nb = job % n_blk
    expert = scalar(ids, e, clamp=(0, W.tiles[0] - 1))

    def _slab(s, g, u):
      wg = noc.read(W[expert, 0, nb, s], stages=3)
      wu = noc.read(W[expert, 1, nb, s], stages=3)
      for k in range(12):
        b = unpack.b(hn_l1[s, k])
        g = fpu.mvmul(g, b, unpack.a(wg[k], T=True), fidelity=fid)
        u = fpu.mvmul(u, b, unpack.a(wu[k], T=True), fidelity=fid)
      return g, u

    g, u = fold(12, (dst.zeros((4,), face=1), dst.zeros((4,), face=1)), _slab)
    e_dst = _float_const_from_bits(e, 3)
    w_e = sfpu.sum(sfpu.map(lambda wv, ed: where(lane().cast(f32) == ed, wv, 0.0), unpack.dst(wts), e_dst), over=all)
    up = tanh(u * (1.0 / up_cap)) * w_e
    out[job] = pack(tanh(g * (1.0 / gate_cap)) * up * sigmoid(g) * (gate_cap * up_cap), dtype=bf16)

  for job in shard(total_jobs):
    _run_job(job)
  return out


@kernel(cores=CORES)
def moe_down(
  act: Row[bf16, 8, "n_slabs", 12],
  W: Tile[bfp4 | bfp8, "E", 36, "n_slabs", 12, 4],
  ids: L1[Row[i32]],
  parts: Row[f32, 288, 4],
):
  """138-core MoE down GEMV."""
  out = dram.update(parts)
  n_slabs = W.tiles[2]
  fid = 1 if W.dtype is bfp4 else 2
  act_l1 = noc.read(act, multicast=all_cores())

  for job in shard(8 * 36):
    e = (job // 36).clamp(0, 7)
    nb = job % 36
    expert = scalar(ids, e, clamp=(0, W.tiles[0] - 1))

    def _slab(s, acc):
      wt = noc.read(W[expert, nb, s], stages=3)
      for k in range(12):
        acc = fpu.mvmul(acc, unpack.b(act_l1[e, s, k]), unpack.a(wt[k], T=True), fidelity=fid)
      return acc

    out[job] = pack(fold(n_slabs, dst.zeros((4,), face=1), _slab))
  return out


@kernel(cores=72)
def moe_add(
  parts: Row[f32, 8, 72, 2],
  ring: Row[f32, 4, 72, 2],
  w: Row[f32, 72, 4, 2],
  streams: Row[f32, 9, 72, 2],
  pos: i32,
  *,
  row: int,
):
  """72-core TP=1 MoE 8-expert reduce + 4-tap sconv residual via dram.update."""
  ring_out, streams_out = dram.update(ring), dram.update(streams)
  c = core.id
  p = pos.clamp(0, (1 << 24) - 1)
  x = fold(8, dst.zeros((2,), face=1), lambda e, acc: acc + unpack.dst(noc.read(parts[e, c], stages=2)))
  ring_out[p & 3, c] = pack(x)
  y = x * (unpack.dst(noc.read(w[c, 0], stages=1)) + 1.0)
  for k in (1, 2, 3):
    y = y + unpack.dst(noc.read(ring[(p + 4 - k) & 3, c], stages=1)) * unpack.dst(noc.read(w[c, k], stages=1))
  y = y * (1.0 / math.sqrt(5.0)) + unpack.dst(noc.read(streams[row, c], stages=1))
  streams_out[row, c] = pack(y)
  return ring_out, streams_out


@kernel(cores=16)
def moe_add_tp2(
  parts: Row[f32, 8, 16, 3, 3],
  ring: Row[f32, 4, 16, 3, 3],
  w: Row[f32, 16, 4, 3, 3],
  streams: Row[f32, 9, 16, 3, 3],
  pos: i32,
  *,
  row: int,
):
  """16-core TP=2 MoE reduce + 2x400G Ethernet noc.exchange AllReduce + 4-tap sconv residual."""
  ring_out, streams_out = dram.update(ring), dram.update(streams)
  c = core.id
  p = pos.clamp(0, (1 << 24) - 1)

  def _sum_local(_, buf):
    for j in loop(3):
      acc = fold(8, dst.zeros((3,), face=1), lambda e, a: a + unpack.dst(noc.read(parts[e, c, j], stages=2)))
      yield pack(acc, add=buf[j])

  local = fold(1, L1[Row[f32, 3, 3]], _sum_local)
  peer = noc.exchange(local)
  for j in loop(3):
    x = unpack.dst(local[j]) + unpack.dst(peer[j])
    ring_out[p & 3, c, j] = pack(x)
    y = x * (unpack.dst(noc.read(w[c, 0, j], stages=1)) + 1.0)
    for k in (1, 2, 3):
      y = y + unpack.dst(noc.read(ring[(p + 4 - k) & 3, c, j], stages=1)) * unpack.dst(noc.read(w[c, k, j], stages=1))
    y = y * (1.0 / math.sqrt(5.0)) + unpack.dst(noc.read(streams[row, c, j], stages=1))
    streams_out[row, c, j] = pack(y)
  return ring_out, streams_out


@kernel(cores=CORES)
def unembed(
  src: Row[f32, 9, N_CHUNKS, 4],
  gamma: Row[f32, 1, N_CHUNKS, 4],
  query: Row[f32, 1, N_CHUNKS, 4],
  W: Tile[bf16 | bfp8, "blocks", 18, 8, 4],
  logits: Row[f32, "blocks", 4],
  best_v: Row[f32, CORES, 4],
  best_i: Row[i32, CORES, 4],
  *,
  n_s: int = 5,
  cap: float = 30.0,
):
  """138-core LM head GEMV with tanh softcapping, full logits output, and per-core argmax tracking."""
  logits_out = dram.update(logits)
  bv_out = dram.update(best_v)
  bi_out = dram.update(best_i)
  is_bfp = W.dtype in dtypes.bfps

  s_l1 = noc.read(src[:n_s], multicast=all_cores())
  g_l1 = noc.read(gamma[:1], multicast=all_cores())
  q_l1 = noc.read(query[:1], multicast=all_cores())
  xs = _prepare_normed_l1(s_l1, g_l1, q_l1, n_s, 1)

  fid = _fast_core_id()
  base, more = divmod(W.tiles[0], CORES)
  n_jobs = where(fid < more, base + 1, base)

  def _job_step(step, top, at):
    job = (fid + step * CORES).clamp(0, W.tiles[0] - 1)

    def _slab(s, acc):
      wt = noc.read(W[job, s], stages=2)
      for k in range(8):
        idx_k = s * 8 + k
        acc = fpu.mvmul(acc, unpack.b(xs[0, idx_k // 4, idx_k % 4]), unpack.a(wt[k], T=is_bfp), fidelity=2)
      return acc

    raw = fold(18, dst.zeros((4,), face=1), _slab)
    v = tanh(raw * (1.0 / cap)) * cap
    logits_out[job] = pack(v, stages=2)
    job_f = _float_const_from_bits(job, 12)
    at_next = sfpu.map(lambda t, vv, a, jf: where(t < vv, jf, a), top, v, at, job_f)
    top_next = sfpu.maximum(top, v)
    return top_next, at_next

  top_f, at_f = fold(n_jobs, (dst.zeros((4,), face=1) + (-1e30), dst.zeros((4,), face=1)), _job_step)
  bv_out[core.id] = pack(top_f)
  bi_out[core.id] = pack(at_f.cast(i32), dtype=i32)
  return logits_out, bv_out, bi_out


@kernel(cores=1)
def next_token(
  best_v: Row[f32, "n_c", 4],
  best_i: Row[i32, "n_c", 4],
  tokens: Row[i32, "ctx"],
  out_tok: Row[i32],
  pos: i32,
  *,
  vocab_offset: int = 0,
  tp: int = 1,
):
  """1-core exact greedy argmax reduction (+ TP=2 Ethernet noc.exchange merge) updating tokens[pos+1]."""
  tokens_out = dram.update(tokens)
  out_upd = dram.update(out_tok)
  n_c = best_v.tiles[0]

  def _red_core(i, top, at):
    v = unpack.dst(noc.read(best_v[i], stages=2))
    av = unpack.dst(noc.read(best_i[i], stages=2)).cast(f32)
    at_n = sfpu.map(lambda t, vv, a, avv: where(t < vv, avv, a), top, v, at, av)
    return sfpu.maximum(top, v), at_n

  top, at = fold(n_c, (dst.zeros((4,), face=1) + (-1e30), dst.zeros((4,), face=1)), _red_core)
  max_v = sfpu.max(top, over=all)
  best_neg_id = dst.zeros((), face=1) + (-1e30)
  for f in range(4):
    cand = sfpu.map(
      lambda tv, mv, av, _off=float(f * 16): where(tv < mv, -1e30, -(av * 64.0 + _off + lane().cast(f32))),
      top[f], max_v, at[f],
    )
    best_neg_id = sfpu.maximum(best_neg_id, sfpu.max(cand, over=all))
  local_tok = (-best_neg_id).cast(i32) + vocab_offset

  if tp > 1:
    lv_l1 = pack(max_v)
    lt_l1 = pack(local_tok, dtype=i32)
    pv_l1 = noc.exchange(lv_l1)
    pt_l1 = noc.exchange(lt_l1)
    lv, pv = unpack.dst(lv_l1), unpack.dst(pv_l1)
    lt, pt = unpack.dst(lt_l1), unpack.dst(pt_l1)
    tok = pack(sfpu.map(lambda a, b, ta, tb: where((a > b) | ((a == b) & (ta < tb)), ta, tb), lv, pv, lt, pt), dtype=i32)
  else:
    tok = pack(local_tok, dtype=i32)

  tokens_out[pos.clamp(0, tokens.tiles[0] - 2) + 1] = tok
  out_upd[0] = tok
  return tokens_out, out_upd


__all__ = [
  "CORES", "WIDTH", "NT", "N_CHUNKS", "WEIGHTS", "QKV_BLOCKS",
  "QKV_K_ROW", "QKV_R_ROW", "QKV_SINK_ROW", "QKV_DYN_ROW",
  "qkv_layout", "faces_bf16", "rel_faces", "bf16_to_bfp8", "quantize_bfp8", "zero_tiles",
  "embed", "copy_rows", "mix_messages", "controller", "qkv_project",
  "kv_append_kernel", "kv_attend_kernel", "attn_out_kernel", "attn_ar_residual",
  "route_topk8_kernel", "moe_up", "moe_down", "moe_add", "moe_add_tp2", "unembed", "next_token",
]
