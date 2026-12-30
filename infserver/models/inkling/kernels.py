"""Inkling 2 Mini, a looped MoE transformer."""
import math
from types import SimpleNamespace
import tinybh as bh
from tinybh import dtypes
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


def _schedule(g, n):
  """Interleave GEMV jobs over the grid, giving the remainder to rows nearest the DRAM banks."""
  c = g.core
  worker = (c.y >= 8).where((9 - c.y) * 13 + c.x, 26 + (7 - c.y) * 14 + c.x)
  base, extra = divmod(n, CORES)
  return worker, base + (worker < extra)


def _jobs(g, n):
  worker, count = _schedule(g, n)
  if n <= CORES:
    with g.when(worker < n): yield worker.clamp(0, n - 1)
  else:
    for i in g.loop(count): yield (worker + i * CORES).clamp(0, n - 1)


def _pick(v, i):
  return (bh.splat(i) == bh.lane_col()).where(v, 0.).sum()


def _inv_rms(g, x):
  for k, s in g.loop(NT, carry=dict(ss=bh.zeros((16, 16)))): s.next(ss=s.ss + x[k] * x[k])
  return (s.ss.sum() / WIDTH + 1e-6).rsqrt()


def _mix(g, rows, query, out=None):
  """AttnRes depth attention on nine contiguous faces per 2304-element stream."""
  n = rows.shape[0]
  for i, state in g.loop(n, carry=dict(scores=bh.full((1, 16), -1e30), inv=bh.zeros((1, 16)))):
    for k, dot in g.loop(NT, carry=dict(ss=bh.zeros((16, 16)), qx=bh.zeros((16, 16)))):
      x = rows[i, k]
      dot.next(ss=dot.ss + x * x, qx=dot.qx + x * query[k])
    inv = (dot.ss.sum() / WIDTH + 1e-6).rsqrt()
    score = dot.qx.sum() * inv / math.sqrt(WIDTH)
    mask = bh.splat(i) == bh.lane_col()
    state.next(scores=mask.where(score, state.scores), inv=mask.where(inv, state.inv))
  ex = (state.scores - state.scores.max()).exp()
  weights = (ex / ex.sum() * state.inv).pack()
  coeffs = [weights.bcast(col=i).bcast(row=0) for i in range(n)]
  if out is None: out = g.l1((NT, 16, 16))
  for k in g.loop(NT): out[k] = sum(rows[i, k] * w for i, w in enumerate(coeffs))
  return out


def _prepare(g, src, gamma, query, n_s, n_rows, out=None):
  rows = src.view(-1, NT, 16, 16)[:n_s].mcast()
  scales = gamma.view(-1, NT, 16, 16)[:n_rows].mcast()
  q = None if query is None else query.view(-1, NT, 16, 16)[:n_rows].mcast()
  if out is None: out = g.l1((n_rows, NT, 16, 16), dtypes.bf16)
  for r in g.loop(n_rows):
    x = rows[r] if q is None else _mix(g, rows, q[r])
    inv = _inv_rms(g, x).bcast(row=0)
    for k in g.loop(NT): out[r, k] = x[k] * inv * scales[r, k]
  return out.view(n_rows, 144, 1, 16)


def _gemv(g, x, weights, slab, stages=4, fidelity=2):
  """Stream a K slab at a time. The packed BFP matrices have transposed faces."""
  n, width = weights.shape[:2]
  assert n % slab == 0
  for s, state in g.loop(n // slab, carry=dict(acc=bh.zeros((width, 1, 16)))):
    base = s * slab
    wt = weights[base:base + slab].read(depth=stages)
    for k, a in g.loop(slab, carry=dict(v=state.acc)):
      a.next(v=a.v + x[base + k].matmul(wt[k], T=weights.dtype in dtypes.bfps, fidelity=fidelity))
    state.next(acc=a.v)
  return state.acc


@bh.kernel(cores=1)
def embed(g, table, tokens, gamma, streams):
  tok = tokens[g.param("pos", 0, tokens.shape[0])].read().scalar()
  x = table.view(-1, NT, 16, 16)[tok].read()
  scale = gamma.view(NT, 16, 16).read()
  inv = _inv_rms(g, x).bcast(row=0)
  out = streams.view(-1, NT, 16, 16)
  for k in g.loop(NT): out[0, k] = x[k] * inv * scale[k]
  return streams


@bh.kernel(cores=NT)
def copy_rows(g, streams, *, moves):
  for a, b in moves: streams[b, g.core.id] = streams[a, g.core.id].read()
  return streams


@bh.kernel(cores=48)
def mix_messages(g, streams, queries, messages, *, row):
  rows = streams.view(-1, NT, 16, 16)[row:row + 2].mcast()
  q = queries.view(-1, NT, 16, 16)[g.core.id].read()
  messages.view(-1, NT, 16, 16)[g.core.id] = _mix(g, rows, q)
  return messages


def control_fused(g, streams, queries, messages, W_down, W_fg, gated, *, n, first, n_s):
  """Each controller pairs 18 depth-attention workers with 18 message workers."""
  idx = g.core.id
  j, local = idx // 36, idx % 36
  mixed = local < 18
  peer = (local + 18) % 36
  partner = j * 36 + peer
  root = j * 36
  rows = streams.view(-1, NT, 16, 16)[:n_s].mcast()
  q = queries.view(-1, NT, 16, 16).mcast()
  msg = messages.view(-1, NT, 16, 16)[first:first + n].mcast()
  down, fg = W_down[idx].read(), W_fg[idx].read()
  row = g.l1((NT, 16, 16))
  with g.when(mixed):
    _mix(g, rows, q[j % queries.shape[0]], out=row)
  with g.otherwise():
    for k in g.loop(NT): row[k] = msg[j, k]
  chunks = row.view(36, 4, 1, 16)
  other = chunks[peer].send(to=(partner // 10, partner % 10))
  inv = _inv_rms(g, row)
  start = local % 18 * 2
  xb = g.l1((2, 4, 1, 16), dtypes.bf16)
  for i in g.loop(2): xb[i] = chunks[start + i] * inv
  xbv = xb.view(8, 1, 16)
  for k, s in g.loop(8, carry=dict(acc=bh.zeros((4, 1, 16)))): s.next(acc=s.acc + xbv[k].matmul(down[k], fidelity=2))
  parts = s.acc.pack().gather(root=(root // 10, root % 10), at=local, count=36)
  for k, s in g.loop(36, carry=dict(acc=bh.zeros((4, 1, 16)))): s.next(acc=s.acc + parts[k])
  total = (local == 0).where(s.acc, 0.).pack(dtypes.bf16)
  hid = total.mcast() if n == 1 else total.gather(root=(0, 0), at=j, count=3, when=local == 0).mcast()[j]
  def gate(i):
    for k, s in g.loop(4, carry=dict(acc=bh.zeros((4, 1, 16)))): s.next(acc=s.acc + hid[k].matmul(fg[i, k], fidelity=2))
    return s.acc.tanh()
  a, b = mixed.where(chunks[local], other), mixed.where(other, chunks[local])
  gated[j, local] = (1. - gate(0)) * a + gate(1) * b
  return gated


def controller(n):
  if n not in (1, 3): raise ValueError("expected one or three controllers")
  return bh.kernel(control_fused, cores=36 * n, n=n)


@bh.kernel(cores=CORES)
def qkv_project(g, src, gamma, W, y, query=None, *, x_map, n_s, fidelity=2):
  n, n_rows = W.shape[0], len({r for _, r in x_map})
  xs = _prepare(g, src, gamma, query, n_s, n_rows)
  weights = W.view(n, 144, 2, 16, 16)
  for job in _jobs(g, n):
    r = 0
    for start, i in x_map[1:]: r = (job >= start).where(i, r)
    y[job] = _gemv(g, xs[r], weights[job], 4, fidelity=fidelity)
  return y


def _sconv(g, x, old, taps, pos, dyn=None, offset=0, group=()):
  """Four-tap temporal convolution over a circular history, with optional dynamic weights."""
  def tap(k):
    w = taps[k, *group]
    return w if dyn is None else w + _pick(dyn, offset + k)
  if dyn is None:
    for k, s in g.loop(3, carry=dict(y=x * (taps[0, *group] + 1.))):
      s.next(y=s.y + old[(pos + 3 - k) & 3, *group] * taps[k + 1, *group])
    return s.y / math.sqrt(5.)
  y = x * (tap(0) + 1.)
  for k in (1, 2, 3): y = y + old[(pos + 4 - k) & 3, *group] * tap(k)
  return y / 3.


def kv_append(g, qkv, kv_ring, kv_w, cache, *, full, k_t8, dyn_row):
  """One worker per (K/V stream, head). Filter the four most recent rows and append to the cache."""
  hkv = cache.shape[0]
  i, kv = g.core.id // hkv, g.core.id % hkv
  pos = g.param("pos", 0, 1 << 24)
  raw = qkv.view(-1, 8, 16)[k_t8 + g.core.id].read()
  old = kv_ring.view(4, 2, hkv, 8, 16)[:, i, kv].read()
  taps = kv_w.view(2, hkv, 4, 8, 16)[i, kv].read()
  kv_ring.view(4, 2, hkv, 8, 16)[pos & 3, i, kv] = raw
  dyn = qkv.view(-1, 1, 16)[dyn_row + 2 * i + kv // 4].read() if full else None
  x = _sconv(g, raw, old, taps, pos, dyn, kv % 4 * 4)
  ss = (x * x).sum()
  norm = (i == 0).where(((ss + 1e-12).rsqrt() * math.sqrt(512)).minimum(1.), (ss / 128 + 1e-6).rsqrt())
  v = (x * norm).pack(dtypes.bf16).view(8, 1, 16)
  for d in g.loop(8): cache[kv, pos // 16 % cache.shape[1], i, d, pos % 16] = v[d]
  return kv_ring, cache


def kv_append_kernel(hkv): return bh.kernel(kv_append, cores=2 * hkv)


def kv_attend(g, qkv, q_scale, r_scale, rel, tau, cache, attn_out, *, splits, global_attn, extent=1024,
              r_row=QKV_R_ROW, sink_row=QKV_SINK_ROW):
  """Each split computes a strided subsequence of KV blocks and contributes one partial softmax."""
  hq, hkv = q_scale.shape[0], cache.shape[0]
  h, part = g.core.id % hq, g.core.id // hq
  n = tau.shape[0]
  pos = g.param("pos", 0, n * 16)
  last, col = pos // 16, pos % 16
  rows = qkv.view(-1, 1, 16)
  sink = _pick(rows[sink_row + h // 16].read(), h % 16)
  scale = _pick(tau[last].read(), col) if global_attn else 1.
  r = rows[r_row + h].read() * r_scale[h].read()
  rb = (r * (((r * r).sum() + 1e-12).rsqrt() * 8.).minimum(1.) * scale).pack(dtypes.bf16)
  q = qkv.view(-1, 8, 16)[h].read() * q_scale.view(hq, 8, 16)[h].read()
  norm = (((q * q).sum() + 1e-12).rsqrt() * math.sqrt(512.)).minimum(1.) * scale
  qb = (q * norm).pack(dtypes.bf16).view(8, 1, 16)

  first = 0 if global_attn else (pos + 1 - extent).clamp(0, n * 16 - 1) // 16
  steps = (last - first + splits - part).clamp(0, n - 1 + splits) // splits
  out = g.l1((2, 4, 1, 16))
  out[0], out[1] = bh.zeros((4, 1, 16)), bh.zeros((4, 1, 16))
  for i, state in g.loop(steps, carry=dict(m=sink, l=bh.full((1, 16), 1. / splits))):
    t = part + i * splits
    blk = (last - t).clamp(0, n - 1) % cache.shape[1]
    pair = cache[h // (hq // hkv), blk].read(depth=4)
    weights = rel[col, t.clamp(0, min(65, rel.shape[1] - 1))].read(depth=4)
    bias = rb.matmul(weights, fidelity=4)
    for k, s in g.loop(8, carry=dict(dot=bh.zeros((1, 16)))): s.next(dot=s.dot + qb[k].matmul(pair[0, k], T=True, fidelity=4))
    dot = s.dot
    back = bh.splat(col + 16 * t) - bh.lane_col()
    valid = back >= 0 if global_attn else (back >= 0) & (back < extent)
    scores = valid.where(dot / math.sqrt(128.) + bias, -1e30)
    peak = state.m.maximum(scores.max())
    alpha = (state.m - peak).exp()
    p = (scores - peak).exp()
    prob = p.pack(dtypes.bf16)
    for j in range(2):
      out[j] = out[j] * alpha + prob.matmul(pair[1, j * 4:j * 4 + 4], fidelity=4)
    state.next(m=peak, l=state.l * alpha + p.sum())

  partial = g.l1((10, 1, 16))
  partial[0], partial[1] = state.m, state.l
  partial[2:6], partial[6:] = out[0], out[1]
  gathered = partial.gather(root=(h // 10, h % 10), at=part, count=splits)
  with g.when(part == 0):
    for i, s in g.loop(splits, carry=dict(peak=bh.full((1, 16), float("-inf")))): s.next(peak=s.peak.maximum(gathered[i, 0]))
    for i, r in g.loop(splits, carry=dict(total=bh.zeros((1, 16)))): r.next(total=r.total + gathered[i, 1] * (gathered[i, 0] - s.peak).exp())
    gate = qkv[hq + h].read()
    for j in g.loop(2):
      start = 2 + j * 4
      for i, v in g.loop(splits, carry=dict(acc=bh.zeros((4, 1, 16)))):
        v.next(acc=v.acc + gathered[i, start:start + 4] * (gathered[i, 0] - s.peak).exp())
      attn_out[h, j] = v.acc / r.total * gate[j].sigmoid()
  return attn_out


def kv_attend_kernel(hq, splits): return bh.kernel(kv_attend, cores=hq * splits, splits=splits)


def _residual_params(g):
  return g.param("pos", 0, 1 << 24), g.param("row", 0, 9)


def _residual9(g, local, ring, w, streams, row, pos, boundary, peer=None):
  c = g.core.id % 16
  old, taps = ring[:, c].read(), w[c].read()
  skip = None if boundary else streams[row, c].read()
  for j in g.loop(3):
    x = local[j] if peer is None else local[j] + peer[j]
    ring[pos & 3, c, j] = x
    y = _sconv(g, x, old, taps, pos, group=(j,))
    streams[row, c, j] = y if boundary else y + skip[j]


def attn_out(g, attn, W, ring=None, w=None, streams=None, *, in_l1, tp, boundary=False):
  """128 workers project 16 output groups with eight K splits."""
  out, kp = g.core.id % 16, g.core.id // 16
  if tp == 1: pos, row = _residual_params(g)
  x = attn.mcast()
  weights = W if in_l1 else W[out, kp].read()
  part = g.l1((3, 3, 1, 16))
  for j in g.loop(3):
    for k, s in g.loop(attn.shape[1], carry=dict(acc=bh.zeros((3, 1, 16)))): s.next(acc=s.acc + x[kp, k].matmul(weights[j, k], fidelity=4))
    part[j] = s.acc
  parts = part.gather(root=(out // 10, out % 10), at=kp, count=8)
  local = g.l1((3, 3, 1, 16))
  with g.when(kp == 0):
    for j in g.loop(3):
      for k, s in g.loop(8, carry=dict(acc=bh.zeros((3, 1, 16)))): s.next(acc=s.acc + parts[k, j])
      local[j] = s.acc
    if tp == 1: _residual9(g, local, ring, w, streams, row, pos, boundary)
  return (ring, streams) if tp == 1 else local


def attn_out_kernel(in_l1, tp): return bh.kernel(attn_out, cores=128, in_l1=in_l1, tp=tp)


@bh.kernel(cores=16)
def attn_ar_residual(g, local, ring, w, streams, *, boundary):
  pos, row = _residual_params(g)
  _residual9(g, local, ring, w, streams, row, pos, boundary, local.exchange())
  return ring, streams


def _topk8(g, logits, bias, scale):
  """Select without replacement. Resolve ties in favor of the lowest expert index."""
  scores = logits.sigmoid()
  lanes = (bh.zeros((8, 16), dtypes.i32) + bh.lane_row() * 16 + bh.lane_col()).cast(dtypes.f32)
  initial = dict(keys=scores + bias, ids=bh.zeros((1, 16)), weights=bh.zeros((1, 16)))
  for k, st in g.loop(8, carry=initial):
    best = -(st.keys < st.keys.max()).where(-999., -lanes).max()
    chosen = lanes == best
    score = chosen.where(scores, 0.).sum()
    slot = bh.splat(k) == bh.lane_col()
    st.next(keys=chosen.where(-1e30, st.keys), ids=slot.where(best, st.ids), weights=slot.where(score, st.weights))
  return st.ids.cast(dtypes.i32), st.weights / (st.weights.sum() + 1e-20) * scale


def route_topk8(g, src, gamma, W, bias, hn, logits, ids, weights, hidden, query=None, *, n_s=1, scale=8., in_l1):
  """128 workers compute the router projection. The root selects and broadcasts the experts."""
  x = _prepare(g, src, gamma, query, n_s, 1, out=hidden)[0]
  c = g.core.id
  active, i, kp = c < 128, c % 8, (c // 8).clamp(0, 15)
  with g.when(c == 0): hn[...] = x
  # Router logits are close at the top-k cutoff. Keep all BF16 product phases here and in attention.
  part = g.l1((1, 16))
  with g.when(active):
    wt = W if in_l1 else W[i, kp].read()
    for k, s in g.loop(9, carry=dict(acc=bh.zeros((1, 16)))): s.next(acc=s.acc + x[kp * 9 + k].matmul(wt[k, 0], fidelity=4))
    part[...] = s.acc
  gathered = part.gather(root=(0, 0), at=c, count=128, when=active).view(16, 8, 16)
  local_ids = g.l1((1, 16), dtypes.i32)
  local_wts = g.l1((1, 16))
  with g.when(c == 0):
    for p, s in g.loop(16, carry=dict(acc=bh.zeros((8, 16)))): s.next(acc=s.acc + gathered[p])
    result = s.acc
    logits.view(8, 16)[...] = result
    picks, wts = _topk8(g, result, bias.view(8, 16), scale)
    local_ids[...], local_wts[...] = picks, wts
    ids[0], weights[0] = local_ids, local_wts
  return local_ids.mcast(), local_wts.mcast()


def route_topk8_kernel(in_l1): return bh.kernel(route_topk8, cores=CORES, in_l1=in_l1)


@bh.kernel(cores=CORES)
def moe_up(g, x, W, ids, wts, act, *, gate_cap=4., up_cap=25.):
  """Share one SrcB operand between the gate and up products."""
  n = W.shape[2]
  fid = 1 if W.dtype is dtypes.bfp4 else 2
  for job in _jobs(g, 8 * n):
    e, nb = job // n, job % n
    expert = ids.scalar(e)
    start = dict(gate=bh.zeros((4, 1, 16)), up=bh.zeros((4, 1, 16)))
    for s, a in g.loop(12, carry=start):
      wg = W[expert, 0, nb, s].read(depth=4)
      wu = W[expert, 1, nb, s].read(depth=4)
      for k, b in g.loop(12, carry=a.result):
        b.next(gate=b.gate + x[s, k].matmul(wg[k], T=True, fidelity=fid), up=b.up + x[s, k].matmul(wu[k], T=True, fidelity=fid))
      a.next(**b.result)
    up = (a.up / up_cap).tanh() * _pick(wts, e)
    act[job] = (a.gate / gate_cap).tanh() * up * a.gate.sigmoid() * (gate_cap * up_cap)
  return act


@bh.kernel(cores=CORES)
def moe_down(g, act, W, ids, parts):
  fidelity = 1 if W.dtype is dtypes.bfp4 else 2
  x = act.mcast().view(8, -1, 1, 16)
  wt = W.view(W.shape[0], 36, -1, 4, 16, 16)
  for job in _jobs(g, 288):
    e = job // 36
    parts[job] = _gemv(g, x[e], wt[ids.scalar(e), job % 36], 12, 3, fidelity)
  return parts


@bh.kernel(cores=72)
def moe_add(g, parts, ring, w, streams):
  pos, row = _residual_params(g)
  c = g.core.id
  all_parts = parts[:, c].read()
  for e, s in g.loop(8, carry=dict(acc=bh.zeros((2, 1, 16)))): s.next(acc=s.acc + all_parts[e])
  x = s.acc
  old, taps, skip = ring[:, c].read(), w[c].read(), streams[row, c].read()
  ring[pos & 3, c] = x
  streams[row, c] = _sconv(g, x, old, taps, pos) + skip
  return ring, streams


@bh.kernel(cores=16)
def moe_add_tp2(g, parts, ring, w, streams):
  pos, row = _residual_params(g)
  all_parts = parts[:, g.core.id].read()
  local = g.l1((3, 3, 1, 16))
  for j in g.loop(3):
    for e, s in g.loop(8, carry=dict(acc=bh.zeros((3, 1, 16)))): s.next(acc=s.acc + all_parts[e, j])
    local[j] = s.acc
  _residual9(g, local, ring, w, streams, row, pos, False, local.exchange())
  return ring, streams


@bh.kernel(cores=CORES)
def unembed(g, src, gamma, query, W, logits, best_v, best_i, *, n_s=5, cap=30.):
  """Assign the extra vocabulary blocks to the bottom rows for DRAM bandwidth."""
  weights = W.view(-1, 144, 4, 16, 16)
  x = _prepare(g, src, gamma, query, n_s, 1)[0]
  worker, count = _schedule(g, W.shape[0])
  init = dict(top=bh.full((4, 1, 16), -1e30), at=bh.zeros((4, 1, 16), dtypes.i32))
  for step, state in g.loop(count, carry=init):
    job = (worker + step * CORES).clamp(0, W.shape[0] - 1)
    v = (_gemv(g, x, weights[job], 8) / cap).tanh() * cap
    logits[job] = v.pack(depth=2)
    state.next(at=(state.top < v).where(bh.splat(job), state.at), top=state.top.maximum(v))
  best_v[g.core.id], best_i[g.core.id] = state.top, state.at
  return logits, best_v, best_i


@bh.kernel(cores=1)
def next_token(g, best_v, best_i, tokens, out_tok, *, vocab_offset=0, tp=1):
  """Greedy argmax with a two-card merge, using a compact four-row face per worker."""
  n = best_v.shape[0]
  pos = g.param("pos", 0, tokens.shape[0] - 1)
  tops = best_v.view(n, 4, 16).read()
  ids = best_i.view(n, 4, 16).read()
  for i, state in g.loop(n, carry=dict(top=bh.full((4, 16), -1e30), at=bh.zeros((4, 16), dtypes.i32))):
    v = tops[i]
    wins = (v > state.top) | ((v == state.top) & (ids[i] < state.at))
    state.next(at=wins.where(ids[i], state.at), top=state.top.maximum(v))
  mx = state.top.max()
  best = (state.top < mx).where(-1e30, -((state.at << 6) + bh.lane_row() * 16 + bh.lane_col()).cast(dtypes.f32)).max()
  tok = (-best).cast(dtypes.i32) + vocab_offset
  if tp == 2:
    lv, lt = mx.pack(), tok.pack()
    pv, pt = lv.exchange(), lt.exchange()
    tok = ((lv > pv) | ((lv == pv) & (lt < pt))).where(lt, pt)
  new = tok.pack()
  tokens[pos + 1], out_tok[0] = new, new
  return tokens, out_tok


__all__ = [
  "CORES", "WIDTH", "NT", "N_CHUNKS", "WEIGHTS", "QKV_BLOCKS",
  "QKV_K_ROW", "QKV_R_ROW", "QKV_SINK_ROW", "QKV_DYN_ROW",
  "qkv_layout", "zero_tiles",
  "embed", "copy_rows", "mix_messages", "controller", "qkv_project",
  "kv_append_kernel", "kv_attend_kernel", "attn_out_kernel", "attn_ar_residual",
  "route_topk8_kernel", "moe_up", "moe_down", "moe_add", "moe_add_tp2", "unembed", "next_token",
]
