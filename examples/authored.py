"""Plain builders fn(g, *inputs, **options). Launch with bh.kernel(fn, cores=..., **options)(*buffers, **scalars)."""
import tinybh as bh
from tinybh import dtypes


def matmul_peak(g, a, b, *, slab=8, slab_last=80, b_stages=5, a_stages=6, fidelity=4):
  rows, rm, kt = a.shape[:-2]
  cols, rn = b.shape[:2]
  c = g.core
  if (cols, rows) != c.grid.shape or b.shape[2] != kt: raise ValueError("incompatible grid or K")
  row_root = (c.y % c.row.size, c.y)
  col_root = (c.x, (c.x + 1) % c.col.size)
  partial = g.l1((rm, rn, 64, 64), dtypes.bf16)
  out = g.dram((c.count, rm, rn, 64, 64), dtypes.bf16)
  for span in g.blocks(kt, slab, last=slab_last):
    right = b[c.x, :, span].mcast(to=c.col, root=col_root, depth=1 if span.last else b_stages)
    for r in g.loop(rm):
      left = a[c.y, r, span].mcast(to=c.row, root=row_root, depth=2 if span.last else a_stages)
      for j in g.loop(rn):
        k = g.range(span.length)
        acc = left[k].matmul(right[j, k], fidelity=fidelity).sum(k)
        partial[r, j] += acc
        if span.last: out[c.id, r, j] = partial[r, j]
  return out


def gdn_step_sfpu(g, state, q, k, v, gates):
  def normalize(x):
    return (x * ((x * x).sum() + 1e-6).rsqrt()).bcast(row=0).pack()

  def dot(x, weights):
    return sum(x * weights).sum(over=bh.cols)

  h = g.core.id
  next_state, out = g.dram(state), g.dram(v)
  q, k = normalize(q[h].read()), normalize(k[h].read())
  gate = gates[h].read()
  z, a, b = (gate.bcast(col=i) for i in range(3))
  decay = (-a.exp() * (z > 20.).where(z, (1. + z.exp()).log())).exp().bcast(row=0)
  beta = b.sigmoid().bcast(row=0)
  for j in g.loop(4):
    old = state[h, j].read() * decay
    pred = dot(old, k)
    delta = beta * (v[h, j].read() - pred)
    new = old + delta * k
    next_state[h, j] = new
    out[h, j] = dot(new, q)
  return next_state, out


def two_products(g, x, y, *, trips, share_a=False):
  shape = (2, 4, 16, 16) if share_a else (4, 2, 16, 16)
  for _, carry in g.loop(trips, carry=dict(u=bh.zeros(shape), v=bh.zeros(shape))):
    if share_a:
      carry.next(u=carry.u + x[:2] @ y, v=carry.v + x[2:] @ y)
    else:
      carry.next(u=carry.u + x @ y[:2], v=carry.v + x @ y[2:])
  return carry.u.pack(), carry.v.pack()


def attn_fwd(g, q, k, v, *, phases=3):
  bs, st, hq, hdt = q.shape[:-2]
  out, lse = g.dram(q), g.dram((bs, st, hq, 16, 16), dtypes.f32)
  for b, h in g.shard(bs, hq):
    hk = h // (hq // k.shape[2])
    keys, vals = k[b, :, hk].read(), v[b, :, hk].read()
    for qt in g.loop(st):
      qv = q[b, qt, h].read(depth=2)
      initial = dict(m=bh.full((16, 16), -1e30), l=bh.zeros((16, 16)), o=bh.zeros((hdt, 16, 16)))
      for kt, carry in g.loop(qt + 1, carry=initial):
        kv, d = keys[kt], g.range(hdt)
        dot = qv[d].matmul(kv[d], T=True, fidelity=phases).sum(d)
        mask = (kt == qt) & (bh.lane_row() < bh.lane_col())
        s = mask.where(-1e30, dot * (16 * hdt) ** -0.5)
        peak = carry.m.maximum(s.max(over=bh.cols))
        alpha = (carry.m - peak).exp()
        p = mask.where(0., (s - peak).exp())
        total = p.sum(over=bh.cols) + carry.l * alpha
        weights = p.pack(dtypes.bf16)
        o = carry.o * alpha + weights.matmul(vals[kt], fidelity=phases)
        carry.next(m=peak, l=total, o=o)
      out[b, qt, h] = carry.o / carry.l
      lse[b, qt, h] = carry.m + carry.l.log()
  return out, lse


def embed_token(g, embed_lo, embed_hi, h):
  half_vocab, d_blk = embed_lo.shape[:2]
  per = d_blk // g.core.count
  tok = g.param("tok", 0, 2 * half_vocab)
  b0 = g.core.id * per
  for table, t, hit in ((embed_lo, tok, tok < half_vocab), (embed_hi, tok - half_vocab, tok >= half_vocab)):
    with g.when(hit):
      raw = table[t.clamp(0, half_vocab - 1), b0:b0 + per].read()
      for i in g.loop(per): h[b0 + i] = raw[i]
  return h


def kv_cache_append(g, k_cache, v_cache, qk_rot, qkvg, row_mask, *, h_q, max_ctx=262_144):
  max_blk, h_kv, chunks = k_cache.shape[:3]
  kv, pos = g.core.id, g.param("pos", 0, max_ctx)
  blk = (pos // 16).clamp(0, max_blk - 1)
  m = row_mask[pos % 16].mcast(to=g.core.all)
  k_new = qk_rot[h_q + kv].read()
  v0 = (2 * h_q + h_kv + kv) * chunks
  v_new = qkvg[v0:v0 + chunks].read()
  for dc in g.loop(chunks):
    keep = 1.0 - m
    for cache, new in ((k_cache, k_new[dc]), (v_cache, v_new[dc])):
      cache[blk, kv, dc] = cache[blk, kv, dc].read() * keep + new.bcast(row=0) * m
  return k_cache, v_cache


def inkling_embed(g, table, tokens, gamma, streams):
  chunks = table.shape[1]
  pos = g.param("pos")
  tok = tokens[pos.clamp(0, tokens.shape[0] - 1)].read(depth=1).scalar(0, clamp=(0, table.shape[0] - 1))
  row, c = table[tok].read(depth=1), g.range(chunks)
  inv = ((row[c] * row[c]).sum().sum(c) * (1.0 / (chunks * 64)) + 1e-6).rsqrt().pack()
  for c in g.loop(chunks): streams[0, c] = row[c] * inv * gamma[c].read(depth=1)
  return streams
