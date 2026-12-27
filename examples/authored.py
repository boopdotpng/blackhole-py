"""Plain builders for bh.build_kernel(fn, *buffer_specs, cores=..., **options)."""
import tinybh as bh


def matmul_peak(g, a, b, *, slab=8, slab_last=80, b_stages=5, a_stages=6, fidelity=4):
  rows, rm, kt = a.shape[:-2]
  cols, rn = b.shape[:2]
  c = g.core
  if (cols, rows) != c.grid.shape or b.shape[2] != kt: raise ValueError("incompatible grid or K")
  row_root = (c.y % c.row.size, c.y)
  col_root = (c.x, (c.x + 1) % c.col.size)
  partial = g.l1((rm, rn, 64, 64), bh.bf16)
  out = g.dram((c.count, rm, rn, 64, 64), bh.bf16)
  for span in g.blocks(kt, slab, last=slab_last):
    right = b[c.x, :, span].mcast(to=c.col, root=col_root, depth=1 if span.last else b_stages)
    for r in g.loop(rm):
      left = a[c.y, r, span].mcast(to=c.row, root=row_root, depth=2 if span.last else a_stages)
      for j in g.loop(rn):
        k = g.range(span.length)
        acc = g.mma(left[k], right[j, k], fidelity=fidelity).sum(k)
        partial[r, j] += acc
        if span.last: out[c.id, r, j] = partial[r, j]
  return out


def gdn_step_sfpu(g, state, q, k, v, gates):
  def normalize(x):
    return (x * bh.rsqrt((x * x).sum() + 1e-6)).bcast(row=0).pack()

  def dot(x, weights):
    return sum(x * weights).sum(over=bh.cols)

  h = g.core.id
  next_state, out = g.dram(state), g.dram(v)
  q, k = normalize(q[h].read()), normalize(k[h].read())
  gate = gates[h].read()
  z, a, b = (gate.bcast(col=i) for i in range(3))
  decay = bh.exp(-bh.exp(a) * g.where(z > 20., z, bh.log(1. + bh.exp(z)))).bcast(row=0)
  beta = bh.sigmoid(b).bcast(row=0)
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
  for _, carry in g.loop(trips, carry=dict(u=g.zeros(shape), v=g.zeros(shape))):
    if share_a:
      carry.next(u=g.mma(carry.u, x[:2], y), v=g.mma(carry.v, x[2:], y))
    else:
      carry.next(u=g.mma(carry.u, x, y[:2]), v=g.mma(carry.v, x, y[2:]))
  return carry.u.pack(), carry.v.pack()


def attn_fwd(g, q, k, v, *, phases=3):
  bs, st, hq, hdt = q.shape[:-2]
  out, lse = g.dram(q), g.dram((bs, st, hq, 16, 16), bh.f32)
  for b, h in g.shard(bs, hq):
    hk = h // (hq // k.shape[2])
    keys, vals = k[b, :, hk].read(), v[b, :, hk].read()
    for qt in g.loop(st):
      qv = q[b, qt, h].read(depth=2)
      initial = dict(m=g.full((16, 16), -1e30), l=g.zeros((16, 16)), o=g.zeros((hdt, 16, 16)))
      for kt, carry in g.loop(qt + 1, carry=initial):
        kv, d = keys[kt], g.range(hdt)
        dot = g.mma(qv[d], kv[d], T=True, fidelity=phases).sum(d)
        mask = (kt == qt) & (g.lane_row() < g.lane_col())
        s = g.where(mask, -1e30, dot * (16 * hdt) ** -0.5)
        peak = carry.m.maximum(s.max(over=bh.cols))
        alpha = bh.exp(carry.m - peak)
        p = g.where(mask, 0., bh.exp(s - peak))
        total = p.sum(over=bh.cols) + carry.l * alpha
        weights = p.pack(bh.bf16)
        o = g.mma(carry.o * alpha, weights, vals[kt], fidelity=phases)
        carry.next(m=peak, l=total, o=o)
      out[b, qt, h] = carry.o / carry.l
      lse[b, qt, h] = carry.m + bh.log(carry.l)
  return out, lse
