import argparse
import json
from functools import cache
from random import Random

import numpy as np

import tinybh as b
from tinybh import dtypes
from tinybh.runtime.abi import WALL_CLOCK_HZ
from tinybh.tools import viz

_DT = {"f32": dtypes.f32, "bf16": dtypes.bf16, "bfp8": dtypes.bfp8, "bfp4": dtypes.bfp4, "f16": dtypes.f16, "fp8": dtypes.fp8e4m3}


# =============================================================================
# Suite B1: Large-K GEMV (K=512..1280 tiles for 10k-20k FFN dims, good vs bad)
# =============================================================================


@cache
def _make_gemv_wide_k(cores, w_dt, out_dt, slab, fidelity, stages, mode, hoist_mcast):
  dt_o = _DT[out_dt]

  if mode == "res":
    @b.kernel(cores=cores)
    def gv_res(graph, x, W, res):
      nb, K, _ = W.tiles
      out = res
      grp = graph.core.all if (hoist_mcast and cores > 1) else None
      x_l1 = x.multicast(to=grp) if grp else x.read()
      for j in graph.shard(nb):
        acc = b.zeros((4, 1, 16))
        for s, state in graph.loop(K // slab, carry=dict(acc=acc)):
          acc = state.acc
          k0 = s * slab
          ws = W[j, k0 : k0 + slab].read(depth=stages)
          for k, inner in graph.loop(slab, carry=dict(acc=acc)):
            inner.next(acc=inner.acc + x_l1[(k0 + k) // 4, (k0 + k) % 4].matmul(ws[k], fidelity=fidelity))
          state.next(acc=inner.acc)
        acc = state.acc
        out[j] = (acc + res[j].read()).pack()
      return out
    return gv_res

  if mode == "dual":
    @b.kernel(cores=cores)
    def gv_dual(graph, x, W):
      nb, _, K, _ = W.tiles
      out = graph.dram((nb, 4, 1, 16), dt_o)
      grp = graph.core.all if (hoist_mcast and cores > 1) else None
      x_l1 = x.multicast(to=grp) if grp else x.read()
      for j in graph.shard(nb):
        g, u = b.zeros((4, 1, 16)), b.zeros((4, 1, 16))
        for s, state in graph.loop(K // slab, carry=dict(g=g, u=u)):
          g, u = state.g, state.u
          k0 = s * slab
          wg = W[j, 0, k0 : k0 + slab].read(depth=stages)
          wu = W[j, 1, k0 : k0 + slab].read(depth=stages)
          for k, inner in graph.loop(slab, carry=dict(g=g, u=u)):
            g, u = inner.g, inner.u
            kk = k0 + k
            xb = x_l1[kk // 4, kk % 4]
            g = g + xb.matmul(wg[k], fidelity=fidelity)
            u = u + xb.matmul(wu[k], fidelity=fidelity)
            inner.next(g=g, u=u)
          state.next(**inner.result)
        g, u = state.g, state.u
        out[j] = (g.silu() * u).pack(dtype=dt_o)
      return out
    return gv_dual

  @b.kernel(cores=cores)
  def gv_basic(graph, x, W):
    nb, K, _ = W.tiles
    out = graph.dram((nb, 4, 1, 16), dt_o)
    grp = graph.core.all if (hoist_mcast and cores > 1) else None
    x_l1 = x.multicast(to=grp) if grp else x.read()
    for j in graph.shard(nb):
      acc = b.zeros((4, 1, 16))
      for s, state in graph.loop(K // slab, carry=dict(acc=acc)):
        acc = state.acc
        k0 = s * slab
        ws = W[j, k0 : k0 + slab].read(depth=stages)
        for k, inner in graph.loop(slab, carry=dict(acc=acc)):
          inner.next(acc=inner.acc + x_l1[(k0 + k) // 4, (k0 + k) % 4].matmul(ws[k], fidelity=fidelity))
        state.next(acc=inner.acc)
      acc = state.acc
      out[j] = acc.pack(dtype=dt_o)
    return out
  return gv_basic


def _gemv_wide_k_params(r):
  k = _make_gemv_wide_k(r["cores"], r["w_dt"], r["out_dt"], r["slab"], r["fidelity"], r["stages"], r["mode"], r["hoist_mcast"])
  x = b.Buffer((r["K"] // 4, 4, 1, 16), dtypes.bf16)
  if r["mode"] == "dual":
    return k, [x, b.Buffer((r["nb"], 2, r["K"], 4, 16, 16), _DT[r["w_dt"]])], {}
  if r["mode"] == "res":
    return k, [x, b.Buffer((r["nb"], r["K"], 4, 16, 16), _DT[r["w_dt"]]), b.Buffer((r["nb"], 4, 1, 16), dtypes.f32)], {}
  return k, [x, b.Buffer((r["nb"], r["K"], 4, 16, 16), _DT[r["w_dt"]])], {}


def gemv_wide_k_groups(seed=901, count=65):
  rng = Random(seed)
  seen = set()
  attempts = 0
  while len(seen) < count and attempts < count * 15:
    attempts += 1
    mode = rng.choice(["res", "res", "basic", "dual"])
    w_dt = rng.choice(["bfp4", "bfp8", "bfp8", "bf16"])
    out_dt = "f32" if mode == "res" else rng.choice(["f32", "bf16"])
    fidelity = 1 if w_dt == "bfp4" else rng.choice([1, 2])
    cores = rng.choice([40, 80, 112, 128, 136, 138])
    K = rng.choice([512, 640, 768, 896, 1024, 1280])
    if mode == "dual" and w_dt == "bf16" and K > 768:
      continue
    nb = rng.choice([cores, min(160, cores * 2)]) if mode != "dual" else cores
    # Keep DRAM footprint within 256MB arena!
    bytes_tile = 256 if w_dt == "bfp4" else (544 if w_dt == "bfp8" else 1024)
    w_bytes = nb * (2 if mode == "dual" else 1) * K * 4 * bytes_tile
    if w_bytes > (240 << 20):
      continue
    key = (mode, w_dt, out_dt, fidelity, cores, K, nb)
    if key in seen:
      continue
    cands = [(8, 1, False), (8, 2, True), (16, 2, True), (16, 3, True), (32, 2, True), (16, 1, False)]
    rng.shuffle(cands)
    valid = []
    for sl, st, hm in cands:
      if K % sl != 0:
        continue
      row = dict(
        suite="gemv_wide_k", seed=seed, group=len(seen) + 1, mode=mode, w_dt=w_dt, out_dt=out_dt,
        fidelity=fidelity, cores=cores, K=K, nb=nb, slab=sl, stages=st, hoist_mcast=hm,
        variant=f"{mode}_K{K}_s{sl}_st{st}_m{int(hm)}",
      )
      try:
        k, args, kw = _gemv_wide_k_params(row)
        k.lower(*args, **kw, to="emit")
        valid.append(row)
      except Exception:
        continue
      if len(valid) >= 4:
        break
    if len(valid) >= 2:
      seen.add(key)
      yield valid


# =============================================================================
# Suite B2: Cross-Core Gather -> Root Reduce -> Bcast_L1 -> Apply (Short & Medium)
# =============================================================================


@cache
def _make_gather_bcast(cores, mode, trips, faces, face_rows, dt, stages, noc_id):
  d = _DT[dt]

  if mode == "gather_bcast_norm":
    # Generic 2-pass cross-core reduction (like rmsnorm/layernorm/mean-std):
    # each core reduces its slice -> gather to (0,0) -> root reduces -> noc.broadcast back -> apply!
    @b.kernel(cores=cores)
    def gb_norm(graph, X, W):
      out = graph.dram((cores, trips, faces, face_rows, 16), d)
      c = graph.core.id
      # Pass 1: local sum of squares (cache in L1 if trips <= 2 else re-read)
      s_acc = b.zeros((faces, face_rows, 16))
      for t, state in graph.loop(trips, carry=dict(s_acc=s_acc)):
        s_acc = state.s_acc
        v = X[c, t].read(depth=stages)
        s_acc = s_acc + v * v
        state.next(s_acc=s_acc)
      s_acc = state.s_acc
      part = s_acc.sum(over=b.cols).pack(dtype=dtypes.f32)
      g = part.gather(root=(0, 0), at=c, count=cores)
      with graph.when(c == 0):
        tot = b.zeros((faces, face_rows, 16))
        for i, state in graph.loop(cores, carry=dict(tot=tot)): state.next(tot=state.tot + g[i])
        tot = state.tot
        scale_l1 = (tot * (1.0 / (cores * trips * 16.0)) + 1e-5).rsqrt().pack(dtype=dtypes.f32)
      # Broadcast root scalar back to all cores!
      sc_all = scale_l1.multicast(noc=noc_id)
      for t in graph.loop(trips):
        xl = X[c, t].read(depth=stages)
        wl = W[c, t].read(depth=stages)
        y = xl * sc_all.bcast(row=0) * (wl + 1.0)
        out[c, t] = y.pack(dtype=d)
      return out
    return gb_norm

  if mode == "gather_ksplit":
    # Generic K-split MVMUL / dot-product reduction gathered to root (0,0) (like small-out GEMV / projections)
    @b.kernel(cores=cores)
    def gb_ksplit(graph, X, W):
      out = graph.dram((1, faces, face_rows, 16), d)
      c = graph.core.id
      acc = b.zeros((faces, face_rows, 16))
      for t, state in graph.loop(trips, carry=dict(acc=acc)):
        state.next(acc=state.acc + X[c, t].read(depth=stages).matmul(W[c, t].read(depth=stages), fidelity=1))
      acc = state.acc
      part = acc.pack(dtype=dtypes.f32)
      g = part.gather(root=(0, 0), at=c, count=cores)
      with graph.when(c == 0):
        tot = b.zeros((faces, face_rows, 16))
        for i, state in graph.loop(cores, carry=dict(tot=tot)): state.next(tot=state.tot + g[i])
        tot = state.tot
        out[0] = tot.pack(dtype=d)
      return out
    return gb_ksplit

  # mode == "gather_softmax": cross-core max + exp + sum (like CE/vocab merge across cores!)
  @b.kernel(cores=cores)
  def gb_softmax(graph, X):
    out_m = graph.dram((1, faces, face_rows, 16), dtypes.f32)
    out_s = graph.dram((1, faces, face_rows, 16), dtypes.f32)
    c = graph.core.id
    m_loc = b.full((faces, face_rows, 16), -100.0)
    for t, state in graph.loop(trips, carry=dict(m_loc=m_loc)):
      m_loc = state.m_loc
      mc = X[c, t].read(depth=stages).max(over=b.cols)
      m_loc = (mc > m_loc).where(mc, m_loc)
      state.next(m_loc=m_loc)
    m_loc = state.m_loc
    pm = m_loc.pack(dtype=dtypes.f32)
    gm = pm.gather(root=(0, 0), at=c, count=cores)
    with graph.when(c == 0):
      m_all = b.full((faces, face_rows, 16), -100.0)
      for i, state in graph.loop(cores, carry=dict(m_all=m_all)):
        m_all = state.m_all
        mc = gm[i]
        m_all = (mc > m_all).where(mc, m_all)
        state.next(m_all=m_all)
      m_all = state.m_all
      m_l1 = m_all.pack(dtype=dtypes.f32)
      out_m[0] = m_l1
    m_bc = m_l1.multicast(noc=noc_id)
    s_loc = b.zeros((faces, face_rows, 16))
    for t, state in graph.loop(trips, carry=dict(s_loc=s_loc)):
      state.next(s_loc=state.s_loc + (X[c, t].read(depth=stages) - m_bc.bcast(row=0)).exp().sum(over=b.cols))
    s_loc = state.s_loc
    ps = s_loc.pack(dtype=dtypes.f32)
    gs = ps.gather(root=(0, 0), at=c, count=cores)
    with graph.when(c == 0):
      s_all = b.zeros((faces, face_rows, 16))
      for i, state in graph.loop(cores, carry=dict(s_all=s_all)): state.next(s_all=state.s_all + gs[i])
      s_all = state.s_all
      out_s[0] = s_all.pack(dtype=dtypes.f32)
    return out_m, out_s
  return gb_softmax


def _gather_bcast_params(r):
  k = _make_gather_bcast(r["cores"], r["mode"], r["trips"], r["faces"], r["face_rows"], r["dt"], r["stages"], r["noc_id"])
  d = _DT[r["dt"]]
  fr, f = r["face_rows"], r["faces"]
  if r["mode"] == "gather_bcast_norm":
    return k, [b.Buffer((r["cores"], r["trips"], f, fr, 16), d), b.Buffer((r["cores"], r["trips"], f, fr, 16), d)], {}
  if r["mode"] == "gather_ksplit":
    return k, [b.Buffer((r["cores"], r["trips"], 1, fr, 16), dtypes.bf16), b.Buffer((r["cores"], r["trips"], f, 16, 16), dtypes.bf16)], {}
  return k, [b.Buffer((r["cores"], r["trips"], f, fr, 16), d)], {}


def gather_bcast_groups(seed=911, count=65):
  rng = Random(seed)
  seen = set()
  attempts = 0
  while len(seen) < count and attempts < count * 15:
    attempts += 1
    mode = rng.choice(["gather_bcast_norm", "gather_bcast_norm", "gather_ksplit", "gather_softmax"])
    cores = rng.choice([4, 8, 10, 16, 20, 32, 40, 64])
    trips = rng.choice([1, 2, 4, 8, 16])
    face_rows = rng.choice([1, 16])
    faces = rng.choice([1, 2, 4])
    dt = rng.choice(["f32", "bf16"])
    key = (mode, cores, trips, faces, face_rows, dt)
    if key in seen:
      continue
    cands = [(1, 0), (2, 0), (3, 0), (1, 1), (2, 1)]
    rng.shuffle(cands)
    valid = []
    for st, nid in cands[:4]:
      row = dict(
        suite="gather_bcast_reduce", seed=seed, group=len(seen) + 1, mode=mode, cores=cores,
        trips=trips, faces=faces, face_rows=face_rows, dt=dt, stages=st, noc_id=nid,
        variant=f"{mode}_st{st}_n{nid}",
      )
      try:
        k, args, kw = _gather_bcast_params(row)
        k.lower(*args, **kw, to="emit")
        valid.append(row)
      except Exception:
        continue
    if len(valid) >= 2:
      seen.add(key)
      yield valid


# =============================================================================
# Suite B3: Large-Graph Multi-Chunk Online Softmax & 2D Partial Stats (N=120..350)
# =============================================================================


@cache
def _make_deep_chunk_attn(cores, mode, unroll_k, hd_tiles, kv_dt, stages, with_guard):

  if mode == "multi_chunk_dec":
    # Unrolled multi-chunk online softmax decode (creates N=150..350 nodes & 50..100 SYNCs, like kv_attend!)
    @b.kernel(cores=cores)
    def deep_dec(graph, Q, K_cache, V_cache):
      pos = graph.param("pos", 1, 513)
      out = graph.dram((cores, hd_tiles, 1, 16), dtypes.f32)
      n_steps = (pos + 16 * unroll_k - 1) // (16 * unroll_k)
      q_l1 = Q[graph.core.id].read()
      m, l, o = b.full((1, 16), -100.0), b.full((1, 16), 1e-6), b.zeros((hd_tiles, 1, 16))
      for st_i, state in graph.loop(n_steps, carry=dict(m=m, l=l, o=o)):
        m, l, o = state.m, state.l, state.o
        for u in range(unroll_k):
          blk = st_i * unroll_k + u
          kb = K_cache[blk].read(depth=stages)
          vb = V_cache[blk].read(depth=stages)
          sc = b.zeros((1, 16))
          for d, inner in graph.loop(hd_tiles, carry=dict(sc=sc)): inner.next(sc=inner.sc + q_l1[d].matmul(kb[d], fidelity=1))
          sc = inner.sc
          if with_guard:
            sc = (blk * 16 < pos).where(sc, sc - 100.0)
          mc = sc.max(over=b.cols)
          m_new = (mc > m).where(mc, m)
          alpha = (m - m_new).exp()
          p = (sc - m_new).exp()
          m = m_new
          l = l * alpha + p.sum(over=b.cols)
          p_l1 = p.pack(dtype=dtypes.bf16)
          o = o * alpha
          o = o + p_l1.matmul(vb, fidelity=1)
        state.next(m=m, l=l, o=o)
      m, l, o = state.m, state.l, state.o
      out[graph.core.id] = (o * l.recip()).pack(dtype=dtypes.f32)
      return out
    return deep_dec

  # mode == "vocab_ce_part": 2D chunked vocab partial stats (M_chunks x V_chunks, row_max + exp + row_sum + 2 outputs!)
  @b.kernel(cores=cores)
  def vocab_ce(graph, Logits):
    n_rows, v_chunks, width = Logits.tiles
    out_m = graph.dram((n_rows, 16, 16), dtypes.f32)
    out_l = graph.dram((n_rows, 16, 16), dtypes.f32)
    for r in graph.shard(n_rows):
      m, l = b.full((16, 16), -100.0), b.full((16, 16), 1e-6)
      for vc, state in graph.loop(v_chunks, carry=dict(m=m, l=l)):
        m, l = state.m, state.l
        blk = Logits[r, vc].read(depth=stages)
        for w in range(hd_tiles):
          x_d = blk[w]
          m_w = x_d.max(over=b.cols)
          m_n = (m_w > m).where(m_w, m)
          a = (m - m_n).exp()
          m = m_n
          l = l * a + (x_d - m_n.bcast(row=0)).exp().sum(over=b.cols)
        state.next(m=m, l=l)
      m, l = state.m, state.l
      out_m[r] = m.pack(dtype=dtypes.f32)
      out_l[r] = l.pack(dtype=dtypes.f32)
    return out_m, out_l
  return vocab_ce


def _deep_chunk_attn_params(r):
  k = _make_deep_chunk_attn(r["cores"], r["mode"], r["unroll_k"], r["hd_tiles"], r["kv_dt"], r["stages"], r["with_guard"])
  dt_kv = _DT[r["kv_dt"]]
  if r["mode"] == "multi_chunk_dec":
    pos = r["params"]["pos"]
    return k, [
      b.Buffer((r["cores"], r["hd_tiles"], 1, 16), dtypes.bf16),
      b.Buffer((r["kv_blks"], r["hd_tiles"], 16, 16), dt_kv),
      b.Buffer((r["kv_blks"], r["hd_tiles"], 16, 16), dt_kv),
    ], dict(pos=pos)
  return k, [b.Buffer((r["n_rows"], r["kv_blks"], r["hd_tiles"], 16, 16), dt_kv)], {}


def deep_chunk_attn_groups(seed=921, count=55):
  rng = Random(seed)
  seen = set()
  attempts = 0
  while len(seen) < count and attempts < count * 15:
    attempts += 1
    mode = rng.choice(["multi_chunk_dec", "multi_chunk_dec", "vocab_ce_part"])
    if mode == "multi_chunk_dec":
      cores = rng.choice([16, 32, 64, 128, 138])
      unroll_k = rng.choice([2, 3, 4])
      hd_tiles = rng.choice([2, 4])
      kv_dt = rng.choice(["bf16", "bfp8"])
      kv_blks = 36
      pos = rng.choice([32, 64, 128, 256, 512])
      n_rows = cores
      params = {"pos": pos}
      cands = [(1, False), (2, False), (2, True), (3, True)]
    else:
      cores = rng.choice([20, 40, 80, 138])
      unroll_k = 1
      hd_tiles = rng.choice([2, 4, 8])
      kv_dt = rng.choice(["bf16", "f32"])
      kv_blks = rng.choice([4, 8, 16, 32])
      n_rows = cores * rng.choice([1, 2])
      params = {}
      cands = [(1, False), (2, False), (3, False), (4, False)]
    key = (mode, cores, unroll_k, hd_tiles, kv_dt, kv_blks, n_rows, params.get("pos", 0))
    if key in seen:
      continue
    rng.shuffle(cands)
    valid = []
    for st, wg in cands[:4]:
      row = dict(
        suite="deep_chunk_attn", seed=seed, group=len(seen) + 1, mode=mode, cores=cores,
        unroll_k=unroll_k, hd_tiles=hd_tiles, kv_dt=kv_dt, kv_blks=kv_blks, n_rows=n_rows,
        stages=st, with_guard=wg, params=params, variant=f"{mode}_u{unroll_k}_st{st}_g{int(wg)}",
      )
      try:
        k, args, kw = _deep_chunk_attn_params(row)
        k.lower(*args, **kw, to="emit")
        valid.append(row)
      except Exception:
        continue
    if len(valid) >= 2:
      seen.add(key)
      yield valid


# =============================================================================
# Suite B4: Mixed Dtype (f16/fp8/bf16/f32) Transpose/Spill + FPU Fidelity 1..4
# =============================================================================


@cache
def _make_dtype_fpu(cores, mode, dt_in, dt_out, faces, face_rows, trips, fidelity, do_t, stages):
  do = _DT[dt_out]

  if mode == "fpu_loop":
    # Isolated + streamed FPU across fidelity=1,2,3,4 & bf16/bfp8/bfp4!
    @b.kernel(cores=cores)
    def fpu_l(graph, A, B):
      out = graph.dram((cores, faces, face_rows, 16), do)
      if do_t:
        # L1-resident pure FPU (no DRAM in loop!)
        al = A[0, 0].read()
        bl = B[0, 0].read()
        acc = b.zeros((faces, face_rows, 16))
        for _, state in graph.loop(trips, carry=dict(acc=acc)): state.next(acc=state.acc + al.matmul(bl, fidelity=fidelity))
        acc = state.acc
      else:
        acc = b.zeros((faces, face_rows, 16))
        for t, state in graph.loop(trips, carry=dict(acc=acc)):
          acc = state.acc
          acc = acc + A[graph.core.id, t].read(depth=stages).matmul(B[graph.core.id, t].read(depth=stages), fidelity=fidelity)
          state.next(acc=acc)
        acc = state.acc
      out[graph.core.id] = acc.pack(dtype=do)
      return out
    return fpu_l

  # mode == "dtype_stream": mixed f16/fp8/bf16/f32 with transpose + optional spill
  @b.kernel(cores=cores)
  def dt_s(graph, X):
    out = graph.dram((cores, trips, faces, face_rows, 16), do)
    for t in graph.loop(trips):
      xl = X[graph.core.id, t].read(depth=stages)
      v = xl.T if do_t and face_rows == 16 else xl
      v = v.silu() + 0.25 if fidelity >= 2 else -v * 0.5
      if fidelity >= 3:
        sp = v.pack(dtype=do)
        v = sp * 0.5
      out[graph.core.id, t] = v.pack(dtype=do)
    return out
  return dt_s


def _dtype_fpu_params(r):
  k = _make_dtype_fpu(
    r["cores"], r["mode"], r["dt_in"], r["dt_out"], r["faces"], r["face_rows"],
    r["trips"], r["fidelity"], r["do_t"], r["stages"],
  )
  di = _DT[r["dt_in"]]
  if r["mode"] == "fpu_loop":
    n = 1 if r["do_t"] else r["trips"]
    return k, [b.Buffer((r["cores"], n, 1, r["face_rows"], 16), dtypes.bf16), b.Buffer((r["cores"], n, r["faces"], 16, 16), di)], {}
  return k, [b.Buffer((r["cores"], r["trips"], r["faces"], r["face_rows"], 16), di)], {}


def dtype_fpu_groups(seed=931, count=65):
  rng = Random(seed)
  seen = set()
  attempts = 0
  while len(seen) < count and attempts < count * 15:
    attempts += 1
    mode = rng.choice(["fpu_loop", "dtype_stream"])
    cores = rng.choice([1, 16, 40, 80, 138])
    if mode == "fpu_loop":
      dt_in = rng.choice(["bf16", "bfp8", "bfp4"])
      dt_out = rng.choice(["bf16", "f32"])
      face_rows = rng.choice([1, 16])
      faces = rng.choice([1, 2, 4])
      trips = rng.choice([16, 32, 64, 128])
      do_t = rng.choice([False, True])
      cands = [(1, 1), (2, 2), (3, 2), (4, 2)] if dt_in != "bfp4" else [(1, 1), (1, 2), (2, 2)]
    else:
      dt_in = rng.choice(["f16", "fp8", "bf16", "f32"])
      dt_out = rng.choice(["f16", "bf16", "f32"])
      face_rows = rng.choice([1, 16])
      faces = rng.choice([1, 2, 4])
      trips = rng.choice([4, 8, 16, 32])
      do_t = rng.choice([False, True])
      cands = [(1, 1), (2, 2), (3, 1), (3, 2)]
    key = (mode, cores, dt_in, dt_out, face_rows, faces, trips, do_t)
    if key in seen:
      continue
    valid = []
    for fid, st in cands[:4]:
      row = dict(
        suite="dtype_fpu_edge", seed=seed, group=len(seen) + 1, mode=mode, cores=cores,
        dt_in=dt_in, dt_out=dt_out, faces=faces, face_rows=face_rows, trips=trips,
        fidelity=fid, do_t=do_t, stages=st, variant=f"{mode}_f{fid}_st{st}_t{int(do_t)}",
      )
      try:
        k, args, kw = _dtype_fpu_params(row)
        k.lower(*args, **kw, to="emit")
        valid.append(row)
      except Exception:
        continue
    if len(valid) >= 2:
      seen.add(key)
      yield valid


# =============================================================================
# Dispatch & Timing Harness (Card 1 + VIZ=2 PMC)
# =============================================================================


_DISPATCH = {
  "gemv_wide_k": _gemv_wide_k_params,
  "gather_bcast_reduce": _gather_bcast_params,
  "deep_chunk_attn": _deep_chunk_attn_params,
  "dtype_fpu_edge": _dtype_fpu_params,
}


def lower(r: dict):
  k, args, kw = _DISPATCH[r["suite"]](r)
  return k.lower(*args, **kw, to="place")


def _capture_pmc(k, bound, kw, arena_addrs) -> dict:
  pmc_dict = {}
  try:
    with b.Context(VIZ=2):
      viz._EVENTS.clear()
      cg2 = b.CommandGraph()
      y2 = k.enqueue(cg2, *bound, **kw, timed=True)
      b2 = cg2.compile()
      b2.run(wait=True)
      if viz._EVENTS:
        ev = viz._EVENTS[-1]
        m = viz._pmc_metrics(ev, viz._KERNELS.get(ev.pid))
        if m:
          pmc_dict = {
            key: m[key]
            for key in ("cyc_min", "cyc_med", "cyc_max", "skew", "FPU", "SFPU", "unpackA", "unpackB", "pack", "waitA", "waitB")
            if key in m
          }
      for o in (y2 if isinstance(y2, tuple) else (y2,)):
        if o.mem is not None and o.mem.addr not in arena_addrs:
          o.free()
  except Exception:
    pmc_dict = {}
  return pmc_dict


def time_rows(out_path: str, *, suites: list[str], warmup: int = 3, reps: int = 7, scale: float = 1.0):
  viz._HOOKED = True
  gens = [
    ("gemv_wide_k", False, lambda: gemv_wide_k_groups(count=max(1, int(65 * scale)))),
    ("gather_bcast_reduce", True, lambda: gather_bcast_groups(count=max(1, int(65 * scale)))),
    ("deep_chunk_attn", True, lambda: deep_chunk_attn_groups(count=max(1, int(55 * scale)))),
    ("dtype_fpu_edge", True, lambda: dtype_fpu_groups(count=max(1, int(65 * scale)))),
  ]
  want = set(suites)
  c1 = b.Card(1)
  arena = [c1.alloc_dram((256 if i == 1 else 64) << 20) for i in range(6)]
  chunk = np.full(1 << 20, 0.125, dtype=np.float32)
  for a in arena:
    for off in range(0, 16 << 20, 4 << 20):
      c1.copy_host(True, a.addr + off, chunk)
  arena_addrs = {a.addr for a in arena}

  try:
    with open(out_path, "a") as out_f:
      for sname, want_pmc, gen_fn in gens:
        if sname not in want:
          continue
        done = errs = pmc_ok = 0
        for grp in gen_fn():
          for row in grp:
            try:
              k, args, kw = _DISPATCH[sname](row)
              cg = b.CommandGraph()
              bound = [x.replace(mem=arena[i % 6].view(0, x.nbytes)) if isinstance(x, b.Buffer) else x for i, x in enumerate(args)]
              y = k.enqueue(cg, *bound, **kw, timed=True)
              outs = y if isinstance(y, tuple) else (y,)
              batch = cg.compile()
              cycs = []
              for j in range(warmup + reps):
                batch.run(wait=True)
                if j >= warmup:
                  cycs.append(int(round(batch.timings_us()[0][1] * WALL_CLOCK_HZ)))
              for o in outs:
                if o.mem is not None and o.mem.addr not in arena_addrs:
                  o.free()
              row["cycles"] = cycs
              if want_pmc:
                pmc = _capture_pmc(k, bound, kw, arena_addrs)
                if pmc:
                  row["pmc"] = pmc
                  pmc_ok += 1
              out_f.write(json.dumps(row) + "\n")
              out_f.flush()
              done += 1
            except Exception as ex:
              errs += 1
              if errs <= 5:
                print(f"  [skip {sname}] {ex}", flush=True)
        print(f"{sname}: {done} timed ({pmc_ok} pmc, {errs} skipped)", flush=True)
  finally:
    for a in arena:
      a.free()
    c1.close()


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("out")
  ap.add_argument("--suites", nargs="+", default=["gemv_wide_k", "gather_bcast_reduce", "deep_chunk_attn", "dtype_fpu_edge"])
  ap.add_argument("--scale", type=float, default=1.0)
  args = ap.parse_args()
  time_rows(args.out, suites=args.suites, scale=args.scale)
