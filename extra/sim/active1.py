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
# Suite A1: Serial / Sync-Heavy Recurrences & Short Latency-Bound Kernels
# =============================================================================


@cache
def _make_serial_recur(cores, mode, trips, inner_steps, faces, face_rows, dt, stages, spill_passes):
  d = _DT[dt]

  if mode == "state_rmw":
    # Generic loop-carried DRAM/L1 state update: S[c, t] = f(S[c, t], v) with controllable sync/spill density!
    @b.kernel(cores=cores)
    def recur_rmw(graph, S_in, vec_in):
      out = S_in
      v_l1 = vec_in[graph.core.id].read()
      carry = b.zeros((faces, face_rows, 16))
      for t, state in graph.loop(trips, carry=dict(carry=carry)):
        carry = state.carry
        s_l1 = S_in[graph.core.id, t].read(depth=stages)
        sv = s_l1
        vv = v_l1
        # Controllable chain of SFPU + optional L1 pack/unpack spills (creates 10..90 SYNCs!)
        acc = sv * carry + vv
        for _ in range(spill_passes):
          tmp = acc.pack(dtype=d)
          acc = tmp * 0.5 + v_l1
        if inner_steps >= 2:
          acc = acc.sum(over=b.cols).bcast(row=0) * 0.0625 + acc
        if inner_steps >= 4:
          tmp2 = acc.silu().pack(dtype=d)
          acc = tmp2 + sv * 0.25
        if inner_steps >= 6:
          acc = acc.max(over=b.cols).bcast(row=0) - acc
          tmp3 = acc.sigmoid().pack(dtype=d)
          acc = tmp3 * carry
        out[graph.core.id, t] = acc.pack(dtype=d)
        carry = carry * 0.9 + acc * 0.1
        state.next(carry=carry)
      carry = state.carry
      carry.pack(dtype=d)
      return out

    return recur_rmw

  if mode == "nested_state":
    # 2D nested loop over (outer_t, inner_steps) with in-place state update & cross-tile reduction (sync-heavy!)
    @b.kernel(cores=cores)
    def nested_rmw(graph, S_in, a_in, b_in):
      out = S_in
      y_out = graph.dram((cores, trips, faces, face_rows, 16), d)
      a_l1 = a_in[graph.core.id].read()
      b_l1 = b_in[graph.core.id].read()

      for i in graph.loop(trips):
        row_y = b.zeros((faces, face_rows, 16))
        for j, state in graph.loop(inner_steps, carry=dict(row_y=row_y)):
          row_y = state.row_y
          st = S_in[graph.core.id, i, j].read(depth=stages)
          s_d = st
          a_d = a_l1
          b_d = b_l1
          u = s_d * a_d + b_d
          for _ in range(spill_passes):
            p = u.pack(dtype=d)
            u = p + s_d * 0.25
          proj = (u * a_d).sum(over=b.cols)
          upd = u + proj.bcast(row=0) * b_d
          out[graph.core.id, i, j] = upd.pack(dtype=d)
          row_y = row_y + upd.sum(over=b.cols)
          state.next(row_y=row_y)
        row_y = state.row_y
        y_out[graph.core.id, i] = row_y.pack(dtype=d)
      return out, y_out

    return nested_rmw

  # mode == "short_norm": short 5..25us latency-bound multi-op norm/gated-act kernel
  @b.kernel(cores=cores)
  def short_norm(graph, x_in, w_in, g_in):
    out = graph.dram((cores, trips, faces, face_rows, 16), d)
    w_l1 = (w_in[0].multicast() if (stages >= 2 and cores > 1) else w_in[0].read())
    for t in graph.loop(trips):
      xl = x_in[graph.core.id, t].read(depth=stages)
      gl = g_in[graph.core.id, t].read(depth=stages)
      x_d = xl
      if spill_passes >= 1:
        sq = (x_d * x_d).pack(dtype=dtypes.f32)
        inv = (sq.sum(over=b.cols) * 0.0625 + 1e-5).rsqrt().bcast(row=0)
      else:
        inv = ((x_d * x_d).sum(over=b.cols) * 0.0625 + 1e-5).rsqrt().bcast(row=0)
      y = x_d * inv * (w_l1 + 1.0)
      if inner_steps >= 2:
        y = y * gl.silu()
      out[graph.core.id, t] = y.pack(dtype=d)
    return out

  return short_norm


def _serial_recur_params(r):
  k = _make_serial_recur(
    r["cores"], r["mode"], r["trips"], r["inner_steps"], r["faces"], r["face_rows"], r["dt"], r["stages"], r["spill_passes"]
  )
  d = _DT[r["dt"]]
  fr, f = r["face_rows"], r["faces"]
  if r["mode"] == "state_rmw":
    return k, [b.Buffer((r["cores"], r["trips"], f, fr, 16), d), b.Buffer((r["cores"], f, fr, 16), d)], {}
  if r["mode"] == "nested_state":
    return k, [
      b.Buffer((r["cores"], r["trips"], r["inner_steps"], f, fr, 16), d),
      b.Buffer((r["cores"], f, fr, 16), d),
      b.Buffer((r["cores"], f, fr, 16), d),
    ], {}
  return k, [
    b.Buffer((r["cores"], r["trips"], f, fr, 16), d),
    b.Buffer((1, f, fr, 16), d),
    b.Buffer((r["cores"], r["trips"], f, fr, 16), d),
  ], {}


def serial_recur_groups(seed=801, count=75):
  rng = Random(seed)
  seen = set()
  attempts = 0
  while len(seen) < count and attempts < count * 15:
    attempts += 1
    mode = rng.choice(["state_rmw", "nested_state", "nested_state", "short_norm"])
    cores = rng.choice([16, 20, 32, 48, 64, 80, 128, 138])
    dt = rng.choice(["f32", "bf16"])
    if mode == "state_rmw":
      trips = rng.choice([4, 8, 16, 32, 64])
      inner_steps = rng.choice([1, 2, 4, 6])
      face_rows = rng.choice([1, 16])
      faces = rng.choice([1, 2, 4])
      cands = [(1, 0), (2, 0), (1, 1), (2, 2), (1, 3)]
    elif mode == "nested_state":
      trips = rng.choice([2, 4, 8])
      inner_steps = rng.choice([4, 8, 16])
      face_rows = rng.choice([1, 16])
      faces = rng.choice([1, 2])
      cands = [(1, 0), (2, 0), (1, 1), (2, 1), (1, 2)]
    else:
      trips = rng.choice([1, 2, 4, 8])
      inner_steps = rng.choice([1, 2])
      face_rows = rng.choice([1, 16])
      faces = rng.choice([1, 2, 4])
      cands = [(1, 0), (2, 0), (1, 1), (3, 1)]
    key = (mode, cores, trips, inner_steps, faces, face_rows, dt)
    if key in seen:
      continue
    rng.shuffle(cands)
    valid = []
    for st, sp in cands[:4]:
      row = dict(
        suite="serial_recur", seed=seed, group=len(seen) + 1, mode=mode, cores=cores,
        trips=trips, inner_steps=inner_steps, faces=faces, face_rows=face_rows,
        dt=dt, stages=st, spill_passes=sp, variant=f"{mode}_st{st}_sp{sp}",
      )
      try:
        k, args, kw = _serial_recur_params(row)
        k.lower(*args, **kw, to="emit")
        valid.append(row)
      except Exception:
        continue
    if len(valid) >= 2:
      seen.add(key)
      yield valid


# =============================================================================
# Suite A2: Chunked Online-Softmax (Decode, Prefill, 2D LSE Stats)
# =============================================================================


@cache
def _make_chunked_softmax(cores, mode, hd_tiles, kv_dt, stages, hoist_q, gated):

  if mode == "dec_online":
    # Generic online-softmax decode with runtime pos (short 8..512), good (hoist_q, stages>=2) vs bad (no hoist, stages=1)
    @b.kernel(cores=cores)
    def dec_online(graph, Q, K_cache, V_cache):
      pos = graph.param("pos", 1, 513)
      out = graph.dram((cores, hd_tiles, 1, 16), dtypes.f32)
      n_blk = (pos + 15) // 16
      q_l1 = Q[graph.core.id].read() if hoist_q else None
      m, l, o = b.full((1, 16), -100.0), b.full((1, 16), 1e-6), b.zeros((hd_tiles, 1, 16))
      for blk, state in graph.loop(n_blk, carry=dict(m=m, l=l, o=o)):
        m, l, o = state.m, state.l, state.o
        ql = q_l1 if hoist_q else Q[graph.core.id].read()
        kb = K_cache[blk].read(depth=stages)
        vb = V_cache[blk].read(depth=stages)
        scores = b.zeros((1, 16))
        for d, inner in graph.loop(hd_tiles, carry=dict(scores=scores)): inner.next(scores=inner.scores + ql[d].matmul(kb[d], fidelity=1))
        scores = inner.scores
        m_cur = scores.max(over=b.cols)
        m_new = (m_cur > m).where(m_cur, m)
        alpha = (m - m_new).exp()
        p = (scores - m_new).exp()
        m = m_new
        l = l * alpha + p.sum(over=b.cols)
        p_l1 = p.pack(dtype=dtypes.bf16)
        o = o * alpha
        o = o + p_l1.matmul(vb, fidelity=1)
        state.next(m=m, l=l, o=o)
      m, l, o = state.m, state.l, state.o
      res = o * l.recip()
      if gated:
        res = res * (q_l1 if hoist_q else Q[graph.core.id].read()).sigmoid()
      out[graph.core.id] = res.pack(dtype=dtypes.f32)
      return out

    return dec_online

  if mode == "prefill_attn":
    # Full-tile (face=16) QK^T + online softmax + PV loop (like FlashAttention prefill!)
    @b.kernel(cores=cores)
    def prefill_attn(graph, Q, K, V):
      kv_blks = K.tiles[0]
      out = graph.dram((cores, hd_tiles, 16, 16), dtypes.bf16)
      q_l1 = Q[graph.core.id].read() if hoist_q else None
      m, l, o = b.full((16, 16), -100.0), b.full((16, 16), 1e-6), b.zeros((hd_tiles, 16, 16))
      for blk, state in graph.loop(kv_blks, carry=dict(m=m, l=l, o=o)):
        m, l, o = state.m, state.l, state.o
        ql = q_l1 if hoist_q else Q[graph.core.id].read()
        kb = K[blk].read(depth=stages)
        vb = V[blk].read(depth=stages)
        s = b.zeros((16, 16))
        for d, inner in graph.loop(hd_tiles, carry=dict(s=s)): inner.next(s=inner.s + ql[d].matmul(kb[d].T, fidelity=1))
        s = inner.s
        m_cur = s.max(over=b.cols)
        m_new = (m_cur > m).where(m_cur, m)
        alpha = (m - m_new).exp()
        p = (s - m_new.bcast(row=0)).exp()
        m = m_new
        l = l * alpha + p.sum(over=b.cols)
        p_l1 = p.pack(dtype=dtypes.bf16)
        o = o * alpha
        o = o + p_l1.matmul(vb, fidelity=1)
        state.next(m=m, l=l, o=o)
      m, l, o = state.m, state.l, state.o
      out[graph.core.id] = (o * l.recip()).pack(dtype=dtypes.bf16)
      return out

    return prefill_attn

  # mode == "chunk_lse": 2D chunked log-sum-exp partial stats (like CE loss / vocab softmax reductions)
  @b.kernel(cores=cores)
  def chunk_lse(graph, X):
    _, n_chunks, _ = X.tiles
    out_m = graph.dram((cores, 1, 16, 16), dtypes.f32)
    out_l = graph.dram((cores, 1, 16, 16), dtypes.f32)
    m, l = b.full((1, 16, 16), -100.0), b.full((1, 16, 16), 1e-6)
    for j, state in graph.loop(n_chunks, carry=dict(m=m, l=l)):
      m, l = state.m, state.l
      xl = X[graph.core.id, j].read(depth=stages)
      x_d = xl
      m_cur = x_d.max(over=b.cols)
      m_new = (m_cur > m).where(m_cur, m)
      alpha = (m - m_new).exp()
      m = m_new
      l = l * alpha + (x_d - m_new.bcast(row=0)).exp().sum(over=b.cols)
      state.next(m=m, l=l)
    m, l = state.m, state.l
    out_m[graph.core.id] = m.pack(dtype=dtypes.f32)
    out_l[graph.core.id] = l.pack(dtype=dtypes.f32)
    return out_m, out_l

  return chunk_lse


def _chunked_softmax_params(r):
  k = _make_chunked_softmax(r["cores"], r["mode"], r["hd_tiles"], r["kv_dt"], r["stages"], r["hoist_q"], r["gated"])
  dt_kv = _DT[r["kv_dt"]]
  if r["mode"] == "dec_online":
    pos = r["params"]["pos"]
    return k, [
      b.Buffer((r["cores"], r["hd_tiles"], 1, 16), dtypes.bf16),
      b.Buffer((r["kv_blks"], r["hd_tiles"], 16, 16), dt_kv),
      b.Buffer((r["kv_blks"], r["hd_tiles"], 16, 16), dt_kv),
    ], dict(pos=pos)
  if r["mode"] == "prefill_attn":
    return k, [
      b.Buffer((r["cores"], r["hd_tiles"], 16, 16), dtypes.bf16),
      b.Buffer((r["kv_blks"], r["hd_tiles"], 16, 16), dt_kv),
      b.Buffer((r["kv_blks"], r["hd_tiles"], 16, 16), dt_kv),
    ], {}
  return k, [b.Buffer((r["cores"], r["kv_blks"], r["hd_tiles"], 16, 16), dt_kv)], {}


def chunked_softmax_groups(seed=811, count=70):
  rng = Random(seed)
  seen = set()
  attempts = 0
  while len(seen) < count and attempts < count * 15:
    attempts += 1
    mode = rng.choice(["dec_online", "dec_online", "prefill_attn", "chunk_lse"])
    if mode == "dec_online":
      cores = rng.choice([16, 32, 64, 128, 138])
      hd_tiles = rng.choice([1, 2, 4])
      kv_dt = rng.choice(["bf16", "bfp8"])
      kv_blks = 32
      pos = rng.choice([8, 16, 32, 48, 64, 128, 256, 512])
      gated = rng.choice([False, True])
      cands = [(1, False), (1, True), (2, True), (3, True)]
      params = {"pos": pos}
    elif mode == "prefill_attn":
      cores = rng.choice([20, 40, 80, 130, 138])
      hd_tiles = rng.choice([1, 2, 4])
      kv_dt = rng.choice(["bf16", "bfp8"])
      kv_blks = rng.choice([2, 4, 8, 16])
      gated = False
      cands = [(1, False), (1, True), (2, True), (3, True)]
      params = {}
    else:
      cores = rng.choice([20, 40, 80, 138])
      hd_tiles = rng.choice([1, 2, 4])
      kv_dt = rng.choice(["bf16", "f32"])
      kv_blks = rng.choice([4, 8, 16, 32, 64])
      gated = False
      cands = [(1, True), (2, True), (3, True), (4, True)]
      params = {}
    key = (mode, cores, hd_tiles, kv_dt, kv_blks, params.get("pos", 0), gated)
    if key in seen:
      continue
    rng.shuffle(cands)
    valid = []
    for st, hq in cands[:4]:
      row = dict(
        suite="chunked_softmax", seed=seed, group=len(seen) + 1, mode=mode, cores=cores,
        hd_tiles=hd_tiles, kv_dt=kv_dt, kv_blks=kv_blks, stages=st, hoist_q=hq,
        gated=gated, params=params, variant=f"{mode}_st{st}_hq{int(hq)}",
      )
      try:
        k, args, kw = _chunked_softmax_params(row)
        k.lower(*args, **kw, to="emit")
        valid.append(row)
      except Exception:
        continue
    if len(valid) >= 2:
      seen.add(key)
      yield valid


# =============================================================================
# Suite A3: Dense GEMV Schedules (Good vs Bad: tiny slabs 1..32, un-hoisted reads)
# =============================================================================


@cache
def _make_gemv_sched(cores, w_dt, out_dt, slab, fidelity, stages, mode, x_policy):
  dt_o = _DT[out_dt]

  if mode == "dual":
    @b.kernel(cores=cores)
    def gemv_d(graph, x, W):
      nb, _, K, _ = W.tiles
      out = graph.dram((nb, 4, 1, 16), dt_o)
      x_l1 = (x.multicast() if (x_policy == "mcast" and cores > 1) else x.read()) if x_policy != "reread" else None
      for j in graph.shard(nb):
        xj = x_l1 if x_policy != "reread" else x.read()
        g, u = b.zeros((4, 1, 16)), b.zeros((4, 1, 16))
        for s, state in graph.loop(K // slab, carry=dict(g=g, u=u)):
          g, u = state.g, state.u
          k0 = s * slab
          wg = W[j, 0, k0 : k0 + slab].read(depth=stages)
          wu = W[j, 1, k0 : k0 + slab].read(depth=stages)
          for k, inner in graph.loop(slab, carry=dict(g=g, u=u)):
            g, u = inner.g, inner.u
            kk = k0 + k
            xb = xj[kk // 4, kk % 4]
            g = g + xb.matmul(wg[k], fidelity=fidelity)
            u = u + xb.matmul(wu[k], fidelity=fidelity)
            inner.next(g=g, u=u)
          state.next(**inner.result)
        g, u = state.g, state.u
        out[j] = (g.silu() * u).pack(dtype=dt_o)
      return out
    return gemv_d

  if mode == "res":
    @b.kernel(cores=cores)
    def gemv_r(graph, x, W, res):
      nb, K, _ = W.tiles
      out = res
      x_l1 = (x.multicast() if (x_policy == "mcast" and cores > 1) else x.read()) if x_policy != "reread" else None
      for j in graph.shard(nb):
        xj = x_l1 if x_policy != "reread" else x.read()
        acc = b.zeros((4, 1, 16))
        for s, state in graph.loop(K // slab, carry=dict(acc=acc)):
          acc = state.acc
          k0 = s * slab
          ws = W[j, k0 : k0 + slab].read(depth=stages)
          for k, inner in graph.loop(slab, carry=dict(acc=acc)):
            inner.next(acc=inner.acc + xj[(k0 + k) // 4, (k0 + k) % 4].matmul(ws[k], fidelity=fidelity))
          state.next(acc=inner.acc)
        acc = state.acc
        out[j] = (acc + res[j].read()).pack()
      return out
    return gemv_r

  @b.kernel(cores=cores)
  def gemv_b(graph, x, W):
    nb, K, _ = W.tiles
    out = graph.dram((nb, 4, 1, 16), dt_o)
    x_l1 = (x.multicast() if (x_policy == "mcast" and cores > 1) else x.read()) if x_policy != "reread" else None
    for j in graph.shard(nb):
      xj = x_l1 if x_policy != "reread" else x.read()
      acc = b.zeros((4, 1, 16))
      for s, state in graph.loop(K // slab, carry=dict(acc=acc)):
        acc = state.acc
        k0 = s * slab
        ws = W[j, k0 : k0 + slab].read(depth=stages)
        for k, inner in graph.loop(slab, carry=dict(acc=acc)):
          inner.next(acc=inner.acc + xj[(k0 + k) // 4, (k0 + k) % 4].matmul(ws[k], fidelity=fidelity))
        state.next(acc=inner.acc)
      acc = state.acc
      out[j] = acc.pack(dtype=dt_o)
    return out
  return gemv_b


def _gemv_sched_params(r):
  k = _make_gemv_sched(r["cores"], r["w_dt"], r["out_dt"], r["slab"], r["fidelity"], r["stages"], r["mode"], r["x_policy"])
  x = b.Buffer((r["K"] // 4, 4, 1, 16), dtypes.bf16)
  if r["mode"] == "dual":
    return k, [x, b.Buffer((r["nb"], 2, r["K"], 4, 16, 16), _DT[r["w_dt"]])], {}
  if r["mode"] == "res":
    return k, [x, b.Buffer((r["nb"], r["K"], 4, 16, 16), _DT[r["w_dt"]]), b.Buffer((r["nb"], 4, 1, 16), dtypes.f32)], {}
  return k, [x, b.Buffer((r["nb"], r["K"], 4, 16, 16), _DT[r["w_dt"]])], {}


def gemv_sched_groups(seed=821, count=65):
  rng = Random(seed)
  seen = set()
  attempts = 0
  while len(seen) < count and attempts < count * 15:
    attempts += 1
    mode = rng.choice(["basic", "basic", "dual", "res"])
    w_dt = rng.choice(["bfp4", "bfp8", "bfp8", "bf16"])
    out_dt = "f32" if mode == "res" else rng.choice(["f32", "bf16"])
    fidelity = 1 if w_dt == "bfp4" else rng.choice([1, 2, 4])
    cores = rng.choice([20, 40, 64, 80, 128, 136, 138])
    K = rng.choice([64, 128, 256, 384, 512])
    nb = rng.choice([cores, cores * 2])
    key = (mode, w_dt, out_dt, fidelity, cores, K, nb)
    if key in seen:
      continue
    # Mix good (slab=16/32, stages=2/3, mcast) and bad (slab=2/4/8, stages=1, reread/direct)!
    cands = [
      (2, 1, "reread"),
      (4, 1, "direct"),
      (8, 1, "direct"),
      (8, 2, "mcast"),
      (8, 3, "direct"),
      (16, 2, "mcast"),
      (16, 3, "mcast"),
      (32, 2, "mcast"),
    ]
    rng.shuffle(cands)
    valid = []
    for sl, st, xp in cands:
      if K % sl != 0:
        continue
      row = dict(
        suite="gemv_sched", seed=seed, group=len(seen) + 1, mode=mode, w_dt=w_dt, out_dt=out_dt,
        fidelity=fidelity, cores=cores, K=K, nb=nb, slab=sl, stages=st, x_policy=xp,
        variant=f"{mode}_s{sl}_st{st}_{xp}",
      )
      try:
        k, args, kw = _gemv_sched_params(row)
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
# Suite A4: Dense 2D Slab GEMM Schedules (Good vs Bad: direct vs mcast, phases 1..4)
# =============================================================================


@cache
def _make_gemm_2d(cores, in_b, out_dt, rm, rn, slab, folded, phases, a_st, b_st, route):
  dt_o = _DT[out_dt]

  @b.kernel(cores=cores)
  def gemm_2d(graph, A, B):
    mb, _, kt = A.tiles
    nb = B.tiles[0]
    out = graph.dram((mb, 4, nb, 4, 16, 16), dt_o)
    m_blks, n_blks = mb // rm, nb // rn
    noc_r, noc_c = (1, 0) if route == "mcast_10" else (0, 1)

    if folded == 0:
      gc, gr = (13, 10) if cores == 130 else (cores // 10, 10)
      m_waves, n_waves = (m_blks + gr - 1) // gr, (n_blks + gc - 1) // gc
      row = None if route == "direct" else graph.rect(0, graph.core.y, gc, 1, root=(graph.core.y % gc, graph.core.y), noc=noc_r)
      col = None if route == "direct" else graph.rect(graph.core.x, 0, 1, gr, root=(graph.core.x, (graph.core.x + 1) % gr), noc=noc_c)
      exact = (m_blks % gr == 0) and (n_blks % gc == 0)

      def coords(wi, wj):
        mr = (wi * gr + graph.core.y) * rm
        nr = (wj * gc + graph.core.x) * rn
        if exact:
          return mr, nr, 1
        return (mr < mb).where(mr, 0), (nr < nb).where(nr, 0), (mr < mb) & (nr < nb)
    else:
      m_waves, n_waves = (m_blks + 15) // 16, (n_blks + 7) // 8
      in_l = graph.core.x < 8
      in_r = (graph.core.x >= 8) & (graph.core.y < 8)
      in_g = in_l | in_r
      if route == "direct":
        row = col = None
      else:
        row = graph.rect(
          in_l.where(0, graph.core.x), in_l.where(graph.core.y, in_r.where(0, graph.core.y)),
          in_l.where(8, 1), in_l.where(1, in_r.where(8, 1)),
          root=(in_l.where(graph.core.y % 8, graph.core.x), in_l.where(graph.core.y, in_r.where(graph.core.x - 8, graph.core.y))),
          noc=noc_r,
        )
        col = graph.rect(
          in_l.where(graph.core.x, in_r.where(8, graph.core.x)), in_l.where(0, graph.core.y),
          in_l.where(1, in_r.where(6, 1)), in_l.where(10, 1),
          root=(in_l.where(graph.core.x, in_r.where(8 + (graph.core.y + 1) % 6, graph.core.x)),
                       in_l.where((graph.core.x + 1) % 10, graph.core.y)),
          noc=noc_c,
        )

      def coords(wi, wj):
        mr = (16 * wi + in_l.where(graph.core.y, 10 + graph.core.x - 8)) * rm
        nr = (8 * wj + in_l.where(graph.core.x, graph.core.y)) * rn
        return (in_g & (mr < mb)).where(mr, 0), (in_g & (nr < nb)).where(nr, 0), in_g & (mr < mb) & (nr < nb)

    for wi in graph.loop(m_waves):
      for wj in graph.loop(n_waves):
        mr, nr, valid = coords(wi, wj)

        acc_buf = graph.l1((rm, rn, 4, 4, 16, 16), dt_o)
        for s in graph.loop(kt // slab):
          s0 = s * slab
          right = B[nr : nr + rn, s0 : s0 + slab].multicast(depth=b_st, to=col) if col else B[nr : nr + rn, s0 : s0 + slab].read(depth=b_st)
          for r in graph.loop(rm):
            left = A[mr + r, :, s0 : s0 + slab].multicast(depth=a_st, to=row) if row else A[mr + r, :, s0 : s0 + slab].read(depth=a_st)
            for j in graph.loop(rn):
              acc = b.zeros((4, 4, 16, 16))
              for k, state in graph.loop(slab, carry=dict(acc=acc)): state.next(acc=state.acc + left[:, k].matmul(right[j, k], fidelity=phases))
              acc = state.acc
              acc.pack(to=acc_buf[r, j], add=s > 0)

        with graph.when(valid):
          for r in graph.loop(rm):
            for j in graph.loop(rn):
              for ri in graph.loop(4):
                out[mr + r, ri, nr + j] = acc_buf[r, j, ri]
    return out

  return gemm_2d


def _gemm_2d_params(r):
  k = _make_gemm_2d(
    r["cores"], r["in_b"], r["out_dt"], r["rm"], r["rn"], r["slab"],
    r["folded"], r["phases"], r["a_st"], r["b_st"], r["route"],
  )
  return k, [b.Buffer((r["mb"], 4, r["kt"], 16, 16), dtypes.bf16), b.Buffer((r["nb"], r["kt"], 4, 16, 16), _DT[r["in_b"]])], {}


def gemm_2d_sched_groups(seed=831, count=75):
  rng = Random(seed)
  seen = set()
  attempts = 0
  while len(seen) < count and attempts < count * 15:
    attempts += 1
    in_b = rng.choice(["bf16", "bfp8"])
    out_dt = rng.choice(["bf16", "f32"])
    phases = rng.choice([1, 2, 3, 4])
    mb = rng.choice([16, 32, 48, 64])
    nb = rng.choice([16, 24, 32, 48])
    kt = rng.choice([16, 32, 48, 64, 96])
    key = (in_b, out_dt, phases, mb, nb, kt)
    if key in seen:
      continue
    # Contrast folded=0 (130c) vs folded=1 (138c), direct (bad!) vs mcast_01/mcast_10, stages 1..6, slab 4..16!
    cands = [
      (0, 130, 1, 1, 8, 1, 1, "direct"),
      (0, 130, 1, 1, 16, 2, 2, "mcast_01"),
      (0, 130, 2, 1, 8, 4, 2, "mcast_01"),
      (0, 130, 1, 2, 16, 4, 2, "mcast_10"),
      (1, 138, 1, 1, 8, 1, 1, "direct"),
      (1, 138, 2, 1, 16, 4, 2, "mcast_01"),
      (1, 138, 1, 2, 16, 6, 4, "mcast_10"),
      (1, 138, 2, 2, 8, 4, 2, "mcast_01"),
      (0, 80, 1, 1, 16, 2, 2, "mcast_01"),
      (0, 40, 2, 1, 8, 2, 2, "direct"),
    ]
    rng.shuffle(cands)
    valid = []
    for fld, nc, rm, rn, sl, ast, bst, rt in cands:
      if mb % rm != 0 or nb % rn != 0 or kt % sl != 0:
        continue
      row = dict(
        suite="gemm_2d_sched", seed=seed, group=len(seen) + 1, cores=nc,
        mb=mb, nb=nb, kt=kt, in_b=in_b, out_dt=out_dt, phases=phases,
        rm=rm, rn=rn, slab=sl, folded=fld, a_st=ast, b_st=bst, route=rt,
        stages=ast, variant=f"f{fld}_r{rm}x{rn}_s{sl}_{rt}_st{ast}",
      )
      try:
        k, args, kw = _gemm_2d_params(row)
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
# Suite A5: Pathological / Bad-Schedule Zoo (Paired Good vs Bad!)
# =============================================================================


@cache
def _make_bad_pattern(cores, kind, trips, faces, dt, mode):
  d = _DT[dt]

  if kind == "bank_clash":
    # Stride=1 (good, 8 XOR banks) vs Stride=8 (bad, all cores hit same bank!) vs Stride=0 (catastrophic single addr!)
    @b.kernel(cores=cores)
    def bank_k(graph, X):
      out = graph.dram((cores, faces, 16, 16), d)
      stride = 1 if mode == "good_s1" else (8 if mode == "bad_s8" else 0)
      base = graph.core.id * stride
      acc = b.zeros((faces, 16, 16))
      for t, state in graph.loop(trips, carry=dict(acc=acc)): state.next(acc=state.acc + X[base + t].read(depth=2 if mode == "good_s1" else 1))
      acc = state.acc
      out[graph.core.id] = acc.pack(dtype=d)
      return out
    return bank_k

  if kind == "l1_spills":
    # Good: keep in Dst (0 spills, stages=2) vs Bad: pack->unpack spill 1x or 3x inside loop + stages=1!
    n_sp = 0 if mode == "good_0sp" else (1 if mode == "bad_1sp" else 3)
    st = 2 if mode == "good_0sp" else 1
    @b.kernel(cores=cores)
    def spill_k(graph, X):
      out = graph.dram((cores, faces, 16, 16), d)
      acc = b.zeros((faces, 16, 16))
      for t, state in graph.loop(trips, carry=dict(acc=acc)):
        acc = state.acc
        v = X[graph.core.id, t].read(depth=st)
        cur = acc + v.silu()
        for _ in range(n_sp):
          p = cur.pack(dtype=d)
          cur = p * 0.5 + 0.125
        acc = cur
        state.next(acc=acc)
      acc = state.acc
      out[graph.core.id] = acc.pack(dtype=d)
      return out
    return spill_k

  if kind == "imbalance":
    # Good: all cores work vs Bad: only 1 core or 4 cores active doing all trips while rest idle!
    act_c = cores if mode == "good_all" else (1 if mode == "bad_1core" else 4)
    per_c = max(1, (trips * cores) // act_c)
    @b.kernel(cores=cores)
    def imb_k(graph, X):
      out = graph.dram((cores, faces, 16, 16), d)
      with graph.when(graph.core.id < act_c):
        acc = b.zeros((faces, 16, 16))
        for t, state in graph.loop(per_c, carry=dict(acc=acc)): state.next(acc=state.acc + X[t % trips].read(depth=2))
        acc = state.acc
        out[graph.core.id] = acc.pack(dtype=d)
      return out
    return imb_k

  if kind == "send_stages":
    # Directly covers L1 send stages=1 (bad/stalled) vs stages=2,4 + noc0/noc1!
    st = int(mode.split("_")[1][2:])
    @b.kernel(cores=cores)
    def send_k(graph, X):
      out = graph.dram((cores, faces, 16, 16), d)
      # Pair adjacent cores within same column (core.y ^ 1) so peer is always valid for even-row grids!
      peer = (graph.core.x, graph.core.y ^ 1)
      acc = b.zeros((faces, 16, 16))
      for t, state in graph.loop(trips, carry=dict(acc=acc)):
        acc = state.acc
        xl = X[graph.core.id, t].read(depth=st)
        rx = xl.send(to=peer)
        acc = acc + rx
        state.next(acc=acc)
      acc = state.acc
      out[graph.core.id] = acc.pack(dtype=d)
      return out
    return send_k

  # kind == "bcast_bad": good mcast vs un-multicast direct broadcast vs stages=1 direct
  @b.kernel(cores=cores)
  def bcast_k(graph, X):
    out = graph.dram((cores, faces, 16, 16), d)
    grp = graph.core.all.with_root((0, 0), noc=0) if mode == "good_mcast" else None
    st = 2 if mode != "bad_dir_st1" else 1
    acc = b.zeros((faces, 16, 16))
    for t, state in graph.loop(trips, carry=dict(acc=acc)):
      state.next(acc=state.acc + X[t].multicast(depth=st, to=grp) if grp else X[t].read(depth=st))
    acc = state.acc
    out[graph.core.id] = acc.pack(dtype=d)
    return out
  return bcast_k


def _bad_pattern_params(r):
  k = _make_bad_pattern(r["cores"], r["kind"], r["trips"], r["faces"], r["dt"], r["mode"])
  d = _DT[r["dt"]]
  if r["kind"] == "bank_clash":
    return k, [b.Buffer((r["cores"] * 8 + r["trips"] + 16, r["faces"], 16, 16), d)], {}
  if r["kind"] in ("l1_spills", "send_stages"):
    return k, [b.Buffer((r["cores"], r["trips"], r["faces"], 16, 16), d)], {}
  return k, [b.Buffer((r["trips"], r["faces"], 16, 16), d)], {}


def bad_pattern_groups(seed=841, count=65):
  rng = Random(seed)
  seen = set()
  attempts = 0
  while len(seen) < count and attempts < count * 15:
    attempts += 1
    kind = rng.choice(["bank_clash", "l1_spills", "imbalance", "send_stages", "bcast_bad"])
    if kind == "send_stages":
      cores = rng.choice([20, 40, 80, 130, 138])
      trips = rng.choice([4, 8, 16, 32])
      faces = rng.choice([1, 2, 4])
      dt = rng.choice(["f32", "bf16"])
      modes = ["s_st1_noc0", "s_st2_noc0", "s_st4_noc0", "s_st1_noc1", "s_st2_noc1"]
    elif kind == "imbalance":
      cores = rng.choice([16, 32, 64, 138])
      trips = rng.choice([2, 4, 8])
      faces = rng.choice([1, 2])
      dt = rng.choice(["f32", "bf16"])
      modes = ["good_all", "bad_4core", "bad_1core"]
    elif kind == "bank_clash":
      cores = rng.choice([20, 40, 80, 138])
      trips = rng.choice([4, 8, 16, 32])
      faces = rng.choice([1, 2, 4])
      dt = rng.choice(["f32", "bf16", "bfp8"])
      modes = ["good_s1", "bad_s8", "bad_s0"]
    elif kind == "l1_spills":
      cores = rng.choice([20, 40, 80, 138])
      trips = rng.choice([4, 8, 16, 32])
      faces = rng.choice([1, 2, 4])
      dt = rng.choice(["f32", "bf16", "f16"])
      modes = ["good_0sp", "bad_1sp", "bad_3sp"]
    else:
      cores = rng.choice([20, 40, 80, 138])
      trips = rng.choice([4, 8, 16, 32])
      faces = rng.choice([1, 2, 4])
      dt = rng.choice(["f32", "bf16"])
      modes = ["good_mcast", "bad_dir_st2", "bad_dir_st1"]
    key = (kind, cores, trips, faces, dt)
    if key in seen:
      continue
    valid = []
    for m in modes[:4]:
      row = dict(
        suite="bad_patterns", seed=seed, group=len(seen) + 1, kind=kind,
        cores=cores, trips=trips, faces=faces, dt=dt, mode=m,
        stages=1 if "st1" in m or "bad" in m else 2, variant=f"{kind}_{m}",
      )
      try:
        k, args, kw = _bad_pattern_params(row)
        k.lower(*args, **kw, to="emit")
        valid.append(row)
      except Exception:
        continue
    if len(valid) >= 2:
      seen.add(key)
      yield valid


# =============================================================================
# Suite A6: 2-Card 2x400G Ethernet Edge & Good-vs-Bad Batched vs Tiny Rounds
# =============================================================================


@cache
def _make_eth_edge(cores, dt, face_rows, faces, rounds, fused_op):
  d = _DT[dt]

  @b.kernel(cores=cores)
  def eth_k(graph, X):
    out = graph.dram((cores, faces, face_rows, 16), d)
    acc = X[graph.core.id].read()
    for _, state in graph.loop(rounds, carry=dict(acc=acc)):
      acc = state.acc
      cur = acc.pack(dtype=d)
      peer = cur.exchange()
      v = acc + peer
      acc = v.silu() * 0.5 if fused_op else v
      state.next(acc=acc)
    acc = state.acc
    out[graph.core.id] = acc.pack(dtype=d)
    return out

  return eth_k


def _eth_edge_params(r):
  k = _make_eth_edge(r["cores"], r["dt"], r["face_rows"], r["faces"], r["rounds"], r["fused_op"])
  return k, [b.Buffer((r["cores"], r["faces"], r["face_rows"], 16), _DT[r["dt"]])], {}


def eth_edge_groups(seed=851, count=45):
  rng = Random(seed)
  seen = set()
  attempts = 0
  while len(seen) < count and attempts < count * 15:
    attempts += 1
    cores = rng.choice([1, 2, 4, 8, 16, 32, 64, 138])
    dt = rng.choice(["bf16", "f32"])
    face_rows = rng.choice([1, 16])
    faces = rng.choice([1, 2, 4, 8])
    fused_op = rng.choice([False, True])
    key = (cores, dt, face_rows, faces, fused_op)
    if key in seen:
      continue
    valid = []
    for rnd in (1, 2, 4, 8):
      row = dict(
        suite="eth_edge", seed=seed, group=len(seen) + 1, cores=cores, dt=dt,
        face_rows=face_rows, faces=faces, rounds=rnd, fused_op=fused_op,
        multi_card=True, stages=1, variant=f"eth_r{rnd}_f{int(fused_op)}",
      )
      try:
        k, args, kw = _eth_edge_params(row)
        k.lower(*args, **kw, to="emit")
        valid.append(row)
      except Exception:
        continue
    if len(valid) >= 2:
      seen.add(key)
      yield valid


# =============================================================================
# Dispatch & Hardware Timing Harness (Card 1 + 2-Card Cluster + VIZ=2 PMC)
# =============================================================================


_DISPATCH = {
  "serial_recur": _serial_recur_params,
  "chunked_softmax": _chunked_softmax_params,
  "gemv_sched": _gemv_sched_params,
  "gemm_2d_sched": _gemm_2d_params,
  "bad_patterns": _bad_pattern_params,
  "eth_edge": _eth_edge_params,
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
  single_gens = [
    ("serial_recur", True, lambda: serial_recur_groups(count=max(1, int(75 * scale)))),
    ("chunked_softmax", True, lambda: chunked_softmax_groups(count=max(1, int(70 * scale)))),
    ("gemv_sched", False, lambda: gemv_sched_groups(count=max(1, int(65 * scale)))),
    ("gemm_2d_sched", False, lambda: gemm_2d_sched_groups(count=max(1, int(75 * scale)))),
    ("bad_patterns", True, lambda: bad_pattern_groups(count=max(1, int(65 * scale)))),
  ]
  want = set(suites)

  with open(out_path, "a") as out_f:
    # Single-card suites on Card 1
    if any(name in want for name, _, _ in single_gens):
      c1 = b.Card(1)
      arena = [c1.alloc_dram((256 if i == 1 else 64) << 20) for i in range(6)]
      chunk = np.full(1 << 20, 0.125, dtype=np.float32)
      for a in arena:
        for off in range(0, 16 << 20, 4 << 20):
          c1.copy_host(True, a.addr + off, chunk)
      arena_addrs = {a.addr for a in arena}

      try:
        for sname, want_pmc, gen_fn in single_gens:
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

    # 2-card Ethernet suite
    if "eth_edge" in want:
      cluster = b.get_cluster()
      c0, c1 = cluster.cards[:2]
      a0 = [c0.alloc_dram(64 << 20) for _ in range(3)]
      a1 = [c1.alloc_dram(64 << 20) for _ in range(3)]
      chunk = np.full(1 << 20, 0.125, dtype=np.float32)
      for ar, card in ((a0, c0), (a1, c1)):
        for a in ar:
          card.copy_host(True, a.addr, chunk)
      arena_addrs = {a.addr for a in (*a0, *a1)}
      done = errs = 0
      try:
        for grp in eth_edge_groups(count=max(1, int(45 * scale))):
          for row in grp:
            try:
              k, args, kw = _DISPATCH["eth_edge"](row)
              cg = b.CommandGraph(cluster)
              outs = []
              for ar in (a0, a1):
                bound = [x.replace(mem=ar[i % 3].view(0, x.nbytes)) if isinstance(x, b.Buffer) else x for i, x in enumerate(args)]
                y = k.enqueue(cg, *bound, **kw, timed=True)
                outs.extend(y if isinstance(y, tuple) else (y,))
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
              out_f.write(json.dumps(row) + "\n")
              out_f.flush()
              done += 1
            except Exception as ex:
              errs += 1
              if errs <= 5:
                print(f"  [skip eth_edge] {ex}", flush=True)
        print(f"eth_edge: {done} timed ({errs} skipped)", flush=True)
      finally:
        for a in (*a0, *a1):
          a.free()


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("out")
  ap.add_argument(
    "--suites",
    nargs="+",
    default=["serial_recur", "chunked_softmax", "gemv_sched", "gemm_2d_sched", "bad_patterns", "eth_edge"],
  )
  ap.add_argument("--scale", type=float, default=1.0)
  args = ap.parse_args()
  time_rows(args.out, suites=args.suites, scale=args.scale)
