import argparse
import json
from functools import cache
from random import Random

import numpy as np

import tinybh as b
from ..runtime.abi import WALL_CLOCK_HZ
from ..tools import viz

_DT = {"f32": b.f32, "bf16": b.bf16, "bfp8": b.bfp8, "bfp4": b.bfp4, "f16": b.f16, "fp8": b.fp8e4m3}


# =============================================================================
# Suite A1: Serial / Sync-Heavy Recurrences & Short Latency-Bound Kernels
# =============================================================================


@cache
def _make_serial_recur(cores, mode, trips, inner_steps, faces, face_rows, dt, stages, spill_passes):
  d = _DT[dt]

  if mode == "state_rmw":
    # Generic loop-carried DRAM/L1 state update: S[c, t] = f(S[c, t], v) with controllable sync/spill density!
    @b.kernel(cores=cores)
    def recur_rmw(S_in, vec_in):
      out = b.dram.update(S_in)
      v_l1 = b.noc.read(vec_in[b.core.id])

      def outer(t, carry):
        s_l1 = b.noc.read(S_in[b.core.id, t], stages=stages)
        sv = b.unpack.dst(s_l1)
        vv = b.unpack.dst(v_l1)
        # Controllable chain of SFPU + optional L1 pack/unpack spills (creates 10..90 SYNCs!)
        acc = sv * carry + vv
        for _ in range(spill_passes):
          tmp = b.pack(acc, dtype=d)
          acc = b.unpack.dst(tmp) * 0.5 + b.unpack.dst(v_l1)
        if inner_steps >= 2:
          acc = b.sfpu.row_sum(acc).bcast(b.rows) * 0.0625 + acc
        if inner_steps >= 4:
          tmp2 = b.pack(b.silu(acc), dtype=d)
          acc = b.unpack.dst(tmp2) + sv * 0.25
        if inner_steps >= 6:
          acc = b.sfpu.row_max(acc).bcast(b.rows) - acc
          tmp3 = b.pack(b.sigmoid(acc), dtype=d)
          acc = b.unpack.dst(tmp3) * carry
        out[b.core.id, t] = b.pack(acc, dtype=d)
        return carry * 0.9 + acc * 0.1

      final_c = b.fold(trips, b.dst.zeros((faces,), face=face_rows), outer)
      _ = b.pack(final_c, dtype=d)
      return out

    return recur_rmw

  if mode == "nested_state":
    # 2D nested loop over (outer_t, inner_steps) with in-place state update & cross-tile reduction (sync-heavy!)
    @b.kernel(cores=cores)
    def nested_rmw(S_in, a_in, b_in):
      out = b.dram.update(S_in)
      y_out = b.dram.alloc((cores, trips, faces), d, face=face_rows)
      a_l1 = b.noc.read(a_in[b.core.id])
      b_l1 = b.noc.read(b_in[b.core.id])

      for i in b.loop(trips):
        def inner_step(j, acc):
          st = b.noc.read(S_in[b.core.id, i, j], stages=stages)
          s_d = b.unpack.dst(st)
          a_d = b.unpack.dst(a_l1)
          b_d = b.unpack.dst(b_l1)
          u = s_d * a_d + b_d
          for _ in range(spill_passes):
            p = b.pack(u, dtype=d)
            u = b.unpack.dst(p) + s_d * 0.25
          proj = b.sfpu.row_sum(u * a_d)
          upd = u + proj.bcast(b.rows) * b_d
          out[b.core.id, i, j] = b.pack(upd, dtype=d)
          return acc + b.sfpu.row_sum(upd)

        row_y = b.fold(inner_steps, b.dst.zeros((faces,), face=face_rows), inner_step)
        y_out[b.core.id, i] = b.pack(row_y, dtype=d)
      return out, y_out

    return nested_rmw

  # mode == "short_norm": short 5..25us latency-bound multi-op norm/gated-act kernel
  @b.kernel(cores=cores)
  def short_norm(x_in, w_in, g_in):
    out = b.dram.alloc((cores, trips, faces), d, face=face_rows)
    w_l1 = b.noc.read(w_in[0], multicast=b.all_cores() if (stages >= 2 and cores > 1) else None)
    for t in b.loop(trips):
      xl = b.noc.read(x_in[b.core.id, t], stages=stages)
      gl = b.noc.read(g_in[b.core.id, t], stages=stages)
      x_d = b.unpack.dst(xl)
      if spill_passes >= 1:
        sq = b.pack(x_d * x_d, dtype=b.f32)
        inv = b.rsqrt(b.sfpu.row_sum(b.unpack.dst(sq)) * 0.0625 + 1e-5).bcast(b.rows)
      else:
        inv = b.rsqrt(b.sfpu.row_sum(x_d * x_d) * 0.0625 + 1e-5).bcast(b.rows)
      y = x_d * inv * (b.unpack.dst(w_l1) + 1.0)
      if inner_steps >= 2:
        y = y * b.silu(b.unpack.dst(gl))
      out[b.core.id, t] = b.pack(y, dtype=d)
    return out

  return short_norm


def _serial_recur_params(r):
  k = _make_serial_recur(
    r["cores"], r["mode"], r["trips"], r["inner_steps"], r["faces"], r["face_rows"], r["dt"], r["stages"], r["spill_passes"]
  )
  d = _DT[r["dt"]]
  fr, f = r["face_rows"], r["faces"]
  if r["mode"] == "state_rmw":
    return k, [b.Buffer((r["cores"], r["trips"], f), d, face=fr), b.Buffer((r["cores"], f), d, face=fr)], {}
  if r["mode"] == "nested_state":
    return k, [
      b.Buffer((r["cores"], r["trips"], r["inner_steps"], f), d, face=fr),
      b.Buffer((r["cores"], f), d, face=fr),
      b.Buffer((r["cores"], f), d, face=fr),
    ], {}
  return k, [
    b.Buffer((r["cores"], r["trips"], f), d, face=fr),
    b.Buffer((1, f), d, face=fr),
    b.Buffer((r["cores"], r["trips"], f), d, face=fr),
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
  dt_kv = _DT[kv_dt]

  if mode == "dec_online":
    # Generic online-softmax decode with runtime pos (short 8..512), good (hoist_q, stages>=2) vs bad (no hoist, stages=1)
    @b.kernel(cores=cores)
    def dec_online(Q, K_cache, V_cache, pos: b.i32[1:513]):
      max_blk = K_cache.tiles[0]
      out = b.dram.alloc((cores, hd_tiles), b.f32, face=1)
      n_blk = (pos + 15) // 16
      q_l1 = b.noc.read(Q[b.core.id]) if hoist_q else None

      def step(blk, m_prev, l_prev, o_acc):
        ql = q_l1 if hoist_q else b.noc.read(Q[b.core.id])
        kb = b.noc.read(K_cache[blk], stages=stages)
        vb = b.noc.read(V_cache[blk], stages=stages)
        scores = b.fold(
          hd_tiles,
          b.dst.zeros((1,), face=1),
          lambda d, s: b.fpu.mvmul(s, b.unpack.b(ql[d]), b.unpack.a(kb[d]), fidelity=1),
        )
        m_cur = b.sfpu.row_max(scores)
        m_new = b.where(m_cur > m_prev, m_cur, m_prev)
        alpha = b.exp(m_prev - m_new)
        p = b.exp(scores - m_new.bcast(b.rows))
        l_new = l_prev * alpha + b.sfpu.row_sum(p)
        p_l1 = b.pack(p, dtype=b.bf16)
        o_scaled = o_acc * alpha.bcast(b.rows)
        o_new = b.fold(
          hd_tiles,
          o_scaled,
          lambda d, oa: b.fpu.mvmul(oa, b.unpack.b(p_l1), b.unpack.a(vb[d]), fidelity=1),
        )
        return m_new, l_new, o_new

      init_m = b.dst.zeros((1,), face=1) - 100.0
      init_l = b.dst.zeros((1,), face=1) + 1e-6
      init_o = b.dst.zeros((hd_tiles,), face=1)
      _, l_fin, o_fin = b.fold(n_blk, (init_m, init_l, init_o), step)
      res = o_fin * b.recip(l_fin).bcast(b.rows)
      if gated:
        res = res * b.sigmoid(b.unpack.dst(q_l1 if hoist_q else b.noc.read(Q[b.core.id])))
      out[b.core.id] = b.pack(res, dtype=b.f32)
      return out

    return dec_online

  if mode == "prefill_attn":
    # Full-tile (face=16) QK^T + online softmax + PV loop (like FlashAttention prefill!)
    @b.kernel(cores=cores)
    def prefill_attn(Q, K, V):
      kv_blks = K.tiles[0]
      out = b.dram.alloc((cores, hd_tiles), b.bf16)
      q_l1 = b.noc.read(Q[b.core.id]) if hoist_q else None

      def step(blk, m_prev, l_prev, o_acc):
        ql = q_l1 if hoist_q else b.noc.read(Q[b.core.id])
        kb = b.noc.read(K[blk], stages=stages)
        vb = b.noc.read(V[blk], stages=stages)
        s = b.fold(
          hd_tiles,
          b.dst.zeros((1,)),
          lambda d, acc: b.fpu.mvmul(acc, b.unpack.b(ql[d]), b.unpack.a(kb[d], T=True), fidelity=1),
        )
        m_cur = b.sfpu.row_max(s)
        m_new = b.where(m_cur > m_prev, m_cur, m_prev)
        alpha = b.exp(m_prev - m_new)
        p = b.exp(s - m_new.bcast(b.rows))
        l_new = l_prev * alpha + b.sfpu.row_sum(p)
        p_l1 = b.pack(p, dtype=b.bf16)
        o_new = b.fold(
          hd_tiles,
          o_acc * alpha.bcast(b.rows),
          lambda d, oa: b.fpu.mvmul(oa, b.unpack.b(p_l1), b.unpack.a(vb[d]), fidelity=1),
        )
        return m_new, l_new, o_new

      init_m = b.dst.zeros((1,)) - 100.0
      init_l = b.dst.zeros((1,)) + 1e-6
      init_o = b.dst.zeros((hd_tiles,))
      _, l_fin, o_fin = b.fold(kv_blks, (init_m, init_l, init_o), step)
      out[b.core.id] = b.pack(o_fin * b.recip(l_fin).bcast(b.rows), dtype=b.bf16)
      return out

    return prefill_attn

  # mode == "chunk_lse": 2D chunked log-sum-exp partial stats (like CE loss / vocab softmax reductions)
  @b.kernel(cores=cores)
  def chunk_lse(X):
    _, n_chunks, _ = X.tiles
    out_m = b.dram.alloc((cores, 1), b.f32)
    out_l = b.dram.alloc((cores, 1), b.f32)

    def step(j, m_prev, l_prev):
      xl = b.noc.read(X[b.core.id, j], stages=stages)
      x_d = b.unpack.dst(xl)
      m_cur = b.sfpu.row_max(x_d)
      m_new = b.where(m_cur > m_prev, m_cur, m_prev)
      alpha = b.exp(m_prev - m_new)
      l_new = l_prev * alpha + b.sfpu.row_sum(b.exp(x_d - m_new.bcast(b.rows)))
      return m_new, l_new

    m_fin, l_fin = b.fold(n_chunks, (b.dst.zeros((1,)) - 100.0, b.dst.zeros((1,)) + 1e-6), step)
    out_m[b.core.id] = b.pack(m_fin, dtype=b.f32)
    out_l[b.core.id] = b.pack(l_fin, dtype=b.f32)
    return out_m, out_l

  return chunk_lse


def _chunked_softmax_params(r):
  k = _make_chunked_softmax(r["cores"], r["mode"], r["hd_tiles"], r["kv_dt"], r["stages"], r["hoist_q"], r["gated"])
  dt_kv = _DT[r["kv_dt"]]
  if r["mode"] == "dec_online":
    pos = r["params"]["pos"]
    return k, [
      b.Buffer((r["cores"], r["hd_tiles"]), b.bf16, face=1),
      b.Buffer((r["kv_blks"], r["hd_tiles"]), dt_kv),
      b.Buffer((r["kv_blks"], r["hd_tiles"]), dt_kv),
      pos,
    ], {}
  if r["mode"] == "prefill_attn":
    return k, [
      b.Buffer((r["cores"], r["hd_tiles"]), b.bf16),
      b.Buffer((r["kv_blks"], r["hd_tiles"]), dt_kv),
      b.Buffer((r["kv_blks"], r["hd_tiles"]), dt_kv),
    ], {}
  return k, [b.Buffer((r["cores"], r["kv_blks"], r["hd_tiles"]), dt_kv)], {}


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
  dt_w, dt_o = _DT[w_dt], _DT[out_dt]

  if mode == "dual":
    @b.kernel(cores=cores)
    def gemv_d(x: b.Row[b.bf16, "k_blk", 4], W: b.Tile[dt_w, "nb", 2, "K", 4]):
      nb, _, K, _ = W.tiles
      out = b.dram.alloc((nb, 4), dt_o, face=1)
      x_l1 = b.noc.read(x, multicast=b.all_cores() if (x_policy == "mcast" and cores > 1) else None) if x_policy != "reread" else None
      for j in b.shard(nb):
        xj = x_l1 if x_policy != "reread" else b.noc.read(x)
        def slab_step(s, g, u):
          k0 = s * slab
          wg = b.noc.read(W[j, 0, k0 : k0 + slab], stages=stages)
          wu = b.noc.read(W[j, 1, k0 : k0 + slab], stages=stages)
          def inner(k, ga, ua):
            kk = k0 + k
            xb = b.unpack.b(xj[kk // 4, kk % 4])
            return (
              b.fpu.mvmul(ga, xb, b.unpack.a(wg[k]), fidelity=fidelity),
              b.fpu.mvmul(ua, xb, b.unpack.a(wu[k]), fidelity=fidelity),
            )
          return b.fold(slab, (g, u), inner)
        g, u = b.fold(K // slab, (b.dst.zeros((4,), face=1), b.dst.zeros((4,), face=1)), slab_step)
        out[j] = b.pack(b.silu(g) * u, dtype=dt_o)
      return out
    return gemv_d

  if mode == "res":
    @b.kernel(cores=cores)
    def gemv_r(x: b.Row[b.bf16, "k_blk", 4], W: b.Tile[dt_w, "nb", "K", 4], res: b.Row[b.f32, "nb", 4]):
      nb, K, _ = W.tiles
      out = b.dram.update(res)
      x_l1 = b.noc.read(x, multicast=b.all_cores() if (x_policy == "mcast" and cores > 1) else None) if x_policy != "reread" else None
      for j in b.shard(nb):
        xj = x_l1 if x_policy != "reread" else b.noc.read(x)
        def slab_step(s, acc):
          k0 = s * slab
          ws = b.noc.read(W[j, k0 : k0 + slab], stages=stages)
          return b.fold(slab, acc, lambda k, a: b.fpu.mvmul(a, b.unpack.b(xj[(k0 + k) // 4, (k0 + k) % 4]), b.unpack.a(ws[k]), fidelity=fidelity))
        acc = b.fold(K // slab, b.dst.zeros((4,), face=1), slab_step)
        out[j] = b.pack(acc + b.unpack.dst(b.noc.read(res[j])))
      return out
    return gemv_r

  @b.kernel(cores=cores)
  def gemv_b(x: b.Row[b.bf16, "k_blk", 4], W: b.Tile[dt_w, "nb", "K", 4]):
    nb, K, _ = W.tiles
    out = b.dram.alloc((nb, 4), dt_o, face=1)
    x_l1 = b.noc.read(x, multicast=b.all_cores() if (x_policy == "mcast" and cores > 1) else None) if x_policy != "reread" else None
    for j in b.shard(nb):
      xj = x_l1 if x_policy != "reread" else b.noc.read(x)
      def slab_step(s, acc):
        k0 = s * slab
        ws = b.noc.read(W[j, k0 : k0 + slab], stages=stages)
        return b.fold(slab, acc, lambda k, a: b.fpu.mvmul(a, b.unpack.b(xj[(k0 + k) // 4, (k0 + k) % 4]), b.unpack.a(ws[k]), fidelity=fidelity))
      out[j] = b.pack(b.fold(K // slab, b.dst.zeros((4,), face=1), slab_step), dtype=dt_o)
    return out
  return gemv_b


def _gemv_sched_params(r):
  k = _make_gemv_sched(r["cores"], r["w_dt"], r["out_dt"], r["slab"], r["fidelity"], r["stages"], r["mode"], r["x_policy"])
  x = b.Buffer((r["K"] // 4, 4), b.bf16, face=1)
  if r["mode"] == "dual":
    return k, [x, b.Buffer((r["nb"], 2, r["K"], 4), _DT[r["w_dt"]])], {}
  if r["mode"] == "res":
    return k, [x, b.Buffer((r["nb"], r["K"], 4), _DT[r["w_dt"]]), b.Buffer((r["nb"], 4), b.f32, face=1)], {}
  return k, [x, b.Buffer((r["nb"], r["K"], 4), _DT[r["w_dt"]])], {}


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
  dt_b, dt_o = _DT[in_b], _DT[out_dt]

  @b.kernel(cores=cores)
  def gemm_2d(A, B):
    mb, _, kt = A.tiles
    nb = B.tiles[0]
    out = b.dram.alloc((mb, 4, nb, 4), dt_o)
    m_blks, n_blks = mb // rm, nb // rn
    noc_r, noc_c = (1, 0) if route == "mcast_10" else (0, 1)

    if folded == 0:
      gc, gr = (13, 10) if cores == 130 else (cores // 10, 10)
      m_waves, n_waves = (m_blks + gr - 1) // gr, (n_blks + gc - 1) // gc
      row = None if route == "direct" else b.rect(0, b.core.y, gc, 1, root=b.coord(b.core.y % gc, b.core.y), noc=noc_r)
      col = None if route == "direct" else b.rect(b.core.x, 0, 1, gr, root=b.coord(b.core.x, (b.core.x + 1) % gr), noc=noc_c)
      exact = (m_blks % gr == 0) and (n_blks % gc == 0)

      def coords(wi, wj):
        mr = (wi * gr + b.core.y) * rm
        nr = (wj * gc + b.core.x) * rn
        if exact:
          return mr, nr, 1
        return b.where(mr < mb, mr, 0), b.where(nr < nb, nr, 0), (mr < mb) & (nr < nb)
    else:
      m_waves, n_waves = (m_blks + 15) // 16, (n_blks + 7) // 8
      in_l = b.core.x < 8
      in_r = (b.core.x >= 8) & (b.core.y < 8)
      in_g = in_l | in_r
      if route == "direct":
        row = col = None
      else:
        row = b.rect(
          b.where(in_l, 0, b.core.x), b.where(in_l, b.core.y, b.where(in_r, 0, b.core.y)),
          b.where(in_l, 8, 1), b.where(in_l, 1, b.where(in_r, 8, 1)),
          root=b.coord(b.where(in_l, b.core.y % 8, b.core.x), b.where(in_l, b.core.y, b.where(in_r, b.core.x - 8, b.core.y))),
          noc=noc_r,
        )
        col = b.rect(
          b.where(in_l, b.core.x, b.where(in_r, 8, b.core.x)), b.where(in_l, 0, b.core.y),
          b.where(in_l, 1, b.where(in_r, 6, 1)), b.where(in_l, 10, 1),
          root=b.coord(b.where(in_l, b.core.x, b.where(in_r, 8 + (b.core.y + 1) % 6, b.core.x)),
                       b.where(in_l, (b.core.x + 1) % 10, b.core.y)),
          noc=noc_c,
        )

      def coords(wi, wj):
        mr = (16 * wi + b.where(in_l, b.core.y, 10 + b.core.x - 8)) * rm
        nr = (8 * wj + b.where(in_l, b.core.x, b.core.y)) * rn
        return b.where(in_g & (mr < mb), mr, 0), b.where(in_g & (nr < nb), nr, 0), in_g & (mr < mb) & (nr < nb)

    init_l1 = b.L1[b.Tile[dt_o, rm, rn, 4, 4]]
    k_slabs = kt // slab
    for wi in b.loop(m_waves):
      for wj in b.loop(n_waves):
        mr, nr, valid = coords(wi, wj)

        def run_slab(s, prev):
          s0 = s * slab
          right = b.noc.read(B[nr : nr + rn, s0 : s0 + slab], multicast=col, stages=b_st)
          for r in b.loop(rm):
            left = b.noc.read(A[mr + r, :, s0 : s0 + slab], multicast=row, stages=a_st)
            for j in b.loop(rn):
              acc = b.fold(
                slab,
                b.dst.zeros((4, 4)),
                lambda k, a: b.fpu.mvmul(a, b.unpack.b(left[:, k]), b.unpack.a(right[j, k]), fidelity=phases),
              )
              yield b.pack(acc, dtype=dt_o, add=prev[r, j])

        acc_buf = b.fold(k_slabs, init_l1, run_slab)
        with b.on(valid):
          for r in b.loop(rm):
            for j in b.loop(rn):
              for ri in b.loop(4):
                out[mr + r, ri, nr + j] = acc_buf[r, j, ri]
    return out

  return gemm_2d


def _gemm_2d_params(r):
  k = _make_gemm_2d(
    r["cores"], r["in_b"], r["out_dt"], r["rm"], r["rn"], r["slab"],
    r["folded"], r["phases"], r["a_st"], r["b_st"], r["route"],
  )
  return k, [b.Buffer((r["mb"], 4, r["kt"]), b.bf16), b.Buffer((r["nb"], r["kt"], 4), _DT[r["in_b"]])], {}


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
    def bank_k(X):
      out = b.dram.alloc((cores, faces), d)
      stride = 1 if mode == "good_s1" else (8 if mode == "bad_s8" else 0)
      base = b.core.id * stride
      acc = b.fold(
        trips,
        b.dst.zeros((faces,)),
        lambda t, a: a + b.unpack.dst(b.noc.read(X[base + t], stages=2 if mode == "good_s1" else 1)),
      )
      out[b.core.id] = b.pack(acc, dtype=d)
      return out
    return bank_k

  if kind == "l1_spills":
    # Good: keep in Dst (0 spills, stages=2) vs Bad: pack->unpack spill 1x or 3x inside loop + stages=1!
    n_sp = 0 if mode == "good_0sp" else (1 if mode == "bad_1sp" else 3)
    st = 2 if mode == "good_0sp" else 1
    @b.kernel(cores=cores)
    def spill_k(X):
      out = b.dram.alloc((cores, faces), d)
      def step(t, a):
        v = b.unpack.dst(b.noc.read(X[b.core.id, t], stages=st))
        cur = a + b.silu(v)
        for _ in range(n_sp):
          p = b.pack(cur, dtype=d)
          cur = b.unpack.dst(p) * 0.5 + 0.125
        return cur
      out[b.core.id] = b.pack(b.fold(trips, b.dst.zeros((faces,)), step), dtype=d)
      return out
    return spill_k

  if kind == "imbalance":
    # Good: all cores work vs Bad: only 1 core or 4 cores active doing all trips while rest idle!
    act_c = cores if mode == "good_all" else (1 if mode == "bad_1core" else 4)
    per_c = max(1, (trips * cores) // act_c)
    @b.kernel(cores=cores)
    def imb_k(X):
      out = b.dram.alloc((cores, faces), d)
      with b.on(b.core.id < act_c):
        acc = b.fold(
          per_c,
          b.dst.zeros((faces,)),
          lambda t, a: a + b.unpack.dst(b.noc.read(X[t % trips], stages=2)),
        )
        out[b.core.id] = b.pack(acc, dtype=d)
      return out
    return imb_k

  if kind == "send_stages":
    # Directly covers L1 noc.send stages=1 (bad/stalled) vs stages=2,4 + noc0/noc1!
    st = int(mode.split("_")[1][2:])
    noc_id = int(mode.split("_")[2][3:])
    @b.kernel(cores=cores)
    def send_k(X):
      out = b.dram.alloc((cores, faces), d)
      # Pair adjacent cores within same column (core.y ^ 1) so peer is always valid for even-row grids!
      peer = b.coord(b.core.x, b.core.y ^ 1)
      def step(t, acc):
        xl = b.noc.read(X[b.core.id, t], stages=st)
        rx = b.noc.send(xl, peer=peer, noc=noc_id, stages=st)
        return acc + b.unpack.dst(rx)
      out[b.core.id] = b.pack(b.fold(trips, b.dst.zeros((faces,)), step), dtype=d)
      return out
    return send_k

  # kind == "bcast_bad": good mcast vs un-multicast direct broadcast vs stages=1 direct
  @b.kernel(cores=cores)
  def bcast_k(X):
    out = b.dram.alloc((cores, faces), d)
    grp = b.all_cores(noc=0) if mode == "good_mcast" else None
    st = 2 if mode != "bad_dir_st1" else 1
    acc = b.fold(
      trips,
      b.dst.zeros((faces,)),
      lambda t, a: a + b.unpack.dst(b.noc.read(X[t], multicast=grp, stages=st)),
    )
    out[b.core.id] = b.pack(acc, dtype=d)
    return out
  return bcast_k


def _bad_pattern_params(r):
  k = _make_bad_pattern(r["cores"], r["kind"], r["trips"], r["faces"], r["dt"], r["mode"])
  d = _DT[r["dt"]]
  if r["kind"] == "bank_clash":
    return k, [b.Buffer((r["cores"] * 8 + r["trips"] + 16, r["faces"]), d)], {}
  if r["kind"] in ("l1_spills", "send_stages"):
    return k, [b.Buffer((r["cores"], r["trips"], r["faces"]), d)], {}
  return k, [b.Buffer((r["trips"], r["faces"]), d)], {}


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
  def eth_k(X):
    out = b.dram.alloc((cores, faces), d, face=face_rows)
    v0 = b.unpack.dst(b.noc.read(X[b.core.id]))

    def step(_, acc):
      cur = b.pack(acc, dtype=d)
      peer = b.noc.exchange(cur)
      v = acc + b.unpack.dst(peer)
      return b.silu(v) * 0.5 if fused_op else v

    res = b.fold(rounds, v0, step)
    out[b.core.id] = b.pack(res, dtype=d)
    return out

  return eth_k


def _eth_edge_params(r):
  k = _make_eth_edge(r["cores"], r["dt"], r["face_rows"], r["faces"], r["rounds"], r["fused_op"])
  return k, [b.Buffer((r["cores"], r["faces"]), _DT[r["dt"]], face=r["face_rows"])], {}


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
