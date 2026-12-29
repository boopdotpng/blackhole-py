import argparse
import json
from functools import cache
from random import Random

import numpy as np

import tinybh as b
from tinybh import dtypes
from tinybh.runtime.abi import WALL_CLOCK_HZ

_DT = {"f32": dtypes.f32, "bf16": dtypes.bf16, "bfp8": dtypes.bfp8, "bfp4": dtypes.bfp4, "f16": dtypes.f16, "fp8": dtypes.fp8e4m3}


# =============================================================================
# Suite U1: GEMV (BF16/FP32 vectors and BFP4/BFP8/BF16/FP32 weights, single/dual, K-split, res)
# =============================================================================


@cache
def _make_gemv_bench(cores, w_dt, out_dt, slab, fidelity, stages, mode, hoist_mcast):
  dt_o = _DT[out_dt]

  if mode == "dual":
    @b.kernel(cores=cores)
    def gemv_dual(graph, x, W):
      nb, _, K, _ = W.tiles
      out = graph.dram((nb, 4, 1, 16), dt_o)
      grp = graph.core.all if (hoist_mcast and cores > 1) else None
      x_l1 = (x.mcast(to=grp) if grp else x.read())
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
    return gemv_dual

  if mode == "res":
    @b.kernel(cores=cores)
    def gemv_res(graph, x, W, res):
      nb, K, _ = W.tiles
      out = res
      grp = graph.core.all if (hoist_mcast and cores > 1) else None
      x_l1 = (x.mcast(to=grp) if grp else x.read())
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
    return gemv_res

  if mode == "ksplit":
    # K-split GEMV across `cores` (gather into (0, 0)), like ba_proj!
    @b.kernel(cores=cores)
    def gemv_ksplit(graph, x, W):
      K = W.tiles[0]
      k_per = K // cores
      b_per = k_per // 4
      out = graph.dram((1, 4, 1, 16), dt_o)
      c = graph.core.id
      x_l1 = x[c * b_per : c * b_per + b_per].read()
      k0_c = c * k_per
      acc = b.zeros((4, 1, 16))
      for s, state in graph.loop(k_per // slab, carry=dict(acc=acc)):
        acc = state.acc
        k0 = s * slab
        ws = W[k0_c + k0 : k0_c + k0 + slab].read(depth=stages)
        for k, inner in graph.loop(slab, carry=dict(acc=acc)):
          inner.next(acc=inner.acc + x_l1[(k0 + k) // 4, (k0 + k) % 4].matmul(ws[k], fidelity=fidelity))
        state.next(acc=inner.acc)
      acc = state.acc
      g = acc.pack().gather(root=(0, 0), at=c, count=cores)
      with graph.when(c == 0):
        tot = b.zeros((4, 1, 16))
        for i, state in graph.loop(cores, carry=dict(tot=tot)): state.next(tot=state.tot + g[i])
        tot = state.tot
        out[0] = tot.pack(dtype=dt_o)
      return out
    return gemv_ksplit

  @b.kernel(cores=cores)
  def gemv_basic(graph, x, W):
    nb, K, _ = W.tiles
    out = graph.dram((nb, 4, 1, 16), dt_o)
    grp = graph.core.all if (hoist_mcast and cores > 1) else None
    x_l1 = (x.mcast(to=grp) if grp else x.read())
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
  return gemv_basic


def _gemv_params(r):
  k = _make_gemv_bench(r["cores"], r["w_dt"], r["out_dt"], r["slab"], r["fidelity"], r["stages"], r["mode"], r["hoist_mcast"])
  x = b.Buffer((r["K"] // 4, 4, 1, 16), dtypes.bf16)
  if r["mode"] == "dual":
    W = b.Buffer((r["nb"], 2, r["K"], 4, 16, 16), _DT[r["w_dt"]])
    return k, [x, W], {}
  if r["mode"] == "res":
    W = b.Buffer((r["nb"], r["K"], 4, 16, 16), _DT[r["w_dt"]])
    res = b.Buffer((r["nb"], 4, 1, 16), dtypes.f32)
    return k, [x, W, res], {}
  if r["mode"] == "ksplit":
    W = b.Buffer((r["K"], 4, 16, 16), _DT[r["w_dt"]])
    return k, [x, W], {}
  W = b.Buffer((r["nb"], r["K"], 4, 16, 16), _DT[r["w_dt"]])
  return k, [x, W], {}


def gemv_groups(seed=601, count=100):
  rng = Random(seed)
  seen = set()
  attempts = 0
  while len(seen) < count and attempts < count * 15:
    attempts += 1
    mode = rng.choice(["basic", "basic", "dual", "res", "ksplit"])
    w_dt = rng.choice(["bfp4", "bfp4", "bfp8", "bfp8", "bf16"])
    out_dt = "f32" if mode == "res" else rng.choice(["f32", "bf16"])
    fidelity = 1 if w_dt == "bfp4" else rng.choice([1, 2, 3])
    if mode == "ksplit":
      cores = rng.choice([4, 8, 10, 16])
      K = cores * rng.choice([16, 32, 48])
      nb = 1
    else:
      cores = rng.choice([16, 40, 80, 112, 128, 136, 140])
      K = rng.choice([64, 128, 192, 256, 320, 384, 512])
      nb = rng.choice([cores, cores * 2, min(256, int(cores * 1.5))])
    key = (mode, w_dt, out_dt, fidelity, cores, K, nb)
    if key in seen:
      continue
    cands = []
    slabs = [8, 16] if mode == "ksplit" else [8, 16, 32]
    for sl in slabs:
      if (K // cores if mode == "ksplit" else K) % sl != 0:
        continue
      for st in (1, 2, 3):
        for hm in ((True, False) if mode != "ksplit" else (False,)):
          cands.append((sl, st, hm))
    rng.shuffle(cands)
    valid = []
    for sl, st, hm in cands[:5]:
      row = dict(
        suite="gemv", seed=seed, group=len(seen) + 1, mode=mode, w_dt=w_dt, out_dt=out_dt,
        fidelity=fidelity, cores=cores, K=K, nb=nb, slab=sl, stages=st, hoist_mcast=hm,
        variant=f"{mode}_s{sl}_m{int(hm)}",
      )
      try:
        k, args, kw = _gemv_params(row)
        k.lower(*args, **kw, to="emit")
        valid.append(row)
      except Exception:
        continue
    if len(valid) >= 2:
      seen.add(key)
      yield valid


# =============================================================================
# Suite U2: Write-Only DRAM & In-Place dram.update RMW (including Row face=1)
# =============================================================================


@cache
def _make_write_update(cores, mode, dt, face_rows, faces, stages):
  d = _DT[dt]
  if mode == "zero":
    @b.kernel(cores=cores)
    def wu_zero(graph, buf):
      out = buf
      z = graph.l1((faces, face_rows, 16), d)
      z[...] = b.zeros((faces, face_rows, 16))
      for i in graph.shard(buf.tiles[0]):
        out[i] = z
      return out
    return wu_zero

  if mode == "fill":
    @b.kernel(cores=cores)
    def wu_fill(graph, buf):
      out = graph.dram((*buf.tiles, face_rows, 16), d)
      z = graph.l1((faces, face_rows, 16), d)
      z[...] = b.full((faces, face_rows, 16), 0.5)
      for i in graph.shard(buf.tiles[0]):
        out[i] = z
      return out
    return wu_fill

  # In-place dram.update multi-tap RMW (conv/state-update style)
  @b.kernel(cores=cores)
  def wu_rmw(graph, buf, w):
    out = buf
    w_l1 = (w.mcast() if cores > 1 else w.read())
    for i in graph.shard(buf.tiles[0]):
      cur = buf[i].read(depth=stages)
      out[i] = (cur * w_l1 + 0.125).pack(dtype=d)
    return out
  return wu_rmw


def _wu_params(r):
  k = _make_write_update(r["cores"], r["mode"], r["dt"], r["face_rows"], r["faces"], r["stages"])
  buf = b.Buffer((r["nt"], r["faces"], r["face_rows"], 16), _DT[r["dt"]])
  if r["mode"] == "rmw":
    w = b.Buffer((r["faces"], r["face_rows"], 16), dtypes.f32)
    return k, [buf, w], {}
  return k, [buf], {}


def write_update_groups(seed=611, count=60):
  rng = Random(seed)
  seen = set()
  attempts = 0
  while len(seen) < count and attempts < count * 10:
    attempts += 1
    mode = rng.choice(["zero", "fill", "rmw", "rmw"])
    cores = rng.choice([1, 16, 48, 80, 140, 140])
    dt = rng.choice(["f32", "bf16"])
    face_rows = rng.choice([1, 16, 16])
    faces = rng.choice([1, 2, 4])
    nt = rng.choice([128, 512, 1024, 2048, 4096, 8192, 16384])
    key = (mode, cores, dt, face_rows, faces, nt)
    if key in seen:
      continue
    sts = [1, 2, 3, 4] if mode == "rmw" else [1]
    valid = []
    for st in sts:
      row = dict(
        suite="write_update", seed=seed, group=len(seen) + 1, mode=mode, cores=cores,
        dt=dt, face_rows=face_rows, faces=faces, nt=nt, stages=st, variant=f"{mode}_f{face_rows}",
      )
      try:
        k, args, kw = _wu_params(row)
        k.lower(*args, **kw, to="emit")
        valid.append(row)
      except Exception:
        continue
    if valid:
      seen.add(key)
      yield valid


# =============================================================================
# Suite U3: Runtime Params (i32[0:N]), scalar() L1-Indirect MoE/Embed, FP8/BFP4
# =============================================================================


@cache
def _make_runtime_bench(cores, kind, w_dt, stages, n_exp):
  if kind == "dyn_attend":
    @b.kernel(cores=cores)
    def dyn_attend(graph, q, kc, vc):
      pos = graph.param("pos", 0, 2048)
      max_blk = kc.tiles[0]
      out = graph.dram((cores, 4, 1, 16), dtypes.bf16)
      qb = q[graph.core.id].read()
      n_blk = (pos // 16 + 1).clamp(1, max_blk)
      m, l, o = b.full((1, 16), -1e30), b.zeros((1, 16)), b.zeros((4, 1, 16))
      for blk, state in graph.loop(n_blk, carry=dict(m=m, l=l, o=o)):
        m, l, o = state.m, state.l, state.o
        kb = kc[blk].read(depth=stages)
        dot = b.zeros((1, 16))
        for d, inner in graph.loop(4, carry=dict(dot=dot)): inner.next(dot=inner.dot + qb[d].matmul(kb[d].T, fidelity=2))
        dot = inner.dot
        peak = m.maximum(dot.max(over=b.cols))
        alpha, prob = (m - peak).exp(), (dot - peak).exp()
        m = peak
        l = l * alpha + prob.sum(over=b.cols)
        pb = prob.pack(dtype=dtypes.bf16)
        vb = vc[blk].read(depth=stages)
        o = o * alpha
        o = o + pb.matmul(vb, fidelity=2)
        state.next(m=m, l=l, o=o)
      m, l, o = state.m, state.l, state.o
      out[graph.core.id] = (o / l).pack(dtype=dtypes.bf16)
      return out
    return dyn_attend

  if kind == "scalar_moe":
    # Runtime scalar() expert lookup + BFP4/BFP8/BF16 GEMV (Inkling MoE style!)
    @b.kernel(cores=cores)
    def scalar_moe(graph, x, W, ids):
      K = W.tiles[1]
      out = graph.dram((cores, 4, 1, 16), dtypes.f32)
      x_l1 = (x.mcast() if cores > 1 else x.read())
      id_l1 = (ids[0].mcast() if cores > 1 else ids[0].read())
      acc = b.zeros((4, 1, 16))
      for ei in range(n_exp):
        exp_id = id_l1.scalar(ei)
        for k, state in graph.loop(K, carry=dict(acc=acc)):
          acc = state.acc
          w = W[exp_id, k].read(depth=stages)
          acc = acc + x_l1[k // 4, k % 4].matmul(w, fidelity=1 if w_dt == "bfp4" else 2)
          state.next(acc=acc)
        acc = state.acc
      out[graph.core.id] = acc.pack()
      return out
    return scalar_moe

  if kind == "fp8_stream":
    @b.kernel(cores=cores)
    def fp8_stream(graph, x):
      nt, f = x.tiles
      out = graph.dram((nt, f, 16, 16), dtypes.fp8e4m3)
      for i in graph.shard(nt):
        v = x[i].read(depth=stages)
        out[i] = (v.silu() + 0.125).pack(dtype=dtypes.fp8e4m3)
      return out
    return fp8_stream

  # param_branch: runtime scalar branch + sparse dram.update (embed_token / kv_cache_append style)
  @b.kernel(cores=cores)
  def param_branch(graph, table, h):
    tok = graph.param("tok", 0, 256)
    out = h
    c = graph.core.id
    t = tok.clamp(0, 255)
    with graph.when(tok < 128):
      out[c] = (table[t, c].read(depth=stages) + h[c].read()).pack()
    with graph.when(tok >= 128):
      out[c] = table[t, c].read(depth=stages).pack()
    return out
  return param_branch


def _rt_params(r):
  k = _make_runtime_bench(r["cores"], r["kind"], r["w_dt"], r["stages"], r["n_exp"])
  if r["kind"] == "dyn_attend":
    pos = r["params"]["pos"]
    args = [
      b.Buffer((r["cores"], 4, 1, 16), dtypes.bf16),
      b.Buffer((r["max_blk"], 4, 16, 16), dtypes.bf16),
      b.Buffer((r["max_blk"], 4, 16, 16), dtypes.bf16),
    ]
    return k, args, dict(pos=pos)
  if r["kind"] == "scalar_moe":
    args = [
      b.Buffer((r["K"] // 4, 4, 1, 16), dtypes.bf16),
      b.Buffer((16, r["K"], 4, 16, 16), _DT[r["w_dt"]]),
      b.Buffer((1, 1, 16), dtypes.i32),
    ]
    return k, args, {}
  if r["kind"] == "fp8_stream":
    return k, [b.Buffer((r["nt"], r["faces"], 16, 16), dtypes.fp8e4m3)], {}
  tok = r["params"]["tok"]
  return k, [b.Buffer((256, r["cores"], 4, 1, 16), dtypes.bf16), b.Buffer((r["cores"], 4, 1, 16), dtypes.f32)], dict(tok=tok)


def runtime_groups(seed=621, count=90):
  rng = Random(seed)
  seen = set()
  attempts = 0
  while len(seen) < count and attempts < count * 15:
    attempts += 1
    kind = rng.choice(["dyn_attend", "dyn_attend", "scalar_moe", "scalar_moe", "fp8_stream", "param_branch"])
    cores = rng.choice([16, 32, 64, 96, 140]) if kind != "param_branch" else rng.choice([16, 40, 80, 128])
    w_dt = rng.choice(["bfp4", "bfp8", "bf16"]) if kind == "scalar_moe" else "bf16"
    n_exp = rng.choice([2, 4, 6, 8]) if kind == "scalar_moe" else 1
    K = rng.choice([16, 32, 48, 64]) if kind == "scalar_moe" else 64
    max_blk = rng.choice([32, 64, 128])
    pos = rng.choice([16, 48, 96, 192, 384, 768, 1200]) if kind == "dyn_attend" else 0
    tok = rng.choice([32, 180]) if kind == "param_branch" else 0
    nt = rng.choice([256, 1024, 4096, 8192])
    faces = rng.choice([1, 2, 4])
    key = (kind, cores, w_dt, n_exp, K, max_blk, pos, tok, nt, faces)
    if key in seen:
      continue
    pdict = {"pos": pos} if kind == "dyn_attend" else ({"tok": tok} if kind == "param_branch" else {})
    valid = []
    for st in (1, 2, 3):
      row = dict(
        suite="runtime_dyn", seed=seed, group=len(seen) + 1, kind=kind, cores=cores,
        w_dt=w_dt, n_exp=n_exp, K=K, max_blk=max_blk, nt=nt, faces=faces,
        stages=st, params=pdict, variant=f"{kind}_{w_dt}",
      )
      try:
        k, args, kw = _rt_params(row)
        k.lower(*args, **kw, to="emit")
        valid.append(row)
      except Exception:
        continue
    if valid:
      seen.add(key)
      yield valid


# =============================================================================
# Suite U4: 2-Card 2x400G Ethernet exchange (pure + fused GEMV/stream AllReduce)
# =============================================================================


@cache
def _make_eth_bench(cores, kind, dt, w_dt, face_rows, faces, rounds, stages, slab, fidelity):
  d = _DT[dt]
  if kind == "pure":
    @b.kernel(cores=cores)
    def eth_pure(graph, x):
      out = graph.dram((*x.tiles, face_rows, 16), d)
      loc = x[graph.core.id].read(depth=stages)
      acc = loc
      for _ in range(rounds):
        peer = loc.exchange()
        acc = acc + peer
      out[graph.core.id] = acc.pack(dtype=d)
      return out
    return eth_pure

  if kind == "stream":
    @b.kernel(cores=cores)
    def eth_stream(graph, x):
      _, trips, _ = x.tiles
      out = graph.dram((*x.tiles, face_rows, 16), d)
      for i in graph.loop(trips):
        loc = x[graph.core.id, i].read(depth=stages)
        peer = loc.exchange()
        out[graph.core.id, i] = (loc + peer).silu().pack(dtype=d)
      return out
    return eth_stream

  # Fused TP=2 GEMV + Ethernet AllReduce + dram.update(res)
  @b.kernel(cores=cores)
  def eth_gemv_ar(graph, x, W, res):
    K = W.tiles[1]
    out = res
    c = graph.core.id
    x_l1 = (x.mcast() if cores > 1 else x.read())
    acc = b.zeros((4, 1, 16))
    for s, state in graph.loop(K // slab, carry=dict(acc=acc)):
      acc = state.acc
      k0 = s * slab
      ws = W[c, k0 : k0 + slab].read(depth=stages)
      for k, inner in graph.loop(slab, carry=dict(acc=acc)):
        inner.next(acc=inner.acc + x_l1[(k0 + k) // 4, (k0 + k) % 4].matmul(ws[k], fidelity=fidelity))
      acc = inner.acc
      state.next(acc=acc)
    acc = state.acc
    local = acc.pack()
    peer = local.exchange()
    out[c] = (local + peer + res[c].read()).pack()
    return out
  return eth_gemv_ar


def _eth_params(r):
  k = _make_eth_bench(
    r["cores"], r["kind"], r["dt"], r["w_dt"], r["face_rows"], r["faces"],
    r["rounds"], r["stages"], r["slab"], r["fidelity"],
  )
  if r["kind"] == "pure":
    return k, [b.Buffer((r["cores"], r["faces"], r["face_rows"], 16), _DT[r["dt"]])], {}
  if r["kind"] == "stream":
    return k, [b.Buffer((r["cores"], r["trips"], r["faces"], r["face_rows"], 16), _DT[r["dt"]])], {}
  return k, [
    b.Buffer((r["K"] // 4, 4, 1, 16), dtypes.bf16),
    b.Buffer((r["cores"], r["K"], 4, 16, 16), _DT[r["w_dt"]]),
    b.Buffer((r["cores"], 4, 1, 16), dtypes.f32),
  ], {}


def ethernet_groups(seed=631, count=80):
  rng = Random(seed)
  seen = set()
  attempts = 0
  while len(seen) < count and attempts < count * 15:
    attempts += 1
    kind = rng.choice(["pure", "pure", "stream", "gemv_ar", "gemv_ar"])
    cores = rng.choice([1, 8, 16, 32, 48, 80, 128, 140])
    dt = rng.choice(["f32", "bf16"])
    w_dt = rng.choice(["bfp4", "bfp8", "bf16"])
    face_rows = rng.choice([1, 16]) if kind != "gemv_ar" else 1
    faces = rng.choice([1, 2, 4, 8]) if kind != "gemv_ar" else 4
    rounds = rng.choice([1, 2, 4]) if kind == "pure" else 1
    trips = rng.choice([2, 4, 8, 16]) if kind == "stream" else 1
    K = rng.choice([64, 128, 256, 384]) if kind == "gemv_ar" else 64
    fidelity = 1 if w_dt == "bfp4" else rng.choice([1, 2])
    key = (kind, cores, dt, w_dt, face_rows, faces, rounds, trips, K, fidelity)
    if key in seen:
      continue
    cands = [(sl, st) for sl in ([8, 16] if kind == "gemv_ar" else [16]) for st in (1, 2)]
    rng.shuffle(cands)
    valid = []
    for sl, st in cands[:3]:
      row = dict(
        suite="ethernet", seed=seed, group=len(seen) + 1, kind=kind, cores=cores, dt=dt,
        w_dt=w_dt, face_rows=face_rows, faces=faces, rounds=rounds, trips=trips,
        K=K, fidelity=fidelity, slab=sl, stages=st, multi_card=True, variant=f"{kind}_{w_dt}_s{sl}",
      )
      try:
        k, args, kw = _eth_params(row)
        k.lower(*args, **kw, to="emit")
        valid.append(row)
      except Exception:
        continue
    if valid:
      seen.add(key)
      yield valid


# =============================================================================
# Suite U5: STRICTLY HELD-OUT Real Qwen 3.8 + Inkling + Ethernet Kernels
# =============================================================================


def _weird_unseen_params(r):
  from infserver.models import inkling as ink, qwen3_8_27b as q
  op = r["op"]
  if op == "qwen_centered_rmsnorm":
    return q.make_centered_rmsnorm(80, 20), [b.Buffer((80, 4, 1, 16), dtypes.f32), b.Buffer((80, 4, 1, 16), dtypes.f32)], {}
  if op == "qwen_gemv_bfp8":
    return q.make_gemv(112, slab=16, fidelity=2), [b.Buffer((80, 4, 1, 16), dtypes.bf16), b.Buffer((112, 320, 4, 16, 16), dtypes.bfp8)], {}
  if op == "qwen_gemv_bfp4":
    return q.make_gemv(128, slab=16, fidelity=1), [b.Buffer((80, 4, 1, 16), dtypes.bf16), b.Buffer((128, 320, 4, 16, 16), dtypes.bfp4)], {}
  if op == "qwen_gemv_res_tp1":
    return q.make_gemv_res(80, slab=16, fidelity=2, tp=1), [
      b.Buffer((96, 4, 1, 16), dtypes.bf16), b.Buffer((80, 384, 4, 16, 16), dtypes.bfp8), b.Buffer((80, 4, 1, 16), dtypes.f32)], {}
  if op == "qwen_gemv_res_tp2_eth":
    return q.make_gemv_res(80, slab=16, fidelity=2, tp=2), [
      b.Buffer((96, 4, 1, 16), dtypes.bf16), b.Buffer((80, 384, 4, 16, 16), dtypes.bfp8), b.Buffer((80, 4, 1, 16), dtypes.f32)], {}
  if op == "qwen_ba_proj":
    return q.make_ba_proj(320, k_splits=10, slab=16), [b.Buffer((80, 4, 1, 16), dtypes.bf16), b.Buffer((2, 320, 4, 16, 16), dtypes.bf16)], {}
  if op == "qwen_swiglu_gu_bfp4":
    return q.make_swiglu_gu(136, slab=16), [b.Buffer((80, 4, 1, 16), dtypes.bf16), b.Buffer((136, 2, 320, 4, 16, 16), dtypes.bfp4)], {}
  if op == "qwen_qk_partial_rope":
    return q.make_qk_centered_partial_rope(24, 4, 16, 2), [
      b.Buffer((56 * 4, 4, 1, 16), dtypes.f32), b.Buffer((16, 1, 16), dtypes.f32), b.Buffer((16, 1, 16), dtypes.f32),
      b.Buffer((256, 2, 1, 16), dtypes.f32), b.Buffer((256, 2, 1, 16), dtypes.f32),
    ], dict(pos=r["params"]["pos"])
  if op == "qwen_kv_cache_append":
    return q.make_kv_cache_append(24, 4, 16), [
      b.Buffer((64, 4, 4, 4, 16, 16), dtypes.bf16), b.Buffer((64, 4, 4, 4, 16, 16), dtypes.bf16),
      b.Buffer((28, 4, 4, 1, 16), dtypes.bf16), b.Buffer((56 * 4, 4, 1, 16), dtypes.f32),
    ], dict(pos=r["params"]["pos"])
  if op == "qwen_gqa_attend":
    return q.make_gqa_gated_attend(24, 4, 16, dynamic_blocks=True), [
      b.Buffer((28, 4, 4, 1, 16), dtypes.bf16), b.Buffer((56 * 4, 4, 1, 16), dtypes.f32),
      b.Buffer((64, 4, 4, 4, 16, 16), dtypes.bf16), b.Buffer((64, 4, 4, 4, 16, 16), dtypes.bf16),
    ], dict(pos=r["params"]["pos"])
  if op == "qwen_gdn_conv4":
    return q.make_gdn_conv4_decode(80), [
      b.Buffer((256, 4, 1, 16), dtypes.f32), b.Buffer((3, 160, 4, 1, 16), dtypes.f32), b.Buffer((160, 4, 4, 1, 16), dtypes.f32),
    ], {}
  if op == "qwen_gdn_state_dec":
    return q.make_gdn_state_decode(16, 48, 8, 8), [
      b.Buffer((48, 8, 8, 16, 16), dtypes.f32), b.Buffer((160, 4, 1, 16), dtypes.f32), b.Buffer((2, 4, 1, 16), dtypes.f32),
      b.Buffer((4, 1, 16), dtypes.f32), b.Buffer((4, 1, 16), dtypes.f32),
    ], {}
  if op == "qwen_gdn_gated_rms":
    return q.make_gdn_gated_rms(48, 8, 160), [
      b.Buffer((48, 8, 1, 16), dtypes.f32), b.Buffer((256, 4, 1, 16), dtypes.f32), b.Buffer((8, 1, 16), dtypes.f32),
    ], {}
  if op == "qwen_zero_tiles":
    return q.zero_tiles, [b.Buffer((16384, 16, 16), dtypes.f32)], {}
  if op == "inkling_kv_attend":
    return ink.kv_attend_kernel(24, 4).specialize(global_attn=False), [
      b.Buffer((72, 2, 4, 1, 16), dtypes.f32), b.Buffer((24, 2, 4, 1, 16), dtypes.f32),
      b.Buffer((24, 1, 16), dtypes.f32), b.Buffer((16, 64, 16, 16), dtypes.bf16),
      b.Buffer((1024, 1, 16), dtypes.f32), b.Buffer((8, 64, 2, 8, 16, 16), dtypes.bf16),
      b.Buffer((24, 2, 4, 1, 16), dtypes.bf16),
    ], dict(pos=r["params"]["pos"])
  raise ValueError(f"unknown weird_unseen op {op}")


def weird_unseen_groups():
  items = [
    ("qwen_centered_rmsnorm", {}, False),
    ("qwen_gemv_bfp8", {}, False),
    ("qwen_gemv_bfp4", {}, False),
    ("qwen_gemv_res_tp1", {}, False),
    ("qwen_gemv_res_tp2_eth", {}, True),
    ("qwen_ba_proj", {}, False),
    ("qwen_swiglu_gu_bfp4", {}, False),
    ("qwen_qk_partial_rope", {"pos": 64}, False),
    ("qwen_kv_cache_append", {"pos": 64}, False),
    ("qwen_gqa_attend", {"pos": 64}, False),
    ("qwen_gqa_attend", {"pos": 512}, False),
    ("qwen_gdn_conv4", {}, False),
    ("qwen_gdn_state_dec", {}, False),
    ("qwen_gdn_gated_rms", {}, False),
    ("qwen_zero_tiles", {}, False),
    ("inkling_kv_attend", {"pos": 256}, False),
    ("inkling_kv_attend", {"pos": 512}, False),
  ]
  for gid, (op, pdict, mc) in enumerate(items, 1):
    yield [dict(suite="weird_unseen", holdout="weird_unseen", seed=699, group=gid, op=op, params=pdict, multi_card=mc)]


# =============================================================================
# Unified Dispatch & Single/Two-Card Hardware Collector
# =============================================================================


def params(r):
  s = r["suite"]
  if s == "gemv":
    return _gemv_params(r)
  if s == "write_update":
    return _wu_params(r)
  if s == "runtime_dyn":
    return _rt_params(r)
  if s == "ethernet":
    return _eth_params(r)
  if s == "weird_unseen":
    return _weird_unseen_params(r)
  raise ValueError(f"unknown universal suite {s}")


def lower(r):
  k, args, kw = params(r)
  return k.lower(*args, **kw, to="place")


def all_groups(suites: list[str], gemv_n=100, wu_n=60, rt_n=90, eth_n=80):
  if "gemv" in suites:
    yield from gemv_groups(count=gemv_n)
  if "write_update" in suites:
    yield from write_update_groups(count=wu_n)
  if "runtime_dyn" in suites:
    yield from runtime_groups(count=rt_n)
  if "ethernet" in suites:
    yield from ethernet_groups(count=eth_n)
  if "weird_unseen" in suites:
    yield from weird_unseen_groups()


def collect(out, groups_list):
  single = [g for g in groups_list if not g[0].get("multi_card")]
  multi = [g for g in groups_list if g[0].get("multi_card")]

  cluster = b.runtime.get_cluster()
  c0, c1 = cluster.cards[:2]
  a0 = [c0.alloc_dram((512 if i == 1 else 128) << 20) for i in range(7)]
  a1 = [c1.alloc_dram((512 if i == 1 else 128) << 20) for i in range(7)]
  chunk_f = np.full(1 << 20, 0.25, dtype=np.float32)
  # Fill int arena with small valid expert indices 0..15
  chunk_i = (np.arange(1 << 20, dtype=np.int32) % 16).astype(np.int32)
  for ar, card in ((a0, c0), (a1, c1)):
    for idx, x in enumerate(ar):
      for off in range(0, 16 << 20, 4 << 20):
        card.copy_host(True, x.addr + off, chunk_f if idx < 6 else chunk_i)

  arena_addrs = {x.addr for x in (*a0, *a1)}
  total = 0

  def run_one(r, is_multi):
    k, args, kw = params(r)
    cg = b.Queue(cluster) if is_multi else b.Queue()
    outs_all = []
    target_arenas = (a0, a1) if is_multi else (a1,)
    for ar in target_arenas:
      bound = []
      for i, a in enumerate(args):
        if isinstance(a, b.Buffer):
          src = ar[6] if a.dtype in (dtypes.i32, dtypes.u32) else ar[i % 6]
          assert a.nbytes <= src.nbytes, (r, a.nbytes)
          bound.append(a.replace(mem=src.view(0, a.nbytes)))
        else:
          bound.append(a)
      y = k.enqueue(cg, *bound, **kw, timed=True)
      outs_all.extend(y if isinstance(y, tuple) else (y,))
    batch = cg.compile()
    ts = []
    for j in range(10):
      batch.run(wait=True)
      if j >= 3:
        ts.append(round(batch.timings_us()[0][1] * WALL_CLOCK_HZ))
    for o in outs_all:
      if o.mem is not None and o.mem.addr not in arena_addrs:
        o.free()
    print(json.dumps(dict(**r, cycles=ts)), file=out, flush=True)

  try:
    for gi, g in enumerate(single):
      for r in g:
        run_one(r, False)
        total += 1
      if (gi + 1) % 50 == 0:
        print(f"  [single {gi + 1}/{len(single)}, runs {total}]", flush=True)
    for gi, g in enumerate(multi):
      for r in g:
        run_one(r, True)
        total += 1
      if (gi + 1) % 20 == 0:
        print(f"  [eth 2-card {gi + 1}/{len(multi)}, runs {total}]", flush=True)
  finally:
    for x in (*a0, *a1):
      x.free()
  print(f"DONE universal: collected {total} runs", flush=True)


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("output")
  ap.add_argument("--suites", nargs="+", default=["gemv", "write_update", "runtime_dyn", "ethernet", "weird_unseen"])
  ap.add_argument("--gemv", type=int, default=100)
  ap.add_argument("--wu", type=int, default=60)
  ap.add_argument("--rt", type=int, default=90)
  ap.add_argument("--eth", type=int, default=80)
  ap.add_argument("--offline", action="store_true")
  args = ap.parse_args()
  gs = list(all_groups(args.suites, gemv_n=args.gemv, wu_n=args.wu, rt_n=args.rt, eth_n=args.eth))
  print(f"generated {len(gs)} groups, {sum(len(g) for g in gs)} kernels across {args.suites}", flush=True)
  if args.offline:
    from tinybh.sim.graph import encode
    for g in gs:
      for r in g:
        encode(lower(r), params=r.get("params") or None)
    print("OFFLINE UNIVERSAL LOWER + ENCODE OK!", flush=True)
  else:
    from tinybh.helpers import VIZ
    assert not VIZ
    with open(args.output, "x") as f:
      collect(f, gs)
