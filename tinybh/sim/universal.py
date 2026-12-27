import argparse
import json
from functools import cache
from random import Random

import numpy as np

import tinybh as b
from ..runtime.abi import WALL_CLOCK_HZ

_DT = {"f32": b.f32, "bf16": b.bf16, "bfp8": b.bfp8, "bfp4": b.bfp4, "f16": b.f16, "fp8": b.fp8e4m3}


# =============================================================================
# Suite U1: GEMV (Row[bf16/f32] x Tile[bfp4/bfp8/bf16/f32], single/dual, K-split, res)
# =============================================================================


@cache
def _make_gemv_bench(cores, w_dt, out_dt, slab, fidelity, stages, mode, hoist_mcast):
  dt_w, dt_o = _DT[w_dt], _DT[out_dt]

  if mode == "dual":
    @b.kernel(cores=cores)
    def gemv_dual(x: b.Row[b.bf16, "k_blk", 4], W: b.Tile[dt_w, "nb", 2, "K", 4]):
      nb, _, K, _ = W.tiles
      out = b.dram.alloc((nb, 4), dt_o, face=1)
      grp = b.all_cores() if (hoist_mcast and cores > 1) else None
      x_l1 = b.noc.read(x, multicast=grp)
      for j in b.shard(nb):
        def slab_step(s, g, u):
          k0 = s * slab
          wg = b.noc.read(W[j, 0, k0 : k0 + slab], stages=stages)
          wu = b.noc.read(W[j, 1, k0 : k0 + slab], stages=stages)
          def inner(k, ga, ua):
            kk = k0 + k
            xb = b.unpack.b(x_l1[kk // 4, kk % 4])
            return (
              b.fpu.mvmul(ga, xb, b.unpack.a(wg[k]), fidelity=fidelity),
              b.fpu.mvmul(ua, xb, b.unpack.a(wu[k]), fidelity=fidelity),
            )
          return b.fold(slab, (g, u), inner)
        g, u = b.fold(K // slab, (b.dst.zeros((4,), face=1), b.dst.zeros((4,), face=1)), slab_step)
        out[j] = b.pack(b.silu(g) * u, dtype=dt_o)
      return out
    return gemv_dual

  if mode == "res":
    @b.kernel(cores=cores)
    def gemv_res(x: b.Row[b.bf16, "k_blk", 4], W: b.Tile[dt_w, "nb", "K", 4], res: b.Row[b.f32, "nb", 4]):
      nb, K, _ = W.tiles
      out = b.dram.update(res)
      grp = b.all_cores() if (hoist_mcast and cores > 1) else None
      x_l1 = b.noc.read(x, multicast=grp)
      for j in b.shard(nb):
        def slab_step(s, acc):
          k0 = s * slab
          ws = b.noc.read(W[j, k0 : k0 + slab], stages=stages)
          return b.fold(
            slab, acc,
            lambda k, a: b.fpu.mvmul(a, b.unpack.b(x_l1[(k0 + k) // 4, (k0 + k) % 4]), b.unpack.a(ws[k]), fidelity=fidelity),
          )
        acc = b.fold(K // slab, b.dst.zeros((4,), face=1), slab_step)
        out[j] = b.pack(acc + b.unpack.dst(b.noc.read(res[j])))
      return out
    return gemv_res

  if mode == "ksplit":
    # K-split GEMV across `cores` (gather into (0, 0)), like ba_proj!
    @b.kernel(cores=cores)
    def gemv_ksplit(x: b.Row[b.bf16, "k_blk", 4], W: b.Tile[dt_w, "K", 4]):
      K = W.tiles[0]
      k_per = K // cores
      b_per = k_per // 4
      out = b.dram.alloc((1, 4), dt_o, face=1)
      c = b.core.id
      x_l1 = b.noc.read(x[c * b_per : c * b_per + b_per])
      k0_c = c * k_per
      def slab_step(s, acc):
        k0 = s * slab
        ws = b.noc.read(W[k0_c + k0 : k0_c + k0 + slab], stages=stages)
        return b.fold(slab, acc, lambda k, a: b.fpu.mvmul(a, b.unpack.b(x_l1[(k0 + k) // 4, (k0 + k) % 4]), b.unpack.a(ws[k]), fidelity=fidelity))
      part = b.pack(b.fold(k_per // slab, b.dst.zeros((4,), face=1), slab_step))
      g = b.noc.gather(part, root=(0, 0), at=c, count=cores)
      with b.on(c == 0):
        tot = b.fold(cores, b.dst.zeros((4,), face=1), lambda i, a: a + b.unpack.dst(g[i]))
        out[0] = b.pack(tot, dtype=dt_o)
      return out
    return gemv_ksplit

  @b.kernel(cores=cores)
  def gemv_basic(x: b.Row[b.bf16, "k_blk", 4], W: b.Tile[dt_w, "nb", "K", 4]):
    nb, K, _ = W.tiles
    out = b.dram.alloc((nb, 4), dt_o, face=1)
    grp = b.all_cores() if (hoist_mcast and cores > 1) else None
    x_l1 = b.noc.read(x, multicast=grp)
    for j in b.shard(nb):
      def slab_step(s, acc):
        k0 = s * slab
        ws = b.noc.read(W[j, k0 : k0 + slab], stages=stages)
        return b.fold(
          slab, acc,
          lambda k, a: b.fpu.mvmul(a, b.unpack.b(x_l1[(k0 + k) // 4, (k0 + k) % 4]), b.unpack.a(ws[k]), fidelity=fidelity),
        )
      out[j] = b.pack(b.fold(K // slab, b.dst.zeros((4,), face=1), slab_step), dtype=dt_o)
    return out
  return gemv_basic


def _gemv_params(r):
  k = _make_gemv_bench(r["cores"], r["w_dt"], r["out_dt"], r["slab"], r["fidelity"], r["stages"], r["mode"], r["hoist_mcast"])
  x = b.Buffer((r["K"] // 4, 4), b.bf16, face=1)
  if r["mode"] == "dual":
    W = b.Buffer((r["nb"], 2, r["K"], 4), _DT[r["w_dt"]])
    return k, [x, W], {}
  if r["mode"] == "res":
    W = b.Buffer((r["nb"], r["K"], 4), _DT[r["w_dt"]])
    res = b.Buffer((r["nb"], 4), b.f32, face=1)
    return k, [x, W, res], {}
  if r["mode"] == "ksplit":
    W = b.Buffer((r["K"], 4), _DT[r["w_dt"]])
    return k, [x, W], {}
  W = b.Buffer((r["nb"], r["K"], 4), _DT[r["w_dt"]])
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
      cores = rng.choice([16, 40, 80, 112, 128, 136, 138])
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
    def wu_zero(buf: b.Buffer):
      out = b.dram.update(buf)
      z = b.pack(b.dst.zeros((faces,), face=face_rows), dtype=d)
      for i in b.shard(buf.tiles[0]):
        out[i] = z
      return out
    return wu_zero

  if mode == "fill":
    @b.kernel(cores=cores)
    def wu_fill(buf):
      out = b.dram.alloc(buf.tiles, d, face=face_rows)
      z = b.pack(b.dst.zeros((faces,), face=face_rows) + 0.5, dtype=d)
      for i in b.shard(buf.tiles[0]):
        out[i] = z
      return out
    return wu_fill

  # In-place dram.update multi-tap RMW (conv/state-update style)
  @b.kernel(cores=cores)
  def wu_rmw(buf, w):
    out = b.dram.update(buf)
    w_l1 = b.noc.read(w, multicast=b.all_cores() if cores > 1 else None)
    for i in b.shard(buf.tiles[0]):
      cur = b.unpack.dst(b.noc.read(buf[i], stages=stages))
      out[i] = b.pack(cur * b.unpack.dst(w_l1) + 0.125, dtype=d)
    return out
  return wu_rmw


def _wu_params(r):
  k = _make_write_update(r["cores"], r["mode"], r["dt"], r["face_rows"], r["faces"], r["stages"])
  buf = b.Buffer((r["nt"], r["faces"]), _DT[r["dt"]], face=r["face_rows"])
  if r["mode"] == "rmw":
    w = b.Buffer((r["faces"],), b.f32, face=r["face_rows"])
    return k, [buf, w], {}
  return k, [buf], {}


def write_update_groups(seed=611, count=60):
  rng = Random(seed)
  seen = set()
  attempts = 0
  while len(seen) < count and attempts < count * 10:
    attempts += 1
    mode = rng.choice(["zero", "fill", "rmw", "rmw"])
    cores = rng.choice([1, 16, 48, 80, 138, 138])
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
  dt_w = _DT[w_dt]
  if kind == "dyn_attend":
    @b.kernel(cores=cores)
    def dyn_attend(q: b.Row[b.bf16, cores, 4], kc: b.Tile[b.bf16, "max_blk", 4], vc: b.Tile[b.bf16, "max_blk", 4], pos: b.i32[0:2048]):
      max_blk = kc.tiles[0]
      out = b.dram.alloc((cores, 4), b.bf16, face=1)
      qb = b.noc.read(q[b.core.id])
      n_blk = (pos // 16 + 1).clamp(1, max_blk)
      def step(blk, m, l, o):
        kb = b.noc.read(kc[blk], stages=stages)
        dot = b.fold(4, b.dst.zeros((), face=1), lambda d, a: b.fpu.mvmul(a, b.unpack.b(qb[d]), b.unpack.a(kb[d], T=True), fidelity=2))
        peak = b.sfpu.maximum(m, b.sfpu.max(dot, over=b.cols))
        alpha, prob = b.exp(m - peak), b.exp(dot - peak)
        l_next = l * alpha + b.sfpu.sum(prob, over=b.cols)
        pb = b.unpack.b(b.pack(prob, dtype=b.bf16))
        vb = b.noc.read(vc[blk], stages=stages)
        o_next = b.fpu.mvmul(o * alpha, pb, b.unpack.a(vb), fidelity=2)
        return peak, l_next, o_next
      _, l, o = b.fold(n_blk, (b.dst.zeros((), face=1) + (-1e30), b.dst.zeros((), face=1), b.dst.zeros((4,), face=1)), step)
      out[b.core.id] = b.pack(o / l, dtype=b.bf16)
      return out
    return dyn_attend

  if kind == "scalar_moe":
    # Runtime scalar() expert lookup + BFP4/BFP8/BF16 GEMV (Inkling MoE style!)
    @b.kernel(cores=cores)
    def scalar_moe(x: b.Row[b.bf16, "k_blk", 4], W: b.Tile[dt_w, 16, "K", 4], ids: b.Row[b.i32, 1]):
      K = W.tiles[1]
      out = b.dram.alloc((cores, 4), b.f32, face=1)
      x_l1 = b.noc.read(x, multicast=b.all_cores() if cores > 1 else None)
      id_l1 = b.noc.read(ids[0], multicast=b.all_cores() if cores > 1 else None)
      acc = b.dst.zeros((4,), face=1)
      for ei in range(n_exp):
        exp_id = b.scalar(id_l1, ei, clamp=(0, 15))
        def k_step(k, a):
          w = b.noc.read(W[exp_id, k], stages=stages)
          return b.fpu.mvmul(a, b.unpack.b(x_l1[k // 4, k % 4]), b.unpack.a(w), fidelity=1 if w_dt == "bfp4" else 2)
        acc = b.fold(K, acc, k_step)
      out[b.core.id] = b.pack(acc)
      return out
    return scalar_moe

  if kind == "fp8_stream":
    @b.kernel(cores=cores)
    def fp8_stream(x: b.Tile[b.fp8e4m3, "nt", "f"]):
      nt, f = x.tiles
      out = b.dram.alloc((nt, f), b.fp8e4m3)
      for i in b.shard(nt):
        v = b.unpack.dst(b.noc.read(x[i], stages=stages))
        out[i] = b.pack(b.silu(v) + 0.125, dtype=b.fp8e4m3)
      return out
    return fp8_stream

  # param_branch: runtime scalar branch + sparse dram.update (embed_token / kv_cache_append style)
  @b.kernel(cores=cores)
  def param_branch(table: b.Row[b.bf16, 256, cores, 4], h: b.Row[b.f32, cores, 4], tok: b.i32[0:256]):
    out = b.dram.update(h)
    c = b.core.id
    t = tok.clamp(0, 255)
    with b.on(tok < 128):
      out[c] = b.pack(b.unpack.dst(b.noc.read(table[t, c], stages=stages)) + b.unpack.dst(b.noc.read(h[c])))
    with b.on(tok >= 128):
      out[c] = b.pack(b.unpack.dst(b.noc.read(table[t, c], stages=stages)))
    return out
  return param_branch


def _rt_params(r):
  k = _make_runtime_bench(r["cores"], r["kind"], r["w_dt"], r["stages"], r["n_exp"])
  if r["kind"] == "dyn_attend":
    pos = r["params"]["pos"]
    args = [
      b.Buffer((r["cores"], 4), b.bf16, face=1),
      b.Buffer((r["max_blk"], 4), b.bf16),
      b.Buffer((r["max_blk"], 4), b.bf16),
      pos,
    ]
    return k, args, {}
  if r["kind"] == "scalar_moe":
    args = [
      b.Buffer((r["K"] // 4, 4), b.bf16, face=1),
      b.Buffer((16, r["K"], 4), _DT[r["w_dt"]]),
      b.Buffer((1,), b.i32, face=1),
    ]
    return k, args, {}
  if r["kind"] == "fp8_stream":
    return k, [b.Buffer((r["nt"], r["faces"]), b.fp8e4m3)], {}
  tok = r["params"]["tok"]
  return k, [b.Buffer((256, r["cores"], 4), b.bf16, face=1), b.Buffer((r["cores"], 4), b.f32, face=1), tok], {}


def runtime_groups(seed=621, count=90):
  rng = Random(seed)
  seen = set()
  attempts = 0
  while len(seen) < count and attempts < count * 15:
    attempts += 1
    kind = rng.choice(["dyn_attend", "dyn_attend", "scalar_moe", "scalar_moe", "fp8_stream", "param_branch"])
    cores = rng.choice([16, 32, 64, 96, 138]) if kind != "param_branch" else rng.choice([16, 40, 80, 128])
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
# Suite U4: 2-Card 2x400G Ethernet noc.exchange (pure + fused GEMV/stream AllReduce)
# =============================================================================


@cache
def _make_eth_bench(cores, kind, dt, w_dt, face_rows, faces, rounds, stages, slab, fidelity):
  d = _DT[dt]
  if kind == "pure":
    @b.kernel(cores=cores)
    def eth_pure(x):
      out = b.dram.alloc(x.tiles, d, face=face_rows)
      loc = b.noc.read(x[b.core.id], stages=stages)
      acc = b.unpack.dst(loc)
      for _ in range(rounds):
        peer = b.noc.exchange(loc)
        acc = acc + b.unpack.dst(peer)
      out[b.core.id] = b.pack(acc, dtype=d)
      return out
    return eth_pure

  if kind == "stream":
    @b.kernel(cores=cores)
    def eth_stream(x):
      _, trips, _ = x.tiles
      out = b.dram.alloc(x.tiles, d, face=face_rows)
      for i in b.loop(trips):
        loc = b.noc.read(x[b.core.id, i], stages=stages)
        peer = b.noc.exchange(loc)
        out[b.core.id, i] = b.pack(b.silu(b.unpack.dst(loc) + b.unpack.dst(peer)), dtype=d)
      return out
    return eth_stream

  # Fused TP=2 GEMV + Ethernet AllReduce + dram.update(res)
  dt_w = _DT[w_dt]
  @b.kernel(cores=cores)
  def eth_gemv_ar(x: b.Row[b.bf16, "k_blk", 4], W: b.Tile[dt_w, cores, "K", 4], res: b.Row[b.f32, cores, 4]):
    K = W.tiles[1]
    out = b.dram.update(res)
    c = b.core.id
    x_l1 = b.noc.read(x, multicast=b.all_cores() if cores > 1 else None)
    def slab_step(s, acc):
      k0 = s * slab
      ws = b.noc.read(W[c, k0 : k0 + slab], stages=stages)
      return b.fold(
        slab, acc,
        lambda k, a: b.fpu.mvmul(a, b.unpack.b(x_l1[(k0 + k) // 4, (k0 + k) % 4]), b.unpack.a(ws[k]), fidelity=fidelity),
      )
    acc = b.fold(K // slab, b.dst.zeros((4,), face=1), slab_step)
    local = b.pack(acc)
    peer = b.noc.exchange(local)
    out[c] = b.pack(b.unpack.dst(local) + b.unpack.dst(peer) + b.unpack.dst(b.noc.read(res[c])))
    return out
  return eth_gemv_ar


def _eth_params(r):
  k = _make_eth_bench(
    r["cores"], r["kind"], r["dt"], r["w_dt"], r["face_rows"], r["faces"],
    r["rounds"], r["stages"], r["slab"], r["fidelity"],
  )
  if r["kind"] == "pure":
    return k, [b.Buffer((r["cores"], r["faces"]), _DT[r["dt"]], face=r["face_rows"])], {}
  if r["kind"] == "stream":
    return k, [b.Buffer((r["cores"], r["trips"], r["faces"]), _DT[r["dt"]], face=r["face_rows"])], {}
  return k, [
    b.Buffer((r["K"] // 4, 4), b.bf16, face=1),
    b.Buffer((r["cores"], r["K"], 4), _DT[r["w_dt"]]),
    b.Buffer((r["cores"], 4), b.f32, face=1),
  ], {}


def ethernet_groups(seed=631, count=80):
  rng = Random(seed)
  seen = set()
  attempts = 0
  while len(seen) < count and attempts < count * 15:
    attempts += 1
    kind = rng.choice(["pure", "pure", "stream", "gemv_ar", "gemv_ar"])
    cores = rng.choice([1, 8, 16, 32, 48, 80, 128, 138])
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
    return q.make_centered_rmsnorm(80, 20), [b.Buffer((80, 4), b.f32, face=1), b.Buffer((80, 4), b.f32, face=1)], {}
  if op == "qwen_gemv_bfp8":
    return q.make_gemv(112, slab=16, fidelity=2), [b.Buffer((80, 4), b.bf16, face=1), b.Buffer((112, 320, 4), b.bfp8)], {}
  if op == "qwen_gemv_bfp4":
    return q.make_gemv(128, slab=16, fidelity=1), [b.Buffer((80, 4), b.bf16, face=1), b.Buffer((128, 320, 4), b.bfp4)], {}
  if op == "qwen_gemv_res_tp1":
    return q.make_gemv_res(80, slab=16, fidelity=2, tp=1), [b.Buffer((96, 4), b.bf16, face=1), b.Buffer((80, 384, 4), b.bfp8), b.Buffer((80, 4), b.f32, face=1)], {}
  if op == "qwen_gemv_res_tp2_eth":
    return q.make_gemv_res(80, slab=16, fidelity=2, tp=2), [b.Buffer((96, 4), b.bf16, face=1), b.Buffer((80, 384, 4), b.bfp8), b.Buffer((80, 4), b.f32, face=1)], {}
  if op == "qwen_ba_proj":
    return q.make_ba_proj(320, k_splits=10, slab=16), [b.Buffer((80, 4), b.bf16, face=1), b.Buffer((2, 320, 4), b.bf16)], {}
  if op == "qwen_swiglu_gu_bfp4":
    return q.make_swiglu_gu(136, slab=16), [b.Buffer((80, 4), b.bf16, face=1), b.Buffer((136, 2, 320, 4), b.bfp4)], {}
  if op == "qwen_qk_partial_rope":
    return q.make_qk_centered_partial_rope(24, 4, 16, 2), [
      b.Buffer((56 * 4, 4), b.f32, face=1), b.Buffer((16,), b.f32, face=1), b.Buffer((16,), b.f32, face=1),
      b.Buffer((256, 2), b.f32, face=1), b.Buffer((256, 2), b.f32, face=1), r["params"]["pos"],
    ], {}
  if op == "qwen_kv_cache_append":
    return q.make_kv_cache_append(24, 4, 16), [
      b.Buffer((64, 4, 4, 4), b.bf16), b.Buffer((64, 4, 4, 4), b.bf16),
      b.Buffer((28, 4, 4), b.bf16, face=1), b.Buffer((56 * 4, 4), b.f32, face=1),
      b.Buffer((16,), b.f32), r["params"]["pos"],
    ], {}
  if op == "qwen_gqa_attend":
    return q.make_gqa_gated_attend(24, 4, 16, dynamic_blocks=True), [
      b.Buffer((28, 4, 4), b.bf16, face=1), b.Buffer((56 * 4, 4), b.f32, face=1),
      b.Buffer((64, 4, 4, 4), b.bf16), b.Buffer((64, 4, 4, 4), b.bf16),
      b.Buffer((17,), b.f32, face=1), r["params"]["pos"],
    ], {}
  if op == "qwen_gdn_conv4":
    return q.make_gdn_conv4_decode(80), [
      b.Buffer((256, 4), b.f32, face=1), b.Buffer((3, 160, 4), b.f32, face=1), b.Buffer((160, 4, 4), b.f32, face=1),
    ], {}
  if op == "qwen_gdn_state_dec":
    return q.make_gdn_state_decode(16, 48, 8, 8), [
      b.Buffer((48, 8, 8), b.f32), b.Buffer((160, 4), b.f32, face=1), b.Buffer((2, 4), b.f32, face=1),
      b.Buffer((4,), b.f32, face=1), b.Buffer((4,), b.f32, face=1), b.Buffer((16,), b.f32, face=1),
    ], {}
  if op == "qwen_gdn_gated_rms":
    return q.make_gdn_gated_rms(48, 8, 160), [
      b.Buffer((48, 8), b.f32, face=1), b.Buffer((256, 4), b.f32, face=1), b.Buffer((8,), b.f32, face=1),
    ], {}
  if op == "qwen_zero_tiles":
    return q.zero_tiles, [b.Buffer((16384,), b.f32)], {}
  if op == "inkling_kv_attend":
    return ink.kv_attend_kernel(24, 4), [
      b.Buffer((72, 2, 4), b.f32, face=1), b.Buffer((24, 2, 4), b.f32, face=1),
      b.Buffer((24,), b.f32, face=1), b.Buffer((16, 64), b.bf16),
      b.Buffer((1024,), b.f32, face=1), b.Buffer((8, 64, 2, 8), b.bf16),
      b.Buffer((24, 2, 4), b.bf16, face=1), r["params"]["pos"],
    ], dict(global_attn=False)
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

  cluster = b.get_cluster()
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
    cg = b.CommandGraph(cluster) if is_multi else b.CommandGraph()
    outs_all = []
    target_arenas = (a0, a1) if is_multi else (a1,)
    for ar in target_arenas:
      bound = []
      for i, a in enumerate(args):
        if isinstance(a, b.Buffer):
          src = ar[6] if a.dtype in (b.i32, b.u32) else ar[i % 6]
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
    from .graph import encode
    for g in gs:
      for r in g:
        encode(lower(r), params=r.get("params") or None)
    print("OFFLINE UNIVERSAL LOWER + ENCODE OK!", flush=True)
  else:
    assert not b.VIZ
    with open(args.output, "x") as f:
      collect(f, gs)
