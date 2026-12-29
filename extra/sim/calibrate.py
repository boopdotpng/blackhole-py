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
# Suite C1: Isolated 1-Op Calibration Anchors (FPU, SFPU, Unpack/Pack, DRAM)
# =============================================================================


@cache
def _make_calib_1op(cores, unit, op_name, dt, face_rows, faces, fidelity, trips):
  d = _DT[dt]

  if unit == "fpu":
    @b.kernel(cores=cores)
    def cal_fpu(graph, a_in, b_in):
      # L1-resident inputs: ZERO DRAM traffic inside the loop! Pure FPU + UNPACK!
      out = graph.dram((cores, faces, face_rows, 16), dtypes.f32)
      al = a_in[0].read()
      bl = b_in[0].read()
      acc = b.zeros((faces, face_rows, 16))
      for _, state in graph.loop(trips, carry=dict(acc=acc)): state.next(acc=state.acc + al.matmul(bl, fidelity=fidelity))
      acc = state.acc
      out[graph.core.id] = acc.pack()
      return out
    return cal_fpu

  if unit == "sfpu":
    @b.kernel(cores=cores)
    def cal_sfpu(graph, x_in):
      # L1-resident input: ZERO DRAM traffic inside the loop! Pure SFPU!
      out = graph.dram((cores, faces, face_rows, 16), dtypes.f32)
      xl = x_in[0].read()
      v = xl

      def step(v):
        if op_name == "silu":
          return v.silu()
        if op_name == "sigmoid":
          return v.sigmoid()
        if op_name == "exp":
          return (v * 0.125).exp()
        if op_name == "log":
          return (v * v + 1.0).log()
        if op_name == "rsqrt":
          return (v * v + 1.0).rsqrt()
        if op_name == "recip":
          return (v * v + 1.0).recip()
        if op_name == "where":
          return (v > 0.0).where(v * 0.5, -v)
        if op_name == "row_sum":
          return v.sum(over=b.cols) * 0.0625
        if op_name == "row_max":
          return v.max(over=b.cols)
        if op_name == "bcast":
          return v.bcast(row=0)
        if op_name == "add":
          return v + 0.125
        return v * v + 0.125

      for _, state in graph.loop(trips, carry=dict(v=v)): state.next(v=step(state.v))
      v = state.v
      out[graph.core.id] = v.pack()
      return out
    return cal_sfpu

  if unit == "upk":
    # Pure UNPACR + PACR roundtrip in L1 (ZERO DRAM inside the loop!)
    @b.kernel(cores=cores)
    def cal_upk(graph, x_in):
      out = graph.dram((cores, faces, face_rows, 16), d)
      xl = x_in[0].read()
      do_t = (op_name == "transpose") and (face_rows == 16)
      for _ in graph.loop(trips):
        v = xl.T if do_t else xl
        v.pack(dtype=d)
      out[graph.core.id] = xl
      return out
    return cal_upk

  # Pure DRAM bandwidth / alignment / bank-skew calibration (ZERO math!)
  @b.kernel(cores=cores)
  def cal_dram(graph, x_in):
    _, n, _ = x_in.tiles
    if op_name == "write_only":
      out_big = graph.dram((*x_in.tiles, face_rows, 16), d)
      z = graph.l1((faces, face_rows, 16), d)
      z[...] = b.zeros((faces, face_rows, 16))
      for i in graph.loop(n):
        out_big[graph.core.id, i] = z
      return out_big
    out = graph.dram((cores, faces, face_rows, 16), d)
    src_c = 0 if op_name in ("shared", "mcast") else graph.core.id
    for i in graph.loop(n):
      if op_name == "mcast" and cores > 1: x_in[src_c, i].mcast(depth=2, noc=0)
      else: x_in[src_c, i].read(depth=2)
    out[graph.core.id] = b.zeros((faces, face_rows, 16))
    return out
  return cal_dram


def _calib_1op_params(r):
  k = _make_calib_1op(r["cores"], r["unit"], r["op_name"], r["dt"], r["face_rows"], r["faces"], r["fidelity"], r["trips"])
  if r["unit"] == "fpu":
    a = b.Buffer((1, r["face_rows"], 16), dtypes.bf16)
    w = b.Buffer((1, r["faces"], 16, 16), _DT[r["dt"]])
    return k, [a, w], {}
  if r["unit"] in ("sfpu", "upk"):
    return k, [b.Buffer((1, r["faces"], r["face_rows"], 16), _DT[r["dt"]])], {}
  return k, [b.Buffer((r["cores"], r["trips"], r["faces"], r["face_rows"], 16), _DT[r["dt"]])], {}


def calib_1op_groups(seed=701):
  rng = Random(seed)
  gid = 0
  # 1. Pure FPU MVMUL anchors (bfp4, bfp8, bf16, f32 x fidelity 1..4 x face_rows 1/16 x faces 1/2/4)
  for dt in ("bfp4", "bfp8", "bf16", "f32"):
    for fid in ((1,) if dt == "bfp4" else (1, 2, 3, 4)):
      for fr in (1, 16):
        for faces in (1, 2, 4):
          for trips in (64, 256):
            cores = rng.choice([1, 140])
            row = dict(suite="calib_1op", seed=seed, group=gid + 1, unit="fpu", op_name="mvmul",
                       dt=dt, face_rows=fr, faces=faces, fidelity=fid, trips=trips, cores=cores, variant=f"{dt}_f{fid}")
            try:
              k, args, kw = _calib_1op_params(row)
              k.lower(*args, **kw, to="emit")
              gid += 1
              row["group"] = gid
              yield [row]
            except Exception:
              continue

  # 2. Pure SFPU anchors (all nonlinearities, predicates, reductions, broadcasts)
  for op_name in ("silu", "sigmoid", "exp", "log", "rsqrt", "recip", "where", "row_sum", "row_max", "bcast", "add", "sq"):
    for fr in ((16,) if op_name in ("row_sum", "row_max", "bcast") else (1, 16)):
      for faces in (1, 4):
        for trips in (64, 256):
          cores = rng.choice([1, 140])
          row = dict(suite="calib_1op", seed=seed, group=gid + 1, unit="sfpu", op_name=op_name,
                     dt="f32", face_rows=fr, faces=faces, fidelity=1, trips=trips, cores=cores, variant=op_name)
          try:
            k, args, kw = _calib_1op_params(row)
            k.lower(*args, **kw, to="emit")
            gid += 1
            row["group"] = gid
            yield [row]
          except Exception:
            continue

  # 3. Pure UNPACR/PACR roundtrip anchors
  for dt in ("bf16", "f32", "f16", "fp8"):
    for op_name in ("plain", "transpose"):
      for fr in ((16,) if op_name == "transpose" else (1, 16)):
        for faces in (1, 4):
          row = dict(suite="calib_1op", seed=seed, group=gid + 1, unit="upk", op_name=op_name,
                     dt=dt, face_rows=fr, faces=faces, fidelity=1, trips=128, cores=140, variant=f"{dt}_{op_name}")
          try:
            k, args, kw = _calib_1op_params(row)
            k.lower(*args, **kw, to="emit")
            gid += 1
            row["group"] = gid
            yield [row]
          except Exception:
            continue

  # 4. Pure DRAM anchors (bfp4/bfp8/bf16/f32 x disjoint/shared/mcast/write_only)
  for dt in ("bfp4", "bfp8", "bf16", "f32"):
    for op_name in ("disjoint", "shared", "mcast", "write_only"):
      if op_name == "write_only" and dt in ("bfp4", "bfp8"):
        continue
      for faces in (1, 2, 4, 8):
        for cores in (16, 80, 140):
          trips = 32 if faces >= 4 else 64
          row = dict(suite="calib_1op", seed=seed, group=gid + 1, unit="dram", op_name=op_name,
                     dt=dt, face_rows=16, faces=faces, fidelity=1, trips=trips, cores=cores, variant=f"{dt}_{op_name}")
          try:
            k, args, kw = _calib_1op_params(row)
            k.lower(*args, **kw, to="emit")
            gid += 1
            row["group"] = gid
            yield [row]
          except Exception:
            continue


# =============================================================================
# Suite C2: Multi-Head Dynamic-pos GQA Decode Attention (fixes single-head bug!)
# =============================================================================


@cache
def _make_dyn_gqa(h_q, h_kv, hd_t, stages, fidelity):
  gqa = h_q // h_kv
  n_chunks = hd_t // 4

  @b.kernel(cores=h_q * n_chunks)
  def dyn_gqa_k(graph, q, kc, vc):
    pos = graph.param("pos", 0, 2048)
    max_blk = kc.tiles[0]
    out = graph.dram((h_q * n_chunks, 4, 1, 16), dtypes.bf16)
    qh = graph.core.id // n_chunks
    dc = graph.core.id % n_chunks
    kv = qh // gqa
    qb = q[qh].read()
    n_blk = (pos // 16 + 1).clamp(1, max_blk)

    m, l, o = b.full((1, 16), -1e30), b.zeros((1, 16)), b.zeros((4, 1, 16))
    for blk, state in graph.loop(n_blk, carry=dict(m=m, l=l, o=o)):
      m, l, o = state.m, state.l, state.o
      kb = kc[blk, kv].read(depth=stages)
      dot = b.zeros((1, 16))
      for d, inner in graph.loop(hd_t, carry=dict(dot=dot)):
        inner.next(dot=inner.dot + qb[d // 4, d % 4].matmul(kb[d // 4, d % 4].T, fidelity=fidelity))
      dot = inner.dot
      s = dot * (hd_t * 16) ** -0.5
      peak = m.maximum(s.max(over=b.cols))
      alpha, prob = (m - peak).exp(), (s - peak).exp()
      m = peak
      l = l * alpha + prob.sum(over=b.cols)
      pb = prob.pack(dtype=dtypes.bf16)
      vb = vc[blk, kv, dc].read(depth=stages)
      o = o * alpha
      o = o + pb.matmul(vb, fidelity=fidelity)
      state.next(m=m, l=l, o=o)
    m, l, o = state.m, state.l, state.o
    out[graph.core.id] = (o / l).pack(dtype=dtypes.bf16)
    return out
  return dyn_gqa_k


def _dyn_gqa_params(r):
  h_q, h_kv, hd_t = r["h_q"], r["h_kv"], r["hd_t"]
  nc = hd_t // 4
  k = _make_dyn_gqa(h_q, h_kv, hd_t, r["stages"], r["fidelity"])
  args = [
    b.Buffer((h_q, nc, 4, 1, 16), dtypes.bf16),
    b.Buffer((r["max_blk"], h_kv, nc, 4, 16, 16), dtypes.bf16),
    b.Buffer((r["max_blk"], h_kv, nc, 4, 16, 16), dtypes.bf16),
  ]
  return k, args, dict(pos=r["params"]["pos"])


def dyn_gqa_groups(seed=711):
  rng = Random(seed)
  gid = 0
  configs = [
    (8, 2, 8), (8, 4, 8), (16, 4, 8), (16, 4, 16), (24, 4, 8),
    (24, 8, 8), (32, 8, 8), (16, 2, 16), (12, 4, 16), (32, 4, 8),
  ]
  for h_q, h_kv, hd_t in configs:
    for pos in (16, 64, 128, 256, 512, 1024):
      gid += 1
      rows = []
      for st in (1, 2, 3):
        fid = rng.choice([2, 3]) if st == 2 else 2
        row = dict(suite="dyn_gqa", seed=seed, group=gid, h_q=h_q, h_kv=h_kv, hd_t=hd_t,
                   max_blk=64, stages=st, fidelity=fid, params={"pos": pos}, variant=f"st{st}_f{fid}")
        try:
          k, args, kw = _dyn_gqa_params(row)
          k.lower(*args, **kw, to="emit")
          rows.append(row)
        except Exception:
          continue
      if rows:
        yield rows


# =============================================================================
# Suite C3: Stratified VIZ=2 PMC Sample of Existing Training Kernels
# =============================================================================


def pmc_sample_rows(data_files: list[str], max_per_fam: int = 35, seed: int = 721):
  from collections import defaultdict
  from .train import group_key, read_rows, split

  rng = Random(seed)
  rows = read_rows(data_files)
  by_fam = defaultdict(list)
  for r in rows:
    if split(r) != "train" or r.get("multi_card"):
      continue
    fam = group_key(r)[0]
    by_fam[fam].append(r)

  out = []
  gid = 0
  for fam, items in sorted(by_fam.items()):
    rng.shuffle(items)
    for r in items[:max_per_fam]:
      gid += 1
      rec = dict(suite="pmc_sample", group=gid, orig=r, params=r.get("params") or {})
      out.append([rec])
  return out


def params(r):
  s = r["suite"]
  if s == "calib_1op":
    return _calib_1op_params(r)
  if s == "dyn_gqa":
    return _dyn_gqa_params(r)
  if s == "pmc_sample":
    orig = r["orig"]
    if orig.get("suite") in ("gemv", "write_update", "runtime_dyn"):
      from . import universal
      return universal.params(orig)
    if "suite" in orig:
      from . import varied
      return varied.params(orig)
    if "tiles" in orig:
      from . import llama
      return llama.params(orig)
    if orig.get("op") == "random":
      from . import randomized
      x = b.Buffer((orig["cores"], orig["trips"], orig["faces"], 16, 16), dtypes.f32)
      return randomized.make(orig["cores"]).specialize(**randomized.params(orig)), [x], {}
    from . import collect
    c, n, f = orig["cores"], orig["trips"], orig["faces"]
    return collect.pipeline(c).specialize(depth=orig["depth"], op=orig["op"]), [b.Buffer((c, n, f, 16, 16), dtypes.f32)], {}
  raise ValueError(f"unknown calib suite {s}")


def lower(r):
  k, args, kw = params(r)
  return k.lower(*args, **kw, to="place")


def collect_with_pmc(out, groups_list):
  card = b.runtime.Card(1)
  arenas = [card.alloc_dram((512 if i == 1 else 128) << 20) for i in range(7)]
  chunk_f = np.full(1 << 20, 0.25, dtype=np.float32)
  chunk_i = (np.arange(1 << 20, dtype=np.int32) % 16).astype(np.int32)
  for idx, x in enumerate(arenas):
    for off in range(0, 16 << 20, 4 << 20):
      card.copy_host(True, x.addr + off, chunk_f if idx < 6 else chunk_i)
  arena_addrs = {x.addr for x in arenas}
  # Suppress atexit pickle dump from viz
  viz._HOOKED = True
  total = 0

  try:
    for gi, g in enumerate(groups_list):
      for r in g:
        k, args, kw = params(r)
        bound = []
        for i, a in enumerate(args):
          if isinstance(a, b.Buffer):
            src = arenas[6] if a.dtype in (dtypes.i32, dtypes.u32) else arenas[i % 6]
            assert a.nbytes <= src.nbytes, (r, a.nbytes)
            bound.append(a.replace(mem=src.view(0, a.nbytes)))
          else:
            bound.append(a)

        # 1. Clean unprofiled wall-clock cycles (exact match with inference target!)
        cg = b.Queue()
        y = k.enqueue(cg, *bound, **kw, timed=True)
        batch = cg.compile()
        ts = []
        for j in range(9):
          batch.run(wait=True)
          if j >= 2:
            ts.append(round(batch.timings_us()[0][1] * WALL_CLOCK_HZ))
        for o in (y if isinstance(y, tuple) else (y,)):
          if o.mem is not None and o.mem.addr not in arena_addrs:
            o.free()

        # 2. One VIZ=2 run for hardware PMC unit busy counters (FPU/SFPU/unpack/pack/cyc_max)!
        pmc_dict = {}
        try:
          with b.Context(VIZ=2):
            viz._EVENTS.clear()
            cg2 = b.Queue()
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

        print(json.dumps(dict(**r, cycles=ts, pmc=pmc_dict)), file=out, flush=True)
        total += 1
      if (gi + 1) % 50 == 0:
        print(f"  [calib+pmc {gi + 1}/{len(groups_list)}, runs {total}]", flush=True)
  finally:
    for x in arenas:
      x.free()
    card.close()
  print(f"DONE calibrate+pmc: collected {total} runs", flush=True)


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("output")
  ap.add_argument("--pmc-from", nargs="*", default=[])
  ap.add_argument("--max-per-fam", type=int, default=30)
  ap.add_argument("--offline", action="store_true")
  args = ap.parse_args()
  gs = list(calib_1op_groups()) + list(dyn_gqa_groups())
  if args.pmc_from:
    gs.extend(pmc_sample_rows(args.pmc_from, max_per_fam=args.max_per_fam))
  print(f"generated {len(gs)} groups, {sum(len(g) for g in gs)} kernels", flush=True)
  if args.offline:
    from tinybh.sim.graph import encode
    for g in gs:
      for r in g:
        encode(lower(r), params=r.get("params") or None)
    print("OFFLINE CALIBRATE + ENCODE OK!", flush=True)
  else:
    from tinybh.helpers import VIZ
    assert not VIZ
    with open(args.output, "x") as f:
      collect_with_pmc(f, gs)
