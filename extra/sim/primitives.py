"""Collector for post-rewrite 12-op primitives: l1_copy, barrier, remote_read, route, channel,
store_l1, while_loop/scalar carries, splat, shuffles/sort, elwsub/elwmul, pack mask/fill/relu6,
multi-face row_major I/O, and 2D DRAM DMA.
"""
from __future__ import annotations

import argparse
import json
from functools import cache
from statistics import median

import numpy as np

import tinybh as b
from tinybh import dtypes
from tinybh.helpers import VIZ
from tinybh.runtime.abi import WALL_CLOCK_HZ

_DT = {"f32": dtypes.f32, "bf16": dtypes.bf16, "f16": dtypes.f16, "bfp8": dtypes.bfp8, "i32": dtypes.i32}


# =============================================================================
# Suite P1: L1 & Inter-worker NoC Primitives (l1_copy, barrier, remote_read, route, channel)
# =============================================================================

@cache
def _make_l1_noc(kind, cores, trips, depth, group_mode, fanin):
  @b.kernel(cores=cores)
  def k_l1_copy(g, x):
    dst = g.l1(x)
    for _ in g.loop(trips): x.l1_copy(to=dst)
    return dst

  @b.kernel(cores=cores)
  def k_barrier(g, x):
    grp = g.core.all if group_mode == "all" else g.core.col if group_mode == "col" else g.core.row
    for _ in g.loop(trips): g.barrier(grp)
    return x.l1_copy()

  @b.kernel(cores=cores)
  def k_remote_read(g, x):
    grp = g.core.all if group_mode == "all" else g.core.col
    w = g.l1(x, shared=True)
    w[...] = x
    g.barrier(grp)
    peer = (0, 0) if fanin else (g.core.id + 1) % cores
    for _ in g.loop(trips): w.remote_read(peer)
    return w.remote_read(peer)

  @b.kernel(cores=cores)
  def k_route(g, x, ids):
    grp = g.core.all if group_mode == "all" else g.core.col
    out = g.l1((1, 16), dtypes.i32)
    for _ in g.loop(trips):
      inbox, n = x.route(to_core=ids.scalar(0), capacity=depth, group=grp)
      out.store_l1(0, n)
    return out

  @b.kernel(cores=cores)
  def k_channel(g, x):
    dsts = g.core[1:]
    out = g.dram((len(dsts), *x.shape), x.dtype)
    ch = g.channel(x.shape, x.dtype, depth=depth, src=0, dst=dsts)
    with g.role(0):
      for i in g.loop(trips * len(dsts)): ch.push(x, to=1 + (i % len(dsts)))
    with g.role(dsts) as rank:
      if fanin:
        for _, s in g.loop(trips, carry=dict(acc=b.zeros(x.shape))):
          s.next(acc=s.acc + ch.pop(from_=0))
        out[rank] = s.acc
      else:
        for _ in g.loop(trips): out[rank] = ch.pop(from_=0)
    return out

  return {"l1_copy": k_l1_copy, "barrier": k_barrier, "remote_read": k_remote_read, "route": k_route, "channel": k_channel}[kind]


def _l1_noc_params(r):
  kind, cores, faces, dt = r["op"], r["cores"], r["faces"], _DT[r["dt"]]
  k = _make_l1_noc(kind, cores, r["trips"], r.get("depth", 1), r.get("group_mode", "col"), r.get("fanin", False))
  x = b.Buffer((faces, 16, 16), dt, l1=True)
  if kind == "route":
    return k, [x, b.Buffer((1, 16), dtypes.i32, l1=True)], {}
  return k, [x], {}


def prim_l1_noc_groups():
  gid = 0
  # l1_copy: vary cores, trips, faces, dtypes
  for cores in (1, 10, 64, 140):
    for faces in (1, 4, 8):
      gid += 1
      yield [dict(suite="prim_l1_noc", seed=701, group=gid, op="l1_copy", cores=cores, trips=t, faces=faces, dt=dt,
                  variant=f"l1c_{dt}_t{t}") for t in (8, 32, 128) for dt in ("f32", "bfp8") if not (faces > 4 and dt == "bfp8")]
  # barrier: col/row/all
  for cores, gm in ((10, "col"), (140, "col"), (140, "row"), (140, "all")):
    gid += 1
    yield [dict(suite="prim_l1_noc", seed=701, group=gid, op="barrier", cores=cores, trips=t, faces=1, dt="f32",
                group_mode=gm, variant=f"bar_{gm}_t{t}") for t in (4, 16, 64)]
  # remote_read: fan-in vs disjoint
  for cores, gm in ((10, "col"), (140, "all")):
    for faces in (1, 4):
      gid += 1
      yield [dict(suite="prim_l1_noc", seed=701, group=gid, op="remote_read", cores=cores, trips=t, faces=faces, dt="f32",
                  group_mode=gm, fanin=fi, variant=f"rr_{gm}_fi{int(fi)}_t{t}") for fi in (False, True) for t in (8, 32)]
  # route: col & all
  for cores, gm, cap in ((10, "col", 10), (40, "all", 8), (96, "all", 8)):
    gid += 1
    yield [dict(suite="prim_l1_noc", seed=701, group=gid, op="route", cores=cores, trips=t, faces=f, dt="f32",
                group_mode=gm, depth=cap, variant=f"rt_{gm}_f{f}_t{t}") for f in (1, 2) for t in (4, 16)]
  # channel: 1->1 and 1->N, depth 1/2/4, compute vs dma-only
  for cores in (2, 5, 9):
    for faces in (1, 4):
      gid += 1
      yield [dict(suite="prim_l1_noc", seed=701, group=gid, op="channel", cores=cores, trips=16, faces=faces, dt="f32",
                  depth=d, fanin=comp, variant=f"ch_d{d}_c{int(comp)}") for d in (1, 2, 4) for comp in (False, True)]


# =============================================================================
# Suite P2: RV32 Scalar Control & Memory (store_l1, while_loop, splat)
# =============================================================================

@cache
def _make_scalar_ctrl(kind, cores, max_trips, with_dst):
  @b.kernel(cores=cores)
  def k_store(g, x):
    out = g.l1((1, 16), dtypes.i32)
    for i in g.loop(max_trips):
      v = x.scalar(i % 16).clamp(0, 65535) + i
      out.store_l1(i % 16, v)
    return out

  @b.kernel(cores=cores)
  def k_while(g, x):
    lim = g.param("lim", 1, max_trips + 1)
    out = g.l1((1, 16), dtypes.i32)
    if with_dst:
      for _, s in g.while_loop(lambda i, s: s.k < lim, max_trips=max_trips, carry=dict(acc=b.zeros(x.shape[1:]), k=0)):
        s.next(acc=s.acc + x[s.k].read(), k=s.k + 1)
      out.store_l1(0, s.k)
      return s.acc.pack(), out
    for _, s in g.while_loop(lambda i, s: s.k < lim, max_trips=max_trips, carry=dict(k=0, acc=0)):
      s.next(k=s.k + 1, acc=s.acc + s.k)
    out.store_l1(0, s.acc)
    return out

  @b.kernel(cores=cores)
  def k_splat(g, x):
    p = g.param("val", 0, 1024)
    out = g.l1(x.shape, dtypes.i32)
    for _ in g.loop(max_trips):
      v = b.splat(p if with_dst else 42, x.shape)
      (v + x).pack(to=out)
    return out

  return {"store_l1": k_store, "while_loop": k_while, "splat": k_splat}[kind]


def _scalar_ctrl_params(r):
  kind, cores, mt, wd = r["op"], r["cores"], r["max_trips"], r.get("with_dst", False)
  k = _make_scalar_ctrl(kind, cores, mt, wd)
  if kind == "store_l1":
    return k, [b.Buffer((1, 16), dtypes.i32, l1=True)], {}
  if kind == "while_loop":
    x = b.Buffer((mt + 1, r["faces"], 16, 16), dtypes.f32)
    return k, [x], dict(lim=r["params"]["lim"])
  return k, [b.Buffer((r["faces"], 16, 16), dtypes.i32, l1=True)], dict(val=r["params"]["val"])


def prim_scalar_ctrl_groups():
  gid = 0
  for cores in (1, 16, 140):
    gid += 1
    yield [dict(suite="prim_scalar_ctrl", seed=702, group=gid, op="store_l1", cores=cores, max_trips=t, faces=1,
                params={}, variant=f"st_t{t}") for t in (8, 32, 128)]
  for cores in (1, 16, 140):
    for wd in (False, True):
      gid += 1
      yield [dict(suite="prim_scalar_ctrl", seed=702, group=gid, op="while_loop", cores=cores, max_trips=32, faces=2,
                  with_dst=wd, params={"lim": lim}, variant=f"wl_d{int(wd)}_l{lim}") for lim in (2, 8, 24)]
  for cores in (1, 64, 140):
    for faces in (1, 4):
      gid += 1
      yield [dict(suite="prim_scalar_ctrl", seed=702, group=gid, op="splat", cores=cores, max_trips=32, faces=faces,
                  with_dst=dyn, params={"val": 7}, variant=f"sp_dyn{int(dyn)}") for dyn in (False, True)]


# =============================================================================
# Suite P3: New Tensix & 2D DMA Primitives (shuffles, sort, elwsub/elwmul, pack opts, row_major, dram_2d)
# =============================================================================

@cache
def _make_tensix_new(kind, cores, trips, opt, fidelity):
  @b.kernel(cores=cores)
  def k_shuffle(g, x):
    for _, s in g.loop(trips, carry=dict(v=x)):
      if opt == "shift_rows": nv = s.v.shift_rows(1)
      elif opt == "shift_cols": nv = s.v.shift_cols(-2)
      elif opt == "swap_adjacent": nv = s.v.swap_adjacent()
      elif opt == "rope": nv = s.v.rope(b.full(s.v.shape, 0.5), b.full(s.v.shape, 0.5))
      elif opt == "sort_step": nv = s.v.sort_step(2, 8)
      else: nv = s.v.sort()
      s.next(v=nv)
    return s.v.pack()

  @b.kernel(cores=cores)
  def k_elw(g, a, b_in):
    for _, s in g.loop(trips, carry=dict(acc=b.zeros(a.shape))):
      if opt == "elwsub": s.next(acc=a.elwsub(b_in))
      elif opt == "elwmul": s.next(acc=s.acc + a.elwmul(b_in, fidelity=fidelity))
      else: s.next(acc=s.acc + a.elwmul(b_in.T, fidelity=fidelity))
    return s.acc.pack()

  @b.kernel(cores=cores)
  def k_pack_opts(g, x):
    out = g.l1(x.shape, x.dtype, layout=b.ROW_MAJOR if opt.startswith("rm") else b.TILED)
    for _ in g.loop(trips):
      if opt == "mask_zero": x.pack(to=out, mask=(10, 12), fill=0.0)
      elif opt == "mask_ninf": x.pack(to=out, mask=(10, 12), fill=float("-inf"))
      elif opt == "relu6": x.pack(to=out, relu=6.0)
      elif opt == "rm_plain": x.pack(to=out, layout=b.ROW_MAJOR)
      else: x.pack(to=out, mask=(10, 12), fill=float("-inf"), layout=b.ROW_MAJOR)
    return out

  @b.kernel(cores=cores)
  def k_rm_io(g, x):
    out = g.l1(x.shape, x.dtype, layout=b.ROW_MAJOR)
    for _ in g.loop(trips): (x + 1.0).pack(to=out, layout=b.ROW_MAJOR)
    return out

  @b.kernel(cores=cores)
  def k_dram_2d(g, x):
    if opt == "read_2d":
      for i in g.loop(trips): x[g.core.id, i % 4, :, :4].read()
      return x[g.core.id, 0, :, :4].read()
    out = g.dram((cores, 4, 2, 8, 16, 16), x.dtype)
    for i in g.loop(trips): out[g.core.id, i % 4, :, :4] = x
    return out

  return {"shuffle": k_shuffle, "elw": k_elw, "pack_opts": k_pack_opts, "rm_io": k_rm_io, "dram_2d": k_dram_2d}[kind]


def _tensix_new_params(r):
  kind, cores, trips, opt, fid = r["op"], r["cores"], r["trips"], r["opt"], r.get("fidelity", 1)
  k = _make_tensix_new(kind, cores, trips, opt, fid)
  dt = _DT[r["dt"]]
  if kind == "shuffle":
    return k, [b.Buffer((r["faces"], 16, 16), dtypes.f32, l1=True)], {}
  if kind == "elw":
    return k, [b.Buffer((r["faces"], 16, 16), dt, l1=True), b.Buffer((r["faces"], 16, 16), dt, l1=True)], {}
  if kind == "pack_opts":
    return k, [b.Buffer((r["faces"], 16, 16), dt, l1=True)], {}
  if kind == "rm_io":
    return k, [b.Buffer((16, r["faces"] * 16), dt, l1=True, layout=b.ROW_MAJOR)], {}
  if opt == "read_2d":
    return k, [b.Buffer((cores, 4, 2, 8, 16, 16), dt)], {}
  return k, [b.Buffer((2, 4, 16, 16), dt, l1=True)], {}


def prim_tensix_new_groups():
  gid = 0
  for cores in (1, 16, 140):
    for faces in (1, 4):
      gid += 1
      yield [dict(suite="prim_tensix_new", seed=703, group=gid, op="shuffle", cores=cores, trips=32, faces=faces, dt="f32",
                  opt=opt, variant=f"sh_{opt}")
             for opt in ("shift_rows", "shift_cols", "swap_adjacent", "rope", "sort_step", "sort")]
  for cores in (1, 64, 140):
    for faces in (1, 4):
      gid += 1
      rows = [dict(suite="prim_tensix_new", seed=703, group=gid, op="elw", cores=cores, trips=64, faces=faces, dt="bf16",
                   opt="elwsub", fidelity=1, variant="elwsub")]
      for fid in (1, 2, 3, 4):
        rows.append(dict(suite="prim_tensix_new", seed=703, group=gid, op="elw", cores=cores, trips=64, faces=faces, dt="bf16",
                         opt="elwmul", fidelity=fid, variant=f"elwmul_f{fid}"))
      yield rows
  for cores in (1, 64, 140):
    for dt in ("f32", "bf16"):
      gid += 1
      yield [dict(suite="prim_tensix_new", seed=703, group=gid, op="pack_opts", cores=cores, trips=64, faces=1, dt=dt,
                  opt=opt, variant=f"pk_{opt}_{dt}")
             for opt in ("mask_zero", "mask_ninf", "relu6", "rm_plain", "rm_mask_ninf")]
  for cores in (1, 64, 140):
    for dt in ("f32", "bf16"):
      gid += 1
      yield [dict(suite="prim_tensix_new", seed=703, group=gid, op="rm_io", cores=cores, trips=32, faces=f, dt=dt,
                  opt="rm_io", variant=f"rmio_{dt}_f{f}") for f in (2, 4)]
  for cores in (16, 64, 140):
    gid += 1
    yield [dict(suite="prim_tensix_new", seed=703, group=gid, op="dram_2d", cores=cores, trips=t, faces=8, dt="f32",
                opt=opt, variant=f"d2d_{opt}_t{t}") for opt in ("read_2d", "write_2d") for t in (8, 32)]


# =============================================================================
# Dispatch & Collector
# =============================================================================

def params(r):
  s = r["suite"]
  if s == "prim_l1_noc": return _l1_noc_params(r)
  if s == "prim_scalar_ctrl": return _scalar_ctrl_params(r)
  if s == "prim_tensix_new": return _tensix_new_params(r)
  raise ValueError(f"unknown primitives suite {s}")


def lower(r):
  k, args, kw = params(r)
  return k.lower(*args, **kw, to="place")


def all_groups(suites=("prim_l1_noc", "prim_scalar_ctrl", "prim_tensix_new")):
  if "prim_l1_noc" in suites: yield from prim_l1_noc_groups()
  if "prim_scalar_ctrl" in suites: yield from prim_scalar_ctrl_groups()
  if "prim_tensix_new" in suites: yield from prim_tensix_new_groups()


def collect(out_path: str, suites):
  assert not VIZ
  card = b.runtime.Card(1)
  dram_arena = card.alloc_dram(64 << 20)
  try:
    for gi, grp in enumerate(all_groups(suites)):
      for r in grp:
        k, args, kw = params(r)
        bound, owned = [], []
        for a in args:
          if isinstance(a, b.Buffer) and a.is_l1:
            if a.dtype in (dtypes.i32, dtypes.u32):
              arr = np.zeros(a.shape, dtype=np.int32)
              if r["op"] == "route":
                arr = ((np.arange(r["cores"], dtype=np.int32) + 1) % r["cores"])[:, None, None] * np.ones((1, *a.shape), np.int32)
                buf = b.Buffer.shard_l1(arr, card, layout=b.TILED)
              else:
                buf = b.Buffer.from_numpy(arr, a.dtype, layout=a.layout, device=card, l1=True)
            elif a.dtype is dtypes.bfp8:
              buf = b.Buffer.from_numpy(np.full((*a.tiles, 17, 16), 0x7F, np.uint8), dtypes.bfp8, layout=b.TILED, device=card, l1=True)
            else:
              arr = np.full(a.shape, 0.25, dtype=np.float32)
              buf = b.Buffer.from_numpy(arr, a.dtype, layout=a.layout, device=card, l1=True)
            bound.append(buf)
            owned.append(buf)
          elif isinstance(a, b.Buffer):
            bound.append(a.replace(mem=dram_arena.view(0, a.nbytes)))
          else:
            bound.append(a)
        q = b.Queue()
        y = k.enqueue(q, *bound, **kw, timed=True)
        cg = q.compile()
        ts = []
        for j in range(12):
          cg.run(wait=True)
          if j >= 3: ts.append(round(cg.timings_us()[0][1] * WALL_CLOCK_HZ))
        for o in (y if isinstance(y, tuple) else (y,)):
          if o is not None and o.mem is not None and o.mem.addr != dram_arena.addr: o.free()
        for buf in owned: buf.free()
        with open(out_path, "a") as f:
          print(json.dumps(dict(**r, cycles=ts)), file=f, flush=True)
      if gi % 5 == 0:
        print(f"group {gi}: {grp[0]['suite']}/{grp[0]['op']} med={median(ts):.0f}", flush=True)
  finally:
    dram_arena.free()
    card.close()


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("output", nargs="?")
  ap.add_argument("--suites", nargs="+", default=["prim_l1_noc", "prim_scalar_ctrl", "prim_tensix_new"])
  ap.add_argument("--dry-run", action="store_true")
  args = ap.parse_args()
  if args.dry_run:
    from tinybh.sim.graph import encode
    n = 0
    for grp in all_groups(args.suites):
      for r in grp:
        k, kargs, kw = params(r)
        p = k.lower(*kargs, **kw, to="emit")
        enc = encode(p, params=r.get("params") or None)
        assert np.isfinite(enc[0]).all() and np.isfinite(enc[5]).all()
        n += 1
    print(f"dry-run OK: {n} primitive configs lowered to emit and encoded in BHGRAPH6", flush=True)
  else:
    collect(args.output, args.suites)
