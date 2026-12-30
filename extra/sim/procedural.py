"""Procedural compositional kernel generator for BHGRAPH8 OOD coverage.

Generates diverse groups of fast, medium, and intentionally terrible/slow schedules
across all dtypes, ROW_MAJOR & TILED layouts, packer flags (relu, round, mask, fill,
L1_ACC), matmul peak & pathological schedules, weird multicasts & congested rings,
scalar/while/skew control flow, compositional SFPU/DRAM 2D pipelines, and 2-card Ethernet.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import time
from functools import cache
from pathlib import Path
from random import Random
from statistics import median

import numpy as np

import tinybh as b
from tinybh import dtypes
from tinybh.helpers import VIZ
from tinybh.runtime.abi import WALL_CLOCK_HZ

_DT = {
  "f32": dtypes.f32, "bf16": dtypes.bf16, "f16": dtypes.f16,
  "fp8": dtypes.fp8e4m3, "bfp8": dtypes.bfp8, "bfp4": dtypes.bfp4, "i32": dtypes.i32,
}

SUITES = (
  "proc_matmul",
  "proc_pack_flags",
  "proc_mcast_ring",
  "proc_scalar_skew",
  "proc_sfpu_comp",
  "proc_dram_bad",
  "proc_eth_2card",
)


def _apply_pack(val, dt, flag, *, to=None, add=None, layout=None, depth=None):
  kw = {}
  if to is not None: kw["to"] = to
  if add is not None: kw["add"] = add
  if layout is not None: kw["layout"] = layout
  if depth is not None: kw["depth"] = depth
  if flag == "relu0": kw["relu"] = True
  elif flag == "relu6": kw["relu"] = 6.0
  elif flag == "relu_th": kw["relu"] = 0.5
  elif flag == "no_round": kw["round"] = False
  elif flag == "mask0": kw["mask"] = (10, 12); kw["fill"] = 0.0
  elif flag == "mask_ninf": kw["mask"] = (12, 10); kw["fill"] = float("-inf")
  elif flag == "mask_relu": kw["mask"] = (10, 12); kw["fill"] = 0.0; kw["relu"] = 6.0
  return val.pack(dt, **kw)


def _apply_sfpu(v, op_name):
  if op_name == "neg": return -v
  if op_name == "abs": return abs(v)
  if op_name == "exp": return v.exp()
  if op_name == "silu": return v.silu()
  if op_name == "sigmoid": return v.sigmoid()
  if op_name == "tanh": return v.tanh()
  if op_name == "recip": return (abs(v) + 1.0).recip()
  if op_name == "rsqrt": return (abs(v) + 1.0).rsqrt()
  if op_name == "sqrt": return (abs(v) + 1.0).sqrt()
  if op_name == "log": return (abs(v) + 1.0).log()
  if op_name == "sq": return v * v
  if op_name == "affine": return v * 0.5 + 0.125
  if op_name == "where": return (v > 0.0).where(v, v * 0.1)
  if op_name == "relu_sfpu": return (v > 0.0).where(v, 0.0)
  return v


# =============================================================================
# 1. proc_matmul: Peak & pathological Matmul / GEMM / GEMV across all dtypes & pack flags
# =============================================================================

@cache
def _make_matmul(cores, a_dt, b_dt, o_dt, face_r, tm, tn, slab, fid, b_t, route, depth, pack_flag, bad_spill, out_rm):
  da, db, do = _DT[a_dt], _DT[b_dt], _DT[o_dt]
  out_lay = b.ROW_MAJOR if out_rm else b.TILED

  @b.kernel(cores=cores)
  def k_mm(g, A, B):
    # A: (M_blocks, tm, kt, face_r, 16), B: (N_blocks, tn, kt, 16, 16)
    mb, _, kt = A.tiles[:3]
    nb = B.tiles[0]
    out_shape = (mb, nb, tm * face_r, tn * 16) if out_rm else (mb, nb, tm, tn, face_r, 16)
    out = g.dram(out_shape, do, layout=out_lay)

    m_grp = n_grp = None
    if route == "mcast_rc" and cores >= 20:
      m_grp = g.core.row.with_root((0, g.core.y), noc=0)
      n_grp = g.core.col.with_root((g.core.x, 0), noc=1)
    elif route == "mcast_swap" and cores >= 20:
      m_grp = g.core.row.with_root((0, g.core.y), noc=1)
      n_grp = g.core.col.with_root((g.core.x, 0), noc=0)
    elif route == "mcast_bad_root" and cores >= 20:
      # Bad: all row roots in col 0 on NoC1, all col roots at row 9 on NoC0
      m_grp = g.core.row.with_root((0, g.core.y), noc=1)
      n_grp = g.core.col.with_root((g.core.x, g.core.col.size - 1), noc=0)

    def read_a(mi, s0):
      sl = A[mi, :, s0 : s0 + slab]
      return sl.mcast(depth=depth, to=m_grp) if m_grp else sl.read(depth=depth)

    def read_b(ni, s0):
      sl = B[ni, :, s0 : s0 + slab]
      return sl.mcast(depth=depth, to=n_grp) if n_grp else sl.read(depth=depth)

    for bi in g.shard(mb * nb):
      mi = (bi // nb).clamp(0, mb - 1) if route == "shard" else (g.core.y % mb)
      ni = (bi % nb).clamp(0, nb - 1) if route == "shard" else (g.core.x % nb)
      if route == "storm_same":
        mi = ni = 0  # Terrible: every core hammers DRAM tile (0, 0) without mcast!

      if bad_spill:
        # Pathological: L1 round-trip every single slab with L1_ACC (or tiny slab=1)
        acc_l1 = g.l1((tm, tn, face_r, 16), dtypes.f32)
        for s in g.loop(kt // slab):
          s0 = s * slab
          al, bl = read_a(mi, s0), read_b(ni, s0)
          acc = b.zeros((tm, tn, face_r, 16))
          for k, st in g.loop(slab, carry=dict(acc=acc)):
            rhs = bl[:, k].T if b_t else bl[:, k]
            st.next(acc=st.acc + al[:, k].matmul(rhs, fidelity=fid))
          st.acc.pack(dtypes.f32, to=acc_l1, add=s > 0)
        y = _apply_pack(acc_l1, do, pack_flag, layout=out_lay)
        out[mi, ni] = y
      else:
        acc = b.zeros((tm, tn, face_r, 16))
        for s, outer in g.loop(kt // slab, carry=dict(acc=acc)):
          s0 = s * slab
          al, bl = read_a(mi, s0), read_b(ni, s0)
          for k, inner in g.loop(slab, carry=dict(acc=outer.acc)):
            rhs = bl[:, k].T if b_t else bl[:, k]
            inner.next(acc=inner.acc + al[:, k].matmul(rhs, fidelity=fid))
          outer.next(acc=inner.acc)
        y = _apply_pack(outer.acc, do, pack_flag, layout=out_lay)
        out[mi, ni] = y
    return out
  return k_mm


def _matmul_params(r):
  k = _make_matmul(
    r["cores"], r["a_dt"], r["b_dt"], r["o_dt"], r["face_r"], r["tm"], r["tn"],
    r["slab"], r["fid"], r["b_t"], r["route"], r["depth"], r["pack_flag"], r["bad_spill"], r["out_rm"],
  )
  A = b.Buffer((r["mb"], r["tm"], r["kt"], r["face_r"], 16), _DT[r["a_dt"]])
  B = b.Buffer((r["nb"], r["tn"], r["kt"], 16, 16), _DT[r["b_dt"]])
  return k, [A, B], {}


def proc_matmul_groups(seed=901, count=260):
  rng = Random(seed)
  dt_pairs = [
    ("bf16", "bf16"), ("bf16", "bfp8"), ("bf16", "bfp4"),
    ("f16", "f16"), ("f16", "fp8"), ("fp8", "f16"), ("fp8", "fp8"),
    ("bfp8", "bf16"), ("bfp8", "bfp8"), ("bfp4", "bfp8"),
    ("f32", "bf16"), ("bf16", "f32"), ("f32", "f32"),
  ]
  for gid in range(1, count + 1):
    a_dt, b_dt = rng.choice(dt_pairs)
    face_r = rng.choice([1, 2, 4, 8, 16, 16, 16])
    if a_dt in ("bfp8", "bfp4") or b_dt in ("bfp8", "bfp4"):
      face_r = 16
    o_dt = rng.choice(["f32", "bf16", "f16", "fp8", "bfp8"] if face_r == 16 else ["f32", "bf16", "f16"])
    b_t = bool(rng.getrandbits(1)) if b_dt not in ("bfp8", "bfp4") else False
    out_rm = bool(rng.random() < 0.25) and o_dt in ("f32", "bf16", "f16")
    pack_flag = rng.choice(["none", "none", "relu0", "relu6", "relu_th", "no_round", "mask0", "mask_ninf", "mask_relu"])
    if out_rm and pack_flag in ("mask0", "mask_ninf", "mask_relu"):
      pack_flag = rng.choice(["none", "relu0", "relu6"])
    if o_dt in ("bfp8", "fp8") and pack_flag in ("no_round", "mask0", "mask_ninf", "mask_relu"):
      pack_flag = rng.choice(["none", "relu0", "relu6"])
    if o_dt == "f32" and pack_flag == "no_round":
      pack_flag = "none"
    if face_r < 16 and pack_flag in ("mask0", "mask_ninf", "mask_relu"):
      pack_flag = rng.choice(["none", "relu0", "relu6"])

    cores = rng.choice([1, 7, 16, 40, 64, 100, 140, 140, 140])
    kt = rng.choice([8, 16, 32, 64])
    mb = rng.choice([4, 8, 10, 16, 20])
    nb = rng.choice([4, 8, 14, 16])
    tm, tn = rng.choice([(1, 1), (1, 2), (1, 4), (2, 2), (2, 4), (4, 2)])
    if out_rm and (tm > 1 or tn > 4):
      tm, tn = 1, min(tn, 4)

    # 3-4 contrasting variants: fast/peak, medium, bad (tiny slab/depth=1/spill/storm)
    variants = []
    good_route = rng.choice(["mcast_rc", "mcast_swap", "shard"]) if cores >= 20 else "shard"
    variants.append(("peak", good_route, min(kt, rng.choice([8, 16])), rng.choice([2, 3, 4]), rng.choice([1, 2]), False))
    variants.append(("med", "shard", min(kt, rng.choice([4, 8])), 2, rng.choice([2, 3]), False))
    bad_kind = rng.choice(["spill", "storm", "bad_mcast", "tiny_slab"])
    if bad_kind == "spill":
      variants.append(("bad_spill", "shard", min(kt, rng.choice([2, 4])), 1, 4, True))
    elif bad_kind == "storm":
      variants.append(("bad_storm", "storm_same", 1, 1, 4, False))
    elif bad_kind == "bad_mcast" and cores >= 20:
      variants.append(("bad_mcast", "mcast_bad_root", min(kt, 4), 1, 3, True))
    else:
      variants.append(("bad_tiny", "shard", 1, 1, 4, False))

    rows = []
    for vname, route, slab, depth, fid, bad_spill in variants:
      if kt % slab != 0: slab = 1
      row = dict(
        suite="proc_matmul", seed=seed, group=gid, cores=cores, a_dt=a_dt, b_dt=b_dt, o_dt=o_dt,
        face_r=face_r, tm=tm, tn=tn, mb=mb, nb=nb, kt=kt, slab=slab, fid=fid, b_t=b_t,
        route=route, depth=depth, pack_flag=pack_flag, bad_spill=bad_spill, out_rm=out_rm, variant=vname,
      )
      try:
        k, args, kw = _matmul_params(row)
        k.lower(*args, **kw, to="emit")
        rows.append(row)
      except Exception:
        continue
    if rows:
      yield rows


# =============================================================================
# 2. proc_pack_flags: ROW_MAJOR, TILED, valid, relu/mask/fill/round/L1_ACC, bcast, elw, hoist vs bad
# =============================================================================

@cache
def _make_pack_flags(cores, in_dt, out_dt, in_rm, out_rm, faces, face_r, trips, op_mode, pack_flag, depth, hoist_bias, l1_acc, use_dram):
  di, do = _DT[in_dt], _DT[out_dt]
  ilay, olay = (b.ROW_MAJOR if in_rm else b.TILED), (b.ROW_MAJOR if out_rm else b.TILED)

  @b.kernel(cores=cores)
  def k_pf(g, x, bias):
    if use_dram:
      out_s = (cores, trips, face_r, faces * 16) if out_rm else (cores, trips, faces, face_r, 16)
      out = g.dram(out_s, do, layout=olay)
    else:
      out_s = (face_r, faces * 16) if out_rm else (faces, face_r, 16)
      out = g.l1(out_s, do, layout=olay)

    b_hoisted = bias.read() if (use_dram and hoist_bias) else bias
    acc_l1 = g.l1((face_r, faces * 16) if out_rm else (faces, face_r, 16), do, layout=olay) if l1_acc else None

    for i in g.loop(trips):
      xi = x[g.core.id, i].read(depth=depth) if use_dram else x
      bi = b_hoisted if (hoist_bias or not use_dram) else bias.read(depth=1)
      if op_mode == "copy":
        v = xi
      elif op_mode == "elwadd":
        v = xi.elwadd(bi)
      elif op_mode == "elwsub":
        v = xi.elwsub(bi)
      elif op_mode == "elwmul":
        v = xi.elwmul(bi, fidelity=2)
      elif op_mode == "elwmul_hifi4":
        v = xi.elwmul(bi, fidelity=4)
      elif op_mode == "bcast_row0":
        v = xi + bi.bcast(row=0)
      elif op_mode == "bcast_row3":
        v = xi + bi.bcast(row=3)
      elif op_mode == "bcast_col0":
        v = xi + bi.bcast(col=0)
      elif op_mode == "bcast_scalar":
        v = xi + bi.bcast(row=0, col=0)
      elif op_mode == "transpose":
        v = xi.T + 0.5
      elif op_mode == "sum_rows":
        v = xi.sum(over=b.rows)
      elif op_mode == "max_rows":
        v = xi.max(over=b.rows)
      elif op_mode == "sfpu_chain":
        v = (xi * 0.5 + 0.25).silu()
      elif op_mode == "i32_ops":
        v = (xi + bi) * 3 - 7
      else:
        v = xi + bi

      if l1_acc:
        _apply_pack(v, do, pack_flag, to=acc_l1, add=i > 0, layout=olay)
      elif use_dram:
        out[g.core.id, i] = _apply_pack(v, do, pack_flag, layout=olay, depth=depth)
      else:
        _apply_pack(v, do, pack_flag, to=out, layout=olay)

    if l1_acc:
      if use_dram:
        out[g.core.id, 0] = acc_l1
      else:
        return acc_l1
    return out
  return k_pf


def _pack_flags_params(r):
  k = _make_pack_flags(
    r["cores"], r["in_dt"], r["out_dt"], r["in_rm"], r["out_rm"], r["faces"], r["face_r"],
    r["trips"], r["op_mode"], r["pack_flag"], r["depth"], r["hoist_bias"], r["l1_acc"], r["use_dram"],
  )
  di = _DT[r["in_dt"]]
  ilay = b.ROW_MAJOR if r["in_rm"] else b.TILED
  if r["use_dram"]:
    xs = (r["cores"], r["trips"], r["face_r"], r["faces"] * 16) if r["in_rm"] else (r["cores"], r["trips"], r["faces"], r["face_r"], 16)
    bs = (r["face_r"], r["faces"] * 16) if r["in_rm"] else (r["faces"], r["face_r"], 16)
    return k, [b.Buffer(xs, di, layout=ilay), b.Buffer(bs, di, layout=ilay)], {}
  xs = (r["face_r"], r["faces"] * 16) if r["in_rm"] else (r["faces"], r["face_r"], 16)
  return k, [b.Buffer(xs, di, layout=ilay, l1=True), b.Buffer(xs, di, layout=ilay, l1=True)], {}


def proc_pack_flags_groups(seed=902, count=260):
  rng = Random(seed)
  ops = [
    "copy", "elwadd", "elwsub", "elwmul", "elwmul_hifi4",
    "bcast_row0", "bcast_row3", "bcast_col0", "bcast_scalar",
    "transpose", "sum_rows", "max_rows", "sfpu_chain", "i32_ops",
  ]
  pflags = ["none", "relu0", "relu6", "relu_th", "no_round", "mask0", "mask_ninf", "mask_relu"]
  for gid in range(1, count + 1):
    op_mode = rng.choice(ops)
    use_dram = bool(rng.random() < 0.55)
    cores = rng.choice([1, 8, 25, 64, 140, 140])
    trips = rng.choice([4, 8, 16, 32, 64] if use_dram else [16, 32, 64, 128])
    faces = rng.choice([1, 2, 4, 8])
    if op_mode == "i32_ops":
      in_dt = out_dt = "i32"
      in_rm = out_rm = False
      face_r = 16
      faces = min(faces, 4)
    else:
      in_dt = rng.choice(["f32", "bf16", "f16", "fp8", "bfp8", "bfp4"])
      out_dt = rng.choice(["f32", "bf16", "f16", "fp8", "bfp8"])
      face_r = rng.choice([1, 2, 4, 8, 16, 16, 16])
      if in_dt in ("bfp8", "bfp4") or out_dt == "bfp8" or op_mode in ("transpose", "bcast_row3", "sum_rows", "max_rows"):
        face_r = 16
      in_rm = bool(rng.random() < 0.3) and in_dt in ("f32", "bf16", "f16") and op_mode in ("copy", "sfpu_chain", "elwadd")
      out_rm = bool(rng.random() < 0.3) and out_dt in ("f32", "bf16", "f16") and op_mode not in ("sum_rows", "max_rows")
      if in_rm or out_rm:
        faces = min(faces, 4)

    # 3-4 variants varying pack_flag, depth, hoist_bias, l1_acc
    cands = [
      ("v_fast", rng.choice(pflags), rng.choice([2, 3, 4]), True, False),
      ("v_flag", rng.choice(["relu0", "relu6", "mask0", "mask_ninf", "no_round"]), 2, True, False),
      ("v_acc", rng.choice(["none", "relu0", "relu6"]), 2, True, True),
      ("v_bad", rng.choice(pflags), 1, False, False),
    ]
    rows = []
    for vname, pf, depth, hoist, l1a in cands:
      if op_mode == "i32_ops":
        pf = "none"
        l1a = False
      if l1a and (out_dt not in ("f32", "bf16", "f16") or out_rm or op_mode in ("sum_rows", "max_rows")):
        continue
      row = dict(
        suite="proc_pack_flags", seed=seed, group=gid, cores=cores, in_dt=in_dt, out_dt=out_dt,
        in_rm=in_rm, out_rm=out_rm, faces=faces, face_r=face_r, trips=trips, op_mode=op_mode,
        pack_flag=pf, depth=depth, hoist_bias=hoist, l1_acc=l1a, use_dram=use_dram, variant=vname,
      )
      try:
        k, args, kw = _pack_flags_params(row)
        k.lower(*args, **kw, to="emit")
        rows.append(row)
      except Exception:
        continue
    if rows:
      yield rows


# =============================================================================
# 3. proc_mcast_ring: Weird multicasts, sub-rects, reverse rings, fan-in, barriers, l1_copy
# =============================================================================

@cache
def _make_mcast_ring(cores, mode, dt_name, faces, trips, noc_id, root_kind, depth, bad_barrier, with_compute):
  dt = _DT[dt_name]

  @b.kernel(cores=cores)
  def k_mr(g, x):
    if mode.startswith("dmcast_"):
      out = g.dram((cores, faces, 16, 16), dt)
      if mode == "dmcast_row":
        rx = 0 if root_kind == "col0" else (g.core.y % g.core.row.size) if root_kind == "diag" else (g.core.row.size - 1)
        grp = g.core.row.with_root((rx, g.core.y), noc=noc_id)
        src_idx = g.core.y
      elif mode == "dmcast_col":
        ry = 0 if root_kind == "row0" else (g.core.x % g.core.col.size) if root_kind == "diag" else (g.core.col.size - 1)
        grp = g.core.col.with_root((g.core.x, ry), noc=noc_id)
        src_idx = g.core.x
      elif mode == "dmcast_subrect":
        # 2x2 or 5x7 quadrants / sub-rectangles across grid
        half_x = g.core.row.size // 2
        half_y = g.core.col.size // 2
        bx = (g.core.x >= half_x).where(half_x, 0)
        by = (g.core.y >= half_y).where(half_y, 0)
        grp = g.rect(bx, by, half_x, half_y, root=(bx, by), noc=noc_id)
        src_idx = (bx // half_x) * 2 + (by // half_y)
      elif mode == "dmcast_all":
        rx, ry = (0, 0) if root_kind == "origin" else (g.core.row.size // 2, g.core.col.size // 2)
        grp = g.core.all.with_root((rx, ry), noc=noc_id)
        src_idx = 0
      else:
        # dmcast_storm: terrible no-mcast broadcast storm!
        grp = None
        src_idx = 0

      acc = b.zeros((faces, 16, 16))
      for i, st in g.loop(trips, carry=dict(acc=acc)):
        v = x[src_idx, i % 4].mcast(to=grp, depth=depth) if grp else x[src_idx, i % 4].read(depth=depth)
        if bad_barrier:
          g.barrier(g.core.all if cores <= 140 else g.core.col)
        st.next(acc=st.acc + (v.silu() if with_compute else v))
      out[g.core.id] = st.acc.pack(dt)
      return out

    if mode in ("ring_good", "ring_rev_bad", "ring_2d"):
      w = g.l1(x)
      w[...] = x
      if mode == "ring_good":
        ny = (g.core.y + 1) % g.core.col.size if noc_id == 0 else (g.core.y + g.core.col.size - 1) % g.core.col.size
        py = (g.core.y + g.core.col.size - 1) % g.core.col.size if noc_id == 0 else (g.core.y + 1) % g.core.col.size
        peer, src = (g.core.x, ny), (g.core.x, py)
      elif mode == "ring_rev_bad":
        ny = (g.core.y + g.core.col.size - 1) % g.core.col.size if noc_id == 0 else (g.core.y + 1) % g.core.col.size
        py = (g.core.y + 1) % g.core.col.size if noc_id == 0 else (g.core.y + g.core.col.size - 1) % g.core.col.size
        peer, src = (g.core.x, ny), (g.core.x, py)
      else:
        nx, px = (g.core.x + 1) % g.core.row.size, (g.core.x + g.core.row.size - 1) % g.core.row.size
        ny, py = (g.core.y + 1) % g.core.col.size, (g.core.y + g.core.col.size - 1) % g.core.col.size
        peer, src = (nx, ny), (px, py)
      for _ in g.loop(trips):
        r = w.send(to=peer, source=src)
        if with_compute:
          (r + 0.125).pack(dt, to=w)
        else:
          r.l1_copy(to=w)
        if bad_barrier:
          g.barrier(g.core.all)
      return w

    if mode in ("rr_disjoint", "rr_fanin_bad"):
      w = g.l1(x, shared=True)
      w[...] = x
      g.barrier(g.core.all)
      peer = (0, 0) if mode == "rr_fanin_bad" else (g.core.id + 1) % cores
      acc = b.zeros((faces, 16, 16))
      for i, st in g.loop(trips, carry=dict(acc=acc)):
        r = w.remote_read(peer)
        if bad_barrier:
          g.barrier(g.core.all)
        st.next(acc=st.acc + r if with_compute else r)
      return st.acc.pack(dt)

    if mode == "gather_mcast":
      grp = g.core.col if cores == 10 else g.core.row
      root = (g.core.x, 0) if cores == 10 else (0, g.core.y)
      at = g.core.y if cores == 10 else g.core.x
      cnt = 10 if cores == 10 else cores // 10
      w = g.l1(x)
      w[...] = x
      for _ in g.loop(trips):
        ga = w.gather(root=root, at=at, count=cnt)
        mc = ga[0].mcast(to=grp)
        if with_compute:
          (mc * 0.5).pack(dt, to=w)
        else:
          mc.l1_copy(to=w)
      return w

    # l1_copy + barrier
    dst = g.l1(x)
    for _ in g.loop(trips):
      x.l1_copy(to=dst)
      if bad_barrier:
        g.barrier(g.core.all)
    return dst
  return k_mr


def _mcast_ring_params(r):
  k = _make_mcast_ring(
    r["cores"], r["mode"], r["dt"], r["faces"], r["trips"],
    r["noc_id"], r["root_kind"], r["depth"], r["bad_barrier"], r["with_compute"],
  )
  dt = _DT[r["dt"]]
  if r["mode"].startswith("dmcast_"):
    n_src = max(14, r["cores"])
    return k, [b.Buffer((n_src, 4, r["faces"], 16, 16), dt)], {}
  return k, [b.Buffer((r["faces"], 16, 16), dt, l1=True)], {}


def proc_mcast_ring_groups(seed=903, count=240):
  rng = Random(seed)
  for gid in range(1, count + 1):
    fam = rng.choice(["dmcast", "ring", "remote_read", "gather", "l1copy"])
    dt = rng.choice(["f32", "bf16", "bfp8"])
    faces = rng.choice([1, 2, 4, 8] if dt != "bfp8" else [1, 2, 4])
    with_compute = bool(rng.getrandbits(1)) and dt != "bfp8"
    rows = []

    if fam == "dmcast":
      cores = rng.choice([40, 100, 140, 140])
      trips = rng.choice([8, 16, 32, 64])
      cands = [
        ("row_diag_n0", "dmcast_row", 0, "diag", 2, False),
        ("row_col0_n1_bad", "dmcast_row", 1, "col0", 1, False),
        ("col_n1", "dmcast_col", 1, "row0", 2, False),
        ("subrect_n0", "dmcast_subrect", 0, "origin", 2, False),
        ("all_n1", "dmcast_all", 1, "center", 2, False),
        ("storm_no_mcast_bad", "dmcast_storm", 0, "origin", 1, False),
      ]
      rng.shuffle(cands)
      for vname, mode, nid, rk, dp, bb in cands[:4]:
        row = dict(suite="proc_mcast_ring", seed=seed, group=gid, cores=cores, mode=mode, dt=dt,
                   faces=faces, trips=trips, noc_id=nid, root_kind=rk, depth=dp,
                   bad_barrier=bb, with_compute=with_compute, variant=vname)
        rows.append(row)
    elif fam == "ring":
      cores = rng.choice([10, 40, 140])
      trips = rng.choice([8, 16, 32, 64])
      for vname, mode, nid, bb in [
        ("ring_fast_n0", "ring_good", 0, False),
        ("ring_fast_n1", "ring_good", 1, False),
        ("ring_rev_bad_n1", "ring_rev_bad", 1, False),
        ("ring_2d_bar_bad", "ring_2d", 1, True),
      ]:
        rows.append(dict(suite="proc_mcast_ring", seed=seed, group=gid, cores=cores, mode=mode, dt=dt,
                         faces=faces, trips=trips, noc_id=nid, root_kind="origin", depth=2,
                         bad_barrier=bb, with_compute=with_compute, variant=vname))
    elif fam == "remote_read":
      cores = rng.choice([10, 64, 140])
      trips = rng.choice([4, 16, 32])
      for vname, mode, bb in [
        ("rr_disjoint", "rr_disjoint", False),
        ("rr_fanin_bad", "rr_fanin_bad", False),
        ("rr_fanin_bar_bad", "rr_fanin_bad", True),
      ]:
        rows.append(dict(suite="proc_mcast_ring", seed=seed, group=gid, cores=cores, mode=mode, dt=dt,
                         faces=faces, trips=trips, noc_id=0, root_kind="origin", depth=1,
                         bad_barrier=bb, with_compute=with_compute, variant=vname))
    elif fam == "gather":
      cores = rng.choice([10, 140])
      trips = rng.choice([4, 16, 32])
      for vname, wc in [("gather_plain", False), ("gather_comp", True)]:
        if wc and dt == "bfp8": continue
        rows.append(dict(suite="proc_mcast_ring", seed=seed, group=gid, cores=cores, mode="gather_mcast", dt=dt,
                         faces=min(faces, 4), trips=trips, noc_id=1, root_kind="origin", depth=1,
                         bad_barrier=False, with_compute=wc, variant=vname))
    else:
      cores = rng.choice([1, 10, 64, 140])
      trips = rng.choice([8, 32, 128])
      for vname, bb in [("l1copy_fast", False), ("l1copy_bar_bad", True)]:
        rows.append(dict(suite="proc_mcast_ring", seed=seed, group=gid, cores=cores, mode="l1_copy", dt=dt,
                         faces=faces, trips=trips, noc_id=1, root_kind="origin", depth=1,
                         bad_barrier=bb, with_compute=False, variant=vname))

    valid = []
    for row in rows:
      try:
        k, args, kw = _mcast_ring_params(row)
        k.lower(*args, **kw, to="emit")
        valid.append(row)
      except Exception:
        continue
    if valid:
      yield valid


# =============================================================================
# 4. proc_scalar_skew: while_loop, store_l1, splat, g.when/otherwise, core load skew, KV scatter
# =============================================================================

@cache
def _make_scalar_skew(cores, kind, max_trips, faces, dt_name, skew_mode, depth):
  dt = _DT[dt_name]

  @b.kernel(cores=cores)
  def k_ss(g, x, idx_buf, kv_out):
    lim = g.param("lim", 1, max_trips + 1)
    if kind == "while_scalar":
      out = g.l1((1, 16), dtypes.i32)
      for i, s in g.loop(max_trips, cond=lambda i, s: s.k < lim, carry=dict(k=0, acc=0)):
        v = idx_buf.scalar(i % 16)
        out.store_l1(i % 16, s.acc + v)
        s.next(k=s.k + 1, acc=s.acc + v + 1)
      out.store_l1(0, s.acc)
      return out

    if kind == "while_dram_dst":
      out = g.dram((cores, faces, 16, 16), dt)
      for i, s in g.loop(max_trips, cond=lambda i, s: s.k < lim, carry=dict(acc=b.zeros((faces, 16, 16)), k=0)):
        tile = x[g.core.id, i % 8].read(depth=depth)
        s.next(acc=s.acc + tile.silu(), k=s.k + 1)
      out[g.core.id] = s.acc.pack(dt)
      return out

    if kind == "splat_mix":
      out = g.dram((cores, faces, 16, 16), dtypes.f32)
      sp = b.splat(lim, (faces, 16, 16)).cast(dtypes.f32)
      acc = b.zeros((faces, 16, 16))
      for i, s in g.loop(max_trips, carry=dict(acc=acc)):
        tile = x[g.core.id, i % 8].read(depth=depth)
        s.next(acc=s.acc + tile + sp)
      out[g.core.id] = s.acc.pack(dtypes.f32)
      return out

    if kind == "kv_scatter":
      # Mimics qwen_kv_cache_append / dynamic pos scatter-gather
      src = x[g.core.id].read(depth=depth)
      slot = (lim - 1).clamp(0, max_trips - 1)
      kv_out[slot, g.core.id] = (src * 0.5 + 0.1).pack(dt)
      return kv_out

    # core_skew: balanced vs single-core / single-col heavy skew!
    out = g.dram((cores, faces, 16, 16), dt)
    if skew_mode == "balanced":
      acc = b.zeros((faces, 16, 16))
      for i, s in g.loop(max_trips, carry=dict(acc=acc)):
        s.next(acc=s.acc + x[g.core.id, i % 8].read(depth=depth))
      out[g.core.id] = s.acc.pack(dt)
    elif skew_mode == "one_core_bad":
      with g.when(g.core.id == 0):
        acc = b.zeros((faces, 16, 16))
        for i, s in g.loop(max_trips * 4, carry=dict(acc=acc)):
          s.next(acc=s.acc + x[0, i % 8].read(depth=depth).silu())
        out[0] = s.acc.pack(dt)
      with g.otherwise():
        out[g.core.id] = x[g.core.id, 0].read(depth=1)
    else:
      # one_col_bad: only col 0 does heavy loop
      with g.when(g.core.x == 0):
        acc = b.zeros((faces, 16, 16))
        for i, s in g.loop(max_trips * 2, carry=dict(acc=acc)):
          s.next(acc=s.acc + x[g.core.id, i % 8].read(depth=depth).exp())
        out[g.core.id] = s.acc.pack(dt)
      with g.otherwise():
        out[g.core.id] = x[g.core.id, 0].read(depth=1)
    return out
  return k_ss


def _scalar_skew_params(r):
  k = _make_scalar_skew(r["cores"], r["kind"], r["max_trips"], r["faces"], r["dt"], r["skew_mode"], r["depth"])
  dt = _DT[r["dt"]]
  if r["kind"] == "kv_scatter":
    x = b.Buffer((r["cores"], r["faces"], 1, 16), dt)
  else:
    x = b.Buffer((r["cores"], 8, r["faces"], 16, 16), dt)
  idx = b.Buffer((1, 16), dtypes.i32, l1=True)
  kv = b.Buffer((r["max_trips"], r["cores"], r["faces"], 1, 16), dt)
  return k, [x, idx, kv], dict(lim=r["params"]["lim"])


def proc_scalar_skew_groups(seed=904, count=240):
  rng = Random(seed)
  for gid in range(1, count + 1):
    kind = rng.choice(["while_scalar", "while_dram_dst", "splat_mix", "kv_scatter", "core_skew"])
    cores = rng.choice([1, 10, 32, 64, 140, 140])
    dt = rng.choice(["f32", "bf16"])
    faces = rng.choice([1, 2, 4])
    rows = []

    if kind in ("while_scalar", "while_dram_dst"):
      mt = rng.choice([32, 64, 128])
      lims = sorted(rng.sample([1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128], 4))
      lims = [min(l, mt) for l in lims]
      for li, lim in enumerate(sorted(set(lims))):
        rows.append(dict(
          suite="proc_scalar_skew", seed=seed, group=gid, cores=cores, kind=kind, max_trips=mt,
          faces=faces, dt=dt, skew_mode="none", depth=rng.choice([1, 2]),
          params={"lim": lim}, variant=f"{kind}_l{lim}",
        ))
    elif kind == "splat_mix":
      mt = rng.choice([8, 16, 32, 64])
      for dp in (1, 2, 4):
        rows.append(dict(
          suite="proc_scalar_skew", seed=seed, group=gid, cores=cores, kind=kind, max_trips=mt,
          faces=faces, dt="f32", skew_mode="none", depth=dp,
          params={"lim": rng.randint(1, mt)}, variant=f"splat_d{dp}",
        ))
    elif kind == "kv_scatter":
      mt = rng.choice([16, 64, 128])
      for dp in (1, 2):
        rows.append(dict(
          suite="proc_scalar_skew", seed=seed, group=gid, cores=cores, kind=kind, max_trips=mt,
          faces=faces, dt=dt, skew_mode="none", depth=dp,
          params={"lim": rng.randint(1, mt)}, variant=f"kv_d{dp}",
        ))
    else:
      mt = rng.choice([8, 16, 32])
      for sm in ("balanced", "one_col_bad", "one_core_bad"):
        rows.append(dict(
          suite="proc_scalar_skew", seed=seed, group=gid, cores=max(cores, 10), kind=kind, max_trips=mt,
          faces=faces, dt=dt, skew_mode=sm, depth=2,
          params={"lim": 4}, variant=f"skew_{sm}",
        ))

    valid = []
    for row in rows:
      try:
        k, args, kw = _scalar_skew_params(row)
        k.lower(*args, **kw, to="emit")
        valid.append(row)
      except Exception:
        continue
    if valid:
      yield valid


# =============================================================================
# 5. proc_sfpu_comp: Compositional multi-input/multi-output SFPU + reductions + spill vs fused
# =============================================================================

@cache
def _make_sfpu_comp(cores, dt_name, out_dt_name, n_in, n_out, faces, chunks, ops_t, red_mode, pack_flag, spill_bad, depth, save_t):
  di, do = _DT[dt_name], _DT[out_dt_name]

  @b.kernel(cores=cores)
  def k_sc(g, a, b_in, c_in):
    n_tiles = a.tiles[0]
    y0 = g.dram((n_tiles, chunks, faces, 16, 16), do)
    y1 = g.dram((n_tiles, chunks, faces, 16, 16), do) if n_out >= 2 else None
    y2 = g.dram((n_tiles, chunks, faces, 16, 16), do) if n_out >= 3 else None

    for m in g.shard(n_tiles):
      m = m.clamp(0, n_tiles - 1)
      if red_mode != "none":
        # Two-pass reduction + normalize (RMSNorm / LayerNorm / Softmax style)
        acc = b.zeros((faces, 16, 16))
        for j, st in g.loop(chunks, carry=dict(acc=acc)):
          x = a[m, j].read(depth=depth)
          st.next(acc=st.acc + (x * x if red_mode == "rms" else x.exp()))
        r = st.acc[0]
        for fi in range(1, faces):
          r = r + st.acc[fi]
        stat = r.sum(over=b.cols) if red_mode in ("rms", "softmax") else r.max(over=b.cols)
        scale_v = (stat * (1.0 / (chunks * faces * 16)) + 1e-5).rsqrt() if red_mode == "rms" else (abs(stat) + 1.0).recip()
        s_l1 = scale_v.pack(dtypes.f32)
        for j in g.loop(chunks):
          x = a[m, j].read(depth=depth)
          v = x * s_l1.bcast(col=0) if red_mode != "max" else (x - s_l1.bcast(col=0)).exp()
          for op_name in ops_t:
            v = _apply_sfpu(v, op_name)
          y0[m, j] = _apply_pack(v, do, pack_flag)
          if y1 is not None:
            y1[m, j] = v.T.pack(do) if save_t else _apply_pack(v * 0.5, do, pack_flag)
      else:
        for j in g.loop(chunks):
          v = a[m, j].read(depth=depth)
          if n_in >= 2:
            v2 = b_in[m, j].read(depth=depth)
            v = v * v2.sigmoid() if spill_bad else v + v2
          if n_in >= 3:
            v3 = c_in[m, j].read(depth=depth)
            v = v * v3
          for oi, op_name in enumerate(ops_t):
            v = _apply_sfpu(v, op_name)
            if spill_bad and oi % 2 == 0:
              # Terrible: spill to L1 and re-unpack mid-chain!
              v = v.pack(dtypes.f32)
          y0[m, j] = _apply_pack(v, do, pack_flag)
          if y1 is not None:
            y1[m, j] = _apply_pack(-v, do, pack_flag)
          if y2 is not None:
            t_l1 = v.pack(do)
            y2[m, j] = t_l1.T.pack(do) if save_t else t_l1
    return (y0, y1, y2) if n_out == 3 else (y0, y1) if n_out == 2 else y0
  return k_sc


def _sfpu_comp_params(r):
  k = _make_sfpu_comp(
    r["cores"], r["dt"], r["out_dt"], r["n_in"], r["n_out"], r["faces"], r["chunks"],
    tuple(r["ops"]), r["red_mode"], r["pack_flag"], r["spill_bad"], r["depth"], r["save_t"],
  )
  dt = _DT[r["dt"]]
  sh = (r["n_tiles"], r["chunks"], r["faces"], 16, 16)
  return k, [b.Buffer(sh, dt), b.Buffer(sh, dt), b.Buffer(sh, dt)], {}


def proc_sfpu_comp_groups(seed=905, count=240):
  rng = Random(seed)
  sfpu_pool = ["neg", "abs", "exp", "silu", "sigmoid", "tanh", "recip", "rsqrt", "sqrt", "log", "sq", "affine", "where", "relu_sfpu"]
  for gid in range(1, count + 1):
    dt = rng.choice(["f32", "bf16", "f16"])
    out_dt = rng.choice(["f32", "bf16", "f16"])
    n_in = rng.choice([1, 2, 3])
    n_out = rng.choice([1, 2, 3])
    faces = rng.choice([1, 2, 4])
    chunks = rng.choice([1, 2, 4, 8])
    n_tiles = rng.choice([16, 64, 140, 141, 280, 320])  # includes ragged 141!
    ops_t = tuple(rng.choices(sfpu_pool, k=rng.randint(1, 5)))
    red_mode = rng.choice(["none", "none", "rms", "softmax", "max"])
    if red_mode != "none":
      n_in = 1
      n_out = min(n_out, 2)
    pack_flag = rng.choice(["none", "relu0", "relu6", "no_round", "mask0", "mask_ninf"])
    if out_dt == "f32" and pack_flag == "no_round": pack_flag = "none"
    save_t = bool(rng.getrandbits(1))

    rows = []
    for vname, cores, dp, spill in [
      ("fused_140c", 140, rng.choice([2, 3, 4]), False),
      ("fused_64c", 64, 2, False),
      ("bad_spill_d1", 140, 1, True),
      ("bad_16c_d1", 16, 1, False),
    ]:
      row = dict(
        suite="proc_sfpu_comp", seed=seed, group=gid, cores=cores, dt=dt, out_dt=out_dt,
        n_in=n_in, n_out=n_out, faces=faces, chunks=chunks, n_tiles=n_tiles, ops=list(ops_t),
        red_mode=red_mode, pack_flag=pack_flag, spill_bad=spill, depth=dp, save_t=save_t, variant=vname,
      )
      try:
        k, args, kw = _sfpu_comp_params(row)
        k.lower(*args, **kw, to="emit")
        rows.append(row)
      except Exception:
        continue
    if rows:
      yield rows


# =============================================================================
# 6. proc_dram_bad: 2D strided DRAM, tiny uncoalesced accesses, port-ratio extremes, RMW
# =============================================================================

@cache
def _make_dram_bad(cores, mode, dt_name, rows_2d, cols_2d, pitch_cols, trips, depth, face_r):
  dt = _DT[dt_name]

  @b.kernel(cores=cores)
  def k_db(g, x, y_inout):
    if mode == "read_2d":
      for i in g.loop(trips):
        x[g.core.id, i % 4, :rows_2d, :cols_2d].read(depth=depth)
      return x[g.core.id, 0, :rows_2d, :cols_2d].read(depth=depth)
    if mode == "write_2d":
      out = g.dram((cores, 4, rows_2d, pitch_cols, face_r, 16), dt)
      loc = x[g.core.id, 0, :rows_2d, :cols_2d].read()
      for i in g.loop(trips):
        out[g.core.id, i % 4, :rows_2d, :cols_2d] = loc
      return out
    if mode == "rmw_2d":
      for i in g.loop(trips):
        a = x[g.core.id, i % 4, :rows_2d, :cols_2d].read(depth=depth)
        y_inout[g.core.id, i % 4, :rows_2d, :cols_2d] = (a * 0.5 + 1.0).pack(dt)
      return y_inout
    if mode == "tiny_1face_storm":
      # Awful: all cores read same 1-face DRAM slot with depth=1 and write back 1 face!
      out = g.dram((cores, trips, 1, face_r, 16), dt)
      for i in g.loop(trips):
        v = x[0, i % 4, 0, 0:1].read(depth=1)
        out[g.core.id, i, 0] = (v + 1.0).pack(dt)
      return out
    # write_heavy: 1 read -> 3 writes (tests 1R/2W port balancing)
    o1 = g.dram((cores, trips, cols_2d, face_r, 16), dt)
    o2 = g.dram((cores, trips, cols_2d, face_r, 16), dt)
    o3 = g.dram((cores, trips, cols_2d, face_r, 16), dt)
    for i in g.loop(trips):
      v = x[g.core.id, i % 4, 0, :cols_2d].read(depth=depth)
      o1[g.core.id, i] = v
      o2[g.core.id, i] = v
      o3[g.core.id, i] = v
    return o1, o2, o3
  return k_db


def _dram_bad_params(r):
  k = _make_dram_bad(
    r["cores"], r["mode"], r["dt"], r["rows_2d"], r["cols_2d"],
    r["pitch_cols"], r["trips"], r["depth"], r["face_r"],
  )
  dt = _DT[r["dt"]]
  sh = (r["cores"], 4, r["rows_2d"], r["pitch_cols"], r["face_r"], 16)
  return k, [b.Buffer(sh, dt), b.Buffer(sh, dt)], {}


def proc_dram_bad_groups(seed=906, count=200):
  rng = Random(seed)
  for gid in range(1, count + 1):
    dt = rng.choice(["f32", "bf16", "f16", "fp8", "bfp8"])
    face_r = rng.choice([1, 2, 4, 16, 16]) if dt != "bfp8" else 16
    cores = rng.choice([1, 16, 64, 140, 140])
    rows_2d = rng.choice([2, 4, 8])
    cols_2d = rng.choice([1, 2, 4])
    pitch_cols = cols_2d + rng.choice([2, 4, 8])
    trips = rng.choice([4, 16, 32, 64])
    rows = []
    for mode in rng.sample(["read_2d", "write_2d", "rmw_2d", "tiny_1face_storm", "write_heavy"], 3):
      for dp in ([1, 3] if mode != "tiny_1face_storm" else [1]):
        if mode == "rmw_2d" and rows_2d * cols_2d > 8: continue
        if mode == "rmw_2d" and dt == "bfp8": continue
        row = dict(
          suite="proc_dram_bad", seed=seed, group=gid, cores=cores, mode=mode, dt=dt,
          rows_2d=rows_2d, cols_2d=cols_2d, pitch_cols=pitch_cols, trips=trips,
          depth=dp, face_r=face_r, variant=f"{mode}_d{dp}",
        )
        try:
          k, args, kw = _dram_bad_params(row)
          k.lower(*args, **kw, to="emit")
          rows.append(row)
        except Exception:
          continue
    if rows:
      yield rows


# =============================================================================
# 7. proc_eth_2card: 2-card 2x400G Ethernet good bulk vs awful ping-pong + overlapped compute
# =============================================================================

@cache
def _make_eth_2card(cores, dt_name, faces, face_r, rounds, mode, pack_flag, depth):
  dt = _DT[dt_name]

  @b.kernel(cores=cores)
  def k_eth(g, x, w):
    out = g.dram((cores, faces, face_r, 16), dt)
    if mode == "bulk":
      loc = x[g.core.id].read(depth=depth)
      peer = loc.exchange()
      out[g.core.id] = _apply_pack(loc + peer, dt, pack_flag)
    elif mode == "pingpong_bad":
      # Terrible: multiple tiny serial exchange rounds in a loop!
      loc = x[g.core.id].read(depth=depth)
      acc = b.zeros((faces, face_r, 16))
      for _, st in g.loop(rounds, carry=dict(acc=acc)):
        peer = loc.exchange()
        st.next(acc=st.acc + peer)
      out[g.core.id] = _apply_pack(st.acc, dt, pack_flag)
    elif mode == "eth_with_sfpu":
      loc = x[g.core.id].read(depth=depth)
      peer = loc.exchange()
      out[g.core.id] = _apply_pack((loc + peer).silu(), dt, pack_flag)
    else:
      # eth_gemv_overlap: GEMV + exchange allreduce + pack flag
      loc = x[g.core.id].read(depth=depth)
      wt = w[g.core.id].read(depth=depth)
      acc = b.zeros((faces, face_r, 16))
      for k, st in g.loop(rounds, carry=dict(acc=acc)):
        st.next(acc=st.acc + loc[0].matmul(wt[k], fidelity=2))
      p_l1 = st.acc.pack(dt)
      peer = p_l1.exchange()
      out[g.core.id] = _apply_pack(p_l1 + peer, dt, pack_flag)
    return out
  return k_eth


def _eth_2card_params(r):
  k = _make_eth_2card(
    r["cores"], r["dt"], r["faces"], r["face_r"], r["rounds"], r["mode"], r["pack_flag"], r["depth"],
  )
  dt = _DT[r["dt"]]
  x = b.Buffer((r["cores"], r["faces"], r["face_r"], 16), dt)
  w = b.Buffer((r["cores"], r["rounds"], r["faces"], 16, 16), dtypes.bf16)
  return k, [x, w], {}


def proc_eth_2card_groups(seed=907, count=90):
  rng = Random(seed)
  for gid in range(1, count + 1):
    dt = rng.choice(["bf16", "f32", "f16"])
    face_r = rng.choice([1, 4, 16, 16])
    faces = rng.choice([1, 2, 4])
    cores = rng.choice([1, 10, 40, 100, 140, 140])
    rounds = rng.choice([2, 4, 8, 12])
    pf = rng.choice(["none", "relu0", "relu6"])
    rows = []
    for mode in ("bulk", "pingpong_bad", "eth_with_sfpu", "eth_gemv_overlap"):
      if mode == "eth_gemv_overlap" and faces > 2: continue
      row = dict(
        suite="proc_eth_2card", seed=seed, group=gid, cores=cores, dt=dt, faces=faces,
        face_r=face_r, rounds=rounds, mode=mode, pack_flag=pf, depth=rng.choice([1, 2]),
        multi_card=True, variant=f"eth_{mode}_r{rounds}",
      )
      try:
        k, args, kw = _eth_2card_params(row)
        k.lower(*args, **kw, to="emit")
        rows.append(row)
      except Exception:
        continue
    if rows:
      yield rows


# =============================================================================
# Dispatch & Collector
# =============================================================================

_DISPATCH = {
  "proc_matmul": _matmul_params,
  "proc_pack_flags": _pack_flags_params,
  "proc_mcast_ring": _mcast_ring_params,
  "proc_scalar_skew": _scalar_skew_params,
  "proc_sfpu_comp": _sfpu_comp_params,
  "proc_dram_bad": _dram_bad_params,
  "proc_eth_2card": _eth_2card_params,
}


def params(r: dict):
  return _DISPATCH[r["suite"]](r)


def lower(r: dict):
  k, args, kw = params(r)
  return k.lower(*args, **kw, to="place")


def all_groups(suites=SUITES, *, scale: float = 1.0):
  gens = {
    "proc_matmul": lambda: proc_matmul_groups(count=max(1, int(260 * scale))),
    "proc_pack_flags": lambda: proc_pack_flags_groups(count=max(1, int(260 * scale))),
    "proc_mcast_ring": lambda: proc_mcast_ring_groups(count=max(1, int(240 * scale))),
    "proc_scalar_skew": lambda: proc_scalar_skew_groups(count=max(1, int(240 * scale))),
    "proc_sfpu_comp": lambda: proc_sfpu_comp_groups(count=max(1, int(240 * scale))),
    "proc_dram_bad": lambda: proc_dram_bad_groups(count=max(1, int(200 * scale))),
    "proc_eth_2card": lambda: proc_eth_2card_groups(count=max(1, int(90 * scale))),
  }
  for s in suites:
    yield from gens[s]()


def collect(out_path: str, suites=SUITES, *, scale: float = 1.0):
  assert not VIZ
  t0 = time.perf_counter()
  groups = list(all_groups(suites, scale=scale))
  single = [g for g in groups if not g[0].get("multi_card")]
  multi = [g for g in groups if g[0].get("multi_card")]
  print(f"generated {len(single)} single-card groups + {len(multi)} 2-card groups in {time.perf_counter()-t0:.1f}s", flush=True)

  out_rows = []
  # Single-card collection on Card 0
  if single:
    card = b.runtime.Card(0)
    assert len(card.workers) == 140
    arenas = [card.alloc_dram((256 if i == 1 else 128 if i < 6 else 64) << 20) for i in range(7)]
    chunk_f = np.full(1 << 20, 0.25, dtype=np.float32)
    chunk_i = (np.arange(1 << 20, dtype=np.int32) % 16).astype(np.int32)
    for idx, a in enumerate(arenas):
      for off in range(0, 16 << 20, 4 << 20):
        card.copy_host(True, a.addr + off, chunk_f if idx < 6 else chunk_i)
    arena_addrs = {a.addr for a in arenas}
    t1 = time.perf_counter()
    done = errs = 0
    try:
      for gi, grp in enumerate(single):
        for r in grp:
          try:
            k, args, kw = params(r)
            bound, owned = [], []
            for i, a in enumerate(args):
              if isinstance(a, b.Buffer) and a.space.name == "LOCAL":
                cores = r["cores"]
                if a.dtype in (dtypes.i32, dtypes.u32):
                  buf = b.Buffer.from_numpy(np.zeros(a.shape, np.int32), a.dtype, layout=a.layout, device=card, l1=True, cores=cores)
                elif a.dtype in (dtypes.bfp8, dtypes.bfp4, dtypes.fp8e4m3):
                  buf = b.Buffer.l1(a, device=card, cores=cores)
                elif a.dtype is dtypes.f16:
                  buf = b.Buffer.from_numpy(np.full(a.shape, 0.25, np.float16), a.dtype, layout=a.layout, device=card, l1=True, cores=cores)
                else:
                  buf = b.Buffer.from_numpy(np.full(a.shape, 0.25, np.float32), a.dtype, layout=a.layout, device=card, l1=True, cores=cores)
                bound.append(buf); owned.append(buf)
              elif isinstance(a, b.Buffer):
                src = arenas[6] if a.dtype in (dtypes.i32, dtypes.u32) else arenas[i % 6]
                if a.nbytes > src.nbytes: src = arenas[1]
                bound.append(a.replace(mem=src.view(0, a.nbytes)))
              else:
                bound.append(a)
            q = b.Queue()
            y = k.enqueue(q, *bound, **kw, timed=True)
            cg = q.compile()
            ts = []
            for j in range(10):
              cg.run(wait=True)
              if j >= 3: ts.append(int(round(cg.timings_us()[0][1] * WALL_CLOCK_HZ)))
            for o in (y if isinstance(y, tuple) else (y,)):
              if o is not None and o.mem is not None and o.mem.addr not in arena_addrs: o.free()
            for buf in owned: buf.free()
            out_rows.append(dict(**r, cycles=ts))
            done += 1
          except Exception as e:
            errs += 1
            if errs <= 10:
              print(f"  [skip {r['suite']}/{r['variant']}] {e}", flush=True)
        if (gi + 1) % 200 == 0:
          print(f"  single {gi+1}/{len(single)} groups, {done} timed, {errs} skipped ({time.perf_counter()-t1:.1f}s)", flush=True)
    finally:
      for a in arenas: a.free()
      card.close()
    print(f"DONE single: {done} timed, {errs} skipped in {time.perf_counter()-t1:.1f}s", flush=True)

  # 2-card Ethernet collection on Cards 0 + 1
  if multi:
    cluster = b.runtime.get_cluster()
    c0, c1 = cluster.cards[:2]
    a0 = [c0.alloc_dram(64 << 20) for _ in range(3)]
    a1 = [c1.alloc_dram(64 << 20) for _ in range(3)]
    chunk_f = np.full(1 << 20, 0.25, dtype=np.float32)
    for ar, card in ((a0, c0), (a1, c1)):
      for x in ar: card.copy_host(True, x.addr, chunk_f)
    arena_addrs = {x.addr for x in (*a0, *a1)}
    t2 = time.perf_counter()
    done_m = errs_m = 0
    try:
      for grp in multi:
        for r in grp:
          try:
            k, args, kw = params(r)
            cg = b.Queue(cluster)
            outs = []
            for ar in (a0, a1):
              bound = [a.replace(mem=ar[i % 3].view(0, a.nbytes)) if isinstance(a, b.Buffer) else a for i, a in enumerate(args)]
              y = k.enqueue(cg, *bound, **kw, timed=True)
              outs.extend(y if isinstance(y, tuple) else (y,))
            batch = cg.compile()
            ts = []
            for j in range(10):
              batch.run(wait=True)
              if j >= 3: ts.append(int(round(batch.timings_us()[0][1] * WALL_CLOCK_HZ)))
            for o in outs:
              if o is not None and o.mem is not None and o.mem.addr not in arena_addrs: o.free()
            out_rows.append(dict(**r, cycles=ts))
            done_m += 1
          except Exception as e:
            errs_m += 1
            if errs_m <= 10:
              print(f"  [skip eth {r['variant']}] {e}", flush=True)
    finally:
      for x in (*a0, *a1): x.free()
    print(f"DONE multi: {done_m} timed, {errs_m} skipped in {time.perf_counter()-t2:.1f}s", flush=True)

  p = Path(out_path)
  tmp = p.with_suffix(".tmp.gz") if p.suffix == ".gz" else p.with_suffix(".tmp")
  opener = gzip.open if p.suffix == ".gz" else open
  with opener(tmp, "wt") as f:
    for r in out_rows:
      f.write(json.dumps(r) + "\n")
  os.replace(tmp, p)
  print(f"WROTE {len(out_rows)} rows -> {p}", flush=True)


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("output", nargs="?")
  ap.add_argument("--suites", nargs="+", default=list(SUITES))
  ap.add_argument("--scale", type=float, default=1.0)
  ap.add_argument("--dry-run", action="store_true")
  args = ap.parse_args()
  if args.dry_run:
    from tinybh.sim.graph import encode
    counts = {}
    for grp in all_groups(args.suites, scale=args.scale):
      for r in grp:
        enc = encode(lower(r), params=r.get("params") or None)
        assert np.isfinite(enc[0]).all() and np.isfinite(enc[5]).all()
        counts[r["suite"]] = counts.get(r["suite"], 0) + 1
    print(f"dry-run OK: total={sum(counts.values())} per_suite={counts}", flush=True)
  else:
    collect(args.output, args.suites, scale=args.scale)
