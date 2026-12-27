from __future__ import annotations

import argparse
import hashlib
import json
from functools import cache
from random import Random

import numpy as np

import tinybh as b
from tinybh import dtypes
from tinybh.runtime.abi import WALL_CLOCK_HZ
from tinybh.runtime.sys import visible_cards

_DT = {"f32": dtypes.f32, "bf16": dtypes.bf16, "bfp8": dtypes.bfp8, "f16": dtypes.f16}


# =============================================================================
# Suite 1: Parameterized GEMM / FPU (bf16, bfp8, f32, fidelity 1..4, mcast, L1 acc)
# =============================================================================


@cache
def _make_gemm(cores, bm, bn, in_a, in_b, out_dt, phases, t_b, epilogue, l1_acc, route, stages, slab):
  dt_o = _DT[out_dt]
  # P150 workers are column-major with 10 rows per column (col 13 has 8 rows for cores=138).
  if cores == 1:
    gc, gr = 1, 1
  elif cores == 138:
    gc, gr = 14, 10
  else:
    assert cores % 10 == 0, cores
    gc, gr = cores // 10, 10

  @b.kernel(cores=cores)
  def gemm_bench(graph, A, B):
    # A: (mb, kt, bm), B: (nb, kt, bn)
    mb, kt, _ = A.tiles
    nb = B.tiles[0]
    out = graph.dram((mb, nb, bm, bn, 16, 16), dt_o)
    m_waves = (mb + gr - 1) // gr
    n_waves = (nb + gc - 1) // gc
    exact = (mb % gr == 0) and (nb % gc == 0)

    if route == "direct" or cores == 1:
      row_g, col_g = None, None
    elif route == "mcast_01":
      w_row = (graph.core.y < 8).where(14, 13) if cores == 138 else gc
      h_col = (graph.core.x < 13).where(10, 8) if cores == 138 else gr
      row_g = graph.rect(0, graph.core.y, w_row, 1, root=(graph.core.y % w_row, graph.core.y), noc=0)
      col_g = graph.rect(graph.core.x, 0, 1, h_col, root=(graph.core.x, (graph.core.x + 1) % h_col), noc=1)
    elif route == "mcast_10":
      w_row = (graph.core.y < 8).where(14, 13) if cores == 138 else gc
      h_col = (graph.core.x < 13).where(10, 8) if cores == 138 else gr
      row_g = graph.rect(0, graph.core.y, w_row, 1, root=(graph.core.y % w_row, graph.core.y), noc=1)
      col_g = graph.rect(graph.core.x, 0, 1, h_col, root=(graph.core.x, (graph.core.x + 1) % h_col), noc=0)
    else:  # mcast_bad: all leaders concentrated on x=0 / y=0
      w_row = (graph.core.y < 8).where(14, 13) if cores == 138 else gc
      h_col = (graph.core.x < 13).where(10, 8) if cores == 138 else gr
      row_g = graph.rect(0, graph.core.y, w_row, 1, root=(0, graph.core.y), noc=0)
      col_g = graph.rect(graph.core.x, 0, 1, h_col, root=(graph.core.x, 0), noc=1)

    for wi in graph.loop(m_waves):
      for wj in graph.loop(n_waves):
        m_raw = wi * gr + (0 if gr == 1 else graph.core.y)
        n_raw = wj * gc + (0 if gc == 1 else graph.core.x)
        m = m_raw if exact else (m_raw < mb).where(m_raw, 0)
        n = n_raw if exact else (n_raw < nb).where(n_raw, 0)
        active = (m_raw < mb) & (n_raw < nb)

        if l1_acc and kt >= slab * 2 and kt % slab == 0:
          res_l1 = graph.l1((bm, bn, 16, 16), dt_o)
          for s in graph.loop(kt // slab):
            s0 = s * slab
            a_s = (A[m, s0 : s0 + slab].multicast(depth=stages, to=row_g) if row_g else A[m, s0 : s0 + slab].read(depth=stages))
            b_s = (B[n, s0 : s0 + slab].multicast(depth=stages, to=col_g) if col_g else B[n, s0 : s0 + slab].read(depth=stages))
            acc = b.zeros((bm, bn, 16, 16))
            for k, state in graph.loop(slab, carry=dict(acc=acc)): state.next(acc=state.acc + a_s[k].matmul(b_s[k], T=t_b, fidelity=phases))
            acc = state.acc
            acc.pack(to=res_l1, add=s > 0)

          if epilogue == "silu":
            res_l1 = res_l1.silu().pack(dtype=dt_o)
          elif epilogue == "relu":
            res_l1 = res_l1.pack(dtype=dt_o, relu=True)
        else:
          acc = b.zeros((bm, bn, 16, 16))
          for k, state in graph.loop(kt, carry=dict(acc=acc)):
            acc = state.acc
            a_l1 = (A[m, k].multicast(depth=stages, to=row_g) if row_g else A[m, k].read(depth=stages))
            b_l1 = (B[n, k].multicast(depth=stages, to=col_g) if col_g else B[n, k].read(depth=stages))
            acc = acc + a_l1.matmul(b_l1, T=t_b, fidelity=phases)
            state.next(acc=acc)
          acc = state.acc
          if epilogue == "silu":
            acc = acc.silu()
          res_l1 = acc.pack(dtype=dt_o, relu=(epilogue == "relu"))

        if exact:
          out[m, n] = res_l1
        else:
          with graph.when(active):
            out[m, n] = res_l1
    return out

  return gemm_bench


def _gemm_params(r):
  k = _make_gemm(
    r["cores"], r["bm"], r["bn"], r["in_a"], r["in_b"], r["out_dt"],
    r["phases"], r["t_b"], r["epilogue"], r["l1_acc"], r["route"], r["stages"], r["slab"],
  )
  A = b.Buffer((r["mb"], r["kt"], r["bm"], 16, 16), _DT[r["in_a"]])
  B = b.Buffer((r["nb"], r["kt"], r["bn"], 16, 16), _DT[r["in_b"]])
  return k, [A, B], {}


def gemm_groups(seed=101, count=90):
  rng = Random(seed)
  seen = set()
  while len(seen) < count:
    cores = rng.choice([1, 20, 40, 80, 138, 138, 138, 138])
    bm, bn = rng.choice([(1, 1), (2, 2), (2, 4), (4, 2), (4, 4), (4, 4)])
    if cores == 1:
      mb, nb = rng.choice([1, 2, 4]), rng.choice([1, 2, 4])
    elif cores == 20:
      mb, nb = rng.choice([10, 20]), rng.choice([2, 4])
    elif cores == 40:
      mb, nb = rng.choice([10, 20]), rng.choice([4, 8])
    elif cores == 80:
      mb, nb = rng.choice([10, 20]), rng.choice([8, 16])
    else:
      mb = rng.choice([10, 14, 20, 28])
      nb = rng.choice([10, 14, 20, 28])
    kt = rng.choice([8, 16, 24, 32, 48, 64])
    in_a, in_b = rng.choice([
      ("bf16", "bf16"), ("bf16", "bf16"), ("bf16", "bfp8"), ("bf16", "bfp8"), ("f32", "f32"),
    ])
    out_dt = rng.choice(["bf16", "f32"])
    phases = rng.choice([1, 2, 3, 4])
    t_b = False if in_b == "bfp8" else bool(rng.getrandbits(1))
    epilogue = rng.choice(["none", "none", "relu", "silu"])
    key = (cores, bm, bn, mb, nb, kt, in_a, in_b, out_dt, phases, t_b, epilogue)
    if key in seen:
      continue
    # Build matched schedule variants (same exact math, different routing/stages/l1_acc/slab).
    routes = ["direct"] if cores == 1 else ["direct", "mcast_01", "mcast_10", "mcast_bad"]
    cands = []
    for route in routes:
      cands.append((False, route, 1, 8))
      cands.append((False, route, rng.choice([2, 3, 4]), 8))
    if kt >= 16 and kt % 8 == 0 and bm * bn <= 16:
      slab = 8 if kt <= 32 else 16
      if kt % slab == 0 and kt >= 2 * slab:
        cands.append((True, "mcast_01" if cores > 1 else "direct", 2, slab))
        cands.append((True, "direct", 2, slab))
    rng.shuffle(cands)
    valid_rows = []
    for l1_acc, route, stages, slab in cands[:6]:
      row = dict(
        suite="gemm", seed=seed, group=len(seen) + 1, cores=cores,
        bm=bm, bn=bn, mb=mb, nb=nb, kt=kt, in_a=in_a, in_b=in_b, out_dt=out_dt,
        phases=phases, t_b=t_b, epilogue=epilogue, l1_acc=l1_acc, route=route,
        stages=stages, slab=slab, variant=f"{route}_acc{int(l1_acc)}_s{slab}",
      )
      try:
        k, args, kw = _gemm_params(row)
        k.lower(*args, **kw, to="emit")
        valid_rows.append(row)
      except Exception:
        continue
    if len(valid_rows) >= 2:
      seen.add(key)
      yield valid_rows


# =============================================================================
# Suite 1b: 2D Outer-Blocked Slab GEMM (rm x rn reuse, folded 16x8 / 8x16 grids)
# =============================================================================


@cache
def _make_gemm_slab(cores, in_b, out_dt, rm, rn, slab, folded, phases, a_st, b_st, noc_swap):
  dt_o = _DT[out_dt]

  @b.kernel(cores=cores)
  def gemm_slab_bench(graph, A, B):
    # A: (mb, 4, kt), B: (nb, kt, 4)
    mb, _, kt = A.tiles
    nb = B.tiles[0]
    out = graph.dram((mb, 4, nb, 4, 16, 16), dt_o)
    m_blks, n_blks = mb // rm, nb // rn
    noc_r, noc_c = (1, 0) if noc_swap else (0, 1)

    if folded == 0:
      gc, gr = (13, 10) if cores == 130 else (cores // 10, 10)
      m_waves = (m_blks + gr - 1) // gr
      n_waves = (n_blks + gc - 1) // gc
      row = graph.rect(0, graph.core.y, gc, 1, root=(graph.core.y % gc, graph.core.y), noc=noc_r)
      col = graph.rect(graph.core.x, 0, 1, gr, root=(graph.core.x, (graph.core.x + 1) % gr), noc=noc_c)
      exact = (m_blks % gr == 0) and (n_blks % gc == 0)

      def coords(wi, wj):
        mr = (wi * gr + graph.core.y) * rm
        nr = (wj * gc + graph.core.x) * rn
        if exact:
          return mr, nr, 1
        return (mr < mb).where(mr, 0), (nr < nb).where(nr, 0), (mr < mb) & (nr < nb)
    elif folded == 1:
      # 16x8 folded grid on 138 workers
      m_waves, n_waves = (m_blks + 15) // 16, (n_blks + 7) // 8
      in_l = graph.core.x < 8
      in_r = (graph.core.x >= 8) & (graph.core.y < 8)
      in_g = in_l | in_r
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
      exact = False

      def coords(wi, wj):
        mr = (16 * wi + in_l.where(graph.core.y, 10 + graph.core.x - 8)) * rm
        nr = (8 * wj + in_l.where(graph.core.x, graph.core.y)) * rn
        return (in_g & (mr < mb)).where(mr, 0), (in_g & (nr < nb)).where(nr, 0), in_g & (mr < mb) & (nr < nb)
    else:
      # 8x16 folded grid on 138 workers
      m_waves, n_waves = (m_blks + 7) // 8, (n_blks + 15) // 16
      in_l = graph.core.x < 8
      in_r = (graph.core.x >= 8) & (graph.core.y < 8)
      in_g = in_l | in_r
      row = graph.rect(
        in_l.where(graph.core.x, in_r.where(8, graph.core.x)), in_l.where(0, graph.core.y),
        in_l.where(1, in_r.where(6, 1)), in_l.where(10, 1),
        root=(in_l.where(graph.core.x, in_r.where(8 + (graph.core.y + 1) % 6, graph.core.x)),
                     in_l.where((graph.core.x + 1) % 10, graph.core.y)),
        noc=noc_r,
      )
      col = graph.rect(
        in_l.where(0, graph.core.x), in_l.where(graph.core.y, in_r.where(0, graph.core.y)),
        in_l.where(8, 1), in_l.where(1, in_r.where(8, 1)),
        root=(in_l.where(graph.core.y % 8, graph.core.x), in_l.where(graph.core.y, in_r.where(graph.core.x - 8, graph.core.y))),
        noc=noc_c,
      )
      exact = False

      def coords(wi, wj):
        mr = (8 * wi + in_l.where(graph.core.x, graph.core.y)) * rm
        nr = (16 * wj + in_l.where(graph.core.y, 10 + graph.core.x - 8)) * rn
        return (in_g & (mr < mb)).where(mr, 0), (in_g & (nr < nb)).where(nr, 0), in_g & (mr < mb) & (nr < nb)

    for wi in graph.loop(m_waves):
      for wj in graph.loop(n_waves):
        m, n, active = coords(wi, wj)

        acc_buf = graph.l1((rm, rn, 4, 4, 16, 16), dt_o)
        for s in graph.loop(kt // slab):
          s0 = s * slab
          right = B[n : n + rn, s0 : s0 + slab].multicast(depth=b_st, to=col)
          for r in graph.loop(rm):
            left = A[m + r, :, s0 : s0 + slab].multicast(depth=a_st, to=row)
            for j in graph.loop(rn):
              acc = b.zeros((4, 4, 16, 16))
              for k, state in graph.loop(slab, carry=dict(acc=acc)): state.next(acc=state.acc + left[:, k].matmul(right[j, k], fidelity=phases))
              acc = state.acc
              acc.pack(to=acc_buf[r, j], add=s > 0)

        def write_out():
          for r in graph.loop(rm):
            for j in graph.loop(rn):
              for ri in graph.loop(4):
                out[m + r, ri, n + j] = acc_buf[r, j, ri]
        if exact:
          write_out()
        else:
          with graph.when(active):
            write_out()
    return out

  return gemm_slab_bench


def _gemm_slab_params(r):
  k = _make_gemm_slab(
    r["cores"], r["in_b"], r["out_dt"], r["rm"], r["rn"], r["slab"],
    r["folded"], r["phases"], r["a_st"], r["b_st"], r["noc_swap"],
  )
  A = b.Buffer((r["mb"], 4, r["kt"], 16, 16), dtypes.bf16)
  B = b.Buffer((r["nb"], r["kt"], 4, 16, 16), _DT[r["in_b"]])
  return k, [A, B], {}


def gemm_slab_groups(seed=151, count=90):
  rng = Random(seed)
  seen = set()
  attempts = 0
  while len(seen) < count and attempts < count * 15:
    attempts += 1
    mb = rng.choice([8, 12, 16, 20, 24, 32, 48, 64])
    nb = rng.choice([8, 12, 16, 20, 24, 32, 48])
    kt = rng.choice([16, 24, 32, 48, 64, 96, 128])
    in_b = rng.choice(["bf16", "bf16", "bfp8"])
    out_dt = rng.choice(["bf16", "f32"])
    phases = rng.choice([1, 2, 3, 4])
    key = (mb, nb, kt, in_b, out_dt, phases)
    if key in seen:
      continue
    cands = []
    for folded in (0, 1, 2):
      cores = 130 if folded == 0 else 138
      for rm, rn in ((1, 1), (2, 1), (1, 2), (2, 2), (3, 1)):
        if mb % rm or nb % rn:
          continue
        for slab in (8, 16):
          if kt % slab:
            continue
          a_st, b_st = rng.choice([(1, 1), (2, 2), (4, 2), (6, 4)])
          cands.append((cores, rm, rn, slab, folded, a_st, b_st, bool(rng.getrandbits(1))))
    rng.shuffle(cands)
    valid_rows = []
    for cores, rm, rn, slab, folded, a_st, b_st, nsw in cands[:6]:
      row = dict(
        suite="gemm_slab", seed=seed, group=len(seen) + 1, cores=cores,
        mb=mb, nb=nb, kt=kt, in_b=in_b, out_dt=out_dt, phases=phases,
        rm=rm, rn=rn, slab=slab, folded=folded, a_st=a_st, b_st=b_st, noc_swap=nsw,
        stages=a_st, variant=f"f{folded}_r{rm}x{rn}_s{slab}_sw{int(nsw)}",
      )
      try:
        k, args, kw = _gemm_slab_params(row)
        k.lower(*args, **kw, to="emit")
        valid_rows.append(row)
      except Exception:
        continue
    if len(valid_rows) >= 2:
      seen.add(key)
      yield valid_rows


# =============================================================================
# Suite 2: Multi-Pass Reductions, Norms, Softmax, Face=1, Transpose, Mixed Dtype
# =============================================================================


@cache
def _make_multipass(cores, kind, in_dt, out_dt, w_face, w_route, stages, cache_x, do_t):
  dt_o = _DT[out_dt]

  @b.kernel(cores=cores)
  def mp_bench(graph, X, W):
    mt, groups, faces = X.tiles
    Y = graph.dram((mt, groups, faces, 16, 16), dt_o)
    wg = None
    if cores == 138 and w_route not in ("direct", "none"):
      wg = graph.core.all.with_root((0, 0), noc=int(w_route[-1]))
    w_l1 = W.multicast(to=wg) if wg else W.read() if w_route == "direct" else None

    for m in graph.shard(mt):
      m = m.clamp(0, mt - 1)
      if cache_x:
        x_buf = X[m].read(depth=stages)

      def read_j(j):
        return x_buf[j] if cache_x else X[m, j].read(depth=stages)

      if kind == "rmsnorm":
        acc = b.zeros((faces, 16, 16))
        for j, state in graph.loop(groups, carry=dict(acc=acc)): state.next(acc=state.acc + read_j(j) * read_j(j))
        acc = state.acc
        red = acc[0].sum(over=b.cols) if faces > 1 else acc.sum(over=b.cols)
        stat_l1 = (red * (1.0 / (groups * 16)) + 1e-5).rsqrt().pack()
        for j in graph.loop(groups):
          v = read_j(j) * stat_l1
          if w_l1 is not None:
            wv = w_l1[j].bcast(row=0) if w_face == 1 else w_l1[j]
            v = v * wv
          y_l1 = v.pack(dtype=dt_o)
          if do_t:
            y_l1 = y_l1.T.pack(dtype=dt_o)
          Y[m, j] = y_l1
      elif kind == "softmax":
        mx = b.full((faces, 16, 16), -1e10)
        for j, state in graph.loop(groups, carry=dict(mx=mx)): state.next(mx=state.mx.maximum(read_j(j)))
        mx = state.mx
        mx_l1 = (mx[0].max(over=b.cols) if faces > 1 else mx.max(over=b.cols)).pack()
        sm = b.zeros((faces, 16, 16))
        for j, state in graph.loop(groups, carry=dict(sm=sm)): state.next(sm=state.sm + (read_j(j) - mx_l1).exp())
        sm = state.sm
        inv_l1 = (sm[0].sum(over=b.cols) if faces > 1 else sm.sum(over=b.cols)).recip().pack()
        for j in graph.loop(groups):
          v = (read_j(j) - mx_l1).exp() * inv_l1
          Y[m, j] = v.pack(dtype=dt_o)
      elif kind == "multi_fold":
        # Multi-accumulator fold + predicate where + log/exp (covers CE / online-softmax patterns!)
        mx, tot = b.full((faces, 16, 16), -1e10), b.zeros((faces, 16, 16))
        for j, state in graph.loop(groups, carry=dict(mx=mx, tot=tot)):
          mx, tot = state.mx, state.tot
          vj = read_j(j)
          hit = (vj > 0.0).where(vj, 0.0)
          mx = mx.maximum(vj)
          tot = tot + hit
          state.next(mx=mx, tot=tot)
        mx, tot = state.mx, state.tot
        m_l1 = (mx[0].max(over=b.cols) if faces > 1 else mx.max(over=b.cols)).pack()
        t_l1 = (tot[0].sum(over=b.cols) if faces > 1 else tot.sum(over=b.cols)).pack()
        s2 = b.zeros((faces, 16, 16))
        for j, state in graph.loop(groups, carry=dict(s2=s2)): state.next(s2=state.s2 + (read_j(j) - m_l1).exp())
        s2 = state.s2
        lse_l1 = (m_l1 + (s2[0].sum(over=b.cols) if faces > 1 else s2.sum(over=b.cols)).log()).pack()
        for j in graph.loop(groups):
          Y[m, j] = (read_j(j) - lse_l1 + t_l1 * 0.01).pack(dtype=dt_o)
      else:  # col_reduce + residual
        acc = b.zeros((faces, 16, 16))
        for j, state in graph.loop(groups, carry=dict(acc=acc)): state.next(acc=state.acc + read_j(j))
        acc = state.acc
        col_l1 = acc.sum(over=b.rows).pack()
        for j in graph.loop(groups):
          v = read_j(j) + col_l1 * 0.0625
          y_l1 = v.pack(dtype=dt_o)
          if do_t:
            y_l1 = y_l1.T.pack(dtype=dt_o)
          Y[m, j] = y_l1
    return Y

  return mp_bench


def _mp_params(r):
  k = _make_multipass(
    r["cores"], r["kind"], r["in_dt"], r["out_dt"], r["w_face"],
    r["w_route"], r["stages"], r["cache_x"], r["do_t"],
  )
  X = b.Buffer((r["mt"], r["groups"], r["faces"], 16, 16), _DT[r["in_dt"]])
  W = b.Buffer((r["groups"], r["faces"], r["w_face"], 16), dtypes.f32)
  return k, [X, W], {}


def multipass_groups(seed=202, count=80):
  rng = Random(seed)
  seen = set()
  while len(seen) < count:
    cores = rng.choice([1, 16, 48, 96, 138, 138, 138])
    # Deliberately include non-multiples of cores for partial shard waves!
    mt = rng.choice([cores, cores * 2, cores * 3, max(cores, int(cores * 1.4)), max(cores, int(cores * 2.6))])
    groups = rng.choice([4, 8, 12, 16, 24, 32])
    faces = rng.choice([1, 2, 4])
    kind = rng.choice(["rmsnorm", "softmax", "multi_fold", "col_reduce"])
    in_dt = rng.choice(["f32", "bf16"])
    out_dt = rng.choice(["f32", "bf16"])
    w_face = rng.choice([1, 16]) if kind == "rmsnorm" else 16
    do_t = bool(rng.getrandbits(1)) if kind != "softmax" else False
    key = (cores, mt, groups, faces, kind, in_dt, out_dt, w_face, do_t)
    if key in seen:
      continue
    w_routes = ["direct", "all0", "all1"] if (cores == 138 and kind == "rmsnorm") else ["direct"]
    cands = []
    for wr in w_routes:
      for cx in (False, True):
        for st in (1, rng.choice([2, 3, 4])):
          cands.append((wr, st, cx))
    rng.shuffle(cands)
    valid_rows = []
    for wr, st, cx in cands[:6]:
      row = dict(
        suite="multipass", seed=seed, group=len(seen) + 1, cores=cores,
        mt=mt, groups=groups, faces=faces, kind=kind, in_dt=in_dt, out_dt=out_dt,
        w_face=w_face, do_t=do_t, w_route=wr, stages=st, cache_x=cx,
        variant=f"{wr}_cx{int(cx)}",
      )
      try:
        k, args, kw = _mp_params(row)
        k.lower(*args, **kw, to="emit")
        valid_rows.append(row)
      except Exception:
        continue
    if len(valid_rows) >= 2:
      seen.add(key)
      yield valid_rows


# =============================================================================
# Suite 3: Collectives (BCAST_L1, SEND, GATHER) & Control Flow (cond / on)
# =============================================================================


@cache
def _make_collective(cores, kind, dt, noc_id, stages, active_pct):
  d = _DT[dt]

  @b.kernel(cores=cores)
  def coll_bench(graph, X):
    _, trips, faces = X.tiles
    Y = graph.dram(X)
    if kind == "bcast_l1":
      w_row = (graph.core.y < 8).where(14, 13) if cores == 138 else (cores // 10)
      grp = graph.rect(0, graph.core.y, w_row, 1, root=(0, graph.core.y), noc=noc_id)
      for i in graph.loop(trips):
        v = X[graph.core.id, i].read(depth=stages).silu().pack(dtype=d)
        bc = (v.multicast(to=grp) if grp else v.read())
        Y[graph.core.id, i] = (bc + 0.25).pack(dtype=d)
    elif kind == "send":
      # Ring along Y within each column (all cores in column-major grid have valid Y neighbors!)
      h_col = (graph.core.x < 13).where(10, 8) if cores == 138 else 10
      ny = (graph.core.y + 1) % h_col
      py = (graph.core.y + h_col - 1) % h_col
      for i in graph.loop(trips):
        loc = X[graph.core.id, i].read(depth=stages)
        peer = loc.send(to=(graph.core.x, ny), source=(graph.core.x, py))
        Y[graph.core.id, i] = (loc + peer).pack(dtype=d)
    elif kind == "gather":
      # Single-root gather into (0, 0) from row 0 (works inside loops!).
      cnt = 13 if cores == 138 else (cores // 10)
      pred = (graph.core.y == 0) & (graph.core.x < cnt)
      for i in graph.loop(trips):
        loc = X[graph.core.id, i].read(depth=stages)
        g = loc.gather(root=(0, 0), at=graph.core.x.clamp(0, cnt - 1), count=cnt, when=pred, root_when=(graph.core.id == 0))
        with graph.when(graph.core.id == 0):
          acc = b.zeros((faces, 16, 16))
          for k, state in graph.loop(cnt, carry=dict(acc=acc)): state.next(acc=state.acc + g[k])
          acc = state.acc
          Y[graph.core.id, i] = acc.pack(dtype=d)
    elif kind == "cond_causal":
      # Triangular causal when(j <= i) inside nested loop
      for i in graph.loop(trips):
        acc = b.zeros((faces, 16, 16))
        for j, state in graph.loop(i + 1, carry=dict(acc=acc)):
          acc = state.acc
          acc = acc + X[graph.core.id, j].read(depth=stages).silu()
          state.next(acc=acc)
        acc = state.acc
        Y[graph.core.id, i] = acc.pack(dtype=d)
    else:  # partial_on: only active_pct% of cores run heavy body
      thresh = max(1, (cores * active_pct) // 100)
      with graph.when(graph.core.id < thresh):
        for i in graph.loop(trips):
          v = X[graph.core.id, i].read(depth=stages)
          Y[graph.core.id, i] = (v.silu() * v + 0.125).pack(dtype=d)
    return Y

  return coll_bench


def _coll_params(r):
  k = _make_collective(r["cores"], r["kind"], r["dt"], r["noc_id"], r["stages"], r["active_pct"])
  X = b.Buffer((r["cores"], r["trips"], r["faces"], 16, 16), _DT[r["dt"]])
  return k, [X], {}


def collective_groups(seed=303, count=70):
  rng = Random(seed)
  seen = set()
  while len(seen) < count:
    kind = rng.choice(["bcast_l1", "send", "gather", "cond_causal", "partial_on"])
    cores = rng.choice([20, 40, 80, 138, 138]) if kind in ("bcast_l1", "send", "gather") else rng.choice([16, 64, 138])
    trips = rng.choice([4, 8, 12, 16]) if kind == "cond_causal" else rng.choice([4, 8, 16, 32])
    faces = rng.choice([1, 2, 4]) if kind != "gather" else rng.choice([1, 2])
    dt = rng.choice(["f32", "bf16"])
    active_pct = rng.choice([25, 50, 75, 100]) if kind == "partial_on" else 100
    key = (kind, cores, trips, faces, dt, active_pct)
    if key in seen:
      continue
    nocs = [0, 1] if kind == "bcast_l1" else [0]
    cands = [(noc, st) for noc in nocs for st in (1, 2, 4)]
    rng.shuffle(cands)
    valid_rows = []
    for noc, st in cands[:5]:
      row = dict(
        suite="collective", seed=seed, group=len(seen) + 1, kind=kind,
        cores=cores, trips=trips, faces=faces, dt=dt, active_pct=active_pct,
        noc_id=noc, stages=st, variant=f"{kind}_noc{noc}",
      )
      try:
        k, args, kw = _coll_params(row)
        k.lower(*args, **kw, to="emit")
        valid_rows.append(row)
      except Exception:
        continue
    if len(valid_rows) >= 2:
      seen.add(key)
      yield valid_rows


# =============================================================================
# Suite 3b: Multi-Dtype Multi-Input/Output Streaming + Dst-Fuse vs L1-Spill
# =============================================================================


@cache
def _make_stream_dtype(cores, in_dt, out_dt, n_in, n_out, chain, spill, stages, do_t):
  dt_o = _DT[out_dt]

  def _body(graph, xs):
    mt, faces = xs[0].tiles
    ys = tuple(graph.dram((mt, faces, 16, 16), dt_o) for _ in range(n_out))
    for idx in graph.shard(mt):
      idx = idx.clamp(0, mt - 1)
      l1s = [x[idx].read(depth=stages) for x in xs]
      v = l1s[0]
      if n_in >= 2:
        v = v + l1s[1]
      for fn in chain:
        if fn == "silu":
          v = v.silu()
        elif fn == "sigmoid":
          v = v.sigmoid()
        elif fn == "exp":
          v = (v * 0.25).exp()
        elif fn == "sq":
          v = v * v
        elif fn == "neg":
          v = -v
      if spill:
        mid = v.pack(dtype=dt_o)
        v = mid.T if do_t else mid
      if n_in >= 3:
        v = v * l1s[2]
      ys[0][idx] = v.pack(dtype=dt_o)
      if n_out >= 2:
        v2 = l1s[-1] * 0.5 + 0.125
        ys[1][idx] = v2.pack(dtype=dt_o)
    return ys[0] if n_out == 1 else tuple(ys)

  if n_in == 1:
    @b.kernel(cores=cores)
    def sd1(graph, x0):
      return _body(graph, (x0,))
    return sd1
  if n_in == 2:
    @b.kernel(cores=cores)
    def sd2(graph, x0, x1):
      return _body(graph, (x0, x1))
    return sd2

  @b.kernel(cores=cores)
  def sd3(graph, x0, x1, x2):
    return _body(graph, (x0, x1, x2))
  return sd3


def _sd_params(r):
  k = _make_stream_dtype(
    r["cores"], r["in_dt"], r["out_dt"], r["n_in"], r["n_out"],
    tuple(r["chain"]), r["spill"], r["stages"], r["do_t"],
  )
  args = [b.Buffer((r["mt"], r["faces"], 16, 16), _DT[r["in_dt"]]) for _ in range(r["n_in"])]
  return k, args, {}


def stream_dtype_groups(seed=353, count=70):
  rng = Random(seed)
  seen = set()
  attempts = 0
  while len(seen) < count and attempts < count * 20:
    attempts += 1
    cores = rng.choice([1, 16, 48, 96, 138, 138, 138])
    mt = rng.choice([cores * 2, cores * 4, cores * 8, cores * 16, cores * 32, int(cores * 3.5), int(cores * 11.3)])
    faces = rng.choice([1, 2, 4, 8])
    in_dt = rng.choice(["bf16", "bf16", "f16", "f32"])
    out_dt = rng.choice(["bf16", "bf16", "f16", "f32"])
    n_in = rng.choice([1, 2, 2, 3])
    n_out = rng.choice([1, 1, 2])
    chain = tuple(rng.choices(["silu", "sigmoid", "exp", "sq", "neg"], k=rng.randint(1, 3)))
    do_t = bool(rng.getrandbits(1))
    key = (cores, mt, faces, in_dt, out_dt, n_in, n_out, chain, do_t)
    if key in seen:
      continue
    cands = [(sp, st) for sp in (False, True) for st in (1, rng.choice([2, 3, 4]))]
    rng.shuffle(cands)
    valid_rows = []
    for sp, st in cands[:5]:
      if do_t and not sp:
        continue
      row = dict(
        suite="stream_dtype", seed=seed, group=len(seen) + 1, cores=cores,
        mt=mt, faces=faces, in_dt=in_dt, out_dt=out_dt, n_in=n_in, n_out=n_out,
        chain=list(chain), do_t=do_t, spill=sp, stages=st, variant=f"sp{int(sp)}_t{int(do_t)}",
      )
      try:
        k, args, kw = _sd_params(row)
        k.lower(*args, **kw, to="emit")
        valid_rows.append(row)
      except Exception:
        continue
    if len(valid_rows) >= 2:
      seen.add(key)
      yield valid_rows


# =============================================================================
# Suite 4: Schedule-Varied Real Llama Kernels (rmsnorm, swiglu_fwd, swiglu_bwd, rope)
# =============================================================================


@cache
def _make_swiglu_fwd_sched(nc, stages):
  @b.kernel(cores=nc)
  def swiglu_fwd_s(graph, gate, up):
    mt, grps, _ = gate.tiles
    out = graph.dram((mt * grps, 4, 16, 16), dtypes.bf16)
    for idx in graph.shard(mt * grps):
      idx = idx.clamp(0, mt * grps - 1)
      m = 0 if mt == 1 else idx // grps
      j = idx if mt == 1 else idx % grps
      gv = gate[m, j].read(depth=stages)
      uv = up[m, j].read(depth=stages)
      out[idx] = (gv.silu() * uv).pack(dtype=dtypes.bf16)
    return out
  return swiglu_fwd_s


@cache
def _make_swiglu_bwd_sched(nc, stages, fused):
  @b.kernel(cores=nc)
  def swiglu_bwd_s(graph, grad, gate, up):
    mt, grps, _ = gate.tiles
    dg = graph.dram((mt * grps, 4, 16, 16), dtypes.bf16)
    du = graph.dram((mt * grps, 4, 16, 16), dtypes.bf16)
    act_t = graph.dram((mt * grps, 4, 16, 16), dtypes.bf16)
    for idx in graph.shard(mt * grps):
      idx = idx.clamp(0, mt * grps - 1)
      m = 0 if mt == 1 else idx // grps
      j = idx if mt == 1 else idx % grps
      dal = grad[m, j].read(depth=stages)
      gl = gate[m, j].read(depth=stages)
      ul = up[m, j].read(depth=stages)
      if fused:
        g_d = gl
        s_d = g_d.sigmoid()
        gs_d = g_d * s_d
        u_d = ul
        da_d = dal
        du[idx] = (da_d * gs_d).pack(dtype=dtypes.bf16)
        dg[idx] = (da_d * u_d * (s_d * (1.0 + g_d * (1.0 - s_d)))).pack(dtype=dtypes.bf16)
        act_l1 = (gs_d * u_d).pack(dtype=dtypes.bf16)
        act_t[idx] = act_l1.T.pack(dtype=dtypes.bf16)
      else:
        s_l1 = gl.sigmoid().pack()
        gs_l1 = (gl * s_l1).pack()
        du[idx] = (dal * gs_l1).pack(dtype=dtypes.bf16)
        sp_l1 = (s_l1 * (1.0 + gl * (1.0 - s_l1))).pack()
        dg[idx] = (dal * ul * sp_l1).pack(dtype=dtypes.bf16)
        act_l1 = (gs_l1 * ul).pack(dtype=dtypes.bf16)
        act_t[idx] = act_l1.T.pack(dtype=dtypes.bf16)
    return dg, du, act_t
  return swiglu_bwd_s


@cache
def _make_rms_sched(nc, stages, g_route, save_t):
  @b.kernel(cores=nc)
  def rms_s(graph, x, gamma, *, eps):
    mt, groups, _ = x.tiles
    y = graph.dram((mt, groups, 4, 16, 16), dtypes.bf16)
    scales = graph.dram((mt, 16, 16), dtypes.f32)
    saved = graph.dram((mt, groups, 4, 16, 16), dtypes.bf16) if save_t else None
    grp = None if g_route == "direct" else graph.core.all.with_root((0, 0), noc=int(g_route[-1]))
    g = (gamma.multicast(to=grp) if grp else gamma.read())
    inv_d = 1.0 / (groups * 64)
    for m in graph.shard(mt):
      m = m.clamp(0, mt - 1)
      act = x[m].read(depth=stages)
      ss4 = b.zeros((4, 16, 16))
      for j, state in graph.loop(groups, carry=dict(ss4=ss4)): state.next(ss4=state.ss4 + act[j] * act[j])
      ss4 = state.ss4
      ss = (ss4[0] + ss4[1] + ss4[2] + ss4[3]).sum(over=b.cols)
      rstd = (ss * inv_d + eps).rsqrt()
      rs_l1 = rstd.pack()
      scales[m] = rs_l1
      for j in graph.loop(groups):
        yv = act[j] * rs_l1 * g[j].bcast(row=0)
        y_l1 = yv.pack(dtype=dtypes.bf16)
        y[m, j] = y_l1
        if save_t:
          saved[m, j] = y_l1.T.pack(dtype=dtypes.bf16)
    return (y, scales, saved) if save_t else (y, scales)
  return rms_s


def _llama_sched_params(r):
  op, n, g = r["op"], r["n"], r["g"]
  if op == "swiglu_fwd":
    return _make_swiglu_fwd_sched(min(138, n * g), r["stages"]), [b.Buffer((n, g, 4, 16, 16), dtypes.bf16)] * 2, {}
  if op == "swiglu_bwd":
    return _make_swiglu_bwd_sched(min(138, n * g), r["stages"], r["fused"]), [b.Buffer((n, g, 4, 16, 16), dtypes.bf16)] * 3, {}
  return (
    _make_rms_sched(min(138, n), r["stages"], r["g_route"], op == "rms_saved").specialize(eps=1e-5),
    [b.Buffer((n, g, 4, 16, 16), dtypes.f32), b.Buffer((g, 4, 1, 16), dtypes.f32)],
    {},
  )


def llama_sched_groups():
  gid = 0
  for op in ("swiglu_fwd", "swiglu_bwd"):
    for n, g in ((64, 32), (128, 64), (256, 64), (384, 96), (512, 128), (192, 48), (320, 80), (448, 128)):
      gid += 1
      rows = []
      for st in (1, 2, 3, 4):
        for fused in ((False, True) if op == "swiglu_bwd" else (False,)):
          row = dict(suite="llama_sched", seed=404, group=gid, op=op, n=n, g=g, stages=st, fused=fused,
                     variant=f"{op}_f{int(fused)}")
          try:
            k, args, kw = _llama_sched_params(row)
            k.lower(*args, **kw, to="emit")
            rows.append(row)
          except Exception:
            continue
      if len(rows) >= 2:
        yield rows
  for op in ("rms", "rms_saved"):
    for n, g in ((138, 16), (256, 32), (384, 32), (512, 32), (512, 48), (276, 24), (414, 32), (300, 16)):
      gid += 1
      rows = []
      for gr in ("direct", "all0", "all1"):
        for st in (1, 2, 3):
          row = dict(suite="llama_sched", seed=404, group=gid, op=op, n=n, g=g, stages=st, g_route=gr,
                     variant=f"{op}_{gr}")
          try:
            k, args, kw = _llama_sched_params(row)
            k.lower(*args, **kw, to="emit")
            rows.append(row)
          except Exception:
            continue
      if len(rows) >= 2:
        yield rows


# =============================================================================
# Suite 5: STRICTLY HELD-OUT Real Llama Kernels (NEVER in training!)
# =============================================================================


def _llama_unseen_params(r):
  from examples import train_llama3 as t
  op = r["op"]
  if op == "rmsnorm_bwd_dx":
    n, g = r["n"], r["g"]
    k = b.kernel(t.rmsnorm_bwd_dx, cores=min(138, n), for_gemm=r["for_gemm"])
    args = [
      b.Buffer((n, g, 4, 16, 16), dtypes.f32),
      b.Buffer((n, g, 4, 16, 16), dtypes.f32),
      b.Buffer((n, 16, 16), dtypes.f32),
      b.Buffer((g, 4, 1, 16), dtypes.f32),
    ]
    return k, args, {}
  if op == "attn_fwd":
    bs, st, hq, hkv, hdt = r["bs"], r["st"], r["hq"], r["hkv"], r["hdt"]
    k = b.kernel(t.attn_fwd, cores=min(138, bs * hq), phases=r["phases"])
    args = [
      b.Buffer((bs, st, hq, hdt, 16, 16), dtypes.bf16),
      b.Buffer((bs, st, hkv, hdt, 16, 16), dtypes.bf16),
      b.Buffer((bs, st, hkv, hdt, 16, 16), dtypes.bf16),
    ]
    return k, args, {}
  if op == "attn_bwd_dq":
    bs, st, hq, hkv, hdt = r["bs"], r["st"], r["hq"], r["hkv"], r["hdt"]
    k = b.kernel(t.attn_bwd_dq, cores=min(138, bs * hq), phases=r["phases"])
    args = [
      b.Buffer((bs, st, hq, hdt, 16, 16), dtypes.bf16),
      b.Buffer((bs, st, hkv, hdt, 16, 16), dtypes.bf16),
      b.Buffer((bs, st, hkv, hdt, 16, 16), dtypes.bf16),
      b.Buffer((bs, st, hq, hdt, 16, 16), dtypes.bf16),
      b.Buffer((bs, st, hq, hdt, 16, 16), dtypes.bf16),
      b.Buffer((bs, st, hq, 16, 16), dtypes.f32),
    ]
    return k, args, {}
  if op == "ce_stats_part":
    ct, vs, cnt = r["ct"], r["vs"], r["cnt"]
    k = b.kernel(t.ce_stats_part, cores=min(138, ct * vs), v_splits=vs)
    args = [
      b.Buffer((ct, vs * cnt, 16, 16), dtypes.bf16),
      b.Buffer((ct, 16, 16), dtypes.i32),
    ]
    return k, args, {}
  if op == "ce_stats_merge":
    ct, vs = r["ct"], r["vs"]
    k = b.kernel(t.ce_stats_merge, cores=min(138, ct))
    args = [b.Buffer((ct, vs, 16, 16), dtypes.f32)] * 3
    return k, args, {}
  if op == "llama_gemm_4x4":
    mb, nb, kt = r["mb"], r["nb"], r["kt"]
    folded = r["folded"]
    nc, gc, gr = (130, 13, 10) if folded == 0 else (138, 8, 16) if folded == 1 else (138, 16, 8)
    k = b.kernel(t.gemm_4x4, cores=nc, mb=mb, nb=nb, kt=kt, rm=r["rm"], rn=r["rn"], slab=r["slab"],
                 folded=folded, gc=gc, gr=gr, phases=r["phases"])
    return k, [b.Buffer((mb, 4, kt, 16, 16), dtypes.bf16), b.Buffer((nb, kt, 4, 16, 16), dtypes.bf16)], {}
  raise ValueError(f"unknown unseen op {op}")


def llama_unseen_groups():
  gid = 0
  # 1. rmsnorm_bwd_dx
  for n, g in ((64, 16), (138, 32), (256, 32), (512, 32), (256, 16), (384, 32)):
    for fg in (False, True):
      gid += 1
      yield [dict(suite="llama_unseen", holdout="llama_unseen", seed=505, group=gid,
                  op="rmsnorm_bwd_dx", n=n, g=g, for_gemm=fg)]
  # 2. attn_fwd (causal GQA!)
  for bs, st, hq, hkv, hdt in (
    (1, 16, 8, 2, 2), (2, 16, 16, 4, 2), (4, 32, 16, 4, 2),
    (2, 32, 32, 8, 2), (4, 16, 32, 8, 4), (1, 32, 16, 4, 4),
  ):
    gid += 1
    rows = []
    for ph in (2, 3):
      row = dict(suite="llama_unseen", holdout="llama_unseen", seed=505, group=gid,
                 op="attn_fwd", bs=bs, st=st, hq=hq, hkv=hkv, hdt=hdt, phases=ph, variant=f"ph{ph}")
      try:
        k, args, kw = _llama_unseen_params(row)
        k.lower(*args, **kw, to="emit")
        rows.append(row)
      except Exception:
        continue
    if rows:
      yield rows
  # 3. attn_bwd_dq
  for bs, st, hq, hkv, hdt in ((1, 16, 8, 2, 2), (2, 16, 16, 4, 2), (2, 32, 16, 4, 2), (4, 16, 32, 8, 2)):
    gid += 1
    rows = []
    for ph in (2, 3):
      row = dict(suite="llama_unseen", holdout="llama_unseen", seed=505, group=gid,
                 op="attn_bwd_dq", bs=bs, st=st, hq=hq, hkv=hkv, hdt=hdt, phases=ph, variant=f"ph{ph}")
      try:
        k, args, kw = _llama_unseen_params(row)
        k.lower(*args, **kw, to="emit")
        rows.append(row)
      except Exception:
        continue
    if rows:
      yield rows
  # 4. ce_stats_part & ce_stats_merge
  for ct, vs, cnt in ((32, 4, 16), (64, 4, 32), (64, 8, 16), (128, 4, 32)):
    gid += 1
    yield [dict(suite="llama_unseen", holdout="llama_unseen", seed=505, group=gid,
                op="ce_stats_part", ct=ct, vs=vs, cnt=cnt)]
    gid += 1
    yield [dict(suite="llama_unseen", holdout="llama_unseen", seed=505, group=gid,
                op="ce_stats_merge", ct=ct, vs=vs)]
  # 5. Real Llama GEMM 4x4 with MATCHED schedule variants (folded 0/1/2, rm/rn, slab 8/16)!
  for mb, nb, kt in ((16, 16, 32), (32, 16, 64), (16, 32, 64), (32, 32, 64), (32, 32, 128), (64, 32, 64)):
    gid += 1
    rows = []
    for folded in (0, 1, 2):
      for slab in (8, 16):
        for rm, rn in ((1, 1), (2, 1), (1, 2)):
          if mb % rm or nb % rn:
            continue
          row = dict(suite="llama_unseen", holdout="llama_unseen", seed=505, group=gid,
                     op="llama_gemm_4x4", mb=mb, nb=nb, kt=kt, rm=rm, rn=rn, slab=slab,
                     folded=folded, phases=2, variant=f"f{folded}_r{rm}x{rn}_s{slab}")
          try:
            k, args, kw = _llama_unseen_params(row)
            k.lower(*args, **kw, to="emit")
            rows.append(row)
          except Exception:
            continue
    if len(rows) >= 2:
      yield rows[:6]


# =============================================================================
# Unified Dispatch & Hardware Collector (with Canary Clock Check!)
# =============================================================================


def params(r):
  s = r["suite"]
  if s == "gemm":
    return _gemm_params(r)
  if s == "gemm_slab":
    return _gemm_slab_params(r)
  if s == "multipass":
    return _mp_params(r)
  if s == "collective":
    return _coll_params(r)
  if s == "stream_dtype":
    return _sd_params(r)
  if s == "llama_sched":
    return _llama_sched_params(r)
  if s == "llama_unseen":
    return _llama_unseen_params(r)
  raise ValueError(f"unknown suite {s}")


def lower(r):
  k, args, kw = params(r)
  return k.lower(*args, **kw, to="place")


def all_groups(suites: list[str], gemm_n=140, gemm_slab_n=100, mp_n=140, coll_n=90, sd_n=100):
  if "gemm" in suites:
    yield from gemm_groups(count=gemm_n)
  if "gemm_slab" in suites:
    yield from gemm_slab_groups(count=gemm_slab_n)
  if "multipass" in suites:
    yield from multipass_groups(count=mp_n)
  if "collective" in suites:
    yield from collective_groups(count=coll_n)
  if "stream_dtype" in suites:
    yield from stream_dtype_groups(count=sd_n)
  if "llama_sched" in suites:
    yield from llama_sched_groups()
  if "llama_unseen" in suites:
    yield from llama_unseen_groups()


def _run_canary(card, buf):
  k = _make_swiglu_fwd_sched(138, 2)
  x = b.Buffer((128, 32, 4, 16, 16), dtypes.bf16)
  args = [x.replace(mem=buf.view(0, x.nbytes)), x.replace(mem=buf.view(x.nbytes, x.nbytes))]
  g = b.CommandGraph()
  y = k.enqueue(g, *args, timed=True)
  batch = g.compile()
  ts = []
  for j in range(7):
    batch.run(wait=True)
    if j >= 2:
      ts.append(round(batch.timings_us()[0][1] * WALL_CLOCK_HZ))
  y.free()
  return float(np.median(ts))


def collect(card, out, groups_iter):
  # Pre-allocate 6 reusable DRAM arenas (each 128 MiB -> 768 MiB total, fits easily on P150 32 GiB).
  arenas = [card.alloc_dram(128 << 20) for _ in range(6)]
  # Fill float arenas with safe small values (valid in f32, bf16, and bfp8!).
  chunk_f32 = np.full(1 << 20, 0.25, dtype=np.float32)  # 4 MiB
  chunk_zero = np.zeros(1 << 20, dtype=np.int32)
  for idx, arena in enumerate(arenas):
    # Initialize first 32 MiB of each arena (plenty for all test inputs).
    for off in range(0, 32 << 20, 4 << 20):
      card.copy_host(True, arena.addr + off, chunk_f32 if idx < 5 else chunk_zero)

  canary_base = _run_canary(card, arenas[0])
  print(f"canary baseline: {canary_base:.0f} cycles ({canary_base / WALL_CLOCK_HZ:.1f} us)", flush=True)

  total_runs = 0
  try:
    for gi, rows in enumerate(groups_iter):
      if gi > 0 and gi % 40 == 0:
        c_now = _run_canary(card, arenas[0])
        drift = 100.0 * (c_now / canary_base - 1.0)
        print(f"  [group {gi}, runs {total_runs}] canary={c_now:.0f} ({drift:+.2f}%)", flush=True)

      ref_digest = None
      for r in rows:
        k, args, kw = params(r)
        bound = []
        for ai, a in enumerate(args):
          src_arena = arenas[5] if a.dtype in (dtypes.i32, dtypes.u32) else arenas[ai % 5]
          assert a.nbytes <= src_arena.nbytes, (r, a.nbytes)
          bound.append(a.replace(mem=src_arena.view(0, a.nbytes)))

        g = b.CommandGraph()
        y = k.enqueue(g, *bound, **kw, timed=True)
        batch = g.compile()
        ts = []
        for j in range(10):
          batch.run(wait=True)
          if j >= 3:
            ts.append(round(batch.timings_us()[0][1] * WALL_CLOCK_HZ))
        outs = y if isinstance(y, tuple) else (y,)
        # Verify byte-exact match across matched schedules for small/medium outputs (avoid slow gen3 x1 readback on huge buffers).
        out_bytes = sum(o.nbytes for o in outs)
        if out_bytes <= (4 << 20) and (r["suite"] in ("multipass", "llama_sched") or (r["suite"] == "gemm" and not r.get("l1_acc"))):
          h = hashlib.sha256()
          for o in outs:
            h.update(o.numpy(raw=True))
          digest = h.hexdigest()
          if r["suite"] == "llama_sched" and r.get("fused"):
            pass  # Dst-fused vs L1-bf16-spilled may differ in rounding
          elif ref_digest is None:
            ref_digest = digest
          elif r["suite"] == "gemm" and digest != ref_digest:
            raise AssertionError(f"GEMM hash mismatch: {r}")
        for o in outs:
          o.free()

        print(json.dumps(dict(**r, cycles=ts)), file=out, flush=True)
        total_runs += 1
  finally:
    for a in arenas:
      a.free()
  print(f"DONE: collected {total_runs} runs", flush=True)


if __name__ == "__main__":
  ap = argparse.ArgumentParser()
  ap.add_argument("output")
  ap.add_argument("--suites", nargs="+", default=["gemm", "gemm_slab", "multipass", "collective", "stream_dtype", "llama_sched", "llama_unseen"])
  ap.add_argument("--gemm", type=int, default=140)
  ap.add_argument("--gemm-slab", type=int, default=100)
  ap.add_argument("--multipass", type=int, default=140)
  ap.add_argument("--collective", type=int, default=90)
  ap.add_argument("--stream-dtype", type=int, default=100)
  ap.add_argument("--offline", action="store_true")
  args = ap.parse_args()
  gs = list(all_groups(
    args.suites, gemm_n=args.gemm, gemm_slab_n=args.gemm_slab,
    mp_n=args.multipass, coll_n=args.collective, sd_n=args.stream_dtype,
  ))
  total = sum(len(g) for g in gs)
  print(f"generated {len(gs)} groups, {total} kernels across {args.suites}", flush=True)
  if args.offline:
    from tinybh.sim.graph import encode
    for g in gs:
      for r in g:
        encode(lower(r))
    print("OFFLINE LOWER + ENCODE OK!", flush=True)
  else:
    assert visible_cards()[1] == 1 and not b.VIZ
    with open(args.output, "x") as f:
      card = b.Card(1)
      try:
        assert len(card.workers) == 138
        collect(card, f, gs)
      finally:
        card.close()
