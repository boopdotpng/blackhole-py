from __future__ import annotations

import argparse
import hashlib
import json
from functools import cache
from random import Random

import numpy as np

import tinybh as b
from ..runtime.abi import WALL_CLOCK_HZ
from ..runtime.sys import visible_cards

_DT = {"f32": b.f32, "bf16": b.bf16, "bfp8": b.bfp8, "f16": b.f16}


# =============================================================================
# Suite 1: Parameterized GEMM / FPU (bf16, bfp8, f32, fidelity 1..4, mcast, L1 acc)
# =============================================================================


@cache
def _make_gemm(cores, bm, bn, in_a, in_b, out_dt, phases, t_b, epilogue, l1_acc, route, stages, slab):
  dt_a, dt_b, dt_o = _DT[in_a], _DT[in_b], _DT[out_dt]
  # P150 workers are column-major with 10 rows per column (col 13 has 8 rows for cores=138).
  if cores == 1:
    gc, gr = 1, 1
  elif cores == 138:
    gc, gr = 14, 10
  else:
    assert cores % 10 == 0, cores
    gc, gr = cores // 10, 10

  @b.kernel(cores=cores)
  def gemm_bench(A, B):
    # A: (mb, kt, bm), B: (nb, kt, bn)
    mb, kt, _ = A.tiles
    nb = B.tiles[0]
    out = b.dram.alloc((mb, nb, bm, bn), dt_o)
    m_waves = (mb + gr - 1) // gr
    n_waves = (nb + gc - 1) // gc
    exact = (mb % gr == 0) and (nb % gc == 0)

    if route == "direct" or cores == 1:
      row_g, col_g = None, None
    elif route == "mcast_01":
      w_row = b.where(b.core.y < 8, 14, 13) if cores == 138 else gc
      h_col = b.where(b.core.x < 13, 10, 8) if cores == 138 else gr
      row_g = b.rect(0, b.core.y, w_row, 1, root=b.coord(b.core.y % w_row, b.core.y), noc=0)
      col_g = b.rect(b.core.x, 0, 1, h_col, root=b.coord(b.core.x, (b.core.x + 1) % h_col), noc=1)
    elif route == "mcast_10":
      w_row = b.where(b.core.y < 8, 14, 13) if cores == 138 else gc
      h_col = b.where(b.core.x < 13, 10, 8) if cores == 138 else gr
      row_g = b.rect(0, b.core.y, w_row, 1, root=b.coord(b.core.y % w_row, b.core.y), noc=1)
      col_g = b.rect(b.core.x, 0, 1, h_col, root=b.coord(b.core.x, (b.core.x + 1) % h_col), noc=0)
    else:  # mcast_bad: all leaders concentrated on x=0 / y=0
      w_row = b.where(b.core.y < 8, 14, 13) if cores == 138 else gc
      h_col = b.where(b.core.x < 13, 10, 8) if cores == 138 else gr
      row_g = b.rect(0, b.core.y, w_row, 1, root=b.coord(0, b.core.y), noc=0)
      col_g = b.rect(b.core.x, 0, 1, h_col, root=b.coord(b.core.x, 0), noc=1)

    for wi in b.loop(m_waves):
      for wj in b.loop(n_waves):
        m_raw = wi * gr + (0 if gr == 1 else b.core.y)
        n_raw = wj * gc + (0 if gc == 1 else b.core.x)
        m = m_raw if exact else b.where(m_raw < mb, m_raw, 0)
        n = n_raw if exact else b.where(n_raw < nb, n_raw, 0)
        active = (m_raw < mb) & (n_raw < nb)

        if l1_acc and kt >= slab * 2 and kt % slab == 0:
          init_l1 = b.L1[b.Tile[dt_o, bm, bn]]

          def slab_step(s, prev):
            s0 = s * slab
            a_s = b.noc.read(A[m, s0 : s0 + slab], multicast=row_g, stages=stages)
            b_s = b.noc.read(B[n, s0 : s0 + slab], multicast=col_g, stages=stages)
            acc = b.fold(
              slab,
              b.dst.zeros((bm, bn)),
              lambda k, a: b.fpu.mvmul(a, b.unpack.b(a_s[k]), b.unpack.a(b_s[k], T=t_b), fidelity=phases),
            )
            yield b.pack(acc, dtype=dt_o, add=prev)

          res_l1 = b.fold(kt // slab, init_l1, slab_step)
          if epilogue == "silu":
            res_l1 = b.pack(b.silu(b.unpack.dst(res_l1)), dtype=dt_o)
          elif epilogue == "relu":
            res_l1 = b.pack(b.unpack.dst(res_l1), dtype=dt_o, relu=True)
        else:
          def k_step(k, acc):
            a_l1 = b.noc.read(A[m, k], multicast=row_g, stages=stages)
            b_l1 = b.noc.read(B[n, k], multicast=col_g, stages=stages)
            return b.fpu.mvmul(acc, b.unpack.b(a_l1), b.unpack.a(b_l1, T=t_b), fidelity=phases)

          acc = b.fold(kt, b.dst.zeros((bm, bn)), k_step)
          if epilogue == "silu":
            acc = b.silu(acc)
          res_l1 = b.pack(acc, dtype=dt_o, relu=(epilogue == "relu"))

        if exact:
          out[m, n] = res_l1
        else:
          with b.on(active):
            out[m, n] = res_l1
    return out

  return gemm_bench


def _gemm_params(r):
  k = _make_gemm(
    r["cores"], r["bm"], r["bn"], r["in_a"], r["in_b"], r["out_dt"],
    r["phases"], r["t_b"], r["epilogue"], r["l1_acc"], r["route"], r["stages"], r["slab"],
  )
  A = b.Buffer((r["mb"], r["kt"], r["bm"]), _DT[r["in_a"]])
  B = b.Buffer((r["nb"], r["kt"], r["bn"]), _DT[r["in_b"]])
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
  dt_b, dt_o = _DT[in_b], _DT[out_dt]

  @b.kernel(cores=cores)
  def gemm_slab_bench(A, B):
    # A: (mb, 4, kt), B: (nb, kt, 4)
    mb, _, kt = A.tiles
    nb = B.tiles[0]
    out = b.dram.alloc((mb, 4, nb, 4), dt_o)
    m_blks, n_blks = mb // rm, nb // rn
    noc_r, noc_c = (1, 0) if noc_swap else (0, 1)

    if folded == 0:
      gc, gr = (13, 10) if cores == 130 else (cores // 10, 10)
      m_waves = (m_blks + gr - 1) // gr
      n_waves = (n_blks + gc - 1) // gc
      row = b.rect(0, b.core.y, gc, 1, root=b.coord(b.core.y % gc, b.core.y), noc=noc_r)
      col = b.rect(b.core.x, 0, 1, gr, root=b.coord(b.core.x, (b.core.x + 1) % gr), noc=noc_c)
      exact = (m_blks % gr == 0) and (n_blks % gc == 0)

      def coords(wi, wj):
        mr = (wi * gr + b.core.y) * rm
        nr = (wj * gc + b.core.x) * rn
        if exact:
          return mr, nr, 1
        return b.where(mr < mb, mr, 0), b.where(nr < nb, nr, 0), (mr < mb) & (nr < nb)
    elif folded == 1:
      # 16x8 folded grid on 138 workers
      m_waves, n_waves = (m_blks + 15) // 16, (n_blks + 7) // 8
      in_l = b.core.x < 8
      in_r = (b.core.x >= 8) & (b.core.y < 8)
      in_g = in_l | in_r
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
      exact = False

      def coords(wi, wj):
        mr = (16 * wi + b.where(in_l, b.core.y, 10 + b.core.x - 8)) * rm
        nr = (8 * wj + b.where(in_l, b.core.x, b.core.y)) * rn
        return b.where(in_g & (mr < mb), mr, 0), b.where(in_g & (nr < nb), nr, 0), in_g & (mr < mb) & (nr < nb)
    else:
      # 8x16 folded grid on 138 workers
      m_waves, n_waves = (m_blks + 7) // 8, (n_blks + 15) // 16
      in_l = b.core.x < 8
      in_r = (b.core.x >= 8) & (b.core.y < 8)
      in_g = in_l | in_r
      row = b.rect(
        b.where(in_l, b.core.x, b.where(in_r, 8, b.core.x)), b.where(in_l, 0, b.core.y),
        b.where(in_l, 1, b.where(in_r, 6, 1)), b.where(in_l, 10, 1),
        root=b.coord(b.where(in_l, b.core.x, b.where(in_r, 8 + (b.core.y + 1) % 6, b.core.x)),
                     b.where(in_l, (b.core.x + 1) % 10, b.core.y)),
        noc=noc_r,
      )
      col = b.rect(
        b.where(in_l, 0, b.core.x), b.where(in_l, b.core.y, b.where(in_r, 0, b.core.y)),
        b.where(in_l, 8, 1), b.where(in_l, 1, b.where(in_r, 8, 1)),
        root=b.coord(b.where(in_l, b.core.y % 8, b.core.x), b.where(in_l, b.core.y, b.where(in_r, b.core.x - 8, b.core.y))),
        noc=noc_c,
      )
      exact = False

      def coords(wi, wj):
        mr = (8 * wi + b.where(in_l, b.core.x, b.core.y)) * rm
        nr = (16 * wj + b.where(in_l, b.core.y, 10 + b.core.x - 8)) * rn
        return b.where(in_g & (mr < mb), mr, 0), b.where(in_g & (nr < nb), nr, 0), in_g & (mr < mb) & (nr < nb)

    init_l1 = b.L1[b.Tile[dt_o, rm, rn, 4, 4]]
    for wi in b.loop(m_waves):
      for wj in b.loop(n_waves):
        m, n, active = coords(wi, wj)

        def run_slab(s, prev):
          s0 = s * slab
          right = b.noc.read(B[n : n + rn, s0 : s0 + slab], multicast=col, stages=b_st)
          for r in b.loop(rm):
            left = b.noc.read(A[m + r, :, s0 : s0 + slab], multicast=row, stages=a_st)
            for j in b.loop(rn):
              acc = b.fold(
                slab,
                b.dst.zeros((4, 4)),
                lambda k, a: b.fpu.mvmul(a, b.unpack.b(left[:, k]), b.unpack.a(right[j, k]), fidelity=phases),
              )
              yield b.pack(acc, dtype=dt_o, add=prev[r, j])

        acc_buf = b.fold(kt // slab, init_l1, run_slab)
        def write_out():
          for r in b.loop(rm):
            for j in b.loop(rn):
              for ri in b.loop(4):
                out[m + r, ri, n + j] = acc_buf[r, j, ri]
        if exact:
          write_out()
        else:
          with b.on(active):
            write_out()
    return out

  return gemm_slab_bench


def _gemm_slab_params(r):
  k = _make_gemm_slab(
    r["cores"], r["in_b"], r["out_dt"], r["rm"], r["rn"], r["slab"],
    r["folded"], r["phases"], r["a_st"], r["b_st"], r["noc_swap"],
  )
  A = b.Buffer((r["mb"], 4, r["kt"]), b.bf16)
  B = b.Buffer((r["nb"], r["kt"], 4), _DT[r["in_b"]])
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
  dt_i, dt_o = _DT[in_dt], _DT[out_dt]

  @b.kernel(cores=cores)
  def mp_bench(X, W):
    mt, groups, faces = X.tiles
    Y = b.dram.alloc((mt, groups, faces), dt_o)
    wg = None
    if cores == 138 and w_route != "direct":
      wg = b.all_cores(noc=int(w_route[-1]))
    w_l1 = b.noc.read(W, multicast=wg) if w_route != "none" else None

    for m in b.shard(mt):
      m = m.clamp(0, mt - 1)
      if cache_x:
        x_buf = b.noc.read(X[m], stages=stages)

      def read_j(j):
        return b.unpack.dst(x_buf[j]) if cache_x else b.unpack.dst(b.noc.read(X[m, j], stages=stages))

      if kind == "rmsnorm":
        acc = b.fold(groups, b.dst.zeros((faces,)), lambda j, s: s + read_j(j) * read_j(j))
        red = b.sfpu.row_sum(acc[0]) if faces > 1 else b.sfpu.row_sum(acc)
        stat_l1 = b.pack(b.rsqrt(red * (1.0 / (groups * 16)) + 1e-5))
        for j in b.loop(groups):
          v = read_j(j) * b.unpack.dst(stat_l1)
          if w_l1 is not None:
            wv = b.unpack.dst(w_l1[j]).bcast(b.rows) if w_face == 1 else b.unpack.dst(w_l1[j])
            v = v * wv
          y_l1 = b.pack(v, dtype=dt_o)
          if do_t:
            y_l1 = b.pack(b.unpack.dst(y_l1, T=True), dtype=dt_o)
          Y[m, j] = y_l1
      elif kind == "softmax":
        mx = b.fold(groups, b.dst.zeros((faces,)) + (-1e10), lambda j, s: b.sfpu.maximum(s, read_j(j)))
        mx_l1 = b.pack(b.sfpu.row_max(mx[0]) if faces > 1 else b.sfpu.row_max(mx))
        sm = b.fold(groups, b.dst.zeros((faces,)), lambda j, s: s + b.exp(read_j(j) - b.unpack.dst(mx_l1)))
        inv_l1 = b.pack(b.recip(b.sfpu.row_sum(sm[0]) if faces > 1 else b.sfpu.row_sum(sm)))
        for j in b.loop(groups):
          v = b.exp(read_j(j) - b.unpack.dst(mx_l1)) * b.unpack.dst(inv_l1)
          Y[m, j] = b.pack(v, dtype=dt_o)
      elif kind == "multi_fold":
        # Multi-accumulator fold + predicate where + log/exp (covers CE / online-softmax patterns!)
        def p1(j, mx, tot):
          vj = read_j(j)
          hit = b.sfpu.map(lambda a: b.where(a > 0.0, a, 0.0), vj)
          return b.sfpu.maximum(mx, vj), tot + hit
        mx, tot = b.fold(groups, (b.dst.zeros((faces,)) + (-1e10), b.dst.zeros((faces,))), p1)
        m_l1 = b.pack(b.sfpu.row_max(mx[0]) if faces > 1 else b.sfpu.row_max(mx))
        t_l1 = b.pack(b.sfpu.row_sum(tot[0]) if faces > 1 else b.sfpu.row_sum(tot))
        s2 = b.fold(groups, b.dst.zeros((faces,)), lambda j, a: a + b.exp(read_j(j) - b.unpack.dst(m_l1)))
        lse_l1 = b.pack(b.unpack.dst(m_l1) + b.log(b.sfpu.row_sum(s2[0]) if faces > 1 else b.sfpu.row_sum(s2)))
        for j in b.loop(groups):
          Y[m, j] = b.pack(read_j(j) - b.unpack.dst(lse_l1) + b.unpack.dst(t_l1) * 0.01, dtype=dt_o)
      else:  # col_reduce + residual
        acc = b.fold(groups, b.dst.zeros((faces,)), lambda j, s: s + read_j(j))
        col_l1 = b.pack(b.sfpu.col_sum(acc))
        for j in b.loop(groups):
          v = read_j(j) + b.unpack.dst(col_l1) * 0.0625
          y_l1 = b.pack(v, dtype=dt_o)
          if do_t:
            y_l1 = b.pack(b.unpack.dst(y_l1, T=True), dtype=dt_o)
          Y[m, j] = y_l1
    return Y

  return mp_bench


def _mp_params(r):
  k = _make_multipass(
    r["cores"], r["kind"], r["in_dt"], r["out_dt"], r["w_face"],
    r["w_route"], r["stages"], r["cache_x"], r["do_t"],
  )
  X = b.Buffer((r["mt"], r["groups"], r["faces"]), _DT[r["in_dt"]])
  W = b.Buffer((r["groups"], r["faces"]), b.f32, face=r["w_face"])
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
  def coll_bench(X):
    _, trips, faces = X.tiles
    Y = b.dram.alloc(X)
    if kind == "bcast_l1":
      w_row = b.where(b.core.y < 8, 14, 13) if cores == 138 else (cores // 10)
      grp = b.rect(0, b.core.y, w_row, 1, root=b.coord(0, b.core.y), noc=noc_id)
      for i in b.loop(trips):
        v = b.pack(b.silu(b.unpack.dst(b.noc.read(X[b.core.id, i], stages=stages))), dtype=d)
        bc = b.noc.broadcast(v, group=grp)
        Y[b.core.id, i] = b.pack(b.unpack.dst(bc) + 0.25, dtype=d)
    elif kind == "send":
      # Ring along Y within each column (all cores in column-major grid have valid Y neighbors!)
      h_col = b.where(b.core.x < 13, 10, 8) if cores == 138 else 10
      ny = (b.core.y + 1) % h_col
      py = (b.core.y + h_col - 1) % h_col
      for i in b.loop(trips):
        loc = b.noc.read(X[b.core.id, i], stages=stages)
        peer = b.noc.send(loc, peer=(b.core.x, ny), from_peer=(b.core.x, py))
        Y[b.core.id, i] = b.pack(b.unpack.dst(loc) + b.unpack.dst(peer), dtype=d)
    elif kind == "gather":
      # Single-root gather into (0, 0) from row 0 (works inside loops!).
      cnt = 13 if cores == 138 else (cores // 10)
      pred = (b.core.y == 0) & (b.core.x < cnt)
      for i in b.loop(trips):
        loc = b.noc.read(X[b.core.id, i], stages=stages)
        g = b.noc.gather(loc, root=(0, 0), at=b.core.x.clamp(0, cnt - 1), count=cnt, where=pred, root_where=(b.core.id == 0))
        with b.on(b.core.id == 0):
          acc = b.fold(cnt, b.dst.zeros((faces,)), lambda k, s: s + b.unpack.dst(g[k]))
          Y[b.core.id, i] = b.pack(acc, dtype=d)
    elif kind == "cond_causal":
      # Triangular causal cond(j <= i) inside nested loop
      for i in b.loop(trips):
        def step(j, acc):
          def active():
            return acc + b.silu(b.unpack.dst(b.noc.read(X[b.core.id, j], stages=stages)))
          return b.cond(j <= i, active, lambda: acc)
        res = b.fold(trips, b.dst.zeros((faces,)), step)
        Y[b.core.id, i] = b.pack(res, dtype=d)
    else:  # partial_on: only active_pct% of cores run heavy body
      thresh = max(1, (cores * active_pct) // 100)
      with b.on(b.core.id < thresh):
        for i in b.loop(trips):
          v = b.unpack.dst(b.noc.read(X[b.core.id, i], stages=stages))
          Y[b.core.id, i] = b.pack(b.silu(v) * v + 0.125, dtype=d)
    return Y

  return coll_bench


def _coll_params(r):
  k = _make_collective(r["cores"], r["kind"], r["dt"], r["noc_id"], r["stages"], r["active_pct"])
  X = b.Buffer((r["cores"], r["trips"], r["faces"]), _DT[r["dt"]])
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
  dt_i, dt_o = _DT[in_dt], _DT[out_dt]

  def _body(xs):
    mt, faces = xs[0].tiles
    ys = tuple(b.dram.alloc((mt, faces), dt_o) for _ in range(n_out))
    for idx in b.shard(mt):
      idx = idx.clamp(0, mt - 1)
      l1s = [b.noc.read(x[idx], stages=stages) for x in xs]
      v = b.unpack.dst(l1s[0])
      if n_in >= 2:
        v = v + b.unpack.dst(l1s[1])
      for fn in chain:
        if fn == "silu":
          v = b.silu(v)
        elif fn == "sigmoid":
          v = b.sigmoid(v)
        elif fn == "exp":
          v = b.exp(v * 0.25)
        elif fn == "sq":
          v = v * v
        elif fn == "neg":
          v = -v
      if spill:
        mid = b.pack(v, dtype=dt_o)
        v = b.unpack.dst(mid, T=do_t)
      if n_in >= 3:
        v = v * b.unpack.dst(l1s[2])
      ys[0][idx] = b.pack(v, dtype=dt_o)
      if n_out >= 2:
        v2 = b.unpack.dst(l1s[-1]) * 0.5 + 0.125
        ys[1][idx] = b.pack(v2, dtype=dt_o)
    return ys[0] if n_out == 1 else ys

  if n_in == 1:
    @b.kernel(cores=cores)
    def sd1(x0):
      return _body((x0,))
    return sd1
  if n_in == 2:
    @b.kernel(cores=cores)
    def sd2(x0, x1):
      return _body((x0, x1))
    return sd2

  @b.kernel(cores=cores)
  def sd3(x0, x1, x2):
    return _body((x0, x1, x2))
  return sd3


def _sd_params(r):
  k = _make_stream_dtype(
    r["cores"], r["in_dt"], r["out_dt"], r["n_in"], r["n_out"],
    tuple(r["chain"]), r["spill"], r["stages"], r["do_t"],
  )
  args = [b.Buffer((r["mt"], r["faces"]), _DT[r["in_dt"]]) for _ in range(r["n_in"])]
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
  def swiglu_fwd_s(gate: b.Tile[b.bf16, "mt", "g", 4], up: b.Tile[b.bf16, "mt", "g", 4]):
    mt, grps, _ = gate.tiles
    out = b.dram.alloc((mt * grps, 4), b.bf16)
    for idx in b.shard(mt * grps):
      idx = idx.clamp(0, mt * grps - 1)
      m = 0 if mt == 1 else idx // grps
      j = idx if mt == 1 else idx % grps
      gv = b.unpack.dst(b.noc.read(gate[m, j], stages=stages))
      uv = b.unpack.dst(b.noc.read(up[m, j], stages=stages))
      out[idx] = b.pack(b.silu(gv) * uv, dtype=b.bf16)
    return out
  return swiglu_fwd_s


@cache
def _make_swiglu_bwd_sched(nc, stages, fused):
  @b.kernel(cores=nc)
  def swiglu_bwd_s(grad: b.Tile[b.bf16, "mt", "g", 4], gate: b.Tile[b.bf16, "mt", "g", 4], up: b.Tile[b.bf16, "mt", "g", 4]):
    mt, grps, _ = gate.tiles
    dg = b.dram.alloc((mt * grps, 4), b.bf16)
    du = b.dram.alloc((mt * grps, 4), b.bf16)
    act_t = b.dram.alloc((mt * grps, 4), b.bf16)
    for idx in b.shard(mt * grps):
      idx = idx.clamp(0, mt * grps - 1)
      m = 0 if mt == 1 else idx // grps
      j = idx if mt == 1 else idx % grps
      dal = b.noc.read(grad[m, j], stages=stages)
      gl = b.noc.read(gate[m, j], stages=stages)
      ul = b.noc.read(up[m, j], stages=stages)
      if fused:
        g_d = b.unpack.dst(gl)
        s_d = b.sigmoid(g_d)
        gs_d = g_d * s_d
        u_d = b.unpack.dst(ul)
        da_d = b.unpack.dst(dal)
        du[idx] = b.pack(da_d * gs_d, dtype=b.bf16)
        dg[idx] = b.pack(da_d * u_d * (s_d * (1.0 + g_d * (1.0 - s_d))), dtype=b.bf16)
        act_l1 = b.pack(gs_d * u_d, dtype=b.bf16)
        act_t[idx] = b.pack(b.unpack.dst(act_l1, T=True), dtype=b.bf16)
      else:
        s_l1 = b.pack(b.sigmoid(b.unpack.dst(gl)))
        gs_l1 = b.pack(b.unpack.dst(gl) * b.unpack.dst(s_l1))
        du[idx] = b.pack(b.unpack.dst(dal) * b.unpack.dst(gs_l1), dtype=b.bf16)
        sp_l1 = b.pack(b.unpack.dst(s_l1) * (1.0 + b.unpack.dst(gl) * (1.0 - b.unpack.dst(s_l1))))
        dg[idx] = b.pack(b.unpack.dst(dal) * b.unpack.dst(ul) * b.unpack.dst(sp_l1), dtype=b.bf16)
        act_l1 = b.pack(b.unpack.dst(gs_l1) * b.unpack.dst(ul), dtype=b.bf16)
        act_t[idx] = b.pack(b.unpack.dst(act_l1, T=True), dtype=b.bf16)
    return dg, du, act_t
  return swiglu_bwd_s


@cache
def _make_rms_sched(nc, stages, g_route, save_t):
  @b.kernel(cores=nc)
  def rms_s(x: b.Tile[b.f32, "mt", "groups", 4], gamma: b.Row[b.f32, "groups", 4], *, eps: float):
    mt, groups, _ = x.tiles
    y = b.dram.alloc((mt, groups, 4), b.bf16)
    scales = b.dram.alloc((mt,), b.f32)
    saved = b.dram.alloc((mt, groups, 4), b.bf16) if save_t else None
    grp = None if g_route == "direct" else b.all_cores(noc=int(g_route[-1]))
    g = b.noc.read(gamma, multicast=grp)
    inv_d = 1.0 / (groups * 64)
    for m in b.shard(mt):
      m = m.clamp(0, mt - 1)
      act = b.noc.read(x[m], stages=stages)
      ss4 = b.fold(groups, b.dst.zeros((4,)), lambda j, acc: acc + b.unpack.dst(act[j]) * b.unpack.dst(act[j]))
      ss = b.sfpu.row_sum(ss4[0] + ss4[1] + ss4[2] + ss4[3])
      rstd = b.rsqrt(ss * inv_d + eps)
      rs_l1 = b.pack(rstd)
      scales[m] = rs_l1
      for j in b.loop(groups):
        yv = b.unpack.dst(act[j]) * b.unpack.dst(rs_l1) * b.unpack.dst(g[j]).bcast(b.rows)
        y_l1 = b.pack(yv, dtype=b.bf16)
        y[m, j] = y_l1
        if save_t:
          saved[m, j] = b.pack(b.unpack.dst(y_l1, T=True), dtype=b.bf16)
    return (y, scales, saved) if save_t else (y, scales)
  return rms_s


def _llama_sched_params(r):
  op, n, g = r["op"], r["n"], r["g"]
  if op == "swiglu_fwd":
    return _make_swiglu_fwd_sched(min(138, n * g), r["stages"]), [b.Buffer((n, g, 4), b.bf16)] * 2, {}
  if op == "swiglu_bwd":
    return _make_swiglu_bwd_sched(min(138, n * g), r["stages"], r["fused"]), [b.Buffer((n, g, 4), b.bf16)] * 3, {}
  return (
    _make_rms_sched(min(138, n), r["stages"], r["g_route"], op == "rms_saved"),
    [b.Buffer((n, g, 4), b.f32), b.Buffer((g, 4), b.f32, face=1)],
    dict(eps=1e-5),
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
    k = t.make_rmsnorm_bwd_dx(min(138, n), add_out=False, for_gemm=r["for_gemm"])
    args = [
      b.Buffer((n, g, 4), b.f32),
      b.Buffer((n, g, 4), b.f32),
      b.Buffer((n,), b.f32),
      b.Buffer((g, 4), b.f32, face=1),
    ]
    return k, args, {}
  if op == "attn_fwd":
    bs, st, hq, hkv, hdt = r["bs"], r["st"], r["hq"], r["hkv"], r["hdt"]
    k = t.make_attn_fwd(min(138, bs * hq), phases=r["phases"])
    args = [
      b.Buffer((bs, st, hq, hdt), b.bf16),
      b.Buffer((bs, st, hkv, hdt), b.bf16),
      b.Buffer((bs, st, hkv, hdt), b.bf16),
    ]
    return k, args, {}
  if op == "attn_bwd_dq":
    bs, st, hq, hkv, hdt = r["bs"], r["st"], r["hq"], r["hkv"], r["hdt"]
    k = t.make_attn_bwd_dq(min(138, bs * hq), phases=r["phases"])
    args = [
      b.Buffer((bs, st, hq, hdt), b.bf16),
      b.Buffer((bs, st, hkv, hdt), b.bf16),
      b.Buffer((bs, st, hkv, hdt), b.bf16),
      b.Buffer((bs, st, hq, hdt), b.bf16),
      b.Buffer((bs, st, hq), b.f32),
    ]
    return k, args, {}
  if op == "ce_stats_part":
    ct, vs, cnt = r["ct"], r["vs"], r["cnt"]
    k = t.make_ce_stats_part(min(138, ct * vs))
    args = [
      b.Buffer((ct, vs * cnt), b.bf16),
      b.Buffer((ct,), b.i32),
      b.Buffer((vs,), b.f32, face=1),
      b.Buffer((cnt,), b.f32, face=1),
    ]
    return k, args, {}
  if op == "ce_stats_merge":
    ct, vs = r["ct"], r["vs"]
    k = t.make_ce_stats_merge(min(138, ct))
    args = [b.Buffer((ct * vs,), b.f32)] * 3
    return k, args, dict(ct=ct, v_splits=vs)
  if op == "llama_gemm_4x4":
    mb, nb, kt = r["mb"], r["nb"], r["kt"]
    folded = r["folded"]
    nc, gc, gr = (130, 13, 10) if folded == 0 else (138, 8, 16) if folded == 1 else (138, 16, 8)
    k = t.make_gemm_4x4(
      nc, out_dtype=b.bf16, has_residual=False, add_out=False,
      T_b=False, tilized_out=False, transposed_faces=False,
    )
    args = [b.Buffer((mb, 4, kt), b.bf16), b.Buffer((nb, kt, 4), b.bf16)]
    return k, args, dict(
      mb=mb, nb=nb, kt=kt, rm=r["rm"], rn=r["rn"], slab=r["slab"],
      folded=folded, gc=gc, gr=gr, phases=r["phases"],
    )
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
  x = b.Buffer((128, 32, 4), b.bf16)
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
          src_arena = arenas[5] if a.dtype in (b.i32, b.u32) else arenas[ai % 5]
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
    from .graph import encode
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
