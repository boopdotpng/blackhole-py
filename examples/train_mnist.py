"""Train a ConvNet on MNIST (the architecture of tinygrad's beautiful_mnist) on Blackhole in tinybh.dsl.

All activations, layer gradients, and BF16 weights live in per-core persistent L1 SRAM (l1_tensor),
data-parallel across NC = BS // 4 cores (128 cores at BS=512, 4 images/core). BatchNorm stats and
weight gradients reduce across cores in L1 over NoC1 (send); FP32 master weights and Adam states
stay in DRAM and multicast updated BF16 weights back to L1 once per step.

Train:  python3 -m examples.train_mnist
Check:  python3 -m examples.train_mnist --check
Env:    BS=512 STEPS=70 LR=1e-3 FASHION=0 TARGET_EVAL_ACC_PCT=98.0"""
from __future__ import annotations
import argparse, gzip, hashlib, math, pathlib, time, urllib.request
import numpy as np
from tinybh import (Device, Tensor, TinyJit, coord, core_id, core_x, core_y, dst, dst_bcast, dst_reduce, dtypes,
                    elwadd, getenv, grid, kernel, l1, l1_tensor, loop, mcast_rows, mvmul, pack, scalar, send,
                    sfpu, tileize, tiles, transpose, when)
from tinybh import Broadcast, L, M, Ops, UOp, all_reduce, grid_jobs, l1_like
from tinybh.helpers import GlobalCounters, cache_dir, colored

F32, BF16, I32 = dtypes.float32, dtypes.bfloat16, dtypes.int32
B_CORE = 4  # images per core (BS = NC * 4 -> 128 cores at BS=512)

# =============================================================================
# DSL helpers & kernels (L1-resident data-parallel, BF16 acts/weights, FP32 master/accum)
# =============================================================================
# Activations/grads per core live in persistent L1 as [CT, H, W, 4, 16] BF16:
# 4 consecutive W pixels = 16 rows x 16 cols = 1 full 16x16 BF16 tile (512B), 128B-aligned per pixel.
# Weights are [K, K, CT_in, CT_out, 16, 16] BF16 in L1 (FP32 master + Adam m/v in DRAM).

def sum_rows(x:UOp, out:UOp) -> UOp:
  """Sum the 16 rows of each tile of x into out (rows=1), keeping all 16 columns separate, in exact FP32."""
  return sfpu(lambda v: L.fold_rows(L.at(v, 0, 0) + L.at(v, 0, 4) + L.at(v, 0, 8) + L.at(v, 0, 12), Ops.ADD, 4), x, like=out)

def sum_rows4(x:UOp, out:UOp) -> UOp:
  """Sum the 4 rows of each rows=4 tile of x into out (rows=1), keeping all 16 columns separate."""
  return sfpu(lambda v: L.fold_rows(v, Ops.ADD, 4), x, like=out)

def w_chunks(w:int) -> tuple[tuple[int, int], ...]:
  """Partition width w into (start, pix) chunks of 16, 8, 4, or 2 pixels (4, 2, 1 tiles of 16 rows, or 1 tile of 8 rows)."""
  out, pos = [], 0
  while pos < w:
    rem = w - pos
    sz = 16 if rem >= 16 else 8 if rem >= 8 else 4 if rem >= 4 else rem
    out.append((pos, sz))
    pos += sz
  return tuple(out)

def l1_tiles(buf:UOp, *n:int, rows:int=16, dtype=None) -> UOp:
  """Read a prefix of per-core L1 storage in tiles."""
  sz = math.prod(n) * rows * 16
  u = buf.reshape((-1,))[:sz] if int(math.prod(buf.shape)) > sz else buf
  return tiles(u, *n, rows=rows, dtype=dtype)

@kernel(cores=lambda *, nc, **_: nc)
def allreduce_y_to_dram(buf_l1, out_cols_dram, *, nc, n_tiles, rows):
  """Y-axis NoC1 binary-tree sum into row y == 0, then all ncols column leaders store to out_cols_dram[ncols, n_tiles, rows, 16]."""
  ncols = (nc + 9) // 10
  B = l1_tiles(buf_l1, n_tiles, rows=rows)
  x, y = core_x(), core_y()
  full, tail = divmod(nc, 10)
  height = (x < full).where(10, tail) if tail else 10
  block = next(b for b in range(min(8,n_tiles),0,-1) if n_tiles % b == 0)
  for level in loop((min(nc,10)-1).bit_length()):
    step = 1 << level
    recv = (y & (2*step-1)).eq(0) & (y+step < height)
    snd = (y & (2*step-1)).eq(step)
    incoming = l1(send(B, snd.where(coord(x, y-step), 0), recv.where(coord(x, y+step), 0)))
    with when(recv):
      for i in loop(n_tiles//block):
        sl = slice(i*block, (i+1)*block)
        d = dst(B[sl])
        d += dst(incoming[sl])
        B[sl] = d
  with when(y.eq(0)): tiles(out_cols_dram, ncols, n_tiles, rows=rows)[x] = B

@kernel(cores=lambda *, nc: nc)
def sync_stats(stats, *, nc):
  all_reduce(stats.reshape(-1, 1, 16))

@kernel(cores=lambda *, nc: nc, out=lambda x, y, ids, proj, **_: (
  l1_like(proj, shape=(1,28,28,B_CORE,16)), l1_like(ids, shape=(B_CORE,16))))
def gather_mnist_l1(x_all, y_all, ids, proj_l1, x0_l1, y_l1, *, nc):
  """Gather 4 images & labels per core from DRAM into persistent L1 x0_l1 [1,28,28,4,16] BF16 via 1-hot FPU projection (phases=1)."""
  c = core_id()
  li = l1(tiles(ids, nc, rows=1, dtype=I32)[c])
  X_all, Y_all = tiles(x_all, -1, 49, rows=1, dtype=BF16), tiles(y_all, -1, 1, rows=1, dtype=I32)
  Y_l1 = tiles(y_l1, 4, 1, rows=1, dtype=I32)
  buf = l1(4, 49, rows=1, dtype=BF16)
  for r in loop(4):
    idx = scalar(li, r)
    Y_l1[r] = Y_all[idx]
    buf[r] = X_all[idx]
  P = tiles(proj_l1, 4, 4, dtype=BF16)  # 16 one-hot 16x16 matrices: P[q][q, 0] = 1.0
  X0 = tiles(x0_l1, 49, 4, 4, rows=4, dtype=BF16)
  for p in loop(49):
    for g in range(4):
      o = dst(1, 4, rows=4)
      o[:] = 0
      o += mvmul(P[g], tileize(buf[:, p:p+1]), phases=3)
      X0[p, g] = o[0]

def conv_output(x, w, bias, **_):
  k, _, _, ct = w.shape[:4]
  return l1_like(x, shape=(ct, x.shape[1]-k+1, x.shape[2]-k+1, B_CORE, 16))

@kernel(cores=lambda *, nc, **_: nc, out=conv_output)
def conv2d_l1_fwd(X, W, bias, Y, *, nc, relu, phases):
  """Fused convolution, row bias and optional packer ReLU."""
  k, _, ct_in, ct_out = W.shape[:4]
  h_out, w_out = Y.shape[1:3]
  b_row = dst(bias.reshape(ct_out, 1, 16), depth=1)
  chunks = w_chunks(w_out)
  for oh in loop(h_out):
    for g0, pix in chunks:
      m, r = (pix // 4, 16) if pix >= 4 else (1, pix * 4)
      d = dst(m, ct_out, rows=r, depth=1)
      d[:] = 0
      for kh in loop(k):
        for kw in loop(k):
          for ci in loop(ct_in):
            d += mvmul(W[kh, kw, ci], X[ci, oh + kh, g0 + kw : g0 + kw + pix].reshape(m, r, 16), phases=phases)
      for mi in range(m): d[mi] += b_row
      step_p = r // 4
      for mi in range(m):
        for co in range(ct_out):
          Y[co, oh, g0 + mi * step_p : g0 + (mi + 1) * step_p].reshape(1, r, 16)[:] = pack(d[mi, co:co+1], relu=relu)

@kernel(cores=lambda *, nc, **_: nc)
def linear_l1_fwd(x_l1, w_l1, b_l1, y_l1, *, nc, ct_in, phases):
  """L1-resident Linear(576->10): p2 [ct_in, 4, 16] BF16 -> logits [1, 4, 16] F32."""
  X, W, B = tiles(x_l1, ct_in, rows=4, dtype=BF16), tiles(w_l1, ct_in, 1, dtype=BF16), tiles(b_l1, 1, rows=1)
  d = dst(1, 1, rows=4)
  d[:] = 0
  for ci in loop(ct_in): d += mvmul(W[ci], X[ci:ci+1], phases=phases)
  d[0] += dst(B)
  tiles(y_l1, 1, rows=4)[:] = d[0]

@kernel(cores=lambda *, nc, **_: nc)
def bn_l1_fwd_local(x_l1, stat_l1, *, nc, hw, ct):
  """Local sum(x) and sum(x^2) in L1 into stat_l1."""
  n_tiles = hw // 4
  X, ST = l1_tiles(x_l1, ct, n_tiles, dtype=BF16), tiles(stat_l1, 2, ct, rows=1)
  for co in loop(ct):
    s1, s2 = dst(1, depth=1), dst(1, depth=1)
    s1[:], s2[:] = 0.0, 0.0
    for i in loop(n_tiles):
      d = dst(X[co, i:i+1], dtype=F32)
      s1[:] = s1 + d
      s2[:] = s2 + d * d
    r1, r2 = dst(1, rows=1), dst(1, rows=1)
    r1[:] = sum_rows(s1, r1)
    r2[:] = sum_rows(s2, r2)
    ST[0, co:co+1] = r1
    ST[1, co:co+1] = r2

@kernel(cores=lambda *, nc, **_: nc)
def bn_l1_fwd_apply(x_l1, w_l1, b_l1, rmean_l1, rvar_l1, stat_l1, y_l1, *, nc, hw, ct, eps, mom, training):
  """Compute stats (if training), update running stats, and apply BatchNorm in L1."""
  n_tiles = hw // 4
  X, Y = l1_tiles(x_l1, ct, n_tiles, dtype=BF16), l1_tiles(y_l1, ct, n_tiles, dtype=BF16)
  ST, RM, RV = tiles(stat_l1, 2, ct, rows=1), tiles(rmean_l1, ct, rows=1), tiles(rvar_l1, ct, rows=1)
  if training:
    n_elem = nc * B_CORE * hw
    inv_n = 1.0 / n_elem
    m_d, v_d = dst(ST[0], depth=1), dst(ST[1], depth=1)
    m_d[:] = m_d * inv_n
    v_d[:] = (v_d * inv_n - m_d * m_d).maximum(0.0)
    inv_d = dst(ct, rows=1, depth=1)
    inv_d[:] = M.rsqrt(v_d + eps)
    ST[0] = m_d
    ST[1] = inv_d
    rm, rv = dst(RM, depth=1), dst(RV, depth=1)
    rm[:] = rm * (1.0 - mom) + m_d * mom
    rv[:] = rv * (1.0 - mom) + v_d * (mom * n_elem / (n_elem - 1))
    RM[:] = rm
    RV[:] = rv
  dm = dst(ST[0] if training else RM, depth=1)
  ds = dst(ST[1] if training else RV, depth=1)
  dw = dst(tiles(w_l1, ct, rows=1), depth=1)
  db = dst(tiles(b_l1, ct, rows=1), depth=1)
  if not training: ds[:] = M.rsqrt(ds + eps)
  dw[:] = dw * ds
  db[:] = db - dm * dw
  sc, sh = dst(ct, depth=1), dst(ct, depth=1)
  sc[:] = dst_bcast(dw, Broadcast.ROW, sc, row=0)
  sh[:] = dst_bcast(db, Broadcast.ROW, sh, row=0)
  for co in range(ct):
    for i in loop(n_tiles):
      d = dst(X[co, i:i+1], dtype=F32, depth=1)
      d[:] = d * sc[co:co+1] + sh[co:co+1]
      Y[co, i:i+1] = d

@kernel(cores=lambda *, nc, **_: nc)
def maxpool_l1_fwd(x_l1, y_l1, mask_l1, *, nc, h_out, w_out, ct):
  """L1-resident 2x2 stride-2 MaxPool2d."""
  X = l1_tiles(x_l1, ct, 2 * h_out, 2 * w_out, rows=4, dtype=BF16)
  Y = l1_tiles(y_l1, ct, h_out, w_out, rows=4, dtype=BF16)
  MK = l1_tiles(mask_l1, ct, h_out, w_out, rows=4, dtype=I32)
  for co in loop(ct):
    for oh in loop(h_out):
      for ow in loop(w_out):
        a = dst(X[co, 2 * oh, 2 * ow : 2 * ow + 1], dtype=F32, depth=1)
        m = dst(1, rows=4, dtype=I32, depth=1)
        m[:] = 0
        for idx, dh, dw in ((1, 0, 1), (2, 1, 0), (3, 1, 1)):
          b = dst(X[co, 2 * oh + dh, 2 * ow + dw : 2 * ow + dw + 1], dtype=F32, depth=1)
          m[:] = (a < b).where(idx, m)
          a[:] = a.maximum(b)
        Y[co, oh, ow:ow+1] = a
        MK[co, oh, ow:ow+1] = m

@kernel(cores=lambda *, nc, **_: nc)
def ce_l1_fwd_bwd(logits_l1, y_l1, dlogits_l1, loss_l1, loss_dram, *, nc, n_classes):
  """L1-resident cross-entropy forward + backward, tree-reducing loss to loss_dram[0]."""
  x = dst(tiles(logits_l1, 1, rows=4), depth=1)
  y = dst(tiles(y_l1, 1, rows=4, dtype=I32), depth=1)
  col = L.lane() & 15
  x[:] = (col < n_classes).where(x, -1e30)
  m = dst(1, rows=4, depth=1)
  m[:] = dst_reduce(x, Ops.MAX, m, axis=(2,))
  x[:] = x - m
  e = dst(1, rows=4, depth=1)
  e[:] = (col < n_classes).where(M.exp(x), 0.0)
  m[:] = dst_reduce(e, Ops.ADD, m, axis=(2,))
  lse = dst(1, rows=4, depth=1)
  lse[:] = M.log2(m) * math.log(2) - x
  lse[:] = col.eq(y).where(lse, 0.0)
  ls = dst(1, rows=1, depth=1)
  ls[:] = dst_reduce(lse, Ops.ADD, ls, axis=(1, 2))
  L1_L = tiles(loss_l1, 1, rows=1)
  L1_L[:] = ls
  e[:] = e * M.recip(m)
  e[:] = col.eq(y).where(e - 1.0, e) * (1.0 / (nc * B_CORE))
  l1_tiles(dlogits_l1, 1, rows=4, dtype=BF16)[:] = e
  all_reduce(L1_L)
  with when(core_id().eq(0)):
    d = dst(L1_L)
    d *= (1.0 / (nc * B_CORE))
    tiles(loss_dram, 1, rows=1)[:] = d

@kernel(cores=lambda *, nc, **_: nc)
def eval_l1_correct(logits_l1, y_l1, hits_dram, *, nc, n_classes):
  """Compute per-sample correctness [nc, 4, 16] (col 0 = 1.0 if correct) to hits_dram."""
  x = dst(tiles(logits_l1, 1, rows=4), depth=1)
  y = dst(tiles(y_l1, 1, rows=4, dtype=I32), depth=1)
  col = L.lane() & 15
  x[:] = (col < n_classes).where(x, -1e30)
  m = dst(1, rows=4, depth=1)
  m[:] = dst_reduce(x, Ops.MAX, m, axis=(2,))
  best = dst(1, rows=4, depth=1)
  best[:] = (x < m).where(-999.0, -col.cast(F32))
  best[:] = dst_reduce(best, Ops.MAX, best, axis=(2,))
  best[:] = (-best).cast(I32).eq(y).cast(F32)
  tiles(hits_dram, nc, rows=4)[core_id()] = best

@kernel(cores=lambda *, nc, **_: nc)
def relu_l1_bwd(dy_l1, y_l1, *, nc, n_tiles):
  """In-place L1 ReLU backward on n_tiles full 16x16 BF16 tiles."""
  DY, Y = l1_tiles(dy_l1, n_tiles, dtype=BF16), l1_tiles(y_l1, n_tiles, dtype=BF16)
  blk = 4
  n_full, rem = divmod(n_tiles, blk)
  for i in loop(n_full):
    dg, da = dst(DY[i*blk:(i+1)*blk], dtype=F32), dst(Y[i*blk:(i+1)*blk], dtype=F32)
    dg[:] = (da > 0.0).where(dg, 0.0)
    DY[i*blk:(i+1)*blk] = dg
  if rem:
    dg, da = dst(DY[n_full*blk:n_tiles], dtype=F32), dst(Y[n_full*blk:n_tiles], dtype=F32)
    dg[:] = (da > 0.0).where(dg, 0.0)
    DY[n_full*blk:n_tiles] = dg

@kernel(cores=lambda *, nc, **_: nc)
def linear_l1_bwd(x_l1, w_l1, dy_l1, dx_l1, dw_l1, db_l1, *, nc, ct_in, phases):
  """L1-resident Linear backward: local dx, dW, db."""
  X = l1_tiles(x_l1, ct_in, rows=4, dtype=BF16)
  W = l1_tiles(w_l1, ct_in, 1, dtype=BF16)
  DY = l1_tiles(dy_l1, 1, rows=4, dtype=BF16)
  DX = l1_tiles(dx_l1, ct_in, rows=4, dtype=BF16)
  DW = l1_tiles(dw_l1, ct_in)
  DB = l1_tiles(db_l1, 1, rows=1)
  for ci in loop(ct_in):
    d = dst(1, 1, rows=4)
    d[:] = 0
    d += mvmul(transpose(W[ci]), DY, phases=phases)
    DX[ci:ci+1] = d[0]
  db_r = dst(1, rows=1)
  db_r[:] = sum_rows4(dst(DY, dtype=F32), db_r)
  DB[:] = db_r
  z = dst(1, dtype=BF16); z[:] = 0
  zl = l1(z)
  dy16 = l1(1, dtype=BF16)
  dy16[:] = z
  dy16.reshape(4, 4, 16)[0:1] = dst(DY, dtype=BF16)
  x16 = l1(1, dtype=BF16)
  x16[:] = z
  for ci in loop(ct_in):
    x16.reshape(4, 4, 16)[0:1] = dst(X[ci:ci+1], dtype=BF16)
    xt = dst(1, dtype=F32, depth=1)
    xt[:] = elwadd(transpose(x16), zl)
    acc = dst(1, 1, depth=1)
    acc[:] = 0.0
    acc += mvmul(dy16, xt, phases=phases)
    DW[ci:ci+1] = acc[0]

@kernel(cores=lambda *, nc, **_: nc)
def maxpool_l1_bwd(dy_l1, mask_l1, dx_l1, *, nc, h_out, w_out, ct):
  """L1-resident 2x2 stride-2 MaxPool2d backward."""
  DY = l1_tiles(dy_l1, ct, h_out, w_out, rows=4, dtype=BF16)
  MK = l1_tiles(mask_l1, ct, h_out, w_out, rows=4, dtype=I32)
  DX = l1_tiles(dx_l1, ct, 2 * h_out, 2 * w_out, rows=4, dtype=BF16)
  for co in loop(ct):
    for oh in loop(h_out):
      for ow in loop(w_out):
        g = dst(DY[co, oh, ow:ow+1], dtype=F32, depth=1)
        m = dst(MK[co, oh, ow:ow+1], depth=1)
        o = dst(1, rows=4, depth=1)
        for idx, dh, dw in ((0, 0, 0), (1, 0, 1), (2, 1, 0), (3, 1, 1)):
          o[:] = m.eq(idx).where(g, 0.0)
          DX[co, 2 * oh + dh, 2 * ow + dw : 2 * ow + dw + 1] = o

@kernel(cores=lambda *, nc, **_: nc)
def bn_l1_bwd_local(dy_l1, x_l1, stat_l1, grad_stat_l1, *, nc, hw, ct):
  """Local BatchNorm dweight & dbias in L1 into grad_stat_l1."""
  n_tiles = hw // 4
  DY, X = l1_tiles(dy_l1, ct, n_tiles, dtype=BF16), l1_tiles(x_l1, ct, n_tiles, dtype=BF16)
  ST, GS = tiles(stat_l1, 2, ct, rows=1), tiles(grad_stat_l1, 2, ct, rows=1)
  dm_b, di_b = dst(ct, depth=1), dst(ct, depth=1)
  dm_b[:] = dst_bcast(dst(ST[0], depth=1), Broadcast.ROW, dm_b, row=0)
  di_b[:] = dst_bcast(dst(ST[1], depth=1), Broadcast.ROW, di_b, row=0)
  for co in range(ct):
    sw, sb = dst(1, depth=1), dst(1, depth=1)
    sw[:], sb[:] = 0.0, 0.0
    for i in loop(n_tiles):
      dg, dx = dst(DY[co, i:i+1], dtype=F32, depth=1), dst(X[co, i:i+1], dtype=F32, depth=1)
      sb[:] = sb + dg
      sw[:] = sw + dg * (dx - dm_b[co:co+1]) * di_b[co:co+1]
    rw, rb = dst(1, rows=1, depth=1), dst(1, rows=1, depth=1)
    rw[:] = sum_rows(sw, rw)
    rb[:] = sum_rows(sb, rb)
    GS[0, co:co+1] = rw
    GS[1, co:co+1] = rb

@kernel(cores=lambda *, nc, **_: nc)
def bn_l1_bwd_dx(dy_l1, x_l1, w_l1, stat_l1, grad_stat_l1, dx_l1, dw_dram, db_dram, *, nc, hw, ct):
  """Store reduced dweight/dbias to DRAM from core 0, and compute BatchNorm dx in L1."""
  n_tiles, n_elem = hw // 4, nc * B_CORE * hw
  DY, X, DX = l1_tiles(dy_l1, ct, n_tiles, dtype=BF16), l1_tiles(x_l1, ct, n_tiles, dtype=BF16), l1_tiles(dx_l1, ct, n_tiles, dtype=BF16)
  ST, GS = tiles(stat_l1, 2, ct, rows=1), tiles(grad_stat_l1, 2, ct, rows=1)
  with when(core_id().eq(0)):
    tiles(dw_dram, ct, rows=1)[:] = GS[0]
    tiles(db_dram, ct, rows=1)[:] = GS[1]
  dm, di, dw_ = dst(ST[0], depth=1), dst(ST[1], depth=1), dst(tiles(w_l1, ct, rows=1), depth=1)
  ddw, ddb = dst(GS[0], depth=1), dst(GS[1], depth=1)
  inv_n = 1.0 / n_elem
  dw_[:] = dw_ * di
  ddw[:] = dw_ * ddw * di * (-inv_n)
  ddb[:] = dw_ * ddb * (-inv_n) - ddw * dm
  c1, c2, c3 = dst(ct, depth=1), dst(ct, depth=1), dst(ct, depth=1)
  c1[:] = dst_bcast(dw_, Broadcast.ROW, c1, row=0)
  c2[:] = dst_bcast(ddw, Broadcast.ROW, c2, row=0)
  c3[:] = dst_bcast(ddb, Broadcast.ROW, c3, row=0)
  for co in range(ct):
    for i in loop(n_tiles):
      dg, dx_ = dst(DY[co, i:i+1], dtype=F32, depth=1), dst(X[co, i:i+1], dtype=F32, depth=1)
      dg[:] = dg * c1[co:co+1] + dx_ * c2[co:co+1] + c3[co:co+1]
      DX[co, i:i+1] = dg

@kernel(cores=lambda *, nc, **_: nc)
def conv2d_l1_bwd_x(dy_l1, w_l1, dx_l1, *, nc, h_in, w_in, ct_in, ct_out, k, phases):
  """L1-resident BF16 Conv2d backward w.r.t. input: zero-pad dY in L1 scratch, then full-tile mvmul(transpose(W), dY_pad)."""
  h_out, w_out, pad = h_in - k + 1, w_in - k + 1, k - 1
  h_pad, w_pad = h_out + 2 * pad, w_out + 2 * pad
  DY = l1_tiles(dy_l1, ct_out, h_out, w_out, rows=4, dtype=BF16)
  W = l1_tiles(w_l1, k, k, ct_in, ct_out, dtype=BF16)
  DX = l1_tiles(dx_l1, ct_in, h_in, w_in, rows=4, dtype=BF16)
  dy_pad = l1(ct_out, h_pad, w_pad, rows=4, dtype=BF16)
  # Zero dy_pad in 16x16 chunks
  n_pad16 = (ct_out * h_pad * w_pad) // 4
  dp16 = dy_pad.reshape(n_pad16, 16, 16)
  z4 = dst(4, dtype=BF16); z4[:] = 0
  for i in loop(n_pad16 // 4): dp16[i*4:(i+1)*4] = z4
  if n_pad16 % 4:
    zr = dst(n_pad16 % 4, dtype=BF16); zr[:] = 0
    dp16[(n_pad16 // 4) * 4 : n_pad16] = zr
  # Copy DY into interior [pad:pad+h_out, pad:pad+w_out]
  dy_chunks = w_chunks(w_out)
  for co in loop(ct_out):
    for oh in loop(h_out):
      for g0, pix in dy_chunks:
        m, r = (pix // 4, 16) if pix >= 4 else (1, pix * 4)
        dy_pad[co, oh + pad, g0 + pad : g0 + pad + pix].reshape(m, r, 16)[:] = dst(DY[co, oh, g0 : g0 + pix].reshape(m, r, 16), dtype=BF16)
  # Compute DX[ci, ih, ...] = sum_{kh, kw, co} dy_pad[co, ih+pad-kh, g0+pad-kw : ...] @ W[kh, kw, ci, co].T
  dx_chunks = w_chunks(w_in)
  for ih in loop(h_in):
    for g0, pix in dx_chunks:
      m, r = (pix // 4, 16) if pix >= 4 else (1, pix * 4)
      for ci in loop(ct_in):
        d = dst(m, 1, rows=r)
        d[:] = 0
        for kh in loop(k):
          for kw in loop(k):
            for co in loop(ct_out):
              d += mvmul(transpose(W[kh, kw, ci, co:co+1]),
                         dy_pad[co, ih + pad - kh, g0 + pad - kw : g0 + pad - kw + pix].reshape(m, r, 16), phases=phases)
        DX[ci, ih, g0 : g0 + pix].reshape(m, r, 16)[:] = d.reshape(m, r, 16)

@kernel(cores=lambda *, nc, **_: nc)
def conv2d_l1_bwd_w(x_l1, dy_l1, dw_l1, db_l1, *, nc, h_in, w_in, ct_in, ct_out, k, phases):
  """L1-resident local Conv2d dW & db per core via dW^T = dY^T @ X (transpose dY once, blocked mvmul, transpose dW^T once)."""
  h_out, w_out = h_in - k + 1, w_in - k + 1
  n_full, rem = divmod(w_out, 4)
  n_g, n_x = n_full + (1 if rem else 0), ct_in * k
  X = l1_tiles(x_l1, ct_in, h_in, w_in, rows=4, dtype=BF16)
  DY = l1_tiles(dy_l1, ct_out, h_out, w_out, rows=4, dtype=BF16)
  DW = l1_tiles(dw_l1, k, k, ct_in, ct_out)
  DB = l1_tiles(db_l1, ct_out, rows=1)
  # 1. db[co] = sum_{oh, w} DY[co, oh, w]
  for co in loop(ct_out):
    s = dst(1, depth=1); s[:] = 0.0
    for oh in loop(h_out):
      for g in loop(n_full): s[:] = s + dst(DY[co, oh, g*4 : g*4 + 4].reshape(1, 16, 16), dtype=F32, depth=1)
    r = dst(1, rows=1, depth=1)
    r[:] = sum_rows(s, r)
    if rem:
      s8 = dst(1, rows=rem * 4, depth=1); s8[:] = 0.0
      for oh in loop(h_out): s8[:] = s8 + dst(DY[co, oh, n_full*4 : w_out].reshape(1, rem * 4, 16), dtype=F32, depth=1)
      r_t = dst(1, rows=1, depth=1)
      r_t[:] = sfpu(lambda v: L.fold_rows(L.at(v, 0, 0) + L.at(v, 0, 4), Ops.ADD, 4), s8, like=r_t)
      r[:] = r + r_t
    DB[co:co+1] = r
  # 2. Transpose DY once into dyt[h_out, n_g, ct_out, 16, 16] BF16 (zero-padded tail tile if rem)
  z = dst(1, dtype=BF16); z[:] = 0
  zl = l1(z)
  zf_d = dst(1, dtype=F32); zf_d[:] = 0.0
  zf = l1(zf_d)
  dyt = l1(h_out, n_g, ct_out, dtype=BF16)
  if rem:
    tail_y = l1(1, dtype=BF16); tail_y[:] = z
    z8 = dst(1, rows=8, dtype=BF16); z8[:] = 0
  for co in loop(ct_out):
    for oh in loop(h_out):
      g0 = 0
      while g0 < n_full:
        gn = min(4, n_full - g0)
        xt = dst(gn, dtype=F32, depth=1)
        xt[:] = elwadd(transpose(DY[co, oh, g0*4 : (g0+gn)*4].reshape(gn, 16, 16)), zl, bcast=Broadcast.SCALAR)
        for gi in range(gn): dyt[oh, g0 + gi, co:co+1] = xt[gi:gi+1]
        g0 += gn
      if rem:
        tail_y.reshape(2, 8, 16)[0:1] = dst(DY[co, oh, n_full*4 : w_out].reshape(1, 8, 16), dtype=BF16)
        xt = dst(1, dtype=F32, depth=1)
        xt[:] = elwadd(transpose(tail_y), zl)
        dyt[oh, n_full, co:co+1] = xt
  # 3. For each chunk of xn = 2 (ct_out<=2) or 3 (ct_out==4) of (ci, kw): pack X once into xpack[h_in, n_g, xn],
  #    then accumulate dW^T[co, xi] = sum_{oh, g} dyt[oh, g, co] @ xpack[oh+kh, g, xi] across all kh and transpose once to DW.
  max_xn = 2 if ct_out <= 2 else 3
  n_full_c, rem_x = divmod(n_x, max_xn)
  xpack = l1(h_in, n_g, max_xn, dtype=BF16)
  dwt = l1(max_xn, dtype=F32)
  def split_xi(xi):
    if ct_in == 1: return 0, xi
    if max_xn == k: return xi // k, xi % k
    return (xi >= k).where(1, 0), (xi >= k).where(xi - k, xi)
  def run_chunk(xi0, xn):
    for j in loop(xn):
      ci_v, kw_v = (xi0 // k, j) if max_xn == k and xn == k else split_xi(xi0 + j)
      for ih in loop(h_in):
        g0 = 0
        while g0 < n_full:
          gn = min(4, n_full - g0)
          d = dst(X[ci_v, ih, g0*4 + kw_v : (g0+gn)*4 + kw_v].reshape(gn, 16, 16), dtype=BF16)
          for gi in range(gn): xpack[ih, g0 + gi, j:j+1] = d[gi:gi+1]
          g0 += gn
        if rem:
          xpack[ih, n_full, j].reshape(2, 8, 16)[0:1] = dst(X[ci_v, ih, n_full*4 + kw_v : w_out + kw_v].reshape(1, 8, 16), dtype=BF16)
          xpack[ih, n_full, j].reshape(2, 8, 16)[1:2] = z8
    for kh in loop(k):
      acc = dst(ct_out, xn, depth=1)
      acc[:] = 0.0
      for oh in loop(h_out):
        for g in loop(n_g):
          acc += mvmul(xpack[oh + kh, g, 0:xn], dyt[oh, g, 0:ct_out], phases=phases)
      for co in range(ct_out):
        dwt[0:xn] = acc[co, 0:xn]
        tr = dst(xn, dtype=F32, depth=1)
        tr[:] = elwadd(transpose(dwt[0:xn]), zf, bcast=Broadcast.SCALAR)
        for j in range(xn):
          ci_v, kw_v = (xi0 // k, j) if max_xn == k and xn == k else split_xi(xi0 + j)
          DW[kh, kw_v, ci_v, co:co+1] = tr[j:j+1]
  for ci_blk in loop(n_full_c): run_chunk(ci_blk * max_xn, max_xn)
  if rem_x: run_chunk(n_full_c * max_xn, rem_x)

@kernel(cores=1)
def adam_schedule(opt, *, b1, b2):
  """Advance bias-correction powers in opt[16]: [b1^t, b2^t, lr, 1/(1-b1^t), 1/(1-b2^t), lr/(1-b1^t)]."""
  lo = l1(tiles(opt, 1, rows=1))
  db1, db2, dlr = dst(1, rows=1), dst(1, rows=1), dst(1, rows=1)
  db1[:], db2[:], dlr[:] = scalar(lo, 0), scalar(lo, 1), scalar(lo, 2)
  db1 *= b1
  db2 *= b2
  bc1, bc2 = dst(M.recip(1.0 - db1)), dst(M.recip(1.0 - db2))
  lane, out = L.lane(), dst(1, rows=1)
  out[:] = lane.eq(0).where(db1, lane.eq(1).where(db2, lane.eq(2).where(dlr, 0.0)))
  out[:] = lane.eq(3).where(bc1, lane.eq(4).where(bc2, lane.eq(5).where(dlr * bc1, out)))
  tiles(opt, 1, rows=1)[:] = out

@kernel(cores=lambda *, n_tiles, **_: min(grid().workers, n_tiles))
def adam_step_w(p, g_cols, g_out, m, v, w_bf16, opt, *, n_tiles, ncols, b1, b2, eps):
  """Sum ncols column-reduced grad partials per tile in parallel, run FP32 Adam, write p, g_out, and BF16 w_bf16."""
  lo = l1(tiles(opt, 1, rows=1))
  step_size, bc2_inv = scalar(lo, 5), scalar(lo, 4)
  P, M_, V, WB = tiles(p, n_tiles), tiles(m, n_tiles), tiles(v, n_tiles), tiles(w_bf16, n_tiles, dtype=BF16)
  GC, GO = tiles(g_cols, ncols, n_tiles), tiles(g_out, n_tiles)
  for i in grid_jobs(n_tiles):
    dg = dst(1, depth=1)
    dg[:] = 0.0
    for col_i in loop(ncols): dg += dst(l1(GC[col_i, i:i+1], depth=2), depth=1)
    GO[i:i+1] = l1(dg, depth=2)
    dp = dst(l1(P[i:i+1], depth=2), depth=1)
    dm, dv = dst(l1(M_[i:i+1], depth=2), depth=1), dst(l1(V[i:i+1], depth=2), depth=1)
    dm[:] = dm * b1 + dg * (1.0 - b1)
    dv[:] = dv * b2 + dg * dg * (1.0 - b2)
    dp[:] = dp - dm * step_size * M.recip(M.sqrt(dv * bc2_inv) + eps)
    P[i:i+1], M_[i:i+1], V[i:i+1] = l1(dp, depth=2), l1(dm, depth=2), l1(dv, depth=2)
    WB[i:i+1] = l1(dp, dtype=BF16, depth=2)

@kernel(cores=lambda *, n_tiles, **_: min(grid().workers, n_tiles))
def adam_step_vec(p, g_cols, g_out, m, v, opt, *, n_tiles, ncols, b1, b2, eps):
  """Sum ncols column-reduced grad partials (or 1 for BN) and run FP32 Adam on 1-row vectors."""
  lo = l1(tiles(opt, 1, rows=1))
  step_size, bc2_inv = scalar(lo, 5), scalar(lo, 4)
  P, M_, V = (tiles(t, n_tiles, rows=1) for t in (p, m, v))
  GC, GO = tiles(g_cols, ncols, n_tiles, rows=1), tiles(g_out, n_tiles, rows=1)
  for i in grid_jobs(n_tiles):
    dg = dst(1, rows=1, depth=1)
    dg[:] = 0.0
    for col_i in loop(ncols): dg += dst(GC[col_i, i:i+1], depth=1)
    GO[i:i+1] = dg
    dp, dm, dv = dst(P[i:i+1], depth=1), dst(M_[i:i+1], depth=1), dst(V[i:i+1], depth=1)
    dm[:] = dm * b1 + dg * (1.0 - b1)
    dv[:] = dv * b2 + dg * dg * (1.0 - b2)
    dp[:] = dp - dm * step_size * M.recip(M.sqrt(dv * bc2_inv) + eps)
    P[i:i+1], M_[i:i+1], V[i:i+1] = dp, dm, dv

@kernel(cores=lambda *, nc, **_: nc)
def sync_params_l1(*pairs, nc):
  """One launch refreshes the per-core copies in model order."""
  for src, dest in zip(pairs[::2], pairs[1::2]):
    dest[:] = mcast_rows(src.reshape(dest.shape))

# =============================================================================
# Layers, Model, Optimizer, and Dataset
# =============================================================================

def tt(a:np.ndarray, dtype=None) -> Tensor:
  return Tensor(np.ascontiguousarray(a), dtype=dtype).realize()
def zeros(*shape:int, dtype=np.float32) -> Tensor: return tt(np.zeros(shape, dtype))

class Conv2d:
  def __init__(self, c_in:int, c_out:int, k:int, h_in:int, w_in:int, nc:int, rng:np.random.Generator, relu:bool=True, need_dx:bool=True, phases:int=3):
    self.c_in, self.c_out, self.k, self.h_in, self.w_in, self.nc, self.relu, self.need_dx, self.phases = c_in, c_out, k, h_in, w_in, nc, relu, need_dx, phases
    self.ct_in, self.ct_out = -(-c_in // 16), -(-c_out // 16)
    self.h_out, self.w_out = h_in - k + 1, w_in - k + 1
    self.n_wt = k * k * self.ct_in * self.ct_out
    bound = 1.0 / math.sqrt(c_in * k * k)
    w = np.zeros((k, k, self.ct_in * 16, self.ct_out * 16), np.float32)
    w[:, :, :c_in, :c_out] = rng.uniform(-bound, bound, (k, k, c_in, c_out)).astype(np.float32)
    w = w.reshape(k, k, self.ct_in, 16, self.ct_out, 16).transpose(0, 1, 2, 4, 3, 5)
    b = np.zeros(self.ct_out * 16, np.float32)
    b[:c_out] = rng.uniform(-bound, bound, c_out).astype(np.float32)
    self.w_f32, self.b_f32 = tt(w), tt(b)
    self.w_bf16 = tt(w, BF16)
    self.ncols = (nc + 9) // 10
    self.dw, self.db = zeros(*w.shape), zeros(self.ct_out, 16)
    self.dw_cols, self.db_cols = zeros(self.ncols, *w.shape), zeros(self.ncols, self.ct_out, 16)
    self.w_l1 = l1_tensor(*w.shape, dtype=BF16).fill_l1(w)
    self.b_l1 = l1_tensor(self.ct_out, 16, dtype=F32).fill_l1(b)
    self.y_l1 = None

  def params(self):
    return [(self.w_f32, self.dw_cols, self.dw, self.w_bf16, self.n_wt, 16, self.ncols),
            (self.b_f32, self.db_cols, self.db, None, self.ct_out, 1, self.ncols)]

class BatchNorm:
  def __init__(self, c:int, h:int, w:int, nc:int, eps:float=1e-5, momentum:float=0.1):
    self.c, self.hw, self.nc, self.ct, self.eps, self.mom = c, h * w, nc, -(-c // 16), eps, momentum
    w0, b0 = np.ones((self.ct, 16), np.float32), np.zeros((self.ct, 16), np.float32)
    self.w_f32, self.b_f32 = tt(w0), tt(b0)
    self.dw, self.db = zeros(self.ct, 16), zeros(self.ct, 16)
    self.w_l1 = l1_tensor(self.ct, 16, dtype=F32).fill_l1(w0)
    self.b_l1 = l1_tensor(self.ct, 16, dtype=F32).fill_l1(b0)
    self.rmean_l1 = l1_tensor(self.ct, 16, dtype=F32).fill_l1(b0)
    self.rvar_l1 = l1_tensor(self.ct, 16, dtype=F32).fill_l1(w0)
    self.stat_l1 = l1_tensor(2, self.ct, 16, dtype=F32)
    self.gstat_l1 = l1_tensor(2, self.ct, 16, dtype=F32)

  def params(self): return [(self.w_f32, self.dw, self.dw, None, self.ct, 1, 1), (self.b_f32, self.db, self.db, None, self.ct, 1, 1)]

class MaxPool2d:
  def __init__(self, c:int, h_in:int, w_in:int, nc:int):
    self.h_out, self.w_out, self.nc, self.ct = h_in // 2, w_in // 2, nc, -(-c // 16)
    self.y_l1 = l1_tensor(self.ct, self.h_out, self.w_out, B_CORE, 16, dtype=BF16)
    self.mask_l1 = l1_tensor(self.ct, self.h_out, self.w_out, B_CORE, 16, dtype=I32)

  def params(self): return []

class Adam:
  def __init__(self, params, lr:float=1e-3, b1:float=0.9, b2:float=0.999, eps:float=1e-8):
    self.params, self.b1, self.b2, self.eps = params, b1, b2, eps
    self.m = [zeros(n * rows * 16) for _, _, _, _, n, rows, _ in params]
    self.v = [zeros(n * rows * 16) for _, _, _, _, n, rows, _ in params]
    state = np.zeros(16, np.float32); state[0], state[1], state[2] = 1.0, 1.0, lr
    self.opt = tt(state)

  def step(self):
    adam_schedule(self.opt, b1=self.b1, b2=self.b2)
    for (p, gc, go, wb, n, rows, ncols), m, v in zip(self.params, self.m, self.v):
      if wb is not None: adam_step_w(p, gc, go, m, v, wb, self.opt, n_tiles=n, ncols=ncols, b1=self.b1, b2=self.b2, eps=self.eps)
      else: adam_step_vec(p, gc, go, m, v, self.opt, n_tiles=n, ncols=ncols, b1=self.b1, b2=self.b2, eps=self.eps)

class Model:
  def __init__(self, bs:int=512, lr:float=1e-3, seed:int=0, phases:int=3):
    assert bs % B_CORE == 0 and bs // B_CORE <= grid().workers, f"BS must be a multiple of {B_CORE} up to {grid().workers * B_CORE}, got {bs}"
    self.bs, self.nc, self.phases, rng = bs, bs // B_CORE, phases, np.random.default_rng(seed)
    self.c1 = Conv2d(1, 32, 5, 28, 28, self.nc, rng, relu=True, need_dx=False, phases=phases)
    self.c2 = Conv2d(32, 32, 5, 24, 24, self.nc, rng, relu=True, phases=phases)
    self.bn1 = BatchNorm(32, 20, 20, self.nc)
    self.p1 = MaxPool2d(32, 20, 20, self.nc)
    self.c3 = Conv2d(32, 64, 3, 10, 10, self.nc, rng, relu=True, phases=phases)
    self.c4 = Conv2d(64, 64, 3, 8, 8, self.nc, rng, relu=True, phases=phases)
    self.bn2 = BatchNorm(64, 6, 6, self.nc)
    self.p2 = MaxPool2d(64, 6, 6, self.nc)
    self.lin = Conv2d(576, 10, 1, 1, 1, self.nc, rng, relu=False, phases=phases)
    self.layers = [self.c1, self.c2, self.bn1, self.p1, self.c3, self.c4, self.bn2, self.p2, self.lin]
    self.opt = Adam([p for l in self.layers for p in l.params()], lr=lr)
    # One-hot gather projection shared by all batches
    proj_np = np.zeros((16, 16, 16), np.float32)
    for q in range(16): proj_np[q, q, 0] = 1.0
    self.proj_l1 = l1_tensor(16, 16, 16, dtype=BF16).fill_l1(proj_np)
    self.loss, self.hits = zeros(16), zeros(self.nc, B_CORE, 16)

  def _forward(self, images, labels, ids, training):
    nc = self.nc
    def conv(x, layer):
      layer.y_l1 = conv2d_l1_fwd(x, layer.w_l1, layer.b_l1, out=layer.y_l1, nc=nc, relu=layer.relu, phases=self.phases)
      return layer.y_l1
    def pool(x, bn, pool):
      if training:
        bn_l1_fwd_local(x, bn.stat_l1, nc=nc, hw=bn.hw, ct=bn.ct)
        sync_stats(bn.stat_l1, nc=nc)
      y = l1_like(x)
      bn_l1_fwd_apply(x, bn.w_l1, bn.b_l1, bn.rmean_l1, bn.rvar_l1, bn.stat_l1, y,
                      nc=nc, hw=bn.hw, ct=bn.ct, eps=bn.eps, mom=bn.mom, training=training)
      maxpool_l1_fwd(y, pool.y_l1, pool.mask_l1, nc=nc, h_out=pool.h_out, w_out=pool.w_out, ct=pool.ct)
      return pool.y_l1
    x, y = gather_mnist_l1(images, labels, ids, self.proj_l1, nc=nc)
    h = pool(conv(conv(x, self.c1), self.c2), self.bn1, self.p1)
    h = pool(conv(conv(h, self.c3), self.c4), self.bn2, self.p2)
    logits = l1_like(h, shape=(1,B_CORE,16), dtype=F32)
    linear_l1_fwd(h, self.lin.w_l1, self.lin.b_l1, logits, nc=nc, ct_in=self.lin.ct_in, phases=self.phases)
    return x, y, logits

  @TinyJit
  def _train_step(self, x_all:Tensor, y_all:Tensor, ids:Tensor) -> Tensor:
    nc, ph = self.nc, self.phases
    def reduce_params(layer, dw, db):
      allreduce_y_to_dram(dw, layer.dw_cols, nc=nc, n_tiles=layer.n_wt, rows=16)
      allreduce_y_to_dram(db, layer.db_cols, nc=nc, n_tiles=layer.ct_out, rows=1)

    def conv_backward(dy, x, layer):
      relu_l1_bwd(dy, layer.y_l1, nc=nc, n_tiles=dy.numel() // 256)
      dw, db = l1_like(layer.w_l1, dtype=F32), l1_like(layer.b_l1)
      shape = dict(nc=nc, h_in=layer.h_in, w_in=layer.w_in, ct_in=layer.ct_in, ct_out=layer.ct_out, k=layer.k, phases=ph)
      conv2d_l1_bwd_w(x, dy, dw, db, **shape)
      reduce_params(layer, dw, db)
      if layer.need_dx:
        dx = l1_like(x)
        conv2d_l1_bwd_x(dy, layer.w_l1, dx, **shape)
        return dx

    def pool_backward(dy, x, bn, pool):
      g, dx = l1_like(x), l1_like(x)
      maxpool_l1_bwd(dy, pool.mask_l1, g, nc=nc, h_out=pool.h_out, w_out=pool.w_out, ct=pool.ct)
      bn_l1_bwd_local(g, x, bn.stat_l1, bn.gstat_l1, nc=nc, hw=bn.hw, ct=bn.ct)
      sync_stats(bn.gstat_l1, nc=nc)
      bn_l1_bwd_dx(g, x, bn.w_l1, bn.stat_l1, bn.gstat_l1, dx, bn.dw, bn.db, nc=nc, hw=bn.hw, ct=bn.ct)
      return dx

    x, labels, logits = self._forward(x_all, y_all, ids, True)
    grad = l1_like(logits, dtype=BF16)
    ce_l1_fwd_bwd(logits, labels, grad, l1_tensor(16), self.loss, nc=nc, n_classes=10)
    g, dw, db = l1_like(self.p2.y_l1), l1_like(self.lin.w_l1, dtype=F32), l1_like(self.lin.b_l1)
    linear_l1_bwd(self.p2.y_l1, self.lin.w_l1, grad, g, dw, db, nc=nc, ct_in=self.lin.ct_in, phases=ph)
    reduce_params(self.lin, dw, db)
    g = pool_backward(g, self.c4.y_l1, self.bn2, self.p2)
    g = conv_backward(g, self.c3.y_l1, self.c4)
    g = conv_backward(g, self.p1.y_l1, self.c3)
    g = pool_backward(g, self.c2.y_l1, self.bn1, self.p1)
    g = conv_backward(g, self.c1.y_l1, self.c2)
    conv_backward(g, x, self.c1)
    self.opt.step()
    pairs = [(getattr(layer, "w_bf16", layer.w_f32), layer.w_l1, layer.b_f32, layer.b_l1)
             for layer in self.layers if not isinstance(layer, MaxPool2d)]
    sync_params_l1(*(t for pair in pairs for t in pair), nc=nc)
    return self.loss

  @TinyJit
  def _eval_step(self, x_all:Tensor, y_all:Tensor, ids:Tensor) -> Tensor:
    _, labels, logits = self._forward(x_all, y_all, ids, False)
    eval_l1_correct(logits, labels, self.hits, nc=self.nc, n_classes=10)
    return self.hits

  def train_step(self, x_all:Tensor, y_all:Tensor, ids:Tensor) -> float:
    return float(self._train_step(x_all, y_all, ids).numpy()[0])

  def get_test_acc(self, x_test:Tensor, y_test:Tensor, n_test:int) -> float:
    correct = 0.0
    for start in range(0, n_test, self.bs):
      n = min(self.bs, n_test - start)
      idx = np.zeros((self.nc, 16), np.int32)
      idx[:, :B_CORE] = (np.arange(start, start + self.bs, dtype=np.int32) % n_test).reshape(self.nc, B_CORE)
      hits = self._eval_step(x_test, y_test, tt(idx)).numpy().reshape(self.bs, 16)[:, 0]
      correct += float(hits[:n].sum())
    # Training needs the L1 scratch used by the evaluation replay.
    if self._eval_step.captured: self._eval_step.captured.free_intermediates()
    return correct / n_test * 100.0

def load_mnist(fashion:bool=False) -> tuple[Tensor, Tensor, Tensor, Tensor, int, int]:
  base = "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/" if fashion else "https://storage.googleapis.com/cvdf-datasets/mnist/"
  def get(name:str) -> bytes:
    url = base + name
    fn = hashlib.md5(url.encode("utf-8")).hexdigest() + ".gunzip"
    for d in (pathlib.Path(cache_dir) / "downloads", pathlib.Path.home() / ".cache/tinygrad/downloads"):
      if (p := d / fn).is_file(): return p.read_bytes()
    dst_p = pathlib.Path(cache_dir) / "downloads" / fn
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "tinybh"}), timeout=30) as r:
      raw = gzip.decompress(r.read())
    dst_p.write_bytes(raw)
    return raw
  def parse_x(b:bytes) -> np.ndarray:
    return np.frombuffer(b, np.uint8, offset=16).reshape(-1, 784).astype(np.float32)
  def parse_y(b:bytes) -> np.ndarray:
    return np.repeat(np.frombuffer(b, np.uint8, offset=8).astype(np.int32)[:, None], 16, axis=1)
  x_tr, y_tr = parse_x(get("train-images-idx3-ubyte.gz")), parse_y(get("train-labels-idx1-ubyte.gz"))
  x_te, y_te = parse_x(get("t10k-images-idx3-ubyte.gz")), parse_y(get("t10k-labels-idx1-ubyte.gz"))
  return tt(x_tr, BF16), tt(y_tr), tt(x_te, BF16), tt(y_te), len(x_tr), len(x_te)

# =============================================================================
# Numerical check against FP64 numpy reference
# =============================================================================

def check_numerical():
  bs, nc, lr = 32, 8, 1e-3
  rng = np.random.default_rng(42)
  x_np = rng.uniform(0.0, 1.0, (bs, 784)).astype(np.float32)
  y_np = rng.integers(0, 10, (bs,), dtype=np.int32)
  ids = np.zeros((nc, 16), np.int32); ids[:, :B_CORE] = np.arange(bs, dtype=np.int32).reshape(nc, B_CORE)
  x_all, y_all, ids_t = tt(x_np, BF16), tt(np.repeat(y_np[:, None], 16, axis=1)), tt(ids)
  model = Model(bs=bs, lr=lr, seed=7)

  def unpack_w(l:Conv2d, t:Tensor) -> np.ndarray:
    w = t.numpy().reshape(l.k, l.k, l.ct_in, l.ct_out, 16, 16).transpose(0, 1, 2, 4, 3, 5)
    return w.reshape(l.k, l.k, l.ct_in * 16, l.ct_out * 16)[:, :, :l.c_in, :l.c_out].astype(np.float64)
  def read_l1_act(t:Tensor, ct:int, h:int, w:int, c:int) -> np.ndarray:
    cores_a = np.stack([t.read_core(ci).reshape(ct, h, w, B_CORE, 16) for ci in range(nc)], 0)
    return cores_a.transpose(0, 4, 2, 3, 1, 5).reshape(bs, h, w, ct * 16)[:, :, :, :c]

  init_params = [(unpack_w(l, l.w_f32), l.b_f32.numpy().ravel()[:l.c_out].astype(np.float64)) if isinstance(l, Conv2d) else
                 (l.w_f32.numpy().ravel()[:l.c].astype(np.float64), l.b_f32.numpy().ravel()[:l.c].astype(np.float64)) if isinstance(l, BatchNorm) else ()
                 for l in model.layers]
  loss_tt = float(model._train_step(x_all, y_all, ids_t).numpy()[0])

  a = x_np.reshape(bs, 28, 28, 1).astype(np.float64)
  cache = []
  for l, p in zip(model.layers, init_params):
    if isinstance(l, Conv2d):
      w, b = p
      if l.k == 1 and l.h_in == 1: a = a.reshape(bs, 3, 3, 4, 16).transpose(0, 3, 1, 2, 4).reshape(bs, 1, 1, l.c_in)
      out = np.zeros((bs, l.h_out, l.w_out, l.c_out), np.float64)
      for kh in range(l.k):
        for kw in range(l.k): out += np.einsum("bhwi,io->bhwo", a[:, kh:kh+l.h_out, kw:kw+l.w_out], w[kh, kw])
      out += b
      if l.relu: out = np.maximum(out, 0.0)
      cache.append((a, out))
      a = out
    elif isinstance(l, BatchNorm):
      w, b = p
      mean = a.mean((0, 1, 2))
      var = ((a - mean) ** 2).mean((0, 1, 2))
      invstd = 1.0 / np.sqrt(var + l.eps)
      out = (a - mean) * invstd * w + b
      cache.append((a, mean, invstd))
      a = out
    elif isinstance(l, MaxPool2d):
      p4 = np.stack([a[:, 0::2, 0::2], a[:, 0::2, 1::2], a[:, 1::2, 0::2], a[:, 1::2, 1::2]], 0)
      idx_ref = np.argmax(p4, axis=0)
      idx_tt = read_l1_act(l.mask_l1, l.ct, l.h_out, l.w_out, l.ct * 16)
      assert float(np.mean(idx_tt != idx_ref)) < 2e-2, f"maxpool mask diff {np.mean(idx_tt != idx_ref)}"
      out = np.take_along_axis(p4, idx_tt[None], axis=0)[0]
      cache.append((idx_tt,))
      a = out

  logits_ref = a[:, 0, 0, :]
  shift = logits_ref - logits_ref.max(1, keepdims=True)
  probs = np.exp(shift) / np.exp(shift).sum(1, keepdims=True)
  loss_ref = float(-np.log(probs[np.arange(bs), y_np]).mean())
  print(f"loss: tt={loss_tt:.6f} ref={loss_ref:.6f} abs_err={abs(loss_tt - loss_ref):.2e}")
  assert abs(loss_tt - loss_ref) < 2e-2, f"loss mismatch: {loss_tt} vs {loss_ref}"

  g = probs.copy(); g[np.arange(bs), y_np] -= 1.0; g = (g / bs)[:, None, None, :]
  for idx_l in range(len(model.layers) - 1, -1, -1):
    l, p, c = model.layers[idx_l], init_params[idx_l], cache[idx_l]
    if isinstance(l, Conv2d):
      w, _ = p; x_in, y_out = c
      if l.relu:
        y_tt = read_l1_act(l.y_l1, l.ct_out, l.h_out, l.w_out, l.c_out)
        assert float(np.mean((y_tt > 0.0) != (y_out > 0.0))) < 2e-2
        g = np.where(y_tt > 0.0, g, 0.0)
      dw_ref = np.zeros_like(w)
      for kh in range(l.k):
        for kw in range(l.k): dw_ref[kh, kw] = np.einsum("bhwi,bhwo->io", x_in[:, kh:kh+l.h_out, kw:kw+l.w_out], g)
      db_ref = g.sum((0, 1, 2))
      dw_tt, db_tt = unpack_w(l, l.dw), l.db.numpy().ravel()[:l.c_out].astype(np.float64)
      dw_err = np.linalg.norm(dw_tt - dw_ref) / max(1e-12, np.linalg.norm(dw_ref))
      db_err = np.linalg.norm(db_tt - db_ref) / max(1e-12, np.linalg.norm(db_ref))
      w_adam_ref = w - lr * dw_tt / (np.abs(dw_tt) + model.opt.eps)
      adam_err = float(np.max(np.abs(unpack_w(l, l.w_f32) - w_adam_ref)))
      print(f"  layer {idx_l} Conv2d({l.c_in}->{l.c_out}, k={l.k}): dw_rel={dw_err:.2e} db_rel={db_err:.2e} adam_err={adam_err:.2e}")
      assert dw_err < 6e-2 and db_err < 6e-2 and adam_err < 1e-5
      if l.need_dx:
        dx = np.zeros_like(x_in)
        for kh in range(l.k):
          for kw in range(l.k): dx[:, kh:kh+l.h_out, kw:kw+l.w_out] += np.einsum("bhwo,io->bhwi", g, w[kh, kw])
        g = dx.reshape(bs, 4, 3, 3, 16).transpose(0, 2, 3, 1, 4).reshape(bs, 3, 3, 64) if l.k == 1 and l.h_in == 1 else dx
    elif isinstance(l, BatchNorm):
      w, _ = p; x_in, mean, invstd = c
      x_hat = (x_in - mean) * invstd
      dw_ref, db_ref = (g * x_hat).sum((0, 1, 2)), g.sum((0, 1, 2))
      dw_err = np.linalg.norm(l.dw.numpy().ravel()[:l.c] - dw_ref) / max(1e-12, np.linalg.norm(dw_ref))
      db_err = np.linalg.norm(l.db.numpy().ravel()[:l.c] - db_ref) / max(1e-12, np.linalg.norm(db_ref))
      print(f"  layer {idx_l} BatchNorm({l.c}): dw_rel={dw_err:.2e} db_rel={db_err:.2e}")
      assert dw_err < 6e-2 and db_err < 6e-2
      n_elem = x_in.shape[0] * x_in.shape[1] * x_in.shape[2]
      g = (w * invstd) * (g - (db_ref + x_hat * dw_ref) / n_elem)
    elif isinstance(l, MaxPool2d):
      (midx,) = c
      dx = np.zeros((bs, 2 * l.h_out, 2 * l.w_out, g.shape[-1]), np.float64)
      for i, (dh, dw) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))): dx[:, dh::2, dw::2] = np.where(midx == i, g, 0.0)
      g = dx
  print("NUMERICAL CHECK PASSED!")

def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--check", action="store_true", help="verify forward + backward gradients against FP64 numpy")
  args = ap.parse_args()
  if args.check: return check_numerical()

  bs, steps, lr = getenv("BS", 512), getenv("STEPS", 70), float(getenv("LR", "1e-3"))
  fashion, seed, phases = bool(getenv("FASHION", 0)), getenv("SEED", 0), getenv("PHASES", 3)
  x_train, y_train, x_test, y_test, n_train, n_test = load_mnist(fashion=fashion)
  model = Model(bs=bs, lr=lr, seed=seed, phases=phases)
  rng = np.random.default_rng(seed)

  test_acc, t0, step_times = float("nan"), time.perf_counter(), []
  ids_buf = np.zeros((model.nc, 16), np.int32)
  for i in range(steps):
    GlobalCounters.reset()
    ids_buf[:, :B_CORE] = rng.integers(0, n_train, (model.nc, B_CORE), dtype=np.int32)
    ids_t = tt(ids_buf)
    ts = time.perf_counter()
    loss = model.train_step(x_train, y_train, ids_t)
    Device[Device.DEFAULT].synchronize()
    if i >= 2: step_times.append(time.perf_counter() - ts)
    if i % 10 == 9 or i == steps - 1: test_acc = model.get_test_acc(x_test, y_test, n_test)
    if i % 10 == 9 or i == steps - 1:
      print(f"step {i+1:3d}/{steps}: loss {loss:6.3f}  test_accuracy {test_acc:5.2f}%", flush=True)

  med_ms = np.median(step_times) * 1e3 if step_times else float("nan")
  print(f"\nfinal test_accuracy: {test_acc:.2f}% ({steps} steps, BS={bs}, NC={model.nc}, median {med_ms:.2f} ms/step = {1e3/med_ms:.1f} steps/s, total {time.perf_counter() - t0:.2f}s)")
  if target := float(getenv("TARGET_EVAL_ACC_PCT", "0.0")):
    if test_acc >= target and test_acc != 100.0: print(colored(f"{test_acc=} >= {target}", "green"))
    else: raise ValueError(colored(f"{test_acc=} < {target}", "red"))

if __name__ == "__main__": main()
