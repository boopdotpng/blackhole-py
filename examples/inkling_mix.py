"""Tile primitives shared by the single-panel and multi-panel Inkling kernels."""
import math
import tinybh as bh
from tinybh import dtypes

D = 2304
DT = D // 32
EPS = 1e-6
PAIR_GRAM_COL = 13  # Last three columns in the left face hold norm0, norm1 and dot01.
TILE_BYTES = {dtypes.bfp4: 576, dtypes.bfp8: 1088, dtypes.bf16: 2048, dtypes.fp32: 4096}


def indices(n):
  """Trace a device loop, folding static empty and single-iteration ranges."""
  if isinstance(n, int):
    if n == 1:
      yield 0
    elif n > 1:
      with bh.loop(0, n) as i:
        yield i
  else:
    with bh.loop(0, n) as i:
      yield i


def mix_nstat(nb, nq, gram):
  nv = nb + 1
  return nv + (nv * (nv - 1) // 2 if gram else 0) + nq * nv


def read_vectors(blocks, cur, lx, *, nb, b0, panels, p, pi, c, cur_dtype=dtypes.fp32, max_nv=None, batch=True):
  stride = (nb + 1) if max_nv is None else max_nv
  base = pi * stride * 4096
  size = TILE_BYTES[cur_dtype]
  def _issue():
    for j in indices(nb):
      bh.dma_read(lx, blocks, 4096, l1_off=base + j * 4096, ext_off=(((b0 + j) * panels + p) * DT + c) * 4096)
    bh.dma_read(lx, cur, size, l1_off=base + nb * 4096, ext_off=(p * DT + c) * size)
  if batch:
    with bh.dma_batch(): _issue()
  else:
    _issue()


def _vectors(lx, nb, pi, cur_dtype, stride):
  def load(j):
    fmt = cur_dtype if isinstance(j, int) and j == nb else dtypes.fp32
    return bh.load(lx, fmt, faces=8, off=(pi * stride + j) * 4096)
  # When the last vector has a different storage format its unpack configuration is static.
  each = indices if cur_dtype is dtypes.fp32 else range
  return each, load


def mix_stats(lx, lq, lst, *, nb, nq, pi=0, cur_dtype=dtypes.fp32, gram=True, max_nv=None, pair_queries=False):
  nv = nb + 1
  stride = nv if max_nv is None else max_nv
  if isinstance(nb, int) and isinstance(nq, int):
    assert mix_nstat(nb, nq, gram) <= 32
  each, load = _vectors(lx, nb, pi, cur_dtype, stride)
  # Two-source message mixes keep the query scores in corresponding columns of
  # the left and right faces. Columns 13..15 hold the two norms and their dot.
  stat0 = PAIR_GRAM_COL if pair_queries else 0
  packed = bh.dst_zeros(8)
  for j in each(nv):
    x = load(j)
    bh.col_insert(packed, bh.tile_sum(x * x), stat0 + j)
  pair_end = nv
  if gram:
    for j in each(nv - 1):
      x = load(j)
      for t in (range(j + 1, nv) if each is range else bh_range(j + 1, nv)):
        bh.col_insert(packed, bh.tile_sum(x * load(t)), stat0 + nv + ((j * (2 * nv - j - 1)) >> 1) + t - j - 1)
    pair_end = nv + ((nv * (nv - 1)) >> 1)
  for q in indices(nq):
    query = bh.load(lq, dtypes.fp32, faces=8, off=q * 4096)
    for j in each(nv):
      col = j * 16 + q if pair_queries else pair_end + q * nv + j
      bh.col_insert(packed, bh.tile_sum(query * load(j)), col)
  bh.store(lst, packed, dtypes.fp32, off=pi * 4096)


def bh_range(start, stop):
  with bh.loop(start, stop) as i:
    yield i


def mix_pair_apply(lx, lst, *, nq, pi=0, max_nv, emit):
  """Compute all two-source message mixes together, one query per tile column."""
  stats = bh.load(lst, dtypes.fp32, faces=8, off=pi * 4096)
  inv_norm = bh.rsqrt(bh.maximum(stats, 0.0) * (1.0 / D) + EPS)
  right = bh.l1(4096)
  bh.l1_copy(right, 0, lst, pi * 4096 + 1024, 1024, stride=2048, count=2)
  ra, rb = bh.col_bcast(inv_norm, PAIR_GRAM_COL), bh.col_bcast(inv_norm, PAIR_GRAM_COL + 1)
  a = stats * ra * (1.0 / math.sqrt(D))
  b = bh.load(right, dtypes.fp32, faces=8) * rb * (1.0 / math.sqrt(D))
  peak = bh.maximum(a, b)
  ea, eb = bh.exp(a - peak), bh.exp(b - peak)
  inv_sum = bh.rcp(ea + eb)
  ca, cb = ea * inv_sum * ra, eb * inv_sum * rb
  n2 = ca * ca * bh.col_bcast(stats, PAIR_GRAM_COL) + cb * cb * bh.col_bcast(stats, PAIR_GRAM_COL + 1)
  n2 += ca * cb * bh.col_bcast(stats, PAIR_GRAM_COL + 2) * 2.0
  scale = bh.rsqrt(n2 * (1.0 / D) + EPS)
  x, y = (bh.load(lx, dtypes.fp32, faces=8, off=(pi * max_nv + j) * 4096) for j in (0, 1))
  for q in indices(nq):
    out = x * bh.col_bcast(ca, q) + y * bh.col_bcast(cb, q)
    emit(q, out, out * bh.col_bcast(scale, q))


def mix_apply(lx, lst, lrk=None, lc=None, *, nb, nq, pi=0, cur_dtype=dtypes.fp32, gram=True, max_nv=None, emit):
  """Packed-tile softmax + Gram norm in Dst: 1 rsqrt, 1 exp/query, 0 L1 spills for lrk/logits/exps/lc."""
  nv = nb + 1
  stride = nv if max_nv is None else max_nv
  each, load = _vectors(lx, nb, pi, cur_dtype, stride)
  P = bh.load(lst, dtypes.fp32, faces=8, off=pi * 4096)
  # Columns 0..nv-1 of RK hold rsqrt(||x_j||^2 / D + EPS) in one tile op.
  RK = bh.rsqrt(bh.maximum(P, 0.0) * (1.0 / D) + EPS)
  pair_end = nv + (((nv * (nv - 1)) >> 1) if gram else 0)
  inv_sqrt_d = 1.0 / math.sqrt(D)
  for q in indices(nq):
    # Pack <query_q, x_j> into columns 0..nv-1 of V, then compute all nv softmax coeffs in one packed tile C.
    V = bh.dst_zeros(8)
    for j in indices(nv):
      bh.col_insert(V, bh.col_bcast(P, pair_end + q * nv + j), j)
    V = V * RK * inv_sqrt_d
    bh.col_mask(V, bh.Cmp.GE, nv, -1e9)
    E = bh.exp(V - bh.tile_max(V))
    bh.col_mask(E, bh.Cmp.GE, nv, 0.0)
    C = E * bh.rcp(bh.tile_sum(E)) * RK
    out = bh.dst_zeros(8)
    if gram:
      # Share each broadcast coefficient between its output vector and its Gram row.
      n2 = bh.tile_sum(C * C * P)
      for j in each(nv):
        cj = bh.col_bcast(C, j)
        out += load(j) * cj
        with bh.loop(j + 1, nv) as t:
          pair = nv + ((j * (2 * nv - j - 1)) >> 1) + t - j - 1
          n2 += cj * bh.col_bcast(C, t) * bh.col_bcast(P, pair) * 2.0
      normed = out * bh.rsqrt(n2 * (1.0 / D) + EPS)
    else:
      for j in each(nv):
        out += load(j) * bh.col_bcast(C, j)
      normed = None
    emit(q, out, normed)


def mix_to_l1(lx, lst, lrk, lc, lo_h, lhr, *, nb, nq, pi=0, cur_dtype=dtypes.fp32, lo_h_base=0, max_nv=None):
  def write(q, out, normed):
    bh.store(lo_h, out, dtypes.fp32, off=lo_h_base + q * 4096)
    bh.store(lhr, normed, dtypes.bf16, off=q * 2048)
  mix_apply(lx, lst, lrk, lc, nb=nb, nq=nq, pi=pi, cur_dtype=cur_dtype, max_nv=max_nv, emit=write)
