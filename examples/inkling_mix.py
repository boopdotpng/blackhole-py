"""Tile primitives shared by the single-panel and multi-panel Inkling kernels."""
import math
import tinybh as bh
from tinybh import dtypes

D = 2304
DT = D // 32
EPS = 1e-6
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


def read_vectors(blocks, cur, lx, *, nb, b0, panels, p, pi, c, cur_dtype=dtypes.fp32, max_nv=None):
  stride = (nb + 1) if max_nv is None else max_nv
  base = pi * stride * 4096
  for j in indices(nb):
    bh.dma_read(lx, blocks, 4096, l1_off=base + j * 4096, ext_off=(((b0 + j) * panels + p) * DT + c) * 4096)
  size = TILE_BYTES[cur_dtype]
  bh.dma_read(lx, cur, size, l1_off=base + nb * 4096, ext_off=(p * DT + c) * size)


def _vectors(lx, nb, pi, cur_dtype, stride):
  def load(j):
    fmt = cur_dtype if isinstance(j, int) and j == nb else dtypes.fp32
    return bh.load(lx, fmt, faces=8, off=(pi * stride + j) * 4096)
  # When the last vector has a different storage format its unpack configuration is static.
  each = indices if cur_dtype is dtypes.fp32 else range
  return each, load


def mix_stats(lx, lq, lst, *, nb, nq, pi=0, cur_dtype=dtypes.fp32, gram=True, max_nv=None):
  nv = nb + 1
  stride = nv if max_nv is None else max_nv
  if isinstance(nb, int) and isinstance(nq, int):
    assert mix_nstat(nb, nq, gram) <= 32
  each, load = _vectors(lx, nb, pi, cur_dtype, stride)
  packed = bh.zeros(8)
  for j in each(nv):
    x = load(j)
    bh.col_insert(packed, bh.tile_sum(x * x), j)
  pair_end = nv
  if gram:
    for j in each(nv - 1):
      x = load(j)
      for t in (range(j + 1, nv) if each is range else bh_range(j + 1, nv)):
        bh.col_insert(packed, bh.tile_sum(x * load(t)), nv + ((j * (2 * nv - j - 1)) >> 1) + t - j - 1)
    pair_end = nv + ((nv * (nv - 1)) >> 1)
  for q in indices(nq):
    query = bh.load(lq, dtypes.fp32, faces=8, off=q * 4096)
    for j in each(nv):
      bh.col_insert(packed, bh.tile_sum(query * load(j)), pair_end + q * nv + j)
  bh.store(lst, packed, dtypes.fp32, off=pi * 4096)


def bh_range(start, stop):
  with bh.loop(start, stop) as i:
    yield i


def mix_apply(lx, lst, lrk, lc, *, nb, nq, pi=0, cur_dtype=dtypes.fp32, gram=True, max_nv=None, emit):
  nv = nb + 1
  stride = nv if max_nv is None else max_nv
  each, load = _vectors(lx, nb, pi, cur_dtype, stride)
  def tile(buf, i):
    return bh.load(buf, dtypes.fp32, faces=8, off=i * 4096)
  # Each phase writes a full array that the next phase reads across iterations.
  logits, exps = bh.l1(stride * 4096), bh.l1(stride * 4096)
  P = tile(lst, pi)
  for j in indices(nv):
    bh.store(lrk, bh.rsqrt(bh.col_bcast(P, j) * (1.0 / D) + EPS), dtypes.fp32, off=j * 4096)
  pair_end = nv + (((nv * (nv - 1)) >> 1) if gram else 0)
  for q in indices(nq):
    m = bh.vimm(float('-inf'), 8)
    for j in indices(nv):
      v = bh.col_bcast(P, pair_end + q * nv + j) * tile(lrk, j) * (1.0 / math.sqrt(D))
      bh.store(logits, v, dtypes.fp32, off=j * 4096)
      bh.maximum(m, v, out=m)
    total = bh.zeros(8)
    for j in indices(nv):
      v = bh.exp(tile(logits, j) - m)
      bh.store(exps, v, dtypes.fp32, off=j * 4096)
      total += v
    inv = bh.rcp(total)
    out = bh.zeros(8)
    for j in each(nv):
      coeff = tile(exps, j) * inv * tile(lrk, j)
      if gram: bh.store(lc, coeff, dtypes.fp32, off=j * 4096)
      out += load(j) * coeff
    normed = None
    if gram:
      n2 = bh.zeros(8)
      for j in indices(nv):
        cj = tile(lc, j)
        n2 += cj * cj * bh.col_bcast(P, j)
      for j in indices(nv - 1):
        cj = tile(lc, j)
        with bh.loop(j + 1, nv) as t:
          pair = nv + ((j * (2 * nv - j - 1)) >> 1) + t - j - 1
          n2 += cj * tile(lc, t) * bh.col_bcast(P, pair) * 2.0
      normed = out * bh.rsqrt(n2 * (1.0 / D) + EPS)
    emit(q, out, normed)


def mix_to_l1(lx, lst, lrk, lc, lo_h, lhr, *, nb, nq, pi=0, cur_dtype=dtypes.fp32, lo_h_base=0, max_nv=None):
  def write(q, out, normed):
    bh.store(lo_h, out, dtypes.fp32, off=lo_h_base + q * 4096)
    bh.store(lhr, normed, dtypes.bf16, off=q * 2048)
  mix_apply(lx, lst, lrk, lc, nb=nb, nq=nq, pi=pi, cur_dtype=cur_dtype, max_nv=max_nv, emit=write)
