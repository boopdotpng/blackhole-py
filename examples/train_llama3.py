"""Llama 3.2 1B trainer (forward, backward, AdamW, and 2-card DDP) on Blackhole.

Weights are stored tilized as [NB, KT, 4_n, 16_k, 16_n] (linear) and [DB, VT, 4_d, 16_v, 16_d] (tied embed/lm_head),
feeding 2D-multicast 4x4-MVMUL GEMMs. Activations are stored in tile order [MT, CT, 16_m, 16_c].

Offline verify (emit kernels):    python3 -m examples.train_llama3 --verify
Offline compile check:            python3 -m examples.train_llama3 --offline
Offline 1B compile check:         python3 -m examples.train_llama3 --offline-1b
Verify vs PyTorch FP64 (HW):      python3 -m examples.train_llama3 --check
Overfit mini Llama 3 (HW):        python3 -m examples.train_llama3 --overfit
Check two cards DDP (HW):         python3 -m examples.train_llama3 --check-ddp
Train full Llama 3 1B (HW):       python3 -m examples.train_llama3 --bs 16 --seq 512 --steps 5
"""
from __future__ import annotations

import argparse
import functools
import math
import time
from dataclasses import dataclass, replace

import numpy as np

import tinybh as bh
from tinybh import Buffer, dtypes
from tinybh.runtime import L1Overflow, P150, Queue, get_card, get_cluster

# =============================================================================
# Configuration
# =============================================================================


@dataclass(frozen=True)
class LlamaConfig:
  vocab_size: int = 128256
  hidden_size: int = 2048
  intermediate_size: int = 8192
  num_hidden_layers: int = 16
  num_attention_heads: int = 32
  num_key_value_heads: int = 8
  head_dim: int = 64
  rms_norm_eps: float = 1e-5
  rope_theta: float = 500000.0
  rope_scaling: bool = True
  tie_word_embeddings: bool = True

  def __post_init__(self):
    assert self.hidden_size % 64 == 0 and self.intermediate_size % 64 == 0 and self.vocab_size % 64 == 0
    assert self.head_dim % 32 == 0 and self.num_attention_heads * self.head_dim == self.hidden_size
    assert self.num_attention_heads % self.num_key_value_heads == 0
    assert (self.num_key_value_heads * self.head_dim) % 64 == 0

  @property
  def dt(self) -> int:
    return self.hidden_size // 16

  @property
  def db(self) -> int:
    return self.hidden_size // 64

  @property
  def ft(self) -> int:
    return self.intermediate_size // 16

  @property
  def fb(self) -> int:
    return self.intermediate_size // 64

  @property
  def vt(self) -> int:
    return self.vocab_size // 16

  @property
  def vb(self) -> int:
    return self.vocab_size // 64

  @property
  def hdt(self) -> int:
    return self.head_dim // 16

  @property
  def kvt(self) -> int:
    return (self.num_key_value_heads * self.head_dim) // 16

  @property
  def kvb(self) -> int:
    return (self.num_key_value_heads * self.head_dim) // 64

  @property
  def gqa_group(self) -> int:
    return self.num_attention_heads // self.num_key_value_heads


LLAMA3_1B = LlamaConfig()
DEFAULT_CHUNK_TILES = 512
LLAMA3_TINY = LlamaConfig(
  vocab_size=256,
  hidden_size=128,
  intermediate_size=256,
  num_hidden_layers=2,
  num_attention_heads=4,
  num_key_value_heads=2,
  head_dim=32,
  rope_scaling=False,
)


# =============================================================================
# Helpers & Layout Utilities
# =============================================================================


def pick_blk(n: int, cap: int = 4) -> int:
  for b in range(min(cap, n), 0, -1):
    if n % b == 0:
      return b
  return 1


def pick_ddp_plan(n_tiles: int, workers: int, *, max_nc: int | None = None, max_chunk: int = 32, min_blk: int = 4) -> tuple[int, int]:
  """Pick (nc, chunk) for fixed-trip TT-link exchange() in DDP AdamW kernels."""
  nc_cap = min(max_nc or workers, workers)
  if n_tiles <= nc_cap:
    return max(1, n_tiles), 1
  best = None
  for ch in (max_chunk, 48, 32, 24, 16, 12, 8, 4, 2, 1):
    if ch > max_chunk or (ch < min_blk and n_tiles >= min_blk):
      continue
    if n_tiles % ch != 0:
      continue
    count = n_tiles // ch
    nc = min(nc_cap, count)
    waves = math.ceil(count / nc)
    padded_tiles = waves * nc * ch
    score = padded_tiles * (1.0 + 2.0 / ch)
    if best is None or score < best[0]:
      best = (score, nc, ch)
  if best is not None:
    return best[1], best[2]
  ch = pick_blk(n_tiles, min(max_chunk, min_blk))
  return min(nc_cap, max(1, n_tiles // ch)), ch


@functools.cache
def gemm_plans(mb: int, nb: int, kt: int, grid_cols: int, grid_rows: int, grid_workers: int, out_bytes: int = 4):
  """Rank (rm, rn, slab, folded, nc, gc, gr) GEMM tile plans by busy-worker work and L1 reuse."""
  def rect_grid(m, n):
    gc = min(grid_cols, n)
    gr = min(grid_rows, m) if gc == 1 else grid_rows
    return gc, gr, gc * gr

  plans = []
  for rm in (1, 2, 4, 8):
    for rn in (1, 2, 4):
      if mb % rm or nb % rn:
        continue
      m, n = mb // rm, nb // rn
      gc, gr, nc = rect_grid(m, n)
      count = math.ceil(m / gr) * math.ceil(n / gc)
      folded = 0
      if (grid_cols, grid_rows) == P150.shape and m >= 16 and n >= 8:
        f1 = math.ceil(m / 16) * math.ceil(n / 8)
        if f1 <= count:
          count, folded, nc, gc, gr = f1, 1, grid_workers, 8, 16
      if (grid_cols, grid_rows) == P150.shape and nb > mb and m >= 8 and n >= 16:
        f2 = math.ceil(m / 8) * math.ceil(n / 16)
        if f2 < count:
          count, folded, nc, gc, gr = f2, 2, grid_workers, 16, 8
      # Keep L1 output accumulator bounded inside 1.5 MiB L1 budget with room for double-buffered slabs.
      if rm * rn * 16 * 256 * out_bytes > 512 * 1024:
        continue
      for slab in (32, 16, 8, 4):
        if kt % slab:
          continue
        if 2 * rn * slab * 4 * 512 > 256 * 1024:
          continue
        work = count * rm * rn
        score = work * (1.0 + 1.0 / slab + 0.25 / rm + 0.25 / rn)
        plans.append((score, rm, rn, slab, folded, nc, gc, gr))
  return tuple(plan[1:] for plan in sorted(plans))


def precompute_rope(seq_len: int, head_dim: int, theta: float = 500000.0, scaling: bool = True) -> tuple[np.ndarray, np.ndarray]:
  """Precompute half-split RoPE cos/sin tables tiled as [ST, head_dim//32, 16_s, 16_d] FP32."""
  assert seq_len % 16 == 0 and head_dim % 32 == 0
  half = head_dim // 2
  inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
  if scaling:
    factor, low_f, high_f, old_ctx = 32.0, 1.0, 4.0, 8192.0
    wavelen = 2.0 * math.pi / inv_freq
    hi_wl, lo_wl = old_ctx / high_f, old_ctx / low_f
    inv_freq_scaled = np.where(wavelen > lo_wl, inv_freq / factor, inv_freq)
    smooth = (old_ctx / wavelen - low_f) / (high_f - low_f)
    inv_freq = np.where((wavelen >= hi_wl) & (wavelen <= lo_wl), (1.0 - smooth) * inv_freq / factor + smooth * inv_freq, inv_freq_scaled)
  pos = np.arange(seq_len, dtype=np.float64)[:, None]
  freqs = pos * inv_freq[None, :]
  st, ht = seq_len // 16, half // 16
  cos = np.cos(freqs).astype(np.float32).reshape(st, 16, ht, 16).transpose(0, 2, 1, 3)
  sin = np.sin(freqs).astype(np.float32).reshape(st, 16, ht, 16).transpose(0, 2, 1, 3)
  return np.ascontiguousarray(cos), np.ascontiguousarray(sin)


def tile_weight(a: np.ndarray) -> np.ndarray:
  """[K, N] -> tilized [N//64, K//16, 4_n, 16_k, 16_n]."""
  k, n = a.shape
  return np.ascontiguousarray(a.reshape(k // 16, 16, n // 64, 4, 16).transpose(2, 0, 3, 1, 4))


def untile_weight(a: np.ndarray, k: int, n: int) -> np.ndarray:
  """[N//64, K//16, 4_n, 16_k, 16_n] -> [K, N]."""
  return a.reshape(n // 64, k // 16, 4, 16, 16).transpose(1, 3, 0, 2, 4).reshape(k, n)


def untile_2d(a: np.ndarray, r: int, c: int) -> np.ndarray:
  return a.reshape(r // 16, c // 16, 16, 16).transpose(0, 2, 1, 3).reshape(r, c)


def chunk_buf(x: Buffer, count: int, i: int) -> Buffer:
  """Zero-copy slice along the token axis, with the same layout during offline tracing."""
  if count == 1: return x
  rows, rem = divmod(x.shape[0], count)
  assert rem == 0
  size = x.nbytes // count
  out = Buffer((rows, *x.shape[1:]), x.dtype)
  return out if x.mem is None else out.replace(mem=x.mem.view(i * size, size))


# ***** 2D multicast GEMM *****

def _gemm_grid(g, mb, nb, rm, rn, folded, gc, gr):
  """Logical grid of 64x64 output blocks. Two P150 rectangles can cover 16x8 or 8x16."""
  c = g.core
  x, y = c.x, c.y
  if folded:
    # Rotate the last six rows so the second rectangle fits beside the first.
    # Inactive workers participate only in one-worker groups.
    a, b = x < 8, (x >= 8) & (y < 8)
    top = b.where(0, y)
    rows = g.rect(a.where(0, x), top, a.where(8, 1), b.where(8, 1),
                  root=(a.where(y % 8, x), b.where(x - 8, y)), noc=int(folded == 2))
    cols = g.rect(b.where(8, x), a.where(0, y), b.where(6, 1), a.where(10, 1),
                  root=(b.where(8 + (y + 1) % 6, x), a.where((x + 1) % 10, y)), noc=int(folded == 1))
    y, x = a.where(y, 10 + x - 8), a.where(x, y)
    if folded == 2: y, x, rows, cols = x, y, cols, rows
    active = a | b
  else:
    rows = g.rect(0, y, gc, 1, root=(y % gc, y))
    cols = g.rect(x, 0, 1, gr, root=(x, (x + 1) % gr), noc=1)
    active = c.id < c.count

  for wi in g.loop(math.ceil(mb / (gr * rm))):
    for wj in g.loop(math.ceil(nb / (gc * rn))):
      m, n = (wi * gr + y) * rm, (wj * gc + x) * rn
      ok_m, ok_n = active & (m < mb), active & (n < nb)
      yield ok_m.where(m, 0), ok_n.where(n, 0), ok_m & ok_n, rows, cols


def _pick_gemm_schedule(kt, rn, slab, sw_transpose):
  """Short initial slabs reduce startup. A longer final slab overlaps output DMA."""
  if sw_transpose: return slab, 2, 4, slab
  if kt >= 64 and slab == 16 and rn <= 4: slab = 8
  bs, stages = (4, 6) if kt >= 64 and slab == 8 else (2, 4)
  last = next((n for n in (48, 32, 16) if kt >= n + slab and (kt - n) % slab == 0 and rn * n * 2048 <= 1 << 18), slab)
  return slab, bs, stages, last


def gemm_4x4(g, a, b, *extra, out_dtype=dtypes.bf16, has_residual=False, add_out=False, T_b=False, tilized_out=False,
             transposed_faces=False, write_to=False, mb, nb, kt, rm, rn, slab, folded, gc, gr, phases):
  """Contract a K slab per Dst accumulator and add the slabs in L1. Fused dX takes two or three (dy, w) pairs."""
  initial = has_residual or add_out
  pairs = [(a, b)] if initial or write_to else list(zip((a, *extra[::2]), (b, *extra[1::2]), strict=True))
  shape = (nb, mb, 4, 4, 16, 16) if tilized_out else (mb, 4, nb, 4, 16, 16)
  out = extra[0] if add_out or write_to else g.dram(shape, out_dtype)
  sw_t = tilized_out and not transposed_faces
  for m, n, active, row, col in _gemm_grid(g, mb, nb, rm, rn, folded, gc, gr):
    partial = g.l1((rm, rn, 4, 4, 16, 16), out_dtype)
    for term, (x, w) in enumerate(pairs):
      length = kt if term == 0 else x.shape[2]
      size, b_stages, a_stages, last = _pick_gemm_schedule(length, rn, slab, sw_t)
      first = size if initial and length > last else None
      lo, hi = first or 0, length - (last or 0)
      cnt, rem = divmod(hi - lo, size)
      def _slabs():
        if first: yield 0, first, True, False
        if cnt:
          for bi in g.loop(cnt): yield lo + bi * size, size, False if first else bi == 0, False if last or rem else bi == cnt - 1
        if rem: yield hi - rem, rem, not first and not cnt, not last
        if last: yield hi, last, False, True
      for start, sl, is_first, tail in _slabs():
        load = initial and is_first
        span = slice(start, start + sl)
        if T_b: weights = w[start // 4:start // 4 + sl // 4, n:n + rn]
        elif tilized_out: weights = w[span, n:n + rn]
        else: weights = w[n:n + rn, span]
        right = weights.mcast(to=col, depth=1 if tail or load else b_stages)
        for r in g.loop(rm):
          left = (x[span, m + r] if tilized_out else x[m + r, :, span]).mcast(to=row, depth=2 if tail or load else a_stages)
          if sw_t:
            transposed = g.l1(left)
            for k in g.loop(sl): left[k].T.pack(to=transposed[k], round=False)
            left = transposed
          for j in g.loop(rn):
            def product(k):
              lhs = left[k] if tilized_out else left[:, k]
              if T_b: return lhs.matmul(right[k // 4, j, :, k % 4], T=True, fidelity=phases)
              return lhs.matmul(right[k, j] if tilized_out else right[j, k], fidelity=phases)
            seed = (extra[0][n + j, m + r] if tilized_out else extra[0][m + r, :, n + j]).read() if load else bh.zeros((4, 4, 16, 16))
            for k, state in g.loop(sl, carry=dict(acc=seed)): state.next(acc=state.acc + product(k))
            acc = state.acc
            block = acc.pack(to=partial[r, j], add=term > 0 or start > 0)
            if tail and term == len(pairs) - 1:
              with g.when(active):
                if tilized_out: out[n + j, m + r] = block
                else: out[m + r, :, n + j] = block
  return out


def gemm_small(g, a, b, *extra, mt, kt, nb, out_dtype=dtypes.bf16, has_residual=False, add_out=False, T_b=False,
               tilized_out=False, transposed_faces=False, write_to=False, phases=3):
  """Fallback when one dimension does not fill a 4x4 block."""
  shape = (nb, mt, 4, 16, 16) if tilized_out else (mt, nb, 4, 16, 16)
  out = extra[0] if add_out or write_to else g.dram(shape, out_dtype)
  pairs = [(a, b)] if has_residual or add_out or write_to else list(zip((a, *extra[::2]), (b, *extra[1::2]), strict=True))
  for m, n in g.shard(mt, nb):
    dst = (n, m) if tilized_out else (m, n)
    acc = extra[0][dst].read() if has_residual or add_out else bh.zeros((4, 16, 16))
    for term, (x, w) in enumerate(pairs):
      for k, state in g.loop(kt if term == 0 else x.shape[1], carry=dict(acc=acc)):
        left = (x[k, m] if tilized_out else x[m, k]).read(depth=4)
        if tilized_out and not transposed_faces: left = left.T.pack(dtypes.bf16, round=False)
        right = w[k // 4, n].read(depth=4)[:, k % 4] if T_b else (w[k, n] if tilized_out else w[n, k]).read(depth=4)
        state.next(acc=state.acc + left.matmul(right, T=T_b, fidelity=phases))
      acc = state.acc
    out[dst] = acc
  return out


def _shard_rows(g, total, weights):
  """Give faster P150 worker rows more bandwidth-bound work. Each worker gets a contiguous slice."""
  if g.grid.rows != 10 or g.cores != P150.workers or total < 256:
    yield from g.shard(total)
    return
  widths = [len(range(y, g.cores, 10)) for y in range(10)]
  work = [weight * width for weight, width in zip(weights, widths, strict=True)]
  counts = [total * n // sum(work) for n in work]
  remainder = total - sum(counts)
  offset = start = size = 0
  x, y = g.core.x, g.core.y
  for row, width in enumerate(widths):
    n = counts[row] + int(row >= 10 - remainder)
    q, r = divmod(n, width)
    start = (y == row).where(offset + x * q + (x < r).where(x, r), start)
    size = (y == row).where(q + (x < r), size)
    offset += n
  for i in g.loop(size): yield (start + i).clamp(0, total - 1)


# ***** RMSNorm and RoPE *****

def rmsnorm_fwd(g, x, gamma, *, eps, save_transpose=False):
  mt, groups = x.shape[:2]
  y, scales = g.dram(x, dtypes.bf16), g.dram((mt, 16, 16))
  if save_transpose: saved = g.dram(y)
  w = gamma.mcast()
  for m in _shard_rows(g, mt, (100, 100, 100, 115, 115, 125, 140, 150, 160, 160)):
    act = x[m].read(depth=2)
    for j, s in g.loop(groups, carry=dict(ss=bh.zeros((4, 16, 16)))): s.next(ss=s.ss + act[j] * act[j])
    ss = sum(s.ss).sum(over=bh.cols)
    rstd = (ss * (1.0 / (groups * 64)) + eps).rsqrt()
    scales[m] = rstd
    row = g.l1(y[m])
    if save_transpose: transposed = g.l1(y[m])
    for j in g.loop(groups):
      row[j] = act[j] * rstd * w[j]
      if save_transpose: row[j].T.pack(to=transposed[j], round=False)
    y[m] = row
    if save_transpose: saved[m] = transposed
  return (y, scales, saved) if save_transpose else (y, scales)


def rmsnorm_bwd_dx(g, dy, x, scales, gamma, dx=None, *, for_gemm=True):
  mt, groups = x.shape[:2]
  add_out = dx is not None
  if not add_out: dx = g.dram(x)
  partial = g.dram((mt, groups, 4, 1, 16))
  if for_gemm: grad_bf16 = g.dram(x, dtypes.bf16)
  w = gamma.mcast()
  for m in g.shard(mt):
    rstd, grad, act = scales[m].read(), dy[m].read(), x[m].read()
    for j, s in g.loop(groups, carry=dict(dot=bh.zeros((4, 16, 16)))):
      prod = grad[j] * act[j] * rstd
      partial[m, j] = prod.sum(over=bh.rows)
      s.next(dot=s.dot + prod * w[j])
    mean = sum(s.dot).sum(over=bh.cols) * (1.0 / (groups * 64))
    for j in g.loop(groups):
      v = rstd * (grad[j] * w[j] - act[j] * rstd * mean)
      if add_out: v = v + dx[m, j].read()
      dx[m, j] = v
      if for_gemm: grad_bf16[m, j] = v
  return (dx, partial, grad_bf16) if for_gemm else (dx, partial)


def rmsnorm_bwd_dg(g, partial, dgamma):
  mt, groups = partial.shape[:2]
  rows = math.gcd(mt, 16)
  for j, d in g.shard(groups, 4):
    v = partial[:, j, d].read().view(mt // rows, rows, 16)
    for m, s in g.loop(mt // rows, carry=dict(acc=bh.zeros((rows, 16)))): s.next(acc=s.acc + v[m])
    dgamma[j, d] = s.acc.sum(over=bh.rows)
  return dgamma


def _rotate(x, cos, sin, inverse):
  a, b = x
  return bh.stack(a * cos + b * sin, b * cos - a * sin) if inverse else bh.stack(a * cos - b * sin, b * cos + a * sin)


def rope(g, x, cos, sin, *, inverse=False, out_dtype=dtypes.bf16):
  bs, st, h, _, half = x.shape[:-2]
  y = g.dram(x, out_dtype)
  tables = cos.nbytes <= 128 * 1024
  if tables: cos, sin = cos.mcast(), sin.mcast()
  for b, s, i in g.shard(bs, st, h):
    c, t = (cos[s], sin[s]) if tables else (cos[s].read(), sin[s].read())
    y[b, s, i] = _rotate(x[b, s, i].read(depth=2), c, t, inverse)
  return y


# ***** Causal grouped-query attention *****

def _dot(g, a, b, phases):
  for d, s in g.loop(a.faces, carry=dict(acc=bh.zeros((16, 16)))): s.next(acc=s.acc + a[d].matmul(b[d], T=True, fidelity=phases))
  return s.acc


def _causal(qt, kt):
  return (bh.splat(qt == kt, shape=(16, 16)) != 0) & (bh.lane_row() < bh.lane_col())


def attn_fwd(g, q, k, v, *, phases=3):
  bs, st, hq, hdt = q.shape[:-2]
  out, lse = g.dram(q), g.dram((bs, st, hq, 16, 16))
  cached = st * hdt * 512 <= 128 * 1024
  for b, h in g.shard(bs, hq):
    hk = h // (hq // k.shape[2])
    if cached: keys, vals = k[b, :, hk].read(), v[b, :, hk].read()
    for qt in g.loop(st):
      qv = q[b, qt, h].read(depth=2)
      initial = dict(m=bh.full((16, 16), -1e30), l=bh.zeros((16, 16)), o=bh.zeros((hdt, 16, 16)))
      for kt, state in g.loop(qt + 1, carry=initial):
        key, val = (keys[kt], vals[kt]) if cached else (k[b, kt, hk].read(depth=2), v[b, kt, hk].read(depth=2))
        mask = _causal(qt, kt)
        s = mask.where(-1e30, _dot(g, qv, key, phases) * (16 * hdt) ** -0.5)
        peak = state.m.maximum(s.max(over=bh.cols))
        alpha = (state.m - peak).exp()
        p = mask.where(0., (s - peak).exp())
        total = p.sum(over=bh.cols) + state.l * alpha
        weights = p.pack(dtypes.bf16)
        state.next(m=peak, l=total, o=state.o * alpha + weights.matmul(val, fidelity=phases))
      out[b, qt, h] = state.o / state.l
      lse[b, qt, h] = state.m + state.l.log()
  return out, lse


def _attention_grad(g, q, k, v, do, lse, delta, mask, phases):
  scale = (16 * q.faces) ** -0.5
  p = mask.where(0., (_dot(g, q, k, phases) * scale - lse).exp())
  return p, p * (_dot(g, do, v, phases) - delta) * scale


def attn_bwd_dq(g, q, k, v, o, do, lse, *, phases=3):
  bs, st, hq, hdt = q.shape[:-2]
  dq, delta = g.dram(q, dtypes.f32), g.dram(lse)
  cached = st * hdt * 512 <= 128 * 1024
  for b, h in g.shard(bs, hq):
    hk = h // (hq // k.shape[2])
    if cached: keys, vals = k[b, :, hk].read(), v[b, :, hk].read()
    for qt in g.loop(st):
      query, grad, act = (t[b, qt, h].read(depth=2) for t in (q, do, o))
      logsum = lse[b, qt, h].read(depth=2)
      d = sum(grad * act).sum(over=bh.cols).pack()
      delta[b, qt, h] = d
      for kt, s in g.loop(qt + 1, carry=dict(dq=bh.zeros((hdt, 16, 16)))):
        key, val = (keys[kt], vals[kt]) if cached else (k[b, kt, hk].read(depth=2), v[b, kt, hk].read(depth=2))
        _, ds = _attention_grad(g, query, key, val, grad, logsum, d, _causal(qt, kt), phases)
        s.next(dq=s.dq + ds.pack(dtypes.bf16).matmul(key, fidelity=phases))
      dq[b, qt, h] = s.dq
  return dq, delta


def attn_bwd_dkv(g, q, k, v, do, lse, delta, *, phases=3):
  bs, st, hkv, hdt = k.shape[:-2]
  grp = q.shape[2] // hkv
  dk, dv = g.dram(k, dtypes.f32), g.dram(v)
  for b, hk in g.shard(bs, hkv):
    for kt in g.loop(st):
      key, val = k[b, kt, hk].read(depth=2), v[b, kt, hk].read(depth=2)
      init = dict(dk=bh.zeros((hdt, 16, 16)), dv=bh.zeros((hdt, 16, 16)))
      for j, outer in g.loop(grp, carry=init):
        h = hk * grp + j
        for i, s in g.loop(st - kt, carry=outer.result):
          qt = (kt + i).clamp(0, st - 1)
          query, grad, logsum, d = (t[b, qt, h].read(depth=2) for t in (q, do, lse, delta))
          p, ds = _attention_grad(g, query, key, val, grad, logsum, d, _causal(qt, kt), phases)
          pt, dst = (x.pack(dtypes.bf16).T.pack(dtypes.bf16, round=False) for x in (p, ds))
          s.next(dk=s.dk + dst.matmul(query, fidelity=phases), dv=s.dv + pt.matmul(grad, fidelity=phases))
        outer.next(**s.result)
      dk[b, kt, hk], dv[b, kt, hk] = outer.dk, outer.dv
  return dk, dv


def _qk(g, q, k, phases):
  return sum(q[:, d].matmul(k[:, d], T=True, fidelity=phases) for d in range(4))


def _mask_diagonal(scores):
  # Only the final 64x64 score block intersects the causal diagonal.
  for i in range(4):
    scores[i, i] = (bh.lane_row() < bh.lane_col()).where(-1e30, scores[i, i])
    for j in range(i + 1, 4): scores[i, j] = bh.full((16, 16), -1e30)


def _attention_heads(g, bs, hq, hkv):
  """For four-way GQA, 12 full columns and an eight-worker tail give 32 multicast groups."""
  c = g.core
  if hq == 4 * hkv and c.count == 128 and c.grid.rows == 10 and bs * hkv % 32 == 0:
    x, y = c.x, c.y
    horizontal = x < 12
    group = horizontal.where(3 * y + x // 4, 30 + y // 4).clamp(0, 31)
    lane = horizontal.where(x % 4, y % 4)
    left, top = horizontal.where(x // 4 * 4, x), horizontal.where(y, y // 4 * 4)
    peers = g.rect(left, top, horizontal.where(4, 1), horizontal.where(1, 4), root=(horizontal.where(left + y % 4, x), top))
    for i in g.loop(bs * hkv // 32):
      idx = 32 * i + group
      yield idx // hkv, idx % hkv * 4 + lane, idx % hkv, peers
  else:
    for b, h in g.shard(bs, hq): yield b, h, h // (hq // hkv), None


def attn_fwd_blocked(g, q, k, v, *, phases=3):
  """64x64 score and value products with a two-pass softmax and shared K/V reads."""
  bs, st, hq, _ = q.shape[:-2]
  out, lse = g.dram(q), g.dram((bs, st, hq, 16, 16))
  for b, h, hk, peers in _attention_heads(g, bs, hq, k.shape[2]):
    keys, vals = (t[b, :, hk].mcast(to=peers, depth=1) if peers else t[b, :, hk].read(depth=1) for t in (k, v))
    scores = g.l1((st // 4, 4, 4, 16, 16))
    probs = g.l1(scores, dtypes.bf16)
    inv = g.l1((4, 16, 16))
    for qb in g.loop(st // 4):
      qt = 4 * qb
      query = q[b, qt:qt + 4, h].read(depth=2)
      for kb in g.loop(qb + 1):
        kt = 4 * kb
        scores[kb] = _qk(g, query, keys[kt:kt + 4], phases)
      _mask_diagonal(scores[qb])
      for i in g.loop(4):
        for kb, m in g.loop(qb + 1, carry=dict(mx=bh.full((4, 16, 16), float("-inf")))): m.next(mx=m.mx.maximum(scores[kb, i]))
        peak = m.mx[0].maximum(m.mx[1]).maximum(m.mx[2].maximum(m.mx[3])).max(over=bh.cols)
        for kb, s in g.loop(qb + 1, carry=dict(total=bh.zeros((4, 16, 16)))):
          p = ((scores[kb, i] - peak) * 0.125).exp()
          probs[kb, i] = p
          s.next(total=s.total + p)
        denom = sum(s.total).sum(over=bh.cols)
        lse[b, qt + i, h] = peak * 0.125 + denom.log()
        inv[i] = denom.recip()
      for d, res in g.loop(qt + 4, carry=dict(acc=bh.zeros((4, 4, 16, 16)))):
        res.next(acc=res.acc + probs[d // 4, :, d % 4].matmul(vals[d], fidelity=phases))
      result = res.acc.pack().view(4, 4, 16, 16)
      for i in g.loop(4): out[b, qt + i, h] = result[i] * inv[i]
  return out, lse


def attn_bwd_blocked(g, q, k, v, o, do, lse, cos, sin, *, phases=3):
  """One worker owns a KV head. Accumulate dK/dV in L1 and fuse the inverse RoPE on dQ/dK."""
  bs, st, hkv, _ = k.shape[:-2]
  grp = q.shape[2] // hkv
  dq, dk, dv = g.dram(q), g.dram(k), g.dram(v)
  cos, sin = cos.mcast(), sin.mcast()
  for b, hk in g.shard(bs, hkv):
    keys, vals = (t[b, :, hk].read(depth=1) for t in (k, v))
    ak, av = (g.l1((st // 4, 4, 4, 16, 16)) for _ in range(2))
    for j in g.loop(grp):
      h = hk * grp + j
      for qb in g.loop(st // 4):
        qt = 4 * qb
        query, grad, act, logsum = (t[b, qt:qt + 4, h].read(depth=2) for t in (q, do, o, lse))
        delta = g.l1((4, 16, 16))
        for i in g.loop(4): delta[i] = sum(grad[i] * act[i]).sum(over=bh.cols)
        ds = g.l1(ak, dtypes.bf16)
        for kb in g.loop(qb + 1):
          kt = 4 * kb
          scores = g.l1((4, 4, 16, 16))
          scores[...] = _qk(g, query, keys[kt:kt + 4], phases)
          dp = _qk(g, grad, vals[kt:kt + 4], phases).pack().view(4, 4, 16, 16)
          with g.when(qb == kb): _mask_diagonal(scores)
          pt, dst = g.l1(scores, dtypes.bf16), g.l1(scores, dtypes.bf16)
          for i in g.loop(4):
            p = (scores[i] * 0.125 - logsum[i]).exp()
            prob = p.pack(dtypes.bf16)
            ds[kb, i] = p * (dp[i] - delta[i]) * 0.125
            prob.T.pack(to=pt[i], round=False)
            ds[kb, i].T.pack(to=dst[i], round=False)
          for weights, x, target in ((pt, grad, av), (dst, query, ak)):
            acc = sum(weights[i].matmul(x[i], fidelity=phases) for i in range(4))
            acc.pack(to=target[kb], add=(j > 0) | (kb < qb))
        for d, res in g.loop(qt + 4, carry=dict(acc=bh.zeros((4, 4, 16, 16)))):
          res.next(acc=res.acc + ds[d // 4, :, d % 4].matmul(keys[d], fidelity=phases))
        dx = res.acc.pack().view(4, 2, 2, 16, 16)
        for i in g.loop(4): dq[b, qt + i, h] = _rotate(dx[i], cos[qt + i], sin[qt + i], True)
    for t in g.loop(st):
      dk[b, t, hk] = _rotate(ak.view(st, 2, 2, 16, 16)[t], cos[t], sin[t], True)
      dv[b, t, hk] = av.view(st, 4, 16, 16)[t]
  return dq, dk, dv


# ***** SwiGLU *****

def _swiglu_blocks(g, *tensors):
  mt, groups = tensors[0].shape[:2]
  n = mt * groups
  chunk = next((c for c in (4, 2) if groups % c == 0 and n >= c * c * g.cores), 1)
  return tuple(x.view(n // chunk, chunk, 4, 16, 16) for x in tensors)


def swiglu_fwd(g, gate, up):
  out = g.dram(gate)
  gate, up, dest = _swiglu_blocks(g, gate, up, out)
  for i in _shard_rows(g, gate.shape[0], (100, 98, 108, 130, 150, 185, 225, 235, 240, 245)):
    x, u = gate[i].read(depth=2), up[i].read(depth=2)
    block = g.l1(x)
    for j in g.loop(gate.shape[1]): block[j] = x[j].silu() * u[j]
    dest[i] = block
  return out


def swiglu_bwd(g, grad, gate, up):
  out = tuple(g.dram(gate) for _ in range(3))
  grad, gate, up, dg, du, act_t = _swiglu_blocks(g, grad, gate, up, *out)
  half = gate.shape[1] * 2
  for i in g.shard(gate.shape[0]):
    dy, x, u = (t[i].read(depth=2).view(half, 2, 16, 16) for t in (grad, gate, up))
    dx, dv, transposed = (g.l1((half, 2, 16, 16), gate.dtype) for _ in range(3))
    for j in g.loop(half):
      s = x[j].sigmoid()
      silu = x[j] * s
      dv[j] = dy[j] * silu
      dx[j] = dy[j] * u[j] * s * (1. + x[j] * (1. - s))
      # Reuse the sigmoid to recover the down projection's transposed input.
      (silu * u[j]).pack(dtypes.bf16).T.pack(to=transposed[j], round=False)
    dg[i], du[i], act_t[i] = dx.view(gate.shape[1:]), dv.view(gate.shape[1:]), transposed.view(gate.shape[1:])
  return out


# ***** Tied embedding *****

def embed_fwd(g, weights, tokens):
  mt, db, vt = tokens.shape[0], *weights.shape[:2]
  out = g.dram((mt, db, 4, 16, 1, 16))
  table = tokens.mcast() if tokens.nbytes <= 64 * 1024 else None
  for m, d in g.shard(mt, db):
    ids = table[m] if table is not None else tokens[m].read()
    for r in g.loop(16):
      tok = ids.scalar(r).clamp(0, vt * 16 - 1)
      out[m, d, :, r] = weights[d, tok // 16, :, tok % 16].read(depth=4)
  return out


def embed_bwd_dense(g, dh, tokens, dw, *, phases=3):
  """For small batches, reduce all occurrences of each ID with a binary mask times dH."""
  mt, db, vt = dh.shape[0], *dw.shape[:2]
  ids = tokens.mcast()
  for d, v, i in g.shard(db, vt, 4):
    row_id = bh.splat(v * 16, shape=(16, 16)) + bh.lane_row()
    for m, s in g.loop(mt, carry=dict(acc=dw[d, v, i].read())):
      mask = (ids[m].cast(dtypes.f32) == row_id.cast(dtypes.f32)).where(1., 0.).pack(dtypes.bf16)
      grad = dh[m, d, i].read(depth=2).pack(dtypes.bf16)
      s.next(acc=s.acc + mask.matmul(grad, fidelity=phases))
    dw[d, v, i] = s.acc
  return dw


def embed_bwd_sparse(g, dh, tokens, dw):
  """Each worker owns a slice of D and visits the rows in order, including repeated IDs."""
  mt, db, vt = dh.shape[0], *dw.shape[:2]
  table = tokens.mcast() if tokens.nbytes <= 64 * 1024 else None
  for d, i in g.shard(db, 4):
    for m in g.loop(mt):
      ids = table[m] if table is not None else tokens[m].read(depth=2)
      grad = dh[m, d, i].read(depth=2)
      for r in g.loop(16):
        tok = ids.scalar(r).clamp(0, vt * 16 - 1)
        key = d, tok // 16, i, tok % 16
        dw[key] = dw[key].read(depth=1) + grad[r]
  return dw


# ***** Chunked cross-entropy *****

def _vocab_blocks(g, logits, targets, v_splits):
  ct, vt = logits.shape[:2]
  assert vt % v_splits == 0
  count = vt // v_splits
  # Labels, maxima, target logits and the current block must coexist in Dst with the split offset.
  blk = pick_blk(count, 3)
  burst = pick_blk(count // blk, 8)
  n = count // (burst * blk)
  x = logits.view(ct, v_splits, n, burst, blk, 16, 16)
  for t, vs in g.shard(ct, v_splits):
    base = targets[t].read() - bh.lane_col()
    labels = bh.stack(*(base - i * 16 for i in range(blk)))
    def match(b, j):
      col = (vs * count + (b * burst + j) * blk) * 16
      return labels == bh.splat(col, shape=(16, 16))
    yield t, vs, x[t, vs], match, n, burst, blk


def ce_stats_part(g, logits, targets, *, v_splits):
  """Each worker finds a partial row max and target, then makes a second pass for the exponential sum."""
  out = tuple(g.dram((logits.shape[0], v_splits, 16, 16)) for _ in range(3))
  for t, vs, x, match, n, burst, blk in _vocab_blocks(g, logits, targets, v_splits):
    shape = (blk, 16, 16)
    init = dict(mx=bh.full(shape, -1e30), target=bh.zeros(shape))
    for b, outer in g.loop(n, carry=init):
      block = x[b].read(depth=4)
      for j, s in g.loop(burst, carry=outer.result):
        s.next(mx=s.mx.maximum(block[j]), target=match(b, j).where(block[j], s.target))
      outer.next(**s.result)
    peak = functools.reduce(lambda a, b: a.maximum(b), outer.mx).max(over=bh.cols)
    target = sum(outer.target).sum(over=bh.cols)
    for b, subtotal in g.loop(n, carry=dict(total=bh.zeros(shape))):
      block = x[b].read(depth=4)
      for j, s in g.loop(burst, carry=subtotal.result): s.next(total=s.total + (block[j] - peak).exp())
      subtotal.next(**s.result)
    for dst, value in zip(out, (peak, sum(subtotal.total).sum(over=bh.cols), target), strict=True): dst[t, vs] = value
  return out


def ce_stats_merge(g, max_part, sum_part, tgt_part, loss=None):
  ct, v_splits = max_part.shape[:2]
  lse = g.dram((ct, 16, 16))
  if loss is None: loss = g.dram((ct, 1, 16))
  for t in g.shard(ct):
    init = dict(mx=bh.full((16, 16), -1e30), total=bh.zeros((16, 16)), target=bh.zeros((16, 16)))
    for vs, s in g.loop(v_splits, carry=init):
      m, a, b = (x[t, vs].read(depth=2) for x in (max_part, sum_part, tgt_part))
      peak = s.mx.maximum(m)
      s.next(mx=peak, total=s.total * (s.mx - peak).exp() + a * (m - peak).exp(), target=s.target + b)
    logsum = s.mx + s.total.log()
    lse[t] = logsum
    loss[t] = (logsum - s.target).sum(over=bh.rows)
  return lse, loss


def ce_dlogits(g, logits, targets, lse, *, v_splits, total_tokens):
  out = g.dram(logits, dtypes.bf16)
  for t, vs, x, match, n, burst, blk in _vocab_blocks(g, logits, targets, v_splits):
    dst = out.view(logits.shape[0], v_splits, n, burst, blk, 16, 16)
    logsum = lse[t].read()
    for b in g.loop(n):
      block = x[b].read(depth=4)
      result = g.l1(block, dtypes.bf16)
      for j in g.loop(burst):
        p = (block[j] - logsum).exp()
        result[j] = match(b, j).where(p - 1., p) * (1. / total_tokens)
      dst[t, vs, b] = result
  return out


def sum_loss(g, parts):
  mt = parts.shape[0]
  out = g.dram((1, 1, 16))
  src = parts.read()
  for i, s in g.loop(mt, carry=dict(acc=bh.zeros((1, 16)))): s.next(acc=s.acc + src[i])
  out[0] = s.acc * (1. / (mt * 16))
  return out


# ***** In-place AdamW with optional two-card gradient exchange *****

def adam_schedule(g, opt, *, b1, b2):
  """Update beta powers and bias corrections on device. Lane 2 holds the learning rate."""
  x = opt[0].read()
  db1, db2, lr = x.bcast(col=0) * b1, x.bcast(col=1) * b2, x.bcast(col=2)
  bc1, bc2 = (1. - db1).recip(), (1. - db2).recip()
  i = bh.lane_col()
  state = (i == 0).where(db1, (i == 1).where(db2, lr))
  corrections = (i == 3).where(bc1, (i == 4).where(bc2, lr * bc1))
  opt[0] = (i < 3).where(state, corrections)
  return opt


def _grad_blocks(g, grad, ddp, bf16_exch):
  count, sub = grad.shape[:2]
  if ddp:
    # All workers on both cards execute the same number of exchanges. Only live workers update.
    for wave in g.loop(math.ceil(count / g.cores)):
      i = wave * g.cores + g.core.id
      j = (i < count).where(i, 0)
      local = grad[j].read(depth=2)
      if bf16_exch:
        packed = g.l1(local, dtypes.bf16)
        for s in g.loop(sub): packed[s] = local[s]
        local = packed
      peer = local.exchange()
      with g.when(i < count): yield j, local, peer
  else:
    for j in _shard_rows(g, count, (10, 10, 10, 13, 13, 15, 18, 20, 20, 20)):
      yield j, grad[j].read(depth=2), None


def adamw(g, p, grad, m, v, opt, pb=None, *, b1, b2, eps, ddp=False, bf16_exch=False, wd=0.):
  schedule = opt[0].mcast()
  lr, bc2, step = (schedule.bcast(col=i) for i in (2, 4, 5))
  for j, local, peer in _grad_blocks(g, grad, ddp, bf16_exch):
    weights, means, variances = (x[j].read(depth=2) for x in (p, m, v))
    po, mo, vo = (g.l1(weights) for _ in range(3))
    if pb is not None: shadow = g.l1(weights, dtypes.bf16)
    for s in g.loop(p.shape[1]):
      dg = (local[s] + peer[s]) * 0.5 if ddp else local[s]
      mu = means[s] * b1 + dg * (1. - b1)
      var = variances[s] * b2 + dg * dg * (1. - b2)
      w = weights[s] * (1. - lr * wd) if wd else weights[s]
      w = w - mu * step / ((var * bc2).sqrt() + eps)
      po[s], mo[s], vo[s] = w, mu, var
      if pb is not None: shadow[s] = w
    p[j], m[j], v[j] = po, mo, vo
    if pb is not None: pb[j] = shadow
  return (p, m, v, pb) if pb is not None else (p, m, v)


# =============================================================================
# Parameters & Trainer
# =============================================================================


def _buf_f32(arr: np.ndarray, shape, device=0) -> Buffer:
  return Buffer.from_numpy(np.ascontiguousarray(arr, np.float32), dtypes.f32, device=device, shape=shape)


def _buf_bf16(arr: np.ndarray, shape, device=0) -> Buffer:
  return Buffer.from_numpy(np.ascontiguousarray(arr, np.float32), dtypes.bf16, device=device, shape=shape)


def _buf_i32(arr: np.ndarray, shape, device=0) -> Buffer:
  return Buffer.from_numpy(np.ascontiguousarray(arr, np.int32), dtypes.i32, device=device, shape=shape)


def _empty_buf(shape, dtype=dtypes.f32, device=0, *, offline: bool = False) -> Buffer:
  return Buffer(shape, dtype) if offline else Buffer.empty(shape, dtype, device=device)


def _zeros_buf(shape, dtype=dtypes.f32, device=0, *, offline: bool = False) -> Buffer:
  return Buffer(shape, dtype) if offline else Buffer.zeros(shape, dtype, device=device)


class MatrixParam:
  """A tiled FP32 matrix with BF16 compute shadow and optional shared dW."""

  def __init__(
    self,
    k: int,
    n: int,
    init: np.ndarray | None,
    shared_dw: Buffer | None = None,
    device=0,
    copy_from: MatrixParam | None = None,
    offline: bool = False,
  ):
    self.k, self.n = k, n
    self.kt, self.nt = k // 16, n // 16
    self.kb, self.nb = k // 64, n // 64
    self.n_tiles = self.kt * self.nt
    tshape = (self.nb, self.kt, 4, 16, 16)
    if offline:
      self.w_f32 = Buffer(tshape, dtypes.f32)
      self.w_bf16 = Buffer(tshape, dtypes.bf16)
    elif copy_from is not None:
      w_np = copy_from.w_f32.numpy(raw=True)
      self.w_f32 = _buf_f32(w_np, tshape, device=device)
      self.w_bf16 = _buf_bf16(w_np, tshape, device=device)
    else:
      assert init is not None
      w_tiled = tile_weight(init.astype(np.float32, copy=False))
      self.w_f32 = _buf_f32(w_tiled, tshape, device=device)
      self.w_bf16 = _buf_bf16(w_tiled, tshape, device=device)
    self.dw = _empty_buf(tshape, dtypes.f32, device=device, offline=offline) if shared_dw is None else shared_dw.view(tshape)
    self.m = _zeros_buf(tshape, dtypes.f32, device=device, offline=offline)
    self.v = _zeros_buf(tshape, dtypes.f32, device=device, offline=offline)

  def unpack_w(self) -> np.ndarray:
    return untile_weight(self.w_f32.numpy(raw=True), self.k, self.n)

  def unpack_dw(self) -> np.ndarray:
    return untile_weight(self.dw.numpy(raw=True), self.k, self.n)


class NormParam:
  """An FP32 RMSNorm vector."""

  def __init__(
    self,
    d: int,
    init: np.ndarray | None = None,
    shared_dw: Buffer | None = None,
    device=0,
    copy_from: NormParam | None = None,
    offline: bool = False,
  ):
    self.d, self.n_tiles = d, d // 16
    tshape = (self.n_tiles, 1, 16)
    if offline:
      self.w = Buffer(tshape, dtypes.f32)
    elif copy_from is not None:
      self.w = _buf_f32(copy_from.w.numpy(raw=True), tshape, device=device)
    else:
      arr = np.ones((self.n_tiles, 1, 16), np.float32) if init is None else init.reshape(self.n_tiles, 1, 16)
      self.w = _buf_f32(arr, tshape, device=device)
    self.dw = _empty_buf(tshape, dtypes.f32, device=device, offline=offline) if shared_dw is None else shared_dw.view(tshape)
    self.m = _zeros_buf(tshape, dtypes.f32, device=device, offline=offline)
    self.v = _zeros_buf(tshape, dtypes.f32, device=device, offline=offline)


@dataclass
class SavedLayer:
  x: Buffer
  x_norm1: Buffer
  rstd1: Buffer
  q: Buffer
  k: Buffer
  v: Buffer
  attn: Buffer
  lse: Buffer
  mid: Buffer
  x_norm2_t: Buffer
  rstd2: Buffer
  gate: Buffer
  up: Buffer


class LlamaLayer:
  def __init__(
    self,
    cfg: LlamaConfig,
    rng: np.random.Generator | None,
    shared_dw: dict[str, Buffer] | None = None,
    std: float = 0.02,
    device=0,
    copy_from: LlamaLayer | None = None,
    offline: bool = False,
  ):
    D, F, KV = cfg.hidden_size, cfg.intermediate_size, cfg.num_key_value_heads * cfg.head_dim
    res_std = std / math.sqrt(2.0 * cfg.num_hidden_layers)
    sdw = shared_dw or {}

    def matrix(name, k, n, scale, group):
      init = None if (copy_from or offline) else rng.normal(0.0, scale, (k, n))
      return MatrixParam(k, n, init, sdw.get(group), device, getattr(copy_from, name, None), offline=offline)

    def norm(name):
      return NormParam(D, shared_dw=sdw.get("norm"), device=device, copy_from=getattr(copy_from, name, None), offline=offline)

    self.norm1 = norm("norm1")
    self.wq = matrix("wq", D, D, std, "dd")
    self.wk = matrix("wk", D, KV, std, "dkv")
    self.wv = matrix("wv", D, KV, std, "dkv")
    self.wo = matrix("wo", D, D, res_std, "dd")
    self.norm2 = norm("norm2")
    self.w_gate = matrix("w_gate", D, F, std, "df")
    self.w_up = matrix("w_up", D, F, std, "df")
    self.w_down = matrix("w_down", F, D, res_std, "fd")

  def matrix_params(self) -> list[MatrixParam]:
    return [self.wq, self.wk, self.wv, self.wo, self.w_gate, self.w_up, self.w_down]

  def norm_params(self) -> list[NormParam]:
    return [self.norm1, self.norm2]


def _run_step(owner, batches, reuse: bool):
  """Compile and replay a training step with Param-patched batch Buffer addresses."""
  sig = tuple((x.key, y.key) for _, x, y in batches)
  patches = {}
  for i, (_, x, y) in enumerate(batches):
    patches[f"tok_{i}"] = x.mem
    patches[f"tgt_{i}"] = y.mem
  if not reuse or getattr(owner, "_step_sig", None) != sig:
    owner._compiled = None
    if hasattr(owner, "_temps"):
      for b in owner._temps:
        b.free()
    graph = Queue(cluster=getattr(owner, "cluster", None))
    temps: list[Buffer] = []
    mem_slots, root_slots = {}, {}
    for i, (trainer, x, y) in enumerate(batches):
      trainer.graph = graph
      trainer._temps = temps
      mem_slots[id(x.mem)] = root_slots[id(x.mem.root)] = (f"tok_{i}", x.mem.addr)
      mem_slots[id(y.mem)] = root_slots[id(y.mem.root)] = (f"tgt_{i}", y.mem.addr)
    owner._losses = [trainer.step(x, y) for trainer, x, y in batches]
    owner._step_graph = graph
    owner._compiled = graph.compile(_inputs=(mem_slots, root_slots))
    owner._temps = temps
    owner._step_sig = sig
  owner._compiled.run(patches, wait=True)
  return owner._losses


class Llama3Trainer:
  """Full Llama 3 trainer (forward, backward, AdamW) on Blackhole."""

  def __init__(
    self,
    cfg: LlamaConfig = LLAMA3_1B,
    bs: int = 1,
    seq_len: int = 128,
    lr: float = 3e-4,
    b1: float = 0.9,
    b2: float = 0.95,
    eps: float = 1e-8,
    wd: float = 0.0,
    chunk_tiles: int = DEFAULT_CHUNK_TILES,
    fused_opt: bool = True,
    phases: int = 3,
    seed: int = 0,
    device=0,
    ddp: bool = False,
    ddp_bf16: bool = False,
    copy_from: Llama3Trainer | None = None,
    offline: bool = False,
    grid=None,
  ):
    assert seq_len % 16 == 0, f"seq_len must be a multiple of 16, got {seq_len}"
    self.cfg, self.bs, self.seq_len, self.offline = cfg, bs, seq_len, offline
    self.card = None if offline else get_card(device)
    self.grid = grid or (P150 if offline else self.card.grid)
    self.workers = self.grid.workers
    self.lr, self.b1, self.b2, self.eps, self.wd = lr, b1, b2, eps, wd
    self.fused_opt, self.phases, self.ddp, self.ddp_bf16 = fused_opt, phases, ddp, ddp_bf16
    self.st, self.mt = seq_len // 16, (bs * seq_len) // 16
    self.blocked = cfg.hdt == 4 and self.st % 4 == 0 and self.st <= 64
    self.ct = min(chunk_tiles, self.mt)
    while self.mt % self.ct != 0:
      self.ct -= 1

    # Target at least four waves of CE workers and at most 1024 vocabulary tiles per split.
    min_splits = min(cfg.vt, max(math.ceil(4 * self.workers / self.ct), math.ceil(cfg.vt / 1024)))
    self.v_splits = next(s for s in range(min_splits, cfg.vt + 1) if cfg.vt % s == 0)

    rng = None if (copy_from is not None or offline) else np.random.default_rng(seed)
    D, V = cfg.hidden_size, cfg.vocab_size
    dev = self.card if self.card is not None else 0

    self._shared_dw: dict[str, Buffer] | None = None
    if fused_opt:
      self._shared_dw = dict(
        dd=_empty_buf((cfg.db, cfg.dt, 4, 16, 16), dtypes.f32, device=dev, offline=offline),
        dkv=_empty_buf((cfg.kvb, cfg.dt, 4, 16, 16), dtypes.f32, device=dev, offline=offline),
        df=_empty_buf((cfg.fb, cfg.dt, 4, 16, 16), dtypes.f32, device=dev, offline=offline),
        fd=_empty_buf((cfg.db, cfg.ft, 4, 16, 16), dtypes.f32, device=dev, offline=offline),
        norm=_empty_buf((cfg.dt, 1, 16), dtypes.f32, device=dev, offline=offline),
      )

    self.embed = MatrixParam(
      V, D, None if (copy_from or offline) else rng.normal(0.0, 0.02, (V, D)),
      device=dev, copy_from=None if copy_from is None else copy_from.embed, offline=offline,
    )
    self.layers = [
      LlamaLayer(
        cfg, rng, shared_dw=self._shared_dw, device=dev,
        copy_from=None if copy_from is None else copy_from.layers[i], offline=offline,
      )
      for i in range(cfg.num_hidden_layers)
    ]
    self.final_norm = NormParam(
      D, device=dev, copy_from=None if copy_from is None else copy_from.final_norm, offline=offline,
    )

    # Adam schedule state and RoPE tables
    self.use_dense_embed_bwd = (cfg.vt * self.mt) <= 4096
    if offline:
      self.opt_state = Buffer((1, 1, 16), dtypes.f32)
      self.cos_tab = Buffer((self.st, cfg.hdt // 2, 16, 16), dtypes.f32)
      self.sin_tab = Buffer((self.st, cfg.hdt // 2, 16, 16), dtypes.f32)
    else:
      opt_np = np.zeros((1, 1, 16), np.float32)
      opt_np[0, 0, 0], opt_np[0, 0, 1], opt_np[0, 0, 2] = 1.0, 1.0, lr
      self.opt_state = _buf_f32(opt_np, (1, 1, 16), device=dev)
      cos_np, sin_np = precompute_rope(seq_len, cfg.head_dim, cfg.rope_theta, cfg.rope_scaling)
      self.cos_tab = _buf_f32(cos_np, (self.st, cfg.hdt // 2, 16, 16), device=dev)
      self.sin_tab = _buf_f32(sin_np, (self.st, cfg.hdt // 2, 16, 16), device=dev)
    self.graph = None
    self._temps: list[Buffer] = []

  def _call(self, fn, *args, cores=1, **opts):
    k = bh.kernel(fn, cores=cores, **opts)
    out = k.enqueue(self.graph, *args)
    if self.offline: return out
    ins = {id(a) for a in args if isinstance(a, Buffer)}
    outs = out if isinstance(out, tuple) else (out,)
    for b in outs:
      if id(b) not in ins:
        self._temps.append(b)
    return out

  def num_params(self) -> int:
    mats = [self.embed, *(p for l in self.layers for p in l.matrix_params())]
    norms = [*(p for l in self.layers for p in l.norm_params()), self.final_norm]
    return sum(p.k * p.n for p in mats) + sum(p.d for p in norms)

  def _gemm(self, a, b, mt, kt, nt, *, out_dtype=dtypes.bf16, add_to=None, write_to=None, residual=None,
            T_b=False, tilized_out=False, transposed_faces=False, extra=()):
    """Use one layout and schedule for linear layers, transposed weight gradients and sums of input gradients."""
    assert nt % 4 == 0
    assert sum(x is not None for x in (add_to, write_to, residual)) + bool(extra) <= 1
    mb, nb = mt // 4, nt // 4
    target = residual if residual is not None else add_to if add_to is not None else write_to
    opts = dict(kt=kt, nb=nb, phases=self.phases, out_dtype=out_dtype, has_residual=residual is not None,
                add_out=add_to is not None, write_to=write_to is not None, T_b=T_b, tilized_out=tilized_out,
                transposed_faces=transposed_faces)
    shape = (nb, mt, 4, 16, 16) if tilized_out else (mt, nt, 16, 16)

    def inputs(blocked):
      m = (mb, 4) if blocked else (mt,)
      for x, w, length in ((a, b, kt), *extra):
        yield x.view(length, *m, 16, 16) if tilized_out else x.view(*m, length, 16, 16)
        if T_b: yield w.view(length // 4, nb, 4, 4, 16, 16)
        elif tilized_out: yield w.view(length, nb, 4, 16, 16)
        else: yield w.view(nb, length, 4, 16, 16)
      if target is not None:
        yield target.view(nb, *m, 4, 16, 16) if tilized_out else target.view(*m, nb, 4, 16, 16)

    if mt % 4 == 0 and self.grid.cols > 1:
      length = math.gcd(kt, *(n for _, _, n in extra))
      args = tuple(inputs(True))
      for rm, rn, slab, folded, nc, gc, gr in gemm_plans(mb, nb, length, self.grid.cols, self.grid.rows, self.workers, out_dtype.itemsize):
        try:
          out = self._call(gemm_4x4, *args, cores=nc, mb=mb, rm=rm, rn=rn, slab=slab, folded=folded, gc=gc, gr=gr, **opts)
          return out.view(*shape)
        except L1Overflow:
          continue
    return self._call(gemm_small, *inputs(False), cores=min(self.workers, mt * nb), mt=mt, **opts).view(*shape)

  def linear(self, x: Buffer, w: MatrixParam, residual: Buffer | None = None) -> Buffer:
    return self._gemm(x, w.w_bf16, self.mt, w.kt, w.nt, out_dtype=dtypes.bf16 if residual is None else dtypes.f32, residual=residual)

  def _bwd_dx(self, dy, w, *extra):
    terms = tuple((grad, p.w_bf16, p.nt) for grad, p in extra)
    return self._gemm(dy, w.w_bf16, self.mt, w.nt, w.kt, T_b=True, extra=terms)

  def _bwd_dw(self, x, dy, dw, mt, kt, nt, *, add_out=False, transposed_faces=False):
    return self._gemm(x, dy, kt, mt, nt, out_dtype=dtypes.f32, add_to=dw if add_out else None, write_to=None if add_out else dw,
                      tilized_out=True, transposed_faces=transposed_faces)

  def _update(self, p: MatrixParam | NormParam, grad: Buffer):
    matrix = isinstance(p, MatrixParam)
    if self.ddp:
      nc, width = pick_ddp_plan(p.n_tiles, self.workers, max_chunk=(64 if self.ddp_bf16 else 32) if matrix else 16,
                                min_blk=4 if matrix else 1)
    else:
      width = pick_blk(p.n_tiles, 16 if matrix and p.n_tiles >= 16 * self.workers else 4)
      nc = min(self.workers, p.n_tiles // width)
    blk = pick_blk(width)
    shape = (p.n_tiles // width, width // blk, blk, 16 if matrix else 1, 16)
    state = (p.w_f32 if matrix else p.w, grad, p.m, p.v)
    self._call(adamw, *(x.view(*shape) for x in state), self.opt_state, p.w_bf16.view(*shape) if matrix else None,
               cores=nc, b1=self.b1, b2=self.b2, eps=self.eps, ddp=self.ddp, bf16_exch=matrix and self.ddp_bf16, wd=self.wd if matrix else 0.)

  def rope(self, x: Buffer, n_heads: int, *, inverse: bool = False) -> Buffer:
    xv = x.view(self.bs, self.st, n_heads, 2, self.cfg.hdt // 2, 16, 16)
    y = self._call(rope, xv, self.cos_tab, self.sin_tab, cores=min(self.workers, self.mt * n_heads), inverse=inverse)
    return y.view(self.mt, n_heads * self.cfg.hdt, 16, 16)

  def _heads(self, x):
    return x.view(self.bs, self.st, x.shape[1] // self.cfg.hdt, self.cfg.hdt, 16, 16)

  def _attn_fwd(self, q: Buffer, k: Buffer, v: Buffer) -> tuple[Buffer, Buffer]:
    cfg = self.cfg
    nc = min(self.workers, self.bs * cfg.num_attention_heads)
    if self.blocked and self.workers == P150.workers and cfg.gqa_group == 4 and self.bs * cfg.num_key_value_heads % 32 == 0: nc = 128
    fn = attn_fwd_blocked if self.blocked else attn_fwd
    attn, lse = self._call(fn, self._heads(q), self._heads(k), self._heads(v), cores=nc, phases=self.phases)
    return attn.view(self.mt, cfg.dt, 16, 16), lse

  def _attn_bwd(self, a: SavedLayer, do: Buffer) -> tuple[Buffer, Buffer, Buffer]:
    cfg = self.cfg
    q, k, v, o, grad = map(self._heads, (a.q, a.k, a.v, a.attn, do))
    nc_q = min(self.workers, self.bs * cfg.num_attention_heads)
    nc_kv = min(self.workers, self.bs * cfg.num_key_value_heads)
    if self.blocked:
      dq, dk, dv = self._call(attn_bwd_blocked, q, k, v, o, grad, a.lse, self.cos_tab, self.sin_tab, cores=nc_kv, phases=self.phases)
    else:
      dq, delta = self._call(attn_bwd_dq, q, k, v, o, grad, a.lse, cores=nc_q, phases=self.phases)
      dk, dv = self._call(attn_bwd_dkv, q, k, v, grad, a.lse, delta, cores=nc_kv, phases=self.phases)
      dq = self.rope(dq, cfg.num_attention_heads, inverse=True)
      dk = self.rope(dk, cfg.num_key_value_heads, inverse=True)
    return dq.view(self.mt, cfg.dt, 16, 16), dk.view(self.mt, cfg.kvt, 16, 16), dv.view(self.mt, cfg.kvt, 16, 16)

  def forward(self, tokens: Buffer) -> tuple[Buffer, list[SavedLayer]]:
    cfg = self.cfg
    nc_emb = min(self.workers, self.mt * cfg.db)
    h_rows = self._call(embed_fwd, self.embed.w_f32.view(cfg.db, cfg.vt, 4, 16, 1, 16), tokens, cores=nc_emb)
    h = h_rows.view(self.mt, cfg.db, 4, 16, 16)

    nc_norm = min(self.workers, self.mt)
    nc_swiglu = min(self.workers, self.mt * cfg.fb)
    saved: list[SavedLayer] = []
    for layer in self.layers:
      x, r1 = self._call(rmsnorm_fwd, h, layer.norm1.w.view(cfg.db, 4, 1, 16), cores=nc_norm, eps=cfg.rms_norm_eps)
      x_2d = x.view(self.mt, cfg.dt, 16, 16)
      q = self.rope(self.linear(x_2d, layer.wq), cfg.num_attention_heads)
      k = self.rope(self.linear(x_2d, layer.wk), cfg.num_key_value_heads)
      v = self.linear(x_2d, layer.wv)
      attn, lse = self._attn_fwd(q, k, v)
      mid = self.linear(attn, layer.wo, residual=h.view(self.mt, cfg.dt, 16, 16)).view(self.mt, cfg.db, 4, 16, 16)
      y, r2, y_t = self._call(rmsnorm_fwd, mid, layer.norm2.w.view(cfg.db, 4, 1, 16), cores=nc_norm, eps=cfg.rms_norm_eps, save_transpose=True)
      y_2d = y.view(self.mt, cfg.dt, 16, 16)
      gate = self.linear(y_2d, layer.w_gate)
      up = self.linear(y_2d, layer.w_up)
      act = self._call(swiglu_fwd, gate.view(self.mt, cfg.fb, 4, 16, 16), up.view(self.mt, cfg.fb, 4, 16, 16), cores=nc_swiglu)
      saved.append(SavedLayer(h, x_2d, r1, q, k, v, attn, lse, mid, y_t.view(self.mt, cfg.dt, 16, 16), r2, gate, up))
      h = self.linear(act.view(self.mt, cfg.ft, 16, 16), layer.w_down, residual=mid.view(self.mt, cfg.dt, 16, 16)).view(self.mt, cfg.db, 4, 16, 16)
    return h, saved

  def loss_and_grad(self, h: Buffer, targets: Buffer) -> tuple[Buffer, Buffer, Buffer]:
    """Chunk the tied LM head so only one chunk of logits is live."""
    mt, dt, vt, ct = self.mt, self.cfg.dt, self.cfg.vt, self.ct
    chunks = mt // ct
    opts = dict(cores=min(self.workers, ct * self.v_splits), v_splits=self.v_splits)
    def empty(shape):
      return Buffer(shape) if self.offline else self.graph._empty(shape, dtypes.f32, device=self.card)
    grad, parts = empty((mt, dt, 16, 16)), empty((mt, 1, 16))
    embed_dw = self.embed.dw
    for i in range(chunks):
      x = chunk_buf(h, chunks, i)
      t = chunk_buf(targets, chunks, i)
      logits = self._gemm(x, self.embed.w_bf16, ct, dt, vt, T_b=True)
      stats = self._call(ce_stats_part, logits, t, **opts)
      lse, _ = self._call(ce_stats_merge, *stats, chunk_buf(parts, chunks, i), cores=min(self.workers, ct))
      dy = self._call(ce_dlogits, logits, t, lse, total_tokens=mt * 16, **opts)
      self._gemm(dy, self.embed.w_bf16, ct, vt, dt, out_dtype=dtypes.f32, write_to=chunk_buf(grad, chunks, i))
      embed_dw = self._bwd_dw(dy, x, embed_dw, ct, vt, dt, add_out=(i > 0))
    return self._call(sum_loss, parts), grad.view(mt, self.cfg.db, 4, 16, 16), embed_dw

  def backward_and_opt(self, tokens: Buffer, saved: list[SavedLayer], h: Buffer, rstd: Buffer, dh_norm: Buffer, embed_dw: Buffer):
    cfg = self.cfg
    mt, dt, ft, kvt = self.mt, cfg.dt, cfg.ft, cfg.kvt
    nc_norm = min(self.workers, mt)
    nc_dg = min(self.workers, dt)
    nc_swiglu = min(self.workers, mt * cfg.fb)

    if self.fused_opt:
      self._call(adam_schedule, self.opt_state, b1=self.b1, b2=self.b2)

    pending_grads: list[tuple[MatrixParam | NormParam, Buffer]] = []

    def finish_param(p: MatrixParam | NormParam, grad: Buffer):
      if self.fused_opt:
        self._update(p, grad)
      else:
        pending_grads.append((p, grad))

    def norm_bwd(x_in: Buffer, scales: Buffer, norm: NormParam, dy: Buffer, dh_cur: Buffer | None, *, for_gemm: bool = True):
      res = self._call(rmsnorm_bwd_dx, dy, x_in, scales, norm.w.view(cfg.db, 4, 1, 16), dh_cur, cores=nc_norm, for_gemm=for_gemm)
      dh_new, partial, grad_bf16 = res if for_gemm else (*res, None)
      dg = self._call(rmsnorm_bwd_dg, partial, norm.dw.view(cfg.db, 4, 1, 16), cores=nc_dg)
      finish_param(norm, dg.view(dt, 1, 16))
      return dh_new, grad_bf16

    # 1. Final RMSNorm backward
    dh, dh_bf16 = norm_bwd(h, rstd, self.final_norm, dh_norm, None, for_gemm=True)

    # 2. Transformer layers in reverse
    for l in reversed(self.layers):
      a = saved.pop()
      dh_bf16_2d = dh_bf16.view(mt, dt, 16, 16)

      # --- MLP backward ---
      dact = self._bwd_dx(dh_bf16_2d, l.w_down)
      dgate, dup, act_t = self._call(
        swiglu_bwd,
        dact.view(mt, cfg.fb, 4, 16, 16), a.gate.view(mt, cfg.fb, 4, 16, 16), a.up.view(mt, cfg.fb, 4, 16, 16), cores=nc_swiglu,
      )
      dgate_2d, dup_2d, act_t_2d = dgate.view(mt, ft, 16, 16), dup.view(mt, ft, 16, 16), act_t.view(mt, ft, 16, 16)
      dw_down = self._bwd_dw(act_t_2d, dh_bf16_2d, l.w_down.dw, mt, ft, dt, transposed_faces=True)
      finish_param(l.w_down, dw_down)

      dh_norm_bf16 = self._bwd_dx(dgate_2d, l.w_gate, (dup_2d, l.w_up))
      dw_gate = self._bwd_dw(a.x_norm2_t, dgate_2d, l.w_gate.dw, mt, dt, ft, transposed_faces=True)
      finish_param(l.w_gate, dw_gate)
      dw_up = self._bwd_dw(a.x_norm2_t, dup_2d, l.w_up.dw, mt, dt, ft, transposed_faces=True)
      finish_param(l.w_up, dw_up)

      dh, dh_bf16 = norm_bwd(a.mid, a.rstd2, l.norm2, dh_norm_bf16.view(mt, cfg.db, 4, 16, 16), dh, for_gemm=True)
      dh_bf16_2d = dh_bf16.view(mt, dt, 16, 16)

      # --- Attention backward ---
      do = self._bwd_dx(dh_bf16_2d, l.wo)
      dw_o = self._bwd_dw(a.attn, dh_bf16_2d, l.wo.dw, mt, dt, dt)
      finish_param(l.wo, dw_o)

      dq_bf16, dk_bf16, dv = self._attn_bwd(a, do)
      dh_norm_bf16 = self._bwd_dx(dq_bf16, l.wq, (dk_bf16, l.wk), (dv, l.wv))

      dw_q = self._bwd_dw(a.x_norm1, dq_bf16, l.wq.dw, mt, dt, dt)
      finish_param(l.wq, dw_q)
      dw_k = self._bwd_dw(a.x_norm1, dk_bf16, l.wk.dw, mt, dt, kvt)
      finish_param(l.wk, dw_k)
      dw_v = self._bwd_dw(a.x_norm1, dv, l.wv.dw, mt, dt, kvt)
      finish_param(l.wv, dw_v)

      dh, dh_bf16 = norm_bwd(a.x, a.rstd1, l.norm1, dh_norm_bf16.view(mt, cfg.db, 4, 16, 16), dh, for_gemm=bool(saved))

    # 3. Tied embedding backward + optimizer step
    if self.use_dense_embed_bwd:
      nc_eb = min(self.workers, cfg.db * cfg.vt * 4)
      embed_dw = self._call(embed_bwd_dense, dh, tokens, embed_dw, cores=nc_eb, phases=self.phases)
    else:
      nc_eb = min(self.workers, cfg.db * 4)
      embed_dw_rows = self._call(
        embed_bwd_sparse,
        dh.view(mt, cfg.db, 4, 16, 1, 16),
        tokens,
        embed_dw.view(cfg.db, cfg.vt, 4, 16, 1, 16),
        cores=nc_eb,
      )
      embed_dw = embed_dw_rows.view(cfg.db, cfg.vt, 4, 16, 16)

    if self.fused_opt:
      self._update(self.embed, embed_dw)
    else:
      self._call(adam_schedule, self.opt_state, b1=self.b1, b2=self.b2)
      self._update(self.embed, embed_dw)
      for p, g in pending_grads:
        self._update(p, g)

  def step(self, tokens: Buffer, targets: Buffer) -> Buffer:
    h, saved = self.forward(tokens)
    nc_norm = min(self.workers, self.mt)
    x, rstd = self._call(
      rmsnorm_fwd, h, self.final_norm.w.view(self.cfg.db, 4, 1, 16), cores=nc_norm, eps=self.cfg.rms_norm_eps,
    )
    loss, grad, embed_dw = self.loss_and_grad(x.view(self.mt, self.cfg.dt, 16, 16), targets)
    self.backward_and_opt(tokens, saved, h, rstd, grad, embed_dw)
    return loss

  def trace_offline(self) -> Queue:
    assert self.offline, "trace_offline requires offline=True"
    self.graph = Queue(grid=self.grid, stage="emit")
    self.step(Buffer((self.mt, 1, 16), dtypes.i32), Buffer((self.mt, 16, 16), dtypes.i32))
    return self.graph

  def make_batch(self, token_ids: np.ndarray, target_ids: np.ndarray) -> tuple[Buffer, Buffer]:
    tok = token_ids.reshape(self.mt, 1, 16).astype(np.int32)
    tgt = np.broadcast_to(target_ids.reshape(self.mt, 16, 1).astype(np.int32), (self.mt, 16, 16)).copy()
    dev = self.card if self.card is not None else 0
    return _buf_i32(tok, (self.mt, 1, 16), device=dev), _buf_i32(tgt, (self.mt, 16, 16), device=dev)

  def train_step(self, tokens: Buffer, targets: Buffer, use_jit: bool = True) -> float:
    (out,) = _run_step(self, [(self, tokens, targets)], use_jit)
    return float(out.numpy(raw=True).flat[0])


class Llama3DDP:
  """2-card Data-Parallel Llama 3 trainer over TT-link (cards 0 & 1) with fused exchange()+AdamW."""

  def __init__(
    self,
    cfg: LlamaConfig = LLAMA3_1B,
    bs_per_card: int = 16,
    seq_len: int = 512,
    lr: float = 3e-4,
    b1: float = 0.9,
    b2: float = 0.95,
    eps: float = 1e-8,
    wd: float = 0.0,
    chunk_tiles: int = DEFAULT_CHUNK_TILES,
    fused_opt: bool = True,
    phases: int = 3,
    ddp_bf16: bool = False,
    seed: int = 0,
  ):
    self.cluster = get_cluster()
    if len(self.cluster.cards) < 2 or not self.cluster.links.get((self.cluster.cards[0], self.cluster.cards[1])):
      raise RuntimeError("DDP requires two Blackhole cards connected by TT-link")
    c0, c1 = self.cluster.cards[0], self.cluster.cards[1]
    self.r0 = Llama3Trainer(
      cfg=cfg, bs=bs_per_card, seq_len=seq_len, lr=lr, b1=b1, b2=b2, eps=eps, wd=wd,
      chunk_tiles=chunk_tiles, fused_opt=fused_opt, phases=phases, seed=seed,
      device=c0, ddp=True, ddp_bf16=ddp_bf16,
    )
    self.r1 = Llama3Trainer(
      cfg=cfg, bs=bs_per_card, seq_len=seq_len, lr=lr, b1=b1, b2=b2, eps=eps, wd=wd,
      chunk_tiles=chunk_tiles, fused_opt=fused_opt, phases=phases, seed=seed,
      device=c1, ddp=True, ddp_bf16=ddp_bf16, copy_from=self.r0,
    )

  def make_batch(self, token_ids: np.ndarray, target_ids: np.ndarray) -> tuple[Buffer, Buffer, Buffer, Buffer]:
    mid = token_ids.shape[0] // 2
    t0, y0 = self.r0.make_batch(token_ids[:mid], target_ids[:mid])
    t1, y1 = self.r1.make_batch(token_ids[mid:], target_ids[mid:])
    return t0, y0, t1, y1

  def train_step(self, tok0: Buffer, tgt0: Buffer, tok1: Buffer, tgt1: Buffer, use_jit: bool = True) -> float:
    l0, l1_ = _run_step(self, [(self.r0, tok0, tgt0), (self.r1, tok1, tgt1)], use_jit)
    return 0.5 * (float(l0.numpy(raw=True).flat[0]) + float(l1_.numpy(raw=True).flat[0]))


# =============================================================================
# Offline compilation checks
# =============================================================================


def check_offline():
  """Compile full single-card and DDP training steps offline to `to='emit'` binaries."""
  t0 = time.perf_counter()
  for label, ddp, exchange_bf16 in (("single-card", False, False), ("ddp-f32", True, False), ("ddp-bf16", True, True)):
    trainer = Llama3Trainer(
      cfg=LLAMA3_TINY, bs=2, seq_len=64, wd=0.01, chunk_tiles=4,
      fused_opt=True, ddp=ddp, ddp_bf16=exchange_bf16, offline=True, grid=P150,
    )
    g = trainer.trace_offline()
    uniq = {p.binary.pid: p for _, p in g.launches}
    peak = max((p.binary.l1_end for p in uniq.values()), default=0)
    total_b = sum(len(p.binary.image) for p in uniq.values())
    print(f"Llama3 {label:11s} offline emit OK: {len(g.launches)} launches, {len(uniq)} unique kernels, "
          f"{total_b // 1024} KiB code, peak L1 0x{peak:x}")
  print(f"All Llama3 offline emit checks passed in {time.perf_counter() - t0:.2f}s")


def verify_offline():
  """Compile tiny single-card and DDP steps plus the 1B fast paths and the small GEMM fallback."""
  check_offline()
  one = Llama3Trainer(LLAMA3_1B, bs=16, seq_len=512, offline=True)
  graph = one.trace_offline()
  uniq = {p.binary.pid: p for _, p in graph.launches}
  print(f"1B offline emit OK: {len(graph.launches)} launches, {len(uniq)} unique kernels")
  bh.kernel(gemm_small, cores=4, mt=2, kt=4, nb=2).enqueue(
    graph, Buffer((2, 4, 16, 16), dtypes.bf16), Buffer((2, 4, 4, 16, 16), dtypes.bf16)
  )
  print("Small GEMM fallback offline emit OK")


# =============================================================================
# Hardware Numerical Verification, Overfit, 1B Training, and 2-Card DDP
# =============================================================================


def check_numerical(cfg=LLAMA3_TINY, *, seq_len=64, phases=3):
  import torch
  import torch.nn.functional as F

  bs, lr, wd = 2, 1e-3, 0.01
  trainer = Llama3Trainer(
    cfg=cfg, bs=bs, seq_len=seq_len, lr=lr, b1=0.9, b2=0.95, eps=1e-8, wd=wd,
    chunk_tiles=4, fused_opt=False, seed=42, phases=phases,
  )

  w_embed_0 = trainer.embed.unpack_w().astype(np.float64)
  w_final_norm_0 = trainer.final_norm.w.numpy(raw=True).ravel().astype(np.float64)
  layers_0 = []
  for l in trainer.layers:
    layers_0.append(dict(
      norm1=l.norm1.w.numpy(raw=True).ravel().astype(np.float64),
      wq=l.wq.unpack_w().astype(np.float64),
      wk=l.wk.unpack_w().astype(np.float64),
      wv=l.wv.unpack_w().astype(np.float64),
      wo=l.wo.unpack_w().astype(np.float64),
      norm2=l.norm2.w.numpy(raw=True).ravel().astype(np.float64),
      w_gate=l.w_gate.unpack_w().astype(np.float64),
      w_up=l.w_up.unpack_w().astype(np.float64),
      w_down=l.w_down.unpack_w().astype(np.float64),
    ))

  rng = np.random.default_rng(123)
  tok_np = rng.integers(0, cfg.vocab_size, (bs, seq_len), dtype=np.int32)
  tok_np[0, 1] = tok_np[0, 0]
  tok_np[1, 0] = tok_np[0, 0]
  tgt_np = rng.integers(0, cfg.vocab_size, (bs, seq_len), dtype=np.int32)
  tokens_tt, targets_tt = trainer.make_batch(tok_np, tgt_np)

  loss_tt = trainer.train_step(tokens_tt, targets_tt, use_jit=False)

  # Exact PyTorch FP64 reference
  cos_np, sin_np = precompute_rope(seq_len, cfg.head_dim, cfg.rope_theta, cfg.rope_scaling)
  half = cfg.head_dim // 2
  cos_t = torch.tensor(untile_2d(cos_np, seq_len, half), dtype=torch.float64)
  sin_t = torch.tensor(untile_2d(sin_np, seq_len, half), dtype=torch.float64)
  def pt_rmsnorm(x, w):
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + cfg.rms_norm_eps) * w
  def pt_rope(x):
    a, b = x[..., :half], x[..., half:]
    c, s = cos_t[None, :, None, :], sin_t[None, :, None, :]
    return torch.cat([a * c - b * s, b * c + a * s], dim=-1)

  w_emb_t = torch.tensor(w_embed_0, dtype=torch.float64, requires_grad=True)
  w_fn_t = torch.tensor(w_final_norm_0, dtype=torch.float64, requires_grad=True)
  pt_layers = [{k: torch.tensor(v, dtype=torch.float64, requires_grad=True) for k, v in d.items()} for d in layers_0]

  h = w_emb_t[torch.tensor(tok_np, dtype=torch.long)]
  mask = torch.triu(torch.full((seq_len, seq_len), float("-inf"), dtype=torch.float64), diagonal=1)
  for pl in pt_layers:
    xn = pt_rmsnorm(h, pl["norm1"])
    q = pt_rope((xn @ pl["wq"]).view(bs, seq_len, cfg.num_attention_heads, cfg.head_dim)).transpose(1, 2)
    k = pt_rope((xn @ pl["wk"]).view(bs, seq_len, cfg.num_key_value_heads, cfg.head_dim)).transpose(1, 2)
    v = (xn @ pl["wv"]).view(bs, seq_len, cfg.num_key_value_heads, cfg.head_dim).transpose(1, 2)
    scores = (q @ k.repeat_interleave(cfg.gqa_group, dim=1).transpose(-2, -1)) / math.sqrt(cfg.head_dim) + mask
    attn = (torch.softmax(scores, dim=-1) @ v.repeat_interleave(cfg.gqa_group, dim=1)).transpose(1, 2).contiguous().view(bs, seq_len, cfg.hidden_size)
    h = h + attn @ pl["wo"]
    xn2 = pt_rmsnorm(h, pl["norm2"])
    h = h + (F.silu(xn2 @ pl["w_gate"]) * (xn2 @ pl["w_up"])) @ pl["w_down"]

  logits = pt_rmsnorm(h, w_fn_t) @ w_emb_t.T
  loss_ref = F.cross_entropy(logits.view(-1, cfg.vocab_size), torch.tensor(tgt_np.reshape(-1), dtype=torch.long))
  loss_ref.backward()

  print(f"loss: tt={loss_tt:.6f} ref={loss_ref.item():.6f} abs_err={abs(loss_tt - loss_ref.item()):.2e}")
  assert abs(loss_tt - loss_ref.item()) < 5e-3, f"loss mismatch: {loss_tt} vs {loss_ref.item()}"

  def rel_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(1e-12, np.linalg.norm(b)))

  def check_param(name: str, p_init: np.ndarray, p_new_tt: np.ndarray, g_tt: np.ndarray, g_ref: np.ndarray, is_norm: bool = False):
    g_err = rel_err(g_tt, g_ref)
    p_decay = p_init if is_norm else p_init * (1.0 - lr * wd)
    p_adam_ref = p_decay - lr * g_tt / (np.abs(g_tt) + 1e-8)
    adam_err = float(np.max(np.abs(p_new_tt - p_adam_ref)))
    print(f"  {name:18s}: grad_rel={g_err:.2e}  adam_max_err={adam_err:.2e}")
    assert g_err < 3e-2, f"{name} grad error too high: {g_err}"
    assert adam_err < 2e-5, f"{name} adam update error too high: {adam_err}"

  check_param("embed (tied)", w_embed_0, trainer.embed.unpack_w(), trainer.embed.unpack_dw(), w_emb_t.grad.numpy())
  check_param(
    "final_norm", w_final_norm_0, trainer.final_norm.w.numpy(raw=True).ravel(),
    trainer.final_norm.dw.numpy(raw=True).ravel(), w_fn_t.grad.numpy(), is_norm=True,
  )
  for i, (l, l0, pl) in enumerate(zip(trainer.layers, layers_0, pt_layers)):
    for nm in ("norm1", "norm2"):
      p = getattr(l, nm)
      check_param(f"L{i}.{nm}", l0[nm], p.w.numpy(raw=True).ravel(), p.dw.numpy(raw=True).ravel(), pl[nm].grad.numpy(), is_norm=True)
    for nm in ("wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down"):
      p = getattr(l, nm)
      check_param(f"L{i}.{nm}", l0[nm], p.unpack_w(), p.unpack_dw(), pl[nm].grad.numpy())

  # Also verify fused_opt=True produces identical weights!
  trainer2 = Llama3Trainer(
    cfg=cfg, bs=bs, seq_len=seq_len, lr=lr, b1=0.9, b2=0.95, eps=1e-8, wd=wd,
    chunk_tiles=4, fused_opt=True, seed=42, phases=phases,
  )
  loss2 = trainer2.train_step(tokens_tt, targets_tt, use_jit=False)
  assert abs(loss2 - loss_tt) < 1e-6, f"fused_opt loss diff: {loss2} vs {loss_tt}"
  assert float(np.max(np.abs(trainer2.layers[0].wq.unpack_w() - trainer.layers[0].wq.unpack_w()))) < 1e-6
  assert float(np.max(np.abs(trainer2.embed.unpack_w() - trainer.embed.unpack_w()))) < 1e-6
  print("ALL FORWARD, BACKWARD, 2D-GEMM, FUSED-OPT & ADAMW CHECKS PASSED!")


def run_overfit(steps: int = 30, use_jit: bool = True):
  cfg = LLAMA3_TINY
  bs, seq_len = 2, 64
  trainer = Llama3Trainer(cfg=cfg, bs=bs, seq_len=seq_len, lr=3e-3, wd=0.0, chunk_tiles=4, fused_opt=True, seed=0)
  rng = np.random.default_rng(7)
  seq = rng.integers(0, cfg.vocab_size, (bs, seq_len + 1), dtype=np.int32)
  tokens, targets = trainer.make_batch(seq[:, :-1], seq[:, 1:])
  losses = []
  t0 = time.perf_counter()
  for step in range(steps):
    loss = trainer.train_step(tokens, targets, use_jit=use_jit)
    losses.append(loss)
    if step in (0, 1, 2, 5, 10, 20, steps - 1):
      print(f"step {step:3d}: loss={loss:.4f} ({(time.perf_counter() - t0) * 1e3:.1f} ms elapsed)")
  print(f"Overfit mini Llama 3 ({trainer.num_params() / 1e6:.2f}M params): loss {losses[0]:.4f} -> {losses[-1]:.4f}")
  assert losses[-1] < losses[0] * 0.25, f"loss did not drop enough: {losses[0]} -> {losses[-1]}"


def run_train_1b(
  bs: int = 16,
  seq_len: int = 512,
  steps: int = 5,
  lr: float = 3e-4,
  wd: float = 0.0,
  chunk_tiles: int = DEFAULT_CHUNK_TILES,
  phases: int = 3,
  use_jit: bool = True,
):
  print(
    f"Initializing Llama 3.2 1B (bs={bs}, seq={seq_len}, T={bs * seq_len}, ct={chunk_tiles}, phases={phases}, lr={lr}, wd={wd})...",
    flush=True,
  )
  t0 = time.perf_counter()
  trainer = Llama3Trainer(
    cfg=LLAMA3_1B, bs=bs, seq_len=seq_len, lr=lr, wd=wd,
    chunk_tiles=chunk_tiles, fused_opt=True, phases=phases, seed=0,
  )
  print(f"Initialized {trainer.num_params() / 1e9:.3f}B params in {time.perf_counter() - t0:.2f}s", flush=True)

  rng = np.random.default_rng(0)
  seq = rng.integers(0, LLAMA3_1B.vocab_size, (bs, seq_len + 1), dtype=np.int32)
  tokens, targets = trainer.make_batch(seq[:, :-1], seq[:, 1:])
  step_times = []
  for step in range(steps):
    ts = time.perf_counter()
    loss = trainer.train_step(tokens, targets, use_jit=use_jit)
    dt = time.perf_counter() - ts
    if step >= 2:
      step_times.append(dt)
    tok_s = (bs * seq_len) / dt
    print(f"step {step:2d}: loss={loss:.4f}  time={dt * 1e3:.1f} ms  ({tok_s:.1f} tok/s)", flush=True)
  if step_times:
    med = float(np.median(step_times))
    tflops = 6.0 * trainer.num_params() * (bs * seq_len) / med / 1e12
    print(f"Median steady-state step: {med * 1e3:.1f} ms  |  {(bs * seq_len) / med:.1f} tok/s  |  {tflops:.1f} MFU TFLOP/s")


def check_ddp():
  """Verify 2-card DDP matches 1-card (2x batch) numerically and keeps weights bit-identical across cards."""
  cfg = LLAMA3_TINY
  bs_per, seq_len, lr, wd = 2, 64, 1e-3, 0.01
  rng = np.random.default_rng(99)
  tok_np = rng.integers(0, cfg.vocab_size, (2 * bs_per, seq_len), dtype=np.int32)
  tgt_np = rng.integers(0, cfg.vocab_size, (2 * bs_per, seq_len), dtype=np.int32)

  get_cluster()
  single = Llama3Trainer(
    cfg=cfg, bs=2 * bs_per, seq_len=seq_len, lr=lr, wd=wd, chunk_tiles=4, fused_opt=True, seed=42, device=0,
  )
  ts, ys = single.make_batch(tok_np, tgt_np)
  loss_1 = single.train_step(ts, ys, use_jit=False)
  loss_2 = single.train_step(ts, ys, use_jit=False)
  w_ref_emb = single.embed.unpack_w()
  w_ref_q = single.layers[0].wq.unpack_w()
  del single

  ddp = Llama3DDP(cfg=cfg, bs_per_card=bs_per, seq_len=seq_len, lr=lr, wd=wd, chunk_tiles=4, fused_opt=True, seed=42)
  batch = ddp.make_batch(tok_np, tgt_np)
  dloss_1 = ddp.train_step(*batch, use_jit=False)
  dloss_2 = ddp.train_step(*batch, use_jit=False)
  print(f"step 1 loss: 1-card={loss_1:.6f}  2-card DDP={dloss_1:.6f}  diff={abs(loss_1 - dloss_1):.2e}")
  print(f"step 2 loss: 1-card={loss_2:.6f}  2-card DDP={dloss_2:.6f}  diff={abs(loss_2 - dloss_2):.2e}")
  assert abs(loss_1 - dloss_1) < 2e-3 and abs(loss_2 - dloss_2) < 2e-3
  r0_q, r1_q = ddp.r0.layers[0].wq.unpack_w(), ddp.r1.layers[0].wq.unpack_w()
  r0_e, r1_e = ddp.r0.embed.unpack_w(), ddp.r1.embed.unpack_w()
  sync_q = float(np.max(np.abs(r0_q - r1_q)))
  sync_e = float(np.max(np.abs(r0_e - r1_e)))
  diff_q = float(np.max(np.abs(r0_q - w_ref_q)))
  diff_e = float(np.max(np.abs(r0_e - w_ref_emb)))
  print(f"card0 vs card1 sync max_err: wq={sync_q:.2e}  embed={sync_e:.2e}")
  print(f"2-card DDP vs 1-card max_err: wq={diff_q:.2e}  embed={diff_e:.2e}")
  assert sync_q == 0.0 and sync_e == 0.0, f"cards diverged: wq={sync_q}, embed={sync_e}"
  assert diff_q < 2e-4 and diff_e < 2e-4, f"DDP vs 1-card mismatch: wq={diff_q}, embed={diff_e}"
  print("2-CARD DDP NUMERICAL & BIT-EXACT SYNC CHECK PASSED!")


def run_train_1b_ddp(
  bs_per: int = 16,
  seq_len: int = 512,
  steps: int = 5,
  lr: float = 3e-4,
  wd: float = 0.0,
  chunk_tiles: int = DEFAULT_CHUNK_TILES,
  phases: int = 3,
  ddp_bf16: bool = False,
  use_jit: bool = True,
):
  total_tok = 2 * bs_per * seq_len
  print(
    f"Initializing 2-card DDP Llama 3.2 1B (bs={bs_per}/card x2, seq={seq_len}, T={total_tok}, "
    f"ct={chunk_tiles}, phases={phases}, bf16_exch={ddp_bf16})...",
    flush=True,
  )
  t0 = time.perf_counter()
  ddp = Llama3DDP(
    cfg=LLAMA3_1B, bs_per_card=bs_per, seq_len=seq_len, lr=lr, wd=wd,
    chunk_tiles=chunk_tiles, fused_opt=True, phases=phases, ddp_bf16=ddp_bf16, seed=0,
  )
  print(f"Initialized {ddp.r0.num_params() / 1e9:.3f}B params on cards 0 & 1 in {time.perf_counter() - t0:.2f}s", flush=True)

  rng = np.random.default_rng(0)
  seq = rng.integers(0, LLAMA3_1B.vocab_size, (2 * bs_per, seq_len + 1), dtype=np.int32)
  batch = ddp.make_batch(seq[:, :-1], seq[:, 1:])
  step_times = []
  for step in range(steps):
    ts = time.perf_counter()
    loss = ddp.train_step(*batch, use_jit=use_jit)
    dt = time.perf_counter() - ts
    if step >= 2:
      step_times.append(dt)
    print(f"step {step:2d}: loss={loss:.4f}  time={dt * 1e3:.1f} ms  ({total_tok / dt:.1f} tok/s)", flush=True)
  if step_times:
    med = float(np.median(step_times))
    tflops = 6.0 * ddp.r0.num_params() * total_tok / med / 1e12
    print(f"2-card DDP median step: {med * 1e3:.1f} ms  |  {total_tok / med:.1f} tok/s  |  {tflops:.1f} MFU TFLOP/s")


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--verify", action="store_true", help="compile tiny and full model kernels offline")
  ap.add_argument("--check-offline", action="store_true", help="alias for --verify")
  ap.add_argument("--offline-1b", action="store_true", help="compile a full 1B training step with the selected dimensions offline")
  ap.add_argument("--offline", action="store_true", help="compile all single-card and DDP kernels offline without hardware")
  ap.add_argument("--check", action="store_true", help="verify the full training step against PyTorch FP64 (emit only with --offline)")
  ap.add_argument("--check-ddp", action="store_true", help="verify 2-card DDP matches 1-card (2x batch) and stays bit-synced (requires linked cards)")
  ap.add_argument("--ddp", action="store_true", help="run 2-card DDP Llama 3.2 1B training over TT-link")
  ap.add_argument("--ddp-bf16", action="store_true", help="exchange gradients in bf16 instead of FP32 in DDP")
  ap.add_argument("--overfit", action="store_true", help="overfit a synthetic batch with mini Llama 3")
  ap.add_argument("--bs", type=int, default=16, help="batch size per card")
  ap.add_argument("--seq", type=int, default=512)
  ap.add_argument("--steps", type=int, default=5)
  ap.add_argument("--lr", type=float, default=3e-4)
  ap.add_argument("--wd", type=float, default=0.0)
  ap.add_argument("--chunk-tiles", type=int, default=DEFAULT_CHUNK_TILES, help="maximum number of 16-token tiles per LM head chunk")
  ap.add_argument("--phases", type=int, default=3, choices=(2, 3))
  ap.add_argument("--no-jit", action="store_true")
  args = ap.parse_args()

  if args.verify or args.check_offline or (args.check and args.offline):
    return verify_offline()
  if args.offline_1b:
    t0 = time.perf_counter()
    trainer = Llama3Trainer(
      LLAMA3_1B, bs=args.bs, seq_len=args.seq, wd=args.wd, chunk_tiles=args.chunk_tiles,
      phases=args.phases, fused_opt=True, ddp=args.ddp, ddp_bf16=args.ddp_bf16, offline=True, grid=P150,
    )
    g = trainer.trace_offline()
    uniq = {p.binary.pid: p for _, p in g.launches}
    peak = max((p.binary.l1_end for p in uniq.values()), default=0)
    print(
      f"1B offline build in {time.perf_counter() - t0:.2f}s, {len(g.launches)} launches, "
      f"{len(uniq)} binaries, peak L1 {peak / 1024:.0f} KiB"
    )
    return
  if args.offline:
    return check_offline()
  if args.check:
    check_numerical(phases=args.phases)
    # Exercise the 1B attention fast path and repeated IDs in the sparse embedding update.
    blocked = replace(LLAMA3_TINY, head_dim=64, hidden_size=256, num_key_value_heads=1, intermediate_size=512, vocab_size=8192)
    return check_numerical(blocked, seq_len=128, phases=args.phases)
  if args.check_ddp:
    return check_ddp()
  if args.overfit:
    return run_overfit(steps=30, use_jit=not args.no_jit)
  if args.ddp:
    return run_train_1b_ddp(
      bs_per=args.bs, seq_len=args.seq, steps=args.steps, lr=args.lr, wd=args.wd,
      chunk_tiles=args.chunk_tiles, phases=args.phases, ddp_bf16=args.ddp_bf16, use_jit=not args.no_jit,
    )
  run_train_1b(
    bs=args.bs, seq_len=args.seq, steps=args.steps, lr=args.lr, wd=args.wd,
    chunk_tiles=args.chunk_tiles, phases=args.phases, use_jit=not args.no_jit,
  )


if __name__ == "__main__":
  main()
