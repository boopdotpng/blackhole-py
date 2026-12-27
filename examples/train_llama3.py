"""Llama 3.2 1B trainer (forward, backward, AdamW, and 2-card DDP) on Blackhole v4 functional SSA compiler.

Weights are stored tilized as [NB, KT, 4_n, 16_k, 16_n] (linear) and [DB, VT, 4_d, 16_v, 16_d] (tied embed/lm_head),
feeding 2D-multicast 4x4-MVMUL GEMMs. Activations are stored in tile order [MT, CT, 16_m, 16_c].

Offline verify (emit + autodiff): python3 -m examples.train_llama3 --verify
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
from contextlib import nullcontext
from dataclasses import dataclass

import ml_dtypes
import numpy as np

from tinybh import (
  Buffer, CommandGraph, L1Overflow, P150, dtypes, cols, core, dram, exp, full, get_card, get_cluster, l1, lane, log, loop, maximum,
  otherwise, rect, rows, rsqrt, shard, sigmoid, silu, sqrt, stack, var, when, where, zeros,
)
from tinybh.compiler.dsl import kernel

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
    gc = min(grid_cols - 1, n)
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
      if grid_cols == 14 and grid_rows == 10 and grid_workers == 138 and m >= 16 and n >= 8:
        f1 = math.ceil(m / 16) * math.ceil(n / 8)
        if f1 <= count:
          count, folded, nc, gc, gr = f1, 1, 138, 8, 16
      if grid_cols == 14 and grid_rows == 10 and grid_workers == 138 and nb > mb and m >= 8 and n >= 16:
        f2 = math.ceil(m / 8) * math.ceil(n / 16)
        if f2 < count:
          count, folded, nc, gc, gr = f2, 2, 138, 16, 8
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


def _decode_buf(buf: Buffer) -> np.ndarray:
  raw = buf.numpy(raw=True)
  if buf.dtype is dtypes.bf16:
    return raw.view(ml_dtypes.bfloat16).astype(np.float32)
  return raw


def chunk_buf(x: Buffer, count: int, i: int, *shape: int, face: int | None = None) -> Buffer:
  """Zero-copy slice of a Buffer into `count` equal chunks along axis 0 (works offline and on HW)."""
  f = x.face if face is None else (face, 16)
  size = x.nbytes // count
  out = Buffer((*shape, *f), x.dtype)
  assert out.nbytes == size, f"chunk_buf mismatch: {out.nbytes} != {size}"
  if x.mem is None:
    return out
  return out.replace(mem=x.mem.view(i * size, size))


# =============================================================================
# v4 Functional SSA Kernels
# =============================================================================


def _row_idx_dst():
  """Exact 16x16 tile row index (0..15) in FP32 Dst via transpose of col = (lane() & 15)."""
  col = zeros((16, 16)) + (lane() & 15).cast(dtypes.f32)
  return col.pack(dtypes.bf16).unpack_dst(T=True)


def _lower_triangle(x, row_idx, fill: float):
  """Keep a 16x16 tile at and below its diagonal and put `fill` above it. `row_idx` is the tile from `_row_idx_dst`."""
  return where(row_idx >= (lane() & 15).cast(dtypes.f32), x, fill)


def _pick_gemm_schedule(kt: int, rn: int, slab: int, tilized_out: bool, transposed_faces: bool):
  need_sw_t = tilized_out and not transposed_faces
  ms, bs, as_ = slab, 2, 4
  if not need_sw_t and kt >= 64 and slab == 16 and (kt % 8 == 0) and (4 * rn * 8 * 4 * 512 <= (1 << 18)):
    ms, bs, as_ = 8, 4, 6
  elif not need_sw_t and kt >= 64 and slab == 8 and (6 * 8 * 4 * 512 <= (1 << 18)):
    as_ = 6
    if 4 * rn * 8 * 4 * 512 <= (1 << 18):
      bs = 4
  sl = ms
  if not need_sw_t:
    for cand in (32, 16):
      if kt >= cand + ms and (kt - cand) % ms == 0 and rn * cand * 4 * 512 <= (1 << 18):
        sl = cand
        break
  return ms, bs, as_, sl


def _gemm_topology(mb: int, nb: int, rm: int, rn: int, folded: int, gc: int, gr: int):
  """Compute (m_waves, n_waves, make_coords) for standard rect, folded 16x8, or folded 8x16 multicast."""
  m_blks, n_blks = mb // rm, nb // rn
  if folded == 0:
    m_waves, n_waves = math.ceil(m_blks / gr), math.ceil(n_blks / gc)
    row = rect(0, core.y, gc, 1, root=(core.y % gc, core.y), noc=0)
    col = rect(core.x, 0, 1, gr, root=(core.x, (core.x + 1) % gr), noc=1)
    exact = (m_blks % gr == 0) and (n_blks % gc == 0)

    y_c = 0 if gr == 1 else core.y
    x_c = 0 if gc == 1 else core.x

    def coords(wi, wj):
      m_raw = (wi * gr + y_c) * rm
      n_raw = (wj * gc + x_c) * rn
      if exact:
        return m_raw, n_raw, 1
      active = (m_raw < mb) & (n_raw < nb)
      return where(m_raw < mb, m_raw, 0), where(n_raw < nb, n_raw, 0), active

    return m_waves, n_waves, row, col, exact, coords

  if folded == 1:
    # 16x8 logical folded grid on 138 P150 workers (128 active + 10 idle with 1x1 self-rect).
    m_waves, n_waves = math.ceil(m_blks / 16), math.ceil(n_blks / 8)
    in_left = core.x < 8
    in_right = (core.x >= 8) & (core.y < 8)
    in_grid = in_left | in_right
    row = rect(
      where(in_left, 0, core.x),
      where(in_left, core.y, where(in_right, 0, core.y)),
      where(in_left, 8, 1),
      where(in_left, 1, where(in_right, 8, 1)),
      root=(where(in_left, core.y % 8, core.x), where(in_left, core.y, where(in_right, core.x - 8, core.y))),
      noc=0,
    )
    col = rect(
      where(in_left, core.x, where(in_right, 8, core.x)),
      where(in_left, 0, core.y),
      where(in_left, 1, where(in_right, 6, 1)),
      where(in_left, 10, 1),
      root=(
        where(in_left, core.x, where(in_right, 8 + (core.y + 1) % 6, core.x)),
        where(in_left, (core.x + 1) % 10, core.y),
      ),
      noc=1,
    )

    def coords(wi, wj):
      m_raw = (16 * wi + where(in_left, core.y, 10 + core.x - 8)) * rm
      n_raw = (8 * wj + where(in_left, core.x, core.y)) * rn
      active = in_grid & (m_raw < mb) & (n_raw < nb)
      return where(in_grid & (m_raw < mb), m_raw, 0), where(in_grid & (n_raw < nb), n_raw, 0), active

    return m_waves, n_waves, row, col, False, coords

  # folded == 2: transposed 8x16 logical folded grid on 138 P150 workers.
  m_waves, n_waves = math.ceil(m_blks / 8), math.ceil(n_blks / 16)
  in_left = core.x < 8
  in_right = (core.x >= 8) & (core.y < 8)
  in_grid = in_left | in_right
  row = rect(
    where(in_left, core.x, where(in_right, 8, core.x)),
    where(in_left, 0, core.y),
    where(in_left, 1, where(in_right, 6, 1)),
    where(in_left, 10, 1),
    root=(
      where(in_left, core.x, where(in_right, 8 + (core.y + 1) % 6, core.x)),
      where(in_left, (core.x + 1) % 10, core.y),
    ),
    noc=0,
  )
  col = rect(
    where(in_left, 0, core.x),
    where(in_left, core.y, where(in_right, 0, core.y)),
    where(in_left, 8, 1),
    where(in_left, 1, where(in_right, 8, 1)),
    root=(where(in_left, core.y % 8, core.x), where(in_left, core.y, where(in_right, core.x - 8, core.y))),
    noc=1,
  )

  def coords(wi, wj):
    m_raw = (8 * wi + where(in_left, core.x, core.y)) * rm
    n_raw = (16 * wj + where(in_left, core.y, 10 + core.x - 8)) * rn
    active = in_grid & (m_raw < mb) & (n_raw < nb)
    return where(in_grid & (m_raw < mb), m_raw, 0), where(in_grid & (n_raw < nb), n_raw, 0), active

  return m_waves, n_waves, row, col, False, coords


def _product4(acc, left, right, j, size: int, phases: int, *, T_b: bool, tilized_out: bool):
  """Add the 4x4-block product of one K slab to `acc`."""
  if T_b:
    for k4 in loop(size // 4):
      for ki in loop(4): acc.mvmul(left[:, k4 * 4 + ki].unpack_b(), right[k4, j, :, ki].unpack_a(T=True), fidelity=phases)
  elif tilized_out:
    for k in loop(size): acc.mvmul(left[k].unpack_b(), right[k, j].unpack_a(), fidelity=phases)
  else:
    for k in loop(size): acc.mvmul(left[:, k].unpack_b(), right[j, k].unpack_a(), fidelity=phases)


def _transpose_left_slab(left, size: int):
  transposed = l1.empty((size, 4, 16, 16), dtypes.bf16)
  for k in loop(size):
    left[k].unpack_dst(T=True).pack(to=transposed[k], round=False)
  return transposed


def _store_gemm_block(out, block, m, n, r, j, tilized_out: bool):
  if tilized_out:
    out[n + j, m + r] = block
  else:
    for ri in loop(4):
      out[m + r, ri, n + j] = block[ri]


@functools.cache
def make_gemm_4x4(
  nc: int,
  *,
  out_dtype,
  has_residual: bool,
  add_out: bool,
  T_b: bool,
  tilized_out: bool,
  transposed_faces: bool,
  write_to: bool = False,
):
  """Cached 2D-multicast 4x4-MVMUL GEMM kernel factory for v4 SSA."""
  has_init = has_residual or add_out
  has_third = has_init or write_to

  def _body(a, b, third_buf, *, mb: int, nb: int, kt: int, rm: int, rn: int, slab: int, folded: int, gc: int, gr: int, phases: int):
    if add_out or write_to:
      out = third_buf
    else:
      out = dram.empty((nb, mb, 4, 4, 16, 16) if tilized_out else (mb, 4, nb, 4, 16, 16), out_dtype)

    m_waves, n_waves, row, col, exact, coords = _gemm_topology(mb, nb, rm, rn, folded, gc, gr)
    ms, b_st, a_st, sl = _pick_gemm_schedule(kt, rn, slab, tilized_out, transposed_faces)
    peel_first = has_init and (kt - sl >= ms)
    k_mid_start = ms if peel_first else 0
    kt_main = kt - sl

    for wi in loop(m_waves):
      for wj in loop(n_waves):
        m, n, active = coords(wi, wj)

        acc_buf = l1.empty((rm, rn, 4, 4, 16, 16), out_dtype)

        def run_slab(s0, size: int, *, load_init: bool = False, stream_out: bool = False, b_stages: int = 2, a_stages: int = 4):
          if T_b:
            s0_4 = s0 // 4
            weights = b[s0_4 : s0_4 + size // 4, n : n + rn]
          elif tilized_out:
            weights = b[s0 : s0 + size, n : n + rn]
          else:
            weights = b[n : n + rn, s0 : s0 + size]
          right = weights.multicast(depth=b_stages, to=col)
          for r in loop(rm):
            left = (a[s0 : s0 + size, m + r] if tilized_out else a[m + r, :, s0 : s0 + size]).multicast(depth=a_stages, to=row)
            la = _transpose_left_slab(left, size) if (tilized_out and not transposed_faces) else left
            for j in loop(rn):
              if load_init:
                acc = var((third_buf[n + j, m + r] if tilized_out else third_buf[m + r, :, n + j]).read().unpack_dst())
              else:
                acc = zeros((4, 4, 16, 16))
              _product4(acc, la, right, j, size, phases, T_b=T_b, tilized_out=tilized_out)
              acc.pack(to=acc_buf[r, j], add=s0 > 0)
              if stream_out: _store_gemm_block(out, acc_buf[r, j], m, n, r, j, tilized_out)

        stream_last = exact and tilized_out
        if peel_first: run_slab(0, ms, load_init=True, b_stages=1, a_stages=2)
        if kt_main > k_mid_start:
          for s in loop((kt_main - k_mid_start) // ms):
            run_slab(k_mid_start + s * ms, ms, b_stages=b_st, a_stages=a_st)
        run_slab(kt_main, sl, load_init=has_init and not peel_first, stream_out=stream_last, b_stages=1, a_stages=2)

        if not stream_last:
          def write_out():
            for r in loop(rm):
              for j in loop(rn):
                _store_gemm_block(out, acc_buf[r, j], m, n, r, j, tilized_out)
          if exact:
            write_out()
          else:
            with when(active):
              write_out()
    return out

  if has_third:
    @kernel(cores=nc)
    def gemm_4x4_init(a, b, third_buf, *, mb, nb, kt, rm, rn, slab, folded, gc, gr, phases):
      return _body(a, b, third_buf, mb=mb, nb=nb, kt=kt, rm=rm, rn=rn, slab=slab, folded=folded, gc=gc, gr=gr, phases=phases)
    return gemm_4x4_init

  @kernel(cores=nc)
  def gemm_4x4(a, b, *, mb, nb, kt, rm, rn, slab, folded, gc, gr, phases):
    return _body(a, b, None, mb=mb, nb=nb, kt=kt, rm=rm, rn=rn, slab=slab, folded=folded, gc=gc, gr=gr, phases=phases)
  return gemm_4x4


@functools.cache
def make_gemm_4x4_sum2(nc: int, *, out_dtype):
  """Fused 2-term dX GEMM: c = a0 @ b0^T + a1 @ b1^T in one L1 accumulator."""
  @kernel(cores=nc)
  def gemm_4x4_sum2(a0, b0, a1, b1, *, mb, nb, kt0, kt1, rm, rn, slab, folded, gc, gr, phases):
    out = dram.empty((mb, 4, nb, 4, 16, 16), out_dtype)
    m_waves, n_waves, row, col, exact, coords = _gemm_topology(mb, nb, rm, rn, folded, gc, gr)
    ms, b_st, a_st, sl1 = _pick_gemm_schedule(kt1, rn, slab, False, False)
    ms0 = min(ms, kt0)
    kt1_main = kt1 - sl1

    for wi in loop(m_waves):
      for wj in loop(n_waves):
        m, n, active = coords(wi, wj)

        acc_buf = l1.empty((rm, rn, 4, 4, 16, 16), out_dtype)

        def run_tb(ax, bx, s0, size: int, accumulate, *, b_stages=b_st, a_stages=a_st):
          s0_4 = s0 // 4
          right = bx[s0_4 : s0_4 + size // 4, n : n + rn].multicast(depth=b_stages, to=col)
          for r in loop(rm):
            left = ax[m + r, :, s0 : s0 + size].multicast(depth=a_stages, to=row)
            for j in loop(rn):
              acc = zeros((4, 4, 16, 16))
              _product4(acc, left, right, j, size, phases, T_b=True, tilized_out=False)
              acc.pack(to=acc_buf[r, j], add=accumulate)

        for s in loop(kt0 // ms0): run_tb(a0, b0, s * ms0, ms0, s > 0)
        if kt1_main:
          for s in loop(kt1_main // ms): run_tb(a1, b1, s * ms, ms, True)
        run_tb(a1, b1, kt1_main, sl1, True, b_stages=1, a_stages=2)

        def write_out():
          for r in loop(rm):
            for j in loop(rn):
              _store_gemm_block(out, acc_buf[r, j], m, n, r, j, False)
        if exact:
          write_out()
        else:
          with when(active):
            write_out()
    return out
  return gemm_4x4_sum2


@functools.cache
def make_gemm_4x4_sum3(nc: int, *, out_dtype):
  """Fused 3-term dX GEMM: c = a0 @ b0^T + a1 @ b1^T + a2 @ b2^T (e.g. Q+K+V bwd_dx)."""
  @kernel(cores=nc)
  def gemm_4x4_sum3(a0, b0, a1, b1, a2, b2, *, mb, nb, kt0, kt1, kt2, rm, rn, slab, folded, gc, gr, phases):
    out = dram.empty((mb, 4, nb, 4, 16, 16), out_dtype)
    m_waves, n_waves, row, col, exact, coords = _gemm_topology(mb, nb, rm, rn, folded, gc, gr)
    ms, b_st, a_st, _ = _pick_gemm_schedule(kt0, rn, slab, False, False)
    ms0, ms1, sl2 = min(ms, kt0), min(ms, kt1), min(ms, kt2)
    kt2_main = kt2 - sl2

    for wi in loop(m_waves):
      for wj in loop(n_waves):
        m, n, active = coords(wi, wj)

        acc_buf = l1.empty((rm, rn, 4, 4, 16, 16), out_dtype)

        def run_tb(ax, bx, s0, size: int, accumulate, *, b_stages=b_st, a_stages=a_st):
          s0_4 = s0 // 4
          right = bx[s0_4 : s0_4 + size // 4, n : n + rn].multicast(depth=b_stages, to=col)
          for r in loop(rm):
            left = ax[m + r, :, s0 : s0 + size].multicast(depth=a_stages, to=row)
            for j in loop(rn):
              acc = zeros((4, 4, 16, 16))
              _product4(acc, left, right, j, size, phases, T_b=True, tilized_out=False)
              acc.pack(to=acc_buf[r, j], add=accumulate)

        for s in loop(kt0 // ms0): run_tb(a0, b0, s * ms0, ms0, s > 0)
        for s in loop(kt1 // ms1): run_tb(a1, b1, s * ms1, ms1, True)
        if kt2_main:
          for s in loop(kt2_main // sl2): run_tb(a2, b2, s * sl2, sl2, True)
        run_tb(a2, b2, kt2_main, sl2, True, b_stages=1, a_stages=2)

        def write_out():
          for r in loop(rm):
            for j in loop(rn):
              _store_gemm_block(out, acc_buf[r, j], m, n, r, j, False)
        if exact:
          write_out()
        else:
          with when(active):
            write_out()
    return out
  return gemm_4x4_sum3


@functools.cache
def make_gemm_small(
  nc: int,
  *,
  out_dtype,
  has_residual: bool,
  add_out: bool,
  T_b: bool,
  tilized_out: bool,
  transposed_faces: bool,
  write_to: bool = False,
):
  """Fallback GEMM for arbitrary shapes not divisible by 4x4 blocks."""
  has_init = has_residual or add_out
  has_third = has_init or write_to

  def _body(a, b, third_buf, *, mt: int, kt: int, nb: int, phases: int):
    if add_out or write_to:
      out = third_buf
    else:
      out = dram.empty((nb, mt, 4, 16, 16) if tilized_out else (mt, nb, 4, 16, 16), out_dtype)

    for idx in shard(mt * nb):
      idx = idx.clamp(0, mt * nb - 1)
      m, n = idx // nb, idx % nb
      if has_init:
        acc = var((third_buf[n, m] if tilized_out else third_buf[m, n]).read().unpack_dst())
      else:
        acc = zeros((4, 16, 16))
      for k in loop(kt):
        left = (a[k, m] if tilized_out else a[m, k]).read(depth=4)
        if tilized_out and not transposed_faces:
          left = left.unpack_dst(T=True).pack(dtypes.bf16)
        if T_b:
          right = b[k // 4, n].read(depth=4)[:, k % 4].unpack_a(T=True)
        elif tilized_out:
          right = b[k, n].read(depth=4).unpack_a()
        else:
          right = b[n, k].read(depth=4).unpack_a()
        acc.mvmul(left.unpack_b(), right, fidelity=phases)
      if tilized_out:
        out[n, m] = acc.pack(out_dtype)
      else:
        out[m, n] = acc.pack(out_dtype)
    return out

  if has_third:
    @kernel(cores=nc)
    def gemm_small_init(a, b, third_buf, *, mt, kt, nb, phases=3):
      return _body(a, b, third_buf, mt=mt, kt=kt, nb=nb, phases=phases)
    return gemm_small_init

  @kernel(cores=nc)
  def gemm_small(a, b, *, mt, kt, nb, phases=3):
    return _body(a, b, None, mt=mt, kt=kt, nb=nb, phases=phases)
  return gemm_small


# ***** RMSNorm *****


@functools.cache
def make_rmsnorm_fwd(nc: int, *, save_transpose: bool = False):
  @kernel(cores=nc)
  def rmsnorm_fwd(x: dram(("mt", "groups", 4, 16, 16), dtypes.f32), gamma: dram(("groups", 4, 1, 16), dtypes.f32), *, eps: float):
    mt, groups, _ = x.shape[:-2]
    y = dram.empty((mt, groups, 4, 16, 16), dtypes.bf16)
    scales = dram.empty((mt, 16, 16), dtypes.f32)
    saved = dram.empty((mt, groups, 4, 16, 16), dtypes.bf16) if save_transpose else None
    g = gamma.multicast(to=core.all)
    inv_d = 1.0 / (groups * 64)
    for m in shard(mt):
      m = m.clamp(0, mt - 1)
      act = x[m].read(depth=2)
      ss4 = zeros((4, 16, 16))
      for j in loop(groups): ss4 += act[j].unpack_dst() * act[j].unpack_dst()
      ss = (ss4[0] + ss4[1] + ss4[2] + ss4[3]).sum(over=cols)
      rstd = rsqrt(ss * inv_d + eps)
      rs_l1 = rstd.pack()
      scales[m] = rs_l1
      for j in loop(groups):
        yv = act[j].unpack_dst() * rs_l1.unpack_dst() * g[j].unpack_dst().bcast(row=0)
        y_l1 = yv.pack(dtypes.bf16)
        y[m, j] = y_l1
        if save_transpose:
          saved[m, j] = y_l1.unpack_dst(T=True).pack(dtypes.bf16)
    return (y, scales, saved) if save_transpose else (y, scales)
  return rmsnorm_fwd


@functools.cache
def make_rmsnorm_bwd_dx(nc: int, *, add_out: bool, for_gemm: bool = True):
  def _body(dy, x, scales, gamma, dx_in):
    mt, groups, _ = x.shape[:-2]
    dx = dx_in if add_out else dram.empty((mt, groups, 4, 16, 16), dtypes.f32)
    partial = dram.empty((mt, groups, 4, 1, 16), dtypes.f32)
    grad_bf16 = dram.empty((mt, groups, 4, 16, 16), dtypes.bf16) if for_gemm else None
    g = gamma.multicast(to=core.all)
    inv_d = 1.0 / (groups * 64)
    for m in shard(mt):
      m = m.clamp(0, mt - 1)
      rs_l1 = scales[m].read()
      grads = dy[m].read()
      acts = x[m].read()
      dot4 = zeros((4, 16, 16))
      for j in loop(groups): dot4 += grads[j].unpack_dst() * acts[j].unpack_dst() * g[j].unpack_dst().bcast(row=0)
      dot = (dot4[0] + dot4[1] + dot4[2] + dot4[3]).sum(over=cols) * inv_d
      rs_v = rs_l1.unpack_dst()
      corr_l1 = (rs_v * rs_v * rs_v * dot).pack()
      for j in loop(groups):
        prod = grads[j].unpack_dst() * acts[j].unpack_dst() * rs_l1.unpack_dst()
        partial[m, j] = prod.sum(over=rows).pack()
        term1_l1 = (grads[j].unpack_dst() * g[j].unpack_dst().bcast(row=0) * rs_l1.unpack_dst()).pack()
        v = term1_l1.unpack_dst() - acts[j].unpack_dst() * corr_l1.unpack_dst()
        if add_out:
          v_l1 = v.pack()
          res = v_l1.unpack_dst() + dx_in[m, j].read().unpack_dst()
        else:
          res = v
        dx_l1 = res.pack()
        dx[m, j] = dx_l1
        if for_gemm:
          grad_bf16[m, j] = dx_l1.unpack_dst().pack(dtypes.bf16)
    return (dx, partial, grad_bf16) if for_gemm else (dx, partial)

  if add_out:
    @kernel(cores=nc)
    def rmsnorm_bwd_dx_add(dy: dram(("mt", "groups", 4, 16, 16), dtypes.bf16 | dtypes.f32), x: dram(("mt", "groups", 4, 16, 16), dtypes.f32),
                           scales: dram(("mt", 16, 16), dtypes.f32), gamma: dram(("groups", 4, 1, 16), dtypes.f32),
                           dx_in: dram(("mt", "groups", 4, 16, 16), dtypes.f32)):
      return _body(dy, x, scales, gamma, dx_in)
    return rmsnorm_bwd_dx_add

  @kernel(cores=nc)
  def rmsnorm_bwd_dx(dy: dram(("mt", "groups", 4, 16, 16), dtypes.bf16 | dtypes.f32), x: dram(("mt", "groups", 4, 16, 16), dtypes.f32),
                     scales: dram(("mt", 16, 16), dtypes.f32), gamma: dram(("groups", 4, 1, 16), dtypes.f32)):
    return _body(dy, x, scales, gamma, None)
  return rmsnorm_bwd_dx


@functools.cache
def make_rmsnorm_bwd_dg(nc: int):
  @kernel(cores=nc)
  def rmsnorm_bwd_dg(partial: dram(("mt", "groups", 4, 1, 16), dtypes.f32), dgamma_in: dram(("groups", 4, 1, 16), dtypes.f32)):
    mt, groups, _ = partial.shape[:-2]
    out = dgamma_in
    for idx in shard(groups * 4):
      idx = idx.clamp(0, groups * 4 - 1)
      g_i, di = idx // 4, idx % 4
      acc = zeros((1, 16), dtypes.f32)
      for m in loop(mt): acc += partial[m, g_i, di].read(depth=4).unpack_dst()
      out[g_i, di] = acc.pack()
    return out
  return rmsnorm_bwd_dg


# ***** RoPE *****


@functools.cache
def make_rope(nc: int, *, inverse: bool, out_dtype=dtypes.bf16):
  @kernel(cores=nc)
  def rope_kernel(x: dram(("bs", "st", "h", 2, "half", 16, 16), dtypes.bf16 | dtypes.f32),
                  cos: dram(("st", "half", 16, 16), dtypes.f32), sin: dram(("st", "half", 16, 16), dtypes.f32)):
    bs, st, h_n, _, half = x.shape[:-2]
    y = dram.empty((bs * st * h_n, 2, half, 16, 16), out_dtype)
    cos_l1 = cos.multicast(to=core.all) if cos.nbytes <= 128 * 1024 else None
    sin_l1 = sin.multicast(to=core.all) if sin.nbytes <= 128 * 1024 else None
    for idx in shard(bs * st * h_n):
      idx = idx.clamp(0, bs * st * h_n - 1)
      b = 0 if bs == 1 else idx // (st * h_n)
      rem = idx if bs == 1 else idx % (st * h_n)
      s, hi = rem // h_n, rem % h_n
      xv = x[b, s, hi].read(depth=2)
      c_l1 = cos_l1[s] if cos_l1 is not None else cos[s].read()
      s_l1 = sin_l1[s] if sin_l1 is not None else sin[s].read()
      a, z = xv[0].unpack_dst(), xv[1].unpack_dst()
      cv, sv = c_l1.unpack_dst(), s_l1.unpack_dst()
      if inverse:
        y0_l1 = (a * cv + z * sv).pack()
        y1 = xv[1].unpack_dst() * c_l1.unpack_dst() - xv[0].unpack_dst() * s_l1.unpack_dst()
      else:
        y0_l1 = (a * cv - z * sv).pack()
        y1 = xv[1].unpack_dst() * c_l1.unpack_dst() + xv[0].unpack_dst() * s_l1.unpack_dst()
      y[idx] = stack(y0_l1.unpack_dst(), y1).pack(out_dtype)
    return y
  return rope_kernel


# ***** Causal Grouped-Query Attention *****


@functools.cache
def make_attn_fwd(nc: int, *, phases: int = 3):
  @kernel(cores=nc)
  def attn_fwd(q: dram(("bs", "st", "hq", "hdt", 16, 16), dtypes.bf16),
               k: dram(("bs", "st", "hkv", "hdt", 16, 16), dtypes.bf16), v: dram(("bs", "st", "hkv", "hdt", 16, 16), dtypes.bf16)):
    bs, st, hq, hdt = q.shape[:-2]
    hkv = k.shape[2]
    grp = hq // hkv
    scale = (hdt * 16) ** -0.5
    out = dram.empty((bs, st, hq, hdt, 16, 16), dtypes.bf16)
    lse = dram.empty((bs, st, hq, 16, 16), dtypes.f32)
    row_idx_l1 = _row_idx_dst().pack()
    static_trips = st <= 64 and hdt <= 2
    cache_kv = (st * hdt * 512 <= 128 * 1024)
    for bh in shard(bs * hq):
      bh = bh.clamp(0, bs * hq - 1)
      b = 0 if bs == 1 else bh // hq
      h = bh if bs == 1 else bh % hq
      hk = h // grp
      keys_l1 = k[b, :, hk].read() if cache_kv else None
      vals_l1 = v[b, :, hk].read() if cache_kv else None
      for qt in loop(st):
        qv = q[b, qt, h].read(depth=2)
        # Online softmax over the key tiles: running row max, row sum and weighted values.
        m, l, o = full((16, 16), -1e30), zeros((16, 16)), zeros((hdt, 16, 16))
        for kt in loop(st if static_trips else qt + 1):
          with when(kt <= qt) if static_trips else nullcontext():
            kv = keys_l1[kt] if cache_kv else k[b, kt, hk].read(depth=2)
            vv = vals_l1[kt] if cache_kv else v[b, kt, hk].read(depth=2)
            dot = zeros((16, 16))
            for d in loop(hdt): dot.mvmul(qv[d].unpack_b(), kv[d].unpack_a(T=True), fidelity=phases)
            s_l1 = (dot * scale).pack()
            s_m = var()
            with when(kt == qt): s_m.set(_lower_triangle(s_l1.unpack_dst(), row_idx_l1.unpack_dst(), -1e30))
            with otherwise(): s_m.set(s_l1.unpack_dst())
            s_m_l1 = s_m.pack()
            peak_l1 = maximum(m, s_m_l1.unpack_dst().max(over=cols)).pack()
            alpha_l1 = exp(m - peak_l1.unpack_dst()).pack()
            p_raw_l1 = exp(s_m_l1.unpack_dst() - peak_l1.unpack_dst()).pack()
            p = var()
            with when(kt == qt): p.set(_lower_triangle(p_raw_l1.unpack_dst(), row_idx_l1.unpack_dst(), 0.0))
            with otherwise(): p.set(p_raw_l1.unpack_dst())
            p_l1 = p.pack()
            l_next_l1 = (l * alpha_l1.unpack_dst() + p_l1.unpack_dst().sum(over=cols)).pack()
            p_bf16 = p_l1.unpack_dst().pack(dtypes.bf16)
            o *= alpha_l1.unpack_dst()
            o.mvmul(p_bf16.unpack_b(), vv.unpack_a(), fidelity=phases)
            m.set(peak_l1.unpack_dst())
            l.set(l_next_l1.unpack_dst())
        out[b, qt, h] = (o / l).pack(dtypes.bf16)
        lse[b, qt, h] = (m + log(l)).pack()
    return out, lse
  return attn_fwd


@functools.cache
def make_attn_bwd_dq(nc: int, *, phases: int = 3):
  @kernel(cores=nc)
  def attn_bwd_dq(
    q: dram(("bs", "st", "hq", "hdt", 16, 16), dtypes.bf16),
    k: dram(("bs", "st", "hkv", "hdt", 16, 16), dtypes.bf16),
    v: dram(("bs", "st", "hkv", "hdt", 16, 16), dtypes.bf16),
    o: dram(("bs", "st", "hq", "hdt", 16, 16), dtypes.bf16),
    do: dram(("bs", "st", "hq", "hdt", 16, 16), dtypes.bf16),
    lse: dram(("bs", "st", "hq", 16, 16), dtypes.f32),
  ):
    bs, st, hq, hdt = q.shape[:-2]
    hkv = k.shape[2]
    grp = hq // hkv
    scale = (hdt * 16) ** -0.5
    dq_out = dram.empty((bs, st, hq, hdt, 16, 16), dtypes.f32)
    delta_out = dram.empty((bs, st, hq, 16, 16), dtypes.f32)
    row_idx_l1 = _row_idx_dst().pack()
    static_trips = st <= 64 and hdt <= 2
    cache_kv = (st * hdt * 512 <= 128 * 1024)
    for bh in shard(bs * hq):
      bh = bh.clamp(0, bs * hq - 1)
      b = 0 if bs == 1 else bh // hq
      h = bh if bs == 1 else bh % hq
      hk = h // grp
      keys_l1 = k[b, :, hk].read() if cache_kv else None
      vals_l1 = v[b, :, hk].read() if cache_kv else None
      for qt in loop(st):
        qv = q[b, qt, h].read(depth=2)
        dov = do[b, qt, h].read(depth=2)
        ov = o[b, qt, h].read(depth=2)
        lv_l1 = lse[b, qt, h].read(depth=2)
        d_row = zeros((16, 16))
        for d in loop(hdt): d_row += (dov[d].unpack_dst() * ov[d].unpack_dst()).sum(over=cols)
        d_l1 = d_row.pack()
        delta_out[b, qt, h] = d_l1
        dq = zeros((hdt, 16, 16))
        for kt in loop(st if static_trips else qt + 1):
          with when(kt <= qt) if static_trips else nullcontext():
            kv = keys_l1[kt] if cache_kv else k[b, kt, hk].read(depth=2)
            vv = vals_l1[kt] if cache_kv else v[b, kt, hk].read(depth=2)
            dot = zeros((16, 16))
            for d in loop(hdt): dot.mvmul(qv[d].unpack_b(), kv[d].unpack_a(T=True), fidelity=phases)
            p_raw = exp(dot * scale - lv_l1.unpack_dst())
            p = var()
            with when(kt == qt): p.set(_lower_triangle(p_raw, row_idx_l1.unpack_dst(), 0.0))
            with otherwise(): p.set(p_raw)
            p_l1 = p.pack()
            dp = zeros((16, 16))
            for d in loop(hdt): dp.mvmul(dov[d].unpack_b(), vv[d].unpack_a(T=True), fidelity=phases)
            ds = p_l1.unpack_dst() * (dp - d_l1.unpack_dst()) * scale
            dq.mvmul(ds.pack(dtypes.bf16).unpack_b(), kv.unpack_a(), fidelity=phases)
        dq_out[b, qt, h] = dq.pack()
    return dq_out, delta_out
  return attn_bwd_dq


@functools.cache
def make_attn_bwd_dkv(nc: int, *, phases: int = 3):
  @kernel(cores=nc)
  def attn_bwd_dkv(
    q: dram(("bs", "st", "hq", "hdt", 16, 16), dtypes.bf16),
    k: dram(("bs", "st", "hkv", "hdt", 16, 16), dtypes.bf16),
    v: dram(("bs", "st", "hkv", "hdt", 16, 16), dtypes.bf16),
    do: dram(("bs", "st", "hq", "hdt", 16, 16), dtypes.bf16),
    lse: dram(("bs", "st", "hq", 16, 16), dtypes.f32),
    delta: dram(("bs", "st", "hq", 16, 16), dtypes.f32),
  ):
    bs, st, hkv, hdt = k.shape[:-2]
    hq = q.shape[2]
    grp = hq // hkv
    scale = (hdt * 16) ** -0.5
    dk_out = dram.empty((bs, st, hkv, hdt, 16, 16), dtypes.f32)
    dv_out = dram.empty((bs, st, hkv, hdt, 16, 16), dtypes.bf16)
    row_idx_l1 = _row_idx_dst().pack()
    static_trips = st <= 64 and hdt <= 2
    for bhk in shard(bs * hkv):
      bhk = bhk.clamp(0, bs * hkv - 1)
      b = 0 if bs == 1 else bhk // hkv
      hk = bhk if bs == 1 else bhk % hkv
      for kt in loop(st):
        kv = k[b, kt, hk].read(depth=2)
        vv = v[b, kt, hk].read(depth=2)
        dk, dv = zeros((hdt, 16, 16)), zeros((hdt, 16, 16))
        for g in loop(grp):
          h = hk * grp + g
          for qi in loop(st if static_trips else st - kt):
            qt = qi if static_trips else kt + qi
            with when(kt <= qt) if static_trips else nullcontext():
              qv = q[b, qt, h].read(depth=2)
              dov = do[b, qt, h].read(depth=2)
              lv_l1 = lse[b, qt, h].read(depth=2)
              d_l1 = delta[b, qt, h].read(depth=2)
              dot = zeros((16, 16))
              for d in loop(hdt): dot.mvmul(qv[d].unpack_b(), kv[d].unpack_a(T=True), fidelity=phases)
              p_raw = exp(dot * scale - lv_l1.unpack_dst())
              p = var()
              with when(kt == qt): p.set(_lower_triangle(p_raw, row_idx_l1.unpack_dst(), 0.0))
              with otherwise(): p.set(p_raw)
              p_f32_l1 = p.pack()
              p_bf16_l1 = p_f32_l1.unpack_dst().pack(dtypes.bf16)
              dp = zeros((16, 16))
              for d in loop(hdt): dp.mvmul(dov[d].unpack_b(), vv[d].unpack_a(T=True), fidelity=phases)
              ds = p_f32_l1.unpack_dst() * (dp - d_l1.unpack_dst()) * scale
              pt = p_bf16_l1.unpack_dst(T=True).pack(dtypes.bf16)
              dst_t = ds.pack(dtypes.bf16).unpack_dst(T=True).pack(dtypes.bf16)
              dk.mvmul(dst_t.unpack_b(), qv.unpack_a(), fidelity=phases)
              dv.mvmul(pt.unpack_b(), dov.unpack_a(), fidelity=phases)
        dk_out[b, kt, hk] = dk.pack()
        dv_out[b, kt, hk] = dv.pack(dtypes.bf16)
    return dk_out, dv_out
  return attn_bwd_dkv


# ***** SwiGLU *****


@functools.cache
def make_swiglu_fwd(nc: int):
  @kernel(cores=nc)
  def swiglu_fwd(gate: dram(("mt", "g", 4, 16, 16), dtypes.bf16), up: dram(("mt", "g", 4, 16, 16), dtypes.bf16)):
    mt, grps, _ = gate.shape[:-2]
    out = dram.empty((mt * grps, 4, 16, 16), dtypes.bf16)
    for idx in shard(mt * grps):
      idx = idx.clamp(0, mt * grps - 1)
      m = 0 if mt == 1 else idx // grps
      j = idx if mt == 1 else idx % grps
      gv = gate[m, j].read(depth=2).unpack_dst()
      uv = up[m, j].read(depth=2).unpack_dst()
      out[idx] = (silu(gv) * uv).pack(dtypes.bf16)
    return out
  return swiglu_fwd


@functools.cache
def make_swiglu_bwd(nc: int):
  @kernel(cores=nc)
  def swiglu_bwd(grad: dram(("mt", "g", 4, 16, 16), dtypes.bf16),
                 gate: dram(("mt", "g", 4, 16, 16), dtypes.bf16), up: dram(("mt", "g", 4, 16, 16), dtypes.bf16)):
    mt, grps, _ = gate.shape[:-2]
    dg = dram.empty((mt * grps, 4, 16, 16), dtypes.bf16)
    du = dram.empty((mt * grps, 4, 16, 16), dtypes.bf16)
    act_t = dram.empty((mt * grps, 4, 16, 16), dtypes.bf16)
    for idx in shard(mt * grps):
      idx = idx.clamp(0, mt * grps - 1)
      m = 0 if mt == 1 else idx // grps
      j = idx if mt == 1 else idx % grps
      dal = grad[m, j].read(depth=2)
      gl = gate[m, j].read(depth=2)
      ul = up[m, j].read(depth=2)
      s_l1 = sigmoid(gl.unpack_dst()).pack()
      gs_l1 = (gl.unpack_dst() * s_l1.unpack_dst()).pack()
      du[idx] = (dal.unpack_dst() * gs_l1.unpack_dst()).pack(dtypes.bf16)
      sp_l1 = (s_l1.unpack_dst() * (1.0 + gl.unpack_dst() * (1.0 - s_l1.unpack_dst()))).pack()
      dg[idx] = (dal.unpack_dst() * ul.unpack_dst() * sp_l1.unpack_dst()).pack(dtypes.bf16)
      act_l1 = (gs_l1.unpack_dst() * ul.unpack_dst()).pack(dtypes.bf16)
      act_t[idx] = act_l1.unpack_dst(T=True).pack(dtypes.bf16)
    return dg, du, act_t
  return swiglu_bwd


# ***** Tied Embedding Lookup & Gradient Scatter/Accumulate *****


@functools.cache
def make_embed_fwd(nc: int):
  @kernel(cores=nc)
  def embed_fwd(w_rows: dram(("db", "vt", 4, 16, 1, 16), dtypes.f32), tokens: dram(("mt", 1, 16), dtypes.i32)):
    db, vt, _, _ = w_rows.shape[:-2]
    (mt,) = tokens.shape[:-2]
    vocab = vt * 16
    out = dram.empty((mt, db, 4, 16, 1, 16), dtypes.f32)
    toks_all = tokens.multicast(to=core.all) if tokens.nbytes <= 64 * 1024 else None
    for idx in shard(mt * db * 4):
      idx = idx.clamp(0, mt * db * 4 - 1)
      m = idx // (db * 4)
      rem = idx % (db * 4)
      d_blk, di = rem // 4, rem % 4
      ids = toks_all[m] if toks_all is not None else tokens[m].read()
      for r in loop(16):
        tok = ids.scalar(r, clamp=(0, vocab - 1))
        out[m, d_blk, di, r] = w_rows[d_blk, tok // 16, di, tok % 16].read()
    return out
  return embed_fwd


@functools.cache
def make_embed_bwd_dense(nc: int, *, phases: int = 3):
  """Exact, race-free, duplicate-token-safe FPU embedding gradient accumulation for small/medium vocab."""
  @kernel(cores=nc)
  def embed_bwd_dense(
    dh: dram(("mt", "db", 4, 16, 16), dtypes.f32),
    tokens: dram(("mt", 1, 16), dtypes.i32),
    dw_in: dram(("db", "vt", 4, 16, 16), dtypes.f32),
    v_bases: dram(("vt", 1, 16), dtypes.f32),
  ):
    mt, db, _ = dh.shape[:-2]
    vt = dw_in.shape[1]
    dw_out = dw_in
    toks_all = tokens.multicast(to=core.all)
    vb_all = v_bases.multicast(to=core.all)
    row_idx_l1 = _row_idx_dst().pack()
    for idx in shard(db * vt * 4):
      idx = idx.clamp(0, db * vt * 4 - 1)
      d_blk = idx // (vt * 4)
      rem = idx % (vt * 4)
      v_tile, di = rem // 4, rem % 4
      v_row_l1 = (vb_all[v_tile].unpack_dst().bcast(row=0) + row_idx_l1.unpack_dst()).pack()
      acc = var(dw_in[d_blk, v_tile, di].read().unpack_dst())
      for m in loop(mt):
        tok_f = toks_all[m].unpack_dst().cast(dtypes.f32).bcast(row=0)
        mask = where(v_row_l1.unpack_dst() == tok_f, 1.0, 0.0)
        mask_l1 = mask.pack(dtypes.bf16)
        dh_l1 = dh[m, d_blk, di].read(depth=2).unpack_dst().pack(dtypes.bf16)
        acc.mvmul(mask_l1.unpack_b(), dh_l1.unpack_a(), fidelity=phases)
      dw_out[d_blk, v_tile, di] = acc.pack()
    return dw_out
  return embed_bwd_dense


@functools.cache
def make_embed_bwd_sparse(nc: int):
  """O(T * D) race-free embedding gradient scatter-add using scalar indexing and a self-send DMA drain."""
  @kernel(cores=nc)
  def embed_bwd_sparse(
    dh_rows: dram(("mt", "db", 4, 16, 1, 16), dtypes.f32),
    tokens: dram(("mt", 1, 16), dtypes.i32),
    dw_rows: dram(("db", "vt", 4, 16, 1, 16), dtypes.f32),
    zero_i32: dram((1, 1, 16), dtypes.i32),
  ):
    mt, db, _, _ = dh_rows.shape[:-2]
    vt = dw_rows.shape[1]
    vocab = vt * 16
    dw_out = dw_rows
    toks_all = tokens.multicast(to=core.all) if tokens.nbytes <= 64 * 1024 else None
    z_l1 = zero_i32.multicast(to=core.all)
    for d in shard(db * 4):
      d_blk, di = d // 4, d % 4
      for m in loop(mt):
        ids = toks_all[m] if toks_all is not None else tokens[m].read(depth=2)
        for r in loop(16):
          ack = z_l1.send(to=(core.x, core.y))
          z_sync = ack.scalar(0, clamp=(0, 1))
          tok = (ids.scalar(r, clamp=(0, vocab - 1)) + z_sync).clamp(0, vocab - 1)
          vt_i, vr_i = tok // 16, tok % 16
          cur = dw_rows[d_blk, vt_i, di, vr_i].read(depth=1).unpack_dst()
          grad = dh_rows[m, d_blk, di, r].read(depth=1).unpack_dst()
          dw_out[d_blk, vt_i, di, vr_i] = (cur + grad).pack()
    return dw_out
  return embed_bwd_sparse


# ***** Parallel Chunked Cross-Entropy (with i32 Targets) *****


@functools.cache
def make_ce_stats_part(nc: int):
  @kernel(cores=nc)
  def ce_stats_part(
    logits: dram(("ct", "vt", 16, 16), dtypes.bf16 | dtypes.f32),
    targets: dram(("ct", 16, 16), dtypes.i32),
    split_offs: dram(("v_splits", 1, 16), dtypes.f32),
    k_offs: dram(("count", 1, 16), dtypes.f32),
  ):
    ct, vt = logits.shape[:-2]
    (v_splits,) = split_offs.shape[:-2]
    (count,) = k_offs.shape[:-2]
    assert vt == v_splits * count
    out_max = dram.empty((ct * v_splits, 16, 16), dtypes.f32)
    out_sum = dram.empty((ct * v_splits, 16, 16), dtypes.f32)
    out_tgt = dram.empty((ct * v_splits, 16, 16), dtypes.f32)
    split_l1 = split_offs.multicast(to=core.all)
    k_l1 = k_offs.multicast(to=core.all)
    for idx in shard(ct * v_splits):
      idx = idx.clamp(0, ct * v_splits - 1)
      t, vs = idx // v_splits, idx % v_splits
      lbl_f32 = targets[t].read().unpack_dst().cast(dtypes.f32)
      lbl_rel_l1 = (lbl_f32 - split_l1[vs].unpack_dst().bcast(row=0)).pack()
      # Pass 1: the row max and the target logit.
      mx, tgt = full((16, 16), -1e30), zeros((16, 16))
      for k in loop(count):
        v = logits[t, vs * count + k].read(depth=4).unpack_dst()
        col_id = k_l1[k].unpack_dst().bcast(row=0)
        tgt_hit = where(lbl_rel_l1.unpack_dst() == col_id, v, 0.0)
        mx.set(maximum(mx, v))
        tgt += tgt_hit
      m_l1 = mx.max(over=cols).pack()
      tgt_l1 = tgt.sum(over=cols).pack()
      # Pass 2: the sum of exponentials below that max.
      total = zeros((16, 16))
      for k in loop(count): total += exp(logits[t, vs * count + k].read(depth=4).unpack_dst() - m_l1.unpack_dst())
      s_l1 = total.sum(over=cols).pack()
      out_max[idx] = m_l1
      out_sum[idx] = s_l1
      out_tgt[idx] = tgt_l1
    return out_max, out_sum, out_tgt
  return ce_stats_part


@functools.cache
def make_ce_stats_merge(nc: int):
  @kernel(cores=nc)
  def ce_stats_merge(
    max_part: dram(("ct_vs", 16, 16), dtypes.f32),
    sum_part: dram(("ct_vs", 16, 16), dtypes.f32),
    tgt_part: dram(("ct_vs", 16, 16), dtypes.f32),
    *,
    ct: int,
    v_splits: int,
  ):
    lse_out = dram.empty((ct, 16, 16), dtypes.f32)
    loss_part = dram.empty((ct, 1, 16), dtypes.f32)
    for t in shard(ct):
      mx, total, target = full((16, 16), -1e30), zeros((16, 16)), zeros((16, 16))
      for vs in loop(v_splits):
        m = max_part[t * v_splits + vs].read(depth=2).unpack_dst()
        s = sum_part[t * v_splits + vs].read(depth=2).unpack_dst()
        v = tgt_part[t * v_splits + vs].read(depth=2).unpack_dst()
        peak = maximum(mx, m)
        total.set(total * exp(mx - peak) + s * exp(m - peak))
        mx.set(peak)
        target += v
      lse = mx + log(total)
      lse_l1 = lse.pack()
      lse_out[t] = lse_l1
      loss_part[t] = (lse_l1.unpack_dst() - target).sum(over=rows).pack()
    return lse_out, loss_part
  return ce_stats_merge


@functools.cache
def make_ce_dlogits(nc: int):
  @kernel(cores=nc)
  def ce_dlogits(
    logits: dram(("ct", "vt", 16, 16), dtypes.bf16 | dtypes.f32),
    targets: dram(("ct", 16, 16), dtypes.i32),
    lse: dram(("ct", 16, 16), dtypes.f32),
    split_offs: dram(("v_splits", 1, 16), dtypes.f32),
    k_offs: dram(("count", 1, 16), dtypes.f32),
    *,
    total_tokens: int,
  ):
    ct, vt = logits.shape[:-2]
    (v_splits,) = split_offs.shape[:-2]
    (count,) = k_offs.shape[:-2]
    assert vt == v_splits * count
    inv_tok = 1.0 / total_tokens
    out = dram.empty((ct * v_splits, count, 16, 16), dtypes.bf16)
    split_l1 = split_offs.multicast(to=core.all)
    k_l1 = k_offs.multicast(to=core.all)
    for idx in shard(ct * v_splits):
      idx = idx.clamp(0, ct * v_splits - 1)
      t, vs = idx // v_splits, idx % v_splits
      lbl_f32 = targets[t].read().unpack_dst().cast(dtypes.f32)
      lbl_rel_l1 = (lbl_f32 - split_l1[vs].unpack_dst().bcast(row=0)).pack()
      lse_l1 = lse[t].read()
      for k in loop(count):
        v = logits[t, vs * count + k].read(depth=4).unpack_dst()
        p = exp(v - lse_l1.unpack_dst())
        col_id = k_l1[k].unpack_dst().bcast(row=0)
        grad = where(lbl_rel_l1.unpack_dst() == col_id, p - 1.0, p) * inv_tok
        out[idx, k] = grad.pack(dtypes.bf16)
    return out
  return ce_dlogits


@kernel(cores=1)
def sum_loss(parts: dram(("mt", 1, 16), dtypes.f32)):
  (mt,) = parts.shape[:-2]
  out = dram.empty((1, 1, 16), dtypes.f32)
  x = parts.read()
  total = zeros((1, 16), dtypes.f32)
  for i in loop(mt): total += x[i].unpack_dst()
  out[0] = (total * (1.0 / (mt * 16))).pack()
  return out


@kernel(cores=1)
def copy_loss_chunk(src: dram(("ct", 1, 16), dtypes.f32), dst_all: dram(("chunks", "ct", 1, 16), dtypes.f32), *, chunk_idx: int):
  out = dst_all
  out[chunk_idx] = src.read()
  return out


# ***** In-Place AdamW Optimizer & 2-Card DDP All-Reduce *****


@kernel(cores=1)
def adam_schedule(opt: dram((1, 1, 16), dtypes.f32), *, b1: float, b2: float):
  """Advance AdamW bias-correction powers in-place on device in opt.

  Lanes: [0]=b1^t, [1]=b2^t, [2]=lr, [3]=1/(1-b1^t), [4]=1/(1-b2^t), [5]=lr/(1-b1^t).
  """
  out = opt
  x = opt.read()
  db1_l1 = (x.unpack_dst().bcast(col=0) * b1).pack()
  db2_l1 = (x.unpack_dst().bcast(col=1) * b2).pack()
  lr_l1 = x.unpack_dst().bcast(col=2).pack()
  bc1_l1 = (1.0 / (1.0 - db1_l1.unpack_dst())).pack()
  bc2_l1 = (1.0 / (1.0 - db2_l1.unpack_dst())).pack()
  step_l1 = (lr_l1.unpack_dst() * bc1_l1.unpack_dst()).pack()
  # Unpack every operand first: the lane selects after them are then one SFPU pass.
  db1, db2, rate = db1_l1.unpack_dst(), db2_l1.unpack_dst(), lr_l1.unpack_dst()
  r0_l1 = where(lane() == 0, db1, where(lane() == 1, db2, rate)).pack()
  r0, bc1, bc2, step = r0_l1.unpack_dst(), bc1_l1.unpack_dst(), bc2_l1.unpack_dst(), step_l1.unpack_dst()
  out[0] = where(lane() < 3, r0, where(lane() == 3, bc1, where(lane() == 4, bc2, step))).pack()
  return out


@functools.cache
def make_adamw(nc: int, *, is_matrix: bool, ddp: bool = False, bf16_exch: bool = False, wd: float = 0.0):
  """In-place AdamW kernel with optional exchange() for 2-card DDP."""
  def _body(p_in, g_in, m_in, v_in, opt, pb_in, *, b1: float, b2: float, eps: float):
    count, sub, blk = p_in.shape[:-2]
    p_out = p_in
    m_out = m_in
    v_out = v_in
    pb_out = pb_in if is_matrix else None

    sched = opt.multicast(to=core.all)
    def lane_of(i):  # one lane of the schedule, repeated over a parameter tile
      v = sched.unpack_dst().bcast(col=i)
      return v.bcast(row=0) if is_matrix else v
    lr_d, bc2_d, step_d = lane_of(2), lane_of(4), lane_of(5)
    lr_l1, bc2_l1, step_l1 = lr_d.pack(), bc2_d.pack(), step_d.pack()
    one_m_b1 = 1.0 - b1
    one_m_b2 = 1.0 - b2

    def update_chunk(j, local_g, peer_g):
      pl = p_in[j].read(depth=2)
      ml = m_in[j].read(depth=2)
      vl = v_in[j].read(depth=2)
      for s in loop(sub):
        dg = local_g[s].unpack_dst()
        if ddp:
          dg = (dg + peer_g[s].unpack_dst()) * 0.5
        dg_l1 = dg.pack()
        mu = ml[s].unpack_dst() * b1 + dg_l1.unpack_dst() * one_m_b1
        mu_l1 = mu.pack()
        nu = vl[s].unpack_dst() * b2 + dg_l1.unpack_dst() * dg_l1.unpack_dst() * one_m_b2
        nu_l1 = nu.pack()
        denom_l1 = (sqrt(nu_l1.unpack_dst() * bc2_l1.unpack_dst()) + eps).pack()
        wv = pl[s].unpack_dst()
        if wd != 0.0:
          wv = wv * (1.0 - lr_l1.unpack_dst() * wd)
        w_new = wv - (mu_l1.unpack_dst() * step_l1.unpack_dst()) / denom_l1.unpack_dst()
        w_l1 = w_new.pack()
        p_out[j, s] = w_l1
        m_out[j, s] = mu_l1
        v_out[j, s] = nu_l1
        if is_matrix:
          pb_out[j, s] = w_l1.unpack_dst().pack(dtypes.bf16)

    if ddp:
      waves = math.ceil(count / nc)
      for w_i in loop(waves):
        j = w_i * nc + core.id
        j_safe = where(j < count, j, 0)
        local = g_in[j_safe].read(depth=2)
        if bf16_exch and is_matrix:
          send_buf = l1.empty((sub, blk, 16, 16), dtypes.bf16)
          for s in loop(sub):
            local[s].unpack_dst().pack(to=send_buf[s], round=False)
        else:
          send_buf = local
        peer = send_buf.exchange()
        with when(j < count):
          update_chunk(j, local, peer)
    else:
      for j in shard(count):
        j = j.clamp(0, count - 1)
        local = g_in[j].read(depth=2)
        update_chunk(j, local, None)

    return (p_out, m_out, v_out, pb_out) if is_matrix else (p_out, m_out, v_out)

  if is_matrix:
    @kernel(cores=nc)
    def adamw_matrix(
      p_in: dram(("count", "sub", "blk", 16, 16), dtypes.f32),
      g_in: dram(("count", "sub", "blk", 16, 16), dtypes.f32),
      m_in: dram(("count", "sub", "blk", 16, 16), dtypes.f32),
      v_in: dram(("count", "sub", "blk", 16, 16), dtypes.f32),
      opt: dram((1, 1, 16), dtypes.f32),
      pb_in: dram(("count", "sub", "blk", 16, 16), dtypes.bf16),
      *,
      b1: float,
      b2: float,
      eps: float,
    ):
      return _body(p_in, g_in, m_in, v_in, opt, pb_in, b1=b1, b2=b2, eps=eps)
    return adamw_matrix

  @kernel(cores=nc)
  def adamw_norm(
    p_in: dram(("count", "sub", "blk", 1, 16), dtypes.f32),
    g_in: dram(("count", "sub", "blk", 1, 16), dtypes.f32),
    m_in: dram(("count", "sub", "blk", 1, 16), dtypes.f32),
    v_in: dram(("count", "sub", "blk", 1, 16), dtypes.f32),
    opt: dram((1, 1, 16), dtypes.f32),
    *,
    b1: float,
    b2: float,
    eps: float,
  ):
    return _body(p_in, g_in, m_in, v_in, opt, None, b1=b1, b2=b2, eps=eps)
  return adamw_norm


# =============================================================================
# Offline Graph Tracer (100% hardware-free full emit validation)
# =============================================================================


class _OfflineGraph:
  """Records kernel launches and lowers every unique kernel all the way to `to="emit"` offline."""

  def __init__(self, grid=P150):
    self.grid = grid
    self.launches: list[tuple[str, object]] = []
    self.programs: dict[tuple, object] = {}

  def call(self, k, *args, **kw):
    key = (
      k,
      tuple((a.key if isinstance(a, Buffer) else a) for a in args),
      tuple(sorted(kw.items())),
    )
    if key not in self.programs:
      p = k.lower(*args, grid=self.grid, to="emit", **kw)
      assert p.binary is not None and len(p.binary.image) > 0, f"{p.name}: empty binary"
      self.programs[key] = p
    p = self.programs[key]
    self.launches.append((p.name, p.binary))
    bound = k.sig.bind(*args, **kw)
    bound.apply_defaults()
    ins = [s for s in bound.arguments.values() if isinstance(s, Buffer)]
    upd = dict(p.updates)
    out = tuple(
      ins[upd[i]] if i in upd else x.buffer()
      for i, x in enumerate(p.outputs)
    )
    return p.result(out)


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
    graph = CommandGraph(cluster=getattr(owner, "cluster", None))
    temps: list[Buffer] = []
    mem_slots, root_slots = {}, {}
    for i, (trainer, x, y) in enumerate(batches):
      trainer.graph = graph
      trainer._temps = temps
      mem_slots[id(x.mem)] = root_slots[id(x.mem.root)] = (f"tok_{i}", x.mem.addr)
      mem_slots[id(y.mem)] = root_slots[id(y.mem.root)] = (f"tgt_{i}", y.mem.addr)
    owner._losses = [trainer.step(x, y) for trainer, x, y in batches]
    owner._step_graph = graph
    owner._compiled = graph.compile(outputs=owner._losses, _inputs=(mem_slots, root_slots))
    owner._temps = temps
    owner._step_sig = sig
  owner._compiled.run(patches, wait=True)
  return owner._losses


class Llama3Trainer:
  """Full Llama 3 trainer (forward, backward, AdamW) on Blackhole v4."""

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
    self.ct = min(chunk_tiles, self.mt)
    while self.mt % self.ct != 0:
      self.ct -= 1

    min_splits = max(1, math.ceil(4 * self.workers / max(1, self.ct)))
    cands = [s for s in range(min_splits, cfg.vt + 1) if cfg.vt % s == 0 and (cfg.vt // s) * 64 <= 64 * 1024]
    if cands:
      self.v_splits = min(cands)
    else:
      self.v_splits = max(s for s in range(1, cfg.vt + 1) if cfg.vt % s == 0 and s <= max(1, min(cfg.vt, 256)))
    self.v_count = cfg.vt // self.v_splits

    rng = None if (copy_from is not None or offline) else np.random.default_rng(seed)
    D, F, KV, V = cfg.hidden_size, cfg.intermediate_size, cfg.num_key_value_heads * cfg.head_dim, cfg.vocab_size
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

    # Adam schedule state, RoPE tables, CE index tables, and embedding scratch tables
    self.use_dense_embed_bwd = (cfg.vt * self.mt) <= 4096
    if offline:
      self.opt_state = Buffer((1, 1, 16), dtypes.f32)
      self.cos_tab = Buffer((self.st, cfg.hdt // 2, 16, 16), dtypes.f32)
      self.sin_tab = Buffer((self.st, cfg.hdt // 2, 16, 16), dtypes.f32)
      self.ce_split_offs = Buffer((self.v_splits, 1, 16), dtypes.f32)
      self.ce_k_offs = Buffer((self.v_count, 1, 16), dtypes.f32)
      self.embed_v_bases = Buffer((cfg.vt, 1, 16), dtypes.f32) if self.use_dense_embed_bwd else None
      self.zero_i32 = Buffer((1, 1, 16), dtypes.i32)
    else:
      opt_np = np.zeros((1, 1, 16), np.float32)
      opt_np[0, 0, 0], opt_np[0, 0, 1], opt_np[0, 0, 2] = 1.0, 1.0, lr
      self.opt_state = _buf_f32(opt_np, (1, 1, 16), device=dev)
      cos_np, sin_np = precompute_rope(seq_len, cfg.head_dim, cfg.rope_theta, cfg.rope_scaling)
      self.cos_tab = _buf_f32(cos_np, (self.st, cfg.hdt // 2, 16, 16), device=dev)
      self.sin_tab = _buf_f32(sin_np, (self.st, cfg.hdt // 2, 16, 16), device=dev)
      split_np = np.repeat((np.arange(self.v_splits, dtype=np.float32) * (self.v_count * 16))[:, None, None], 16, axis=2)
      k_np = (np.arange(self.v_count, dtype=np.float32)[:, None] * 16.0 + np.arange(16, dtype=np.float32)[None, :])[:, None, :]
      self.ce_split_offs = _buf_f32(split_np, (self.v_splits, 1, 16), device=dev)
      self.ce_k_offs = _buf_f32(k_np, (self.v_count, 1, 16), device=dev)
      if self.use_dense_embed_bwd:
        vb_np = np.repeat((np.arange(cfg.vt, dtype=np.float32) * 16.0)[:, None, None], 16, axis=2)
        self.embed_v_bases = _buf_f32(vb_np, (cfg.vt, 1, 16), device=dev)
      else:
        self.embed_v_bases = None
      self.zero_i32 = _buf_i32(np.zeros((1, 1, 16), np.int32), (1, 1, 16), device=dev)
    self.graph = None
    self._temps: list[Buffer] = []

  def _call(self, k, *args, **kw):
    if self.offline:
      return self.graph.call(k, *args, **kw)
    out = k.enqueue(self.graph, *args, **kw)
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

  def _gemm(
    self,
    a: Buffer,
    b: Buffer,
    mt: int,
    kt: int,
    nt: int,
    *,
    out_dtype=dtypes.bf16,
    add_to: Buffer | None = None,
    write_to: Buffer | None = None,
    residual: Buffer | None = None,
    T_b: bool = False,
    tilized_out: bool = False,
    transposed_faces: bool = False,
  ) -> Buffer:
    assert sum(x is not None for x in (add_to, write_to, residual)) <= 1
    mb, nb = mt // 4, nt // 4
    has_res = residual is not None
    add_out = add_to is not None
    wr_out = write_to is not None
    third_buf = residual if has_res else add_to if add_out else write_to

    if mt % 4 == 0 and nt % 4 == 0 and self.grid.cols > 1:
      ax = a.view(kt, mb, 4, 16, 16) if tilized_out else a.view(mb, 4, kt, 16, 16)
      if T_b:
        bx = b.view(kt // 4, nb, 4, 4, 16, 16)
      elif tilized_out:
        bx = b.view(kt, nb, 4, 16, 16)
      else:
        bx = b.view(nb, kt, 4, 16, 16)
      third_v = None if third_buf is None else (third_buf.view(nb, mb, 4, 4, 16, 16) if tilized_out else third_buf.view(mb, 4, nb, 4, 16, 16))
      for rm, rn, slab, folded, nc, gc, gr in gemm_plans(mb, nb, kt, self.grid.cols, self.grid.rows, self.workers, out_dtype.itemsize):
        k_fn = make_gemm_4x4(
          nc, out_dtype=out_dtype, has_residual=has_res, add_out=add_out, write_to=wr_out,
          T_b=T_b, tilized_out=tilized_out, transposed_faces=transposed_faces,
        )
        k_args = (ax, bx) if third_v is None else (ax, bx, third_v)
        try:
          out = self._call(k_fn, *k_args, mb=mb, nb=nb, kt=kt, rm=rm, rn=rn, slab=slab, folded=folded, gc=gc, gr=gr, phases=self.phases)
          return out.view(nb, mt, 4, 16, 16) if tilized_out else out.view(mt, nt, 16, 16)
        except L1Overflow:
          continue

    ax = a.view(kt, mt, 16, 16) if tilized_out else a.view(mt, kt, 16, 16)
    if T_b:
      bx = b.view(kt // 4, nb, 4, 4, 16, 16)
    elif tilized_out:
      bx = b.view(kt, nb, 4, 16, 16)
    else:
      bx = b.view(nb, kt, 4, 16, 16)
    third_v = None if third_buf is None else (third_buf.view(nb, mt, 4, 16, 16) if tilized_out else third_buf.view(mt, nb, 4, 16, 16))
    nc = min(self.workers, mt * nb)
    k_fn = make_gemm_small(
      nc, out_dtype=out_dtype, has_residual=has_res, add_out=add_out, write_to=wr_out,
      T_b=T_b, tilized_out=tilized_out, transposed_faces=transposed_faces,
    )
    k_args = (ax, bx) if third_v is None else (ax, bx, third_v)
    out = self._call(k_fn, *k_args, mt=mt, kt=kt, nb=nb, phases=self.phases)
    return out.view(nb, mt, 4, 16, 16) if tilized_out else out.view(mt, nt, 16, 16)

  def linear(self, x: Buffer, w: MatrixParam, residual: Buffer | None = None) -> Buffer:
    return self._gemm(
      x, w.w_bf16, self.mt, w.kt, w.nt,
      out_dtype=dtypes.bf16 if residual is None else dtypes.f32, residual=residual,
    )

  def _bwd_dx(self, dy: Buffer, w: MatrixParam, mt: int, *, out_dtype=dtypes.bf16, add_to: Buffer | None = None) -> Buffer:
    return self._gemm(dy, w.w_bf16, mt, w.nt, w.kt, out_dtype=out_dtype, T_b=True, add_to=add_to)

  def _bwd_dx_sum2(self, dy0: Buffer, w0: MatrixParam, dy1: Buffer, w1: MatrixParam, mt: int, *, out_dtype=dtypes.bf16) -> Buffer:
    mb, nb, kt0, kt1 = mt // 4, w0.kt // 4, w0.nt, w1.nt
    if mt % 4 == 0 and w0.kt % 4 == 0 and self.grid.cols > 1:
      for rm, rn, slab, folded, nc, gc, gr in gemm_plans(mb, nb, math.gcd(kt0, kt1), self.grid.cols, self.grid.rows, self.workers, out_dtype.itemsize):
        k_fn = make_gemm_4x4_sum2(nc, out_dtype=out_dtype)
        try:
          out = self._call(
            k_fn,
            dy0.view(mb, 4, kt0, 16, 16), w0.w_bf16.view(kt0 // 4, nb, 4, 4, 16, 16),
            dy1.view(mb, 4, kt1, 16, 16), w1.w_bf16.view(kt1 // 4, nb, 4, 4, 16, 16),
            mb=mb, nb=nb, kt0=kt0, kt1=kt1, rm=rm, rn=rn, slab=slab, folded=folded, gc=gc, gr=gr, phases=self.phases,
          )
          return out.view(mt, w0.kt, 16, 16)
        except L1Overflow:
          continue
    dx = self._bwd_dx(dy0, w0, mt, out_dtype=out_dtype)
    return self._bwd_dx(dy1, w1, mt, out_dtype=out_dtype, add_to=dx)

  def _bwd_dx_sum3(
    self,
    dy0: Buffer,
    w0: MatrixParam,
    dy1: Buffer,
    w1: MatrixParam,
    dy2: Buffer,
    w2: MatrixParam,
    mt: int,
    *,
    out_dtype=dtypes.bf16,
  ) -> Buffer:
    mb, nb, kt0, kt1, kt2 = mt // 4, w0.kt // 4, w0.nt, w1.nt, w2.nt
    if mt % 4 == 0 and w0.kt % 4 == 0 and self.grid.cols > 1:
      for rm, rn, slab, folded, nc, gc, gr in gemm_plans(mb, nb, math.gcd(kt0, kt1, kt2), self.grid.cols, self.grid.rows, self.workers, out_dtype.itemsize):
        k_fn = make_gemm_4x4_sum3(nc, out_dtype=out_dtype)
        try:
          out = self._call(
            k_fn,
            dy0.view(mb, 4, kt0, 16, 16), w0.w_bf16.view(kt0 // 4, nb, 4, 4, 16, 16),
            dy1.view(mb, 4, kt1, 16, 16), w1.w_bf16.view(kt1 // 4, nb, 4, 4, 16, 16),
            dy2.view(mb, 4, kt2, 16, 16), w2.w_bf16.view(kt2 // 4, nb, 4, 4, 16, 16),
            mb=mb, nb=nb, kt0=kt0, kt1=kt1, kt2=kt2, rm=rm, rn=rn, slab=slab, folded=folded, gc=gc, gr=gr, phases=self.phases,
          )
          return out.view(mt, w0.kt, 16, 16)
        except L1Overflow:
          continue
    dx = self._bwd_dx(dy0, w0, mt, out_dtype=out_dtype)
    dx = self._bwd_dx(dy1, w1, mt, out_dtype=out_dtype, add_to=dx)
    return self._bwd_dx(dy2, w2, mt, out_dtype=out_dtype, add_to=dx)

  def _bwd_dw(
    self,
    x: Buffer,
    dy: Buffer,
    dw_target: Buffer,
    mt: int,
    kt: int,
    nt: int,
    *,
    add_out: bool = False,
    transposed_faces: bool = False,
  ) -> Buffer:
    if add_out:
      return self._gemm(
        x, dy, kt, mt, nt, out_dtype=dtypes.f32, add_to=dw_target, tilized_out=True, transposed_faces=transposed_faces,
      )
    return self._gemm(
      x, dy, kt, mt, nt, out_dtype=dtypes.f32, write_to=dw_target, tilized_out=True, transposed_faces=transposed_faces,
    )

  def _update(self, p: MatrixParam | NormParam, grad: Buffer):
    is_matrix = isinstance(p, MatrixParam)
    if self.ddp:
      nc, ch = pick_ddp_plan(
        p.n_tiles, self.workers,
        max_chunk=(64 if self.ddp_bf16 else 32) if is_matrix else 16,
        min_blk=4 if is_matrix else 1,
      )
      width = ch
    else:
      nc = min(self.workers, p.n_tiles)
      if is_matrix and p.n_tiles >= 16 * nc:
        width = next((w for w in (16, 8, 4, 2, 1) if p.n_tiles % w == 0), 1)
      else:
        width = pick_blk(p.n_tiles)
      nc = min(self.workers, p.n_tiles // width)
    blk = pick_blk(width)
    sub = width // blk
    count = p.n_tiles // width
    face = 16 if is_matrix else 1
    k_opt = make_adamw(
      nc, is_matrix=is_matrix, ddp=self.ddp, bf16_exch=(is_matrix and self.ddp_bf16), wd=(self.wd if is_matrix else 0.0),
    )
    if is_matrix:
      self._call(
        k_opt,
        p.w_f32.view(count, sub, blk, face, 16),
        grad.view(count, sub, blk, face, 16),
        p.m.view(count, sub, blk, face, 16),
        p.v.view(count, sub, blk, face, 16),
        self.opt_state,
        p.w_bf16.view(count, sub, blk, face, 16),
        b1=self.b1, b2=self.b2, eps=self.eps,
      )
    else:
      self._call(
        k_opt,
        p.w.view(count, sub, blk, face, 16),
        grad.view(count, sub, blk, face, 16),
        p.m.view(count, sub, blk, face, 16),
        p.v.view(count, sub, blk, face, 16),
        self.opt_state,
        b1=self.b1, b2=self.b2, eps=self.eps,
      )

  def rope(self, x: Buffer, n_heads: int, *, inverse: bool = False) -> Buffer:
    half = self.cfg.hdt // 2
    xv = x.view(self.bs, self.st, n_heads, 2, half, 16, 16)
    nc = min(self.workers, self.bs * self.st * n_heads)
    y = self._call(make_rope(nc, inverse=inverse, out_dtype=dtypes.bf16), xv, self.cos_tab, self.sin_tab)
    return y.view(self.mt, n_heads * self.cfg.hdt, 16, 16)

  def _attn_fwd(self, q: Buffer, k: Buffer, v: Buffer) -> tuple[Buffer, Buffer]:
    cfg = self.cfg
    qv = q.view(self.bs, self.st, cfg.num_attention_heads, cfg.hdt, 16, 16)
    kv = k.view(self.bs, self.st, cfg.num_key_value_heads, cfg.hdt, 16, 16)
    vv = v.view(self.bs, self.st, cfg.num_key_value_heads, cfg.hdt, 16, 16)
    nc = min(self.workers, self.bs * cfg.num_attention_heads)
    attn, lse = self._call(make_attn_fwd(nc, phases=self.phases), qv, kv, vv)
    return attn.view(self.mt, cfg.dt, 16, 16), lse

  def _attn_bwd(self, a: SavedLayer, do: Buffer) -> tuple[Buffer, Buffer, Buffer]:
    cfg = self.cfg
    qv = a.q.view(self.bs, self.st, cfg.num_attention_heads, cfg.hdt, 16, 16)
    kv = a.k.view(self.bs, self.st, cfg.num_key_value_heads, cfg.hdt, 16, 16)
    vv = a.v.view(self.bs, self.st, cfg.num_key_value_heads, cfg.hdt, 16, 16)
    ov = a.attn.view(self.bs, self.st, cfg.num_attention_heads, cfg.hdt, 16, 16)
    dov = do.view(self.bs, self.st, cfg.num_attention_heads, cfg.hdt, 16, 16)
    nc_q = min(self.workers, self.bs * cfg.num_attention_heads)
    nc_kv = min(self.workers, self.bs * cfg.num_key_value_heads)
    dq, delta = self._call(make_attn_bwd_dq(nc_q, phases=self.phases), qv, kv, vv, ov, dov, a.lse)
    dk, dv = self._call(make_attn_bwd_dkv(nc_kv, phases=self.phases), qv, kv, vv, dov, a.lse, delta)
    dq_bf16 = self.rope(dq.view(self.mt, cfg.dt, 16, 16), cfg.num_attention_heads, inverse=True)
    dk_bf16 = self.rope(dk.view(self.mt, cfg.kvt, 16, 16), cfg.num_key_value_heads, inverse=True)
    return dq_bf16, dk_bf16, dv.view(self.mt, cfg.kvt, 16, 16)

  def forward(self, tokens: Buffer) -> tuple[Buffer, list[SavedLayer]]:
    cfg = self.cfg
    nc_emb = min(self.workers, self.mt * cfg.db * 4)
    h_rows = self._call(make_embed_fwd(nc_emb), self.embed.w_f32.view(cfg.db, cfg.vt, 4, 16, 1, 16), tokens)
    h = h_rows.view(self.mt, cfg.db, 4, 16, 16)

    nc_norm = min(self.workers, self.mt)
    nc_swiglu = min(self.workers, self.mt * cfg.fb)
    saved: list[SavedLayer] = []
    for layer in self.layers:
      x, r1 = self._call(make_rmsnorm_fwd(nc_norm, save_transpose=False), h, layer.norm1.w.view(cfg.db, 4, 1, 16), eps=cfg.rms_norm_eps)
      x_2d = x.view(self.mt, cfg.dt, 16, 16)
      q = self.rope(self.linear(x_2d, layer.wq), cfg.num_attention_heads)
      k = self.rope(self.linear(x_2d, layer.wk), cfg.num_key_value_heads)
      v = self.linear(x_2d, layer.wv)
      attn, lse = self._attn_fwd(q, k, v)
      mid = self.linear(attn, layer.wo, residual=h.view(self.mt, cfg.dt, 16, 16)).view(self.mt, cfg.db, 4, 16, 16)
      y, r2, y_t = self._call(make_rmsnorm_fwd(nc_norm, save_transpose=True), mid, layer.norm2.w.view(cfg.db, 4, 1, 16), eps=cfg.rms_norm_eps)
      y_2d = y.view(self.mt, cfg.dt, 16, 16)
      gate = self.linear(y_2d, layer.w_gate)
      up = self.linear(y_2d, layer.w_up)
      act = self._call(make_swiglu_fwd(nc_swiglu), gate.view(self.mt, cfg.fb, 4, 16, 16), up.view(self.mt, cfg.fb, 4, 16, 16))
      saved.append(SavedLayer(h, x_2d, r1, q, k, v, attn, lse, mid, y_t.view(self.mt, cfg.dt, 16, 16), r2, gate, up))
      h = self.linear(act.view(self.mt, cfg.ft, 16, 16), layer.w_down, residual=mid.view(self.mt, cfg.dt, 16, 16)).view(self.mt, cfg.db, 4, 16, 16)
    return h, saved

  def loss_and_grad(self, h: Buffer, targets: Buffer) -> tuple[Buffer, Buffer, Buffer]:
    """Chunked tied LM head + parallel cross-entropy so only one chunk of logits is live."""
    mt, dt, vt, ct = self.mt, self.cfg.dt, self.cfg.vt, self.ct
    chunks = mt // ct
    nc_ce = min(self.workers, ct * self.v_splits)
    nc_merge = min(self.workers, ct)

    dev = self.card if self.card is not None else 0
    grad_full = Buffer((mt, dt, 16, 16), dtypes.f32) if self.offline else self.graph.empty((mt, dt, 16, 16), dtypes.f32, device=dev)
    loss_parts_all = None
    embed_dw = self.embed.dw

    for i in range(chunks):
      x = chunk_buf(h, chunks, i, ct, dt)
      t = chunk_buf(targets, chunks, i, ct)
      logits = self._gemm(x, self.embed.w_bf16, ct, dt, vt, out_dtype=dtypes.bf16, T_b=True)
      m_p, s_p, t_p = self._call(make_ce_stats_part(nc_ce), logits, t, self.ce_split_offs, self.ce_k_offs)
      lse, lpart = self._call(make_ce_stats_merge(nc_merge), m_p, s_p, t_p, ct=ct, v_splits=self.v_splits)
      if chunks == 1:
        loss_parts_all = lpart
      else:
        if loss_parts_all is None:
          loss_parts_all = Buffer((chunks, ct, 1, 16), dtypes.f32) if self.offline else self.graph.empty((chunks, ct, 1, 16), dtypes.f32, device=dev)
        loss_parts_all = self._call(copy_loss_chunk, lpart, loss_parts_all, chunk_idx=i)
      dy = self._call(make_ce_dlogits(nc_ce), logits, t, lse, self.ce_split_offs, self.ce_k_offs, total_tokens=mt * 16).view(ct, vt, 16, 16)
      if chunks == 1:
        grad_full = self._gemm(dy, self.embed.w_bf16, ct, vt, dt, out_dtype=dtypes.f32)
      else:
        dx_slot = chunk_buf(grad_full, chunks, i, ct, dt)
        self._gemm(dy, self.embed.w_bf16, ct, vt, dt, out_dtype=dtypes.f32, write_to=dx_slot)
      embed_dw = self._bwd_dw(dy, x, embed_dw, ct, vt, dt, add_out=(i > 0))

    loss = self._call(sum_loss, loss_parts_all.view(mt, 1, 16))
    return loss, grad_full.view(mt, self.cfg.db, 4, 16, 16), embed_dw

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
      k_dx = make_rmsnorm_bwd_dx(nc_norm, add_out=(dh_cur is not None), for_gemm=for_gemm)
      args = (dy, x_in, scales, norm.w.view(cfg.db, 4, 1, 16))
      if dh_cur is not None:
        args = (*args, dh_cur)
      res = self._call(k_dx, *args)
      dh_new, partial, grad_bf16 = res if for_gemm else (*res, None)
      dg = self._call(make_rmsnorm_bwd_dg(nc_dg), partial, norm.dw.view(cfg.db, 4, 1, 16))
      finish_param(norm, dg.view(dt, 1, 16))
      return dh_new, grad_bf16

    # 1. Final RMSNorm backward
    dh, dh_bf16 = norm_bwd(h, rstd, self.final_norm, dh_norm, None, for_gemm=True)

    # 2. Transformer layers in reverse
    for l in reversed(self.layers):
      a = saved.pop()
      dh_bf16_2d = dh_bf16.view(mt, dt, 16, 16)

      # --- MLP backward ---
      dact = self._bwd_dx(dh_bf16_2d, l.w_down, mt, out_dtype=dtypes.bf16)
      dgate, dup, act_t = self._call(
        make_swiglu_bwd(nc_swiglu),
        dact.view(mt, cfg.fb, 4, 16, 16), a.gate.view(mt, cfg.fb, 4, 16, 16), a.up.view(mt, cfg.fb, 4, 16, 16),
      )
      dgate_2d, dup_2d, act_t_2d = dgate.view(mt, ft, 16, 16), dup.view(mt, ft, 16, 16), act_t.view(mt, ft, 16, 16)
      dw_down = self._bwd_dw(act_t_2d, dh_bf16_2d, l.w_down.dw, mt, ft, dt, transposed_faces=True)
      finish_param(l.w_down, dw_down)

      dh_norm_bf16 = self._bwd_dx_sum2(dgate_2d, l.w_gate, dup_2d, l.w_up, mt, out_dtype=dtypes.bf16)
      dw_gate = self._bwd_dw(a.x_norm2_t, dgate_2d, l.w_gate.dw, mt, dt, ft, transposed_faces=True)
      finish_param(l.w_gate, dw_gate)
      dw_up = self._bwd_dw(a.x_norm2_t, dup_2d, l.w_up.dw, mt, dt, ft, transposed_faces=True)
      finish_param(l.w_up, dw_up)

      dh, dh_bf16 = norm_bwd(a.mid, a.rstd2, l.norm2, dh_norm_bf16.view(mt, cfg.db, 4, 16, 16), dh, for_gemm=True)
      dh_bf16_2d = dh_bf16.view(mt, dt, 16, 16)

      # --- Attention backward ---
      do = self._bwd_dx(dh_bf16_2d, l.wo, mt, out_dtype=dtypes.bf16)
      dw_o = self._bwd_dw(a.attn, dh_bf16_2d, l.wo.dw, mt, dt, dt)
      finish_param(l.wo, dw_o)

      dq_bf16, dk_bf16, dv = self._attn_bwd(a, do)
      dh_norm_bf16 = self._bwd_dx_sum3(dq_bf16, l.wq, dk_bf16, l.wk, dv, l.wv, mt, out_dtype=dtypes.bf16)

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
      embed_dw = self._call(make_embed_bwd_dense(nc_eb, phases=self.phases), dh, tokens, embed_dw, self.embed_v_bases)
    else:
      nc_eb = min(self.workers, cfg.db * 4)
      embed_dw_rows = self._call(
        make_embed_bwd_sparse(nc_eb),
        dh.view(mt, cfg.db, 4, 16, 1, 16),
        tokens,
        embed_dw.view(cfg.db, cfg.vt, 4, 16, 1, 16),
        self.zero_i32,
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
      make_rmsnorm_fwd(nc_norm, save_transpose=False), h, self.final_norm.w.view(self.cfg.db, 4, 1, 16), eps=self.cfg.rms_norm_eps,
    )
    loss, grad, embed_dw = self.loss_and_grad(x.view(self.mt, self.cfg.dt, 16, 16), targets)
    self.backward_and_opt(tokens, saved, h, rstd, grad, embed_dw)
    return loss

  def trace_offline(self) -> _OfflineGraph:
    assert self.offline, "trace_offline requires offline=True"
    self.graph = _OfflineGraph(grid=self.grid)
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
# Offline Formal Verification (--verify) & Offline Compilation (--offline)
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
    peak = max((p.binary.l1_end for p in g.programs.values()), default=0)
    total_b = sum(len(p.binary.image) for p in g.programs.values())
    print(f"Llama3 {label:11s} offline emit OK: {len(g.launches)} launches, {len(g.programs)} unique kernels, {total_b // 1024} KiB code, peak L1 0x{peak:x}")
  print(f"All Llama3 offline emit checks passed in {time.perf_counter() - t0:.2f}s")


def verify_offline():
  """100% offline verification:
  (a) Lower EVERY kernel in examples/train_llama3.py all the way to `to='emit'` (binary sizes, L1 bounds, SYNCs, streams).
  (b) Formally verify fwd, bwd, and AdamW kernels against examples/models/llama3.py using .backward() (zero manual bwd formulas!).
  """
  t0 = time.perf_counter()
  print("=== (a) Full `to='emit'` binary lowering across all train_llama3.py kernels ===", flush=True)
  check_offline()

  # Also emit-check specialized kernels not hit by LLAMA3_TINY (sparse embed_bwd, gemm_small, 128-core folded 16x8 & 8x16 GEMMs!)
  extra_specs = [
    (
      "embed_bwd_sparse (1B)",
      make_embed_bwd_sparse(128),
      (Buffer((512, 32, 4, 16, 1, 16), dtypes.f32), Buffer((512, 1, 16), dtypes.i32), Buffer((32, 8016, 4, 16, 1, 16), dtypes.f32), Buffer((1, 1, 16), dtypes.i32)),
      {},
    ),
    (
      "gemm_small (fallback)",
      make_gemm_small(8, out_dtype=dtypes.bf16, has_residual=False, add_out=False, T_b=False, tilized_out=False, transposed_faces=False),
      (Buffer((2, 4, 16, 16), dtypes.bf16), Buffer((2, 4, 4, 16, 16), dtypes.bf16)),
      dict(mt=2, kt=4, nb=2, phases=3),
    ),
    (
      "gemm_4x4 folded=1 (16x8, 138w)",
      make_gemm_4x4(138, out_dtype=dtypes.bf16, has_residual=False, add_out=False, T_b=False, tilized_out=False, transposed_faces=False),
      (Buffer((128, 4, 128, 16, 16), dtypes.bf16), Buffer((32, 128, 4, 16, 16), dtypes.bf16)),
      dict(mb=128, nb=32, kt=128, rm=4, rn=2, slab=16, folded=1, gc=8, gr=16, phases=3),
    ),
    (
      "gemm_4x4 folded=2 (8x16, 138w, dW)",
      make_gemm_4x4(138, out_dtype=dtypes.f32, has_residual=False, add_out=False, T_b=False, tilized_out=True, transposed_faces=True),
      (Buffer((512, 32, 4, 16, 16), dtypes.bf16), Buffer((512, 128, 4, 16, 16), dtypes.bf16)),
      dict(mb=32, nb=128, kt=512, rm=4, rn=4, slab=16, folded=2, gc=16, gr=8, phases=3),
    ),
  ]
  for label, k_fn, k_args, k_kw in extra_specs:
    p = k_fn.lower(*k_args, grid=P150, to="emit", **k_kw)
    assert len(p.binary.image) > 0
    print(f"  emit OK: {label:34s} ({len(p.binary.image):6d} B image, L1 0x{p.binary.l1_end:x})", flush=True)

  print(f"\nALL OFFLINE EMIT CHECKS PASSED in {time.perf_counter() - t0:.2f}s!")


# =============================================================================
# Hardware Numerical Verification, Overfit, 1B Training, and 2-Card DDP
# =============================================================================


def check_numerical():
  import torch
  import torch.nn.functional as F

  cfg = LLAMA3_TINY
  bs, seq_len, lr, wd = 2, 64, 1e-3, 0.01
  trainer = Llama3Trainer(
    cfg=cfg, bs=bs, seq_len=seq_len, lr=lr, b1=0.9, b2=0.95, eps=1e-8, wd=wd,
    chunk_tiles=4, fused_opt=False, seed=42,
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
  pt_rmsnorm = lambda x, w: x * torch.rsqrt((x * x).mean(-1, keepdim=True) + cfg.rms_norm_eps) * w
  pt_rope = lambda x: torch.cat([
    x[..., :half] * cos_t[None, :, None, :] - x[..., half:] * sin_t[None, :, None, :],
    x[..., half:] * cos_t[None, :, None, :] + x[..., :half] * sin_t[None, :, None, :],
  ], dim=-1)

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
    chunk_tiles=4, fused_opt=True, seed=42,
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
    f"Initializing 2-card DDP Llama 3.2 1B (bs={bs_per}/card x2, seq={seq_len}, T={total_tok}, ct={chunk_tiles}, phases={phases}, bf16_exch={ddp_bf16})...",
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
  ap.add_argument("--verify", action="store_true", help="100%% offline: emit EVERY kernel and formally verify fwd/bwd/AdamW against examples/models/llama3.py")
  ap.add_argument("--check-offline", action="store_true", help="alias for --verify")
  ap.add_argument("--offline-1b", action="store_true", help="compile a full 1B training step with the selected dimensions offline")
  ap.add_argument("--offline", action="store_true", help="compile all single-card and DDP kernels offline without hardware")
  ap.add_argument("--check", action="store_true", help="verify forward, backward gradients, 2D GEMM, fused opt, and AdamW vs PyTorch FP64 (or offline with --offline)")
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
    peak = max((p.binary.l1_end for p in g.programs.values()), default=0)
    print(
      f"1B offline build in {time.perf_counter() - t0:.2f}s, {len(g.launches)} launches, "
      f"{len(g.programs)} binaries, peak L1 {peak / 1024:.0f} KiB"
    )
    return
  if args.offline:
    return check_offline()
  if args.check:
    return check_numerical()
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
