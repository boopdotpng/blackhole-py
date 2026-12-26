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
from dataclasses import dataclass

import ml_dtypes
import numpy as np

from tinybh import (
  L1,
  P150,
  TILED,
  Buffer,
  CommandGraph,
  L1Overflow,
  Param,
  Row,
  Tile,
  all_cores,
  bf16,
  cols,
  cond,
  coord,
  core,
  detect_grid,
  dram,
  dst,
  exp,
  f32,
  fold,
  fpu,
  get_card,
  get_cluster,
  i32,
  kernel,
  lane,
  log,
  loop,
  noc,
  on,
  pack,
  rect,
  rows,
  rsqrt,
  scalar,
  sfpu,
  shard,
  sigmoid,
  silu,
  sqrt,
  unpack,
  where,
)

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
  """Pick (nc, chunk) for fixed-trip TT-link noc.exchange() in DDP AdamW kernels."""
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
  if buf.dtype is bf16:
    return raw.view(ml_dtypes.bfloat16).astype(np.float32)
  return raw


def chunk_buf(x: Buffer, count: int, i: int, *shape: int, face: int | None = None) -> Buffer:
  """Zero-copy slice of a Buffer into `count` equal chunks along axis 0 (works offline and on HW)."""
  f = x.face if face is None else (face, 16)
  size = x.nbytes // count
  out = Buffer(shape, x.dtype, face=f)
  assert out.nbytes == size, f"chunk_buf mismatch: {out.nbytes} != {size}"
  if x.mem is None:
    return out
  return out.replace(mem=x.mem.view(i * size, size))


# =============================================================================
# v4 Functional SSA Kernels
# =============================================================================


def _row_idx_dst():
  """Exact 16x16 tile row index (0..15) in FP32 Dst via transpose of col = (lane() & 15)."""
  col = sfpu.map(lambda _: (lane() & 15).cast(f32), dst.zeros(()))
  return unpack.dst(pack(col, dtype=bf16), T=True)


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
    row = rect(0, core.y, gc, 1, root=coord(core.y % gc, core.y), noc=0)
    col = rect(core.x, 0, 1, gr, root=coord(core.x, (core.x + 1) % gr), noc=1)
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
      root=coord(where(in_left, core.y % 8, core.x), where(in_left, core.y, where(in_right, core.x - 8, core.y))),
      noc=0,
    )
    col = rect(
      where(in_left, core.x, where(in_right, 8, core.x)),
      where(in_left, 0, core.y),
      where(in_left, 1, where(in_right, 6, 1)),
      where(in_left, 10, 1),
      root=coord(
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
    root=coord(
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
    root=coord(where(in_left, core.y % 8, core.x), where(in_left, core.y, where(in_right, core.x - 8, core.y))),
    noc=1,
  )

  def coords(wi, wj):
    m_raw = (8 * wi + where(in_left, core.x, core.y)) * rm
    n_raw = (16 * wj + where(in_left, core.y, 10 + core.x - 8)) * rn
    active = in_grid & (m_raw < mb) & (n_raw < nb)
    return where(in_grid & (m_raw < mb), m_raw, 0), where(in_grid & (n_raw < nb), n_raw, 0), active

  return m_waves, n_waves, row, col, False, coords


def _product4(left, right, j, size: int, phases: int, *, T_b: bool, tilized_out: bool, acc_init=None):
  init = dst.zeros((4, 4)) if acc_init is None else acc_init
  if T_b:
    def k4_step(k4, acc):
      def ki_step(ki, a):
        return fpu.mvmul(a, unpack.b(left[:, k4 * 4 + ki]), unpack.a(right[k4, j, :, ki], T=True), fidelity=phases)
      return fold(4, acc, ki_step)
    return fold(size // 4, init, k4_step)
  if tilized_out:
    return fold(size, init, lambda k, a: fpu.mvmul(a, unpack.b(left[k]), unpack.a(right[k, j]), fidelity=phases))
  return fold(size, init, lambda k, a: fpu.mvmul(a, unpack.b(left[:, k]), unpack.a(right[j, k]), fidelity=phases))


def _transpose_left_slab(left, size: int):
  def tx(_, prev):
    for k in loop(size):
      yield pack(unpack.dst(left[k], T=True), dtype=bf16, add=prev[k])
  return fold(1, L1[Tile[bf16, size, 4]], tx)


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
      out = dram.update(third_buf)
    else:
      out = dram.alloc((nb, mb, 4, 4) if tilized_out else (mb, 4, nb, 4), out_dtype)

    m_waves, n_waves, row, col, exact, coords = _gemm_topology(mb, nb, rm, rn, folded, gc, gr)
    ms, b_st, a_st, sl = _pick_gemm_schedule(kt, rn, slab, tilized_out, transposed_faces)
    peel_first = has_init and (kt - sl >= ms)
    k_mid_start = ms if peel_first else 0
    kt_main = kt - sl
    init_l1 = L1[Tile[out_dtype, rm, rn, 4, 4]]

    for wi in loop(m_waves):
      for wj in loop(n_waves):
        m, n, active = coords(wi, wj)

        def run_slab(s0, size: int, prev, *, load_init: bool = False, stream_out: bool = False, b_stages: int = 2, a_stages: int = 4):
          if T_b:
            s0_4 = s0 // 4
            weights = b[s0_4 : s0_4 + size // 4, n : n + rn]
          elif tilized_out:
            weights = b[s0 : s0 + size, n : n + rn]
          else:
            weights = b[n : n + rn, s0 : s0 + size]
          right = noc.read(weights, multicast=col, stages=b_stages)
          for r in loop(rm):
            left = noc.read(a[s0 : s0 + size, m + r] if tilized_out else a[m + r, :, s0 : s0 + size], multicast=row, stages=a_stages)
            la = _transpose_left_slab(left, size) if (tilized_out and not transposed_faces) else left
            for j in loop(rn):
              acc_init = None
              if load_init:
                src_blk = third_buf[n + j, m + r] if tilized_out else third_buf[m + r, :, n + j]
                acc_init = unpack.dst(noc.read(src_blk))
              block = pack(_product4(la, right, j, size, phases, T_b=T_b, tilized_out=tilized_out, acc_init=acc_init), add=prev[r, j])
              if stream_out:
                _store_gemm_block(out, block, m, n, r, j, tilized_out)
              yield block

        stream_last = exact and tilized_out
        if kt_main == 0:
          acc_buf = fold(1, init_l1, lambda _, prev: run_slab(0, kt, prev, load_init=has_init, stream_out=stream_last, b_stages=1, a_stages=2))
        else:
          if peel_first:
            p0 = fold(1, init_l1, lambda _, prev: run_slab(0, ms, prev, load_init=True, b_stages=1, a_stages=2))
            if kt_main > k_mid_start:
              p_mid = fold((kt_main - k_mid_start) // ms, p0, lambda s, prev: run_slab(k_mid_start + s * ms, ms, prev, b_stages=b_st, a_stages=a_st))
            else:
              p_mid = p0
          else:
            p_mid = fold(kt_main // ms, init_l1, lambda s, prev: run_slab(s * ms, ms, prev, b_stages=b_st, a_stages=a_st))
          acc_buf = fold(1, p_mid, lambda _, prev: run_slab(kt_main, sl, prev, load_init=(has_init and not peel_first), stream_out=stream_last, b_stages=1, a_stages=2))

        if not stream_last:
          def write_out():
            for r in loop(rm):
              for j in loop(rn):
                _store_gemm_block(out, acc_buf[r, j], m, n, r, j, tilized_out)
          if exact:
            write_out()
          else:
            with on(active):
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
    out = dram.alloc((mb, 4, nb, 4), out_dtype)
    m_waves, n_waves, row, col, exact, coords = _gemm_topology(mb, nb, rm, rn, folded, gc, gr)
    ms, b_st, a_st, sl1 = _pick_gemm_schedule(kt1, rn, slab, False, False)
    ms0 = min(ms, kt0)
    kt1_main = kt1 - sl1
    init_l1 = L1[Tile[out_dtype, rm, rn, 4, 4]]

    for wi in loop(m_waves):
      for wj in loop(n_waves):
        m, n, active = coords(wi, wj)

        def run_tb(ax, bx, s0, size: int, prev, *, stream_out: bool = False, b_stages: int = 2, a_stages: int = 4):
          s0_4 = s0 // 4
          right = noc.read(bx[s0_4 : s0_4 + size // 4, n : n + rn], multicast=col, stages=b_stages)
          for r in loop(rm):
            left = noc.read(ax[m + r, :, s0 : s0 + size], multicast=row, stages=a_stages)
            for j in loop(rn):
              block = pack(_product4(left, right, j, size, phases, T_b=True, tilized_out=False), add=prev[r, j])
              if stream_out:
                _store_gemm_block(out, block, m, n, r, j, False)
              yield block

        p0 = fold(kt0 // ms0, init_l1, lambda s, prev: run_tb(a0, b0, s * ms0, ms0, prev, b_stages=b_st, a_stages=a_st))
        if kt1_main > 0:
          p1 = fold(kt1_main // ms, p0, lambda s, prev: run_tb(a1, b1, s * ms, ms, prev, b_stages=b_st, a_stages=a_st))
        else:
          p1 = p0
        acc_buf = fold(1, p1, lambda _, prev: run_tb(a1, b1, kt1_main, sl1, prev, stream_out=False, b_stages=1, a_stages=2))
        def write_out():
          for r in loop(rm):
            for j in loop(rn):
              _store_gemm_block(out, acc_buf[r, j], m, n, r, j, False)
        if exact:
          write_out()
        else:
          with on(active):
            write_out()
    return out
  return gemm_4x4_sum2


@functools.cache
def make_gemm_4x4_sum3(nc: int, *, out_dtype):
  """Fused 3-term dX GEMM: c = a0 @ b0^T + a1 @ b1^T + a2 @ b2^T (e.g. Q+K+V bwd_dx)."""
  @kernel(cores=nc)
  def gemm_4x4_sum3(a0, b0, a1, b1, a2, b2, *, mb, nb, kt0, kt1, kt2, rm, rn, slab, folded, gc, gr, phases):
    out = dram.alloc((mb, 4, nb, 4), out_dtype)
    m_waves, n_waves, row, col, exact, coords = _gemm_topology(mb, nb, rm, rn, folded, gc, gr)
    ms, b_st, a_st, _ = _pick_gemm_schedule(kt0, rn, slab, False, False)
    ms0, ms1, sl2 = min(ms, kt0), min(ms, kt1), min(ms, kt2)
    kt2_main = kt2 - sl2
    init_l1 = L1[Tile[out_dtype, rm, rn, 4, 4]]

    for wi in loop(m_waves):
      for wj in loop(n_waves):
        m, n, active = coords(wi, wj)

        def run_tb(ax, bx, s0, size: int, prev, *, stream_out: bool = False, b_stages: int = 2, a_stages: int = 4):
          s0_4 = s0 // 4
          right = noc.read(bx[s0_4 : s0_4 + size // 4, n : n + rn], multicast=col, stages=b_stages)
          for r in loop(rm):
            left = noc.read(ax[m + r, :, s0 : s0 + size], multicast=row, stages=a_stages)
            for j in loop(rn):
              block = pack(_product4(left, right, j, size, phases, T_b=True, tilized_out=False), add=prev[r, j])
              if stream_out:
                _store_gemm_block(out, block, m, n, r, j, False)
              yield block

        p0 = fold(kt0 // ms0, init_l1, lambda s, prev: run_tb(a0, b0, s * ms0, ms0, prev, b_stages=b_st, a_stages=a_st))
        p1 = fold(kt1 // ms1, p0, lambda s, prev: run_tb(a1, b1, s * ms1, ms1, prev, b_stages=b_st, a_stages=a_st))
        if kt2_main > 0:
          p2 = fold(kt2_main // sl2, p1, lambda s, prev: run_tb(a2, b2, s * sl2, sl2, prev, b_stages=b_st, a_stages=a_st))
        else:
          p2 = p1
        acc_buf = fold(1, p2, lambda _, prev: run_tb(a2, b2, kt2_main, sl2, prev, stream_out=False, b_stages=1, a_stages=2))
        def write_out():
          for r in loop(rm):
            for j in loop(rn):
              _store_gemm_block(out, acc_buf[r, j], m, n, r, j, False)
        if exact:
          write_out()
        else:
          with on(active):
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
      out = dram.update(third_buf)
    else:
      out = dram.alloc((nb, mt, 4) if tilized_out else (mt, nb, 4), out_dtype)

    for idx in shard(mt * nb):
      idx = idx.clamp(0, mt * nb - 1)
      m, n = idx // nb, idx % nb
      if has_init:
        src_row = third_buf[n, m] if tilized_out else third_buf[m, n]
        acc0 = unpack.dst(noc.read(src_row))
      else:
        acc0 = dst.zeros((4,))

      def k_step(k, acc):
        left_raw = noc.read(a[k, m] if tilized_out else a[m, k], stages=4)
        left_l1 = pack(unpack.dst(left_raw, T=True), dtype=bf16) if (tilized_out and not transposed_faces) else left_raw
        if T_b:
          w_l1 = noc.read(b[k // 4, n], stages=4)
          right = unpack.a(w_l1[:, k % 4], T=True)
        elif tilized_out:
          right = unpack.a(noc.read(b[k, n], stages=4))
        else:
          right = unpack.a(noc.read(b[n, k], stages=4))
        return fpu.mvmul(acc, unpack.b(left_l1), right, fidelity=phases)

      res = fold(kt, acc0, k_step)
      if tilized_out:
        out[n, m] = pack(res, dtype=out_dtype)
      else:
        out[m, n] = pack(res, dtype=out_dtype)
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
  def rmsnorm_fwd(x: Tile[f32, "mt", "groups", 4], gamma: Row[f32, "groups", 4], *, eps: float):
    mt, groups, _ = x.tiles
    y = dram.alloc((mt, groups, 4), bf16)
    scales = dram.alloc((mt,), f32)
    saved = dram.alloc((mt, groups, 4), bf16) if save_transpose else None
    g = noc.read(gamma, multicast=all_cores())
    inv_d = 1.0 / (groups * 64)
    for m in shard(mt):
      m = m.clamp(0, mt - 1)
      act = noc.read(x[m], stages=2)
      ss4 = fold(groups, dst.zeros((4,)), lambda j, acc: acc + unpack.dst(act[j]) * unpack.dst(act[j]))
      ss = sfpu.row_sum(ss4[0] + ss4[1] + ss4[2] + ss4[3])
      rstd = rsqrt(ss * inv_d + eps)
      rs_l1 = pack(rstd)
      scales[m] = rs_l1
      for j in loop(groups):
        yv = unpack.dst(act[j]) * unpack.dst(rs_l1) * unpack.dst(g[j]).bcast(rows)
        y_l1 = pack(yv, dtype=bf16)
        y[m, j] = y_l1
        if save_transpose:
          saved[m, j] = pack(unpack.dst(y_l1, T=True), dtype=bf16)
    return (y, scales, saved) if save_transpose else (y, scales)
  return rmsnorm_fwd


@functools.cache
def make_rmsnorm_bwd_dx(nc: int, *, add_out: bool, for_gemm: bool = True):
  def _body(dy, x, scales, gamma, dx_in):
    mt, groups, _ = x.tiles
    dx = dram.update(dx_in) if add_out else dram.alloc((mt, groups, 4), f32)
    partial = dram.alloc((mt, groups, 4), f32, face=1)
    grad_bf16 = dram.alloc((mt, groups, 4), bf16) if for_gemm else None
    g = noc.read(gamma, multicast=all_cores())
    inv_d = 1.0 / (groups * 64)
    for m in shard(mt):
      m = m.clamp(0, mt - 1)
      rs_l1 = noc.read(scales[m])
      grads = noc.read(dy[m])
      acts = noc.read(x[m])
      dot4 = fold(
        groups,
        dst.zeros((4,)),
        lambda j, acc: acc + unpack.dst(grads[j]) * unpack.dst(acts[j]) * unpack.dst(g[j]).bcast(rows),
      )
      dot = sfpu.row_sum(dot4[0] + dot4[1] + dot4[2] + dot4[3]) * inv_d
      rs_v = unpack.dst(rs_l1)
      corr_l1 = pack(rs_v * rs_v * rs_v * dot)
      for j in loop(groups):
        prod = unpack.dst(grads[j]) * unpack.dst(acts[j]) * unpack.dst(rs_l1)
        partial[m, j] = pack(sfpu.sum(prod, over=rows))
        term1_l1 = pack(unpack.dst(grads[j]) * unpack.dst(g[j]).bcast(rows) * unpack.dst(rs_l1))
        v = unpack.dst(term1_l1) - unpack.dst(acts[j]) * unpack.dst(corr_l1)
        if add_out:
          v_l1 = pack(v)
          res = unpack.dst(v_l1) + unpack.dst(noc.read(dx_in[m, j]))
        else:
          res = v
        dx_l1 = pack(res)
        dx[m, j] = dx_l1
        if for_gemm:
          grad_bf16[m, j] = pack(unpack.dst(dx_l1), dtype=bf16)
    return (dx, partial, grad_bf16) if for_gemm else (dx, partial)

  if add_out:
    @kernel(cores=nc)
    def rmsnorm_bwd_dx_add(dy: Tile[bf16 | f32, "mt", "groups", 4], x: Tile[f32, "mt", "groups", 4],
                           scales: Tile[f32, "mt"], gamma: Row[f32, "groups", 4], dx_in: Tile[f32, "mt", "groups", 4]):
      return _body(dy, x, scales, gamma, dx_in)
    return rmsnorm_bwd_dx_add

  @kernel(cores=nc)
  def rmsnorm_bwd_dx(dy: Tile[bf16 | f32, "mt", "groups", 4], x: Tile[f32, "mt", "groups", 4],
                     scales: Tile[f32, "mt"], gamma: Row[f32, "groups", 4]):
    return _body(dy, x, scales, gamma, None)
  return rmsnorm_bwd_dx


@functools.cache
def make_rmsnorm_bwd_dg(nc: int):
  @kernel(cores=nc)
  def rmsnorm_bwd_dg(partial: Row[f32, "mt", "groups", 4], dgamma_in: Row[f32, "groups", 4]):
    mt, groups, _ = partial.tiles
    out = dram.update(dgamma_in)
    for idx in shard(groups * 4):
      idx = idx.clamp(0, groups * 4 - 1)
      g_i, di = idx // 4, idx % 4
      acc = fold(mt, dst.zeros((), f32, face=1), lambda m, a: a + unpack.dst(noc.read(partial[m, g_i, di], stages=4)))
      out[g_i, di] = pack(acc)
    return out
  return rmsnorm_bwd_dg


# ***** RoPE *****


@functools.cache
def make_rope(nc: int, *, inverse: bool, out_dtype=bf16):
  @kernel(cores=nc)
  def rope_kernel(x: Tile[bf16 | f32, "bs", "st", "h", 2, "half"], cos: Tile[f32, "st", "half"], sin: Tile[f32, "st", "half"]):
    bs, st, h_n, _, half = x.tiles
    y = dram.alloc((bs * st * h_n, 2, half), out_dtype)
    cos_l1 = noc.read(cos, multicast=all_cores()) if cos.nbytes <= 128 * 1024 else None
    sin_l1 = noc.read(sin, multicast=all_cores()) if sin.nbytes <= 128 * 1024 else None
    for idx in shard(bs * st * h_n):
      idx = idx.clamp(0, bs * st * h_n - 1)
      b = 0 if bs == 1 else idx // (st * h_n)
      rem = idx if bs == 1 else idx % (st * h_n)
      s, hi = rem // h_n, rem % h_n
      xv = noc.read(x[b, s, hi], stages=2)
      c_l1 = cos_l1[s] if cos_l1 is not None else noc.read(cos[s])
      s_l1 = sin_l1[s] if sin_l1 is not None else noc.read(sin[s])
      a, z = unpack.dst(xv[0]), unpack.dst(xv[1])
      cv, sv = unpack.dst(c_l1), unpack.dst(s_l1)
      if inverse:
        y0_l1 = pack(a * cv + z * sv)
        y1 = unpack.dst(xv[1]) * unpack.dst(c_l1) - unpack.dst(xv[0]) * unpack.dst(s_l1)
      else:
        y0_l1 = pack(a * cv - z * sv)
        y1 = unpack.dst(xv[1]) * unpack.dst(c_l1) + unpack.dst(xv[0]) * unpack.dst(s_l1)
      y[idx] = pack(dst.stack((unpack.dst(y0_l1), y1)), dtype=out_dtype)
    return y
  return rope_kernel


# ***** Causal Grouped-Query Attention *****


@functools.cache
def make_attn_fwd(nc: int, *, phases: int = 3):
  @kernel(cores=nc)
  def attn_fwd(q: Tile[bf16, "bs", "st", "hq", "hdt"], k: Tile[bf16, "bs", "st", "hkv", "hdt"], v: Tile[bf16, "bs", "st", "hkv", "hdt"]):
    bs, st, hq, hdt = q.tiles
    hkv = k.tiles[2]
    grp = hq // hkv
    scale = (hdt * 16) ** -0.5
    out = dram.alloc((bs, st, hq, hdt), bf16)
    lse = dram.alloc((bs, st, hq), f32)
    row_idx_l1 = pack(_row_idx_dst())
    use_cond = st <= 64 and hdt <= 2
    cache_kv = (st * hdt * 512 <= 128 * 1024)
    for bh in shard(bs * hq):
      bh = bh.clamp(0, bs * hq - 1)
      b = 0 if bs == 1 else bh // hq
      h = bh if bs == 1 else bh % hq
      hk = h // grp
      keys_l1 = noc.read(k[b, :, hk]) if cache_kv else None
      vals_l1 = noc.read(v[b, :, hk]) if cache_kv else None
      for qt in loop(st):
        qv = noc.read(q[b, qt, h], stages=2)

        def step(kt, m, l, o):
          def active():
            kv = keys_l1[kt] if cache_kv else noc.read(k[b, kt, hk], stages=2)
            vv = vals_l1[kt] if cache_kv else noc.read(v[b, kt, hk], stages=2)
            dot = fold(hdt, dst.zeros(()), lambda d, a: fpu.mvmul(a, unpack.b(qv[d]), unpack.a(kv[d], T=True), fidelity=phases))
            s_l1 = pack(dot * scale)
            s_m_l1 = pack(cond(kt == qt, lambda: sfpu.map(lambda sv, r: where(r >= (lane() & 15).cast(f32), sv, -1e30), unpack.dst(s_l1), unpack.dst(row_idx_l1)), lambda: unpack.dst(s_l1)))
            peak_l1 = pack(sfpu.maximum(m, sfpu.row_max(unpack.dst(s_m_l1))))
            alpha_l1 = pack(exp(m - unpack.dst(peak_l1)))
            p_raw_l1 = pack(exp(unpack.dst(s_m_l1) - unpack.dst(peak_l1)))
            p_l1 = pack(cond(kt == qt, lambda: sfpu.map(lambda pv, r: where(r >= (lane() & 15).cast(f32), pv, 0.0), unpack.dst(p_raw_l1), unpack.dst(row_idx_l1)), lambda: unpack.dst(p_raw_l1)))
            l_next_l1 = pack(l * unpack.dst(alpha_l1) + sfpu.row_sum(unpack.dst(p_l1)))
            p_bf16 = pack(unpack.dst(p_l1), dtype=bf16)
            o_next = fpu.mvmul(o * unpack.dst(alpha_l1), unpack.b(p_bf16), unpack.a(vv), fidelity=phases)
            return unpack.dst(peak_l1), unpack.dst(l_next_l1), o_next

          return cond(kt <= qt, active, lambda: (m, l, o)) if use_cond else active()

        m, l, o = fold(st if use_cond else qt + 1, (dst.zeros(()) + (-1e30), dst.zeros(()), dst.zeros((hdt,))), step)
        out[b, qt, h] = pack(o / l, dtype=bf16)
        lse[b, qt, h] = pack(m + log(l))
    return out, lse
  return attn_fwd


@functools.cache
def make_attn_bwd_dq(nc: int, *, phases: int = 3):
  @kernel(cores=nc)
  def attn_bwd_dq(
    q: Tile[bf16, "bs", "st", "hq", "hdt"],
    k: Tile[bf16, "bs", "st", "hkv", "hdt"],
    v: Tile[bf16, "bs", "st", "hkv", "hdt"],
    o: Tile[bf16, "bs", "st", "hq", "hdt"],
    do: Tile[bf16, "bs", "st", "hq", "hdt"],
    lse: Tile[f32, "bs", "st", "hq"],
  ):
    bs, st, hq, hdt = q.tiles
    hkv = k.tiles[2]
    grp = hq // hkv
    scale = (hdt * 16) ** -0.5
    dq_out = dram.alloc((bs, st, hq, hdt), f32)
    delta_out = dram.alloc((bs, st, hq), f32)
    row_idx_l1 = pack(_row_idx_dst())
    use_cond = st <= 64 and hdt <= 2
    cache_kv = (st * hdt * 512 <= 128 * 1024)
    for bh in shard(bs * hq):
      bh = bh.clamp(0, bs * hq - 1)
      b = 0 if bs == 1 else bh // hq
      h = bh if bs == 1 else bh % hq
      hk = h // grp
      keys_l1 = noc.read(k[b, :, hk]) if cache_kv else None
      vals_l1 = noc.read(v[b, :, hk]) if cache_kv else None
      for qt in loop(st):
        qv = noc.read(q[b, qt, h], stages=2)
        dov = noc.read(do[b, qt, h], stages=2)
        ov = noc.read(o[b, qt, h], stages=2)
        lv_l1 = noc.read(lse[b, qt, h], stages=2)
        d_row = fold(hdt, dst.zeros(()), lambda d, a: a + sfpu.row_sum(unpack.dst(dov[d]) * unpack.dst(ov[d])))
        d_l1 = pack(d_row)
        delta_out[b, qt, h] = d_l1

        def step(kt, dq):
          def active():
            kv = keys_l1[kt] if cache_kv else noc.read(k[b, kt, hk], stages=2)
            vv = vals_l1[kt] if cache_kv else noc.read(v[b, kt, hk], stages=2)
            s = fold(hdt, dst.zeros(()), lambda d, a: fpu.mvmul(a, unpack.b(qv[d]), unpack.a(kv[d], T=True), fidelity=phases)) * scale
            p_raw = exp(s - unpack.dst(lv_l1))
            p = cond(kt == qt, lambda: sfpu.map(lambda pv, r: where(r >= (lane() & 15).cast(f32), pv, 0.0), p_raw, unpack.dst(row_idx_l1)), lambda: p_raw)
            p_l1 = pack(p)
            dp = fold(hdt, dst.zeros(()), lambda d, a: fpu.mvmul(a, unpack.b(dov[d]), unpack.a(vv[d], T=True), fidelity=phases))
            ds = unpack.dst(p_l1) * (dp - unpack.dst(d_l1)) * scale
            return fpu.mvmul(dq, unpack.b(pack(ds, dtype=bf16)), unpack.a(kv), fidelity=phases)

          return cond(kt <= qt, active, lambda: dq) if use_cond else active()

        dq_out[b, qt, h] = pack(fold(st if use_cond else qt + 1, dst.zeros((hdt,)), step))
    return dq_out, delta_out
  return attn_bwd_dq


@functools.cache
def make_attn_bwd_dkv(nc: int, *, phases: int = 3):
  @kernel(cores=nc)
  def attn_bwd_dkv(
    q: Tile[bf16, "bs", "st", "hq", "hdt"],
    k: Tile[bf16, "bs", "st", "hkv", "hdt"],
    v: Tile[bf16, "bs", "st", "hkv", "hdt"],
    do: Tile[bf16, "bs", "st", "hq", "hdt"],
    lse: Tile[f32, "bs", "st", "hq"],
    delta: Tile[f32, "bs", "st", "hq"],
  ):
    bs, st, hkv, hdt = k.tiles
    hq = q.tiles[2]
    grp = hq // hkv
    scale = (hdt * 16) ** -0.5
    dk_out = dram.alloc((bs, st, hkv, hdt), f32)
    dv_out = dram.alloc((bs, st, hkv, hdt), bf16)
    row_idx_l1 = pack(_row_idx_dst())
    use_cond = st <= 64 and hdt <= 2
    for bhk in shard(bs * hkv):
      bhk = bhk.clamp(0, bs * hkv - 1)
      b = 0 if bs == 1 else bhk // hkv
      hk = bhk if bs == 1 else bhk % hkv
      for kt in loop(st):
        kv = noc.read(k[b, kt, hk], stages=2)
        vv = noc.read(v[b, kt, hk], stages=2)

        def head_step(g, dk, dv):
          h = hk * grp + g

          def q_step(qi, dk_i, dv_i):
            qt = qi if use_cond else kt + qi

            def active():
              qv = noc.read(q[b, qt, h], stages=2)
              dov = noc.read(do[b, qt, h], stages=2)
              lv_l1 = noc.read(lse[b, qt, h], stages=2)
              d_l1 = noc.read(delta[b, qt, h], stages=2)
              s = fold(hdt, dst.zeros(()), lambda d, a: fpu.mvmul(a, unpack.b(qv[d]), unpack.a(kv[d], T=True), fidelity=phases)) * scale
              p_raw = exp(s - unpack.dst(lv_l1))
              p = cond(kt == qt, lambda: sfpu.map(lambda pv, r: where(r >= (lane() & 15).cast(f32), pv, 0.0), p_raw, unpack.dst(row_idx_l1)), lambda: p_raw)
              p_f32_l1 = pack(p)
              p_bf16_l1 = pack(unpack.dst(p_f32_l1), dtype=bf16)
              dp = fold(hdt, dst.zeros(()), lambda d, a: fpu.mvmul(a, unpack.b(dov[d]), unpack.a(vv[d], T=True), fidelity=phases))
              ds = unpack.dst(p_f32_l1) * (dp - unpack.dst(d_l1)) * scale
              pt = pack(unpack.dst(p_bf16_l1, T=True), dtype=bf16)
              dst_t = pack(unpack.dst(pack(ds, dtype=bf16), T=True), dtype=bf16)
              return fpu.mvmul(dk_i, unpack.b(dst_t), unpack.a(qv), fidelity=phases), fpu.mvmul(dv_i, unpack.b(pt), unpack.a(dov), fidelity=phases)

            return cond(kt <= qt, active, lambda: (dk_i, dv_i)) if use_cond else active()

          return fold(st if use_cond else st - kt, (dk, dv), q_step)

        dk, dv = fold(grp, (dst.zeros((hdt,)), dst.zeros((hdt,))), head_step)
        dk_out[b, kt, hk] = pack(dk)
        dv_out[b, kt, hk] = pack(dv, dtype=bf16)
    return dk_out, dv_out
  return attn_bwd_dkv


# ***** SwiGLU *****


@functools.cache
def make_swiglu_fwd(nc: int):
  @kernel(cores=nc)
  def swiglu_fwd(gate: Tile[bf16, "mt", "g", 4], up: Tile[bf16, "mt", "g", 4]):
    mt, grps, _ = gate.tiles
    out = dram.alloc((mt * grps, 4), bf16)
    for idx in shard(mt * grps):
      idx = idx.clamp(0, mt * grps - 1)
      m = 0 if mt == 1 else idx // grps
      j = idx if mt == 1 else idx % grps
      gv = unpack.dst(noc.read(gate[m, j], stages=2))
      uv = unpack.dst(noc.read(up[m, j], stages=2))
      out[idx] = pack(silu(gv) * uv, dtype=bf16)
    return out
  return swiglu_fwd


@functools.cache
def make_swiglu_bwd(nc: int):
  @kernel(cores=nc)
  def swiglu_bwd(grad: Tile[bf16, "mt", "g", 4], gate: Tile[bf16, "mt", "g", 4], up: Tile[bf16, "mt", "g", 4]):
    mt, grps, _ = gate.tiles
    dg = dram.alloc((mt * grps, 4), bf16)
    du = dram.alloc((mt * grps, 4), bf16)
    act_t = dram.alloc((mt * grps, 4), bf16)
    for idx in shard(mt * grps):
      idx = idx.clamp(0, mt * grps - 1)
      m = 0 if mt == 1 else idx // grps
      j = idx if mt == 1 else idx % grps
      dal = noc.read(grad[m, j], stages=2)
      gl = noc.read(gate[m, j], stages=2)
      ul = noc.read(up[m, j], stages=2)
      s_l1 = pack(sigmoid(unpack.dst(gl)))
      gs_l1 = pack(unpack.dst(gl) * unpack.dst(s_l1))
      du[idx] = pack(unpack.dst(dal) * unpack.dst(gs_l1), dtype=bf16)
      sp_l1 = pack(unpack.dst(s_l1) * (1.0 + unpack.dst(gl) * (1.0 - unpack.dst(s_l1))))
      dg[idx] = pack(unpack.dst(dal) * unpack.dst(ul) * unpack.dst(sp_l1), dtype=bf16)
      act_l1 = pack(unpack.dst(gs_l1) * unpack.dst(ul), dtype=bf16)
      act_t[idx] = pack(unpack.dst(act_l1, T=True), dtype=bf16)
    return dg, du, act_t
  return swiglu_bwd


# ***** Tied Embedding Lookup & Gradient Scatter/Accumulate *****


@functools.cache
def make_embed_fwd(nc: int):
  @kernel(cores=nc)
  def embed_fwd(w_rows: Row[f32, "db", "vt", 4, 16], tokens: Row[i32, "mt"]):
    db, vt, _, _ = w_rows.tiles
    (mt,) = tokens.tiles
    vocab = vt * 16
    out = dram.alloc((mt, db, 4, 16), f32, face=1)
    toks_all = noc.read(tokens, multicast=all_cores()) if tokens.nbytes <= 64 * 1024 else None
    for idx in shard(mt * db * 4):
      idx = idx.clamp(0, mt * db * 4 - 1)
      m = idx // (db * 4)
      rem = idx % (db * 4)
      d_blk, di = rem // 4, rem % 4
      ids = toks_all[m] if toks_all is not None else noc.read(tokens[m])
      for r in loop(16):
        tok = scalar(ids, r, clamp=(0, vocab - 1))
        out[m, d_blk, di, r] = noc.read(w_rows[d_blk, tok // 16, di, tok % 16])
    return out
  return embed_fwd


@functools.cache
def make_embed_bwd_dense(nc: int, *, phases: int = 3):
  """Exact, race-free, duplicate-token-safe FPU embedding gradient accumulation for small/medium vocab."""
  @kernel(cores=nc)
  def embed_bwd_dense(
    dh: Tile[f32, "mt", "db", 4],
    tokens: Row[i32, "mt"],
    dw_in: Tile[f32, "db", "vt", 4],
    v_bases: Row[f32, "vt"],
  ):
    mt, db, _ = dh.tiles
    vt = dw_in.tiles[1]
    dw_out = dram.update(dw_in)
    toks_all = noc.read(tokens, multicast=all_cores())
    vb_all = noc.read(v_bases, multicast=all_cores())
    row_idx_l1 = pack(_row_idx_dst())
    for idx in shard(db * vt * 4):
      idx = idx.clamp(0, db * vt * 4 - 1)
      d_blk = idx // (vt * 4)
      rem = idx % (vt * 4)
      v_tile, di = rem // 4, rem % 4
      v_row_l1 = pack(unpack.dst(vb_all[v_tile]).bcast(rows) + unpack.dst(row_idx_l1))
      acc0 = unpack.dst(noc.read(dw_in[d_blk, v_tile, di]))

      def m_step(m, acc):
        tok_f = sfpu.map(lambda t: t.cast(f32), unpack.dst(toks_all[m])).bcast(rows)
        mask = sfpu.map(lambda vr, tr: where(vr == tr, 1.0, 0.0), unpack.dst(v_row_l1), tok_f)
        mask_l1 = pack(mask, dtype=bf16)
        dh_l1 = pack(unpack.dst(noc.read(dh[m, d_blk, di], stages=2)), dtype=bf16)
        return fpu.mvmul(acc, unpack.b(mask_l1), unpack.a(dh_l1), fidelity=phases)

      dw_out[d_blk, v_tile, di] = pack(fold(mt, acc0, m_step))
    return dw_out
  return embed_bwd_dense


@functools.cache
def make_embed_bwd_sparse(nc: int):
  """O(T * D) race-free embedding gradient scatter-add using dram.update + scalar + self-send DMA drain."""
  @kernel(cores=nc)
  def embed_bwd_sparse(
    dh_rows: Row[f32, "mt", "db", 4, 16],
    tokens: Row[i32, "mt"],
    dw_rows: Row[f32, "db", "vt", 4, 16],
    zero_i32: Row[i32],
  ):
    mt, db, _, _ = dh_rows.tiles
    vt = dw_rows.tiles[1]
    vocab = vt * 16
    dw_out = dram.update(dw_rows)
    toks_all = noc.read(tokens, multicast=all_cores()) if tokens.nbytes <= 64 * 1024 else None
    z_l1 = noc.read(zero_i32, multicast=all_cores())
    for d in shard(db * 4):
      d_blk, di = d // 4, d % 4
      for m in loop(mt):
        ids = toks_all[m] if toks_all is not None else noc.read(tokens[m], stages=2)
        for r in loop(16):
          ack = noc.send(z_l1, peer=(core.x, core.y))
          z_sync = scalar(ack, 0, clamp=(0, 1))
          tok = (scalar(ids, r, clamp=(0, vocab - 1)) + z_sync).clamp(0, vocab - 1)
          vt_i, vr_i = tok // 16, tok % 16
          cur = unpack.dst(noc.read(dw_rows[d_blk, vt_i, di, vr_i], stages=1))
          grad = unpack.dst(noc.read(dh_rows[m, d_blk, di, r], stages=1))
          dw_out[d_blk, vt_i, di, vr_i] = pack(cur + grad)
    return dw_out
  return embed_bwd_sparse


# ***** Parallel Chunked Cross-Entropy (with i32 Targets) *****


@functools.cache
def make_ce_stats_part(nc: int):
  @kernel(cores=nc)
  def ce_stats_part(
    logits: Tile[bf16 | f32, "ct", "vt"],
    targets: Tile[i32, "ct"],
    split_offs: Row[f32, "v_splits"],
    k_offs: Row[f32, "count"],
  ):
    ct, vt = logits.tiles
    (v_splits,) = split_offs.tiles
    (count,) = k_offs.tiles
    assert vt == v_splits * count
    out_max = dram.alloc((ct * v_splits,), f32)
    out_sum = dram.alloc((ct * v_splits,), f32)
    out_tgt = dram.alloc((ct * v_splits,), f32)
    split_l1 = noc.read(split_offs, multicast=all_cores())
    k_l1 = noc.read(k_offs, multicast=all_cores())
    for idx in shard(ct * v_splits):
      idx = idx.clamp(0, ct * v_splits - 1)
      t, vs = idx // v_splits, idx % v_splits
      lbl_f32 = sfpu.map(lambda l: l.cast(f32), unpack.dst(noc.read(targets[t])))
      lbl_rel_l1 = pack(lbl_f32 - unpack.dst(split_l1[vs]).bcast(rows))

      def pass1(k, mx, tgt):
        v = unpack.dst(noc.read(logits[t, vs * count + k], stages=4))
        col_id = unpack.dst(k_l1[k]).bcast(rows)
        tgt_hit = sfpu.map(lambda l, cid, vv: where(l == cid, vv, 0.0), unpack.dst(lbl_rel_l1), col_id, v)
        return sfpu.maximum(mx, v), tgt + tgt_hit

      mx_tile, tgt_tile = fold(count, (dst.zeros(()) + (-1e30), dst.zeros(())), pass1)
      m_l1 = pack(sfpu.row_max(mx_tile))
      tgt_l1 = pack(sfpu.row_sum(tgt_tile))

      def pass2(k, acc):
        v = unpack.dst(noc.read(logits[t, vs * count + k], stages=4))
        return acc + exp(v - unpack.dst(m_l1))

      s_l1 = pack(sfpu.row_sum(fold(count, dst.zeros(()), pass2)))
      out_max[idx] = m_l1
      out_sum[idx] = s_l1
      out_tgt[idx] = tgt_l1
    return out_max, out_sum, out_tgt
  return ce_stats_part


@functools.cache
def make_ce_stats_merge(nc: int):
  @kernel(cores=nc)
  def ce_stats_merge(
    max_part: Tile[f32, "ct_vs"],
    sum_part: Tile[f32, "ct_vs"],
    tgt_part: Tile[f32, "ct_vs"],
    *,
    ct: int,
    v_splits: int,
  ):
    lse_out = dram.alloc((ct,), f32)
    loss_part = dram.alloc((ct,), f32, face=1)
    for t in shard(ct):
      def step(vs, mx, total, target):
        m = unpack.dst(noc.read(max_part[t * v_splits + vs], stages=2))
        s = unpack.dst(noc.read(sum_part[t * v_splits + vs], stages=2))
        v = unpack.dst(noc.read(tgt_part[t * v_splits + vs], stages=2))
        new_m = sfpu.maximum(mx, m)
        new_tot = total * exp(mx - new_m) + s * exp(m - new_m)
        return new_m, new_tot, target + v

      mx, total, target = fold(v_splits, (dst.zeros(()) + (-1e30), dst.zeros(()), dst.zeros(())), step)
      lse = mx + log(total)
      lse_l1 = pack(lse)
      lse_out[t] = lse_l1
      loss_part[t] = pack(sfpu.sum(unpack.dst(lse_l1) - target, over=rows))
    return lse_out, loss_part
  return ce_stats_merge


@functools.cache
def make_ce_dlogits(nc: int):
  @kernel(cores=nc)
  def ce_dlogits(
    logits: Tile[bf16 | f32, "ct", "vt"],
    targets: Tile[i32, "ct"],
    lse: Tile[f32, "ct"],
    split_offs: Row[f32, "v_splits"],
    k_offs: Row[f32, "count"],
    *,
    total_tokens: int,
  ):
    ct, vt = logits.tiles
    (v_splits,) = split_offs.tiles
    (count,) = k_offs.tiles
    assert vt == v_splits * count
    inv_tok = 1.0 / total_tokens
    out = dram.alloc((ct * v_splits, count), bf16)
    split_l1 = noc.read(split_offs, multicast=all_cores())
    k_l1 = noc.read(k_offs, multicast=all_cores())
    for idx in shard(ct * v_splits):
      idx = idx.clamp(0, ct * v_splits - 1)
      t, vs = idx // v_splits, idx % v_splits
      lbl_f32 = sfpu.map(lambda l: l.cast(f32), unpack.dst(noc.read(targets[t])))
      lbl_rel_l1 = pack(lbl_f32 - unpack.dst(split_l1[vs]).bcast(rows))
      lse_l1 = noc.read(lse[t])
      for k in loop(count):
        v = unpack.dst(noc.read(logits[t, vs * count + k], stages=4))
        p = exp(v - unpack.dst(lse_l1))
        col_id = unpack.dst(k_l1[k]).bcast(rows)
        grad = sfpu.map(lambda l, cid, pv: where(l == cid, pv - 1.0, pv) * inv_tok, unpack.dst(lbl_rel_l1), col_id, p)
        out[idx, k] = pack(grad, dtype=bf16)
    return out
  return ce_dlogits


@kernel(cores=1)
def sum_loss(parts: Row[f32, "mt"]):
  (mt,) = parts.tiles
  out = dram.alloc((1,), f32, face=1)
  x = noc.read(parts)
  total = fold(mt, dst.zeros((), f32, face=1), lambda i, acc: acc + unpack.dst(x[i]))
  out[0] = pack(total * (1.0 / (mt * 16)))
  return out


@kernel(cores=1)
def copy_loss_chunk(src: Row[f32, "ct"], dst_all: Row[f32, "chunks", "ct"], *, chunk_idx: int):
  out = dram.update(dst_all)
  out[chunk_idx] = noc.read(src)
  return out


# ***** In-Place AdamW Optimizer & 2-Card DDP All-Reduce (dram.update + noc.exchange) *****


@kernel(cores=1)
def adam_schedule(opt: Row[f32], *, b1: float, b2: float):
  """Advance AdamW bias-correction powers in-place on device via dram.update(opt).

  Lanes: [0]=b1^t, [1]=b2^t, [2]=lr, [3]=1/(1-b1^t), [4]=1/(1-b2^t), [5]=lr/(1-b1^t).
  """
  out = dram.update(opt)
  x = noc.read(opt)
  db1_l1 = pack(x.elem[0] * b1)
  db2_l1 = pack(x.elem[1] * b2)
  lr_l1 = pack(x.elem[2])
  bc1_l1 = pack(1.0 / (1.0 - unpack.dst(db1_l1)))
  bc2_l1 = pack(1.0 / (1.0 - unpack.dst(db2_l1)))
  step_l1 = pack(unpack.dst(lr_l1) * unpack.dst(bc1_l1))
  r0_l1 = pack(
    sfpu.map(
      lambda a, b, c: where(lane() == 0, a, where(lane() == 1, b, c)),
      unpack.dst(db1_l1),
      unpack.dst(db2_l1),
      unpack.dst(lr_l1),
    )
  )
  r1 = sfpu.map(
    lambda base, d, e, f: where(lane() < 3, base, where(lane() == 3, d, where(lane() == 4, e, f))),
    unpack.dst(r0_l1),
    unpack.dst(bc1_l1),
    unpack.dst(bc2_l1),
    unpack.dst(step_l1),
  )
  out[0] = pack(r1)
  return out


@functools.cache
def make_adamw(nc: int, *, is_matrix: bool, ddp: bool = False, bf16_exch: bool = False, wd: float = 0.0):
  """In-place AdamW kernel using dram.update(p, m, v[, pb]) and optional noc.exchange() for 2-card DDP."""
  def _body(p_in, g_in, m_in, v_in, opt, pb_in, *, b1: float, b2: float, eps: float):
    count, sub, blk = p_in.tiles
    p_out = dram.update(p_in)
    m_out = dram.update(m_in)
    v_out = dram.update(v_in)
    pb_out = dram.update(pb_in) if is_matrix else None

    sched = noc.read(opt, multicast=all_cores())
    lr_d = sched.elem[2].bcast(rows) if is_matrix else sched.elem[2]
    bc2_d = sched.elem[4].bcast(rows) if is_matrix else sched.elem[4]
    step_d = sched.elem[5].bcast(rows) if is_matrix else sched.elem[5]
    lr_l1 = pack(lr_d)
    bc2_l1 = pack(bc2_d)
    step_l1 = pack(step_d)
    one_m_b1 = 1.0 - b1
    one_m_b2 = 1.0 - b2

    def update_chunk(j, local_g, peer_g):
      pl = noc.read(p_in[j], stages=2)
      ml = noc.read(m_in[j], stages=2)
      vl = noc.read(v_in[j], stages=2)
      for s in loop(sub):
        dg = unpack.dst(local_g[s])
        if ddp:
          dg = (dg + unpack.dst(peer_g[s])) * 0.5
        dg_l1 = pack(dg)
        mu = unpack.dst(ml[s]) * b1 + unpack.dst(dg_l1) * one_m_b1
        mu_l1 = pack(mu)
        var = unpack.dst(vl[s]) * b2 + unpack.dst(dg_l1) * unpack.dst(dg_l1) * one_m_b2
        var_l1 = pack(var)
        denom_l1 = pack(sqrt(unpack.dst(var_l1) * unpack.dst(bc2_l1)) + eps)
        wv = unpack.dst(pl[s])
        if wd != 0.0:
          wv = wv * (1.0 - unpack.dst(lr_l1) * wd)
        w_new = wv - (unpack.dst(mu_l1) * unpack.dst(step_l1)) / unpack.dst(denom_l1)
        w_l1 = pack(w_new)
        p_out[j, s] = w_l1
        m_out[j, s] = mu_l1
        v_out[j, s] = var_l1
        if is_matrix:
          pb_out[j, s] = pack(unpack.dst(w_l1), dtype=bf16)

    if ddp:
      waves = math.ceil(count / nc)
      for w_i in loop(waves):
        j = w_i * nc + core.id
        j_safe = where(j < count, j, 0)
        local = noc.read(g_in[j_safe], stages=2)
        if bf16_exch and is_matrix:
          def to_bf16(_, prev):
            for s in loop(sub):
              yield pack(unpack.dst(local[s]), dtype=bf16, add=prev[s])
          send_buf = fold(1, L1[Tile[bf16, sub, blk]], to_bf16)
        else:
          send_buf = local
        peer = noc.exchange(send_buf)
        with on(j < count):
          update_chunk(j, local, peer)
    else:
      for j in shard(count):
        j = j.clamp(0, count - 1)
        local = noc.read(g_in[j], stages=2)
        update_chunk(j, local, None)

    return (p_out, m_out, v_out, pb_out) if is_matrix else (p_out, m_out, v_out)

  if is_matrix:
    @kernel(cores=nc)
    def adamw_matrix(
      p_in: Tile[f32, "count", "sub", "blk"],
      g_in: Tile[f32, "count", "sub", "blk"],
      m_in: Tile[f32, "count", "sub", "blk"],
      v_in: Tile[f32, "count", "sub", "blk"],
      opt: Row[f32],
      pb_in: Tile[bf16, "count", "sub", "blk"],
      *,
      b1: float,
      b2: float,
      eps: float,
    ):
      return _body(p_in, g_in, m_in, v_in, opt, pb_in, b1=b1, b2=b2, eps=eps)
    return adamw_matrix

  @kernel(cores=nc)
  def adamw_norm(
    p_in: Row[f32, "count", "sub", "blk"],
    g_in: Row[f32, "count", "sub", "blk"],
    m_in: Row[f32, "count", "sub", "blk"],
    v_in: Row[f32, "count", "sub", "blk"],
    opt: Row[f32],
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
      p.check()
      assert p.binary is not None and len(p.binary.image) > 0, f"{p.name}: empty binary"
      self.programs[key] = p
    p = self.programs[key]
    self.launches.append((p.name, p.binary))
    bound = k.sig.bind(*args, **kw)
    bound.apply_defaults()
    ins = [s for s in bound.arguments.values() if isinstance(s, Buffer)]
    upd = dict(p.updates)
    out = tuple(
      ins[upd[i]] if i in upd else Buffer(x.shape or (1,), x.dtype, face=x.rows, valid=x.valid)
      for i, x in enumerate(p.outputs)
    )
    return out[0] if len(out) == 1 else out


# =============================================================================
# Parameters & Trainer
# =============================================================================


def _buf_f32(arr: np.ndarray, shape, device=0, *, face=16) -> Buffer:
  return Buffer.from_numpy(np.ascontiguousarray(arr, np.float32), f32, device=device, shape=shape, face=face)


def _buf_bf16(arr: np.ndarray, shape, device=0, *, face=16) -> Buffer:
  return Buffer.from_numpy(np.ascontiguousarray(arr, np.float32), bf16, device=device, shape=shape, face=face)


def _buf_i32(arr: np.ndarray, shape, device=0, *, face=16) -> Buffer:
  return Buffer.from_numpy(np.ascontiguousarray(arr, np.int32), i32, device=device, shape=shape, face=face)


def _empty_buf(shape, dtype=f32, device=0, *, face=16, offline: bool = False) -> Buffer:
  return Buffer(shape, dtype, face=face) if offline else Buffer.empty(shape, dtype, device=device, face=face)


def _zeros_buf(shape, dtype=f32, device=0, *, face=16, offline: bool = False) -> Buffer:
  return Buffer(shape, dtype, face=face) if offline else Buffer.zeros(shape, dtype, device=device, face=face)


class MatrixParam:
  """A 2D tilized parameter Tile[f32, nb, kt, 4] with BF16 compute shadow and optional shared dW."""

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
    tshape = (self.nb, self.kt, 4)
    if offline:
      self.w_f32 = Buffer(tshape, f32)
      self.w_bf16 = Buffer(tshape, bf16)
    elif copy_from is not None:
      w_np = copy_from.w_f32.numpy(raw=True)
      self.w_f32 = _buf_f32(w_np, tshape, device=device)
      self.w_bf16 = _buf_bf16(w_np, tshape, device=device)
    else:
      assert init is not None
      w_tiled = tile_weight(init.astype(np.float32, copy=False))
      self.w_f32 = _buf_f32(w_tiled, tshape, device=device)
      self.w_bf16 = _buf_bf16(w_tiled, tshape, device=device)
    self.dw = _empty_buf(tshape, f32, device=device, offline=offline) if shared_dw is None else shared_dw.view(*tshape)
    self.m = _zeros_buf(tshape, f32, device=device, offline=offline)
    self.v = _zeros_buf(tshape, f32, device=device, offline=offline)

  def unpack_w(self) -> np.ndarray:
    return untile_weight(self.w_f32.numpy(raw=True), self.k, self.n)

  def unpack_dw(self) -> np.ndarray:
    return untile_weight(self.dw.numpy(raw=True), self.k, self.n)


class NormParam:
  """A 1D RMSNorm parameter Row[f32, dt] in FP32."""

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
    tshape = (self.n_tiles,)
    if offline:
      self.w = Buffer(tshape, f32, face=1)
    elif copy_from is not None:
      self.w = _buf_f32(copy_from.w.numpy(raw=True), tshape, device=device, face=1)
    else:
      arr = np.ones((self.n_tiles, 1, 16), np.float32) if init is None else init.reshape(self.n_tiles, 1, 16)
      self.w = _buf_f32(arr, tshape, device=device, face=1)
    self.dw = _empty_buf(tshape, f32, device=device, face=1, offline=offline) if shared_dw is None else shared_dw.view(*tshape, face=1)
    self.m = _zeros_buf(tshape, f32, device=device, face=1, offline=offline)
    self.v = _zeros_buf(tshape, f32, device=device, face=1, offline=offline)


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
    owner._compiled = graph.compile(_inputs=(mem_slots, root_slots))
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
        dd=_empty_buf((cfg.db, cfg.dt, 4), f32, device=dev, offline=offline),
        dkv=_empty_buf((cfg.kvb, cfg.dt, 4), f32, device=dev, offline=offline),
        df=_empty_buf((cfg.fb, cfg.dt, 4), f32, device=dev, offline=offline),
        fd=_empty_buf((cfg.db, cfg.ft, 4), f32, device=dev, offline=offline),
        norm=_empty_buf((cfg.dt,), f32, device=dev, face=1, offline=offline),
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
      self.opt_state = Buffer((1,), f32, face=1)
      self.cos_tab = Buffer((self.st, cfg.hdt // 2), f32)
      self.sin_tab = Buffer((self.st, cfg.hdt // 2), f32)
      self.ce_split_offs = Buffer((self.v_splits,), f32, face=1)
      self.ce_k_offs = Buffer((self.v_count,), f32, face=1)
      self.embed_v_bases = Buffer((cfg.vt,), f32, face=1) if self.use_dense_embed_bwd else None
      self.zero_i32 = Buffer((1,), i32, face=1)
    else:
      opt_np = np.zeros((1, 1, 16), np.float32)
      opt_np[0, 0, 0], opt_np[0, 0, 1], opt_np[0, 0, 2] = 1.0, 1.0, lr
      self.opt_state = _buf_f32(opt_np, (1,), device=dev, face=1)
      cos_np, sin_np = precompute_rope(seq_len, cfg.head_dim, cfg.rope_theta, cfg.rope_scaling)
      self.cos_tab = _buf_f32(cos_np, (self.st, cfg.hdt // 2), device=dev)
      self.sin_tab = _buf_f32(sin_np, (self.st, cfg.hdt // 2), device=dev)
      split_np = np.repeat((np.arange(self.v_splits, dtype=np.float32) * (self.v_count * 16))[:, None, None], 16, axis=2)
      k_np = (np.arange(self.v_count, dtype=np.float32)[:, None] * 16.0 + np.arange(16, dtype=np.float32)[None, :])[:, None, :]
      self.ce_split_offs = _buf_f32(split_np, (self.v_splits,), device=dev, face=1)
      self.ce_k_offs = _buf_f32(k_np, (self.v_count,), device=dev, face=1)
      if self.use_dense_embed_bwd:
        vb_np = np.repeat((np.arange(cfg.vt, dtype=np.float32) * 16.0)[:, None, None], 16, axis=2)
        self.embed_v_bases = _buf_f32(vb_np, (cfg.vt,), device=dev, face=1)
      else:
        self.embed_v_bases = None
      self.zero_i32 = _buf_i32(np.zeros((1, 1, 16), np.int32), (1,), device=dev, face=1)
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
    out_dtype=bf16,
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
      ax = a.view(kt, mb, 4) if tilized_out else a.view(mb, 4, kt)
      if T_b:
        bx = b.view(kt // 4, nb, 4, 4)
      elif tilized_out:
        bx = b.view(kt, nb, 4)
      else:
        bx = b.view(nb, kt, 4)
      third_v = None if third_buf is None else (third_buf.view(nb, mb, 4, 4) if tilized_out else third_buf.view(mb, 4, nb, 4))
      for rm, rn, slab, folded, nc, gc, gr in gemm_plans(mb, nb, kt, self.grid.cols, self.grid.rows, self.workers, out_dtype.itemsize):
        k_fn = make_gemm_4x4(
          nc, out_dtype=out_dtype, has_residual=has_res, add_out=add_out, write_to=wr_out,
          T_b=T_b, tilized_out=tilized_out, transposed_faces=transposed_faces,
        )
        k_args = (ax, bx) if third_v is None else (ax, bx, third_v)
        try:
          out = self._call(k_fn, *k_args, mb=mb, nb=nb, kt=kt, rm=rm, rn=rn, slab=slab, folded=folded, gc=gc, gr=gr, phases=self.phases)
          return out.view(nb, mt, 4) if tilized_out else out.view(mt, nt)
        except L1Overflow:
          continue

    ax = a.view(kt, mt) if tilized_out else a.view(mt, kt)
    if T_b:
      bx = b.view(kt // 4, nb, 4, 4)
    elif tilized_out:
      bx = b.view(kt, nb, 4)
    else:
      bx = b.view(nb, kt, 4)
    third_v = None if third_buf is None else (third_buf.view(nb, mt, 4) if tilized_out else third_buf.view(mt, nb, 4))
    nc = min(self.workers, mt * nb)
    k_fn = make_gemm_small(
      nc, out_dtype=out_dtype, has_residual=has_res, add_out=add_out, write_to=wr_out,
      T_b=T_b, tilized_out=tilized_out, transposed_faces=transposed_faces,
    )
    k_args = (ax, bx) if third_v is None else (ax, bx, third_v)
    out = self._call(k_fn, *k_args, mt=mt, kt=kt, nb=nb, phases=self.phases)
    return out.view(nb, mt, 4) if tilized_out else out.view(mt, nt)

  def linear(self, x: Buffer, w: MatrixParam, residual: Buffer | None = None) -> Buffer:
    return self._gemm(
      x, w.w_bf16, self.mt, w.kt, w.nt,
      out_dtype=bf16 if residual is None else f32, residual=residual,
    )

  def _bwd_dx(self, dy: Buffer, w: MatrixParam, mt: int, *, out_dtype=bf16, add_to: Buffer | None = None) -> Buffer:
    return self._gemm(dy, w.w_bf16, mt, w.nt, w.kt, out_dtype=out_dtype, T_b=True, add_to=add_to)

  def _bwd_dx_sum2(self, dy0: Buffer, w0: MatrixParam, dy1: Buffer, w1: MatrixParam, mt: int, *, out_dtype=bf16) -> Buffer:
    mb, nb, kt0, kt1 = mt // 4, w0.kt // 4, w0.nt, w1.nt
    if mt % 4 == 0 and w0.kt % 4 == 0 and self.grid.cols > 1:
      for rm, rn, slab, folded, nc, gc, gr in gemm_plans(mb, nb, math.gcd(kt0, kt1), self.grid.cols, self.grid.rows, self.workers, out_dtype.itemsize):
        k_fn = make_gemm_4x4_sum2(nc, out_dtype=out_dtype)
        try:
          out = self._call(
            k_fn,
            dy0.view(mb, 4, kt0), w0.w_bf16.view(kt0 // 4, nb, 4, 4),
            dy1.view(mb, 4, kt1), w1.w_bf16.view(kt1 // 4, nb, 4, 4),
            mb=mb, nb=nb, kt0=kt0, kt1=kt1, rm=rm, rn=rn, slab=slab, folded=folded, gc=gc, gr=gr, phases=self.phases,
          )
          return out.view(mt, w0.kt)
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
    out_dtype=bf16,
  ) -> Buffer:
    mb, nb, kt0, kt1, kt2 = mt // 4, w0.kt // 4, w0.nt, w1.nt, w2.nt
    if mt % 4 == 0 and w0.kt % 4 == 0 and self.grid.cols > 1:
      for rm, rn, slab, folded, nc, gc, gr in gemm_plans(mb, nb, math.gcd(kt0, kt1, kt2), self.grid.cols, self.grid.rows, self.workers, out_dtype.itemsize):
        k_fn = make_gemm_4x4_sum3(nc, out_dtype=out_dtype)
        try:
          out = self._call(
            k_fn,
            dy0.view(mb, 4, kt0), w0.w_bf16.view(kt0 // 4, nb, 4, 4),
            dy1.view(mb, 4, kt1), w1.w_bf16.view(kt1 // 4, nb, 4, 4),
            dy2.view(mb, 4, kt2), w2.w_bf16.view(kt2 // 4, nb, 4, 4),
            mb=mb, nb=nb, kt0=kt0, kt1=kt1, kt2=kt2, rm=rm, rn=rn, slab=slab, folded=folded, gc=gc, gr=gr, phases=self.phases,
          )
          return out.view(mt, w0.kt)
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
        x, dy, kt, mt, nt, out_dtype=f32, add_to=dw_target, tilized_out=True, transposed_faces=transposed_faces,
      )
    return self._gemm(
      x, dy, kt, mt, nt, out_dtype=f32, write_to=dw_target, tilized_out=True, transposed_faces=transposed_faces,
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
        p.w_f32.view(count, sub, blk, face=face),
        grad.view(count, sub, blk, face=face),
        p.m.view(count, sub, blk, face=face),
        p.v.view(count, sub, blk, face=face),
        self.opt_state,
        p.w_bf16.view(count, sub, blk, face=face),
        b1=self.b1, b2=self.b2, eps=self.eps,
      )
    else:
      self._call(
        k_opt,
        p.w.view(count, sub, blk, face=face),
        grad.view(count, sub, blk, face=face),
        p.m.view(count, sub, blk, face=face),
        p.v.view(count, sub, blk, face=face),
        self.opt_state,
        b1=self.b1, b2=self.b2, eps=self.eps,
      )

  def rope(self, x: Buffer, n_heads: int, *, inverse: bool = False) -> Buffer:
    half = self.cfg.hdt // 2
    xv = x.view(self.bs, self.st, n_heads, 2, half)
    nc = min(self.workers, self.bs * self.st * n_heads)
    y = self._call(make_rope(nc, inverse=inverse, out_dtype=bf16), xv, self.cos_tab, self.sin_tab)
    return y.view(self.mt, n_heads * self.cfg.hdt)

  def _attn_fwd(self, q: Buffer, k: Buffer, v: Buffer) -> tuple[Buffer, Buffer]:
    cfg = self.cfg
    qv = q.view(self.bs, self.st, cfg.num_attention_heads, cfg.hdt)
    kv = k.view(self.bs, self.st, cfg.num_key_value_heads, cfg.hdt)
    vv = v.view(self.bs, self.st, cfg.num_key_value_heads, cfg.hdt)
    nc = min(self.workers, self.bs * cfg.num_attention_heads)
    attn, lse = self._call(make_attn_fwd(nc, phases=self.phases), qv, kv, vv)
    return attn.view(self.mt, cfg.dt), lse

  def _attn_bwd(self, a: SavedLayer, do: Buffer) -> tuple[Buffer, Buffer, Buffer]:
    cfg = self.cfg
    qv = a.q.view(self.bs, self.st, cfg.num_attention_heads, cfg.hdt)
    kv = a.k.view(self.bs, self.st, cfg.num_key_value_heads, cfg.hdt)
    vv = a.v.view(self.bs, self.st, cfg.num_key_value_heads, cfg.hdt)
    ov = a.attn.view(self.bs, self.st, cfg.num_attention_heads, cfg.hdt)
    dov = do.view(self.bs, self.st, cfg.num_attention_heads, cfg.hdt)
    nc_q = min(self.workers, self.bs * cfg.num_attention_heads)
    nc_kv = min(self.workers, self.bs * cfg.num_key_value_heads)
    dq, delta = self._call(make_attn_bwd_dq(nc_q, phases=self.phases), qv, kv, vv, ov, dov, a.lse)
    dk, dv = self._call(make_attn_bwd_dkv(nc_kv, phases=self.phases), qv, kv, vv, dov, a.lse, delta)
    dq_bf16 = self.rope(dq.view(self.mt, cfg.dt), cfg.num_attention_heads, inverse=True)
    dk_bf16 = self.rope(dk.view(self.mt, cfg.kvt), cfg.num_key_value_heads, inverse=True)
    return dq_bf16, dk_bf16, dv.view(self.mt, cfg.kvt)

  def forward(self, tokens: Buffer) -> tuple[Buffer, list[SavedLayer]]:
    cfg = self.cfg
    nc_emb = min(self.workers, self.mt * cfg.db * 4)
    h_rows = self._call(make_embed_fwd(nc_emb), self.embed.w_f32.view(cfg.db, cfg.vt, 4, 16, face=1), tokens)
    h = h_rows.view(self.mt, cfg.db, 4, face=16)

    nc_norm = min(self.workers, self.mt)
    nc_swiglu = min(self.workers, self.mt * cfg.fb)
    saved: list[SavedLayer] = []
    for layer in self.layers:
      x, r1 = self._call(make_rmsnorm_fwd(nc_norm, save_transpose=False), h, layer.norm1.w.view(cfg.db, 4, face=1), eps=cfg.rms_norm_eps)
      x_2d = x.view(self.mt, cfg.dt)
      q = self.rope(self.linear(x_2d, layer.wq), cfg.num_attention_heads)
      k = self.rope(self.linear(x_2d, layer.wk), cfg.num_key_value_heads)
      v = self.linear(x_2d, layer.wv)
      attn, lse = self._attn_fwd(q, k, v)
      mid = self.linear(attn, layer.wo, residual=h.view(self.mt, cfg.dt)).view(self.mt, cfg.db, 4)
      y, r2, y_t = self._call(make_rmsnorm_fwd(nc_norm, save_transpose=True), mid, layer.norm2.w.view(cfg.db, 4, face=1), eps=cfg.rms_norm_eps)
      y_2d = y.view(self.mt, cfg.dt)
      gate = self.linear(y_2d, layer.w_gate)
      up = self.linear(y_2d, layer.w_up)
      act = self._call(make_swiglu_fwd(nc_swiglu), gate.view(self.mt, cfg.fb, 4), up.view(self.mt, cfg.fb, 4))
      saved.append(SavedLayer(h, x_2d, r1, q, k, v, attn, lse, mid, y_t.view(self.mt, cfg.dt), r2, gate, up))
      h = self.linear(act.view(self.mt, cfg.ft), layer.w_down, residual=mid.view(self.mt, cfg.dt)).view(self.mt, cfg.db, 4)
    return h, saved

  def loss_and_grad(self, h: Buffer, targets: Buffer) -> tuple[Buffer, Buffer, Buffer]:
    """Chunked tied LM head + parallel cross-entropy so only one chunk of logits is live."""
    mt, dt, vt, ct = self.mt, self.cfg.dt, self.cfg.vt, self.ct
    chunks = mt // ct
    nc_ce = min(self.workers, ct * self.v_splits)
    nc_merge = min(self.workers, ct)

    dev = self.card if self.card is not None else 0
    grad_full = _empty_buf((mt, dt), f32, device=dev, offline=self.offline)
    if not self.offline:
      self._temps.append(grad_full)
    loss_parts_all = None
    embed_dw = self.embed.dw

    for i in range(chunks):
      x = chunk_buf(h, chunks, i, ct, dt)
      t = chunk_buf(targets, chunks, i, ct)
      logits = self._gemm(x, self.embed.w_bf16, ct, dt, vt, out_dtype=bf16, T_b=True)
      m_p, s_p, t_p = self._call(make_ce_stats_part(nc_ce), logits, t, self.ce_split_offs, self.ce_k_offs)
      lse, lpart = self._call(make_ce_stats_merge(nc_merge), m_p, s_p, t_p, ct=ct, v_splits=self.v_splits)
      if chunks == 1:
        loss_parts_all = lpart
      else:
        if loss_parts_all is None:
          loss_parts_all = _empty_buf((chunks, ct), f32, device=dev, face=1, offline=self.offline)
          if not self.offline:
            self._temps.append(loss_parts_all)
        loss_parts_all = self._call(copy_loss_chunk, lpart, loss_parts_all, chunk_idx=i)
      dy = self._call(make_ce_dlogits(nc_ce), logits, t, lse, self.ce_split_offs, self.ce_k_offs, total_tokens=mt * 16).view(ct, vt)
      if chunks == 1:
        grad_full = self._gemm(dy, self.embed.w_bf16, ct, vt, dt, out_dtype=f32)
      else:
        dx_slot = chunk_buf(grad_full, chunks, i, ct, dt)
        self._gemm(dy, self.embed.w_bf16, ct, vt, dt, out_dtype=f32, write_to=dx_slot)
      embed_dw = self._bwd_dw(dy, x, embed_dw, ct, vt, dt, add_out=(i > 0))

    loss = self._call(sum_loss, loss_parts_all.view(mt, face=1))
    return loss, grad_full.view(mt, self.cfg.db, 4), embed_dw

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
      args = (dy, x_in, scales, norm.w.view(cfg.db, 4, face=1))
      if dh_cur is not None:
        args = (*args, dh_cur)
      res = self._call(k_dx, *args)
      dh_new, partial, grad_bf16 = res if for_gemm else (*res, None)
      dg = self._call(make_rmsnorm_bwd_dg(nc_dg), partial, norm.dw.view(cfg.db, 4, face=1))
      finish_param(norm, dg.view(dt, face=1))
      return dh_new, grad_bf16

    # 1. Final RMSNorm backward
    dh, dh_bf16 = norm_bwd(h, rstd, self.final_norm, dh_norm, None, for_gemm=True)

    # 2. Transformer layers in reverse
    for l in reversed(self.layers):
      a = saved.pop()
      dh_bf16_2d = dh_bf16.view(mt, dt)

      # --- MLP backward ---
      dact = self._bwd_dx(dh_bf16_2d, l.w_down, mt, out_dtype=bf16)
      dgate, dup, act_t = self._call(
        make_swiglu_bwd(nc_swiglu),
        dact.view(mt, cfg.fb, 4), a.gate.view(mt, cfg.fb, 4), a.up.view(mt, cfg.fb, 4),
      )
      dgate_2d, dup_2d, act_t_2d = dgate.view(mt, ft), dup.view(mt, ft), act_t.view(mt, ft)
      dw_down = self._bwd_dw(act_t_2d, dh_bf16_2d, l.w_down.dw, mt, ft, dt, transposed_faces=True)
      finish_param(l.w_down, dw_down)

      dh_norm_bf16 = self._bwd_dx_sum2(dgate_2d, l.w_gate, dup_2d, l.w_up, mt, out_dtype=bf16)
      dw_gate = self._bwd_dw(a.x_norm2_t, dgate_2d, l.w_gate.dw, mt, dt, ft, transposed_faces=True)
      finish_param(l.w_gate, dw_gate)
      dw_up = self._bwd_dw(a.x_norm2_t, dup_2d, l.w_up.dw, mt, dt, ft, transposed_faces=True)
      finish_param(l.w_up, dw_up)

      dh, dh_bf16 = norm_bwd(a.mid, a.rstd2, l.norm2, dh_norm_bf16.view(mt, cfg.db, 4), dh, for_gemm=True)
      dh_bf16_2d = dh_bf16.view(mt, dt)

      # --- Attention backward ---
      do = self._bwd_dx(dh_bf16_2d, l.wo, mt, out_dtype=bf16)
      dw_o = self._bwd_dw(a.attn, dh_bf16_2d, l.wo.dw, mt, dt, dt)
      finish_param(l.wo, dw_o)

      dq_bf16, dk_bf16, dv = self._attn_bwd(a, do)
      dh_norm_bf16 = self._bwd_dx_sum3(dq_bf16, l.wq, dk_bf16, l.wk, dv, l.wv, mt, out_dtype=bf16)

      dw_q = self._bwd_dw(a.x_norm1, dq_bf16, l.wq.dw, mt, dt, dt)
      finish_param(l.wq, dw_q)
      dw_k = self._bwd_dw(a.x_norm1, dk_bf16, l.wk.dw, mt, dt, kvt)
      finish_param(l.wk, dw_k)
      dw_v = self._bwd_dw(a.x_norm1, dv, l.wv.dw, mt, dt, kvt)
      finish_param(l.wv, dw_v)

      dh, dh_bf16 = norm_bwd(a.x, a.rstd1, l.norm1, dh_norm_bf16.view(mt, cfg.db, 4), dh, for_gemm=bool(saved))

    # 3. Tied embedding backward + optimizer step
    if self.use_dense_embed_bwd:
      nc_eb = min(self.workers, cfg.db * cfg.vt * 4)
      embed_dw = self._call(make_embed_bwd_dense(nc_eb, phases=self.phases), dh, tokens, embed_dw, self.embed_v_bases)
    else:
      nc_eb = min(self.workers, cfg.db * 4)
      embed_dw_rows = self._call(
        make_embed_bwd_sparse(nc_eb),
        dh.view(mt, cfg.db, 4, 16, face=1),
        tokens,
        embed_dw.view(cfg.db, cfg.vt, 4, 16, face=1),
        self.zero_i32,
      )
      embed_dw = embed_dw_rows.view(cfg.db, cfg.vt, 4, face=16)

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
      make_rmsnorm_fwd(nc_norm, save_transpose=False), h, self.final_norm.w.view(self.cfg.db, 4, face=1), eps=self.cfg.rms_norm_eps,
    )
    loss, grad, embed_dw = self.loss_and_grad(x.view(self.mt, self.cfg.dt), targets)
    self.backward_and_opt(tokens, saved, h, rstd, grad, embed_dw)
    return loss

  def trace_offline(self) -> _OfflineGraph:
    assert self.offline, "trace_offline requires offline=True"
    self.graph = _OfflineGraph(grid=self.grid)
    self.step(Buffer((self.mt,), i32, face=1), Buffer((self.mt,), i32))
    return self.graph

  def make_batch(self, token_ids: np.ndarray, target_ids: np.ndarray) -> tuple[Buffer, Buffer]:
    tok = token_ids.reshape(self.mt, 1, 16).astype(np.int32)
    tgt = np.broadcast_to(target_ids.reshape(self.mt, 16, 1).astype(np.int32), (self.mt, 16, 16)).copy()
    dev = self.card if self.card is not None else 0
    return _buf_i32(tok, (self.mt,), device=dev, face=1), _buf_i32(tgt, (self.mt,), device=dev)

  def train_step(self, tokens: Buffer, targets: Buffer, use_jit: bool = True) -> float:
    (out,) = _run_step(self, [(self, tokens, targets)], use_jit)
    return float(out.numpy(raw=True).flat[0])


class Llama3DDP:
  """2-card Data-Parallel Llama 3 trainer over TT-link (cards 0 & 1) with fused noc.exchange()+AdamW."""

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
    if len(self.cluster.cards) < 2 or not self.cluster.eth_links(self.cluster.cards[0], self.cluster.cards[1]):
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
  from tinybh import EQUAL, PROBED_OK, Tensor, check, vjp_spec
  from examples.models import llama3

  t0 = time.perf_counter()
  print("=== (a) Full `to='emit'` binary lowering across all train_llama3.py kernels ===", flush=True)
  check_offline()

  # Also emit-check specialized kernels not hit by LLAMA3_TINY (sparse embed_bwd, gemm_small, 128-core folded 16x8 & 8x16 GEMMs!)
  extra_specs = [
    (
      "embed_bwd_sparse (1B)",
      make_embed_bwd_sparse(128),
      (Buffer((512, 32, 4, 16), f32, face=1), Buffer((512,), i32, face=1), Buffer((32, 8016, 4, 16), f32, face=1), Buffer((1,), i32, face=1)),
      {},
    ),
    (
      "gemm_small (fallback)",
      make_gemm_small(8, out_dtype=bf16, has_residual=False, add_out=False, T_b=False, tilized_out=False, transposed_faces=False),
      (Buffer((2, 4), bf16), Buffer((2, 4, 4), bf16)),
      dict(mt=2, kt=4, nb=2, phases=3),
    ),
    (
      "gemm_4x4 folded=1 (16x8, 138w)",
      make_gemm_4x4(138, out_dtype=bf16, has_residual=False, add_out=False, T_b=False, tilized_out=False, transposed_faces=False),
      (Buffer((128, 4, 128), bf16), Buffer((32, 128, 4), bf16)),
      dict(mb=128, nb=32, kt=128, rm=4, rn=2, slab=16, folded=1, gc=8, gr=16, phases=3),
    ),
    (
      "gemm_4x4 folded=2 (8x16, 138w, dW)",
      make_gemm_4x4(138, out_dtype=f32, has_residual=False, add_out=False, T_b=False, tilized_out=True, transposed_faces=True),
      (Buffer((512, 32, 4), bf16), Buffer((512, 128, 4), bf16)),
      dict(mb=32, nb=128, kt=512, rm=4, rn=4, slab=16, folded=2, gc=16, gr=8, phases=3),
    ),
  ]
  for label, k_fn, k_args, k_kw in extra_specs:
    p = k_fn.lower(*k_args, grid=P150, to="emit", **k_kw)
    p.check()
    assert len(p.binary.image) > 0
    print(f"  emit OK: {label:34s} ({len(p.binary.image):6d} B image, L1 0x{p.binary.l1_end:x})", flush=True)

  print("\n=== (b) Formal verification against examples/models/llama3.py via .backward() ===", flush=True)
  rng = np.random.default_rng(7)

  # 1. Embedding fwd + bwd (with duplicate tokens & dram.update!)
  def _untile_embed_tg(w: Tensor, vt: int, db: int) -> Tensor:
    # Logical Buffer((db, vt, 4), f32) -> (db, vt*16, 4*16) -> (vt*16, db*64)
    return w.reshape(db, vt * 16, 64).permute(1, 0, 2).reshape(vt * 16, db * 64)

  def _tile_embed_tg(w_vd: Tensor, vt: int, db: int) -> Tensor:
    return w_vd.reshape(vt * 16, db, 64).permute(1, 0, 2).reshape(db, vt * 16, 64)

  k_emb_f = make_embed_fwd(4)
  k_emb_b = make_embed_bwd_dense(8, phases=3)
  vt_e, db_e, mt_e = 2, 1, 1  # V=32, D=64, T=16
  vb_np = np.repeat((np.arange(vt_e, dtype=np.float32) * 16.0)[:, None, None], 16, axis=2)
  tok_e = rng.integers(0, vt_e * 16, size=(mt_e, 1, 16), dtype=np.int32)
  tok_e[0, 0, 1] = tok_e[0, 0, 0]  # duplicate token!
  tok_e[0, 0, 5] = tok_e[0, 0, 0]  # triplicate token!

  # Verify embed_fwd directly
  w_emb_rows_buf = Buffer((db_e, vt_e, 4, 16), f32, face=1)
  tok_buf = Buffer((mt_e,), i32, face=1)
  emb_w_np = rng.standard_normal((db_e, vt_e, 4, 256)).astype(np.float32) * 0.3

  def ref_embed_fwd(w_rows: Tensor, toks: Tensor):
    # w_rows logical shape: (db, vt, 4, 256) = (db, vt, 4_d, 16_v, 16_d) -> [V, D]
    w_flat = w_rows.reshape(db_e, vt_e, 4, 16, 16).permute(1, 3, 0, 2, 4).reshape(vt_e * 16, db_e * 64)
    out = w_flat[toks.reshape(mt_e * 16)]  # (16, 64)
    return out.reshape(mt_e, 16, db_e, 4, 16).permute(0, 2, 3, 1, 4).reshape(mt_e, db_e, 4, 256)

  res_ef = check(
    k_emb_f, ref_embed_fwd, w_emb_rows_buf, tok_buf,
    probe=True, samples=2, data=(emb_w_np, tok_e),
  )
  assert res_ef.verdict in (EQUAL, PROBED_OK), f"embed_fwd failed: {res_ef.verdict}"

  # Verify embed_bwd_dense against embed[tokens].backward() (with duplicate tokens!)
  dh_buf = Buffer((mt_e, db_e, 4), f32)
  dw_in_buf = Buffer((db_e, vt_e, 4), f32)
  vb_buf = Buffer((vt_e,), f32, face=1)
  dh_np = rng.standard_normal((mt_e, db_e * 16, 64)).astype(np.float32) * 0.3
  dw0_np = rng.standard_normal((db_e, vt_e * 16, 64)).astype(np.float32) * 0.2

  def ref_embed_bwd(dh: Tensor, toks: Tensor, dw0: Tensor, _vb: Tensor):
    # Forward-only embed lookup differentiated by .backward()!
    w_vd = Tensor.zeros(vt_e * 16, db_e * 64, dtype=f32)
    w_vd.requires_grad = True
    y = w_vd[toks.reshape(mt_e * 16)]  # (16, 64)
    # dh logical shape is (mt_e, db_e * 16, 64) for Buffer((mt_e, db_e, 4), f32)
    dh_flat = dh.reshape(mt_e, db_e, 16, 64).permute(0, 2, 1, 3).reshape(mt_e * 16, db_e * 64)
    (y * dh_flat).sum().backward()
    return dw0 + _tile_embed_tg(w_vd.grad, vt_e, db_e)

  res_eb = check(
    k_emb_b, ref_embed_bwd, dh_buf, tok_buf, dw_in_buf, vb_buf,
    narrow=True, probe=True, samples=2, data=(dh_np, tok_e, dw0_np, vb_np),
  )
  assert res_eb.verdict in (EQUAL, PROBED_OK), f"embed_bwd_dense failed: {res_eb.verdict}"
  print(f"  [PASS] embed_fwd ({res_ef.verdict}) + embed_bwd_dense ({res_eb.verdict}) vs embed[tokens].backward()", flush=True)

  # 2. RMSNorm fwd (saving rstd + save_transpose) + bwd_dx (add_out=False & add_out=True) + bwd_dg vs llama3.rms .backward()
  k_rms_f = make_rmsnorm_fwd(1, save_transpose=False)
  k_rms_ft = make_rmsnorm_fwd(1, save_transpose=True)
  k_rms_bdx = make_rmsnorm_bwd_dx(1, add_out=False, for_gemm=False)
  k_rms_bdx_add = make_rmsnorm_bwd_dx(1, add_out=True, for_gemm=False)
  k_rms_bdg = make_rmsnorm_bwd_dg(8)

  def rms_vjp_impl(dy, x, gamma, dg_init, res_grad):
    y, rstd, y_t = k_rms_ft(x, gamma, eps=1e-5)
    dx, partial = k_rms_bdx(dy, x, rstd, gamma)
    dx_add, _ = k_rms_bdx_add(dy, x, rstd, gamma, res_grad)
    dg = k_rms_bdg(partial, dg_init)
    return y, y_t, dx, dx_add, dg

  def ref_rms_vjp(dy: Tensor, x: Tensor, gamma: Tensor, _dg0: Tensor, res_grad: Tensor):
    x_2d = x.reshape(1, 2, 16, 64).permute(0, 2, 1, 3).reshape(16, 128)
    dy_2d = dy.reshape(1, 2, 16, 64).permute(0, 2, 1, 3).reshape(16, 128)
    g_1d = gamma.reshape(128)
    x_2d.requires_grad = True
    g_1d.requires_grad = True
    y_2d = llama3.rms(x_2d, g_1d, eps=1e-5)
    (y_2d * dy_2d).sum().backward()
    to_3d = lambda t: t.reshape(1, 16, 2, 64).permute(0, 2, 1, 3).reshape(1, 32, 64)
    # y_t has each 16x16 face transposed in-place
    y_t_ref = y_2d.reshape(1, 16, 2, 4, 16).permute(0, 2, 3, 4, 1).permute(0, 1, 3, 2, 4).reshape(1, 32, 64)
    dx_3d = to_3d(x_2d.grad)
    return to_3d(y_2d), y_t_ref, dx_3d, dx_3d + res_grad, g_1d.grad.reshape(2, 64)

  b_rms_dy = Buffer((1, 2, 4), f32)
  b_rms_x = Buffer((1, 2, 4), f32)
  b_rms_g = Buffer((2, 4), f32, face=1)
  b_rms_dg0 = Buffer((2, 4), f32, face=1)
  b_rms_res = Buffer((1, 2, 4), f32)
  res_rms = check(
    rms_vjp_impl, ref_rms_vjp, b_rms_dy, b_rms_x, b_rms_g, b_rms_dg0, b_rms_res,
    narrow=True, probe=True, samples=4,
  )
  assert res_rms.verdict in (EQUAL, PROBED_OK), f"rmsnorm failed: {res_rms.verdict}"
  print(f"  [PASS] rmsnorm_fwd (+save_transpose) + rmsnorm_bwd_dx (+add_out) + rmsnorm_bwd_dg ({res_rms.verdict}) vs llama3.rms.backward()", flush=True)

  # 3. 2D-multicast GEMM 4x4 fwd, residual, bwd_dx (T_b=True), sum2, sum3, bwd_dw (tilized_out + write_to) vs X @ W .backward()
  k_g_fwd = make_gemm_4x4(1, out_dtype=f32, has_residual=False, add_out=False, T_b=False, tilized_out=False, transposed_faces=False)
  k_g_dx = make_gemm_4x4(1, out_dtype=f32, has_residual=False, add_out=False, T_b=True, tilized_out=False, transposed_faces=False)
  k_g_dw = make_gemm_4x4(1, out_dtype=f32, has_residual=False, add_out=False, write_to=True, T_b=False, tilized_out=True, transposed_faces=False)
  k_g_res = make_gemm_4x4(1, out_dtype=f32, has_residual=True, add_out=False, T_b=False, tilized_out=False, transposed_faces=False)
  k_g_sum2 = make_gemm_4x4_sum2(1, out_dtype=f32)
  k_g_sum3 = make_gemm_4x4_sum3(1, out_dtype=f32)

  # mb=2, nb=1, kt=8, rm=2, rn=1, slab=4 -> M=128, K=128, N=64 (2 K-slabs!)
  b_a = Buffer((2, 4, 8), bf16)          # (mb=2, 4_m, kt=8) -> logical (2, 64, 128)
  b_w = Buffer((1, 8, 4), bf16)          # (nb=1, kt=8, 4_n) -> logical (1, 128, 64)
  b_dy_g = Buffer((2, 4, 8), bf16)       # (mb=2, 4_m, kt=8) -> logical (2, 64, 128)
  b_w_tb = Buffer((2, 1, 4, 4), bf16)    # (kt//4=2, nb=1, 4_k, 4_n) -> logical (2, 1, 64, 64)
  b_a_dw = Buffer((8, 2, 4), bf16)       # (kt=8, mb=2, 4_m) -> logical (8, 32, 64)
  b_dy_dw = Buffer((8, 1, 4), bf16)      # (kt=8, nb=1, 4_n) -> logical (8, 16, 64)
  b_res = Buffer((2, 4, 1, 4), f32)      # (mb=2, 4_m, nb=1, 4_n) -> logical (2, 4, 16, 64)

  g_kw = dict(mb=2, nb=1, kt=8, rm=2, rn=1, slab=4, folded=0, gc=1, gr=1, phases=3)
  res_gfwd = check(
    lambda a, w: k_g_fwd(a, w, **g_kw),
    lambda a, w: (a.cast(f32).reshape(128, 128) @ w.cast(f32)[0]).reshape(2, 4, 16, 64),
    b_a, b_w, narrow=True, probe=True, samples=2,
  )
  assert res_gfwd.verdict in (EQUAL, PROBED_OK)

  res_gres = check(
    lambda a, w, r: k_g_res(a, w, r, **g_kw),
    lambda a, w, r: (a.cast(f32).reshape(128, 128) @ w.cast(f32)[0]).reshape(2, 4, 16, 64) + r,
    b_a, b_w, b_res, narrow=True, probe=True, samples=2,
  )
  assert res_gres.verdict in (EQUAL, PROBED_OK)

  def ref_dx_tb(dy: Tensor, w_tb: Tensor):
    w_kn = w_tb[:, 0].cast(f32).permute(1, 0, 2).reshape(64, 128)
    x0 = Tensor.zeros(128, 64, dtype=f32)
    x0.requires_grad = True
    ((x0 @ w_kn) * dy.cast(f32).reshape(128, 128)).sum().backward()
    return x0.grad.reshape(2, 4, 16, 64)

  res_gdx = check(
    lambda dy, w_tb: k_g_dx(dy, w_tb, **g_kw),
    ref_dx_tb, b_dy_g, b_w_tb, narrow=True, probe=True, samples=2,
  )
  assert res_gdx.verdict in (EQUAL, PROBED_OK)

  def ref_dx_sum2(dy0: Tensor, w0: Tensor, dy1: Tensor, w1: Tensor):
    w0_kn = w0[:, 0].cast(f32).permute(1, 0, 2).reshape(64, 128)
    w1_kn = w1[:, 0].cast(f32).permute(1, 0, 2).reshape(64, 128)
    x0 = Tensor.zeros(128, 64, dtype=f32)
    x0.requires_grad = True
    (((x0 @ w0_kn) * dy0.cast(f32).reshape(128, 128)).sum() + ((x0 @ w1_kn) * dy1.cast(f32).reshape(128, 128)).sum()).backward()
    return x0.grad.reshape(2, 4, 16, 64)

  res_gsum2 = check(
    lambda d0, w0, d1, w1: k_g_sum2(d0, w0, d1, w1, mb=2, nb=1, kt0=8, kt1=8, rm=2, rn=1, slab=4, folded=0, gc=1, gr=1, phases=3),
    ref_dx_sum2,
    Buffer((2, 4, 8), bf16), Buffer((2, 1, 4, 4), bf16),
    Buffer((2, 4, 8), bf16), Buffer((2, 1, 4, 4), bf16),
    narrow=True, probe=True, samples=2,
  )
  assert res_gsum2.verdict in (EQUAL, PROBED_OK)

  def ref_dx_sum3(dy0: Tensor, w0: Tensor, dy1: Tensor, w1: Tensor, dy2: Tensor, w2: Tensor):
    w0_kn = w0[:, 0].cast(f32).permute(1, 0, 2).reshape(64, 128)
    w1_kn = w1[:, 0].cast(f32).permute(1, 0, 2).reshape(64, 64)
    w2_kn = w2[:, 0].cast(f32).permute(1, 0, 2).reshape(64, 64)
    x0 = Tensor.zeros(128, 64, dtype=f32)
    x0.requires_grad = True
    (
      ((x0 @ w0_kn) * dy0.cast(f32).reshape(128, 128)).sum()
      + ((x0 @ w1_kn) * dy1.cast(f32).reshape(128, 64)).sum()
      + ((x0 @ w2_kn) * dy2.cast(f32).reshape(128, 64)).sum()
    ).backward()
    return x0.grad.reshape(2, 4, 16, 64)

  res_gsum3 = check(
    lambda d0, w0, d1, w1, d2, w2: k_g_sum3(d0, w0, d1, w1, d2, w2, mb=2, nb=1, kt0=8, kt1=4, kt2=4, rm=2, rn=1, slab=4, folded=0, gc=1, gr=1, phases=3),
    ref_dx_sum3,
    Buffer((2, 4, 8), bf16), Buffer((2, 1, 4, 4), bf16),
    Buffer((2, 4, 4), bf16), Buffer((1, 1, 4, 4), bf16),
    Buffer((2, 4, 4), bf16), Buffer((1, 1, 4, 4), bf16),
    narrow=True, probe=True, samples=2,
  )
  assert res_gsum3.verdict in (EQUAL, PROBED_OK)

  def ref_dw_tilized(x_t: Tensor, dy_t: Tensor, _dw_slot: Tensor):
    xm = x_t.cast(f32).reshape(8, 2, 16, 64).permute(0, 2, 1, 3).reshape(128, 128)
    dym = dy_t.cast(f32).reshape(128, 64)
    w0 = Tensor.zeros(128, 64, dtype=f32)
    w0.requires_grad = True
    ((xm @ w0) * dym).sum().backward()
    return w0.grad.reshape(1, 2, 64, 64)

  res_gdw = check(
    lambda x_t, dy_t, dw_slot: k_g_dw(x_t, dy_t, dw_slot, **g_kw),
    ref_dw_tilized, b_a_dw, b_dy_dw, Buffer((1, 2, 4, 4), f32), narrow=True, probe=True, samples=2,
  )
  assert res_gdw.verdict in (EQUAL, PROBED_OK)
  print(
    f"  [PASS] gemm_4x4 fwd ({res_gfwd.verdict}), res ({res_gres.verdict}), bwd_dx ({res_gdx.verdict}), "
    f"sum2 ({res_gsum2.verdict}), sum3 ({res_gsum3.verdict}), bwd_dw ({res_gdw.verdict}) vs .backward()",
    flush=True,
  )

  # 4. RoPE fwd + bwd vs llama3.rope .backward()
  k_rp_f = make_rope(4, inverse=False, out_dtype=bf16)
  k_rp_b = make_rope(4, inverse=True, out_dtype=bf16)

  def rope_vjp_impl(dy, x, cos, sin):
    return k_rp_f(x, cos, sin), k_rp_b(dy, cos, sin)

  def ref_rope_vjp(dy: Tensor, x: Tensor, cos: Tensor, sin: Tensor):
    x_s = x.cast(f32).reshape(1, 2, 2, 2, 16, 16).permute(0, 1, 4, 2, 3, 5).reshape(1, 32, 2, 32)
    dy_s = dy.cast(f32).reshape(1, 2, 2, 2, 16, 16).permute(0, 1, 4, 2, 3, 5).reshape(1, 32, 2, 32)
    c_s = cos.reshape(2, 1, 16, 16).permute(0, 2, 1, 3).reshape(1, 32, 1, 16)
    s_s = sin.reshape(2, 1, 16, 16).permute(0, 2, 1, 3).reshape(1, 32, 1, 16)
    x_s.requires_grad = True
    y_s = llama3.rope(x_s, c_s, s_s)
    (y_s * dy_s).sum().backward()
    to_flat = lambda t: t.reshape(1, 2, 16, 2, 2, 16).permute(0, 1, 3, 4, 2, 5).reshape(4, 32, 16)
    return to_flat(y_s), to_flat(x_s.grad)

  b_rp_dy = Buffer((1, 2, 2, 2, 1), f32)
  b_rp_x = Buffer((1, 2, 2, 2, 1), bf16)
  b_rp_c = Buffer((2, 1), f32)
  b_rp_s = Buffer((2, 1), f32)
  res_rope = check(
    rope_vjp_impl, ref_rope_vjp,
    b_rp_dy, b_rp_x, b_rp_c, b_rp_s, narrow=True, probe=True, samples=4,
  )
  assert res_rope.verdict in (EQUAL, PROBED_OK), f"rope failed: {res_rope.verdict}"
  print(f"  [PASS] rope_fwd + rope_bwd ({res_rope.verdict}) vs llama3.rope.backward()", flush=True)

  # 5. Causal GQA attention fwd + bwd_dq + bwd_dkv vs llama3.causal_gqa .backward()
  k_af = make_attn_fwd(4, phases=3)
  k_adq = make_attn_bwd_dq(4, phases=3)
  k_adkv = make_attn_bwd_dkv(2, phases=3)

  def attn_vjp_impl(do, q, k, v):
    o, lse = k_af(q, k, v)
    dq, delta = k_adq(q, k, v, o, do, lse)
    dk, dv = k_adkv(q, k, v, do, lse, delta)
    return o, dq, dk, dv

  def ref_gqa_fwd(q: Tensor, k: Tensor, v: Tensor):
    qf = q.cast(f32).reshape(1, 2, 4, 16, 32).permute(0, 1, 3, 2, 4).reshape(1, 32, 4, 32)
    kf = k.cast(f32).reshape(1, 2, 2, 16, 32).permute(0, 1, 3, 2, 4).reshape(1, 32, 2, 32)
    vf = v.cast(f32).reshape(1, 2, 2, 16, 32).permute(0, 1, 3, 2, 4).reshape(1, 32, 2, 32)
    of = llama3.causal_gqa(qf, kf, vf)
    return of.reshape(1, 2, 16, 4, 32).permute(0, 1, 3, 2, 4).reshape(1, 2, 64, 32)

  b_do = Buffer((1, 2, 4, 2), bf16)
  b_q = Buffer((1, 2, 4, 2), bf16)
  b_k = Buffer((1, 2, 2, 2), bf16)
  b_v = Buffer((1, 2, 2, 2), bf16)
  res_attn = check(
    attn_vjp_impl, vjp_spec(ref_gqa_fwd, return_out=True),
    b_do, b_q, b_k, b_v, narrow=True, probe=True, samples=4,
  )
  assert res_attn.verdict in (EQUAL, PROBED_OK), f"causal GQA failed: {res_attn.verdict}"
  print(f"  [PASS] attn_fwd + attn_bwd_dq + attn_bwd_dkv ({res_attn.verdict}) vs llama3.causal_gqa.backward()", flush=True)

  # 6. SwiGLU fwd + bwd vs (silu(gate) * up) .backward()
  k_sw_f = make_swiglu_fwd(2)
  k_sw_b = make_swiglu_bwd(2)

  def swiglu_vjp_impl(dout, gate, up):
    out = k_sw_f(gate, up)
    dg, du, _ = k_sw_b(dout, gate, up)
    return out, dg, du

  def ref_swiglu_vjp(dout: Tensor, gate: Tensor, up: Tensor):
    gf, uf = gate.cast(f32), up.cast(f32)
    gf.requires_grad = True
    uf.requires_grad = True
    out = gf.silu() * uf
    (out * dout.cast(f32)).sum().backward()
    return out.reshape(32, 64), gf.grad.reshape(32, 64), uf.grad.reshape(32, 64)

  b_sw_d = Buffer((1, 2, 4), bf16)
  b_sw_g = Buffer((1, 2, 4), bf16)
  b_sw_u = Buffer((1, 2, 4), bf16)
  res_sw = check(
    swiglu_vjp_impl, ref_swiglu_vjp,
    b_sw_d, b_sw_g, b_sw_u, narrow=True, probe=True, samples=4,
  )
  assert res_sw.verdict in (EQUAL, PROBED_OK), f"swiglu failed: {res_sw.verdict}"
  print(f"  [PASS] swiglu_fwd + swiglu_bwd ({res_sw.verdict}) vs silu(g)*u .backward()", flush=True)

  # 7. Parallel Cross-Entropy (i32 targets!) vs llama3.loss(logits, targets) .backward()
  ct_ce, vs_ce, kc_ce = 2, 2, 4  # T=32 tokens, V=128 vocab (2 splits x 4 tiles)
  vt_ce = vs_ce * kc_ce
  k_cep = make_ce_stats_part(ct_ce * vs_ce)
  k_cem = make_ce_stats_merge(ct_ce)
  k_ced = make_ce_dlogits(ct_ce * vs_ce)

  def ce_impl(logits, targets, split_offs, k_offs):
    m_p, s_p, t_p = k_cep(logits, targets, split_offs, k_offs)
    lse, lpart = k_cem(m_p, s_p, t_p, ct=ct_ce, v_splits=vs_ce)
    loss_v = sum_loss(lpart)
    dlogits = k_ced(logits, targets, lse, split_offs, k_offs, total_tokens=ct_ce * 16)
    return loss_v, dlogits

  def ref_ce(logits: Tensor, targets: Tensor, _so: Tensor, _ko: Tensor):
    z = logits.cast(f32)
    z.requires_grad = True
    tgt_ids = targets[:, :, 0].reshape(ct_ce * 16)
    loss_val = llama3.loss(z, tgt_ids)
    loss_val.backward()
    # dlogits output Buffer((ct_ce * vs_ce, kc_ce), bf16) -> logical (ct_ce * vs_ce * 16, kc_ce * 16)
    dz = z.grad.reshape(ct_ce, 16, vs_ce, kc_ce * 16).permute(0, 2, 1, 3).reshape(ct_ce * vs_ce * 16, kc_ce * 16)
    return loss_val.reshape(1, 1, 1).expand(1, 1, 16), dz

  logits_np = rng.standard_normal((ct_ce * 16, vt_ce * 16)).astype(np.float32) * 0.5
  tgt_ids_np = rng.integers(0, vt_ce * 16, size=(ct_ce, 16, 1), dtype=np.int32)
  tgt_tile_np = np.broadcast_to(tgt_ids_np, (ct_ce, 16, 16)).copy()
  so_np = np.repeat((np.arange(vs_ce, dtype=np.float32) * (kc_ce * 16))[:, None, None], 16, axis=2)
  ko_np = (np.arange(kc_ce, dtype=np.float32)[:, None] * 16.0 + np.arange(16, dtype=np.float32)[None, :])[:, None, :]

  res_ce = check(
    ce_impl, ref_ce,
    Buffer((ct_ce, vt_ce), f32), Buffer((ct_ce,), i32), Buffer((vs_ce,), f32, face=1), Buffer((kc_ce,), f32, face=1),
    narrow=True, probe=True, samples=2, data=(logits_np, tgt_tile_np, so_np, ko_np),
  )
  assert res_ce.verdict in (EQUAL, PROBED_OK), f"cross-entropy failed: {res_ce.verdict}"
  print(f"  [PASS] ce_stats_part + ce_stats_merge + ce_dlogits + sum_loss ({res_ce.verdict}) vs llama3.loss.backward()", flush=True)

  # 8. In-place AdamW (adam_schedule + adamw_matrix with dram.update!) vs pure Tensor AdamW spec
  b1_t, b2_t, eps_t, wd_t, lr_t = 0.9, 0.95, 1e-8, 0.01, 1e-3
  k_opt_m = make_adamw(2, is_matrix=True, ddp=False, wd=wd_t)

  def adamw_impl(w, g, m, v, opt, wb):
    opt_new = adam_schedule(opt, b1=b1_t, b2=b2_t)
    return k_opt_m(w, g, m, v, opt_new, wb, b1=b1_t, b2=b2_t, eps=eps_t)

  def ref_adamw(w: Tensor, g: Tensor, m: Tensor, v: Tensor, opt: Tensor, _wb: Tensor):
    db1 = opt[0, 0, 0] * b1_t
    db2 = opt[0, 0, 1] * b2_t
    lr_v = opt[0, 0, 2]
    bc1 = 1.0 / (1.0 - db1)
    bc2 = 1.0 / (1.0 - db2)
    m_new = m * b1_t + g * (1.0 - b1_t)
    v_new = v * b2_t + g * g * (1.0 - b2_t)
    w_new = w * (1.0 - lr_v * wd_t) - (m_new * (lr_v * bc1)) / ((v_new * bc2).sqrt() + eps_t)
    return w_new, m_new, v_new, w_new

  opt0_np = np.zeros((1, 1, 16), np.float32)
  opt0_np[0, 0, 0], opt0_np[0, 0, 1], opt0_np[0, 0, 2] = 1.0, 1.0, lr_t
  adam_data = (
    rng.standard_normal((2, 16, 32)).astype(np.float32) * 0.3,
    rng.standard_normal((2, 16, 32)).astype(np.float32) * 0.2,
    rng.standard_normal((2, 16, 32)).astype(np.float32) * 0.1,
    rng.uniform(0.01, 1.0, size=(2, 16, 32)).astype(np.float32),
    opt0_np,
    rng.standard_normal((2, 16, 32)).astype(np.float32) * 0.3,
  )
  res_opt = check(
    adamw_impl, ref_adamw,
    Buffer((2, 1, 2), f32), Buffer((2, 1, 2), f32), Buffer((2, 1, 2), f32), Buffer((2, 1, 2), f32),
    Buffer((1,), f32, face=1), Buffer((2, 1, 2), bf16),
    narrow=True, probe=True, samples=2, data=adam_data,
  )
  assert res_opt.verdict in (EQUAL, PROBED_OK), f"adamw_matrix failed: {res_opt.verdict}"

  k_opt_n = make_adamw(2, is_matrix=False, ddp=False, wd=0.0)

  def adamw_norm_impl(w, g, m, v, opt):
    opt_new = adam_schedule(opt, b1=b1_t, b2=b2_t)
    return k_opt_n(w, g, m, v, opt_new, b1=b1_t, b2=b2_t, eps=eps_t)

  def ref_adamw_norm(w: Tensor, g: Tensor, m: Tensor, v: Tensor, opt: Tensor):
    db1 = opt[0, 0, 0] * b1_t
    db2 = opt[0, 0, 1] * b2_t
    lr_v = opt[0, 0, 2]
    bc1 = 1.0 / (1.0 - db1)
    bc2 = 1.0 / (1.0 - db2)
    m_new = m * b1_t + g * (1.0 - b1_t)
    v_new = v * b2_t + g * g * (1.0 - b2_t)
    w_new = w - (m_new * (lr_v * bc1)) / ((v_new * bc2).sqrt() + eps_t)
    return w_new, m_new, v_new

  norm_data = (
    rng.standard_normal((2, 1, 32)).astype(np.float32) * 0.3,
    rng.standard_normal((2, 1, 32)).astype(np.float32) * 0.2,
    rng.standard_normal((2, 1, 32)).astype(np.float32) * 0.1,
    rng.uniform(0.01, 1.0, size=(2, 1, 32)).astype(np.float32),
    opt0_np,
  )
  res_opt_n = check(
    adamw_norm_impl, ref_adamw_norm,
    Buffer((2, 1, 2), f32, face=1), Buffer((2, 1, 2), f32, face=1), Buffer((2, 1, 2), f32, face=1),
    Buffer((2, 1, 2), f32, face=1), Buffer((1,), f32, face=1),
    probe=True, samples=2, data=norm_data,
  )
  assert res_opt_n.verdict in (EQUAL, PROBED_OK), f"adamw_norm failed: {res_opt_n.verdict}"
  print(f"  [PASS] adam_schedule + adamw_matrix ({res_opt.verdict}) + adamw_norm ({res_opt_n.verdict}) (dram.update) vs AdamW spec", flush=True)

  print(f"\nALL OFFLINE EMIT & FORMAL AUTODIFF VERIFICATION CHECKS PASSED in {time.perf_counter() - t0:.2f}s!")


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
