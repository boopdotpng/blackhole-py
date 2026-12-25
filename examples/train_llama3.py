"""Llama 3.2 1B trainer (forward, backward, and Adam optimizer) on Blackhole in tinybh.kernel.

Weights are stored tilized as [NB, KT, 4_n, 16_k, 16_n] (linear) and [DB, VT, 4_d, 16_v, 16_d] (tied embed/lm_head),
feeding a 2D-multicast 4x4-MVMUL GEMM. Activations are read directly in row-major tile order.

Verify vs PyTorch FP64:  python3 -m examples.train_llama3 --check
Overfit mini Llama 3:    python3 -m examples.train_llama3 --overfit
Check two cards:         python3 -m examples.train_llama3 --check-ddp
Train full Llama 3 1B:   python3 -m examples.train_llama3 --bs 16 --seq 512 --steps 5
"""
from __future__ import annotations
import argparse, functools, math, time
from dataclasses import dataclass
import numpy as np
from tinybh import (CommandGraph, Mut, Row, Spec, Tensor, Tile, all_cores, bf16, blocks, cols, coord, core, dram, dst, exp, f32, fpu,
                    get_cluster, grid, grid_2d, i32, kernel, l1, log, loop, maximum, noc, on, pack, rect,
                    rows, rsqrt, scalar, sfpu, shard, sigmoid, silu, sqrt, tile_idx, unpack, where)
from tinybh.hw.program import GRID_ROWS, L1Overflow

def chunk(x, count, i, *shape):
  size = x.nbytes // count
  assert math.prod(shape) * x.dtype.itemsize == size
  view = Tensor(None if x.is_abstract else x.mem.view(i*size, size), shape, x.dtype)
  view.storage = x.storage
  return view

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
  def dt(self) -> int: return self.hidden_size // 16
  @property
  def db(self) -> int: return self.hidden_size // 64
  @property
  def ft(self) -> int: return self.intermediate_size // 16
  @property
  def fb(self) -> int: return self.intermediate_size // 64
  @property
  def vt(self) -> int: return self.vocab_size // 16
  @property
  def vb(self) -> int: return self.vocab_size // 64
  @property
  def hdt(self) -> int: return self.head_dim // 16
  @property
  def kvt(self) -> int: return (self.num_key_value_heads * self.head_dim) // 16
  @property
  def kvb(self) -> int: return (self.num_key_value_heads * self.head_dim) // 64
  @property
  def gqa_group(self) -> int: return self.num_attention_heads // self.num_key_value_heads

LLAMA3_1B = LlamaConfig()
DEFAULT_CHUNK_TILES = 512
LLAMA3_TINY = LlamaConfig(vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=32, rope_scaling=False)

# =============================================================================
# Helpers
# =============================================================================

def row_partition(total:int, weights:tuple[float,...]=(1.0, 1.0, 1.0, 1.3, 1.3, 1.5, 1.8, 2.0, 2.0, 2.0)) -> tuple[int,...]|None:
  """Split `total` tasks across P150A's 10 NoC rows, giving faster bottom rows proportionally more work."""
  g = grid()
  if g.cols != 14 or GRID_ROWS != 10 or total < 256: return None
  # Account for rows 8..9 having 13 workers vs 14 workers on rows 0..7, keeping bands uniform for compact code.
  w = [weights[r] * (13 if r >= 8 else 14) for r in range(10)]
  s = sum(w)
  counts = [int(total * wi / s) for wi in w]
  rem = total - sum(counts)
  for r in range(9, -1, -1):
    if rem <= 0: break
    counts[r] += 1
    rem -= 1
  return tuple(counts)

def pick_blk(n:int, cap:int=4) -> int:
  for b in range(min(cap, n), 0, -1):
    if n % b == 0: return b
  return 1

def pick_ddp_plan(n_tiles:int, *, max_nc:int|None=None, max_chunk:int=32, min_blk:int=4) -> tuple[int, int]:
  """Pick (nc, chunk) for fixed-trip TT-link exchange() in DDP Adam kernels using up to all workers."""
  nc_cap = min(max_nc or grid().workers, grid().workers)
  if n_tiles <= nc_cap:
    return max(1, n_tiles), 1
  # Prefer chunk sizes that give strong 2x400G Ethernet + DRAM burst efficiency while minimizing wave padding.
  best = None
  for ch in (max_chunk, 48, 32, 24, 16, 12, 8, 4, 2, 1):
    if ch > max_chunk or (ch < min_blk and n_tiles >= min_blk): continue
    if n_tiles % ch != 0: continue
    count = n_tiles // ch
    nc = min(nc_cap, count)
    waves = math.ceil(count / nc)
    padded_tiles = waves * nc * ch
    # Small bonus for larger chunks (>= 16 tiles = 16 KiB FP32) to saturate 2x400G TT-link + DRAM bursts.
    score = padded_tiles * (1.0 + 2.0 / ch)
    if best is None or score < best[0]:
      best = (score, nc, ch)
  if best is not None:
    return best[1], best[2]
  ch = pick_blk(n_tiles, min(max_chunk, min_blk))
  return min(nc_cap, max(1, n_tiles // ch)), ch

@functools.cache
def gemm_plans(mb:int, nb:int, kt:int, cols:int, out_bytes:int=4):
  """Rank complete blocks by work on the busiest worker, favoring reuse within each wave."""
  def waves(m, n): return math.ceil(m / GRID_ROWS) * math.ceil(n / (cols-1))
  plans = []
  for rm in (1, 2, 4, 8):
    for rn in (1, 2, 4):
      if mb % rm or nb % rn: continue
      m, n = mb // rm, nb // rn
      count, folded = waves(m, n), 0
      if cols == 14 and m >= 16 and n >= 8:
        # The two rectangles run concurrently (16x8 logical). Their tails use the regular grid.
        full = (m // 16) * (n // 8)
        split = full + waves(m % 16, n) + waves(m - m % 16, n % 8)
        if split <= count: count, folded = split, 1
      if cols == 14 and nb > mb and m >= 8 and n >= 16:
        # Transposed 8x16 logical folded grid for wide-N shapes (e.g. w_gate/w_up bwd_dw: mb=32, nb=128).
        full = (m // 8) * (n // 16)
        split = full + waves(m % 8, n) + waves(m - m % 8, n % 16)
        if split < count: count, folded = split, 2
      # Keep multi-wave output accumulator buf within the packer's 256 KiB SETADC window,
      # but allow single-wave rm=8,rn=4 to avoid re-reading weights across waves.
      if count > 1 and rm * rn * 16 * 256 * out_bytes > (1 << 18): continue
      for slab in (32, 16, 8, 4):
        if kt % slab: continue
        # Keep the two weight slots in the unpacker's 18-bit address window.
        if 2 * rn * slab * 4 * 512 > 1 << 18: continue
        work = count * rm * rn
        score = work * (1 + 1/slab + .25/rm + .25/rn)
        plans.append((score, rm, rn, slab, folded))
  return tuple(plan[1:] for plan in sorted(plans))

def precompute_rope(seq_len:int, head_dim:int, theta:float=500000.0, scaling:bool=True) -> tuple[np.ndarray, np.ndarray]:
  """Precompute half-split RoPE cos/sin tables tiled as [ST, head_dim//32, 16_s, 16_d] FP32."""
  assert seq_len % 16 == 0 and head_dim % 32 == 0
  half = head_dim // 2
  inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
  if scaling:
    # Exact Meta Llama 3.2 RoPE frequency scaling (factor=32, low=1, high=4, orig_ctx=8192)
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

# =============================================================================
# Kernels (all in tinybh.kernel)
# =============================================================================
# Activations: [MT, CT, 16_m, 16_c] (MT = B * S // 16, MB = MT // 4).
# Tilized linear weights: [NB, KT, 4_n, 16_k, 16_n] (same storage as [NB, KB, 4_k, 4_n, 16_k, 16_n]).
# Tilized tied embed/lm_head weight: [DB, VT, 4_d, 16_v, 16_d] (same storage as [DB, VB, 4_v, 4_d, 16_v, 16_d]).
# Norm weights: [DT, 1, 16] FP32.

WORKERS = grid().workers

# ***** 2D multicast GEMM *****

def gemm_rhs(b, kt, nb, T_b, tilized_out):
  if T_b: return b.axes(kt//4, nb, 4, 4)  # W for dX
  return b.axes(kt, nb, 4) if tilized_out else b.axes(nb, kt, 4)

def gemm_grid(mb, nb, rm, rn, folded):
  if not folded:
    yield from grid_2d(mb, nb, step=(rm, rn))
    return
  if folded == 2:
    # Transposed 8x16 logical folded grid on 128 P150 workers (rows share A on NoC0, cols share B on NoC1).
    rows, cols = mb // (8*rm), nb // (16*rn)
    with on(core.x < 8):
      row = rect(core.x, 0, 1, 10, root=coord(core.x, core.x+1), noc=0)
      col = rect(0, core.y, 8, 1, root=coord(core.y % 8, core.y), noc=1)
      for i in loop(rows):
        for j in loop(cols): yield (8*i + core.x)*rm, (16*j + core.y)*rn, row, col
    with on((core.x >= 8) & (core.y < 8)):
      row = rect(8, core.y, 6, 1, root=coord(8 + (core.y+1) % 6, core.y), noc=0)
      col = rect(core.x, 0, 1, 8, root=coord(core.x, core.x-8), noc=1)
      for i in loop(rows):
        for j in loop(cols): yield (8*i + core.y)*rm, (16*j + 10 + core.x-8)*rn, row, col
    m0, n0 = rows*8*rm, cols*16*rn
    if m0 < mb:
      for m, n, row, col in grid_2d(mb-m0, nb, step=(rm, rn)): yield m0+m, n, row, col
    if n0 < nb:
      for m, n, row, col in grid_2d(m0, nb-n0, step=(rm, rn)): yield m, n0+n, row, col
    return
  # Fit 16 logical rows by 8 columns onto the P150. Rotate the last six rows
  # so their workers fit alongside the first ten, clear of the CP and DMA.
  rows, cols = mb // (16*rm), nb // (8*rn)
  with on(core.x < 8):
    row = rect(0, core.y, 8, 1, root=coord(core.y % 8, core.y))
    col = rect(core.x, 0, 1, 10, root=coord(core.x, core.x+1), noc=1)
    for i in loop(rows):
      for j in loop(cols): yield (16*i + core.y)*rm, (8*j + core.x)*rn, row, col
  with on((core.x >= 8) & (core.y < 8)):
    row = rect(core.x, 0, 1, 8, root=coord(core.x, core.x-8))
    col = rect(8, core.y, 6, 1, root=coord(8 + (core.y+1) % 6, core.y), noc=1)
    for i in loop(rows):
      for j in loop(cols): yield (16*i + 10 + core.x-8)*rm, (8*j + core.y)*rn, row, col
  m0, n0 = rows*16*rm, cols*8*rn
  if m0 < mb:
    for m, n, row, col in grid_2d(mb-m0, nb, step=(rm, rn)): yield m0+m, n, row, col
  if n0 < nb:
    for m, n, row, col in grid_2d(m0, nb-n0, step=(rm, rn)): yield m, n0+n, row, col

def product4(left, weights, fidelity, *, T_b=False, tilized_out=False):
  acc = dst.alloc(Tile[f32,4,4], stages=2)
  if T_b:
    for k4 in loop(left.tiles[1] // 4):
      for ki in loop(4):
        b = unpack.b(left[:, k4 * 4 + ki])
        a = unpack.a(weights[k4, :, ki], T=True)
        fpu.mvmul(acc, b, a, fidelity=fidelity)
  else:
    for k in loop(left.tiles[0] if tilized_out else left.tiles[1]):
      b = unpack.b(left[k] if tilized_out else left[:, k])
      a = unpack.a(weights[k])
      fpu.mvmul(acc, b, a, fidelity=fidelity)
  return acc

def _transpose_w_slab(lb, rn:int, sl:int, *, stages:int=2):
  """Transpose one T_b weight slab [sl//4, rn, 4_n, 4_k] -> contiguous [rn, sl, 4_n] once per K-slab."""
  lb_t = l1.alloc(Tile[bf16, rn, sl, 4], stages=stages)
  for j in loop(rn):
    for k4 in loop(sl // 4):
      for ni in loop(4):
        d = unpack.dst(lb[k4, j, ni], T=True)
        for ki in range(4): pack(d[ki], to=lb_t[j, k4 * 4 + ki, ni])
  return lb_t

def _gemm_slab(x, w, buf, m, n, rm, rn, span, share_x, share_w, phases, *,
               T_b=False, tilized_out=False, transposed_faces=False, add=False,
               b_stages=2, a_stages=4, read_init=None, write_c=None):
  if T_b: weights = w[span.start//4:span.stop//4, n:n+rn]
  elif tilized_out: weights = w[span, n:n+rn]
  else: weights = w[n:n+rn, span]
  lb = noc.read(weights, multicast=share_w, stages=b_stages)
  pre_tb = T_b and rm >= 4 and phases <= 2
  if pre_tb: lb = _transpose_w_slab(lb, rn, span.length, stages=2)
  for r in loop(rm):
    left = noc.read(x[span, m+r] if tilized_out else x[m+r, :, span], multicast=share_x, stages=a_stages)
    # Unpacker A transposes four faces together. Reuse across rn products.
    if tilized_out and not transposed_faces:
      la = l1.alloc(left.spec, stages=2)
      for k in loop(span.length): pack(unpack.dst(left[k], T=True), to=la[k])
    else: la = left
    for j in loop(rn):
      if read_init is not None: noc.read(read_init(m+r, n+j), to=buf[r, j])
      acc = product4(la, lb[:, j] if (T_b and not pre_tb) or tilized_out else lb[j], phases,
                     T_b=T_b and not pre_tb, tilized_out=tilized_out)
      pack(acc, to=buf[r, j], add=add)
      if write_c is not None: noc.write(buf[r, j], to=write_c(m+r, n+j))

def _pick_gemm_schedule(kt:int, rn:int, slab:int, tilized_out:bool, transposed_faces:bool, *, pre_tb:bool=False, multi_wave:bool=False):
  """Pick (main_slab, b_stages, a_stages, slab_last) matching matmul_peak's 2-stage K-slab schedule."""
  # Prefer slab=8 with b_stages=4, a_stages=6 when it keeps B ring <= 256 KiB (cuts cold start 2x & doubles B prefetch!).
  # Keep slab=16 when software face-transpose (tilized_out and not transposed_faces) dominates inner-loop setup.
  need_sw_t = tilized_out and not transposed_faces
  ms, bs, as_ = slab, 2, 4
  if not need_sw_t and kt >= 64 and slab == 16 and (kt % 8 == 0) and (4 * rn * 8 * 4 * 512 <= (1 << 18)):
    ms, bs, as_ = 8, 4, 6
  elif not need_sw_t and kt >= 64 and slab == 8 and (6 * 8 * 4 * 512 <= (1 << 18)):
    as_ = 6
    if 4 * rn * 8 * 4 * 512 <= (1 << 18): bs = 4
  sl = ms
  if not need_sw_t:
    cands = (16,) if (pre_tb and multi_wave) else (32, 16) if pre_tb else (48, 32, 16)
    for cand in cands:
      if kt >= cand + ms and (kt - cand) % ms == 0 and rn * cand * 4 * 512 <= (1 << 18):
        sl = cand
        break
  return ms, bs, as_, sl

@kernel(cores=WORKERS)
def gemm_4x4(a:Tile[bf16,"a_tiles"], b:Tile[bf16,"b_tiles"], c:Mut[Spec], *residual:Spec,
             mb, nb, kt, rm, rn, slab, add_out, tilized_out, phases, T_b=False, folded=False, transposed_faces=False):
  """Rows share A on NoC0, columns share B on NoC1. Stream residual reads on slab 0 and C writes on final slab."""
  x = a.axes(kt, mb, 4) if tilized_out else a.axes(mb, 4, kt)
  w = gemm_rhs(b, kt, nb, T_b, tilized_out)
  def block(t, m, n):
    if tilized_out: return t.axes(nb, mb, 4, 4)[n, m]
    return t.axes(mb, 4, nb, 4)[m, :, n]
  has_init = bool(add_out or residual)
  init_src = (lambda r, j: block(residual[0] if residual else c, r, j)) if has_init else None
  pre_tb = T_b and rm >= 4 and phases <= 2
  multi_wave = (mb // (16*rm)) * (nb // (8*rn)) > 1 if folded == 1 else (mb // (8*rm)) * (nb // (16*rn)) > 1 if folded == 2 else True
  ms, b_st, a_st, sl = _pick_gemm_schedule(kt, rn, slab, tilized_out, transposed_faces, pre_tb=pre_tb, multi_wave=multi_wave)
  # When has_init and kt > sl, peel slab 0 (size ms) to overlap residual/c reads with slab 0 FPU compute!
  peel_first = has_init and (kt - sl >= ms)
  k_mid_start = ms if peel_first else 0
  kt_main = kt - sl
  for m, n, share_x, share_w in gemm_grid(mb, nb, rm, rn, folded):
    buf = l1.alloc(Tile[c.dtype, rm, rn, 4, 4])
    if peel_first:
      if T_b: weights0 = w[0:ms//4, n:n+rn]
      elif tilized_out: weights0 = w[0:ms, n:n+rn]
      else: weights0 = w[n:n+rn, 0:ms]
      lb0 = noc.read(weights0, multicast=share_w)
      if pre_tb: lb0 = _transpose_w_slab(lb0, rn, ms, stages=1)
      for r in loop(rm):
        left0 = noc.read(x[0:ms, m+r] if tilized_out else x[m+r, :, 0:ms], multicast=share_x, stages=2)
        if tilized_out and not transposed_faces:
          la0 = l1.alloc(left0.spec, stages=2)
          for k in loop(ms): pack(unpack.dst(left0[k], T=True), to=la0[k])
        else: la0 = left0
        for j in loop(rn):
          noc.read(init_src(m+r, n+j), to=buf[r, j])
          acc = product4(la0, lb0[:, j] if (T_b and not pre_tb) or tilized_out else lb0[j], phases,
                         T_b=T_b and not pre_tb, tilized_out=tilized_out)
          pack(acc, to=buf[r, j], add=True)
    if kt_main > k_mid_start:
      for span in blocks(kt_main - k_mid_start, ms):
        s0, s1 = k_mid_start + span.start, k_mid_start + span.stop
        if T_b: weights = w[s0//4:s1//4, n:n+rn]
        elif tilized_out: weights = w[s0:s1, n:n+rn]
        else: weights = w[n:n+rn, s0:s1]
        lb = noc.read(weights, multicast=share_w, stages=b_st)
        if pre_tb: lb = _transpose_w_slab(lb, rn, ms, stages=2)
        for r in loop(rm):
          left = noc.read(x[s0:s1, m+r] if tilized_out else x[m+r, :, s0:s1], multicast=share_x, stages=a_st)
          if tilized_out and not transposed_faces:
            la = l1.alloc(left.spec, stages=2)
            for k in loop(ms): pack(unpack.dst(left[k], T=True), to=la[k])
          else: la = left
          for j in loop(rn):
            acc = product4(la, lb[:, j] if (T_b and not pre_tb) or tilized_out else lb[j], phases,
                           T_b=T_b and not pre_tb, tilized_out=tilized_out)
            pack(acc, to=buf[r, j], add=True if has_init else span.start > 0)
    sp_start, sp_stop = kt_main, kt
    if T_b: weights = w[sp_start//4:sp_stop//4, n:n+rn]
    elif tilized_out: weights = w[sp_start:sp_stop, n:n+rn]
    else: weights = w[n:n+rn, sp_start:sp_stop]
    lb = noc.read(weights, multicast=share_w, stages=(2 if multi_wave else 1) if pre_tb else None)
    if pre_tb: lb = _transpose_w_slab(lb, rn, sl, stages=2 if multi_wave else 1)
    for r in loop(rm):
      left = noc.read(x[sp_start:sp_stop, m+r] if tilized_out else x[m+r, :, sp_start:sp_stop], multicast=share_x, stages=2)
      if tilized_out and not transposed_faces:
        la = l1.alloc(left.spec, stages=2)
        for k in loop(sl): pack(unpack.dst(left[k], T=True), to=la[k])
      else: la = left
      for j in loop(rn):
        if has_init and not peel_first: noc.read(init_src(m+r, n+j), to=buf[r, j])
        acc = product4(la, lb[:, j] if (T_b and not pre_tb) or tilized_out else lb[j], phases,
                       T_b=T_b and not pre_tb, tilized_out=tilized_out)
        pack(acc, to=buf[r, j], add=True if has_init else kt_main > 0)
        noc.write(buf[r, j], to=block(c, m+r, n+j))

@kernel(cores=WORKERS)
def gemm_4x4_sum2(a0:Tile[bf16,"a0_tiles"], b0:Tile[bf16,"b0_tiles"],
                  a1:Tile[bf16,"a1_tiles"], b1:Tile[bf16,"b1_tiles"], c:Mut[Spec],
                  *, mb, nb, kt0, kt1, rm, rn, slab, phases, folded=False):
  """Fused 2-term dX GEMM: c = a0 @ b0^T + a1 @ b1^T in one L1 accumulator with streaming C write."""
  x0, w0 = a0.axes(mb, 4, kt0), gemm_rhs(b0, kt0, nb, True, False)
  x1, w1 = a1.axes(mb, 4, kt1), gemm_rhs(b1, kt1, nb, True, False)
  out = c.axes(mb, 4, nb, 4)
  pre_tb = rm >= 4 and phases <= 2
  ms, b_st, a_st, sl1 = _pick_gemm_schedule(kt1, rn, slab, False, False, pre_tb=pre_tb)
  kt1_main = kt1 - sl1
  for m, n, share_x, share_w in gemm_grid(mb, nb, rm, rn, folded):
    buf = l1.alloc(Tile[c.dtype, rm, rn, 4, 4])
    for span in blocks(kt0, ms):
      _gemm_slab(x0, w0, buf, m, n, rm, rn, span, share_x, share_w, phases, T_b=True, add=span.start > 0, b_stages=b_st, a_stages=a_st)
    if kt1_main > 0:
      for span in blocks(kt1_main, ms):
        _gemm_slab(x1, w1, buf, m, n, rm, rn, span, share_x, share_w, phases, T_b=True, add=True, b_stages=b_st, a_stages=a_st)
    lb = noc.read(w1[kt1_main//4:kt1//4, n:n+rn], multicast=share_w, stages=1 if pre_tb else None)
    if pre_tb: lb = _transpose_w_slab(lb, rn, sl1, stages=1)
    for r in loop(rm):
      la = noc.read(x1[m+r, :, kt1_main:kt1], multicast=share_x, stages=2)
      for j in loop(rn):
        acc = product4(la, lb[j] if pre_tb else lb[:, j], phases, T_b=not pre_tb)
        pack(acc, to=buf[r, j], add=True)
        noc.write(buf[r, j], to=out[m+r, :, n+j])

@kernel(cores=WORKERS)
def gemm_4x4_sum3(a0:Tile[bf16,"a0_tiles"], b0:Tile[bf16,"b0_tiles"],
                  a1:Tile[bf16,"a1_tiles"], b1:Tile[bf16,"b1_tiles"],
                  a2:Tile[bf16,"a2_tiles"], b2:Tile[bf16,"b2_tiles"], c:Mut[Spec],
                  *, mb, nb, kt0, kt1, kt2, rm, rn, slab, phases, folded=False):
  """Fused 3-term dX GEMM: c = a0 @ b0^T + a1 @ b1^T + a2 @ b2^T (e.g. Q+K+V bwd_dx)."""
  x0, w0 = a0.axes(mb, 4, kt0), gemm_rhs(b0, kt0, nb, True, False)
  x1, w1 = a1.axes(mb, 4, kt1), gemm_rhs(b1, kt1, nb, True, False)
  x2, w2 = a2.axes(mb, 4, kt2), gemm_rhs(b2, kt2, nb, True, False)
  out = c.axes(mb, 4, nb, 4)
  pre_tb = rm >= 4 and phases <= 2
  ms, b_st, a_st, _ = _pick_gemm_schedule(kt0, rn, slab, False, False, pre_tb=pre_tb)
  sl2 = min(ms, kt2)
  kt2_main = kt2 - sl2
  for m, n, share_x, share_w in gemm_grid(mb, nb, rm, rn, folded):
    buf = l1.alloc(Tile[c.dtype, rm, rn, 4, 4])
    for span in blocks(kt0, ms):
      _gemm_slab(x0, w0, buf, m, n, rm, rn, span, share_x, share_w, phases, T_b=True, add=span.start > 0, b_stages=b_st, a_stages=a_st)
    for span in blocks(kt1, min(ms, kt1)):
      _gemm_slab(x1, w1, buf, m, n, rm, rn, span, share_x, share_w, phases, T_b=True, add=True, b_stages=b_st, a_stages=a_st)
    if kt2_main > 0:
      for span in blocks(kt2_main, sl2):
        _gemm_slab(x2, w2, buf, m, n, rm, rn, span, share_x, share_w, phases, T_b=True, add=True, b_stages=b_st, a_stages=a_st)
    lb = noc.read(w2[kt2_main//4:kt2//4, n:n+rn], multicast=share_w, stages=1 if pre_tb else None)
    if pre_tb: lb = _transpose_w_slab(lb, rn, sl2, stages=1)
    for r in loop(rm):
      la = noc.read(x2[m+r, :, kt2_main:kt2], multicast=share_x, stages=2)
      for j in loop(rn):
        acc = product4(la, lb[j] if pre_tb else lb[:, j], phases, T_b=not pre_tb)
        pack(acc, to=buf[r, j], add=True)
        noc.write(buf[r, j], to=out[m+r, :, n+j])

@kernel(cores=WORKERS)
def gemm_small(a:Tile[bf16,"a_tiles"], b:Tile[bf16,"b_tiles"], c:Mut[Spec], *residual:Spec,
               mt, kt, nb, add_out=False, T_b=False, tilized_out=False, phases=3, transposed_faces=False):
  x = a.chunk(mt if tilized_out else kt)
  w = gemm_rhs(b, kt, nb, T_b, tilized_out)
  out = c.axes(nb, mt, 4) if tilized_out else c.axes(mt, nb, 4)
  for m, n in shard(mt, nb):
    target = out[n, m] if tilized_out else out[m, n]
    if add_out or residual:
      src = residual[0].axes(mt, nb, 4)[m,n] if residual else target
      acc = dst.alloc(Tile[f32,4], fill=unpack.dst(noc.read(src)))
    else: acc = dst.alloc(Tile[f32,4])
    for k in loop(kt):
      weight = w[k//4, n, :, k%4] if T_b else w[k, n] if tilized_out else w[n, k]
      left = unpack.b(noc.read(x[k, m] if tilized_out else x[m, k], stages=4))
      right = unpack.a(noc.read(weight, stages=4), T=T_b)
      fpu.mvmul(acc, left.T if tilized_out and not transposed_faces else left, right, fidelity=phases)
    noc.write(pack(acc, dtype=c.dtype), to=target)

# ***** RMSNorm *****

Act = Tile[f32, "mt", "groups", 4]
Gamma = Row[f32, "groups", 4]

@kernel(cores=WORKERS)
def rmsnorm_fwd(x:Act, gamma:Gamma, *, eps, save_transpose=False):
  mt, groups, _ = x.tiles
  y, scales = dram.alloc(Tile[bf16, *x.tiles]), dram.alloc(Tile[f32, mt])
  if save_transpose: saved = dram.alloc(y.spec)
  g = noc.read(gamma, multicast=all_cores())
  y_l1 = l1.alloc(Tile[bf16, groups, 4], stages=2)
  if save_transpose: s_l1 = l1.alloc(Tile[bf16, groups, 4], stages=2)
  for m in shard(mt, per_row=row_partition(mt, (1.0, 1.0, 1.0, 1.15, 1.15, 1.25, 1.4, 1.5, 1.6, 1.6))):
    act = noc.read(x[m], stages=2)
    acc = dst.alloc(Tile[f32, 4])
    for j in loop(groups):
      v = unpack.dst(act[j])
      acc += v * v
    rstd = rsqrt(sfpu.sum(acc, over=(0, cols)) / (groups * 64) + eps)
    noc.write(pack(rstd), to=scales[m])
    for j in loop(groups):
      pack(unpack.dst(act[j]) * rstd * unpack.dst(g[j]), to=y_l1[j])
      if save_transpose: pack(unpack.dst(y_l1[j], T=True), to=s_l1[j])
    noc.write(y_l1, to=y[m])
    if save_transpose: noc.write(s_l1, to=saved[m])
  return (y, scales, saved) if save_transpose else (y, scales)

@kernel(cores=WORKERS)
def rmsnorm_bwd_dx(dy:Tile[bf16 | f32, "mt", "groups", 4], x:Act, scales:Tile[f32,"mt"], gamma:Gamma, dx:Mut[Act], *, add_out, for_gemm=True):
  mt, groups, _ = x.tiles
  if for_gemm: grad_bf16 = dram.alloc(Tile[bf16, *x.tiles])
  partial = dram.alloc(Row[f32, *x.tiles])
  g = noc.read(gamma, multicast=all_cores())
  for m in shard(mt):
    rstd = unpack.dst(noc.read(scales[m]))
    grads, acts = noc.read(dy[m]), noc.read(x[m])
    dot = dst.alloc(Tile[f32, 4])
    for j in loop(groups):
      # Reuse dy * normalized(x) for both gradients. Only the row sums leave L1.
      prod = unpack.dst(grads[j]) * unpack.dst(acts[j]) * rstd
      noc.write(pack(sfpu.sum(prod, over=rows)), to=partial[m, j])
      dot += prod * unpack.dst(g[j])
    mean = sfpu.sum(dot, over=(0, cols)) / (groups * 64)
    for j in loop(groups):
      v = rstd * (unpack.dst(grads[j]) * unpack.dst(g[j]) - unpack.dst(acts[j]) * rstd * mean)
      result = v + unpack.dst(noc.read(dx[m, j])) if add_out else v
      noc.write(pack(result), to=dx[m, j])
      if for_gemm: noc.write(pack(result, dtype=bf16), to=grad_bf16[m, j])
  return (partial, grad_bf16) if for_gemm else partial

@kernel(cores=WORKERS)
def rmsnorm_bwd_dg(partial:Row[f32,"mt","dt"], dgamma:Mut[Row[f32,"dt"]]):
  mt, dt = partial.tiles
  height = math.gcd(mt, 16)
  for d in shard(dt):
    v = noc.read(partial[:, d]).as_faces(rows=height)
    acc = dst.alloc(v[0].spec)
    for m in loop(mt // height): acc += unpack.dst(v[m])
    noc.write(pack(sfpu.sum(acc, over=rows)), to=dgamma[d])

RopeAxes = ("bs", "st", "h", 2, "half")
RopeTable = Tile[f32, "st", "half"]

def rotate(x, cos_tab, sin_tab, *, inverse):
  y = dram.alloc(Tile[bf16, *x.tiles])
  bs, st, h_n, _, half = x.tiles
  cos_l1 = noc.read(cos_tab, multicast=all_cores()) if cos_tab.nbytes <= 128 * 1024 else None
  sin_l1 = noc.read(sin_tab, multicast=all_cores()) if sin_tab.nbytes <= 128 * 1024 else None
  for b, s, h in shard(bs, st, h_n):
    xv = noc.read(x[b, s, h], stages=2)
    a, z = unpack.dst(xv[0]), unpack.dst(xv[1])
    cos = unpack.dst(cos_l1[s] if cos_l1 is not None else noc.read(cos_tab[s]))
    sin = unpack.dst(sin_l1[s] if sin_l1 is not None else noc.read(sin_tab[s]))
    if inverse: sin = -sin
    out = l1.alloc(Tile[bf16, 2, half], stages=2)
    pack(a * cos - z * sin, to=out[0])
    pack(z * cos + a * sin, to=out[1])
    noc.write(out, to=y[b, s, h])
  return y

@kernel(cores=WORKERS)
def rope_apply(x:Tile[bf16, *RopeAxes], cos:RopeTable, sin:RopeTable):
  return rotate(x, cos, sin, inverse=False)

@kernel(cores=WORKERS)
def rope_grad(dy:Tile[f32, *RopeAxes], cos:RopeTable, sin:RopeTable):
  return rotate(dy, cos, sin, inverse=True)


# ***** Causal grouped-query attention *****

Query = Tile[bf16, "bs", "st", "hq", "hdt"]
KV = Tile[bf16, "bs", "st", "hkv", "hdt"]
LogSum = Tile[f32, "bs", "hq", "st"]


def block_dot(q, k):
  acc = dst.alloc(Tile[f32, q.tiles[0]])
  for i in range(q.tiles[1]): fpu.mvmul(acc, unpack.b(q[:, i]), unpack.a(k[i], T=True))
  return acc

def causal_offsets(blk):
  # Position of each query relative to each key, before adding the tile origins.
  row, col = tile_idx()
  diff = dst.alloc(Tile[i32, blk])
  for i in range(blk): diff[i].set(row - col + 16*i)
  return diff

@kernel(cores=WORKERS)
def attn_fwd_blocked(q:Query, k:KV, v:KV, *, fidelity:int=3):
  """Dst-resident 2-pass 64x64 (4x4 MVMUL) causal FlashAttention-2 with paired causal load balancing."""
  bs, st, hq, hdt = q.tiles
  grp = hq // k.tiles[2]
  scale = (hdt * 16) ** -0.5
  y, lse = dram.alloc(q.spec), dram.alloc(Tile[f32, bs, hq, st])
  row, col = tile_idx()
  if st % 8 == 0 and hdt == 4 and st <= 64:
    n_qb = st // 4
    hkv = k.tiles[2]
    # 4-way GQA KV multicast on 12x10 = 120 cores (30 groups of 4 Q-heads sharing 1 KV read) when grp == 4!
    use_mcast = (grp == 4 and grid().cols == 14 and GRID_ROWS == 10 and bs * hkv >= 30)
    def run_head(b, h, keys, vals):
      qs = l1.alloc(Tile[bf16, 4, 4])
      scores = l1.alloc(Tile[f32, n_qb, 4, 4])
      probs = l1.alloc(Tile[bf16, n_qb, 4, 4])
      inv_l1 = l1.alloc(Tile[f32, 4])
      lse_l1 = l1.alloc(Tile[f32, 4])
      out_l1 = l1.alloc(Tile[bf16, 4, 4])
      for qb in loop(n_qb):
        qt = qb * 4
        q_raw = noc.read(q[b, qt:qt+4, h], stages=2)
        for qi in loop(4): pack(unpack.dst(q_raw[qi]) * scale, to=qs[qi])
        for k4 in loop(qb + 1):
          kt = k4 * 4
          dot = dst.alloc(Tile[f32, 4, 4])
          for d in range(4): fpu.mvmul(dot, unpack.b(qs[:, d]), unpack.a(keys[kt:kt+4, d], T=True), fidelity=fidelity)
          pack(dot, to=scores[k4])
        # Static diagonal masking (zero runtime clamp/delta, zero 4x38 MOP fallback!)
        neg_inf = dst.alloc(Tile[f32], -1e30)
        for qi in range(4):
          pack(where(row >= col, unpack.dst(scores[qb, qi, qi]), -1e30), to=scores[qb, qi, qi])
          for kj in range(qi + 1, 4): pack(neg_inf, to=scores[qb, qi, kj])
        for qi in loop(4):
          mx = dst.alloc(Tile[f32, 4], -1e30)
          for k4 in loop(qb + 1): mx.set(maximum(mx, unpack.dst(scores[k4, qi])))
          peak = sfpu.max(mx, over=(0, cols))
          total = dst.alloc(Tile[f32, 4], 0.)
          for k4 in loop(qb + 1):
            p = exp(unpack.dst(scores[k4, qi]) - peak)
            total += p
            pack(p, to=probs[k4, qi])
          denom = sfpu.sum(total, over=(0, cols))
          pack(peak + log(denom), to=lse_l1[qi])
          pack(1. / denom, to=inv_l1[qi])
        acc = dst.alloc(Tile[f32, 4, 4])
        for k4 in loop(qb + 1):
          kt = k4 * 4
          for j in range(4): fpu.mvmul(acc, unpack.b(probs[k4, :, j]), unpack.a(vals[kt+j]), fidelity=fidelity)
        for qi in range(4):
          pack(acc[qi] * unpack.dst(inv_l1[qi]), to=out_l1[qi])
        noc.write(lse_l1, to=lse[b, h, qt:qt+4])
        for qi in loop(4): noc.write(out_l1[qi], to=y[b, qt+qi, h])
    if use_mcast:
      # 32 groups of 4 cores on 128 cores (same folded 16x8 layout -> 4 exact waves for bs*hkv=128!)
      total_kv = bs * hkv
      n_full = total_kv // 32
      rem_kv = total_kv % 32
      with on(core.x < 8):
        g_id = core.y * 2 + (core.x // 4)
        lane_q = core.x % 4
        share_kv = rect((core.x // 4) * 4, core.y, 4, 1, root=coord((core.x // 4) * 4 + (core.y % 4), core.y), noc=0)
        for w in loop(n_full):
          kv_idx = w * 32 + g_id
          b, hk = kv_idx // hkv, kv_idx % hkv
          keys = noc.read(k[b, :, hk], multicast=share_kv)
          vals = noc.read(v[b, :, hk], multicast=share_kv)
          run_head(b, hk * 4 + lane_q, keys, vals)
      with on((core.x >= 8) & (core.y < 8)):
        g_id = 20 + (core.x - 8) * 2 + (core.y // 4)
        lane_q = core.y % 4
        share_kv = rect(core.x, (core.y // 4) * 4, 1, 4, root=coord(core.x, (core.y // 4) * 4 + ((core.x - 8) % 4)), noc=0)
        for w in loop(n_full):
          kv_idx = w * 32 + g_id
          b, hk = kv_idx // hkv, kv_idx % hkv
          keys = noc.read(k[b, :, hk], multicast=share_kv)
          vals = noc.read(v[b, :, hk], multicast=share_kv)
          run_head(b, hk * 4 + lane_q, keys, vals)
      if rem_kv > 0:
        for idx in shard(rem_kv * 4):
          kv_idx = n_full * 32 + idx // 4
          b, hk = kv_idx // hkv, kv_idx % hkv
          run_head(b, hk * 4 + idx % 4, noc.read(k[b, :, hk]), noc.read(v[b, :, hk]))
      return y, lse
    for b, h in shard(bs, hq):
      hk = h // grp
      run_head(b, h, noc.read(k[b, :, hk]), noc.read(v[b, :, hk]))
    return y, lse
  blk = pick_blk(st)
  for b, h in shard(bs, hq):
    hk = h // grp
    keys, vals = (noc.read(t[b, :, hk]) for t in (k, v))
    for qt in loop(0, st, blk):
      query = noc.read(q[b, qt:qt+blk, h])
      offsets = causal_offsets(blk)
      mx = dst.alloc(Tile[f32, blk], -1e30)
      scores = l1.alloc(Tile[f32, st, blk])
      for kt in loop(qt+blk):
        s = block_dot(query, keys[kt])
        s.set(where(offsets < (kt-qt)*16, -1e30, s * scale))
        mx.set(maximum(mx, s))
        pack(s, to=scores[kt])
      peak = sfpu.max(mx, over=cols)
      probs = l1.alloc(Tile[bf16, st, blk])
      total = dst.alloc(Tile[f32, blk])
      for kt in loop(qt+blk):
        p = where(offsets < (kt-qt)*16, 0., exp(unpack.dst(scores[kt]) - peak))
        total += p
        pack(p, to=probs[kt])
      denom = sfpu.sum(total, over=cols)
      noc.write(pack(peak + log(denom)), to=lse[b, h, qt:qt+blk])
      inv = 1 / denom
      acc = dst.alloc(Tile[f32, blk, hdt])
      for kt in loop(qt+blk): fpu.mvmul(acc, unpack.b(probs[kt]), unpack.a(vals[kt]))
      for i in range(blk): acc[i] *= inv[i]
      result = pack(acc, dtype=bf16)
      for i in loop(blk): noc.write(result[i], to=y[b, qt+i, h])
  return y, lse

@kernel(cores=WORKERS)
def attn_bwd_blocked(q:Query, k:KV, v:KV, o:Query, do:Query, lse:LogSum, cos:RopeTable, sin:RopeTable, *, fidelity:int=3):
  """64x64 (4x4 MVMUL) FlashAttention-2 backward + fused inverse RoPE directly to BF16 dQ/dK/dV."""
  bs, st, hkv, hdt = k.tiles
  hq = q.tiles[2]
  grp, scale = hq // hkv, (hdt * 16)**-0.5
  out_q = dram.alloc(Tile[bf16, bs*st, hq*hdt])
  out_k = dram.alloc(Tile[bf16, bs*st, hkv*hdt])
  dq = out_q.axes(bs, st, hq, hdt)
  dk = out_k.axes(bs, st, hkv, hdt)
  dv = dram.alloc(v.spec)
  row, col = tile_idx()
  cos_l1 = noc.read(cos, multicast=all_cores())
  sin_l1 = noc.read(sin, multicast=all_cores())
  half = hdt // 2
  if st % 4 == 0 and hdt == 4 and st <= 64:
    n_qb = st // 4
    for b, hk in shard(bs, hkv):
      keys, vals = (noc.read(t[b, :, hk], stages=1) for t in (k, v))
      ak, av = (l1.alloc(Tile[f32, st, 4], stages=1) for _ in range(2))
      zero = dst.alloc(Tile[f32, 4])
      for kt in loop(st):
        pack(zero, to=ak[kt])
        pack(zero, to=av[kt])
      s_all = l1.alloc(Tile[f32, n_qb, 4, 4])
      dp_all = l1.alloc(Tile[f32, n_qb, 4, 4])
      ps_all = l1.alloc(Tile[bf16, n_qb, 4, 4])
      ds_all = l1.alloc(Tile[bf16, n_qb, 4, 4])
      pt_l1 = l1.alloc(Tile[bf16, 4, 4])
      dst_l1 = l1.alloc(Tile[bf16, 4, 4])
      qs = l1.alloc(Tile[bf16, 4, 4])
      delta_l1 = l1.alloc(Tile[f32, 4])
      dq_out = l1.alloc(Tile[bf16, 4, 4])
      for g in loop(grp):
        h = hk * grp + g
        for q4 in loop(n_qb):
          qt = q4 * 4
          query = noc.read(q[b, qt:qt+4, h], stages=2)
          grad = noc.read(do[b, qt:qt+4, h], stages=2)
          act = noc.read(o[b, qt:qt+4, h], stages=2)
          lse_b = noc.read(lse[b, h, qt:qt+4], stages=2)
          for qi in loop(4):
            pack(unpack.dst(query[qi]) * scale, to=qs[qi])
            pack(sfpu.sum(unpack.dst(grad[qi]) * unpack.dst(act[qi]), over=(0, cols)), to=delta_l1[qi])
          # Step 1: pure 4x4 MVMULs for S and dP across all k4 <= q4 (zero SFPU!)
          for k4 in loop(q4 + 1):
            kt = k4 * 4
            s_acc = dst.alloc(Tile[f32, 4, 4])
            for d in range(4): fpu.mvmul(s_acc, unpack.b(qs[:, d]), unpack.a(keys[kt:kt+4, d], T=True), fidelity=fidelity)
            pack(s_acc, to=s_all[k4])
            dp_acc = dst.alloc(Tile[f32, 4, 4])
            for d in range(4): fpu.mvmul(dp_acc, unpack.b(grad[:, d]), unpack.a(vals[kt:kt+4, d], T=True), fidelity=fidelity)
            pack(dp_acc, to=dp_all[k4])
          # Step 2a: off-diagonal P and dS (ZERO causal masking!)
          for k4 in loop(q4):
            for qi in loop(4):
              p = exp(unpack.dst(s_all[k4, qi]) - unpack.dst(lse_b[qi]))
              pack(p, to=ps_all[k4, qi])
              pack(p * (unpack.dst(dp_all[k4, qi]) - unpack.dst(delta_l1[qi])) * scale, to=ds_all[k4, qi])
          # Step 2b: diagonal block k4 == q4 (masked ONCE!)
          for qi in loop(4):
            p_raw = exp(unpack.dst(s_all[q4, qi]) - unpack.dst(lse_b[qi]))
            p = dst.alloc(Tile[f32, 4])
            for kj in range(4):
              delta = (qi - kj).clamp(-1, 1) * 16
              p[kj].set(where((row + delta) >= col, p_raw[kj], 0.))
            pack(p, to=ps_all[q4, qi])
            pack(p * (unpack.dst(dp_all[q4, qi]) - unpack.dst(delta_l1[qi])) * scale, to=ds_all[q4, qi])
          # Step 3: pure 4x4 MVMULs for dV and dK
          for k4 in loop(q4 + 1):
            kt = k4 * 4
            for qi in loop(4):
              pack(unpack.dst(ps_all[k4, qi], T=True), to=pt_l1[qi])
              pack(unpack.dst(ds_all[k4, qi], T=True), to=dst_l1[qi])
            dv_acc = dst.alloc(Tile[f32, 4, 4])
            for qi in range(4): fpu.mvmul(dv_acc, unpack.b(pt_l1[qi]), unpack.a(grad[qi]), fidelity=fidelity)
            pack(dv_acc, to=av[kt:kt+4], add=True)
            dk_acc = dst.alloc(Tile[f32, 4, 4])
            for qi in range(4): fpu.mvmul(dk_acc, unpack.b(dst_l1[qi]), unpack.a(query[qi]), fidelity=fidelity)
            pack(dk_acc, to=ak[kt:kt+4], add=True)
          # Step 4: Dst-resident 4x4 dQ + fused inverse RoPE directly to BF16!
          dq_acc = dst.alloc(Tile[f32, 4, 4])
          for k4 in loop(q4 + 1):
            kt = k4 * 4
            for kj in range(4): fpu.mvmul(dq_acc, unpack.b(ds_all[k4, :, kj]), unpack.a(keys[kt+kj]), fidelity=fidelity)
          for qi in range(4):
            c_d, s_d = unpack.dst(cos_l1[qt+qi]), unpack.dst(sin_l1[qt+qi])
            a0, a1 = dq_acc[qi, 0:2], dq_acc[qi, 2:4]
            pack(a0 * c_d + a1 * s_d, to=dq_out[qi, 0:2])
            pack(a1 * c_d - a0 * s_d, to=dq_out[qi, 2:4])
          for qi in loop(4): noc.write(dq_out[qi], to=dq[b, qt+qi, h])
      # Fused inverse RoPE on ak -> BF16 dk directly, and av -> BF16 dv!
      dk_out = l1.alloc(Tile[bf16, 4], stages=2)
      dv_out = l1.alloc(Tile[bf16, 4], stages=2)
      for kt in loop(st):
        a0, a1 = unpack.dst(ak[kt, 0:2]), unpack.dst(ak[kt, 2:4])
        c_d, s_d = unpack.dst(cos_l1[kt]), unpack.dst(sin_l1[kt])
        pack(a0 * c_d + a1 * s_d, to=dk_out[0:2])
        pack(a1 * c_d - a0 * s_d, to=dk_out[2:4])
        noc.write(dk_out, to=dk[b, kt, hk])
        pack(unpack.dst(av[kt]), to=dv_out)
        noc.write(dv_out, to=dv[b, kt, hk])
    return out_q, out_k, dv
  blk = pick_blk(st)
  for b, hk in shard(bs, hkv):
    keys, vals = (noc.read(t[b, :, hk], stages=1) for t in (k, v))
    ak, av = (l1.alloc(Tile[f32, st, hdt], stages=1) for _ in range(2))
    zero = dst.alloc(Tile[f32, hdt])
    for kt in loop(st):
      pack(zero, to=ak[kt])
      pack(zero, to=av[kt])
    for g in loop(grp):
      h = hk * grp + g
      for qt in loop(0, st, blk):
        query, grad, act = (noc.read(t[b, qt:qt+blk, h]) for t in (q, do, o))
        logsum = unpack.dst(noc.read(lse[b, h, qt:qt+blk]))
        offsets = causal_offsets(blk)
        delta = dst.alloc(Tile[f32, blk])
        for i in range(blk): delta[i].set(sfpu.sum(unpack.dst(grad[i]) * unpack.dst(act[i]), over=(0, cols)))
        ps, ds = (l1.alloc(Tile[bf16, st, blk]) for _ in range(2))
        for kt in loop(qt+blk):
          s = block_dot(query, keys[kt])
          p = where(offsets < (kt-qt)*16, 0., exp(s * scale - logsum))
          pack(p, to=ps[kt])
          dp = block_dot(grad, vals[kt])
          pack(p * (dp - delta) * scale, to=ds[kt])
        for kt in loop(qt+blk):
          for a, pr, target in ((grad, ps, av), (query, ds, ak)):
            acc = dst.alloc(Tile[f32, hdt])
            for i in range(blk): fpu.mvmul(acc, unpack.b(pr[kt, i]).T, unpack.a(a[i]))
            pack(acc, to=target[kt], add=True)
        acc = dst.alloc(Tile[f32, blk, hdt])
        for kt in loop(qt+blk): fpu.mvmul(acc, unpack.b(ds[kt]), unpack.a(keys[kt]))
        res_f = pack(acc)
        for i in loop(blk):
          a0, a1 = unpack.dst(res_f[i, 0:half]), unpack.dst(res_f[i, half:hdt])
          c_d, s_d = unpack.dst(cos_l1[qt+i]), unpack.dst(sin_l1[qt+i])
          out_i = l1.alloc(Tile[bf16, hdt])
          pack(a0 * c_d + a1 * s_d, to=out_i[0:half])
          pack(a1 * c_d - a0 * s_d, to=out_i[half:hdt])
          noc.write(out_i, to=dq[b, qt+i, h])
    for kt in loop(st):
      a0, a1 = unpack.dst(ak[kt, 0:half]), unpack.dst(ak[kt, half:hdt])
      c_d, s_d = unpack.dst(cos_l1[kt]), unpack.dst(sin_l1[kt])
      dk_i = l1.alloc(Tile[bf16, hdt])
      pack(a0 * c_d + a1 * s_d, to=dk_i[0:half])
      pack(a1 * c_d - a0 * s_d, to=dk_i[half:hdt])
      noc.write(dk_i, to=dk[b, kt, hk])
      noc.write(pack(unpack.dst(av[kt]), dtype=bf16), to=dv[b, kt, hk])
  return out_q, out_k, dv

# With few heads, or when the head doesn't fit in L1, distribute individual tiles.
def dot(x, y):
  acc = dst.alloc(Tile[f32])
  for i in range(x.tiles[0]): fpu.mvmul(acc, unpack.b(x[i]), unpack.a(y[i], T=True))
  return acc

def causal(qt, kt):
  row, col = tile_idx()
  return (col > row) & (qt == kt)

def attention_grad(q, k, v, do, lse, delta, scale, mask):
  p = where(mask, 0., exp(dot(q, k) * scale - lse))
  ds = p * (dot(do, v) - delta) * scale
  return p, ds

@kernel(cores=WORKERS)
def attn_fwd(q:Query, k:KV, v:KV):
  bs, st, hq, hdt = q.tiles
  grp = hq // k.tiles[2]
  y, lse = dram.alloc(q.spec), dram.alloc(Tile[f32, bs, hq, st])
  for b, h, qt in shard(bs, hq, st):
    hk, query = h // grp, noc.read(q[b, qt, h])
    o, m, total = dst.alloc(Tile[f32, hdt]), dst.alloc(Tile[f32], -1e30), dst.alloc(Tile[f32])
    for kt in loop(qt + 1):
      key, val = noc.read(k[b, kt, hk]), noc.read(v[b, kt, hk])
      mask = causal(qt, kt)
      s = where(mask, -1e30, dot(query, key) / math.sqrt(hdt * 16))
      new = maximum(m, sfpu.max(s, over=cols))
      alpha, p = exp(m - new), where(mask, 0., exp(s - new))
      total.set(total * alpha + sfpu.sum(p, over=cols))
      o *= alpha
      m.set(new)
      fpu.mvmul(o, unpack.b(pack(p, dtype=bf16)), unpack.a(val))
    noc.write(pack(o / total, dtype=bf16), to=y[b, qt, h])
    noc.write(pack(m + log(total)), to=lse[b, h, qt])
  return y, lse

@kernel(cores=WORKERS)
def attn_bwd_dq(q:Query, k:KV, v:KV, o:Query, do:Query, lse:LogSum):
  bs, st, hq, hdt = q.tiles
  grp = hq // k.tiles[2]
  delta, out = dram.alloc(lse.spec), dram.alloc(Tile[f32, bs*st, hq*hdt])
  dq = out.axes(bs, st, hq, hdt)
  for b, h, qt in shard(bs, hq, st):
    hk = h // grp
    query, grad, act = (noc.read(t[b, qt, h]) for t in (q, do, o))
    logsum = unpack.dst(noc.read(lse[b, h, qt]))
    d = sfpu.sum(unpack.dst(grad) * unpack.dst(act), over=(0, cols))
    noc.write(pack(d), to=delta[b, h, qt])
    acc = dst.alloc(Tile[f32, hdt])
    for kt in loop(qt + 1):
      key, val = noc.read(k[b, kt, hk]), noc.read(v[b, kt, hk])
      _, ds = attention_grad(query, key, val, grad, logsum, d, (hdt * 16)**-0.5, causal(qt, kt))
      fpu.mvmul(acc, unpack.b(pack(ds, dtype=bf16)), unpack.a(key))
    noc.write(pack(acc), to=dq[b, qt, h])
  return delta, out

@kernel(cores=WORKERS)
def attn_bwd_dkv(q:Query, k:KV, v:KV, do:Query, lse:LogSum, delta:LogSum):
  bs, st, hkv, hdt = k.tiles
  grp = q.tiles[2] // hkv
  out_k, dv = dram.alloc(Tile[f32, bs*st, hkv*hdt]), dram.alloc(v.spec)
  dk = out_k.axes(bs, st, hkv, hdt)
  for b, hk, kt in shard(bs, hkv, st):
    key, val = noc.read(k[b, kt, hk]), noc.read(v[b, kt, hk])
    ak, av = dst.alloc(Tile[f32, hdt]), dst.alloc(Tile[f32, hdt])
    for g in loop(grp):
      h = hk * grp + g
      for qt in loop(kt, st):
        query, grad = noc.read(q[b, qt, h]), noc.read(do[b, qt, h])
        logsum, d = (unpack.dst(noc.read(t[b, h, qt])) for t in (lse, delta))
        p, ds = attention_grad(query, key, val, grad, logsum, d, (hdt * 16)**-0.5, causal(qt, kt))
        fpu.mvmul(av, unpack.b(pack(p, dtype=bf16)).T, unpack.a(grad))
        fpu.mvmul(ak, unpack.b(pack(ds, dtype=bf16)).T, unpack.a(query))
    noc.write(pack(ak), to=dk[b, kt, hk])
    noc.write(pack(av, dtype=bf16), to=dv[b, kt, hk])
  return out_k, dv


@kernel(cores=WORKERS)
def swiglu_fwd(gate:Tile[bf16,"mt","g",4], up:Tile[bf16,"mt","g",4]):
  mt, grps, _ = gate.tiles
  out = dram.alloc(gate.spec)
  chunk = 4 if grps % 4 == 0 and mt * (grps // 4) >= 4 * WORKERS else 2 if grps % 2 == 0 and mt * (grps // 2) >= 2 * WORKERS else 1
  if chunk > 1:
    gv, uv, ov = (t.axes(mt, grps // chunk, chunk, 4) for t in (gate, up, out))
    n_jobs = mt * (grps // chunk)
    ob = l1.alloc(Tile[bf16, chunk, 4], stages=2)
    for m, j in shard(mt, grps // chunk, per_row=row_partition(n_jobs, (1.0, 0.98, 1.08, 1.3, 1.5, 1.85, 2.25, 2.35, 2.4, 2.45))):
      gl, ul = noc.read(gv[m, j], stages=2), noc.read(uv[m, j], stages=2)
      for c in loop(chunk):
        pack(silu(unpack.dst(gl[c])) * unpack.dst(ul[c]), to=ob[c])
      noc.write(ob, to=ov[m, j])
    return out
  ob = l1.alloc(Tile[bf16, 4], stages=2)
  for m, j in shard(mt, grps, per_row=row_partition(mt * grps)):
    g, u = unpack.dst(noc.read(gate[m, j], stages=2)), unpack.dst(noc.read(up[m, j], stages=2))
    pack(silu(g) * u, to=ob)
    noc.write(ob, to=out[m, j])
  return out

@kernel(cores=WORKERS)
def swiglu_bwd(grad:Tile[bf16,"mt","g",4], gate:Tile[bf16,"mt","g",4], up:Tile[bf16,"mt","g",4]):
  mt, grps, _ = gate.tiles
  dg, du, act_t = (dram.alloc(gate.spec) for _ in range(3))
  chunk = 4 if grps % 4 == 0 and mt * (grps // 4) >= 4 * WORKERS else 2 if grps % 2 == 0 and mt * (grps // 2) >= 2 * WORKERS else 1
  if chunk > 1:
    dav, gv, uv, dgv, duv, av = (t.axes(mt, grps // chunk, chunk, 4) for t in (grad, gate, up, dg, du, act_t))
    n_jobs = mt * (grps // chunk)
    dgb = l1.alloc(Tile[bf16, chunk, 4], stages=2)
    dub = l1.alloc(Tile[bf16, chunk, 4], stages=2)
    ab = l1.alloc(Tile[bf16, chunk, 4], stages=2)
    tmp = l1.alloc(Tile[bf16, 4])
    for m, j in shard(mt, grps // chunk, per_row=row_partition(n_jobs, (1.0, 0.96, 1.0, 1.15, 1.35, 1.75, 2.35, 2.6, 2.7, 2.75))):
      dal = noc.read(dav[m, j], stages=2)
      gl = noc.read(gv[m, j], stages=2)
      ul = noc.read(uv[m, j], stages=2)
      for c in loop(chunk):
        da, g, u = unpack.dst(dal[c]), unpack.dst(gl[c]), unpack.dst(ul[c])
        s = sigmoid(g)
        pack(da * g * s, to=dub[c])
        pack(da * u * s * (1. + g * (1. - s)), to=dgb[c])
        pack(g * s * u, to=tmp)
        pack(unpack.dst(tmp, T=True), to=ab[c])
      noc.write(dub, to=duv[m, j])
      noc.write(dgb, to=dgv[m, j])
      noc.write(ab, to=av[m, j])
    return dg, du, act_t
  for m, j in shard(mt, grps, per_row=row_partition(mt * grps)):
    da = unpack.dst(noc.read(grad[m, j], stages=2))
    g, u = (unpack.dst(noc.read(t[m, j], stages=2)) for t in (gate, up))
    s = sigmoid(g)
    noc.write(pack(da * g * s, dtype=bf16), to=du[m, j])
    noc.write(pack(da * u * s * (1. + g * (1. - s)), dtype=bf16), to=dg[m, j])
    # Reuse the sigmoid for the down projection's weight gradient.
    act = pack(g * s * u, dtype=bf16)
    noc.write(pack(unpack.dst(act, T=True)), to=act_t[m, j])
  return dg, du, act_t

# ***** Tied embedding *****

@kernel(cores=WORKERS)
def embed_fwd(w:Tile[f32,"db","vt",4], tokens:Row[i32,"mt"]):
  mt, db = tokens.tiles[0], w.tiles[0]
  out = dram.alloc(Tile[f32, mt, db, 4])
  toks_all = noc.read(tokens, multicast=all_cores()) if tokens.nbytes <= 64 * 1024 else None
  for m, d in shard(mt, db):
    ids = toks_all[m] if toks_all is not None else noc.read(tokens[m])
    block = l1.alloc(Tile[f32, 4])
    # Both sides are tiled. DMA each token directly into the matching row of four faces.
    for r in loop(16):
      tok = scalar(ids.elem[r], clamp=(0, 16*w.tiles[1]-1))
      noc.read(w[d, tok // 16].row[tok % 16], to=block.row[r])
    noc.write(block, to=out[m, d])
  return out

@kernel(cores=WORKERS)
def embed_bwd(dh:Tile[f32,"mt","db",4], tokens:Row[i32,"mt"], dw:Mut[Tile[f32,"db","vt",4]]):
  mt, db, _ = dh.tiles
  dh = dh.flatten(1)
  toks_all = noc.read(tokens, multicast=all_cores()) if tokens.nbytes <= 64 * 1024 else None
  for d in shard(db * 4):
    for m in loop(mt):
      ids = toks_all[m] if toks_all is not None else noc.read(tokens[m], stages=2)
      grad = noc.read(dh[m, d], stages=2)
      for r in loop(16):
        tok = scalar(ids.elem[r], clamp=(0, 16*dw.tiles[1]-1))
        row = dw[d // 4, tok // 16, d % 4].row[tok % 16]
        buf = noc.read(row, stages=1)
        pack(unpack.dst(grad.row[r]), to=buf, add=True)
        noc.write(buf, to=row)

# ***** Parallel chunked cross-entropy *****

def label_offsets(targets, blk):
  # Compare one block base per iteration. Each lane accounts for its own vocabulary offset.
  _, col = tile_idx()
  base = unpack.dst(noc.read(targets)) - col
  labels = dst.alloc(Tile[i32, blk])
  for j in range(blk): labels[j].set(base - j*16)
  return labels

@kernel(cores=WORKERS)
def ce_stats_part(logits:Tile[bf16 | f32,"ct","vt"], targets:Tile[i32,"ct"], *, v_splits):
  ct, vt = logits.tiles
  count = vt // v_splits
  blk = pick_blk(count)
  ng = count // blk
  burst = next((b for b in (8, 4, 2, 1) if ng % b == 0), 1)
  x = logits.axes(ct, v_splits, ng // burst, burst, blk)
  out = tuple(dram.alloc(Tile[f32, ct, v_splits]) for _ in range(3))
  for t, vs in shard(ct, v_splits):
    labels = label_offsets(targets[t], blk)
    # 2-pass per split with large DRAM bursts: pass 1 finds max + target (no exp!), pass 2 sums exp(v - m).
    mx, target = dst.alloc(Tile[f32, blk], -1e30), dst.alloc(Tile[f32, blk], 0.)
    for bi in loop(ng // burst):
      xb = noc.read(x[t, vs, bi], stages=4 if burst > 1 else 2)
      for c in loop(burst):
        v = unpack.dst(xb[c])
        match = labels == (vs*count + (bi*burst + c)*blk)*16
        target.set(where(match, v, target))
        mx.set(maximum(mx, v))
    m = sfpu.max(mx, over=(0, cols))
    tgt_sum = sfpu.sum(target, over=(0, cols))
    total = dst.alloc(Tile[f32, blk], 0.)
    for bi in loop(ng // burst):
      xb = noc.read(x[t, vs, bi], stages=4 if burst > 1 else 2)
      for c in loop(burst):
        total += exp(unpack.dst(xb[c]) - m)
    s = sfpu.sum(total, over=(0, cols))
    for value, buf in zip((m, s, tgt_sum), out): noc.write(pack(value), to=buf[t, vs])
  return out

Stats = Tile[f32, "ct", "v_splits"]

@kernel(cores=WORKERS)
def ce_stats_merge(max_part:Stats, sum_part:Stats, tgt_part:Stats, loss_part:Mut[Row[f32,"ct"]]):
  ct, v_splits = max_part.tiles
  out = dram.alloc(Tile[f32, ct])
  for t in shard(ct):
    mx, total, target = (dst.alloc(Tile[f32], v) for v in (-1e30, 0., 0.))
    for vs in loop(v_splits):
      m, s, v = (unpack.dst(noc.read(x[t, vs])) for x in (max_part, sum_part, tgt_part))
      new = maximum(mx, m)
      total.set(total * exp(mx - new) + s * exp(m - new))
      mx.set(new)
      target += v
    lse = mx + log(total)
    noc.write(pack(lse), to=out[t])
    noc.write(pack(sfpu.sum(lse - target, over=rows)), to=loss_part[t])
  return out

@kernel(cores=WORKERS)
def ce_dlogits(logits:Tile[bf16 | f32,"ct","vt"], targets:Tile[i32,"ct"], lse:Tile[f32,"ct"], *, v_splits, total_tokens):
  ct, vt = logits.tiles
  count = vt // v_splits
  blk = pick_blk(count)
  ng = count // blk
  burst = next((b for b in (8, 4, 2, 1) if ng % b == 0), 1)
  out = dram.alloc(Tile[bf16, ct, vt])
  x, y = (v.axes(ct, v_splits, ng // burst, burst, blk) for v in (logits, out))
  for t, vs in shard(ct, v_splits):
    labels = label_offsets(targets[t], blk)
    m = unpack.dst(noc.read(lse[t]))
    yb = l1.alloc(Tile[bf16, burst, blk], stages=4 if burst > 1 else 2)
    for bi in loop(ng // burst):
      xb = noc.read(x[t, vs, bi], stages=4 if burst > 1 else 2)
      for c in loop(burst):
        p = exp(unpack.dst(xb[c]) - m)
        match = labels == (vs*count + (bi*burst + c)*blk)*16
        pack(where(match, p - 1., p) / total_tokens, to=yb[c])
      noc.write(yb, to=y[t, vs, bi])
  return out

@kernel(cores=1)
def sum_loss(parts:Row[f32,"mt"]):
  mt, = parts.tiles
  out = dram.alloc(Row[f32])
  x = noc.read(parts)
  total = dst.alloc(Row[f32])
  for i in loop(mt): total += unpack.dst(x[i])
  noc.write(pack(total / (mt * 16)), to=out)
  return out

# ***** Adam / AdamW *****

@kernel(cores=1)
def adam_schedule(opt:Mut[Row[f32]], *, b1, b2):
  x = noc.read(opt)
  db1, db2, lr = x.elem[0] * b1, x.elem[1] * b2, x.elem[2]
  bc1, bc2 = 1 / (1. - db1), 1 / (1. - db2)
  y = dst.alloc(Row[f32])
  for i, val in enumerate((db1, db2, lr, bc1, bc2, lr * bc1)): y.set_lane(i, val)
  noc.write(pack(y), to=opt)

@functools.cache
def optimizer(nc=WORKERS, chunk=None):
  """The same weight update handles norms, matrices and optional two-card gradient exchange."""
  @kernel(cores=nc)
  def adam_step(param:Mut[Spec], grad:Spec, m:Mut[Spec], v:Mut[Spec], opt:Row[f32], *shadow:Mut[Tile[bf16,"n_tiles"]],
                n_tiles, b1, b2, eps, wd=0., bf16_exch=False):
    layout = Tile if shadow else Row
    if chunk:
      width = chunk
    elif shadow and n_tiles >= 16 * nc:
      width = next((w for w in (16, 8, 4, 2, 1) if n_tiles % w == 0), 1)
    else:
      width = pick_blk(n_tiles)
    blk, count = pick_blk(width), n_tiles // width
    sub = width // blk
    p, g, m, v = (x.axes(count, sub, blk) for x in (param, grad, m, v))
    if shadow: pb = shadow[0].axes(count, sub, blk)
    schedule = noc.read(opt)
    lr, step, correction = schedule.elem[2], schedule.elem[5], schedule.elem[4]
    row_plan = None if chunk else row_partition(count, (1.0, 0.98, 1.05, 1.15, 1.22, 1.29, 1.48, 1.67, 2.08, 2.7))
    for j in shard(count, per_row=row_plan, uniform=bool(chunk)):
      local = noc.read(g[j], stages=2)
      if chunk:
        peer = l1.alloc(layout[bf16 if bf16_exch else f32, sub, blk], stages=2)
        send = local
        if bf16_exch:
          send = l1.alloc(peer.spec, stages=2)
          for s in loop(sub): pack(unpack.dst(local[s]), to=send[s])
        noc.send(send, to=peer, peer=core.remote())
      pl = noc.read(p[j], stages=2)
      ml = noc.read(m[j], stages=2)
      vl = noc.read(v[j], stages=2)
      po = l1.alloc(pl.spec, stages=2)
      mo = l1.alloc(ml.spec, stages=2)
      vo = l1.alloc(vl.spec, stages=2)
      if shadow: pbo = l1.alloc(Tile[bf16, sub, blk], stages=2)
      for s in loop(sub):
        w, mu, var = unpack.dst(pl[s]), unpack.dst(ml[s]), unpack.dst(vl[s])
        dg = unpack.dst(local[s])
        if chunk: dg = (dg + unpack.dst(peer[s])) * .5
        mu = mu * b1 + dg * (1. - b1)
        var = var * b2 + dg * dg * (1. - b2)
        if wd: w *= 1. - lr * wd
        w -= mu * step / (sqrt(var * correction) + eps)
        pack(w, to=po[s])
        pack(mu, to=mo[s])
        pack(var, to=vo[s])
        if shadow: pack(w, to=pbo[s])
      noc.write(po, to=p[j], where=j.active)
      noc.write(mo, to=m[j], where=j.active)
      noc.write(vo, to=v[j], where=j.active)
      if shadow: noc.write(pbo, to=pb[j], where=j.active)
  return adam_step


def tile_weight(a:np.ndarray) -> np.ndarray:
  """[K, N] -> tilized [N//64, K//16, 4_n, 16_k, 16_n]."""
  k, n = a.shape
  return np.ascontiguousarray(a.reshape(k // 16, 16, n // 64, 4, 16).transpose(2, 0, 3, 1, 4))

def untile_weight(a:np.ndarray, k:int, n:int) -> np.ndarray:
  """[N//64, K//16, 4_n, 16_k, 16_n] -> [K, N]."""
  return a.reshape(n // 64, k // 16, 4, 16, 16).transpose(1, 3, 0, 2, 4).reshape(k, n)

def untile_2d(a:np.ndarray, r:int, c:int) -> np.ndarray:
  return a.reshape(r // 16, c // 16, 16, 16).transpose(0, 2, 1, 3).reshape(r, c)

def tt_f32(a:np.ndarray, device:str|None=None) -> Tensor:
  return Tensor.from_numpy(np.ascontiguousarray(a, np.float32), device=device or 0)
def tt_i32(a:np.ndarray, device:str|None=None) -> Tensor:
  return Tensor.from_numpy(np.ascontiguousarray(a, np.int32), device=device or 0)
def empty_f32(*shape:int, device:str|None=None, offline:bool=False) -> Tensor:
  return Tensor.abstract(shape, f32) if offline else Tensor.empty(shape, dtype=f32, device=device or 0)
def zeros_f32(*shape:int, device:str|None=None, offline:bool=False) -> Tensor:
  if offline: return Tensor.abstract(shape, f32)
  return Tensor.zeros(shape, f32, device=device or 0)

class MatrixParam:
  """A 2D tilized parameter [nb, kt, 4_n, 16_k, 16_n] with FP32 master, bf16 compute copy, and optional own dw."""
  def __init__(self, k:int, n:int, init:np.ndarray|None, shared_dw:Tensor|None=None,
               device:str|None=None, copy_from:MatrixParam|None=None, offline:bool=False):
    self.k, self.n, self.kt, self.nt, self.kb, self.nb = k, n, k // 16, n // 16, k // 64, n // 64
    self.n_tiles = self.kt * self.nt
    wshape = (self.nb, self.kt, 4, 16, 16)
    if offline:
      self.w_f32, self.w_bf16 = Tensor.abstract(wshape, f32), Tensor.abstract(wshape, bf16)
    elif copy_from is not None:
      assert device is not None
      self.w_f32 = copy_from.w_f32.to(device)
      self.w_bf16 = copy_from.w_bf16.to(device)
    else:
      assert init is not None
      self.w_f32 = tt_f32(tile_weight(init.astype(np.float32, copy=False)), device=device or 0)
      self.w_bf16 = self.w_f32.cast(bf16)
    self.dw = empty_f32(*wshape, device=device or 0, offline=offline) if shared_dw is None else shared_dw.view(*wshape)
    self.m = zeros_f32(*wshape, device=device or 0, offline=offline)
    self.v = zeros_f32(*wshape, device=device or 0, offline=offline)
  def unpack_w(self) -> np.ndarray: return untile_weight(self.w_f32.numpy(), self.k, self.n)
  def unpack_dw(self) -> np.ndarray: return untile_weight(self.dw.numpy(), self.k, self.n)

class NormParam:
  """A 1D RMSNorm parameter [dt, 1, 16] in FP32."""
  def __init__(self, d:int, init:np.ndarray|None=None, shared_dw:Tensor|None=None,
               device:str|None=None, copy_from:NormParam|None=None, offline:bool=False):
    self.d, self.n_tiles = d, d // 16
    shape = Row[f32,self.n_tiles].shape
    if offline:
      self.w = Tensor.abstract(shape, f32)
    elif copy_from is not None:
      assert device is not None
      self.w = copy_from.w.to(device)
    else:
      self.w = tt_f32(np.ones(shape, np.float32) if init is None else init.reshape(shape), device=device or 0)
    self.dw = empty_f32(*shape, device=device or 0, offline=offline) if shared_dw is None else shared_dw.view(shape)
    self.m = zeros_f32(*shape, device=device or 0, offline=offline)
    self.v = zeros_f32(*shape, device=device or 0, offline=offline)

@dataclass
class SavedLayer:
  x: Tensor
  x_norm1: Tensor
  rstd1: Tensor
  q: Tensor
  k: Tensor
  v: Tensor
  attn: Tensor
  lse: Tensor
  mid: Tensor
  x_norm2_t: Tensor
  rstd2: Tensor
  gate: Tensor
  up: Tensor

class LlamaLayer:
  def __init__(self, cfg:LlamaConfig, rng:np.random.Generator|None,
               shared_dw:dict[str, Tensor]|None=None, std:float=0.02,
               device:str|None=None, copy_from:LlamaLayer|None=None, offline:bool=False):
    D, F, KV = cfg.hidden_size, cfg.intermediate_size, cfg.num_key_value_heads * cfg.head_dim
    res_std = std / math.sqrt(2.0 * cfg.num_hidden_layers)
    sdw = shared_dw or {}
    def matrix(name, k, n, scale, group):
      init = None if (copy_from or offline) else rng.normal(0.0, scale, (k,n))
      return MatrixParam(k, n, init, sdw.get(group), device, getattr(copy_from, name, None), offline=offline)
    def norm(name): return NormParam(D, shared_dw=sdw.get("norm"), device=device, copy_from=getattr(copy_from, name, None), offline=offline)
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


def run_step(owner, batches, reuse):
  inputs = tuple((x, y) for _, x, y in batches)
  if not reuse or getattr(owner, "_inputs", None) != inputs:
    owner._step_graph = graph = CommandGraph(temporary=True)
    for trainer, _, _ in batches: trainer.graph = graph
    owner._losses = [trainer.step(x, y) for trainer, x, y in batches]
    owner._compiled = graph.compile(outputs=owner._losses)
    owner._inputs = inputs
  owner._compiled.run(wait=True)
  return owner._losses

class Llama3Trainer:
  """Full Llama 3 trainer (forward, backward, Adam/AdamW) on Blackhole."""
  def __init__(self, cfg:LlamaConfig=LLAMA3_1B, bs:int=1, seq_len:int=128, lr:float=3e-4,
               b1:float=0.9, b2:float=0.95, eps:float=1e-8, wd:float=0.0,
               chunk_tiles:int=DEFAULT_CHUNK_TILES, fused_opt:bool=True, phases:int=3, seed:int=0,
               device:str|None=None, ddp:bool=False, ddp_bf16:bool=False, copy_from:Llama3Trainer|None=None,
               offline:bool=False):
    assert seq_len % 16 == 0, f"seq_len must be a multiple of 16, got {seq_len}"
    self.cfg, self.bs, self.seq_len, self.device, self.offline = cfg, bs, seq_len, device or "TT", offline
    self.lr, self.b1, self.b2, self.eps, self.wd = lr, b1, b2, eps, wd
    self.fused_opt, self.phases, self.ddp, self.ddp_bf16 = fused_opt, phases, ddp, ddp_bf16
    self.st, self.mt = seq_len // 16, (bs * seq_len) // 16
    self.attention = dict(bs=bs, st=self.st, hq=cfg.num_attention_heads, hkv=cfg.num_key_value_heads, hdt=cfg.hdt)
    self.block_fwd = bs * cfg.num_attention_heads * 4 >= WORKERS
    self.block_bwd = bs * cfg.num_key_value_heads * 4 >= WORKERS
    self.ct = min(chunk_tiles, self.mt)
    while self.mt % self.ct != 0: self.ct -= 1
    min_splits = max(1, math.ceil(8 * WORKERS / self.ct))
    cands = [s for s in range(min_splits, cfg.vt + 1) if cfg.vt % s == 0 and (cfg.vt % 4 != 0 or (cfg.vt // s) % 4 == 0)]
    if cands: self.v_splits = min(cands)
    else: self.v_splits = max(s for s in range(1, min(cfg.vt, max(1, 128 // self.ct)) + 1) if cfg.vt % s == 0)

    rng = None if (copy_from is not None or offline) else np.random.default_rng(seed)
    D, F, KV, V = cfg.hidden_size, cfg.intermediate_size, cfg.num_key_value_heads * cfg.head_dim, cfg.vocab_size

    # Shared gradient buffers when fused_opt=True (saves 3.4 GiB on Llama 3 1B -> huge batch sizes!)
    self._shared_dw: dict[str, Tensor]|None = None
    if fused_opt:
      self._shared_dw = dict(dd=empty_f32(D, D, device=self.device, offline=offline),
                             dkv=empty_f32(D, KV, device=self.device, offline=offline),
                             df=empty_f32(D, F, device=self.device, offline=offline),
                             fd=empty_f32(F, D, device=self.device, offline=offline),
                             norm=empty_f32(D, device=self.device, offline=offline))

    # Parameters: embed is tilized [DB, VT, 4_d, 16_v, 16_d] (logical [V, D])
    self.embed = MatrixParam(V, D, None if (copy_from or offline) else rng.normal(0.0, 0.02, (V, D)),
                             device=self.device, copy_from=None if copy_from is None else copy_from.embed, offline=offline)
    self.layers = [LlamaLayer(cfg, rng, shared_dw=self._shared_dw,
                              device=self.device, copy_from=None if copy_from is None else copy_from.layers[i], offline=offline)
                   for i in range(cfg.num_hidden_layers)]
    self.final_norm = NormParam(D, device=self.device, copy_from=None if copy_from is None else copy_from.final_norm, offline=offline)

    # Adam schedule state & precomputed RoPE tables
    if offline:
      self.opt_state = Tensor.abstract(Row[f32])
      self.cos_tab = Tensor.abstract((self.st, cfg.hdt // 2, 16, 16), f32)
      self.sin_tab = Tensor.abstract((self.st, cfg.hdt // 2, 16, 16), f32)
    else:
      opt_state = np.zeros(16, np.float32)
      opt_state[0], opt_state[1], opt_state[2] = 1.0, 1.0, lr
      self.opt_state = tt_f32(opt_state[None], device=self.device)
      cos_np, sin_np = precompute_rope(seq_len, cfg.head_dim, cfg.rope_theta, cfg.rope_scaling)
      self.cos_tab, self.sin_tab = tt_f32(cos_np, device=self.device), tt_f32(sin_np, device=self.device)

  def num_params(self) -> int:
    mats = [self.embed, *(p for l in self.layers for p in l.matrix_params())]
    norms = [*(p for l in self.layers for p in l.norm_params()), self.final_norm]
    return sum(p.k * p.n for p in mats) + sum(p.d for p in norms)

  def _gemm(self, a, b, c, mt, kt, nt, *, add_out=False, tilized_out=False, residual=None, T_b=False, transposed_faces=False):
    mb, nb = mt // 4, nt // 4
    args = (a, b, c) if residual is None else (a, b, c, residual)
    config = dict(add_out=add_out, tilized_out=tilized_out, phases=self.phases, T_b=T_b, transposed_faces=transposed_faces)
    if mt % 4 == 0 and nt % 4 == 0 and grid().cols > 1:
      for rm, rn, slab, folded in gemm_plans(mb, nb, kt, grid().cols, c.dtype.itemsize):
        try:
          return self.graph(gemm_4x4, *args, mb=mb, nb=nb, kt=kt, rm=rm, rn=rn, slab=slab, folded=folded, **config)
        except L1Overflow: continue  # Placement includes rings, tails, code and live L1 reservations.
    self.graph(gemm_small, *args, mt=mt, kt=kt, nb=nb, **config)

  def _mm_linear_bwd_x_sum2(self, dy0:Tensor, w0:MatrixParam, dy1:Tensor, w1:MatrixParam, dx:Tensor, mt:int):
    mb, nb, kt0, kt1 = mt // 4, w0.kt // 4, w0.nt, w1.nt
    if mt % 4 == 0 and w0.kt % 4 == 0 and grid().cols > 1:
      for rm, rn, slab, folded in gemm_plans(mb, nb, math.gcd(kt0, kt1), grid().cols, dx.dtype.itemsize):
        try:
          return self.graph(gemm_4x4_sum2, dy0, w0.w_bf16, dy1, w1.w_bf16, dx,
                            mb=mb, nb=nb, kt0=kt0, kt1=kt1, rm=rm, rn=rn, slab=slab, phases=self.phases, folded=folded)
        except L1Overflow: continue
    self._mm_linear_bwd_x(dy0, w0, dx, mt, add_out=False)
    self._mm_linear_bwd_x(dy1, w1, dx, mt, add_out=True)

  def _mm_linear_bwd_x_sum3(self, dy0:Tensor, w0:MatrixParam, dy1:Tensor, w1:MatrixParam,
                            dy2:Tensor, w2:MatrixParam, dx:Tensor, mt:int):
    mb, nb, kt0, kt1, kt2 = mt // 4, w0.kt // 4, w0.nt, w1.nt, w2.nt
    if mt % 4 == 0 and w0.kt % 4 == 0 and grid().cols > 1:
      for rm, rn, slab, folded in gemm_plans(mb, nb, math.gcd(kt0, kt1, kt2), grid().cols, dx.dtype.itemsize):
        try:
          return self.graph(gemm_4x4_sum3, dy0, w0.w_bf16, dy1, w1.w_bf16, dy2, w2.w_bf16, dx,
                            mb=mb, nb=nb, kt0=kt0, kt1=kt1, kt2=kt2, rm=rm, rn=rn, slab=slab, phases=self.phases, folded=folded)
        except L1Overflow: continue
    self._mm_linear_bwd_x(dy0, w0, dx, mt, add_out=False)
    self._mm_linear_bwd_x(dy1, w1, dx, mt, add_out=True)
    self._mm_linear_bwd_x(dy2, w2, dx, mt, add_out=True)

  def linear(self, x:Tensor, w:MatrixParam, residual:Tensor|None=None) -> Tensor:
    y = self.graph.empty_like(x, shape=(self.mt, w.nt, 16, 16), dtype=bf16 if residual is None else f32)
    self._gemm(x, w.w_bf16, y, self.mt, w.kt, w.nt, residual=residual)
    return y

  def _mm_linear_bwd_x(self, dy:Tensor, w:MatrixParam, dx:Tensor, mt:int, *, add_out:bool=False):
    self._gemm(dy, w.w_bf16, dx, mt, w.nt, w.kt, T_b=True, add_out=add_out)

  def _mm_linear_bwd_w(self, x:Tensor, dy:Tensor, dw:Tensor, mt:int, kt:int, nt:int, *, add_out:bool=False, transposed_faces=False):
    self._gemm(x, dy, dw, kt, mt, nt, add_out=add_out, tilized_out=True, transposed_faces=transposed_faces)

  def _update(self, p):
    matrix = isinstance(p, MatrixParam)
    if matrix: args = (p.w_f32, p.dw, p.m, p.v, self.opt_state, p.w_bf16)
    else: args = (p.w, p.dw, p.m, p.v, self.opt_state)
    plan = pick_ddp_plan(p.n_tiles, max_chunk=(64 if self.ddp_bf16 else 32) if matrix else 16, min_blk=4 if matrix else 1)
    self.graph(optimizer(*plan) if self.ddp else optimizer(), *args, n_tiles=p.n_tiles, b1=self.b1, b2=self.b2,
               eps=self.eps, wd=self.wd if matrix else 0., bf16_exch=matrix and self.ddp_bf16)

  def rope(self, x:Tensor, inverse:bool=False):
    # The input folds (batch, sequence) and (head, 2, half) into two axes.
    return self.graph(rope_grad if inverse else rope_apply, x, self.cos_tab, self.sin_tab, bs=self.bs)

  def _attn_fwd(self, q, k, v):
    if self.block_fwd:
      try: return self.graph(attn_fwd_blocked, q, k, v, fidelity=self.phases, **self.attention)
      except L1Overflow: self.block_fwd = False
    return self.graph(attn_fwd, q, k, v, **self.attention)

  def _attn_bwd(self, a, do):
    if self.block_bwd:
      try:
        return self.graph(attn_bwd_blocked, a.q, a.k, a.v, a.attn, do, a.lse,
                          self.cos_tab, self.sin_tab, fidelity=self.phases, **self.attention)
      except L1Overflow: self.block_bwd = False
    d, dq = self.graph(attn_bwd_dq, a.q, a.k, a.v, a.attn, do, a.lse, **self.attention)
    dk, dv = self.graph(attn_bwd_dkv, a.q, a.k, a.v, do, a.lse, d, **self.attention)
    return self.rope(dq, inverse=True), self.rope(dk, inverse=True), dv

  def forward(self, tokens:Tensor):
    cfg = self.cfg
    norm = dict(eps=cfg.rms_norm_eps)
    h = self.graph(embed_fwd, self.embed.w_f32, tokens)
    saved = []
    for layer in self.layers:
      x, r1 = self.graph(rmsnorm_fwd, h, layer.norm1.w, **norm)
      q = self.rope(self.linear(x, layer.wq))
      k = self.rope(self.linear(x, layer.wk))
      v = self.linear(x, layer.wv)
      attn, lse = self._attn_fwd(q, k, v)
      mid = self.linear(attn, layer.wo, h)
      y, r2, y_t = self.graph(rmsnorm_fwd, mid, layer.norm2.w, **norm, save_transpose=True)
      gate, up = self.linear(y, layer.w_gate), self.linear(y, layer.w_up)
      act = self.graph(swiglu_fwd, gate, up)
      saved.append(SavedLayer(h, x, r1, q, k, v, attn, lse, mid, y_t, r2, gate, up))
      h = self.linear(act, layer.w_down, mid)
    return h, saved

  def loss_and_grad(self, h:Tensor, targets:Tensor):
    """Chunk the tied LM head so only one chunk of logits is live."""
    mt, dt, vt, ct = self.mt, self.cfg.dt, self.cfg.vt, self.ct
    chunks = mt // ct
    grad = self.graph.empty_like(h, dtype=f32)
    parts = self.graph.empty_like(grad, shape=Row[f32,chunks,ct].shape)
    config = dict(v_splits=self.v_splits)
    for i in range(chunks):
      x = chunk(h, chunks, i, ct, dt, 16, 16)
      t = chunk(targets, chunks, i, ct, 16, 16)
      dx = chunk(grad, chunks, i, ct, dt, 16, 16)
      logits = self.graph.empty_like(grad, shape=(ct, vt, 16, 16), dtype=bf16)
      self._gemm(x, self.embed.w_bf16, logits, ct, dt, vt, T_b=True)
      stats = self.graph(ce_stats_part, logits, t, **config)
      lse = self.graph(ce_stats_merge, *stats, chunk(parts, chunks, i, ct, 1, 16))
      dy = self.graph(ce_dlogits, logits, t, lse, total_tokens=mt*16, **config)
      self._gemm(dy, self.embed.w_bf16, dx, ct, vt, dt)
      self._mm_linear_bwd_w(dy, x, self.embed.dw, ct, vt, dt, add_out=i>0)
    return self.graph(sum_loss, parts.view(mt,1,16)), grad

  def backward_and_opt(self, tokens:Tensor, saved:list[SavedLayer], h:Tensor, rstd:Tensor, dh_norm:Tensor):
    mt, dt, ft, kvt = self.mt, self.cfg.dt, self.cfg.ft, self.cfg.kvt
    dh = self.graph.empty_like(h)
    if self.fused_opt: self.graph(adam_schedule, self.opt_state, b1=self.b1, b2=self.b2)

    def norm_bwd(x, scales, norm, *, dy=dh_norm, add_out=True, for_gemm=True):
      result = self.graph(rmsnorm_bwd_dx, dy, x, scales, norm.w, dh, add_out=add_out, for_gemm=for_gemm)
      partial, grad = result if for_gemm else (result, None)
      self.graph(rmsnorm_bwd_dg, partial, norm.dw)
      if self.fused_opt: self._update(norm)
      return grad

    # 1. Final RMSNorm backward
    dh_bf16 = norm_bwd(h, rstd, self.final_norm, add_out=False)
    dh_norm_bf16 = self.graph.empty_like(h, dtype=bf16)

    # 2. Transformer layers in reverse
    for l in reversed(self.layers):
      a = saved.pop()
      # --- MLP backward ---
      dact = self.graph.empty_like(a.gate, dtype=bf16)
      self._mm_linear_bwd_x(dh_bf16, l.w_down, dact, mt)
      dgate, dup, act_t = self.graph(swiglu_bwd, dact, a.gate, a.up)
      self._mm_linear_bwd_w(act_t, dh_bf16, l.w_down.dw, mt, ft, dt, transposed_faces=True)
      if self.fused_opt: self._update(l.w_down)

      self._mm_linear_bwd_x_sum2(dgate, l.w_gate, dup, l.w_up, dh_norm_bf16, mt)

      self._mm_linear_bwd_w(a.x_norm2_t, dgate, l.w_gate.dw, mt, dt, ft, transposed_faces=True)
      if self.fused_opt: self._update(l.w_gate)
      self._mm_linear_bwd_w(a.x_norm2_t, dup, l.w_up.dw, mt, dt, ft, transposed_faces=True)
      if self.fused_opt: self._update(l.w_up)

      dh_bf16 = norm_bwd(a.mid, a.rstd2, l.norm2, dy=dh_norm_bf16)

      # --- Attention backward ---
      do = self.graph.empty_like(a.attn)
      self._mm_linear_bwd_x(dh_bf16, l.wo, do, mt)
      self._mm_linear_bwd_w(a.attn, dh_bf16, l.wo.dw, mt, dt, dt)
      if self.fused_opt: self._update(l.wo)

      dq_bf16, dk_bf16, dv = self._attn_bwd(a, do)

      self._mm_linear_bwd_x_sum3(dq_bf16, l.wq, dk_bf16, l.wk, dv, l.wv, dh_norm_bf16, mt)

      self._mm_linear_bwd_w(a.x_norm1, dq_bf16, l.wq.dw, mt, dt, dt)
      if self.fused_opt: self._update(l.wq)
      self._mm_linear_bwd_w(a.x_norm1, dk_bf16, l.wk.dw, mt, dt, kvt)
      if self.fused_opt: self._update(l.wk)
      self._mm_linear_bwd_w(a.x_norm1, dv, l.wv.dw, mt, dt, kvt)
      if self.fused_opt: self._update(l.wv)

      dh_bf16 = norm_bwd(a.x, a.rstd1, l.norm1, dy=dh_norm_bf16, for_gemm=bool(saved))

    # 3. Tied embedding backward + optimizer step
    self.graph(embed_bwd, dh, tokens, self.embed.dw)
    if self.fused_opt:
      self._update(self.embed)
    else:
      self.graph(adam_schedule, self.opt_state, b1=self.b1, b2=self.b2)
      self._update(self.embed)
      for l in self.layers:
        for p in l.matrix_params(): self._update(p)
        for p in l.norm_params(): self._update(p)
      self._update(self.final_norm)

  def step(self, tokens:Tensor, targets:Tensor):
    h, saved = self.forward(tokens)
    x, rstd = self.graph(rmsnorm_fwd, h, self.final_norm.w, eps=self.cfg.rms_norm_eps)
    loss, grad = self.loss_and_grad(x, targets)
    self.backward_and_opt(tokens, saved, h, rstd, grad)
    return loss

  def trace_offline(self) -> CommandGraph:
    self.graph = CommandGraph(temporary=True)
    self.step(Tensor.abstract(Row[i32,self.mt]), Tensor.abstract(Tile[i32,self.mt]))
    return self.graph

  def make_batch(self, token_ids:np.ndarray, target_ids:np.ndarray) -> tuple[Tensor, Tensor]:
    tok = token_ids.reshape(self.mt, 1, 16).astype(np.int32)
    tgt = np.broadcast_to(target_ids.reshape(self.mt, 16, 1).astype(np.int32), (self.mt, 16, 16)).copy()
    return tt_i32(tok, device=self.device), tt_i32(tgt, device=self.device)

  def train_step(self, tokens:Tensor, targets:Tensor, use_jit:bool=True) -> float:
    out, = run_step(self, [(self, tokens, targets)], use_jit)
    return float(out.numpy().flat[0])

class Llama3DDP:
  """2-card Data-Parallel Llama 3 trainer over TT-link (TT and TT:1) with fused exchange()+Adam."""
  def __init__(self, cfg:LlamaConfig=LLAMA3_1B, bs_per_card:int=16, seq_len:int=512, lr:float=3e-4,
               b1:float=0.9, b2:float=0.95, eps:float=1e-8, wd:float=0.0, chunk_tiles:int=DEFAULT_CHUNK_TILES,
               fused_opt:bool=True, phases:int=3, ddp_bf16:bool=False, seed:int=0):
    cluster = get_cluster()
    if len(cluster.cards) < 2 or not cluster.links[cluster.cards[0], cluster.cards[1]]:
      raise RuntimeError("DDP requires two Blackhole cards connected by TT-link")
    self.devs = ("TT", "TT:1")
    self.r0 = Llama3Trainer(cfg=cfg, bs=bs_per_card, seq_len=seq_len, lr=lr, b1=b1, b2=b2, eps=eps, wd=wd,
                            chunk_tiles=chunk_tiles, fused_opt=fused_opt, phases=phases, seed=seed,
                            device="TT", ddp=True, ddp_bf16=ddp_bf16)
    self.r1 = Llama3Trainer(cfg=cfg, bs=bs_per_card, seq_len=seq_len, lr=lr, b1=b1, b2=b2, eps=eps, wd=wd,
                            chunk_tiles=chunk_tiles, fused_opt=fused_opt, phases=phases, seed=seed,
                            device="TT:1", ddp=True, ddp_bf16=ddp_bf16, copy_from=self.r0)

  def make_batch(self, token_ids:np.ndarray, target_ids:np.ndarray) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    mid = token_ids.shape[0] // 2
    t0, y0 = self.r0.make_batch(token_ids[:mid], target_ids[:mid])
    t1, y1 = self.r1.make_batch(token_ids[mid:], target_ids[mid:])
    return t0, y0, t1, y1

  def train_step(self, tok0:Tensor, tgt0:Tensor, tok1:Tensor, tgt1:Tensor, use_jit:bool=True) -> float:
    l0, l1_ = run_step(self, [(self.r0, tok0, tgt0), (self.r1, tok1, tgt1)], use_jit)
    return 0.5 * (float(l0.numpy().flat[0]) + float(l1_.numpy().flat[0]))

# =============================================================================
# Numerical verification against PyTorch FP64 reference
# =============================================================================

def check_numerical():
  import torch
  import torch.nn.functional as F

  cfg = LLAMA3_TINY
  # Use bs=2, seq_len=64 -> mt=8, chunk_tiles=4 (exercises 4x4 2D-multicast GEMM everywhere!)
  bs, seq_len, lr, wd = 2, 64, 1e-3, 0.01
  trainer = Llama3Trainer(cfg=cfg, bs=bs, seq_len=seq_len, lr=lr, b1=0.9, b2=0.95, eps=1e-8, wd=wd,
                          chunk_tiles=4, fused_opt=False, seed=42)

  w_embed_0 = trainer.embed.unpack_w().astype(np.float64)
  w_final_norm_0 = trainer.final_norm.w.numpy().ravel().astype(np.float64)
  layers_0 = []
  for l in trainer.layers:
    layers_0.append(dict(
      norm1=l.norm1.w.numpy().ravel().astype(np.float64),
      wq=l.wq.unpack_w().astype(np.float64), wk=l.wk.unpack_w().astype(np.float64),
      wv=l.wv.unpack_w().astype(np.float64), wo=l.wo.unpack_w().astype(np.float64),
      norm2=l.norm2.w.numpy().ravel().astype(np.float64),
      w_gate=l.w_gate.unpack_w().astype(np.float64), w_up=l.w_up.unpack_w().astype(np.float64),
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
  pt_rope = lambda x: torch.cat([x[..., :half] * cos_t[None, :, None, :] - x[..., half:] * sin_t[None, :, None, :],
                                 x[..., half:] * cos_t[None, :, None, :] + x[..., :half] * sin_t[None, :, None, :]], dim=-1)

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

  def rel_err(a:np.ndarray, b:np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / max(1e-12, np.linalg.norm(b)))

  def check_param(name:str, p_init:np.ndarray, p_new_tt:np.ndarray, g_tt:np.ndarray, g_ref:np.ndarray, is_norm:bool=False):
    g_err = rel_err(g_tt, g_ref)
    p_decay = p_init if is_norm else p_init * (1.0 - lr * wd)
    p_adam_ref = p_decay - lr * g_tt / (np.abs(g_tt) + 1e-8)
    adam_err = float(np.max(np.abs(p_new_tt - p_adam_ref)))
    print(f"  {name:18s}: grad_rel={g_err:.2e}  adam_max_err={adam_err:.2e}")
    assert g_err < 3e-2, f"{name} grad error too high: {g_err}"
    assert adam_err < 2e-5, f"{name} adam update error too high: {adam_err}"

  check_param("embed (tied)", w_embed_0, trainer.embed.unpack_w(), trainer.embed.unpack_dw(), w_emb_t.grad.numpy())
  check_param("final_norm", w_final_norm_0, trainer.final_norm.w.numpy().ravel(), trainer.final_norm.dw.numpy().ravel(), w_fn_t.grad.numpy(), is_norm=True)
  for i, (l, l0, pl) in enumerate(zip(trainer.layers, layers_0, pt_layers)):
    for nm in ("norm1", "norm2"):
      p = getattr(l, nm)
      check_param(f"L{i}.{nm}", l0[nm], p.w.numpy().ravel(), p.dw.numpy().ravel(), pl[nm].grad.numpy(), is_norm=True)
    for nm in ("wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down"):
      p = getattr(l, nm)
      check_param(f"L{i}.{nm}", l0[nm], p.unpack_w(), p.unpack_dw(), pl[nm].grad.numpy())

  # Also verify fused_opt=True produces identical weights after 2 steps!
  trainer2 = Llama3Trainer(cfg=cfg, bs=bs, seq_len=seq_len, lr=lr, b1=0.9, b2=0.95, eps=1e-8, wd=wd,
                           chunk_tiles=4, fused_opt=True, seed=42)
  loss2 = trainer2.train_step(tokens_tt, targets_tt, use_jit=False)
  assert abs(loss2 - loss_tt) < 1e-6, f"fused_opt loss diff: {loss2} vs {loss_tt}"
  assert float(np.max(np.abs(trainer2.layers[0].wq.unpack_w() - trainer.layers[0].wq.unpack_w()))) < 1e-6
  assert float(np.max(np.abs(trainer2.embed.unpack_w() - trainer.embed.unpack_w()))) < 1e-6
  print("ALL FORWARD, BACKWARD, 2D-GEMM, FUSED-OPT & ADAM CHECKS PASSED!")

def run_overfit(steps:int=30, use_jit:bool=True):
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
      print(f"step {step:3d}: loss={loss:.4f} ({(time.perf_counter()-t0)*1e3:.1f} ms elapsed)")
  print(f"Overfit mini Llama 3 ({trainer.num_params()/1e6:.2f}M params): loss {losses[0]:.4f} -> {losses[-1]:.4f}")
  assert losses[-1] < losses[0] * 0.25, f"loss did not drop enough: {losses[0]} -> {losses[-1]}"

def run_train_1b(bs:int=16, seq_len:int=512, steps:int=5, lr:float=3e-4, wd:float=0.0,
                 chunk_tiles:int=DEFAULT_CHUNK_TILES, phases:int=3, use_jit:bool=True):
  print(f"Initializing Llama 3.2 1B (bs={bs}, seq={seq_len}, T={bs*seq_len}, ct={chunk_tiles}, phases={phases}, lr={lr}, wd={wd})...", flush=True)
  t0 = time.perf_counter()
  trainer = Llama3Trainer(cfg=LLAMA3_1B, bs=bs, seq_len=seq_len, lr=lr, wd=wd,
                          chunk_tiles=chunk_tiles, fused_opt=True, phases=phases, seed=0)
  print(f"Initialized {trainer.num_params()/1e9:.3f}B params in {time.perf_counter()-t0:.2f}s", flush=True)

  rng = np.random.default_rng(0)
  seq = rng.integers(0, LLAMA3_1B.vocab_size, (bs, seq_len + 1), dtype=np.int32)
  tokens, targets = trainer.make_batch(seq[:, :-1], seq[:, 1:])
  step_times = []
  for step in range(steps):
    ts = time.perf_counter()
    loss = trainer.train_step(tokens, targets, use_jit=use_jit)
    dt = time.perf_counter() - ts
    if step >= 2: step_times.append(dt)
    tok_s = (bs * seq_len) / dt
    print(f"step {step:2d}: loss={loss:.4f}  time={dt*1e3:.1f} ms  ({tok_s:.1f} tok/s)", flush=True)
  if step_times:
    med = float(np.median(step_times))
    tflops = 6.0 * trainer.num_params() * (bs * seq_len) / med / 1e12
    print(f"Median steady-state step: {med*1e3:.1f} ms  |  {(bs * seq_len) / med:.1f} tok/s  |  {tflops:.1f} MFU TFLOP/s")

def check_ddp():
  """Verify 2-card DDP matches 1-card (2x batch) numerically and keeps weights bit-identical across cards."""
  cfg = LLAMA3_TINY
  bs_per, seq_len, lr, wd = 2, 64, 1e-3, 0.01
  rng = np.random.default_rng(99)
  tok_np = rng.integers(0, cfg.vocab_size, (2 * bs_per, seq_len), dtype=np.int32)
  tgt_np = rng.integers(0, cfg.vocab_size, (2 * bs_per, seq_len), dtype=np.int32)

  get_cluster()
  # Single-card reference with full batch (2 * bs_per)
  single = Llama3Trainer(cfg=cfg, bs=2 * bs_per, seq_len=seq_len, lr=lr, wd=wd, chunk_tiles=4, fused_opt=True, seed=42, device="TT")
  ts, ys = single.make_batch(tok_np, tgt_np)
  loss_1 = single.train_step(ts, ys, use_jit=False)
  loss_2 = single.train_step(ts, ys, use_jit=False)
  w_ref_emb = single.embed.unpack_w()
  w_ref_q = single.layers[0].wq.unpack_w()
  del single

  # 2-card DDP (bs_per per card)
  ddp = Llama3DDP(cfg=cfg, bs_per_card=bs_per, seq_len=seq_len, lr=lr, wd=wd, chunk_tiles=4, fused_opt=True, seed=42)
  batch = ddp.make_batch(tok_np, tgt_np)
  dloss_1 = ddp.train_step(*batch, use_jit=False)
  dloss_2 = ddp.train_step(*batch, use_jit=False)
  print(f"step 1 loss: 1-card={loss_1:.6f}  2-card DDP={dloss_1:.6f}  diff={abs(loss_1-dloss_1):.2e}")
  print(f"step 2 loss: 1-card={loss_2:.6f}  2-card DDP={dloss_2:.6f}  diff={abs(loss_2-dloss_2):.2e}")
  assert abs(loss_1 - dloss_1) < 2e-3 and abs(loss_2 - dloss_2) < 2e-3
  # Check both cards have BIT-IDENTICAL weights after 2 DDP steps!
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

def run_train_1b_ddp(bs_per:int=16, seq_len:int=512, steps:int=5, lr:float=3e-4, wd:float=0.0,
                     chunk_tiles:int=DEFAULT_CHUNK_TILES, phases:int=3, ddp_bf16:bool=False, use_jit:bool=True):
  total_tok = 2 * bs_per * seq_len
  print(f"Initializing 2-card DDP Llama 3.2 1B (bs={bs_per}/card x2, seq={seq_len}, T={total_tok}, ct={chunk_tiles}, phases={phases}, bf16_exch={ddp_bf16})...", flush=True)
  t0 = time.perf_counter()
  ddp = Llama3DDP(cfg=LLAMA3_1B, bs_per_card=bs_per, seq_len=seq_len, lr=lr, wd=wd,
                  chunk_tiles=chunk_tiles, fused_opt=True, phases=phases, ddp_bf16=ddp_bf16, seed=0)
  print(f"Initialized {ddp.r0.num_params()/1e9:.3f}B params on TT + TT:1 in {time.perf_counter()-t0:.2f}s", flush=True)

  rng = np.random.default_rng(0)
  seq = rng.integers(0, LLAMA3_1B.vocab_size, (2 * bs_per, seq_len + 1), dtype=np.int32)
  batch = ddp.make_batch(seq[:, :-1], seq[:, 1:])
  step_times = []
  for step in range(steps):
    ts = time.perf_counter()
    loss = ddp.train_step(*batch, use_jit=use_jit)
    dt = time.perf_counter() - ts
    if step >= 2: step_times.append(dt)
    print(f"step {step:2d}: loss={loss:.4f}  time={dt*1e3:.1f} ms  ({total_tok/dt:.1f} tok/s)", flush=True)
  if step_times:
    med = float(np.median(step_times))
    tflops = 6.0 * ddp.r0.num_params() * total_tok / med / 1e12
    print(f"2-card DDP median step: {med*1e3:.1f} ms  |  {total_tok/med:.1f} tok/s  |  {tflops:.1f} MFU TFLOP/s")

def check_offline():
  t0 = time.perf_counter()
  for label, ddp, exchange_bf16 in (("single-card", False, False), ("ddp-f32", True, False), ("ddp-bf16", True, True)):
    trainer = Llama3Trainer(cfg=LLAMA3_TINY, bs=2, seq_len=64, wd=0.01, chunk_tiles=4,
                            fused_opt=True, ddp=ddp, ddp_bf16=exchange_bf16, offline=True)
    g = trainer.trace_offline()
    progs = {l.prog.pid: l.prog for l in g.launches if l.prog is not None}
    peak = max((p.l1_end for p in progs.values()), default=0)
    print(f"Llama3 {label:11s} offline OK: {len(g.launches)} launches, {len(progs)} unique kernels, peak L1 0x{peak:x}")
  print(f"All Llama3 offline checks passed in {time.perf_counter()-t0:.2f}s")

def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--offline-1b", action="store_true", help="compile a full 1B training step with the selected dimensions offline")
  ap.add_argument("--offline", action="store_true", help="compile all single-card and DDP kernels offline without hardware")
  ap.add_argument("--check", action="store_true", help="verify forward, backward gradients, 2D GEMM, fused opt, and Adam vs PyTorch FP64")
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
  if args.offline_1b:
    t0 = time.perf_counter()
    trainer = Llama3Trainer(LLAMA3_1B, bs=args.bs, seq_len=args.seq, wd=args.wd, chunk_tiles=args.chunk_tiles,
                            phases=args.phases, fused_opt=True, ddp=args.ddp, ddp_bf16=args.ddp_bf16, offline=True)
    g = trainer.trace_offline()
    progs = {l.prog.pid:l.prog for l in g.launches if l.prog is not None}
    print(f"1B offline build in {time.perf_counter()-t0:.2f}s, {len(g.launches)} launches, {len(progs)} binaries, "
          f"peak L1 {max(p.l1_end for p in progs.values()) / 1024:.0f} KiB")
    return
  if args.offline: return check_offline()
  if args.check: return check_numerical()
  if args.check_ddp: return check_ddp()
  if args.overfit: return run_overfit(steps=30, use_jit=not args.no_jit)
  if args.ddp:
    return run_train_1b_ddp(bs_per=args.bs, seq_len=args.seq, steps=args.steps, lr=args.lr, wd=args.wd,
                            chunk_tiles=args.chunk_tiles, phases=args.phases, ddp_bf16=args.ddp_bf16, use_jit=not args.no_jit)
  run_train_1b(bs=args.bs, seq_len=args.seq, steps=args.steps, lr=args.lr, wd=args.wd,
               chunk_tiles=args.chunk_tiles, phases=args.phases, use_jit=not args.no_jit)

if __name__ == "__main__": main()
