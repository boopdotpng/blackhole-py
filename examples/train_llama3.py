"""Llama 3.2 1B trainer (forward, backward, and Adam optimizer) on Blackhole in tinybh.dsl.

Weights are stored tilized as [NB, KT, 4_n, 16_k, 16_n] (linear) and [DB, VT, 4_d, 16_v, 16_d] (tied embed/lm_head),
feeding a 2D-multicast 4x4-MVMUL GEMM. Activations are read directly in row-major tile order.

Verify vs PyTorch FP64:  python3 -m examples.train_llama3 --check
Overfit mini Llama 3:    python3 -m examples.train_llama3 --overfit
Check two cards:         TT_LINK=11 python3 -m examples.train_llama3 --check-ddp
Train full Llama 3 1B:   python3 -m examples.train_llama3 --bs 16 --seq 512 --steps 5
"""
from __future__ import annotations
import argparse, math, time
from dataclasses import dataclass
import numpy as np
from tinybh import (Device, Tensor, TinyJit, core_x, core_y, cores, dst, dst_bcast, dst_reduce, dtypes, elwadd, exchange, grid,
                    kernel, l1, loop, mcast_col, mcast_row, mvmul, pack, scalar, sfpu, share, tileize, tiles, transpose, when)
from tinybh import Broadcast, L, M, Ops, UOp, empty_like, grid_jobs

F32, BF16, I32 = dtypes.float32, dtypes.bfloat16, dtypes.int32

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
LLAMA3_TINY = LlamaConfig(vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=32, rope_scaling=False)

# =============================================================================
# Helpers
# =============================================================================

def sum_rows(x:UOp, out:UOp) -> UOp:
  """Sum the 16 rows of each tile of x into out (rows=1), keeping all 16 columns separate, in FP32."""
  return sfpu(lambda v: L.fold_rows(L.at(v, 0, 0) + L.at(v, 0, 4) + L.at(v, 0, 8) + L.at(v, 0, 12), Ops.ADD, 4), x, like=out)

def pick_blk(n:int, cap:int=4) -> int:
  for b in range(min(cap, n), 0, -1):
    if n % b == 0: return b
  return 1

def pick_ddp_plan(n_tiles:int, *, max_nc:int=64, max_chunk:int=64, min_blk:int=4) -> tuple[int, int]:
  """Pick (nc, chunk) for fixed-trip TT-link exchange() in DDP Adam kernels."""
  # Prefer exact division so zero padding is needed, maximizing chunk size (64 KiB/worker -> ~46.5 GB/s each way)
  for nc in (max_nc, 32, 16, 8, 4, 2, 1):
    if nc > grid().workers: continue
    for ch in (max_chunk, 48, 32, 16, 8, 4, 2, 1):
      if ch < min_blk and n_tiles >= min_blk: continue
      if n_tiles % (nc * ch) == 0: return nc, ch
  ch = pick_blk(n_tiles, min(max_chunk, min_blk))
  nc = min(max_nc, grid().workers, max(1, n_tiles // ch))
  return nc, ch

def pick_gemm_plan(mb:int, nb:int, kt:int, c_bf16:bool) -> tuple[int, int, int]|None:
  """Pick (rm, rn, slab) for 13x10 2D-multicast 4x4-MVMUL GEMM, or None for tiny shapes."""
  cols = grid().cols - 1
  if cols < 1 or mb < 1 or nb < 1 or kt < 4: return None
  # Prefer larger rm x rn (up to 4x4 = 256x256 outputs/core) while keeping all 10x13 cores busy
  rm = next((r for r in (4, 2, 1) if r <= mb and mb % r == 0 and (mb // r >= 10 or r == 1)), 1)
  rn = next((r for r in (4, 2, 1) if r <= nb and nb % r == 0 and (nb // r >= cols or r == 1)), 1)
  slab = next((s for s in (16, 8, 4) if s <= kt and kt % s == 0), 0)
  if not slab: return None
  c_bytes = 16 * (512 if c_bf16 else 1024)
  while rm * rn * c_bytes + (2 * rn * slab * 4 + 4 * slab * 4) * 512 > 950_000:
    if slab > 4: slab //= 2
    elif rn > 1: rn //= 2
    elif rm > 1: rm //= 2
    else: break
  return rm, rn, slab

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
# Kernels (all in tinybh.dsl)
# =============================================================================
# Activations: [MT, CT, 16_m, 16_c] (MT = B * S // 16, MB = MT // 4).
# Tilized linear weights: [NB, KT, 4_n, 16_k, 16_n] (same storage as [NB, KB, 4_k, 4_n, 16_k, 16_n]).
# Tilized tied embed/lm_head weight: [DB, VT, 4_d, 16_v, 16_d] (same storage as [DB, VB, 4_v, 4_d, 16_v, 16_d]).
# Norm weights: [DT, 1, 16] FP32.

@kernel
def zero_tiles(buf, *, n_tiles, rows, is_bf16):
  blk = pick_blk(n_tiles, 4)
  jobs = n_tiles // blk
  dt = BF16 if is_bf16 else F32
  B = tiles(buf, jobs, blk, rows=rows, dtype=dt)
  z = dst(blk, at=0, rows=rows, depth=1)
  z[:] = 0.0
  lz = l1(z, dtype=dt)
  for j in grid_jobs(jobs):
    B[j] = lz

# Transposing faces changes their contents. Plain strided views go directly to share().
@kernel(out=lambda x, *, mb, kt: empty_like(x, shape=(mb, kt, 4, 16, 16)))
def repack_4m(src, dst_buf, *, mb, kt):
  """[mb, 4_m, kt, 16, 16] -> [mb, kt, 4_m, 16, 16] BF16 for contiguous 32 KiB row shares."""
  S, D = tiles(src, mb, 4, kt, dtype=BF16), tiles(dst_buf, mb, kt, 4, dtype=BF16)
  for job in grid_jobs(mb * kt):
    m, k = job // kt, job % kt
    D[m, k] = l1(S[m, :, k], depth=4)

@kernel(out=lambda x, *, mt, kb: empty_like(x, shape=(kb, mt, 4, 16, 16)))
def repack_t4(src, dst_buf, *, mt, kb):
  """[mt, kb, 4_k, 16_m, 16_k] -> [kb, mt, 4_k, 16_k, 16_m] BF16 (face-transposed)."""
  jobs = kb * mt
  S, D = tiles(src, mt, kb, 4, dtype=BF16), tiles(dst_buf, kb, mt, 4, dtype=BF16)
  z = dst(4, at=4, depth=1)
  z[:] = 0.0
  zl = l1(z, dtype=BF16)
  for job in grid_jobs(jobs):
    k, m = job // mt, job % mt
    ls = l1(S[m, k], depth=4)
    d = dst(4, at=0, depth=1)
    d[:] = elwadd(transpose(ls), zl)
    D[k, m] = l1(d, dtype=BF16, depth=4)

@kernel(out=lambda x, *, kb, nb: empty_like(x, shape=(kb, nb*4, 4, 16, 16)))
def repack_wt(src, dst_buf, *, kb, nb):
  """Tilized weight transpose: [nb, kb, 4_k, 4_n, 16_k, 16_n] -> [kb, nb, 4_n, 4_k, 16_n, 16_k] BF16."""
  jobs = kb * nb
  S, D = tiles(src, nb, kb, 4, 4, dtype=BF16), tiles(dst_buf, kb, nb, 4, 4, dtype=BF16)
  z = dst(4, at=4, depth=1)
  z[:] = 0.0
  zl = l1(z, dtype=BF16)
  for job in grid_jobs(jobs):
    k, n = job // nb, job % nb
    for ni in loop(4):
      ls = l1(S[n, k, :, ni], depth=4)
      d = dst(4, at=0, depth=1)
      d[:] = elwadd(transpose(ls), zl)
      D[k, n, ni] = l1(d, dtype=BF16, depth=4)

# ***** 2D multicast GEMM *****

@kernel
def gemm_4x4(a, b, c_out, *residual, mb, nb, kt, rm, rn, slab, out_bf16, add_out, tilized_out, phases):
  """Rows share A on NoC0, columns share B on NoC1. Only the transposed operand is prepacked.
  tilized_out=False -> C[mb, 4_m, nb, 4_n]; tilized_out=True -> C[nb, mb, 4_m, 4_n] (exact weight layout!)."""
  gr, gc = 10, min(grid().cols - 1, nb // rn)
  cores(gc * gr)
  cx, cy = core_x(), core_y()
  row_g, col_g = mcast_row(gc), mcast_col(gr)
  n_slabs = kt // slab
  m_steps, n_steps = -(-(mb // rm) // gr), -(-(nb // rn) // gc)
  c_dt = BF16 if out_bf16 else F32
  A = tiles(a, mb // rm, rm, n_slabs, slab, 4)
  B = tiles(b, n_slabs, slab, nb // rn, rn, 4) if tilized_out else tiles(b, nb // rn, rn, n_slabs, slab, 4)
  C = tiles(c_out, nb // rn, rn, mb // rm, rm, 4, 4, dtype=c_dt) if tilized_out else tiles(c_out, mb // rm, rm, 4, nb // rn, rn, 4, dtype=c_dt)
  R = residual[0].reshape(C.shape) if residual else C
  for ms in loop(m_steps):
    row = ms * gr + cy
    for ns in loop(n_steps):
      col = ns * gc + cx
      valid = (row < mb // rm) & (col < nb // rn)
      # Padded workers participate in the same multicasts, but never touch C.
      mi, ni = row.minimum(mb // rm - 1), col.minimum(nb // rn - 1)
      c_l1 = l1(rm, rn, 4, 4, dtype=c_dt)
      if add_out or residual:
        with when(valid):
          for r in loop(rm):
            for j in loop(rn): c_l1[r, j] = C[col, j, row, r] if tilized_out else R[row, r, :, col, j, :]
      for sl in loop(n_slabs):
        lb = l1(rn, slab, 4, dtype=BF16, depth=2)
        for j in loop(rn): lb[j] = share(B[sl, :, ni, j] if tilized_out else B[ni, j, sl], col_g)
        for r in loop(rm):
          la = l1(share(A[mi, r, sl], row_g), depth=4)
          for j in loop(rn):
            d = dst(4, 4, at=0, depth=2)
            d[:] = 0
            for k in loop(slab): d += mvmul(lb[j, k], la[k], phases=phases)
            c_l1[r, j] = pack(d, l1_acc=True if add_out or residual else (sl > 0))
      with when(valid):
        for r in loop(rm):
          for j in loop(rn):
            if tilized_out: C[col, j, row, r] = c_l1[r, j]
            else: C[row, r, :, col, j, :] = c_l1[r, j]

# Simple fallback GEMM for small M (e.g. mt < 4 in tiny unit tests where mb == 0)
@kernel
def gemm_small(a, b, c_out, *, mt, kt, nb, out_bf16, add_out):
  """C[mt, nb, 4] = (C +) A[mt, kt] @ B[nb, kt, 4] for mt < 4."""
  jobs = mt * nb
  out_dt = BF16 if out_bf16 else F32
  A, B, C = tiles(a, mt, kt, dtype=BF16), tiles(b, nb, kt, 4, dtype=BF16), tiles(c_out, mt, nb, 4, dtype=out_dt)
  for job in grid_jobs(jobs):
    m, n = job // nb, job % nb
    d = dst(1, 4, at=0, depth=1)
    if add_out: d[0] = l1(C[m, n])
    else: d[:] = 0
    for k in loop(kt):
      lb = l1(B[n, k], depth=4)
      la = l1(A[m, k:k+1], depth=4)
      d += mvmul(lb, la)
    C[m, n] = l1(d[0], dtype=out_dt, depth=2)

@kernel
def gemm_small_res(a, b, res, c_out, *, mt, kt, nb):
  jobs = mt * nb
  A, B = tiles(a, mt, kt, dtype=BF16), tiles(b, nb, kt, 4, dtype=BF16)
  R, C = tiles(res, mt, nb, 4, dtype=F32), tiles(c_out, mt, nb, 4, dtype=F32)
  for job in grid_jobs(jobs):
    m, n = job // nb, job % nb
    d = dst(1, 4, at=0, depth=1)
    d[0] = l1(R[m, n])
    for k in loop(kt):
      lb = l1(B[n, k], depth=4)
      la = l1(A[m, k:k+1], depth=4)
      d += mvmul(lb, la)
    C[m, n] = l1(d[0], dtype=F32, depth=2)

# ***** RMSNorm forward & backward *****

@kernel(out=lambda x, gamma, *, mt, **_: (empty_like(x, dtype=BF16), empty_like(x, shape=(mt,16,16))))
def rmsnorm_fwd(x, gamma, y_bf16, rstd_out, *, mt, dt, eps):
  """y = x * rsqrt(mean(x^2) + eps) * gamma. x: [mt, dt] FP32; gamma: [dt, 1, 16] FP32; y_bf16: [mt, dt] BF16; rstd: [mt] FP32."""
  blk = pick_blk(dt, 4)
  nblk = dt // blk
  X, Y = tiles(x, mt, nblk, blk, dtype=F32), tiles(y_bf16, mt, nblk, blk, dtype=BF16)
  G, RSTD = tiles(gamma, nblk, blk, rows=1, dtype=F32), tiles(rstd_out, mt, 1, dtype=F32)
  inv_d = 1.0 / (dt * 16)
  for m in grid_jobs(mt):
    acc = dst(1, at=0, depth=1)
    acc[:] = 0.0
    for j in loop(nblk):
      lx = l1(X[m, j], depth=2)
      for t in range(blk):
        dx = dst(lx[t:t+1], at=1, depth=1)
        acc[:] = acc + dx * dx
    acc[:] = dst_reduce(acc, Ops.ADD, acc, axis=(2,))
    rstd = dst(1, at=2, depth=1)
    rstd[:] = M.rsqrt(acc * inv_d + eps)
    RSTD[m] = l1(rstd, depth=2)
    for j in loop(nblk):
      gr = dst(l1(G[j], depth=2), at=8, rows=1, depth=1)
      gb = dst(blk, at=12, depth=1)
      gb[:] = dst_bcast(gr, Broadcast.ROW, gb, row=0)
      dx = dst(l1(X[m, j], depth=2), at=4, depth=1)
      dx[:] = dx * rstd * gb
      Y[m, j] = l1(dx, dtype=BF16, depth=2)

@kernel
def rmsnorm_bwd_dx(dy, x, rstd_in, gamma, dx_out, *, mt, dt, add_out):
  """dx = (dx +) rstd * (dy * gamma - x * rstd^2 * mean(dy * gamma * x)). All FP32."""
  blk = pick_blk(dt, 4)
  nblk = dt // blk
  DY, X, DX = tiles(dy, mt, nblk, blk, dtype=F32), tiles(x, mt, nblk, blk, dtype=F32), tiles(dx_out, mt, nblk, blk, dtype=F32)
  G, RSTD = tiles(gamma, nblk, blk, rows=1, dtype=F32), tiles(rstd_in, mt, 1, dtype=F32)
  inv_d = 1.0 / (dt * 16)
  for m in grid_jobs(mt):
    rstd = dst(l1(RSTD[m], depth=2), at=0, depth=1)
    dot = dst(1, at=1, depth=1)
    dot[:] = 0.0
    for j in loop(nblk):
      gr = dst(l1(G[j], depth=2), at=2, rows=1, depth=1)
      gb = dst(blk, at=6, depth=1)
      gb[:] = dst_bcast(gr, Broadcast.ROW, gb, row=0)
      ldy = l1(DY[m, j], depth=2)
      lx = l1(X[m, j], depth=2)
      for t in range(blk):
        ddy = dst(ldy[t:t+1], at=10, depth=1)
        dx_ = dst(lx[t:t+1], at=11, depth=1)
        dot[:] = dot + ddy * gb[t:t+1] * dx_ * rstd
    dot[:] = dst_reduce(dot, Ops.ADD, dot, axis=(2,))
    dot[:] = dot * inv_d
    for j in loop(nblk):
      gr = dst(l1(G[j], depth=2), at=2, rows=1, depth=1)
      gb = dst(blk, at=6, depth=1)
      gb[:] = dst_bcast(gr, Broadcast.ROW, gb, row=0)
      ddy = dst(l1(DY[m, j], depth=2), at=12, depth=1)
      dx_ = dst(l1(X[m, j], depth=2), at=16, depth=1)
      dx_[:] = rstd * (ddy * gb - dx_ * rstd * dot)
      if add_out:
        dres = dst(l1(DX[m, j], depth=2), at=20, depth=1)
        dx_[:] = dx_ + dres
      DX[m, j] = l1(dx_, depth=2)

@kernel
def rmsnorm_bwd_dg(dy, x, rstd_in, dgamma_out, *, mt, dt):
  """dgamma[d] = sum_t dy[t, d] * x[t, d] * rstd[t]. Parallel over dt tiles (zero partial buffer)."""
  DY, X = tiles(dy, mt, dt, dtype=F32), tiles(x, mt, dt, dtype=F32)
  RSTD, DG = tiles(rstd_in, mt, 1, dtype=F32), tiles(dgamma_out, dt, 1, rows=1, dtype=F32)
  for d in grid_jobs(dt):
    acc = dst(1, at=0, depth=1)
    acc[:] = 0.0
    for m in loop(mt):
      ddy = dst(l1(DY[m, d:d+1], depth=2), at=1, depth=1)
      dx_ = dst(l1(X[m, d:d+1], depth=2), at=2, depth=1)
      rstd = dst(l1(RSTD[m], depth=2), at=3, depth=1)
      acc[:] = acc + ddy * dx_ * rstd
    r = dst(1, at=4, rows=1, depth=1)
    r[:] = sum_rows(acc, r)
    DG[d] = l1(r, depth=2)

# ***** Half-split RoPE (forward & backward) *****

@kernel(out=lambda x, cos, sin, **_: empty_like(x, dtype=BF16))
def rope_apply(x, cos_tab, sin_tab, y, *, bs, st, n_heads, hdt, inverse=False):
  """Apply half-split RoPE (or its inverse for backward) to [bs, st, n_heads, hdt, 16, 16]."""
  half = hdt // 2
  jobs = bs * st * n_heads
  X, Y = (t.reshape(bs, st, n_heads, 2, half, 16, 16) for t in (x, y))
  COS, SIN = tiles(cos_tab, st, half, dtype=F32), tiles(sin_tab, st, half, dtype=F32)
  for job in grid_jobs(jobs):
    b, s, h = job // (st * n_heads), (job // n_heads) % st, job % n_heads
    x1 = dst(l1(X[b, s, h, 0], depth=2), at=0, dtype=F32, depth=1)
    x2 = dst(l1(X[b, s, h, 1], depth=2), at=half, dtype=F32, depth=1)
    dc = dst(l1(COS[s], depth=2), at=2*half, depth=1)
    ds = dst(l1(SIN[s], depth=2), at=3*half, depth=1)
    y1 = dst(half, at=4*half, depth=1)
    y2 = dst(half, at=5*half, depth=1)
    if inverse:
      y1[:] = x1 * dc + x2 * ds
      y2[:] = x2 * dc - x1 * ds
    else:
      y1[:] = x1 * dc - x2 * ds
      y2[:] = x2 * dc + x1 * ds
    Y[b, s, h, 0] = y1
    Y[b, s, h, 1] = y2

# ***** Causal GQA FlashAttention forward & backward *****

@kernel(out=lambda q, k, v, *, bs, hq, st, **_: (empty_like(q), empty_like(q, shape=(bs,hq,st,16,16), dtype=F32)))
def attn_fwd(q, k, v, o_out, lse_out, *, bs, st, hq, hkv, hdt):
  """Causal GQA FlashAttention forward. Q, K, V, O in BF16; LSE in FP32 [bs, hq, st, 1, 16, 16]."""
  grp = hq // hkv
  scale = 1.0 / math.sqrt(hdt * 16)
  jobs = bs * hq * st
  Q = tiles(q, bs, st, hq, hdt, dtype=BF16)
  K = tiles(k, bs, st, hkv, hdt, dtype=BF16)
  V = tiles(v, bs, st, hkv, hdt, dtype=BF16)
  O = tiles(o_out, bs, st, hq, hdt, dtype=BF16)
  LSE = tiles(lse_out, bs, hq, st, 1, dtype=F32)
  row_i, col_i = L.lane() >> 4, L.lane() & 15
  for job in grid_jobs(jobs):
    b, h, qt = job // (hq * st), (job // st) % hq, job % st
    hk = h // grp
    lq = l1(Q[b, qt, h], depth=2)
    o = dst(hdt, at=0, depth=1)
    m = dst(1, at=hdt, depth=1)
    l = dst(1, at=hdt + 1, depth=1)
    o[:] = 0.0
    m[:] = -1e30
    l[:] = 0.0
    for kt in loop(qt + 1):
      lk = l1(K[b, kt, hk], depth=2)
      lv = l1(V[b, kt, hk], depth=2)
      s = dst(1, at=hdt + 2, depth=1)
      s[:] = 0
      for d in range(hdt): s += mvmul(transpose(lk[d:d+1]), lq[d:d+1])
      s[:] = s * scale
      with when(kt.eq(qt)):
        s[:] = (col_i > row_i).where(-1e30, s)
      m_new = dst(1, at=hdt + 3, depth=1)
      m_new[:] = dst_reduce(s, Ops.MAX, m_new, axis=(2,))
      m_new[:] = m.maximum(m_new)
      alpha = dst(1, at=hdt + 4, depth=1)
      alpha[:] = M.exp(m - m_new)
      p = dst(1, at=hdt + 5, depth=1)
      p[:] = M.exp(s - m_new)
      with when(kt.eq(qt)):
        p[:] = (col_i > row_i).where(0.0, p)
      p_sum = dst(1, at=hdt + 6, depth=1)
      p_sum[:] = dst_reduce(p, Ops.ADD, p_sum, axis=(2,))
      l[:] = l * alpha + p_sum
      o[:] = o * alpha
      m[:] = sfpu(lambda v: v, m_new)
      lp = l1(p, dtype=BF16, depth=2)
      o += mvmul(lv, lp)
    inv_l = dst(1, at=hdt + 2, depth=1)
    inv_l[:] = M.recip(l)
    o[:] = o * inv_l
    lse = dst(1, at=hdt + 3, depth=1)
    lse[:] = m + M.log2(l) * math.log(2)
    O[b, qt, h] = l1(o, dtype=BF16, depth=2)
    LSE[b, h, qt] = l1(lse, depth=2)

@kernel(out=lambda q, k, v, o, do, lse, **_: (empty_like(lse), empty_like(q, dtype=F32)))
def attn_bwd_dq(q, k, v, o_in, do_in, lse_in, d_out, dq_out, *, bs, st, hq, hkv, hdt):
  """FlashAttention backward pass 1: compute D = sum_d(dO * O) and dQ."""
  grp = hq // hkv
  scale = 1.0 / math.sqrt(hdt * 16)
  jobs = bs * hq * st
  Q = tiles(q, bs, st, hq, hdt, dtype=BF16)
  K = tiles(k, bs, st, hkv, hdt, dtype=BF16)
  V = tiles(v, bs, st, hkv, hdt, dtype=BF16)
  O = tiles(o_in, bs, st, hq, hdt, dtype=BF16)
  DO = tiles(do_in, bs, st, hq, hdt, dtype=BF16)
  LSE = tiles(lse_in, bs, hq, st, 1, dtype=F32)
  D_BUF = tiles(d_out, bs, hq, st, 1, dtype=F32)
  DQ = tiles(dq_out, bs, st, hq, hdt, dtype=F32)
  row_i, col_i = L.lane() >> 4, L.lane() & 15
  for job in grid_jobs(jobs):
    b, h, qt = job // (hq * st), (job // st) % hq, job % st
    hk = h // grp
    lq = l1(Q[b, qt, h], depth=2)
    ldo = l1(DO[b, qt, h], depth=2)
    lo = l1(O[b, qt, h], depth=2)
    lse = dst(l1(LSE[b, h, qt], depth=2), at=hdt, depth=1)
    d_val = dst(1, at=hdt + 1, depth=1)
    d_val[:] = 0.0
    for d in range(hdt):
      t1 = dst(ldo[d:d+1], at=hdt + 2, dtype=F32, depth=1)
      t2 = dst(lo[d:d+1], at=hdt + 3, dtype=F32, depth=1)
      d_val[:] = d_val + t1 * t2
    d_val[:] = dst_reduce(d_val, Ops.ADD, d_val, axis=(2,))
    D_BUF[b, h, qt] = l1(d_val, depth=2)
    dq = dst(hdt, at=0, depth=1)
    dq[:] = 0.0
    for kt in loop(qt + 1):
      lk = l1(K[b, kt, hk], depth=2)
      lv = l1(V[b, kt, hk], depth=2)
      s = dst(1, at=hdt + 2, depth=1)
      s[:] = 0
      for d in range(hdt): s += mvmul(transpose(lk[d:d+1]), lq[d:d+1])
      s[:] = s * scale
      p = dst(1, at=hdt + 3, depth=1)
      p[:] = M.exp(s - lse)
      with when(kt.eq(qt)):
        p[:] = (col_i > row_i).where(0.0, p)
      dp = dst(1, at=hdt + 2, depth=1)
      dp[:] = 0
      for d in range(hdt): dp += mvmul(transpose(lv[d:d+1]), ldo[d:d+1])
      ds = dst(1, at=hdt + 4, depth=1)
      ds[:] = p * (dp - d_val) * scale
      lds = l1(ds, dtype=BF16, depth=2)
      dq += mvmul(lk, lds)
    DQ[b, qt, h] = l1(dq, depth=2)

@kernel(out=lambda q, k, v, *args, **_: (empty_like(k, dtype=F32), empty_like(v, dtype=F32)))
def attn_bwd_dkv(q, k, v, do_in, lse_in, d_in, dk_out, dv_out, *, bs, st, hq, hkv, hdt):
  """FlashAttention backward pass 2: compute dK and dV per KV head (race-free over GQA group)."""
  grp = hq // hkv
  scale = 1.0 / math.sqrt(hdt * 16)
  jobs = bs * hkv * st
  Q = tiles(q, bs, st, hq, hdt, dtype=BF16)
  K = tiles(k, bs, st, hkv, hdt, dtype=BF16)
  V = tiles(v, bs, st, hkv, hdt, dtype=BF16)
  DO = tiles(do_in, bs, st, hq, hdt, dtype=BF16)
  LSE = tiles(lse_in, bs, hq, st, 1, dtype=F32)
  D_BUF = tiles(d_in, bs, hq, st, 1, dtype=F32)
  DK = tiles(dk_out, bs, st, hkv, hdt, dtype=F32)
  DV = tiles(dv_out, bs, st, hkv, hdt, dtype=F32)
  z = dst(1, at=2*hdt + 6, depth=1)
  z[:] = 0.0
  zl = l1(z, dtype=BF16)
  row_i, col_i = L.lane() >> 4, L.lane() & 15
  for job in grid_jobs(jobs):
    b, hk, kt = job // (hkv * st), (job // st) % hkv, job % st
    lk = l1(K[b, kt, hk], depth=2)
    lv = l1(V[b, kt, hk], depth=2)
    dk = dst(hdt, at=0, depth=1)
    dv = dst(hdt, at=hdt, depth=1)
    dk[:] = 0.0
    dv[:] = 0.0
    for g in loop(grp):
      h = hk * grp + g
      for q_off in loop(st - kt):
        qt = kt + q_off
        lq = l1(Q[b, qt, h], depth=2)
        ldo = l1(DO[b, qt, h], depth=2)
        lse = dst(l1(LSE[b, h, qt], depth=2), at=2*hdt, depth=1)
        d_val = dst(l1(D_BUF[b, h, qt], depth=2), at=2*hdt + 1, depth=1)
        s = dst(1, at=2*hdt + 2, depth=1)
        s[:] = 0
        for d in range(hdt): s += mvmul(transpose(lk[d:d+1]), lq[d:d+1])
        s[:] = s * scale
        p = dst(1, at=2*hdt + 3, depth=1)
        p[:] = M.exp(s - lse)
        with when(q_off.eq(0)):
          p[:] = (col_i > row_i).where(0.0, p)
        dp = dst(1, at=2*hdt + 2, depth=1)
        dp[:] = 0
        for d in range(hdt): dp += mvmul(transpose(lv[d:d+1]), ldo[d:d+1])
        ds = dst(1, at=2*hdt + 4, depth=1)
        ds[:] = p * (dp - d_val) * scale
        lp = l1(p, dtype=BF16, depth=2)
        lds = l1(ds, dtype=BF16, depth=2)
        pt = dst(1, at=2*hdt + 5, depth=1)
        pt[:] = elwadd(transpose(lp), zl)
        dv += mvmul(ldo, pt)
        dst_t = dst(1, at=2*hdt + 5, depth=1)
        dst_t[:] = elwadd(transpose(lds), zl)
        dk += mvmul(lq, dst_t)
    DK[b, kt, hk] = l1(dk, depth=2)
    DV[b, kt, hk] = l1(dv, depth=2)

# ***** SwiGLU forward & backward *****

@kernel(out=lambda gate, up: empty_like(gate))
def swiglu_fwd(gate, up, act):
  for j in grid_jobs(gate.numel() // 1024):
    g,u = (dst(x.reshape(-1, 4, 16, 16)[j], dtype=F32) for x in (gate, up))
    g[:] = M.silu(g) * u
    act.reshape(-1, 4, 16, 16)[j] = g

@kernel(out=lambda grad, gate, up: (empty_like(gate), empty_like(up)))
def swiglu_bwd(grad, gate, up, dgate, dup):
  for j in grid_jobs(gate.numel() // 1024):
    da,g,u = (dst(x.reshape(-1, 4, 16, 16)[j], dtype=F32) for x in (grad, gate, up))
    s = dst(M.sigmoid(g))
    dup.reshape(-1, 4, 16, 16)[j] = dst(da * g * s)
    dgate.reshape(-1, 4, 16, 16)[j] = dst(da * u * s * (1.0 + g * (1.0 - s)))

# ***** Embedding forward & backward (tilized W_embed[DB, VT, 4_d, 16_v, 16_d]) *****

@kernel(out=lambda w, tokens, *, mt, db: empty_like(w, shape=(mt,db*4,16,16)))
def embed_fwd(w_embed_f32, tokens, h_out, *, mt, db):
  """h[mt, db, 4_d] = W_embed[db, tokens[mt], 4_d] via 64B-aligned row loads + hardware tileize."""
  jobs = mt * db
  W = tiles(w_embed_f32, db, -1, 4, 16, rows=1, dtype=F32)
  TOK = tiles(tokens, mt, 1, rows=1, dtype=I32)
  H = tiles(h_out, mt, db, 4, dtype=F32)
  for job in grid_jobs(jobs):
    m, d = job // db, job % db
    ltok = l1(TOK[m], depth=2)
    buf = l1(16, 4, rows=1, dtype=F32, depth=2)
    for r in loop(16):
      tok = scalar(ltok, r)
      vt, vr = tok >> 4, tok & 15
      buf[r] = W[d, vt, :, vr]
    out = dst(tileize(buf), at=0, depth=1)
    H[m, d] = l1(out, depth=2)

@kernel
def embed_bwd(dh, tokens, dw_embed, *, mt, db):
  """Scatter-add dh[mt, db, 4_d] into tilized dw_embed[db, vt, 4_d, vr]. Parallel over dt=4*db -> 100% race-free."""
  dt = db * 4
  DH = tiles(dh, mt, dt, 16, rows=1, dtype=F32)
  TOK = tiles(tokens, mt, 1, rows=1, dtype=I32)
  DW = tiles(dw_embed, db, -1, 4, 16, rows=1, dtype=F32)
  for d in grid_jobs(dt):
    d_blk, d_in = d >> 2, d & 3
    row_l1 = l1(1, rows=1, dtype=F32, depth=1)
    for m in loop(mt):
      ltok = l1(TOK[m], depth=2)
      ldh = l1(DH[m, d], depth=2)
      for r in loop(16):
        tok = scalar(ltok, r)
        vt, vr = tok >> 4, tok & 15
        row_l1[:] = DW[d_blk, vt, d_in, vr:vr+1]
        cur = dst(row_l1, at=0, rows=1, depth=1)
        g = dst(ldh[r:r+1], at=1, rows=1, depth=1)
        cur[:] = cur + g
        row_l1[:] = cur
        DW[d_blk, vt, d_in, vr:vr+1] = row_l1

# ***** Parallel chunked Cross-Entropy forward + backward *****

@kernel(out=lambda logits, targets, *, ct, v_splits, **_: tuple(empty_like(logits, shape=(ct,v_splits,16,16)) for _ in range(3)))
def ce_stats_part(logits, targets, max_part, sum_part, tgt_part, *, ct, vt, v_splits):
  """Pass 1: per (token_tile, vocab_split) local max, local sum(exp(x - max)), and target logit."""
  v_per = vt // v_splits
  jobs = ct * v_splits
  LOG = tiles(logits, ct, v_splits, v_per, 1, dtype=F32)
  TGT = tiles(targets, ct, 1, dtype=I32)
  MP, SP, TP = (tiles(t, ct, v_splits, 1, dtype=F32) for t in (max_part, sum_part, tgt_part))
  col = L.lane() & 15
  for job in grid_jobs(jobs):
    t, vs = job // v_splits, job % v_splits
    yt = dst(l1(TGT[t], depth=2), at=0, dtype=I32, depth=1)
    mx = dst(1, at=1, depth=1)
    sm = dst(1, at=2, depth=1)
    tl = dst(1, at=3, depth=1)
    mx[:] = -1e30
    sm[:] = 0.0
    tl[:] = 0.0
    v_start = vs * v_per
    for i in loop(v_per):
      x = dst(l1(LOG[t, vs, i], depth=2), at=4, depth=1)
      v_base = (v_start + i) * 16
      tl[:] = (col + v_base).eq(yt).where(x, tl)
      m_cur = dst(1, at=5, depth=1)
      m_cur[:] = dst_reduce(x, Ops.MAX, m_cur, axis=(2,))
      m_new = dst(1, at=6, depth=1)
      m_new[:] = mx.maximum(m_cur)
      alpha = dst(1, at=7, depth=1)
      alpha[:] = M.exp(mx - m_new)
      e = dst(1, at=8, depth=1)
      e[:] = M.exp(x - m_new)
      e_sum = dst(1, at=5, depth=1)
      e_sum[:] = dst_reduce(e, Ops.ADD, e_sum, axis=(2,))
      sm[:] = sm * alpha + e_sum
      mx[:] = sfpu(lambda v: v, m_new)
    tl[:] = dst_reduce(tl, Ops.ADD, tl, axis=(2,))
    MP[t, vs] = l1(mx, depth=2)
    SP[t, vs] = l1(sm, depth=2)
    TP[t, vs] = l1(tl, depth=2)

@kernel
def ce_stats_merge(max_part, sum_part, tgt_part, lse_out, loss_part, *, ct, v_splits):
  """Pass 2: merge vocab splits -> global LSE [ct, 16, 16] and per-tile summed loss [ct, 1, 16]."""
  MP, SP, TP = (tiles(t, ct, v_splits, 1, dtype=F32) for t in (max_part, sum_part, tgt_part))
  LSE = tiles(lse_out, ct, 1, dtype=F32)
  LP = tiles(loss_part, ct, 1, rows=1, dtype=F32)
  col = L.lane() & 15
  for t in grid_jobs(ct):
    mx = dst(1, at=0, depth=1)
    sm = dst(1, at=1, depth=1)
    tl = dst(1, at=2, depth=1)
    mx[:] = -1e30
    sm[:] = 0.0
    tl[:] = 0.0
    for vs in loop(v_splits):
      mp = dst(l1(MP[t, vs], depth=2), at=3, depth=1)
      sp = dst(l1(SP[t, vs], depth=2), at=4, depth=1)
      tp = dst(l1(TP[t, vs], depth=2), at=5, depth=1)
      m_new = dst(1, at=6, depth=1)
      m_new[:] = mx.maximum(mp)
      sm[:] = sm * M.exp(mx - m_new) + sp * M.exp(mp - m_new)
      mx[:] = sfpu(lambda v: v, m_new)
      tl[:] = tl + tp
    lse = dst(1, at=3, depth=1)
    lse[:] = mx + M.log2(sm) * math.log(2)
    LSE[t] = l1(lse, depth=2)
    nll = dst(1, at=4, depth=1)
    nll[:] = col.eq(0).where(lse - tl, 0.0)
    ls = dst(1, at=5, rows=1, depth=1)
    ls[:] = dst_reduce(nll, Ops.ADD, ls, axis=(1, 2))
    LP[t] = l1(ls, depth=2)

@kernel(out=lambda logits, targets, lse, **_: empty_like(logits, dtype=BF16))
def ce_dlogits(logits, targets, lse_in, dlogits_bf16, *, ct, vt, v_splits, total_tokens):
  """Pass 3: dlogits = (exp(logits - lse) - one_hot(targets)) / total_tokens, packed to BF16."""
  v_per = vt // v_splits
  jobs = ct * v_splits
  LOG = tiles(logits, ct, v_splits, v_per, 1, dtype=F32)
  DLOG = tiles(dlogits_bf16, ct, v_splits, v_per, 1, dtype=BF16)
  TGT = tiles(targets, ct, 1, dtype=I32)
  LSE = tiles(lse_in, ct, 1, dtype=F32)
  inv_t = 1.0 / total_tokens
  col = L.lane() & 15
  for job in grid_jobs(jobs):
    t, vs = job // v_splits, job % v_splits
    yt = dst(l1(TGT[t], depth=2), at=0, dtype=I32, depth=1)
    lse = dst(l1(LSE[t], depth=2), at=1, depth=1)
    v_start = vs * v_per
    for i in loop(v_per):
      x = dst(l1(LOG[t, vs, i], depth=2), at=2, depth=1)
      v_base = (v_start + i) * 16
      x[:] = M.exp(x - lse)
      x[:] = (col + v_base).eq(yt).where(x - 1.0, x) * inv_t
      DLOG[t, vs, i] = l1(x, dtype=BF16, depth=2)

@kernel(out=lambda parts, **_: empty_like(parts, shape=(16,)))
def sum_loss(loss_part, loss_out, *, mt):
  cores(1)
  lp = l1(tiles(loss_part, mt, 1, rows=1))
  acc, t = dst(1, at=0, rows=1, depth=1), dst(1, at=1, rows=1, depth=1)
  acc[:] = 0.0
  for i in loop(mt):
    t[:] = lp[i]
    acc[:] = acc + t
  acc[:] = acc * (1.0 / (mt * 16))
  tiles(loss_out, 1, rows=1)[0] = l1(acc)

# ***** Adam / AdamW optimizer kernels *****

@kernel
def adam_schedule(opt, *, b1, b2):
  """Advance bias-correction powers in opt[16]: [b1^t, b2^t, lr, 1/(1-b1^t), 1/(1-b2^t), lr/(1-b1^t)]."""
  cores(1)
  lo = l1(tiles(opt, 1, rows=1))
  db1, db2, dlr = dst(1, at=0, rows=1, depth=1), dst(1, at=1, rows=1, depth=1), dst(1, at=2, rows=1, depth=1)
  db1[:], db2[:], dlr[:] = scalar(lo[0, 0, 0]), scalar(lo[0, 0, 1]), scalar(lo[0, 0, 2])
  db1[:] = db1 * b1
  db2[:] = db2 * b2
  bc1, bc2 = dst(1, at=3, rows=1, depth=1), dst(1, at=4, rows=1, depth=1)
  bc1[:] = M.recip(1.0 - db1)
  bc2[:] = M.recip(1.0 - db2)
  ln, out = L.lane(), dst(1, at=5, rows=1, depth=1)
  out[:] = ln.eq(0).where(db1, ln.eq(1).where(db2, ln.eq(2).where(dlr, 0.0)))
  out[:] = ln.eq(3).where(bc1, ln.eq(4).where(bc2, ln.eq(5).where(dlr * bc1, out)))
  tiles(opt, 1, rows=1)[:] = l1(out)

@kernel
def adam_step_mp(p_f32, p_bf16, g, m, v, opt, *, n_tiles, b1, b2, eps, wd):
  """Mixed-precision Adam(W): updates FP32 master weights, m, v and packs updated BF16 compute weights."""
  blk = pick_blk(n_tiles, 4)
  jobs = n_tiles // blk
  lo = l1(tiles(opt, 1, rows=1))
  lr, step_size, bc2_inv = scalar(lo[0, 0, 2]), scalar(lo[0, 0, 5]), scalar(lo[0, 0, 4])
  PF, G, M_, V = (tiles(t, jobs, blk, dtype=F32) for t in (p_f32, g, m, v))
  PB = tiles(p_bf16, jobs, blk, dtype=BF16)
  for j in grid_jobs(jobs):
    dp = dst(l1(PF[j], depth=2), at=0, depth=1)
    dg = dst(l1(G[j], depth=2), at=blk, depth=1)
    dm = dst(l1(M_[j], depth=2), at=2*blk, depth=1)
    dv = dst(l1(V[j], depth=2), at=3*blk, depth=1)
    dm[:] = dm * b1 + dg * (1.0 - b1)
    dv[:] = dv * b2 + dg * dg * (1.0 - b2)
    if wd != 0.0: dp[:] = dp * (1.0 - lr * wd)
    dp[:] = dp - dm * step_size * M.recip(M.sqrt(dv * bc2_inv) + eps)
    PF[j] = l1(dp, depth=2)
    PB[j] = l1(dp, dtype=BF16, depth=2)
    M_[j] = l1(dm, depth=2)
    V[j] = l1(dv, depth=2)

@kernel
def adam_step_1d(p, g, m, v, opt, *, n_tiles, b1, b2, eps):
  """In-place FP32 Adam update for 1D RMSNorm weights [n_tiles, 1, 16]."""
  blk = pick_blk(n_tiles, 4)
  jobs = n_tiles // blk
  lo = l1(tiles(opt, 1, rows=1))
  step_size, bc2_inv = scalar(lo[0, 0, 5]), scalar(lo[0, 0, 4])
  P, G, M_, V = (tiles(t, jobs, blk, rows=1, dtype=F32) for t in (p, g, m, v))
  for j in grid_jobs(jobs):
    dp = dst(l1(P[j], depth=2), at=0, rows=1, depth=1)
    dg = dst(l1(G[j], depth=2), at=blk, rows=1, depth=1)
    dm = dst(l1(M_[j], depth=2), at=2*blk, rows=1, depth=1)
    dv = dst(l1(V[j], depth=2), at=3*blk, rows=1, depth=1)
    dm[:] = dm * b1 + dg * (1.0 - b1)
    dv[:] = dv * b2 + dg * dg * (1.0 - b2)
    dp[:] = dp - dm * step_size * M.recip(M.sqrt(dv * bc2_inv) + eps)
    P[j] = l1(dp, depth=2)
    M_[j] = l1(dm, depth=2)
    V[j] = l1(dv, depth=2)

@kernel
def adam_step_mp_ddp(p_f32, p_bf16, g, m, v, opt, *, n_tiles, nc, chunk, b1, b2, eps, wd, bf16_exch):
  """Fused TT-link 2-card gradient allreduce (mean) + mixed-precision Adam(W)."""
  blk = 4 if chunk % 4 == 0 else 1
  sub = chunk // blk
  total_chunks = n_tiles // chunk
  rounds = -(-total_chunks // nc)
  exact = (total_chunks % nc == 0)
  c = cores(nc)
  lo = l1(tiles(opt, 1, rows=1))
  lr, step_size, bc2_inv = scalar(lo[0, 0, 2]), scalar(lo[0, 0, 5]), scalar(lo[0, 0, 4])
  PF, M_, V = (tiles(t, total_chunks, sub, blk, dtype=F32) for t in (p_f32, m, v))
  PB = tiles(p_bf16, total_chunks, sub, blk, dtype=BF16)
  G_ch = tiles(g, total_chunks, chunk, dtype=F32)
  for r in loop(rounds):
    ci = r * nc + c if exact else (r * nc + c).minimum(total_chunks - 1)
    lg = l1(G_ch[ci], depth=2)
    if bf16_exch:
      lg_sub = lg.reshape(sub, blk, 16, 16)
      lsend = l1(sub, blk, dtype=BF16, depth=2)
      for s in loop(sub):
        t = dst(lg_sub[s], at=0, depth=1)
        lsend[s] = l1(t, dtype=BF16, depth=1) if False else t
      peer = l1(exchange(lsend.reshape(chunk, 16, 16)), depth=2).reshape(sub, blk, 16, 16)
    else:
      peer = l1(exchange(lg), depth=2).reshape(sub, blk, 16, 16)
    lg_v = lg.reshape(sub, blk, 16, 16)
    for s in loop(sub):
      dp = dst(l1(PF[ci, s], depth=2), at=0, depth=1)
      dg = dst(lg_v[s], at=blk, depth=1)
      dg_p = dst(peer[s], at=2*blk, dtype=F32, depth=1)
      dm = dst(l1(M_[ci, s], depth=2), at=3*blk, depth=1)
      dv = dst(l1(V[ci, s], depth=2), at=4*blk, depth=1)
      dg[:] = (dg + dg_p) * 0.5
      dm[:] = dm * b1 + dg * (1.0 - b1)
      dv[:] = dv * b2 + dg * dg * (1.0 - b2)
      if wd != 0.0: dp[:] = dp * (1.0 - lr * wd)
      dp[:] = dp - dm * step_size * M.recip(M.sqrt(dv * bc2_inv) + eps)
      if exact:
        PF[ci, s] = l1(dp, depth=2)
        PB[ci, s] = l1(dp, dtype=BF16, depth=2)
        M_[ci, s] = l1(dm, depth=2)
        V[ci, s] = l1(dv, depth=2)
      else:
        with when(r * nc + c < total_chunks):
          PF[ci, s] = l1(dp, depth=2)
          PB[ci, s] = l1(dp, dtype=BF16, depth=2)
          M_[ci, s] = l1(dm, depth=2)
          V[ci, s] = l1(dv, depth=2)

@kernel
def adam_step_1d_ddp(p, g, m, v, opt, *, n_tiles, nc, chunk, b1, b2, eps):
  """Fused TT-link 2-card gradient allreduce (mean) + FP32 Adam for 1D RMSNorm weights."""
  blk = min(4, chunk) if chunk % min(4, chunk) == 0 else 1
  sub = chunk // blk
  total_chunks = n_tiles // chunk
  rounds = -(-total_chunks // nc)
  exact = (total_chunks % nc == 0)
  c = cores(nc)
  lo = l1(tiles(opt, 1, rows=1))
  step_size, bc2_inv = scalar(lo[0, 0, 5]), scalar(lo[0, 0, 4])
  P, M_, V = (tiles(t, total_chunks, sub, blk, rows=1, dtype=F32) for t in (p, m, v))
  G_ch = tiles(g, total_chunks, chunk, rows=1, dtype=F32)
  for r in loop(rounds):
    ci = r * nc + c if exact else (r * nc + c).minimum(total_chunks - 1)
    lg = l1(G_ch[ci], depth=2)
    peer = l1(exchange(lg), depth=2).reshape(sub, blk, 1, 16)
    lg_v = lg.reshape(sub, blk, 1, 16)
    for s in loop(sub):
      dp = dst(l1(P[ci, s], depth=2), at=0, rows=1, depth=1)
      dg = dst(lg_v[s], at=blk, rows=1, depth=1)
      dg_p = dst(peer[s], at=2*blk, rows=1, depth=1)
      dm = dst(l1(M_[ci, s], depth=2), at=3*blk, rows=1, depth=1)
      dv = dst(l1(V[ci, s], depth=2), at=4*blk, rows=1, depth=1)
      dg[:] = (dg + dg_p) * 0.5
      dm[:] = dm * b1 + dg * (1.0 - b1)
      dv[:] = dv * b2 + dg * dg * (1.0 - b2)
      dp[:] = dp - dm * step_size * M.recip(M.sqrt(dv * bc2_inv) + eps)
      if exact:
        P[ci, s] = l1(dp, depth=2)
        M_[ci, s] = l1(dm, depth=2)
        V[ci, s] = l1(dv, depth=2)
      else:
        with when(r * nc + c < total_chunks):
          P[ci, s] = l1(dp, depth=2)
          M_[ci, s] = l1(dm, depth=2)
          V[ci, s] = l1(dv, depth=2)

# =============================================================================
# Model, Tilized Parameters, and Optimizer
# =============================================================================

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
  return Tensor(np.ascontiguousarray(a, np.float32), device=device).realize()
def tt_i32(a:np.ndarray, device:str|None=None) -> Tensor:
  return Tensor(np.ascontiguousarray(a, np.int32), device=device).realize()
def empty_f32(*shape:int, device:str|None=None) -> Tensor:
  return Tensor.empty(*shape, dtype=F32, device=device).realize()
def zeros_f32(*shape:int, device:str|None=None) -> Tensor:
  n = math.prod(shape)
  t = Tensor.empty(n, dtype=F32, device=device).realize()
  zero_tiles(t, n_tiles=n // 256 if n % 256 == 0 else n // 16, rows=16 if n % 256 == 0 else 1, is_bf16=False)
  t.realize()
  return t

class MatrixParam:
  """A 2D tilized parameter [nb, kt, 4_n, 16_k, 16_n] with FP32 master, BF16 compute copy, and optional own dw."""
  def __init__(self, k:int, n:int, init:np.ndarray|None, shared_dw:Tensor|None=None,
               device:str|None=None, copy_from:MatrixParam|None=None):
    self.k, self.n, self.kt, self.nt, self.kb, self.nb = k, n, k // 16, n // 16, k // 64, n // 64
    self.n_tiles = self.kt * self.nt
    if copy_from is not None:
      assert device is not None
      self.w_f32 = copy_from.w_f32.to(device).realize()
      self.w_bf16 = copy_from.w_bf16.to(device).realize()
    else:
      assert init is not None
      self.w_f32 = tt_f32(tile_weight(init.astype(np.float32, copy=False)), device=device)
      self.w_bf16 = self.w_f32.cast(BF16).realize()
    self.dw = empty_f32(k, n, device=device) if shared_dw is None else shared_dw
    self.m = zeros_f32(k, n, device=device)
    self.v = zeros_f32(k, n, device=device)
  def unpack_w(self) -> np.ndarray: return untile_weight(self.w_f32.numpy(), self.k, self.n)
  def unpack_dw(self) -> np.ndarray: return untile_weight(self.dw.numpy(), self.k, self.n)

class NormParam:
  """A 1D RMSNorm parameter [dt, 1, 16] in FP32."""
  def __init__(self, d:int, init:np.ndarray|None=None, shared_dw:Tensor|None=None,
               device:str|None=None, copy_from:NormParam|None=None):
    self.d, self.n_tiles = d, d // 16
    if copy_from is not None:
      assert device is not None
      self.w = copy_from.w.to(device).realize()
    else:
      self.w = tt_f32(np.ones(d, np.float32) if init is None else init, device=device)
    self.dw = empty_f32(d, device=device) if shared_dw is None else shared_dw
    self.m = zeros_f32(d, device=device)
    self.v = zeros_f32(d, device=device)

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
  x_norm2: Tensor
  rstd2: Tensor
  gate: Tensor
  up: Tensor
  act: Tensor|None

class LlamaLayer:
  def __init__(self, cfg:LlamaConfig, rng:np.random.Generator|None,
               shared_dw:dict[str, Tensor]|None=None, std:float=0.02,
               device:str|None=None, copy_from:LlamaLayer|None=None):
    D, F, KV = cfg.hidden_size, cfg.intermediate_size, cfg.num_key_value_heads * cfg.head_dim
    res_std = std / math.sqrt(2.0 * cfg.num_hidden_layers)
    sdw = shared_dw or {}
    def matrix(name, k, n, scale, group):
      init = None if copy_from else rng.normal(0.0, scale, (k,n))
      return MatrixParam(k, n, init, sdw.get(group), device, getattr(copy_from, name, None))
    def norm(name): return NormParam(D, shared_dw=sdw.get("norm"), device=device, copy_from=getattr(copy_from, name, None))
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

class Llama3Trainer:
  """Full Llama 3 trainer (forward, backward, Adam/AdamW) on Blackhole."""
  def __init__(self, cfg:LlamaConfig=LLAMA3_1B, bs:int=1, seq_len:int=128, lr:float=3e-4,
               b1:float=0.9, b2:float=0.95, eps:float=1e-8, wd:float=0.0,
               chunk_tiles:int=32, fused_opt:bool=True, phases:int=3, seed:int=0,
               device:str|None=None, ddp:bool=False, ddp_bf16:bool=False, copy_from:Llama3Trainer|None=None):
    assert seq_len % 16 == 0, f"seq_len must be a multiple of 16, got {seq_len}"
    self.cfg, self.bs, self.seq_len, self.device = cfg, bs, seq_len, device or Device.DEFAULT
    self.lr, self.b1, self.b2, self.eps, self.wd = lr, b1, b2, eps, wd
    self.fused_opt, self.phases, self.ddp, self.ddp_bf16 = fused_opt, phases, ddp, ddp_bf16
    self.st, self.mt = seq_len // 16, (bs * seq_len) // 16
    self.attention = dict(bs=bs, st=self.st, hq=cfg.num_attention_heads, hkv=cfg.num_key_value_heads, hdt=cfg.hdt)
    self.ct = min(chunk_tiles, self.mt)
    while self.mt % self.ct != 0: self.ct -= 1
    self.v_splits = max(s for s in range(1, min(cfg.vt, max(1, 128 // self.ct)) + 1) if cfg.vt % s == 0)

    rng = None if copy_from is not None else np.random.default_rng(seed)
    D, F, KV, V = cfg.hidden_size, cfg.intermediate_size, cfg.num_key_value_heads * cfg.head_dim, cfg.vocab_size

    # Shared gradient buffers when fused_opt=True (saves 3.4 GiB on Llama 3 1B -> huge batch sizes!)
    self._shared_dw: dict[str, Tensor]|None = None
    if fused_opt:
      self._shared_dw = dict(dd=empty_f32(D, D, device=self.device), dkv=empty_f32(D, KV, device=self.device),
                             df=empty_f32(D, F, device=self.device), fd=empty_f32(F, D, device=self.device),
                             norm=empty_f32(D, device=self.device))

    # Parameters: embed is tilized [DB, VT, 4_d, 16_v, 16_d] (logical [V, D])
    self.embed = MatrixParam(V, D, None if copy_from else rng.normal(0.0, 0.02, (V, D)),
                             device=self.device, copy_from=None if copy_from is None else copy_from.embed)
    self.layers = [LlamaLayer(cfg, rng, shared_dw=self._shared_dw,
                              device=self.device, copy_from=None if copy_from is None else copy_from.layers[i])
                   for i in range(cfg.num_hidden_layers)]
    self.final_norm = NormParam(D, device=self.device, copy_from=None if copy_from is None else copy_from.final_norm)

    # Adam schedule state
    opt_state = np.zeros(16, np.float32)
    opt_state[0], opt_state[1], opt_state[2] = 1.0, 1.0, lr
    self.opt_state = tt_f32(opt_state, device=self.device)

    # Precomputed RoPE tables
    cos_np, sin_np = precompute_rope(seq_len, cfg.head_dim, cfg.rope_theta, cfg.rope_scaling)
    self.cos_tab, self.sin_tab = tt_f32(cos_np, device=self.device), tt_f32(sin_np, device=self.device)

  def num_params(self) -> int:
    mats = [self.embed, *(p for l in self.layers for p in l.matrix_params())]
    norms = [*(p for l in self.layers for p in l.norm_params()), self.final_norm]
    return sum(p.k * p.n for p in mats) + sum(p.d for p in norms)

  def _gemm(self, a:Tensor, b_til:Tensor, c_out:Tensor, mt:int, kt:int, nt:int, *,
            out_bf16:bool=False, add_out:bool=False, tilized_out:bool=False):
    mb, nb = mt // 4, nt // 4
    plan = pick_gemm_plan(mb, nb, kt, out_bf16) if (mt % 4 == 0 and nt % 4 == 0) else None
    if plan is not None:
      rm, rn, slab = plan
      gemm_4x4(a, b_til, c_out, mb=mb, nb=nb, kt=kt, rm=rm, rn=rn, slab=slab,
               out_bf16=out_bf16, add_out=add_out, tilized_out=tilized_out, phases=self.phases)
    else:
      assert not tilized_out
      gemm_small(a, b_til, c_out, mt=mt, kt=kt, nb=nb, out_bf16=out_bf16, add_out=add_out)

  def _gemm_res(self, a:Tensor, b_til:Tensor, res:Tensor, c_out:Tensor, mt:int, kt:int, nt:int):
    mb, nb = mt // 4, nt // 4
    plan = pick_gemm_plan(mb, nb, kt, False) if (mt % 4 == 0 and nt % 4 == 0) else None
    if plan is not None:
      rm, rn, slab = plan
      gemm_4x4(a, b_til, c_out, res, mb=mb, nb=nb, kt=kt, rm=rm, rn=rn, slab=slab,
               out_bf16=False, add_out=False, tilized_out=False, phases=self.phases)
    else:
      gemm_small_res(a, b_til, res, c_out, mt=mt, kt=kt, nb=nb)

  def _prep_4m(self, x:Tensor, mt:int, kt:int) -> Tensor:
    return repack_4m(x, mb=mt // 4, kt=kt) if mt % 4 == 0 else x

  def linear(self, x_4m:Tensor, w:MatrixParam, residual:Tensor|None=None) -> Tensor:
    y = empty_like(x_4m, shape=(self.mt, w.nt, 16, 16), dtype=BF16 if residual is None else F32)
    if residual is None: self._gemm(x_4m, w.w_bf16, y, self.mt, w.kt, w.nt, out_bf16=True)
    else: self._gemm_res(x_4m, w.w_bf16, residual, y, self.mt, w.kt, w.nt)
    return y

  def _mm_linear_bwd_x(self, dy_4m:Tensor, w:MatrixParam, dx:Tensor, mt:int, *, out_bf16:bool=False, add_out:bool=False):
    wt = repack_wt(w.w_bf16, kb=w.kb, nb=w.nb)
    self._gemm(dy_4m, wt, dx, mt, w.nt, w.kt, out_bf16=out_bf16, add_out=add_out)

  def _mm_linear_bwd_w(self, x_t4:Tensor, dy:Tensor, dw:Tensor, mt:int, kt:int, nt:int, *, add_out:bool=False):
    self._gemm(x_t4, dy, dw, kt, mt, nt, out_bf16=False, add_out=add_out, tilized_out=True)

  def _step_mat(self, p:MatrixParam):
    if self.ddp:
      nc, ch = pick_ddp_plan(p.n_tiles, max_nc=64, max_chunk=128 if self.ddp_bf16 else 64, min_blk=4)
      adam_step_mp_ddp(p.w_f32, p.w_bf16, p.dw, p.m, p.v, self.opt_state,
                       n_tiles=p.n_tiles, nc=nc, chunk=ch, b1=self.b1, b2=self.b2, eps=self.eps, wd=self.wd, bf16_exch=self.ddp_bf16)
    else:
      adam_step_mp(p.w_f32, p.w_bf16, p.dw, p.m, p.v, self.opt_state,
                   n_tiles=p.n_tiles, b1=self.b1, b2=self.b2, eps=self.eps, wd=self.wd)

  def _step_norm(self, p:NormParam):
    if self.ddp:
      nc, ch = pick_ddp_plan(p.n_tiles, max_nc=64, max_chunk=16, min_blk=1)
      adam_step_1d_ddp(p.w, p.dw, p.m, p.v, self.opt_state,
                       n_tiles=p.n_tiles, nc=nc, chunk=ch, b1=self.b1, b2=self.b2, eps=self.eps)
    else:
      adam_step_1d(p.w, p.dw, p.m, p.v, self.opt_state, n_tiles=p.n_tiles, b1=self.b1, b2=self.b2, eps=self.eps)

  def rope(self, x:Tensor, heads:int, inverse:bool=False):
    return rope_apply(x, self.cos_tab, self.sin_tab, bs=self.bs, st=self.st, n_heads=heads, hdt=self.cfg.hdt, inverse=inverse)

  def forward(self, tokens:Tensor):
    cfg, mt = self.cfg, self.mt
    norm = dict(mt=mt, dt=cfg.dt, eps=cfg.rms_norm_eps)
    h = embed_fwd(self.embed.w_f32, tokens, mt=mt, db=cfg.db)
    saved = []
    for layer in self.layers:
      x, r1 = rmsnorm_fwd(h, layer.norm1.w, **norm)
      x_4m = self._prep_4m(x, mt, cfg.dt)
      q = self.rope(self.linear(x_4m, layer.wq), cfg.num_attention_heads)
      k = self.rope(self.linear(x_4m, layer.wk), cfg.num_key_value_heads)
      v = self.linear(x_4m, layer.wv)
      attn, lse = attn_fwd(q, k, v, **self.attention)
      mid = self.linear(self._prep_4m(attn, mt, cfg.dt), layer.wo, h)
      y, r2 = rmsnorm_fwd(mid, layer.norm2.w, **norm)
      y_4m = self._prep_4m(y, mt, cfg.dt)
      gate, up = self.linear(y_4m, layer.w_gate), self.linear(y_4m, layer.w_up)
      act = swiglu_fwd(gate, up)
      saved.append(SavedLayer(h, x, r1, q, k, v, attn, lse, mid, y, r2, gate, up, None if self.fused_opt else act))
      h = self.linear(self._prep_4m(act, mt, cfg.ft), layer.w_down, mid)
    return h, saved

  def loss_and_grad(self, h:Tensor, targets:Tensor):
    """Chunk the tied LM head so only one chunk of logits is live."""
    cfg, mt, dt, vt, ct = self.cfg, self.mt, self.cfg.dt, self.cfg.vt, self.ct
    wt = repack_wt(self.embed.w_bf16, kb=cfg.vb, nb=cfg.db)
    chunks = mt // ct
    grad = empty_like(h, dtype=F32)
    parts = empty_like(grad, shape=(chunks, ct, 16))
    config = dict(ct=ct, vt=vt, v_splits=self.v_splits)
    for i in range(chunks):
      x = h.reshape(chunks, ct, dt, 16, 16)[i]
      t = targets.reshape(chunks, ct, 16, 16)[i]
      dx = grad.reshape(chunks, ct, dt, 16, 16)[i]
      logits = empty_like(grad, shape=(ct, vt, 16, 16))
      self._gemm(self._prep_4m(x, ct, dt), wt, logits, ct, dt, vt)
      stats = ce_stats_part(logits, t, **config)
      lse = empty_like(logits, shape=(ct, 16, 16))
      ce_stats_merge(*stats, lse, parts[i], ct=ct, v_splits=self.v_splits)
      dy = ce_dlogits(logits, t, lse, total_tokens=mt*16, **config)
      self._gemm(self._prep_4m(dy, ct, vt), self.embed.w_bf16, dx, ct, vt, dt)
      self._mm_linear_bwd_w(repack_t4(dy, mt=ct, kb=cfg.vb), x, self.embed.dw, ct, vt, dt, add_out=i>0)
    return sum_loss(parts, mt=mt), grad

  def backward_and_opt(self, tokens:Tensor, saved:list[SavedLayer], h:Tensor, rstd:Tensor, dh_norm:Tensor):
    cfg, mt, dt, ft, kvt = self.cfg, self.mt, self.cfg.dt, self.cfg.ft, self.cfg.kvt
    dh = empty_like(h)
    if self.fused_opt: adam_schedule(self.opt_state, b1=self.b1, b2=self.b2)

    # 1. Final RMSNorm backward
    rmsnorm_bwd_dx(dh_norm, h, rstd, self.final_norm.w, dh, mt=mt, dt=dt, add_out=False)
    rmsnorm_bwd_dg(dh_norm, h, rstd, self.final_norm.dw, mt=mt, dt=dt)
    if self.fused_opt: self._step_norm(self.final_norm)

    # 2. Transformer layers in reverse
    for l, a in zip(reversed(self.layers), reversed(saved)):
      # --- MLP backward ---
      dh_bf16 = dh.cast(BF16)
      dact = empty_like(a.gate, dtype=F32)
      self._mm_linear_bwd_x(self._prep_4m(dh_bf16, mt, dt), l.w_down, dact, mt, out_bf16=False)
      act_buf = a.act if a.act is not None else swiglu_fwd(a.gate, a.up)
      act_t4 = repack_t4(act_buf, mt=mt, kb=cfg.fb)
      self._mm_linear_bwd_w(act_t4, dh_bf16, l.w_down.dw, mt, ft, dt)
      if self.fused_opt: self._step_mat(l.w_down)

      dgate, dup = swiglu_bwd(dact, a.gate, a.up)
      self._mm_linear_bwd_x(self._prep_4m(dgate, mt, ft), l.w_gate, dh_norm, mt, out_bf16=False, add_out=False)
      self._mm_linear_bwd_x(self._prep_4m(dup, mt, ft), l.w_up, dh_norm, mt, out_bf16=False, add_out=True)

      xn2_t4 = repack_t4(a.x_norm2, mt=mt, kb=cfg.db)
      self._mm_linear_bwd_w(xn2_t4, dgate, l.w_gate.dw, mt, dt, ft)
      if self.fused_opt: self._step_mat(l.w_gate)
      self._mm_linear_bwd_w(xn2_t4, dup, l.w_up.dw, mt, dt, ft)
      if self.fused_opt: self._step_mat(l.w_up)

      rmsnorm_bwd_dx(dh_norm, a.mid, a.rstd2, l.norm2.w, dh, mt=mt, dt=dt, add_out=True)
      rmsnorm_bwd_dg(dh_norm, a.mid, a.rstd2, l.norm2.dw, mt=mt, dt=dt)
      if self.fused_opt: self._step_norm(l.norm2)

      # --- Attention backward ---
      dh_bf16 = dh.cast(BF16)
      do = empty_like(a.attn)
      self._mm_linear_bwd_x(self._prep_4m(dh_bf16, mt, dt), l.wo, do, mt, out_bf16=True)
      ao_t4 = repack_t4(a.attn, mt=mt, kb=cfg.db)
      self._mm_linear_bwd_w(ao_t4, dh_bf16, l.wo.dw, mt, dt, dt)
      if self.fused_opt: self._step_mat(l.wo)

      d, dq = attn_bwd_dq(a.q, a.k, a.v, a.attn, do, a.lse, **self.attention)
      dk, dv = attn_bwd_dkv(a.q, a.k, a.v, do, a.lse, d, **self.attention)
      dq_bf16 = self.rope(dq, cfg.num_attention_heads, inverse=True)
      dk_bf16 = self.rope(dk, cfg.num_key_value_heads, inverse=True)
      dv_bf16 = dv.cast(BF16)

      self._mm_linear_bwd_x(self._prep_4m(dq_bf16, mt, dt), l.wq, dh_norm, mt, out_bf16=False, add_out=False)
      self._mm_linear_bwd_x(self._prep_4m(dk_bf16, mt, kvt), l.wk, dh_norm, mt, out_bf16=False, add_out=True)
      self._mm_linear_bwd_x(self._prep_4m(dv_bf16, mt, kvt), l.wv, dh_norm, mt, out_bf16=False, add_out=True)

      xn1_t4 = repack_t4(a.x_norm1, mt=mt, kb=cfg.db)
      self._mm_linear_bwd_w(xn1_t4, dq_bf16, l.wq.dw, mt, dt, dt)
      if self.fused_opt: self._step_mat(l.wq)
      self._mm_linear_bwd_w(xn1_t4, dk_bf16, l.wk.dw, mt, dt, kvt)
      if self.fused_opt: self._step_mat(l.wk)
      self._mm_linear_bwd_w(xn1_t4, dv_bf16, l.wv.dw, mt, dt, kvt)
      if self.fused_opt: self._step_mat(l.wv)

      rmsnorm_bwd_dx(dh_norm, a.x, a.rstd1, l.norm1.w, dh, mt=mt, dt=dt, add_out=True)
      rmsnorm_bwd_dg(dh_norm, a.x, a.rstd1, l.norm1.dw, mt=mt, dt=dt)
      if self.fused_opt: self._step_norm(l.norm1)

    # 3. Tied embedding backward + optimizer step
    embed_bwd(dh, tokens, self.embed.dw, mt=mt, db=cfg.db)
    if self.fused_opt:
      self._step_mat(self.embed)
    else:
      adam_schedule(self.opt_state, b1=self.b1, b2=self.b2)
      self._step_mat(self.embed)
      for l in self.layers:
        for p in l.matrix_params(): self._step_mat(p)
        for p in l.norm_params(): self._step_norm(p)
      self._step_norm(self.final_norm)

  def step(self, tokens:Tensor, targets:Tensor):
    h, saved = self.forward(tokens)
    x, rstd = rmsnorm_fwd(h, self.final_norm.w, mt=self.mt, dt=self.cfg.dt, eps=self.cfg.rms_norm_eps)
    loss, grad = self.loss_and_grad(x, targets)
    self.backward_and_opt(tokens, saved, h, rstd, grad)
    return loss

  @TinyJit
  def _train_step_graph(self, tokens:Tensor, targets:Tensor) -> Tensor:
    return self.step(tokens, targets)

  def make_batch(self, token_ids:np.ndarray, target_ids:np.ndarray) -> tuple[Tensor, Tensor]:
    tok = token_ids.reshape(self.mt, 16).astype(np.int32)
    tgt = np.broadcast_to(target_ids.reshape(self.mt, 16, 1).astype(np.int32), (self.mt, 16, 16)).copy()
    return tt_i32(tok, device=self.device), tt_i32(tgt, device=self.device)

  def train_step(self, tokens:Tensor, targets:Tensor, use_jit:bool=True) -> float:
    out = self._train_step_graph(tokens, targets) if use_jit else self._train_step_graph.run_once(tokens, targets)
    return float(out.numpy()[0])

class Llama3DDP:
  """2-card Data-Parallel Llama 3 trainer over TT-link (TT and TT:1) with fused exchange()+Adam."""
  def __init__(self, cfg:LlamaConfig=LLAMA3_1B, bs_per_card:int=16, seq_len:int=512, lr:float=3e-4,
               b1:float=0.9, b2:float=0.95, eps:float=1e-8, wd:float=0.0, chunk_tiles:int=32,
               fused_opt:bool=True, phases:int=3, ddp_bf16:bool=False, seed:int=0):
    self.devs = ("TT", "TT:1")
    self.r0 = Llama3Trainer(cfg=cfg, bs=bs_per_card, seq_len=seq_len, lr=lr, b1=b1, b2=b2, eps=eps, wd=wd,
                            chunk_tiles=chunk_tiles, fused_opt=fused_opt, phases=phases, seed=seed,
                            device="TT", ddp=True, ddp_bf16=ddp_bf16)
    self.r1 = Llama3Trainer(cfg=cfg, bs=bs_per_card, seq_len=seq_len, lr=lr, b1=b1, b2=b2, eps=eps, wd=wd,
                            chunk_tiles=chunk_tiles, fused_opt=fused_opt, phases=phases, seed=seed,
                            device="TT:1", ddp=True, ddp_bf16=ddp_bf16, copy_from=self.r0)

  @TinyJit
  def _train_step_graph(self, tok0:Tensor, tgt0:Tensor, tok1:Tensor, tgt1:Tensor) -> tuple[Tensor, Tensor]:
    return self.r0.step(tok0, tgt0), self.r1.step(tok1, tgt1)

  def make_batch(self, token_ids:np.ndarray, target_ids:np.ndarray) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    mid = token_ids.shape[0] // 2
    t0, y0 = self.r0.make_batch(token_ids[:mid], target_ids[:mid])
    t1, y1 = self.r1.make_batch(token_ids[mid:], target_ids[mid:])
    return t0, y0, t1, y1

  def train_step(self, tok0:Tensor, tgt0:Tensor, tok1:Tensor, tgt1:Tensor, use_jit:bool=True) -> float:
    step = self._train_step_graph if use_jit else self._train_step_graph.run_once
    l0, l1_ = step(tok0, tgt0, tok1, tgt1)
    return 0.5 * (float(l0.numpy()[0]) + float(l1_.numpy()[0]))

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
  w_final_norm_0 = trainer.final_norm.w.numpy().astype(np.float64)
  layers_0 = []
  for l in trainer.layers:
    layers_0.append(dict(
      norm1=l.norm1.w.numpy().astype(np.float64),
      wq=l.wq.unpack_w().astype(np.float64), wk=l.wk.unpack_w().astype(np.float64),
      wv=l.wv.unpack_w().astype(np.float64), wo=l.wo.unpack_w().astype(np.float64),
      norm2=l.norm2.w.numpy().astype(np.float64),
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
  check_param("final_norm", w_final_norm_0, trainer.final_norm.w.numpy(), trainer.final_norm.dw.numpy(), w_fn_t.grad.numpy(), is_norm=True)
  for i, (l, l0, pl) in enumerate(zip(trainer.layers, layers_0, pt_layers)):
    for nm in ("norm1", "norm2"):
      p = getattr(l, nm)
      check_param(f"L{i}.{nm}", l0[nm], p.w.numpy(), p.dw.numpy(), pl[nm].grad.numpy(), is_norm=True)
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
                 chunk_tiles:int=32, phases:int=3, use_jit:bool=True):
  print(f"Initializing Llama 3.2 1B (bs={bs}, seq={seq_len}, T={bs*seq_len}, ct={chunk_tiles}, phases={phases}, lr={lr}, wd={wd})...", flush=True)
  t0 = time.perf_counter()
  trainer = Llama3Trainer(cfg=LLAMA3_1B, bs=bs, seq_len=seq_len, lr=lr, wd=wd,
                          chunk_tiles=chunk_tiles, fused_opt=True, phases=phases, seed=0)
  from tinybh.helpers import GlobalCounters
  mem_gb = GlobalCounters.mem_used_per_device.get(Device.DEFAULT, 0) / (1024**3)
  print(f"Initialized {trainer.num_params()/1e9:.3f}B params ({mem_gb:.2f} GiB DRAM) in {time.perf_counter()-t0:.2f}s", flush=True)

  rng = np.random.default_rng(0)
  seq = rng.integers(0, LLAMA3_1B.vocab_size, (bs, seq_len + 1), dtype=np.int32)
  tokens, targets = trainer.make_batch(seq[:, :-1], seq[:, 1:])
  step_times = []
  for step in range(steps):
    ts = time.perf_counter()
    loss = trainer.train_step(tokens, targets, use_jit=use_jit)
    Device[Device.DEFAULT].synchronize()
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
                     chunk_tiles:int=32, phases:int=3, ddp_bf16:bool=False, use_jit:bool=True):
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
    for d in ddp.devs: Device[d].synchronize()
    dt = time.perf_counter() - ts
    if step >= 2: step_times.append(dt)
    print(f"step {step:2d}: loss={loss:.4f}  time={dt*1e3:.1f} ms  ({total_tok/dt:.1f} tok/s)", flush=True)
  if step_times:
    med = float(np.median(step_times))
    tflops = 6.0 * ddp.r0.num_params() * total_tok / med / 1e12
    print(f"2-card DDP median step: {med*1e3:.1f} ms  |  {total_tok/med:.1f} tok/s  |  {tflops:.1f} MFU TFLOP/s")

def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--check", action="store_true", help="verify forward, backward gradients, 2D GEMM, fused opt, and Adam vs PyTorch FP64")
  ap.add_argument("--check-ddp", action="store_true", help="verify 2-card DDP matches 1-card (2x batch) and stays bit-synced (requires TT_LINK)")
  ap.add_argument("--ddp", action="store_true", help="run 2-card DDP Llama 3.2 1B training over TT_LINK")
  ap.add_argument("--ddp-bf16", action="store_true", help="exchange gradients in BF16 instead of FP32 in DDP")
  ap.add_argument("--overfit", action="store_true", help="overfit a synthetic batch with mini Llama 3")
  ap.add_argument("--bs", type=int, default=16, help="batch size per card")
  ap.add_argument("--seq", type=int, default=512)
  ap.add_argument("--steps", type=int, default=5)
  ap.add_argument("--lr", type=float, default=3e-4)
  ap.add_argument("--wd", type=float, default=0.0)
  ap.add_argument("--chunk-tiles", type=int, default=32)
  ap.add_argument("--phases", type=int, default=3, choices=(2, 3))
  ap.add_argument("--no-jit", action="store_true")
  args = ap.parse_args()
  if args.check: return check_numerical()
  if args.check_ddp: return check_ddp()
  if args.overfit: return run_overfit(steps=30, use_jit=not args.no_jit)
  if args.ddp:
    return run_train_1b_ddp(bs_per=args.bs, seq_len=args.seq, steps=args.steps, lr=args.lr, wd=args.wd,
                            chunk_tiles=args.chunk_tiles, phases=args.phases, ddp_bf16=args.ddp_bf16, use_jit=not args.no_jit)
  run_train_1b(bs=args.bs, seq_len=args.seq, steps=args.steps, lr=args.lr, wd=args.wd,
               chunk_tiles=args.chunk_tiles, phases=args.phases, use_jit=not args.no_jit)

if __name__ == "__main__": main()
