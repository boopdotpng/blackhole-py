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
from tinybh import (CommandGraph, LINK, Row, Spec, Tensor, Tile, bf16, copy, core, exp, f32, full, get_cluster,
                    grid, grid_2d, i32, kernel, lane, load, log, loop, maximum, minimum, mm, on, output, pack, rect,
                    reg, rsqrt, scalar, shard, sigmoid, silu, sqrt, sram, tile_idx, where)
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
DEFAULT_CHUNK_TILES = 256
LLAMA3_TINY = LlamaConfig(vocab_size=256, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=32, rope_scaling=False)

# =============================================================================
# Helpers
# =============================================================================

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

@functools.cache
def gemm_plans(mb:int, nb:int, kt:int, cols:int):
  """Rank complete blocks by work on the busiest worker, favoring reuse within each wave."""
  def waves(m, n): return math.ceil(m / GRID_ROWS) * math.ceil(n / (cols-1))
  plans = []
  for rm in (1, 2, 4, 8):
    for rn in (1, 2, 4):
      if mb % rm or nb % rn: continue
      m, n = mb // rm, nb // rn
      count, folded = waves(m, n), False
      if cols == 14 and m >= 16 and n >= 8:
        # The two rectangles run concurrently. Their tails use the regular grid.
        full = (m // 16) * (n // 8)
        split = full + waves(m % 16, n) + waves(m - m % 16, n % 8)
        if split <= count: count, folded = split, True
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
  if T_b: return b.reshape(Tile[bf16, kt//4, nb, 4, 4])  # W for dX
  if tilized_out: return b.reshape(Tile[bf16, kt, nb, 4])  # dY for dW
  return b.reshape(Tile[bf16, nb, kt, 4])  # W for X @ W

def gemm_grid(mb, nb, rm, rn, folded):
  if not folded:
    yield from grid_2d(mb, nb, step=(rm, rn))
    return
  # Fit 16 logical rows by 8 columns onto the P150. Rotate the last six rows
  # so their workers fit alongside the first ten, clear of the CP and DMA.
  rows, cols = mb // (16*rm), nb // (8*rn)
  with on(core.x < 8):
    row = rect(0, core.y, 8, 1, core.y % 8, core.y, 0)
    col = rect(core.x, 0, 1, 10, core.x, core.x+1, 1)
    for i in loop(rows):
      for j in loop(cols): yield (16*i + core.y)*rm, (8*j + core.x)*rn, row, col
  with on((core.x >= 8) & (core.y < 8)):
    row = rect(core.x, 0, 1, 8, core.x, core.x-8, 0)
    col = rect(8, core.y, 6, 1, 8 + (core.y+1) % 6, core.y, 1)
    for i in loop(rows):
      for j in loop(cols): yield (16*i + 10 + core.x-8)*rm, (8*j + core.y)*rn, row, col
  m0, n0 = rows*16*rm, cols*8*rn
  if m0 < mb:
    for m, n, row, col in grid_2d(mb-m0, nb, step=(rm, rn)): yield m0+m, n, row, col
  if n0 < nb:
    for m, n, row, col in grid_2d(m0, nb-n0, step=(rm, rn)): yield m, n0+n, row, col

@kernel(cores=WORKERS)
def gemm_4x4(a:Tile[bf16,"a_tiles"], b:Tile[bf16,"b_tiles"], c:Spec, *residual:Spec,
             mb, nb, kt, rm, rn, slab, add_out, tilized_out, phases, T_b=False, folded=False, transposed_faces=False):
  """Rows share A on NoC0, columns share B on NoC1. Shrink both groups on the final wave."""
  # X and dY keep their native tile order. Only X.T @ dY has weight-tiled output.
  x = a.reshape(Tile[bf16, kt, mb, 4] if tilized_out else Tile[bf16, mb, 4, kt])
  w = gemm_rhs(b, kt, nb, T_b, tilized_out)
  def block(t, m, n):
    if tilized_out: return t.reshape(Tile[t.dtype, nb, mb, 4, 4])[n, m]
    return t.reshape(Tile[t.dtype, mb, 4, nb, 4])[m, :, n]
  for m, n, row, col in gemm_grid(mb, nb, rm, rn, folded):
    buf = sram(Tile[c.dtype, rm, rn, 4, 4])
    if add_out or residual:
      for r in loop(rm):
        for j in loop(rn): buf[r, j] = block(residual[0] if residual else c, m+r, n+j)
    for k0 in loop(0, kt, slab):
      if T_b: weights = w[k0//4:(k0+slab)//4, n:n+rn]
      elif tilized_out: weights = w[k0:k0+slab, n:n+rn]
      else: weights = w[n:n+rn, k0:k0+slab]
      lb = load(weights, route=col, stages=2)
      for r in loop(rm):
        left = load(x[k0:k0+slab, m+r] if tilized_out else x[m+r, :, k0:k0+slab], route=row, stages=4)
        # Unpacker A can transpose four faces together. Reuse them across all
        # rn products instead of transposing a single face at a time in SrcB.
        if tilized_out and not transposed_faces:
          la = sram(left.spec, stages=2)
          for k in loop(slab): la[k] = left[k].T
        else: la = left
        for j in loop(rn):
          acc = full(Tile[f32,4,4], 0., at=0, stages=2)
          for k in loop(slab):
            if tilized_out: acc += mm(la[k], lb[k, j], phases=phases)
            else:
              weight = lb[k//4, j, :, k%4].T if T_b else lb[j, k]
              acc += mm(la[:, k], weight, phases=phases)
          pack(acc, buf[r, j], add=True if add_out or residual else k0 > 0)
    for r in loop(rm):
      for j in loop(rn): block(c, m+r, n+j)[...] = buf[r, j]

@kernel(cores=WORKERS)
def gemm_small(a:Tile[bf16,"a_tiles"], b:Tile[bf16,"b_tiles"], c:Spec, *residual:Spec,
               mt, kt, nb, add_out=False, T_b=False, tilized_out=False, phases=3, transposed_faces=False):
  x = a.reshape(Tile[bf16, kt, mt] if tilized_out else Tile[bf16, mt, kt])
  w = gemm_rhs(b, kt, nb, T_b, tilized_out)
  out = c.reshape(Tile[c.dtype, nb, mt, 4] if tilized_out else Tile[c.dtype, mt, nb, 4])
  for m, n in shard(mt, nb):
    dst = out[n, m] if tilized_out else out[m, n]
    if add_out or residual:
      src = residual[0].reshape(Tile[f32, mt, nb, 4])[m, n] if residual else dst
      acc = reg(load(src), dtype=f32)
    else: acc = full(Tile[f32,4], 0.)
    for k in loop(kt):
      weight = w[k//4, n, :, k%4] if T_b else w[k, n] if tilized_out else w[n, k]
      left = load(x[k, m] if tilized_out else x[m, k], stages=4)
      right = load(weight, stages=4)
      acc += mm(left.T if tilized_out and not transposed_faces else left, right.T if T_b else right, phases=phases)
    dst[...] = acc

# ***** RMSNorm *****

Act = Tile[f32, "mt", "groups", 4]
Gamma = Row[f32, "groups", 4]

@kernel(cores=WORKERS)
def rmsnorm_fwd(x:Act, gamma:Gamma, *, eps, save_transpose=False):
  mt, groups, _ = x.tiles
  y, scales = output(Tile[bf16, *x.tiles]), output(Tile[f32, mt])
  if save_transpose: saved = output(y.spec)
  g = load(gamma)
  for m in shard(mt):
    act = load(x[m])
    acc = full(Tile[f32, 4], 0.)
    for j in loop(groups): acc += act[j] * act[j]
    rstd = reg(rsqrt(acc.sum((0, -1)) / (groups * 64) + eps))
    scales[m] = rstd
    for j in loop(groups):
      tile = pack(act[j] * rstd * g[j], dtype=bf16)
      y[m, j] = tile
      if save_transpose: saved[m, j] = tile.T
  return (y, scales, saved) if save_transpose else (y, scales)

@kernel(cores=WORKERS)
def rmsnorm_bwd_dx(dy:Act, x:Act, scales:Tile[f32,"mt"], gamma:Gamma, dx:Act, *, add_out, for_gemm=True):
  mt, groups, _ = x.tiles
  if for_gemm: grad_bf16 = output(Tile[bf16, *x.tiles])
  partial = output(Row[f32, *x.tiles])
  g = load(gamma)
  for m in shard(mt):
    rstd = reg(load(scales[m]))
    grads, acts = load(dy[m]), load(x[m])
    dot = full(Tile[f32, 4], 0.)
    for j in loop(groups):
      # Reuse dy * normalized(x) for both gradients. Only the row sums leave L1.
      prod = reg(grads[j] * acts[j] * rstd)
      partial[m, j] = prod.sum(-2)
      dot += prod * g[j]
    mean = reg(dot.sum((0, -1)) / (groups * 64))
    for j in loop(groups):
      v = rstd * (grads[j] * g[j] - acts[j] * rstd * mean)
      result = reg(v + load(dx[m, j]) if add_out else v)
      dx[m, j] = result
      if for_gemm: grad_bf16[m, j] = result
  return (partial, grad_bf16) if for_gemm else partial

@kernel(cores=WORKERS)
def rmsnorm_bwd_dg(partial:Row[f32,"mt","dt"], dgamma:Row[f32,"dt"]):
  mt, dt = partial.tiles
  rows = math.gcd(mt, 16)
  for d in shard(dt):
    v = load(partial[:, d]).reshape(mt // rows, rows, 16)
    acc = full(v[0].spec, 0.)
    for m in loop(mt // rows): acc += v[m]
    dgamma[d] = acc.sum(-2)

RopeAxes = ("bs", "st", "h", 2, "half")
RopeTable = Tile[f32, "st", "half"]

def rotate(x, cos_tab, sin_tab, *, inverse):
  y = output(Tile[bf16, *x.tiles])
  for b, s, h in shard(*x.tiles[:3]):
    a, z = (reg(load(x[b, s, h, i]), dtype=f32) for i in range(2))
    cos, sin = reg(load(cos_tab[s])), reg(load(sin_tab[s]))
    if inverse: sin = -sin
    y[b, s, h, 0] = a * cos - z * sin
    y[b, s, h, 1] = z * cos + a * sin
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
  acc = full(Tile[f32, q.tiles[0]], 0.)
  for i in range(q.tiles[1]): acc += mm(q[:, i], k[i].T)
  return acc

def causal_offsets(blk):
  # Position of each query relative to each key, before adding the tile origins.
  row, col = tile_idx()
  diff = full(Tile[i32, blk], 0)
  for i in range(blk): diff[i] = row - col + 16*i
  return diff

@kernel(cores=WORKERS)
def attn_fwd_blocked(q:Query, k:KV, v:KV):
  """Keep K/V resident for a head. Only one block of query rows needs score storage."""
  bs, st, hq, hdt = q.tiles
  blk, grp = pick_blk(st), hq // k.tiles[2]
  y, lse = output(q.spec), output(Tile[f32, bs, hq, st])
  for b, h in shard(bs, hq):
    hk = h // grp
    keys, vals = (load(t[b, :, hk]) for t in (k, v))
    for qt in loop(0, st, blk):
      query = load(q[b, qt:qt+blk, h])
      offsets = causal_offsets(blk)
      # Fold over key tiles first, reducing the 16 columns only once per row.
      mx = full(Tile[f32, blk], -1e30)
      scores = sram(Tile[f32, st, blk])
      for kt in loop(qt+blk):
        s = block_dot(query, keys[kt])
        s[...] = where(offsets < (kt-qt)*16, -1e30, s / math.sqrt(hdt * 16))
        mx[...] = maximum(mx, s)
        scores[kt] = s
      peak = mx.max(-1)
      probs = sram(Tile[bf16, st, blk])
      total = full(Tile[f32, blk], 0.)
      for kt in loop(qt+blk):
        p = reg(where(offsets < (kt-qt)*16, 0., exp(scores[kt] - peak)))
        total += p
        probs[kt] = p
      denom = total.sum(-1)
      lse[b, h, qt:qt+blk] = peak + log(denom)
      inv = reg(1 / denom)
      acc = full(Tile[f32, blk, hdt], 0.)
      for kt in loop(qt+blk): acc += mm(probs[kt], vals[kt])
      for i in range(blk): acc[i] *= inv[i]
      result = pack(acc, dtype=bf16)
      for i in loop(blk): y[b, qt+i, h] = result[i]
  return y, lse

@kernel(cores=WORKERS)
def attn_bwd_blocked(q:Query, k:KV, v:KV, o:Query, do:Query, lse:LogSum):
  """One worker owns a KV head and accumulates dK and dV over its group in FP32."""
  bs, st, hkv, hdt = k.tiles
  hq = q.tiles[2]
  blk, grp, scale = pick_blk(st), hq // hkv, (hdt * 16)**-0.5
  out_q, out_k = output(Tile[f32, bs*st, hq*hdt]), output(Tile[f32, bs*st, hkv*hdt])
  dq = out_q.reshape(Tile[f32, *q.tiles])
  dk = out_k.reshape(Tile[f32, *k.tiles])
  dv = output(v.spec)
  for b, hk in shard(bs, hkv):
    keys, vals = (load(t[b, :, hk], stages=1) for t in (k, v))
    ak, av = (sram(Tile[f32, st, hdt], stages=1) for _ in range(2))
    for kt in loop(st):
      zero = full(Tile[f32, hdt], 0.)
      ak[kt] = zero
      av[kt] = zero
    for g in loop(grp):
      h = hk * grp + g
      for qt in loop(0, st, blk):
        query, grad, act = (load(t[b, qt:qt+blk, h]) for t in (q, do, o))
        logsum = reg(load(lse[b, h, qt:qt+blk]))
        offsets = causal_offsets(blk)
        delta = full(Tile[f32, blk], 0.)
        for i in range(blk): delta[i] = (grad[i] * act[i]).sum((0, -1))
        # Recompute softmax once and reuse dS for both dQ and dK.
        ps, ds = (sram(Tile[bf16, st, blk]) for _ in range(2))
        for kt in loop(qt+blk):
          s = block_dot(query, keys[kt])
          p = reg(where(offsets < (kt-qt)*16, 0., exp(s * scale - logsum)))
          ps[kt] = p
          dp = block_dot(grad, vals[kt])
          ds[kt] = p * (dp - delta) * scale
        for kt in loop(qt+blk):
          for a, pr, dst in ((grad, ps, av), (query, ds, ak)):
            acc = full(Tile[f32, hdt], 0.)
            for i in range(blk): acc += mm(pr[kt, i].T, a[i])
            pack(acc, dst[kt], add=True)
        acc = full(Tile[f32, blk, hdt], 0.)
        for kt in loop(qt+blk): acc += mm(ds[kt], keys[kt])
        result = pack(acc)
        for i in loop(blk): dq[b, qt+i, h] = result[i]
    for kt in loop(st): dk[b, kt, hk] = ak[kt]
    for kt in loop(st): dv[b, kt, hk] = reg(av[kt])
  return out_q, out_k, dv

# With few heads, or when the head doesn't fit in L1, distribute individual tiles.
def dot(x, y):
  acc = full(Tile[f32], 0.)
  for i in range(x.tiles[0]): acc += mm(x[i], y[i].T)
  return acc

def causal(qt, kt):
  row, col = tile_idx()
  return (col > row) & (qt == kt)

def attention_grad(q, k, v, do, lse, delta, scale, mask):
  p = reg(where(mask, 0., exp(dot(q, k) * scale - lse)))
  ds = reg(p * (dot(do, v) - delta) * scale)
  return p, ds

@kernel(cores=WORKERS)
def attn_fwd(q:Query, k:KV, v:KV):
  bs, st, hq, hdt = q.tiles
  grp = hq // k.tiles[2]
  y, lse = output(q.spec), output(Tile[f32, bs, hq, st])
  for b, h, qt in shard(bs, hq, st):
    hk, query = h // grp, load(q[b, qt, h])
    o, m, total = full(Tile[f32, hdt], 0.), full(Tile[f32], -1e30), full(Tile[f32], 0.)
    for kt in loop(qt + 1):
      key, val = load(k[b, kt, hk]), load(v[b, kt, hk])
      mask = causal(qt, kt)
      s = reg(where(mask, -1e30, dot(query, key) / math.sqrt(hdt * 16)))
      new = reg(maximum(m, s.max(-1)))
      alpha, p = reg(exp(m - new)), reg(where(mask, 0., exp(s - new)))
      total[...] = total * alpha + p.sum(-1)
      o *= alpha
      m[...] = new
      o += mm(pack(p, dtype=bf16), val)
    y[b, qt, h] = o / total
    lse[b, h, qt] = m + log(total)
  return y, lse

@kernel(cores=WORKERS)
def attn_bwd_dq(q:Query, k:KV, v:KV, o:Query, do:Query, lse:LogSum):
  bs, st, hq, hdt = q.tiles
  grp = hq // k.tiles[2]
  delta, out = output(lse.spec), output(Tile[f32, bs*st, hq*hdt])
  dq = out.reshape(Tile[f32, *q.tiles])
  for b, h, qt in shard(bs, hq, st):
    hk = h // grp
    query, grad, act = (load(t[b, qt, h]) for t in (q, do, o))
    logsum = reg(load(lse[b, h, qt]))
    d = (grad * act).sum((0, -1))
    delta[b, h, qt] = d
    acc = full(Tile[f32, hdt], 0.)
    for kt in loop(qt + 1):
      key, val = load(k[b, kt, hk]), load(v[b, kt, hk])
      _, ds = attention_grad(query, key, val, grad, logsum, d, (hdt * 16)**-0.5, causal(qt, kt))
      acc += mm(pack(ds, dtype=bf16), key)
    dq[b, qt, h] = acc
  return delta, out

@kernel(cores=WORKERS)
def attn_bwd_dkv(q:Query, k:KV, v:KV, do:Query, lse:LogSum, delta:LogSum):
  bs, st, hkv, hdt = k.tiles
  grp = q.tiles[2] // hkv
  out_k, dv = output(Tile[f32, bs*st, hkv*hdt]), output(v.spec)
  dk = out_k.reshape(Tile[f32, *k.tiles])
  for b, hk, kt in shard(bs, hkv, st):
    key, val = load(k[b, kt, hk]), load(v[b, kt, hk])
    ak, av = full(Tile[f32, hdt], 0.), full(Tile[f32, hdt], 0.)
    for g in loop(grp):
      h = hk * grp + g
      for qt in loop(kt, st):
        query, grad = load(q[b, qt, h]), load(do[b, qt, h])
        logsum, d = (reg(load(t[b, h, qt])) for t in (lse, delta))
        p, ds = attention_grad(query, key, val, grad, logsum, d, (hdt * 16)**-0.5, causal(qt, kt))
        av += mm(pack(p, dtype=bf16).T, grad)
        ak += mm(pack(ds, dtype=bf16).T, query)
    dk[b, kt, hk] = ak
    dv[b, kt, hk] = av
  return out_k, dv


@kernel(cores=WORKERS)
def swiglu_fwd(gate:Tile[bf16,"mt","g",4], up:Tile[bf16,"mt","g",4]):
  out = output(gate.spec)
  for m, j in shard(*gate.tiles[:2]):
    g, u = load(gate[m, j]), load(up[m, j])
    out[m, j] = silu(g) * u
  return out

@kernel(cores=WORKERS)
def swiglu_bwd(grad:Tile[f32,"mt","g",4], gate:Tile[bf16,"mt","g",4], up:Tile[bf16,"mt","g",4]):
  dg, du, act_t = (output(gate.spec) for _ in range(3))
  for m, j in shard(*gate.tiles[:2]):
    da = reg(load(grad[m, j]))
    g, u = (reg(load(t[m, j]), dtype=f32) for t in (gate, up))
    s = reg(sigmoid(g))
    du[m, j] = da * g * s
    dg[m, j] = da * u * s * (1. + g * (1. - s))
    # Reuse the sigmoid for the down projection's weight gradient.
    act_t[m, j] = pack(g * s * u, dtype=bf16).T
  return dg, du, act_t

# ***** Tied embedding *****

@kernel(cores=WORKERS)
def embed_fwd(w:Tile[f32,"db","vt",4], tokens:Row[i32,"mt"]):
  mt, db = tokens.tiles[0], w.tiles[0]
  out = output(Tile[f32, mt, db, 4])
  for m, d in shard(mt, db):
    ids, block = load(tokens[m]), sram(Tile[f32, 4])
    # Both sides are tiled. DMA each token directly into the matching row of four faces.
    for r in loop(16):
      tok = scalar(ids[0, r]).clamp(0, 16*w.tiles[1]-1)
      block[:, r] = w[d, tok // 16, :, tok % 16]
    out[m, d] = block
  return out

@kernel(cores=WORKERS)
def embed_bwd(dh:Tile[f32,"mt","db",4], tokens:Row[i32,"mt"], dw:Tile[f32,"db","vt",4]):
  mt, db, _ = dh.tiles
  dh = dh.reshape(Row[f32, mt, db * 4, 16])
  dw = dw.reshape(Row[f32, db, -1, 4, 16])
  for d in shard(db * 4):
    for m in loop(mt):
      ids, grad = load(tokens[m]), load(dh[m, d])
      for r in loop(16):
        tok = scalar(ids[0, r]).clamp(0, 16*dw.tiles[1]-1)
        row = dw[d // 4, tok // 16, d % 4, tok % 16]
        buf = load(row, stages=1)
        buf[...] = buf + grad[r]
        row[...] = buf

# ***** Parallel chunked cross-entropy *****

def label_offsets(targets, blk):
  # Compare one block base per iteration. Each lane accounts for its own vocabulary offset.
  _, col = tile_idx()
  base = reg(load(targets) - col)
  labels = full(Tile[i32, blk], 0)
  for j in range(blk): labels[j] = base - j*16
  return labels

@kernel(cores=WORKERS)
def ce_stats_part(logits:Tile[f32,"ct","vt"], targets:Tile[i32,"ct"], *, v_splits):
  ct, vt = logits.tiles
  count = vt // v_splits
  blk = pick_blk(count)
  x = logits.reshape(Tile[f32, ct, v_splits, count//blk, blk])
  out = tuple(output(Tile[f32, ct, v_splits]) for _ in range(3))
  for t, vs in shard(ct, v_splits):
    labels = label_offsets(targets[t], blk)
    mx, total, target = (full(Tile[f32, blk], value) for value in (-1e30, 0., 0.))
    for i in loop(count//blk):
      v = reg(load(x[t, vs, i]))
      match = labels == (vs*count + i*blk)*16
      target[...] = where(match, v, target)
      # Maintain one stable online sum per column. Only the smaller term needs rescaling.
      p = reg(exp(-abs(v - mx)))
      total[...] = where(v > mx, total*p + 1., total + p)
      mx[...] = maximum(mx, v)
    m = mx.max((0, -1))
    s = (total * exp(mx - m)).sum((0, -1))
    for value, dst in zip((m, s, target.sum((0, -1))), out): dst[t, vs] = value
  return out

Stats = Tile[f32, "ct", "v_splits"]

@kernel(cores=WORKERS)
def ce_stats_merge(max_part:Stats, sum_part:Stats, tgt_part:Stats, loss_part:Row[f32,"ct"]):
  ct, v_splits = max_part.tiles
  out = output(Tile[f32, ct])
  for t in shard(ct):
    mx, total, target = (full(Tile[f32], v) for v in (-1e30, 0., 0.))
    for vs in loop(v_splits):
      m, s, v = (reg(load(x[t, vs])) for x in (max_part, sum_part, tgt_part))
      new = reg(maximum(mx, m))
      total[...] = total * exp(mx - new) + s * exp(m - new)
      mx[...] = new
      target += v
    lse = reg(mx + log(total))
    out[t] = lse
    loss_part[t] = (lse - target).sum(-2)
  return out

@kernel(cores=WORKERS)
def ce_dlogits(logits:Tile[f32,"ct","vt"], targets:Tile[i32,"ct"], lse:Tile[f32,"ct"], *, v_splits, total_tokens):
  ct, vt = logits.tiles
  count = vt // v_splits
  blk = pick_blk(count)
  out = output(Tile[bf16, ct, vt])
  x, y = (v.reshape(Tile[v.dtype, ct, v_splits, count//blk, blk]) for v in (logits, out))
  for t, vs in shard(ct, v_splits):
    labels = label_offsets(targets[t], blk)
    m = reg(load(lse[t]))
    for i in loop(count//blk):
      p = reg(exp(load(x[t, vs, i]) - m))
      match = labels == (vs*count + i*blk)*16
      y[t, vs, i] = where(match, p - 1., p) / total_tokens
  return out

@kernel(cores=1)
def sum_loss(parts:Row[f32,"mt"]):
  mt, = parts.tiles
  out = output(Row[f32])
  x = load(parts)
  total = full(Row[f32], 0.)
  for i in loop(mt): total += x[i]
  out[...] = total / (mt * 16)
  return out

# ***** Adam / AdamW *****

@kernel(cores=1)
def adam_schedule(opt:Row[f32], *, b1, b2):
  x = load(opt)
  db1, db2, lr = reg(x[0,0] * b1), reg(x[0,1] * b2), reg(x[0,2])
  bc1, bc2 = reg(1 / (1. - db1)), reg(1 / (1. - db2))
  i = lane()
  y = reg(where(i == 0, db1, where(i == 1, db2, where(i == 2, lr, 0.))))
  opt[...] = where(i == 3, bc1, where(i == 4, bc2, where(i == 5, lr * bc1, y)))

@functools.cache
def optimizer(nc=WORKERS, chunk=None):
  """The same weight update handles norms, matrices and optional two-card gradient exchange."""
  @kernel(cores=nc)
  def adam_step(param:Spec, grad:Spec, m:Spec, v:Spec, opt:Row[f32], *shadow:Tile[bf16,"n_tiles"],
                n_tiles, b1, b2, eps, wd=0., bf16_exch=False):
    layout = Tile if shadow else Row
    width = chunk or pick_blk(n_tiles)
    blk, count = pick_blk(width), n_tiles // width
    sub = width // blk
    p, g, m, v = (x.reshape(layout[f32, count, sub, blk]) for x in (param, grad, m, v))
    if shadow: pb = shadow[0].reshape(Tile[bf16, count, sub, blk])
    schedule = load(opt)
    lr, step, correction = schedule[0,2], schedule[0,5], schedule[0,4]
    for i in (loop((count+nc-1)//nc) if chunk else shard(count)):
      index = i * nc + core.id if chunk else i
      j = minimum(index, count - 1) if chunk else index
      local = load(g[j], stages=2)
      if chunk:
        peer = sram(layout[bf16 if bf16_exch else f32, sub, blk], stages=2)
        send = local
        if bf16_exch:
          send = sram(peer.spec, stages=2)
          for s in loop(sub): send[s] = reg(local[s])
        copy(send, peer, route=LINK)
      for s in loop(sub):
        w, mu, var = (reg(load(t[j, s], stages=2)) for t in (p, m, v))
        dg = reg(local[s])
        if chunk: dg = reg((dg + peer[s]) * .5)
        mu = reg(mu * b1 + dg * (1. - b1))
        var = reg(var * b2 + dg * dg * (1. - b2))
        if wd: w *= 1. - lr * wd
        w -= mu * step / (sqrt(var * correction) + eps)
        updates = [(w, p), (mu, m), (var, v)]
        if shadow: updates.append((w, pb))
        for value, dst in updates:
          if chunk and count % nc: copy(pack(value, dtype=dst.dtype), dst[j, s], where=index < count)
          else: dst[j, s] = value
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
    self.dw = empty_f32(*wshape, device=device or 0, offline=offline) if shared_dw is None else shared_dw
    self.m = zeros_f32(*wshape, device=device or 0, offline=offline)
    self.v = zeros_f32(*wshape, device=device or 0, offline=offline)
  def unpack_w(self) -> np.ndarray: return untile_weight(self.w_f32.numpy(), self.k, self.n)
  def unpack_dw(self) -> np.ndarray: return untile_weight(self.dw.numpy(), self.k, self.n)

class NormParam:
  """A 1D RMSNorm parameter [dt, 1, 16] in FP32."""
  def __init__(self, d:int, init:np.ndarray|None=None, shared_dw:Tensor|None=None,
               device:str|None=None, copy_from:NormParam|None=None, offline:bool=False):
    self.d, self.n_tiles = d, d // 16
    if offline:
      self.w = Tensor.abstract((d,), f32)
    elif copy_from is not None:
      assert device is not None
      self.w = copy_from.w.to(device)
    else:
      self.w = tt_f32(np.ones(d, np.float32) if init is None else init, device=device or 0)
    self.dw = empty_f32(d, device=device or 0, offline=offline) if shared_dw is None else shared_dw
    self.m = zeros_f32(d, device=device or 0, offline=offline)
    self.v = zeros_f32(d, device=device or 0, offline=offline)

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
    self.v_splits = max(s for s in range(1, min(cfg.vt, max(1, 128 // self.ct)) + 1) if cfg.vt % s == 0)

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
      self.opt_state = Tensor.abstract((16,), f32)
      self.cos_tab = Tensor.abstract((self.st, cfg.hdt // 2, 16, 16), f32)
      self.sin_tab = Tensor.abstract((self.st, cfg.hdt // 2, 16, 16), f32)
    else:
      opt_state = np.zeros(16, np.float32)
      opt_state[0], opt_state[1], opt_state[2] = 1.0, 1.0, lr
      self.opt_state = tt_f32(opt_state, device=self.device)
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
      for rm, rn, slab, folded in gemm_plans(mb, nb, kt, grid().cols):
        try:
          return self.graph(gemm_4x4, *args, mb=mb, nb=nb, kt=kt, rm=rm, rn=rn, slab=slab, folded=folded, **config)
        except L1Overflow: continue  # Placement includes rings, tails, code and live L1 reservations.
    self.graph(gemm_small, *args, mt=mt, kt=kt, nb=nb, **config)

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
    args = (p.w_f32, p.dw, p.m, p.v, self.opt_state, p.w_bf16) if matrix else (p.w, p.dw, p.m, p.v, self.opt_state)
    plan = pick_ddp_plan(p.n_tiles, max_chunk=(128 if self.ddp_bf16 else 64) if matrix else 16, min_blk=4 if matrix else 1)
    self.graph(optimizer(*plan) if self.ddp else optimizer(), *args, n_tiles=p.n_tiles, b1=self.b1, b2=self.b2,
               eps=self.eps, wd=self.wd if matrix else 0., bf16_exch=matrix and self.ddp_bf16)

  def rope(self, x:Tensor, inverse:bool=False):
    # The input folds (batch, sequence) and (head, 2, half) into two axes.
    return self.graph(rope_grad if inverse else rope_apply, x, self.cos_tab, self.sin_tab, bs=self.bs)

  def _attn_fwd(self, q, k, v):
    if self.block_fwd:
      try: return self.graph(attn_fwd_blocked, q, k, v, **self.attention)
      except L1Overflow: self.block_fwd = False
    return self.graph(attn_fwd, q, k, v, **self.attention)

  def _attn_bwd(self, a, do):
    if self.block_bwd:
      try: return self.graph(attn_bwd_blocked, a.q, a.k, a.v, a.attn, do, a.lse, **self.attention)
      except L1Overflow: self.block_bwd = False
    d, dq = self.graph(attn_bwd_dq, a.q, a.k, a.v, a.attn, do, a.lse, **self.attention)
    dk, dv = self.graph(attn_bwd_dkv, a.q, a.k, a.v, do, a.lse, d, **self.attention)
    return dq, dk, dv

  def forward(self, tokens:Tensor):
    cfg, mt = self.cfg, self.mt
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
    parts = self.graph.empty_like(grad, shape=(chunks, ct, 16))
    config = dict(v_splits=self.v_splits)
    for i in range(chunks):
      x = chunk(h, chunks, i, ct, dt, 16, 16)
      t = chunk(targets, chunks, i, ct, 16, 16)
      dx = chunk(grad, chunks, i, ct, dt, 16, 16)
      logits = self.graph.empty_like(grad, shape=(ct, vt, 16, 16))
      self._gemm(x, self.embed.w_bf16, logits, ct, dt, vt, T_b=True)
      stats = self.graph(ce_stats_part, logits, t, **config)
      lse = self.graph(ce_stats_merge, *stats, chunk(parts, chunks, i, ct, 16))
      dy = self.graph(ce_dlogits, logits, t, lse, total_tokens=mt*16, **config)
      self._gemm(dy, self.embed.w_bf16, dx, ct, vt, dt)
      self._mm_linear_bwd_w(dy, x, self.embed.dw, ct, vt, dt, add_out=i>0)
    return self.graph(sum_loss, parts.view(mt,1,16)), grad

  def backward_and_opt(self, tokens:Tensor, saved:list[SavedLayer], h:Tensor, rstd:Tensor, dh_norm:Tensor):
    cfg, mt, dt, ft, kvt = self.cfg, self.mt, self.cfg.dt, self.cfg.ft, self.cfg.kvt
    dh = self.graph.empty_like(h)
    if self.fused_opt: self.graph(adam_schedule, self.opt_state, b1=self.b1, b2=self.b2)

    def norm_bwd(x, scales, norm, *, add_out=True, for_gemm=True):
      result = self.graph(rmsnorm_bwd_dx, dh_norm, x, scales, norm.w, dh, add_out=add_out, for_gemm=for_gemm)
      partial, grad = result if for_gemm else (result, None)
      self.graph(rmsnorm_bwd_dg, partial, norm.dw)
      if self.fused_opt: self._update(norm)
      return grad

    # 1. Final RMSNorm backward
    dh_bf16 = norm_bwd(h, rstd, self.final_norm, add_out=False)

    # 2. Transformer layers in reverse
    for l in reversed(self.layers):
      a = saved.pop()
      # --- MLP backward ---
      dact = self.graph.empty_like(a.gate, dtype=f32)
      self._mm_linear_bwd_x(dh_bf16, l.w_down, dact, mt)
      dgate, dup, act_t = self.graph(swiglu_bwd, dact, a.gate, a.up)
      self._mm_linear_bwd_w(act_t, dh_bf16, l.w_down.dw, mt, ft, dt, transposed_faces=True)
      if self.fused_opt: self._update(l.w_down)

      self._mm_linear_bwd_x(dgate, l.w_gate, dh_norm, mt, add_out=False)
      self._mm_linear_bwd_x(dup, l.w_up, dh_norm, mt, add_out=True)

      self._mm_linear_bwd_w(a.x_norm2_t, dgate, l.w_gate.dw, mt, dt, ft, transposed_faces=True)
      if self.fused_opt: self._update(l.w_gate)
      self._mm_linear_bwd_w(a.x_norm2_t, dup, l.w_up.dw, mt, dt, ft, transposed_faces=True)
      if self.fused_opt: self._update(l.w_up)

      dh_bf16 = norm_bwd(a.mid, a.rstd2, l.norm2)

      # --- Attention backward ---
      do = self.graph.empty_like(a.attn)
      self._mm_linear_bwd_x(dh_bf16, l.wo, do, mt)
      self._mm_linear_bwd_w(a.attn, dh_bf16, l.wo.dw, mt, dt, dt)
      if self.fused_opt: self._update(l.wo)

      dq, dk, dv = self._attn_bwd(a, do)
      dq_bf16 = self.rope(dq, inverse=True)
      dk_bf16 = self.rope(dk, inverse=True)

      self._mm_linear_bwd_x(dq_bf16, l.wq, dh_norm, mt, add_out=False)
      self._mm_linear_bwd_x(dk_bf16, l.wk, dh_norm, mt, add_out=True)
      self._mm_linear_bwd_x(dv, l.wv, dh_norm, mt, add_out=True)

      self._mm_linear_bwd_w(a.x_norm1, dq_bf16, l.wq.dw, mt, dt, dt)
      if self.fused_opt: self._update(l.wq)
      self._mm_linear_bwd_w(a.x_norm1, dk_bf16, l.wk.dw, mt, dt, kvt)
      if self.fused_opt: self._update(l.wk)
      self._mm_linear_bwd_w(a.x_norm1, dv, l.wv.dw, mt, dt, kvt)
      if self.fused_opt: self._update(l.wv)

      dh_bf16 = norm_bwd(a.x, a.rstd1, l.norm1, for_gemm=bool(saved))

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
    self.step(Tensor.abstract((self.mt, 16), i32), Tensor.abstract((self.mt, 16, 16), i32))
    return self.graph

  def make_batch(self, token_ids:np.ndarray, target_ids:np.ndarray) -> tuple[Tensor, Tensor]:
    tok = token_ids.reshape(self.mt, 16).astype(np.int32)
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
  for label, ddp, bf16 in (("single-card", False, False), ("ddp-f32", True, False), ("ddp-bf16", True, True)):
    trainer = Llama3Trainer(cfg=LLAMA3_TINY, bs=2, seq_len=64, wd=0.01, chunk_tiles=4,
                            fused_opt=True, ddp=ddp, ddp_bf16=bf16, offline=True)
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
