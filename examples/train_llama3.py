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
from tinybh import (A, B, D, BF16, F32, I32, Broadcast, CommandGraph, LINK, Tensor, axis, copy, core, empty, exp,
                    get_cluster, grid, grid_2d, kernel, l1, lane, log2, loop, mm, output, pack, recip, rsqrt, scalar,
                    sigmoid, silu, sqrt)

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
# Kernels (all in tinybh.kernel)
# =============================================================================
# Activations: [MT, CT, 16_m, 16_c] (MT = B * S // 16, MB = MT // 4).
# Tilized linear weights: [NB, KT, 4_n, 16_k, 16_n] (same storage as [NB, KB, 4_k, 4_n, 16_k, 16_n]).
# Tilized tied embed/lm_head weight: [DB, VT, 4_d, 16_v, 16_d] (same storage as [DB, VB, 4_v, 4_d, 16_v, 16_d]).
# Norm weights: [DT, 1, 16] FP32.

WORKERS, FACE = grid().workers, (1, 16, 16)

def jobs(count):
  base, size = axis(count, "core")
  return loop(base, base + size)

@kernel(cores=WORKERS)
def cast_bf16(x):
  out = output(x.shape, BF16)
  src, dst = (t.reshape(-1, 4, 16, 16) for t in (x, out))
  for i in jobs(src.shape[0]):
    copy(pack(D(copy(src[i])), dtype=BF16), dst[i])
  return out

@kernel(cores=WORKERS)
def zero_tiles(buf):
  rows = 16 if buf.numel % 256 == 0 else 1
  blk = pick_blk(buf.numel // (rows*16))
  tiles = buf.reshape(-1, blk, rows, 16)
  zeros = pack(empty((blk, rows, 16), buf.dtype))
  for i in jobs(tiles.shape[0]): copy(zeros, tiles[i])

@kernel(cores=WORKERS)
def repack_4m(src, *, mb, kt):
  """Interleave groups of four M tiles for contiguous row multicast."""
  x = src.reshape(mb, 4, kt, 16, 16)
  out = output((mb, kt, 4, 16, 16), src.dtype)
  for job in jobs(mb * kt):
    m, k = job // kt, job % kt
    copy(copy(x[m, :, k], d=4), out[m, k])
  return out

@kernel(cores=WORKERS)
def repack_t4(src, *, mt, kb):
  x = src.reshape(mt, kb, 4, 16, 16)
  out = output((kb, mt, 4, 16, 16), src.dtype)
  for job in jobs(kb * mt):
    k, m = job // mt, job % mt
    copy(pack(D(A(copy(x[m, k], d=4), T=True))), out[k, m])
  return out

@kernel(cores=WORKERS)
def repack_wt(src, *, kb, nb):
  x = src.reshape(nb, kb, 4, 4, 16, 16)
  out = output((kb, nb * 4, 4, 16, 16), src.dtype)
  for job in jobs(kb * nb):
    k, n = job // nb, job % nb
    for i in loop(4):
      copy(pack(D(A(copy(x[n, k, :, i], d=4), T=True))), out[k, n*4+i])
  return out

# ***** 2D multicast GEMM *****

@kernel(cores=(grid().cols - 1, 10))
def gemm_4x4(a, b, c, *residual, mb, nb, kt, rm, rn, slab, add_out, tilized_out, phases):
  """Rows share A on NoC0, columns share B on NoC1. Shrink both groups on the final wave."""
  x = a.reshape(mb, kt, 4, 16, 16)
  w = b.reshape(kt, nb, 4, 16, 16) if tilized_out else b.reshape(nb, kt, 4, 16, 16)
  def block(t, m, n):
    if tilized_out: return t.reshape(nb, mb, 4, 4, 16, 16)[n, m]
    return t.reshape(mb, 4, nb, 4, 16, 16)[m, :, n]
  for m, n, row, col in grid_2d(mb, nb, step=(rm, rn)):
    buf = l1((rm, rn, 4, 4, 16, 16), c.dtype)
    if add_out or residual:
      for r in loop(rm):
        for j in loop(rn): copy(block(residual[0] if residual else c, m+r, n+j), buf[r, j])
    for k0 in loop(0, kt, slab):
      weights = w[k0:k0+slab, n:n+rn] if tilized_out else w[n:n+rn, k0:k0+slab]
      lb = copy(weights, route=col, d=2)
      for r in loop(rm):
        la = copy(x[m+r, k0:k0+slab], route=row, d=4)
        for j in loop(rn):
          acc = empty((4, 4, 16, 16), at=0, d=2)
          for k in loop(slab):
            acc = mm(acc, A(lb[k, j] if tilized_out else lb[j, k]), B(la[k]), p=phases)
          pack(acc, buf[r, j], add=True if add_out or residual else k0 > 0)
    for r in loop(rm):
      for j in loop(rn): copy(buf[r, j], block(c, m+r, n+j))

@kernel(cores=WORKERS)
def gemm_small(a, b, c, *residual, mt, kt, nb, add_out=False):
  x, w, out = a.reshape(mt, kt, 16, 16), b.reshape(nb, kt, 4, 16, 16), c.reshape(mt, nb, 4, 16, 16)
  for job in jobs(mt * nb):
    m, n = job // nb, job % nb
    if add_out or residual:
      src = copy(residual[0].reshape(out.shape)[m, n] if residual else out[m, n])
      acc = D(A(src), dtype=F32) if src.dtype is BF16 else D(src)
    else: acc = empty((4, 16, 16))
    for k in loop(kt): acc = mm(acc, A(copy(w[n, k], d=4)), B(copy(x[m, k], d=4)))
    copy(pack(acc, dtype=c.dtype), out[m, n])

# ***** RMSNorm *****

def gamma_rows(g):
  return D(B(D(copy(g))), (g.shape[0], 16, 16), bcast=Broadcast.ROW)

@kernel(cores=WORKERS)
def rmsnorm_fwd(x, gamma, *, mt, dt, eps):
  out, scales = output(x.shape, BF16), output((mt, 16, 16))
  blk = pick_blk(dt)
  x, y = (t.reshape(mt, -1, blk, 16, 16) for t in (x, out))
  g = gamma.reshape(-1, blk, 1, 16)
  for m in jobs(mt):
    acc = D(0., FACE)
    for j in loop(dt // blk):
      block = copy(x[m, j])
      for t in range(blk):
        v = D(block[t:t+1])
        acc = D(acc + v * v, to=acc)
    rstd = D(rsqrt(acc.sum(2) / (dt * 16) + eps))
    copy(pack(rstd), scales[m])
    for j in loop(dt // blk):
      v = D(D(copy(x[m, j])) * rstd * gamma_rows(g[j]))
      copy(pack(v, dtype=BF16), y[m, j])
  return out, scales

@kernel(cores=WORKERS)
def rmsnorm_bwd_dx(dy, x, scales, gamma, dx, *, mt, dt, add_out):
  blk = pick_blk(dt)
  dy, x, dx = (t.reshape(mt, -1, blk, 16, 16) for t in (dy, x, dx))
  g = gamma.reshape(-1, blk, 1, 16)
  for m in jobs(mt):
    rstd = D(copy(scales[m:m+1]))
    dot = D(0., FACE)
    for j in loop(dt // blk):
      w, grad, inp = gamma_rows(g[j]), copy(dy[m, j]), copy(x[m, j])
      for t in range(blk):
        dot = D(dot + D(grad[t:t+1]) * w[t:t+1] * D(inp[t:t+1]) * rstd, to=dot)
    dot = D(dot.sum(2) / (dt * 16))
    for j in loop(dt // blk):
      w, grad, inp = gamma_rows(g[j]), D(copy(dy[m, j])), D(copy(x[m, j]))
      v = rstd * (grad * w - inp * rstd * dot)
      copy(pack(D(v + D(copy(dx[m, j])) if add_out else v)), dx[m, j])

@kernel(cores=WORKERS)
def rmsnorm_bwd_dg(dy, x, scales, dgamma, *, mt, dt):
  dy, x = (v.reshape(mt, dt, 16, 16) for v in (dy, x))
  for d in jobs(dt):
    acc = D(0., FACE)
    for m in loop(mt):
      grad, inp, rstd = D(copy(dy[m, d:d+1])), D(copy(x[m, d:d+1])), D(copy(scales[m:m+1]))
      acc = D(acc + grad * inp * rstd, to=acc)
    copy(pack(acc.sum(1)), dgamma.reshape(dt, 1, 16)[d])

@kernel(cores=WORKERS)
def rope_apply(x, cos_tab, sin_tab, *, bs, st, n_heads, hdt, inverse=False):
  out = output(x.shape, BF16)
  x, y = (v.reshape(bs, st, n_heads, 2, hdt//2, 16, 16) for v in (x, out))
  for job in jobs(bs * st * n_heads):
    b, s, h = job // (st * n_heads), (job // n_heads) % st, job % n_heads
    lo, hi = (copy(x[b, s, h, i]) for i in range(2))
    a, z = (D(A(v), dtype=F32) if x.dtype is BF16 else D(v) for v in (lo, hi))
    cos, sin = D(copy(cos_tab[s])), D(copy(sin_tab[s]))
    if inverse: sin = -sin
    copy(pack(D(a * cos - z * sin), dtype=BF16), y[b, s, h, 0])
    copy(pack(D(z * cos + a * sin), dtype=BF16), y[b, s, h, 1])
  return out

# ***** Causal grouped-query attention *****

def heads(t, bs, st, h):
  return t.reshape(bs, st, h, -1, 16, 16)

def dot(x, y):
  acc = empty(FACE)
  for i in range(x.shape[0]): acc = mm(acc, A(y[i], T=True), B(x[i]))
  return acc

def causal(qt, kt):
  return ((lane() & 15) > (lane() >> 4)) & qt.eq(kt)

def attention_grad(q, k, v, do, lse, delta, scale, mask):
  p = D(mask.where(0., exp(dot(q, k) * scale - lse)))
  ds = D(p * (dot(do, v) - delta) * scale)
  return p, ds

@kernel(cores=WORKERS)
def attn_fwd(q, k, v, *, bs, st, hq, hkv, hdt):
  out, lse = output(q.shape, q.dtype), output((bs, hq, st, 16, 16))
  q, y = (heads(t, bs, st, hq) for t in (q, out))
  k, v = (heads(t, bs, st, hkv) for t in (k, v))
  for job in jobs(bs * hq * st):
    b, h, qt = job // (hq * st), (job // st) % hq, job % st
    hk, query = h // (hq // hkv), copy(q[b, qt, h])
    o, m, total = D(0., (hdt, 16, 16)), D(-1e30, FACE), D(0., FACE)
    for kt in loop(qt + 1):
      key, val = copy(k[b, kt, hk]), copy(v[b, kt, hk])
      mask = causal(qt, kt)
      s = D(mask.where(-1e30, dot(query, key) / math.sqrt(hdt * 16)))
      new = D(m.maximum(s.max(2)))
      alpha, p = D(exp(m - new)), D(mask.where(0., exp(s - new)))
      total = D(total * alpha + p.sum(2), to=total)
      o = D(o * alpha, to=o)
      m = D(new, to=m)
      o = mm(o, A(val), B(pack(p, dtype=BF16)))
    copy(pack(D(o * recip(total)), dtype=BF16), y[b, qt, h])
    copy(pack(D(m + log2(total) * math.log(2))), lse[b, h, qt])
  return out, lse

@kernel(cores=WORKERS)
def attn_bwd_dq(q, k, v, o, do, lse, *, bs, st, hq, hkv, hdt):
  delta, out = output(lse.shape), output(q.shape)
  q, o, do, dq = (heads(t, bs, st, hq) for t in (q, o, do, out))
  k, v = (heads(t, bs, st, hkv) for t in (k, v))
  for job in jobs(bs * hq * st):
    b, h, qt = job // (hq * st), (job // st) % hq, job % st
    hk = h // (hq // hkv)
    query, grad, act = (copy(t[b, qt, h]) for t in (q, do, o))
    logsum = D(copy(lse[b, h, qt:qt+1]))
    prod = D(A(grad), dtype=F32) * D(A(act), dtype=F32)
    d = prod.sum((0, 2))
    copy(pack(d), delta[b, h, qt])
    acc = D(0., (hdt, 16, 16))
    for kt in loop(qt + 1):
      key, val = copy(k[b, kt, hk]), copy(v[b, kt, hk])
      _, ds = attention_grad(query, key, val, grad, logsum, d, (hdt * 16)**-0.5, causal(qt, kt))
      acc = mm(acc, A(key), B(pack(ds, dtype=BF16)))
    copy(pack(acc), dq[b, qt, h])
  return delta, out

@kernel(cores=WORKERS)
def attn_bwd_dkv(q, k, v, do, lse, delta, *, bs, st, hq, hkv, hdt):
  out_k, out_v = output(k.shape), output(v.shape)
  q, do = (heads(t, bs, st, hq) for t in (q, do))
  k, v, dk, dv = (heads(t, bs, st, hkv) for t in (k, v, out_k, out_v))
  grp = hq // hkv
  for job in jobs(bs * hkv * st):
    b, hk, kt = job // (hkv * st), (job // st) % hkv, job % st
    key, val = copy(k[b, kt, hk]), copy(v[b, kt, hk])
    ak, av = D(0., (hdt, 16, 16)), D(0., (hdt, 16, 16))
    for g in loop(grp):
      h = hk * grp + g
      for qt in loop(kt, st):
        query, grad = copy(q[b, qt, h]), copy(do[b, qt, h])
        logsum, d = (D(copy(t[b, h, qt:qt+1])) for t in (lse, delta))
        p, ds = attention_grad(query, key, val, grad, logsum, d, (hdt * 16)**-0.5, causal(qt, kt))
        av = mm(av, A(grad), B(pack(p, dtype=BF16)).T())
        ak = mm(ak, A(query), B(pack(ds, dtype=BF16)).T())
    copy(pack(ak), dk[b, kt, hk])
    copy(pack(av), dv[b, kt, hk])
  return out_k, out_v

@kernel(cores=WORKERS)
def swiglu_fwd(gate, up):
  out = output(gate.shape, BF16)
  gate, up, act = (t.reshape(-1, 4, 16, 16) for t in (gate, up, out))
  for j in jobs(gate.shape[0]):
    g, u = (D(A(copy(t[j])), dtype=F32) for t in (gate, up))
    copy(pack(D(silu(g) * u), dtype=BF16), act[j])
  return out

@kernel(cores=WORKERS)
def swiglu_bwd(grad, gate, up):
  dg, du = output(gate.shape, BF16), output(up.shape, BF16)
  grad, gate, up, dgate, dup = (t.reshape(-1, 4, 16, 16) for t in (grad, gate, up, dg, du))
  for j in jobs(gate.shape[0]):
    da = D(copy(grad[j]))
    g, u = (D(A(copy(t[j])), dtype=F32) for t in (gate, up))
    s = D(sigmoid(g))
    copy(pack(D(da * g * s), dtype=BF16), dup[j])
    copy(pack(D(da * u * s * (1. + g * (1. - s))), dtype=BF16), dgate[j])
  return dg, du

# ***** Tied embedding *****

@kernel(cores=WORKERS)
def embed_fwd(w, tokens, *, mt, db):
  w = w.reshape(db, -1, 4, 16, 16)
  out = output((mt, db * 4, 16, 16))
  y = out.reshape(mt, db, 4, 16, 16)
  for job in jobs(mt * db):
    m, d = job // db, job % db
    ids, block = copy(tokens[m]), l1((4, 16, 16))
    # Both sides are tiled. DMA each token directly into the matching row of four faces.
    for r in loop(16):
      tok = scalar(ids[r]).clamp(0, 16*w.shape[1]-1)
      copy(w[d, tok // 16, :, tok % 16], block[:, r])
    copy(block, y[m, d])
  return out

@kernel(cores=WORKERS)
def embed_bwd(dh, tokens, dw, *, mt, db):
  dh = dh.reshape(mt, db * 4, 16, 1, 16)
  dw = dw.reshape(db, -1, 4, 16, 1, 16)
  for d in jobs(db * 4):
    for m in loop(mt):
      ids, grad = copy(tokens[m]), copy(dh[m, d])
      for r in loop(16):
        tok = scalar(ids[r]).clamp(0, 16*dw.shape[1]-1)
        row = dw[d // 4, tok // 16, d % 4, tok % 16]
        buf = copy(row, d=1)
        pack(D(D(buf) + D(grad[r])), buf)
        copy(buf, row)

# ***** Parallel chunked cross-entropy *****

@kernel(cores=WORKERS)
def ce_stats_part(logits, targets, *, ct, vt, v_splits):
  count = vt // v_splits
  x = logits.reshape(ct, v_splits, count, 1, 16, 16)
  out = tuple(output((ct, v_splits, 16, 16)) for _ in range(3))
  for job in jobs(ct * v_splits):
    t, vs = job // v_splits, job % v_splits
    labels = D(copy(targets[t:t+1]))
    mx, total, target = D(-1e30, FACE), D(0., FACE), D(0., FACE)
    for i in loop(count):
      v = D(copy(x[t, vs, i]))
      match = ((lane() & 15) + (vs * count + i) * 16).eq(labels)
      target = D(match.where(v, target), to=target)
      new = D(mx.maximum(v.max(2)))
      total = D(total * exp(mx - new) + exp(v - new).sum(2), to=total)
      mx = D(new, to=mx)
    for value, dst in zip((mx, total, target.sum(2)), out): copy(pack(value), dst[t, vs])
  return out

@kernel(cores=WORKERS)
def ce_stats_merge(max_part, sum_part, tgt_part, loss_part, *, ct, v_splits):
  out = output((ct, 16, 16))
  for t in jobs(ct):
    mx, total, target = D(-1e30, FACE), D(0., FACE), D(0., FACE)
    for vs in loop(v_splits):
      m, s, v = (D(copy(x[t, vs:vs+1])) for x in (max_part, sum_part, tgt_part))
      new = D(mx.maximum(m))
      total = D(total * exp(mx - new) + s * exp(m - new), to=total)
      mx = D(new, to=mx)
      target = D(target + v, to=target)
    lse = D(mx + log2(total) * math.log(2))
    copy(pack(lse), out[t])
    loss = (lse - target).sum(1)
    copy(pack(loss), loss_part[t])
  return out

@kernel(cores=WORKERS)
def ce_dlogits(logits, targets, lse, *, ct, vt, v_splits, total_tokens):
  count = vt // v_splits
  out = output(logits.shape, BF16)
  x, y = (v.reshape(ct, v_splits, count, 1, 16, 16) for v in (logits, out))
  for job in jobs(ct * v_splits):
    t, vs = job // v_splits, job % v_splits
    labels, m = D(copy(targets[t:t+1])), D(copy(lse[t:t+1]))
    for i in loop(count):
      p = D(exp(D(copy(x[t, vs, i])) - m))
      match = ((lane() & 15) + (vs * count + i) * 16).eq(labels)
      copy(pack(D(match.where(p - 1., p) / total_tokens), dtype=BF16), y[t, vs, i])
  return out

@kernel(cores=1)
def sum_loss(parts, *, mt):
  out = output((16,))
  x = copy(parts.reshape(mt, 1, 1, 16))
  total = D(0., (1, 1, 16))
  for i in loop(mt): total = D(total + D(x[i]), to=total)
  copy(pack(D(total / (mt * 16))), out)
  return out

# ***** Adam / AdamW *****

@kernel(cores=1)
def adam_schedule(opt, *, b1, b2):
  x, row = copy(opt), (1, 1, 16)
  db1, db2, lr = D(x[0] * b1, row), D(x[1] * b2, row), D(x[2], row)
  bc1, bc2 = D(recip(1. - db1)), D(recip(1. - db2))
  i = lane()
  y = D(i.eq(0).where(db1, i.eq(1).where(db2, i.eq(2).where(lr, 0.))))
  y = D(i.eq(3).where(bc1, i.eq(4).where(bc2, i.eq(5).where(lr * bc1, y))))
  copy(pack(y), opt)

@functools.cache
def optimizer(nc=WORKERS, chunk=None):
  """The same weight update handles norms, matrices and optional two-card gradient exchange."""
  @kernel(cores=nc)
  def adam_step(param, grad, m, v, opt, *bf16, n_tiles, b1, b2, eps, wd=0., bf16_exch=False):
    rows = 16 if bf16 else 1
    width = chunk or pick_blk(n_tiles)
    blk, count = pick_blk(width), n_tiles // width
    sub = width // blk
    p, g, m, v = (x.reshape(count, sub, blk, rows, 16) for x in (param, grad, m, v))
    if bf16: pb = bf16[0].reshape(p.shape)
    schedule = copy(opt)
    lr, step, correction = schedule[2], schedule[5], schedule[4]
    for i in (loop((count+nc-1)//nc) if chunk else jobs(count)):
      index = i * nc + core.id if chunk else i
      j = index.min(count - 1) if chunk else index
      local = copy(g[j], d=2)
      if chunk:
        peer = l1(local.shape, BF16 if bf16_exch else F32, d=2)
        send = local
        if bf16_exch:
          send = l1(local.shape, BF16, d=2)
          for s in loop(sub): pack(D(local[s]), send[s])
        copy(send, peer, LINK)
      for s in loop(sub):
        w, mu, var = (D(copy(t[j, s], d=2)) for t in (p, m, v))
        dg = D(local[s])
        if chunk:
          remote = D(A(peer[s]), dtype=F32) if bf16_exch else D(peer[s])
          dg = D((dg + remote) * .5)
        mu = D(mu * b1 + dg * (1. - b1))
        var = D(var * b2 + dg * dg * (1. - b2))
        if wd: w = D(w * (1. - lr * wd))
        w = D(w - mu * step * recip(sqrt(var * correction) + eps))
        valid = index < count if chunk and count % nc else None
        for val, dst in ((w, p), (mu, m), (var, v)): copy(pack(val), dst[j, s], where=valid)
        if bf16: copy(pack(w, dtype=BF16), pb[j, s], where=valid)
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
  return Tensor.abstract(shape, F32) if offline else Tensor.empty(shape, dtype=F32, device=device or 0)
def zeros_f32(*shape:int, device:str|None=None, offline:bool=False) -> Tensor:
  if offline: return Tensor.abstract(shape, F32)
  n = math.prod(shape)
  t = Tensor.empty(n, dtype=F32, device=device or 0)
  zero_tiles(t)
  return t

class MatrixParam:
  """A 2D tilized parameter [nb, kt, 4_n, 16_k, 16_n] with FP32 master, BF16 compute copy, and optional own dw."""
  def __init__(self, k:int, n:int, init:np.ndarray|None, shared_dw:Tensor|None=None,
               device:str|None=None, copy_from:MatrixParam|None=None, offline:bool=False):
    self.k, self.n, self.kt, self.nt, self.kb, self.nb = k, n, k // 16, n // 16, k // 64, n // 64
    self.n_tiles = self.kt * self.nt
    wshape = (self.nb, self.kt, 4, 16, 16)
    if offline:
      self.w_f32, self.w_bf16 = Tensor.abstract(wshape, F32), Tensor.abstract(wshape, BF16)
    elif copy_from is not None:
      assert device is not None
      self.w_f32 = copy_from.w_f32.to(device)
      self.w_bf16 = copy_from.w_bf16.to(device)
    else:
      assert init is not None
      self.w_f32 = tt_f32(tile_weight(init.astype(np.float32, copy=False)), device=device or 0)
      self.w_bf16 = cast_bf16(self.w_f32)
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
      self.w = Tensor.abstract((d,), F32)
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
  x_norm2: Tensor
  rstd2: Tensor
  gate: Tensor
  up: Tensor
  act: Tensor|None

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
               chunk_tiles:int=32, fused_opt:bool=True, phases:int=3, seed:int=0,
               device:str|None=None, ddp:bool=False, ddp_bf16:bool=False, copy_from:Llama3Trainer|None=None,
               offline:bool=False):
    assert seq_len % 16 == 0, f"seq_len must be a multiple of 16, got {seq_len}"
    self.cfg, self.bs, self.seq_len, self.device, self.offline = cfg, bs, seq_len, device or "TT", offline
    self.lr, self.b1, self.b2, self.eps, self.wd = lr, b1, b2, eps, wd
    self.fused_opt, self.phases, self.ddp, self.ddp_bf16 = fused_opt, phases, ddp, ddp_bf16
    self.st, self.mt = seq_len // 16, (bs * seq_len) // 16
    self.attention = dict(bs=bs, st=self.st, hq=cfg.num_attention_heads, hkv=cfg.num_key_value_heads, hdt=cfg.hdt)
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
      self.opt_state = Tensor.abstract((16,), F32)
      self.cos_tab = Tensor.abstract((self.st, cfg.hdt // 2, 16, 16), F32)
      self.sin_tab = Tensor.abstract((self.st, cfg.hdt // 2, 16, 16), F32)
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

  def _gemm(self, a, b, c, mt, kt, nt, *, add_out=False, tilized_out=False, residual=None):
    mb, nb = mt // 4, nt // 4
    plan = pick_gemm_plan(mb, nb, kt, c.dtype is BF16) if mt % 4 == 0 and nt % 4 == 0 else None
    args = (a, b, c) if residual is None else (a, b, c, residual)
    if plan is not None:
      rm, rn, slab = plan
      self.graph(gemm_4x4, *args, mb=mb, nb=nb, kt=kt, rm=rm, rn=rn, slab=slab,
                 add_out=add_out, tilized_out=tilized_out, phases=self.phases)
    else:
      assert not tilized_out
      self.graph(gemm_small, *args, mt=mt, kt=kt, nb=nb, add_out=add_out)

  def _prep_4m(self, x:Tensor, mt:int, kt:int) -> Tensor:
    return self.graph(repack_4m, x, mb=mt // 4, kt=kt) if mt % 4 == 0 else x

  def linear(self, x_4m:Tensor, w:MatrixParam, residual:Tensor|None=None) -> Tensor:
    y = self.graph.empty_like(x_4m, shape=(self.mt, w.nt, 16, 16), dtype=BF16 if residual is None else F32)
    self._gemm(x_4m, w.w_bf16, y, self.mt, w.kt, w.nt, residual=residual)
    return y

  def _mm_linear_bwd_x(self, dy_4m:Tensor, w:MatrixParam, dx:Tensor, mt:int, *, add_out:bool=False):
    wt = self.graph(repack_wt, w.w_bf16, kb=w.kb, nb=w.nb)
    self._gemm(dy_4m, wt, dx, mt, w.nt, w.kt, add_out=add_out)

  def _mm_linear_bwd_w(self, x_t4:Tensor, dy:Tensor, dw:Tensor, mt:int, kt:int, nt:int, *, add_out:bool=False):
    self._gemm(x_t4, dy, dw, kt, mt, nt, add_out=add_out, tilized_out=True)

  def _update(self, p):
    matrix = isinstance(p, MatrixParam)
    args = (p.w_f32, p.dw, p.m, p.v, self.opt_state, p.w_bf16) if matrix else (p.w, p.dw, p.m, p.v, self.opt_state)
    plan = pick_ddp_plan(p.n_tiles, max_chunk=(128 if self.ddp_bf16 else 64) if matrix else 16, min_blk=4 if matrix else 1)
    self.graph(optimizer(*plan) if self.ddp else optimizer(), *args, n_tiles=p.n_tiles, b1=self.b1, b2=self.b2,
               eps=self.eps, wd=self.wd if matrix else 0., bf16_exch=matrix and self.ddp_bf16)

  def rope(self, x:Tensor, heads:int, inverse:bool=False):
    return self.graph(rope_apply, x, self.cos_tab, self.sin_tab, bs=self.bs, st=self.st, n_heads=heads, hdt=self.cfg.hdt, inverse=inverse)

  def forward(self, tokens:Tensor):
    cfg, mt = self.cfg, self.mt
    norm = dict(mt=mt, dt=cfg.dt, eps=cfg.rms_norm_eps)
    h = self.graph(embed_fwd, self.embed.w_f32, tokens, mt=mt, db=cfg.db)
    saved = []
    for layer in self.layers:
      x, r1 = self.graph(rmsnorm_fwd, h, layer.norm1.w, **norm)
      x_4m = self._prep_4m(x, mt, cfg.dt)
      q = self.rope(self.linear(x_4m, layer.wq), cfg.num_attention_heads)
      k = self.rope(self.linear(x_4m, layer.wk), cfg.num_key_value_heads)
      v = self.linear(x_4m, layer.wv)
      attn, lse = self.graph(attn_fwd, q, k, v, **self.attention)
      mid = self.linear(self._prep_4m(attn, mt, cfg.dt), layer.wo, h)
      y, r2 = self.graph(rmsnorm_fwd, mid, layer.norm2.w, **norm)
      y_4m = self._prep_4m(y, mt, cfg.dt)
      gate, up = self.linear(y_4m, layer.w_gate), self.linear(y_4m, layer.w_up)
      act = self.graph(swiglu_fwd, gate, up)
      saved.append(SavedLayer(h, x, r1, q, k, v, attn, lse, mid, y, r2, gate, up, None if self.fused_opt else act))
      h = self.linear(self._prep_4m(act, mt, cfg.ft), layer.w_down, mid)
    return h, saved

  def loss_and_grad(self, h:Tensor, targets:Tensor):
    """Chunk the tied LM head so only one chunk of logits is live."""
    cfg, mt, dt, vt, ct = self.cfg, self.mt, self.cfg.dt, self.cfg.vt, self.ct
    wt = self.graph(repack_wt, self.embed.w_bf16, kb=cfg.vb, nb=cfg.db)
    chunks = mt // ct
    grad = self.graph.empty_like(h, dtype=F32)
    parts = self.graph.empty_like(grad, shape=(chunks, ct, 16))
    config = dict(ct=ct, vt=vt, v_splits=self.v_splits)
    for i in range(chunks):
      x = chunk(h, chunks, i, ct, dt, 16, 16)
      t = chunk(targets, chunks, i, ct, 16, 16)
      dx = chunk(grad, chunks, i, ct, dt, 16, 16)
      logits = self.graph.empty_like(grad, shape=(ct, vt, 16, 16))
      self._gemm(self._prep_4m(x, ct, dt), wt, logits, ct, dt, vt)
      stats = self.graph(ce_stats_part, logits, t, **config)
      lse = self.graph(ce_stats_merge, *stats, chunk(parts, chunks, i, ct, 16), ct=ct, v_splits=self.v_splits)
      dy = self.graph(ce_dlogits, logits, t, lse, total_tokens=mt*16, **config)
      self._gemm(self._prep_4m(dy, ct, vt), self.embed.w_bf16, dx, ct, vt, dt)
      self._mm_linear_bwd_w(self.graph(repack_t4, dy, mt=ct, kb=cfg.vb), x, self.embed.dw, ct, vt, dt, add_out=i>0)
    return self.graph(sum_loss, parts, mt=mt), grad

  def backward_and_opt(self, tokens:Tensor, saved:list[SavedLayer], h:Tensor, rstd:Tensor, dh_norm:Tensor):
    cfg, mt, dt, ft, kvt = self.cfg, self.mt, self.cfg.dt, self.cfg.ft, self.cfg.kvt
    dh = self.graph.empty_like(h)
    if self.fused_opt: self.graph(adam_schedule, self.opt_state, b1=self.b1, b2=self.b2)

    # 1. Final RMSNorm backward
    self.graph(rmsnorm_bwd_dx, dh_norm, h, rstd, self.final_norm.w, dh, mt=mt, dt=dt, add_out=False)
    self.graph(rmsnorm_bwd_dg, dh_norm, h, rstd, self.final_norm.dw, mt=mt, dt=dt)
    if self.fused_opt: self._update(self.final_norm)

    # 2. Transformer layers in reverse
    for l in reversed(self.layers):
      a = saved.pop()
      # --- MLP backward ---
      dh_bf16 = self.graph(cast_bf16, dh)
      dact = self.graph.empty_like(a.gate, dtype=F32)
      self._mm_linear_bwd_x(self._prep_4m(dh_bf16, mt, dt), l.w_down, dact, mt)
      act_buf = a.act if a.act is not None else self.graph(swiglu_fwd, a.gate, a.up)
      act_t4 = self.graph(repack_t4, act_buf, mt=mt, kb=cfg.fb)
      self._mm_linear_bwd_w(act_t4, dh_bf16, l.w_down.dw, mt, ft, dt)
      if self.fused_opt: self._update(l.w_down)

      dgate, dup = self.graph(swiglu_bwd, dact, a.gate, a.up)
      self._mm_linear_bwd_x(self._prep_4m(dgate, mt, ft), l.w_gate, dh_norm, mt, add_out=False)
      self._mm_linear_bwd_x(self._prep_4m(dup, mt, ft), l.w_up, dh_norm, mt, add_out=True)

      xn2_t4 = self.graph(repack_t4, a.x_norm2, mt=mt, kb=cfg.db)
      self._mm_linear_bwd_w(xn2_t4, dgate, l.w_gate.dw, mt, dt, ft)
      if self.fused_opt: self._update(l.w_gate)
      self._mm_linear_bwd_w(xn2_t4, dup, l.w_up.dw, mt, dt, ft)
      if self.fused_opt: self._update(l.w_up)

      self.graph(rmsnorm_bwd_dx, dh_norm, a.mid, a.rstd2, l.norm2.w, dh, mt=mt, dt=dt, add_out=True)
      self.graph(rmsnorm_bwd_dg, dh_norm, a.mid, a.rstd2, l.norm2.dw, mt=mt, dt=dt)
      if self.fused_opt: self._update(l.norm2)

      # --- Attention backward ---
      dh_bf16 = self.graph(cast_bf16, dh)
      do = self.graph.empty_like(a.attn)
      self._mm_linear_bwd_x(self._prep_4m(dh_bf16, mt, dt), l.wo, do, mt)
      ao_t4 = self.graph(repack_t4, a.attn, mt=mt, kb=cfg.db)
      self._mm_linear_bwd_w(ao_t4, dh_bf16, l.wo.dw, mt, dt, dt)
      if self.fused_opt: self._update(l.wo)

      d, dq = self.graph(attn_bwd_dq, a.q, a.k, a.v, a.attn, do, a.lse, **self.attention)
      dk, dv = self.graph(attn_bwd_dkv, a.q, a.k, a.v, do, a.lse, d, **self.attention)
      dq_bf16 = self.rope(dq, cfg.num_attention_heads, inverse=True)
      dk_bf16 = self.rope(dk, cfg.num_key_value_heads, inverse=True)
      dv_bf16 = self.graph(cast_bf16, dv)

      self._mm_linear_bwd_x(self._prep_4m(dq_bf16, mt, dt), l.wq, dh_norm, mt, add_out=False)
      self._mm_linear_bwd_x(self._prep_4m(dk_bf16, mt, kvt), l.wk, dh_norm, mt, add_out=True)
      self._mm_linear_bwd_x(self._prep_4m(dv_bf16, mt, kvt), l.wv, dh_norm, mt, add_out=True)

      xn1_t4 = self.graph(repack_t4, a.x_norm1, mt=mt, kb=cfg.db)
      self._mm_linear_bwd_w(xn1_t4, dq_bf16, l.wq.dw, mt, dt, dt)
      if self.fused_opt: self._update(l.wq)
      self._mm_linear_bwd_w(xn1_t4, dk_bf16, l.wk.dw, mt, dt, kvt)
      if self.fused_opt: self._update(l.wk)
      self._mm_linear_bwd_w(xn1_t4, dv_bf16, l.wv.dw, mt, dt, kvt)
      if self.fused_opt: self._update(l.wv)

      self.graph(rmsnorm_bwd_dx, dh_norm, a.x, a.rstd1, l.norm1.w, dh, mt=mt, dt=dt, add_out=True)
      self.graph(rmsnorm_bwd_dg, dh_norm, a.x, a.rstd1, l.norm1.dw, mt=mt, dt=dt)
      if self.fused_opt: self._update(l.norm1)

    # 3. Tied embedding backward + optimizer step
    self.graph(embed_bwd, dh, tokens, self.embed.dw, mt=mt, db=cfg.db)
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
    x, rstd = self.graph(rmsnorm_fwd, h, self.final_norm.w, mt=self.mt, dt=self.cfg.dt, eps=self.cfg.rms_norm_eps)
    loss, grad = self.loss_and_grad(x, targets)
    self.backward_and_opt(tokens, saved, h, rstd, grad)
    return loss

  def trace_offline(self) -> CommandGraph:
    self.graph = CommandGraph(temporary=True)
    self.step(Tensor.abstract((self.mt, 16), I32), Tensor.abstract((self.mt, 16, 16), I32))
    return self.graph

  def make_batch(self, token_ids:np.ndarray, target_ids:np.ndarray) -> tuple[Tensor, Tensor]:
    tok = token_ids.reshape(self.mt, 16).astype(np.int32)
    tgt = np.broadcast_to(target_ids.reshape(self.mt, 16, 1).astype(np.int32), (self.mt, 16, 16)).copy()
    return tt_i32(tok, device=self.device), tt_i32(tgt, device=self.device)

  def train_step(self, tokens:Tensor, targets:Tensor, use_jit:bool=True) -> float:
    out, = run_step(self, [(self, tokens, targets)], use_jit)
    return float(out.numpy()[0])

class Llama3DDP:
  """2-card Data-Parallel Llama 3 trainer over TT-link (TT and TT:1) with fused exchange()+Adam."""
  def __init__(self, cfg:LlamaConfig=LLAMA3_1B, bs_per_card:int=16, seq_len:int=512, lr:float=3e-4,
               b1:float=0.9, b2:float=0.95, eps:float=1e-8, wd:float=0.0, chunk_tiles:int=32,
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
  ap.add_argument("--offline", action="store_true", help="compile all single-card and DDP kernels offline without hardware")
  ap.add_argument("--check", action="store_true", help="verify forward, backward gradients, 2D GEMM, fused opt, and Adam vs PyTorch FP64")
  ap.add_argument("--check-ddp", action="store_true", help="verify 2-card DDP matches 1-card (2x batch) and stays bit-synced (requires linked cards)")
  ap.add_argument("--ddp", action="store_true", help="run 2-card DDP Llama 3.2 1B training over TT-link")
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
