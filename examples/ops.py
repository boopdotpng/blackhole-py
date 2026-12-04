"""Kernels in the tiled style, brought up one at a time. Tensors are T(8) (8x16 tiles) unless noted; indices are tile
coordinates. Every core runs the whole kernel; k.core_id (0..k.num_cores-1) picks its share. `for` over `range` is a
device loop. Run this file to check each kernel on card 0 against numpy."""
import numpy as np
import tinybh as bh
from tinybh import dtypes
from tinybh.layout import T

@bh.kernel
def add(k, x, y, out, *, w: int = 1):
  """Blocks of w tiles along a row, round-robin over the cores. w = one DRAM page (16 bf16 tiles) makes every
  transfer one request to one bank, and concurrent cores' streams interleave page by page."""
  rows, cols = out.shape
  assert cols % w == 0, f"{cols} column tiles in blocks of {w}"
  nb = cols // w
  for b in range(k.core_id, rows * nb, k.num_cores):
    i, j = b // nb, b % nb * w
    out[i, j:j + w] = x[i, j:j + w] + y[i, j:j + w]

@bh.kernel
def rmsnorm(k, x, gamma, out, *, eps: float = 1e-6, chunk: int = 8):
  """out = x / rms(x) * gamma over the columns of each row. gamma is [8, C] (one copy of the vector per tile row),
  made resident in every core's L1 at the start."""
  rows, cols = x.shape
  assert cols % chunk == 0
  gamma = k.resident(gamma)   # one read + multicast into every core's L1; the loop below reads it from there
  inv_n = 1.0 / x.size[-1]   # real column count; pad columns are zero and add nothing to the sum
  for i in range(k.core_id, rows, k.num_cores):   # this core's row bands (8 rows each)
    xi = k.stage(x, i)                             # band i into L1, read from DRAM once; used by both passes
    ss = k.vimm(0.0, 1)                            # per-row sum of squares (one 8x16 tile)
    for j in range(0, cols, chunk):
      v = xi[0, j:j + chunk]
      ss += k.row_sum(v * v)
    scale = k.rsqrt(ss * inv_n + eps)
    for j in range(0, cols, chunk):
      out[i, j:j + chunk] = xi[0, j:j + chunk] * scale * gamma[0, j:j + chunk]

@bh.kernel
def matmul(k, x, w, out, *, kb: int = 4):
  """out = x @ w: x [M, K] in T(8) tiles, w [K, N] in T(16) tiles (16 x 16), out [M, N] in T(8). Each core takes
  output tiles (8 rows x 16 columns) round-robin and accumulates kb K tiles per matrix-unit step."""
  rows, kt = x.shape
  cols = out.shape[1]
  assert kt % kb == 0, f"{kt} K tiles in steps of {kb}"
  for t in range(k.core_id, rows * cols, k.num_cores):
    i, j = t // cols, t % cols
    acc = k.vimm(0.0, 1)
    for kk in range(0, kt, kb):
      acc += x[i, kk:kk + kb] @ w[kk:kk + kb, j]
    out[i, j] = acc

@bh.kernel(grid=(13, 10))
def projection(k, x, w, out, *, kb: int = 4):
  """out = x @ w with w streamed: grid column c owns output column tiles c, c + 13, ...; its first core reads w once
  for the column and multicasts it, and member y computes row bands y, y + 10, ... . Every member makes the same w
  loads in the same order, so the band count must be a multiple of 10."""
  rows, kt = x.shape
  cols = out.shape[1]
  assert kt % kb == 0 and rows % 10 == 0
  ws = k.stream(w, k.column)
  for r in range(rows // 10):
    i = k.core_y + r * 10
    for j in range(k.core_x, cols, 13):
      acc = k.vimm(0.0, 1)
      for kk in range(0, kt, kb):
        acc += x[i, kk:kk + kb] @ ws[kk:kk + kb, j]
      out[i, j] = acc

def _check(name, got, want, tol):
  err = np.abs(got - want).max() / max(1e-6, np.abs(want).max())
  print(f"{'PASS' if err <= tol else 'FAIL'}  {name}: max rel err {err:.2e}")
  return err <= tol

def _rms(rng, T, D):
  xs, g = rng.standard_normal((T, D)).astype(np.float32), rng.standard_normal(D).astype(np.float32)
  xb, gb = bh.array(xs, dtypes.bf16), bh.array(np.broadcast_to(g, (8, D)), dtypes.fp32)
  ob = bh.zeros((T, D), dtypes.fp32)
  rmsnorm(xb, gb, ob, chunk=8 if (D + 15) // 16 % 8 == 0 else 1).wait()
  xr = xb.numpy()
  want = xr / np.sqrt((xr * xr).mean(-1, keepdims=True) + 1e-6) * g
  return _check(f"rmsnorm [{T},{D}]", ob.numpy(), want, 2e-3)

def _mm(rng, M, K, N, kb):
  a, b = rng.standard_normal((M, K)).astype(np.float32), rng.standard_normal((K, N)).astype(np.float32)
  x, w = bh.array(a, dtypes.bf16), bh.array(b, dtypes.bf16, layout=T(16))
  o = bh.zeros((M, N), dtypes.fp32)
  matmul(x, w, o, kb=kb).wait()
  return _check(f"matmul [{M},{K}] @ [{K},{N}] kb={kb}", o.numpy(), x.numpy() @ w.numpy(), 1e-3)

@bh.kernel
def plus_one(k, x, out):
  rows, cols = out.shape
  for t in range(k.core_id, rows * cols, k.num_cores):
    i, j = t // cols, t % cols
    out[i, j] = x[i, j] + 1.0

def _pad(rng):
  """x + 1 maps 0 to 1: the store must still leave the pad columns zero (checked in the raw tiled memory)."""
  a = rng.standard_normal((9, 40)).astype(np.float32)
  o = bh.array(np.full((9, 40), 7.0, np.float32), dtypes.fp32)
  plus_one(bh.array(a, dtypes.fp32), o).wait()
  raw = o.layout.untilize(o.raw(), o.stored)            # [16, 48]: everything including padding
  ok = _check("x + 1 [9,40] values", raw[:9, :40], a + 1, 1e-6)
  pad = raw[:, 40:]
  good = not pad[:9].any()
  print(f"{'PASS' if good else 'FAIL'}  x + 1 [9,40] pad columns zero" + ("" if good else f": {pad[:9, :4]}"))
  return ok and good

if __name__ == "__main__":
  rng = np.random.default_rng(0)
  ok = True
  a, b = rng.standard_normal((20, 300)).astype(np.float32), rng.standard_normal((20, 300)).astype(np.float32)
  x, y = bh.array(a, dtypes.bf16), bh.array(b, dtypes.fp32)
  o = bh.zeros((20, 300), dtypes.bf16)
  add(x, y, o).wait()
  ok &= _check("add bf16+fp32->bf16 [20,300]", o.numpy(), x.numpy() + b, 1e-2)

  for M, K, N, kb in ((24, 128, 48, 4), (8, 64, 16, 1), (20, 100, 40, 1), (64, 512, 256, 4)):
    ok &= _mm(rng, M, K, N, kb)
  for M, K, N, kb in ((80, 256, 416, 4), (160, 128, 208, 2)):
    a, b = rng.standard_normal((M, K)).astype(np.float32), rng.standard_normal((K, N)).astype(np.float32)
    x, w = bh.array(a, dtypes.bf16), bh.array(b, dtypes.bf16, layout=T(16))
    o = bh.zeros((M, N), dtypes.fp32)
    projection(x, w, o, kb=kb).wait()
    ok &= _check(f"projection (w streamed per column) [{M},{K}] @ [{K},{N}]", o.numpy(), x.numpy() @ w.numpy(), 1e-3)
  for T_, D in ((5, 2304), (3, 300)):
    ok &= _rms(rng, T_, D)
  ok &= _pad(rng)
  raise SystemExit(0 if ok else 1)
