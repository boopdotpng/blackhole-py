"""Kernels in the tiled style, brought up one at a time. Tensors are T(8) (8x16 tiles) unless noted; indices are tile
coordinates. Run this file to check each kernel on card 0 against numpy."""
import numpy as np
import tinybh as bh
from tinybh import dtypes

@bh.kernel
def add(k, x, y, out):
  rows, cols = out.shape
  for _, t in k.work_items(rows * cols):
    i, j = t // cols, t % cols
    out[i, j] = x[i, j] + y[i, j]

@bh.kernel
def rmsnorm(k, x, gamma, out, *, eps: float = 1e-6, chunk: int = 8):
  """out = x / rms(x) * gamma over the columns of each row. gamma is [8, C] (one copy of the vector per tile row)."""
  rows, cols = x.shape
  assert cols % chunk == 0
  inv_n = 1.0 / (cols * 16)
  for _, i in k.work_items(rows):
    ss = k.vimm(0.0, 1)
    for j in k.range(0, cols, chunk):
      v = x[i, j:j + chunk]
      ss += k.row_sum(v * v)
    scale = k.rsqrt(ss * inv_n + eps)
    for j in k.range(0, cols, chunk):
      out[i, j:j + chunk] = x[i, j:j + chunk] * scale * gamma[0, j:j + chunk]

def _check(name, got, want, tol):
  err = np.abs(got - want).max() / max(1e-6, np.abs(want).max())
  print(f"{'PASS' if err <= tol else 'FAIL'}  {name}: max rel err {err:.2e}")
  return err <= tol

if __name__ == "__main__":
  rng = np.random.default_rng(0)
  ok = True
  a, b = rng.standard_normal((20, 300)).astype(np.float32), rng.standard_normal((20, 300)).astype(np.float32)
  x, y = bh.array(a, dtypes.bf16), bh.array(b, dtypes.fp32)
  o = bh.zeros((20, 300), dtypes.bf16)
  add(x, y, o).wait()
  ok &= _check("add bf16+fp32->bf16 [20,300]", o.numpy(), x.numpy() + b, 1e-2)

  T, D = 5, 2304
  xs, g = rng.standard_normal((T, D)).astype(np.float32), rng.standard_normal(D).astype(np.float32)
  xb, gb = bh.array(xs, dtypes.bf16), bh.array(np.broadcast_to(g, (8, D)), dtypes.fp32)
  ob = bh.zeros((T, D), dtypes.fp32)
  rmsnorm(xb, gb, ob).wait()
  xr = xb.numpy()
  want = xr / np.sqrt((xr * xr).mean(-1, keepdims=True) + 1e-6) * g
  ok &= _check(f"rmsnorm [{T},{D}]", ob.numpy(), want, 2e-3)
  raise SystemExit(0 if ok else 1)
