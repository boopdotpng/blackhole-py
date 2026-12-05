"""Test kernels beyond examples/ops.py: chains of SFPU math with temporaries that die mid-chain (the Dst allocation's
last reads, the SFPU emitter's LReg cache)."""
import tinybh as bh
from tinybh import dtypes
from tinybh.layout import T

@bh.kernel
def chain(k, x, y, out):
  rows, cols = out.tiles
  for t in range(k.core_id, rows * cols, k.num_cores):
    i, j = t // cols, t % cols
    a, b = x[i, j], y[i, j]
    out[i, j] = ((a * a + b) * 2.0 - a) * b + (b - 3.0)
@bh.kernel
def unary(k, x, out):
  rows, cols = out.tiles
  for t in range(k.core_id, rows * cols, k.num_cores):
    i, j = t // cols, t % cols
    a = x[i, j]
    out[i, j] = k.sqrt(a * a + 1.0) * a + k.exp(-a) + k.maximum(k.rsqrt(a * a + 2.0), a)

@bh.kernel
def row_sums(k, x, out):
  """out[r, c] = the sum of row r of x, in every column c of out's one column tile: a Dst accumulator over the row's
  tiles, then one in-tile row sum."""
  rows, cols = x.tiles
  for i in range(k.core_id, rows, k.num_cores):
    s = k.zeros()
    for j in range(cols):
      s += k.row_sum(x[i, j])
    out[i, 0] = s

@bh.kernel
def row_maxes(k, x, out):
  """out[r, c] = the max of row r of x (whole column tiles: pad columns would count as zeros)."""
  rows, cols = x.tiles
  for i in range(k.core_id, rows, k.num_cores):
    m = k.full(float("-inf"))
    for j in range(cols):
      m = k.maximum(m, k.row_max(x[i, j]))
    out[i, 0] = m

def traced() -> dict:
  """The kernels traced at the shapes the card tests run (no card needed)."""
  from types import SimpleNamespace
  def B(dt): return SimpleNamespace(shape=(16, 64), dtype=dt, layout=T(8), host=False)
  def S(shape, dt): return SimpleNamespace(shape=shape, dtype=dt, layout=T(8), host=False)
  return {"chain": chain.trace(B(dtypes.fp32), B(dtypes.bf16), B(dtypes.fp32)), "unary": unary.trace(B(dtypes.fp32), B(dtypes.fp32)),
          "row_sums": row_sums.trace(S((20, 300), dtypes.bf16), S((20, 16), dtypes.fp32)),
          "row_maxes": row_maxes.trace(S((20, 256), dtypes.fp32), S((20, 16), dtypes.fp32))}
