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

def traced() -> dict:
  """The kernels traced at the shapes the card tests run (no card needed)."""
  from types import SimpleNamespace
  def B(dt): return SimpleNamespace(shape=(16, 64), dtype=dt, layout=T(8), host=False)
  return {"chain": chain.trace(B(dtypes.fp32), B(dtypes.bf16), B(dtypes.fp32)), "unary": unary.trace(B(dtypes.fp32), B(dtypes.fp32))}
