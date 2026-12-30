"""The actual Tiny Llama training forward SwiGLU specialization."""
import tinybh as bh
from examples.train_llama3 import swiglu_fwd


def task():
  x = bh.Buffer((8, 4, 4, 16, 16), bh.dtypes.bf16)
  return bh.verify.obligation(bh.kernel(swiglu_fwd, cores=32), lambda gate, up: gate.silu()*up, x, x.replace())
