from tinybh import Buffer, dtypes
import tinybh as bh
import numpy as np

"""
No Blackhole card? Set `NULL=1` (e.g. `NULL=1 DEBUG=2 python3 ramp/2-first-kernel.py` or
`NULL=1 VIZ=1 python3 ramp/2-first-kernel.py`) to run the full compiler, safety checks,
precision audit, cycle simulator, and VIZ offline.
"""
a = Buffer.from_numpy(np.random.randn(8, 16).astype(np.float32), dtypes.bf16, tilize=True)
b = Buffer.from_numpy(np.random.randn(8, 16).astype(np.float32), dtypes.bf16, tilize=True)


@bh.kernel(cores=1)
def dsl_add(g: bh.Graph, a: bh.DRAM, b: bh.DRAM):
  # `g` is the kernel graph builder — it traces Python into our 12-op worker IR.
  # Memory movement is explicit, math is lazy:
  #   DRAM  --(a.read())-->  L1  --(.elwadd())-->  Math (Dst, FP32)  --(.dram(bf16))-->  DRAM
  # `.dram(dtypes.bf16)` packs Dst -> L1, allocates the output DRAM buffer, and writes it out.
  a_l1, b_l1 = a.read(), b.read()
  return a_l1.elwadd(b_l1).dram(dtypes.bf16)


out = dsl_add(a, b)
if not bh.NULL:
  assert np.allclose(out.numpy(), a.numpy() + b.numpy(), rtol=1e-2, atol=1e-2)

"""
Now let's scale up to a real kernel across the whole chip.
Omit `cores=` on `@bh.kernel` to automatically run on every worker core of the active card
(140 on P150, 120 on P100, etc.) without hardcoding a core count.
"""


@bh.kernel
def fused_add(g: bh.Graph, a: bh.DRAM, b: bh.DRAM):
  out = g.dram(a)
  for i in g.shard(a.shape[0]):
    out[i].write(a[i].read().elwadd(b[i].read()).silu())
  return out


big_a = Buffer.from_numpy(np.random.randn(16384, 16, 16).astype(np.float32), dtypes.bf16, tilize=True)
big_b = Buffer.from_numpy(np.random.randn(16384, 16, 16).astype(np.float32), dtypes.bf16, tilize=True)
big_out = fused_add(big_a, big_b)
if not bh.NULL:
  x_ref = big_a.numpy() + big_b.numpy()
  ref = x_ref / (1.0 + np.exp(-x_ref))
  assert np.allclose(big_out.numpy(), ref, rtol=2e-2, atol=2e-2)

"""
Try inspecting this script with the built-in compiler & profiling tools:

  DEBUG=1 python3 ramp/2-first-kernel.py   # 1 line per launch: name_cores, runtime, precision
  DEBUG=2 python3 ramp/2-first-kernel.py   # lowered IR: 5 RISC owners, L1 ring depths, syncs, loop notes
  DEBUG=3 python3 ramp/2-first-kernel.py   # compact colorized 5-RISC RV32 + Tensix disassembly
  VIZ=1   python3 ramp/2-first-kernel.py   # opens http://0.0.0.0:8000 with stages, emit asm, and live X280 OOB profile
  NULL=1  DEBUG=2 python3 ...              # run compiler inspection offline with no hardware

You can also toggle flags from Python without touching env vars:
  bh.DEBUG.value = 2   # or `bh.VIZ.value = 1`, or `with bh.Context(DEBUG=2): ...`

Next: ramp/3-dsl-and-quirks.py covers FPU vs SFPU precision quirks, carry loops (matmul / softmax),
resident L1 buffers, broadcasts, reductions, NoC collectives, and `@bh.jit` multi-kernel queues.
"""
