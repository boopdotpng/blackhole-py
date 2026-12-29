# Quickstart

## 1. Buffers & Offline Descriptors

`bh.Buffer(shape, dtype)` creates an offline descriptor (no card required). The last two dimensions of a `TILED` shape are `(H, W)` in elements, partitioned into native Blackhole `{1, 2, 4, 8, 16} x 16` hardware faces.

```python exec="true" source="above" result="python"
import tinybh as bh
from tinybh import dtypes

dram_spec = bh.Buffer((256, 16, 16), dtypes.bf16)
l1_spec = bh.Buffer((4, 16, 16), dtypes.bf16, l1=True)
row_spec = bh.Buffer((32, 64), dtypes.bf16, layout=bh.ROW_MAJOR)

for b in (dram_spec, l1_spec, row_spec):
  print(b, "-> faces:", b.faces, "nbytes:", b.nbytes)
```

On hardware (or under `NULL=1`), upload host arrays with `Buffer.from_numpy(..., tilize=True)` or shard straight into worker L1 with `Buffer.shard_l1(...)`:

```python
import numpy as np
import tinybh as bh
from tinybh import dtypes

w = np.random.randn(140, 32, 32).astype(np.float32)
buf = bh.Buffer.from_numpy(w, dtypes.bf16, tilize=True)       # DRAM, tilized + padded
sh = bh.Buffer.shard_l1(w, 0, dtypes.bf16, tilize=True)       # axis 0 -> worker L1
arr = buf.numpy()                                             # un-tilized logical shape
```

## 2. Writing & Inspecting a Kernel

Define kernels with `@bh.kernel`. Effects (`read`, `out[i] = ...`, `pack`, collectives) execute in program order; math is lazy and auto-fused.

```python exec="true" source="above" result="python"
import tinybh as bh
from tinybh import dtypes

@bh.kernel
def matmul_silu(g, a, b, *, fidelity=3):
  out = g.dram((a.shape[0], 16, 16), dtypes.bf16)
  for i in g.shard(a.shape[0]):
    acc = bh.zeros((16, 16))
    for k, s in g.loop(a.shape[1], carry=dict(acc=acc)):
      s.next(acc=s.acc + a[i, k].read().matmul(b[k].read(), fidelity=fidelity))
    out[i] = s.acc.silu()
  return out

a_spec = bh.Buffer((140, 8, 16, 16), dtypes.bf16)
b_spec = bh.Buffer((8, 16, 16), dtypes.bf16)

print(matmul_silu.lower(a_spec, b_spec, to="place").summary())
print(matmul_silu.precision(a_spec, b_spec))
print(f"predicted cycles: {matmul_silu.cycles(a_spec, b_spec):.0f}")
```

## 3. Capturing Multi-Kernel Models with `@bh.jit` and `NULL=1`

Wrap a step function or `Model` method in `@bh.jit` and bind dynamic scalar parameters (such as KV-cache positions) with `bh.Variable`:

```python exec="true" source="above" result="python"
import tinybh as bh
from tinybh import dtypes

@bh.kernel
def add_slice(g, table, x):
  pos = g.param("pos", 0, table.shape[0])
  out = g.dram(x)
  row = table[pos].read()
  for i in g.shard(x.shape[0]):
    out[i] = x[i].read() + row
  return out

@bh.jit
def decode_step(table, x, pos):
  return add_slice(table, x, pos=pos)

pos = bh.Variable("pos", 0, 31)
with bh.Context(NULL=1):
  table = bh.Buffer.zeros((32, 16, 16), dtypes.bf16)
  x = bh.Buffer.zeros((140, 16, 16), dtypes.bf16)
  for step in range(3):
    y = decode_step(table, x, pos.bind(step))
  print("result:", y)
  print(decode_step.precision())
```

## 4. Formal Verification & Hardware Profiling

- **Lean 4 equivalence + safety**: `bh.verify.check(my_kernel, lambda x: x.silu(), x_spec)` proves mathematical equivalence and Stage-4 safety/deadlock-freedom offline.
- **Interactive VIZ**: run with `VIZ=1 python3 my_script.py` to inspect all 5 IR stages, precision audits, 5-RISC disassembly, and zero-impact X280 OOB hardware counter profiles in the browser.
