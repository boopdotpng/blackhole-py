# tinybh

Bare-metal Python runtime, single-queue HCQ2 command processor, and 5-core kernel compiler for Tenstorrent Blackhole.
No `tt-metal`, no `ttnn`, no `tt-umd`, no `tt-llk`. ~1.0 µs back-to-back launches over 138 workers.

```sh
pip install -e .
```

### Write a kernel, profile it, capture a graph

```python
import numpy as np
import tinybh as bh
from tinybh import dtypes

@bh.kernel                                # traced + compiled on the first call per (Buffer dtypes/shapes, keyword constants)
def rmsnorm(k, x, gamma, out, *, eps: float = 1e-6, chunk: int = 8):   # positional: runtime (Buffer -> tensor, int -> u32)
  rows, cols = x.tiles                    # tile grid; tensors are T(8): 8x16 tiles, indices are tile coordinates
  gamma = k.copy(gamma, group=k.all)      # one core reads gamma and multicasts it into every core's L1
  inv_n = 1.0 / x.shape[-1]               # real column count; pad columns are zero
  for i in range(k.core_id, rows, k.num_cores):   # this core's row bands (8 rows each)
    xi = k.copy(x[i, :])                  # band i into this core's L1, read once, used by both passes
    ss = k.zeros()                        # per-row sum of squares (one 8x16 tile in Dst)
    for j in range(0, cols, chunk):
      v = xi[0, j:j + chunk]
      ss += k.row_sum(v * v)
    scale = k.rsqrt(ss * inv_n + eps)
    for j in range(0, cols, chunk):
      out[i, j:j + chunk] = xi[0, j:j + chunk] * scale * gamma[0, j:j + chunk]

T, D = 5, 2304
x = bh.array(np.random.randn(T, D), dtypes.bf16)              # numpy -> tiled bf16 tensor on device 0 (device= for others)
g = bh.array(np.ones((8, D)), dtypes.fp32)                    # gamma, one copy per tile row
y = bh.zeros((T, D), dtypes.fp32)

rmsnorm(x, g, y).wait()                   # eager: one launch
rmsnorm(x, g, y, profile=True)            # eager, runs alone: time, DRAM GB/s and FLOPS vs peak, stalls
rmsnorm(x, g, y, profile="full")          # ... plus every Tensix event counter per core

@bh.graph                                 # graph: every kernel call in the function, replayed as one submission
def step(x, g, y):
  rmsnorm(x, g, y)

step(x, g, y).wait()                      # 1st call captures; later calls replay with these Buffers patched in
```

More kernels (elementwise add, matmul, a projection with the weights streamed per grid column) are in
`examples/ops.py`; run it to check them on card 0.

Declare a fixed worker grid with `@bh.kernel(grid=(columns, rows))`. A call can select its grid with `grid=`, and
a bare `@bh.kernel` defaults to every worker on the target device. Every core runs the whole kernel and picks its
share from `k.core_id` (0 .. `k.num_cores` - 1, a compile-time int), GPU style:
`for t in range(k.core_id, total, k.num_cores)` gives the second of three cores tiles 1, 4, 7, …

Indexing a tensor (`x[i, j:j + w]`) loads tiles into Dst; arithmetic, `k.row_sum` / `k.row_max`, `k.exp`,
`k.rsqrt`, ... compute on them; `out[i, j] = v` stores. `acc += x[i, k:k + n] @ w[k:k + n, j]` accumulates a
matrix-unit product. Where tiles live is explicit: `k.copy(t)` / `k.copy(t[i, :])` keeps a copy in this core's L1,
`k.copy(t, group=k.all)` reads it once and multicasts it to a group of cores (`k.all`, `k.column`, `k.row`), and
`k.stream(t, group=k.column)` streams it through a ring in every member's L1. The compiler splits the kernel across
the five cores of each worker and inserts every DMA, handoff and wait.

Control flow in a kernel body is plain Python. `if` / `elif` / `else`, `and` / `or` / `not`, comparisons and
`if c: continue` on device values (`k.core_id`, int args, ...) compile to device branches; on Python
values they run at trace time. `for i in range(a, b)` is always a device loop (the body is traced once and `i` is a
device value); `for i in bh.unroll(a, b)` unrolls at trace time. Helpers called from a kernel get the same treatment
with `@bh.func`.

### Overlap copies with kernels

The DMA core runs its own HCQ2 queue (COPY / WAIT / SIGNAL packets, own timeline), independent of the CP.
`dev.copy` / `dev.copies` return an `Event` immediately; `after=` orders a copy behind kernels (or copies) on
the device, and `dev.wait_for(ev)` makes later kernels wait for a copy. Copies to and from `bh.Pinned(n)` memory
are pure DMA: ~55 GB/s each way and ~63 GB/s DRAM to DRAM on a p150a (gen5 x16).

```python
dev = bh.Device(0)                                 # the same open card the buffers above use
pm = bh.Pinned(y.nbytes)                           # pinned into a card on its first copy there
step(x, g, y)                                      # kernels queued on the CP
ev = dev.copy(pm, y, after=dev.last_event())       # copy-out runs once they finish, host returns at once
other_step()                                       # ...meanwhile more kernels run
ev.wait()
```

### Inkling inference server (`engine/`)

The Inkling kernels are being rewritten in the tiled kernel style (`examples/ops.py`); the server in `engine/` does not
run until they land (the previous kernels are in git history, before this commit).

### Requirements & commands

- Linux (`/dev/tenstorrent` with IOMMU) or macOS (`macos/ttgpu-dext`), Python 3.11+, `numpy`, RISC-V `clang`/`lld`/`llvm-objcopy`
- `DEBUG=1..4` prints every kernel as it compiles: 1 a summary line, 2 + the traced IR, 3 + each core's IR after the split
  (with the syncs the compiler inserts), 4 + each core's RISC-V / Tensix disassembly. `print(kernel)` shows the IR, `kernel.asm()` (or `kernel.asm("trisc1")`) the machine code. Colors only
  on a terminal; `NO_COLOR=1` turns them off
- `./smi.py` / `./smi.py -r` — telemetry and card reset (bare `python3`, no install or numpy needed)
- Hardware reference (ISA + measured timing): [boop-docs](https://boopdotpng.github.io/tenstorrent-docs/), ISA page at `isa/index.html`
