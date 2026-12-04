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
from tinybh import Axis, dtypes

@bh.kernel(grid=1)                        # traced + compiled on the first call per (Buffer dtypes, keyword constants)
def rmsnorm(k, x, g, y, *, width: int, eps: float = 1e-6):   # positional: runtime (Buffer -> address, int -> u32)
  lx, lg = k.read_tiles(x), k.read_tiles(g)
  dx, dg = k.load(lx), k.load(lg)
  inv_rms = k.rsqrt(k.sum(dx * dx, Axis.COL) * (1.0 / width) + eps)
  k.write_tile(y, 0, dx * inv_rms * dg)

x = bh.array(np.random.randn(32, 32), dtypes.bf16)   # numpy -> tilized bf16 tensor on device 0 (device= for others)
g = bh.array(np.ones((32, 32)), dtypes.bf16)
y = bh.zeros((32, 32))                                 # bf16 by default

rmsnorm(x, g, y, width=1024).wait()                 # eager: one launch
rmsnorm(x, g, y, width=1024, profile=True)          # eager, runs alone, prints its time and every hardware counter

@bh.graph                                 # graph: every kernel call in the function, replayed as one submission
def step(x, g, y):
  rmsnorm(x, g, y, width=1024)

step(x, g, y).wait()                      # 1st call captures; later calls replay with these Buffers patched in
```

Declare a fixed worker grid with `@bh.kernel(grid=(columns, rows))`. A call can select its grid with `grid=`, and
a bare `@bh.kernel` defaults to every worker on the target device. `for j, tile in k.work_items(total)` assigns
tiles round-robin to the launched workers. For example, with three workers the second worker processes tiles
1, 4, 7, … and its local iteration `j` counts from zero. `k.worker_count` is available at compile time.

`k.tiles(dtype, count, depth=...)` allocates L1 in 32×32 tiles. Load and store infer the format, and a load
reads a full tile by default. Use `k.l1(nbytes)` for byte-addressed scratch such as a token table.
Write DMA reads and writes in program order. The compiler batches independent transfers when it can prove
their destinations are disjoint, and inserts the completion wait before handing buffers to another core.
Scalar copy kernels can issue reads and writes on the same core. For a ready grid buffer,
`k.broadcast(buf, rect, nbytes, sender=(x, y), after=ready)` lets the compiler place the multicast and its
completion signal together. Each group supplies its own rectangle and sender. The payload must fit one NoC burst.

Control flow in a kernel body is plain Python. `if` / `elif` / `else`, `and` / `or` / `not`, comparisons and
`if c: continue` on device values (`k.sld(...)`, `k.core_id`, int args, ...) compile to device branches; on Python
values they run at trace time. `for i in range(a, b)` is a device loop when a bound is a device value and unrolls
otherwise; `for i in k.range(a, b)` is always a device loop. Helpers called from a kernel get the same treatment
with `@bh.func`.

```python
for row in range(end):                    # end = k.sld(meta, 28): device loop
  if not k.sld(meta, row * 64 + 4): continue
  pos = k.sld(meta, row * 64)
  for lag in k.range(1, 4):
    if pos >= lag and (not prompt or row < lag):
      ...
```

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

```sh
python -m engine --port 8000          # OpenAI-compatible: /v1/chat/completions, /v1/completions, /metrics
```

Continuous batching for Inkling 2 Mini on one card: up to 32 streams decode together (one 32-row step), interleaved
with chunked prefill (`--prefill-share`), 128k context per stream. Full-attention KV is one pool of 32-token blocks
shared by all streams (`--slots` trades sliding-window state per stream against pool size: 32 slots leave a ~164k
token pool, 16 slots ~294k). Sequence state moves between three tiers, always on the DMA queue while kernels run:

- **device**: a finished conversation stays resident; the next turn continues it with no copies;
- **host**: checkpoints after the system prompt + tools (shared by every conversation that starts with them) and
  after each prompt (clients drop the reasoning, so the next turn resumes there); evicted conversations and
  preempted running ones (when the pool is full) are offloaded to pinned RAM (`--host-cache-gb`);
- **disk**: write-behind from host, persisted across restarts (`--disk-cache`, `--disk-cache-gb`).

Requests that share a prefix with one still prefilling wait for its checkpoint and fork it on the device. Greedy
decoding only. Outputs can differ slightly with batch composition (split-KV attention reduces in a different order).
p150a, bfp4 experts: 38 tok/s single stream, 340 tok/s at 32 streams (3k context), ~1.1k tok/s prefill at 16k and
~900 tok/s averaged over a 100k prompt.

### Requirements & commands

- Linux (`/dev/tenstorrent` with IOMMU) or macOS (`macos/ttgpu-dext`), Python 3.11+, `numpy`, RISC-V `clang`/`lld`/`llvm-objcopy`
- `DEBUG=1..4` prints every kernel as it compiles: 1 a summary line, 2 + the traced IR, 3 + each core's IR after the split
  (with the syncs the compiler inserts), 4 + each core's RISC-V / Tensix disassembly. `print(kernel)` shows the IR, `kernel.asm()` (or `kernel.asm("trisc1")`) the machine code. Colors only
  on a terminal; `NO_COLOR=1` turns them off
- `./smi.py` / `./smi.py -r` — telemetry and card reset (bare `python3`, no install or numpy needed)
- Hardware reference (ISA + measured timing): [boop-docs](https://boopdotpng.github.io/tenstorrent-docs/), ISA page at `isa/index.html`
