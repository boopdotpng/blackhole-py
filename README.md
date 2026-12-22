# tinybh

Standalone Tenstorrent Blackhole kernel compiler, tracing DSL (`@tinybh.kernel`), RISC-V firmware, Python command queues + `TinyJit`, VIZ/PMC profiler, and Lean 4 precision verifier.

## Layout

- `tinybh/` — Python package (`pip install -e .`, zero collision with `tinygrad`)
  - `tinybh/dsl.py` — `@tinybh.kernel`: kernels as plain Python, traced to one UOp a statement, in the order written
  - `tinybh/ir/` — UOp IR, `UPat` pattern matcher, symbolic simplifier, text UIR
  - `tinybh/hw/` — Blackhole Tensix ISA, config registers, firmware ABI/loader, disassembler, PMC
  - `tinybh/compiler/` — tile lowering (`tile`), placement (`place`), synchronization (`sync`), five RISC streams (`lower`), Tensix and RV32 code generation
  - `tinybh/runtime/` — Blackhole KMD/PCIe device (`tt.py`), compute and DMA queues, staged transfers, TT-link, and replay
  - `tinybh/jit.py`, `tinybh/tensor.py` — `TinyJit` & slim buffer-backed `Tensor`
  - `tinybh/io.py` — mmapped safetensors, BF16/BFP4/BFP8 packing (numpy only)
  - `tinybh/viz/` — kernel rewrites, timeline and counters, as a web page and CLI ([README](tinybh/viz/README.md))
- `fw/` — Resident Blackhole RISC-V firmware (`make` builds `fw/build/*.bin`)
- `lean/` — [Lean 4 workload and precision checks](lean/README.md) (`lake -d lean build`)
- `examples/` — `inkling.py` (full Inkling 2 Mini looped MoE transformer), `gemv.py`, `matmul.py` (92% of peak 2D multicast BF16), `bench_matmul.py`
- `tests/` — Unit, DSL, profile/VIZ, and on-card Blackhole tests

## Quick start

```bash
make                 # build RISC-V firmware -> fw/build/*.bin
python3 -m unittest discover -s tests -v  # card tests skip when no card is visible
lake -d lean build
python3 -m examples.train_mnist --check
python3 -m examples.train_llama3 --check
python3 -m examples.inkling --golden
python3 examples/inkling.py --prompt "The capital of France is"
```

Tensors default to `TT` (the first visible card). Use `device="TT:1"` for the second or `TT_DEVICES=1,0` to reorder the visible cards.
Creating a tensor or building its graph does not allocate card memory. Realizing a transfer or kernel opens the card.
`tinybh.grid()` queries the default card when present and otherwise uses the full Blackhole grid.
Set `TT_GRID=12,8` or use `Context(TT_GRID="12,8")` to compile offline for 12 columns and 8 DRAM banks.
Kernels run on all workers unless you say otherwise.

```python
import numpy as np
from tinybh import Tensor, dst, dtypes, empty_like, grid_jobs, kernel

@kernel(out=empty_like)
def square(x, y):
  for i in grid_jobs(x.shape[0]):
    a = dst(x[i], dtype=dtypes.float32)
    a *= a
    y[i] = a

x = Tensor(np.arange(1024, dtype=np.float32).reshape(4, 16, 16), dtype=dtypes.bfloat16)
print(square(x).numpy())
```

An output factory receives the input tensors and specialization keywords. It returns a tensor or tuple of tensors.
Use `l1_like` for per-worker results. The kernel gets these outputs after the inputs. Pass `out=existing` at the call site to reuse storage.
Omit the decorator's `out=` for in-place updates.
Tile axes, dtype and device travel with the tensor. `dst(DRAM)` and stores back to DRAM stage through L1 at depth two in loops.
Use explicit `l1(..., depth=...)` to control storage or prefetch earlier.
NumPy inputs converted to BF16 use round-to-nearest-even. A tiled FP32 tensor on TT can use `.cast(dtypes.bfloat16)`,
which uses the hardware packer and rounds halfway cases up in magnitude.

`grid_jobs(n, blk=k)` distributes *n* blocks and yields their starting offsets in elements.
Use `row_balanced=True` for row multicast so each worker in a row takes the same number of trips.
For fixed-size groups of workers, `all_reduce(x)` sums tiled L1 values in place, `bcast(x)` copies core zero's
value to the others, and `all_gather(x)` returns an L1 tensor with a leading source-core axis.

`@TinyJit` captures launches in Python order per model instance. Use `with launch_batch():` for one-shot execution
with the same memory planning. Keep weight and cache tensors on the model. Local temporaries can share DRAM and L1
after their last use. Outside a batch, `realize()` or reading a result runs the lazy graph.

See [MNIST](examples/train_mnist.py) for per-core convolution and collectives, [Llama](examples/train_llama3.py)
for strided multicast and two-card training, and [Inkling](examples/inkling.py) for fused decode kernels.
The DSL emits ordered `LINEAR` UOps. Raw graph kernels still use the DAG linearizer and `kernel_5risc` accepts explicit streams.

`DEBUG=2` prints every launch, `PMC=1` counts what the hardware did, `VIZ=1` shows how each kernel was compiled. See [VIZ](tinybh/viz/README.md).

## Two cards over TT-link

Set `TT_LINK` to a trained Ethernet channel wired straight across between the first two visible cards.
With the variable unset, KMD keeps its host staging path. With it set, opening both cards checks the
link and peer board IDs, then starts ERISC1 on each end. One channel is used at a time.

```bash
make
TT_LINK=11 python3 -m unittest tests.test_link -v
TT_LINK=11 python3 -m examples.bench_link
TT_LINK=11 python3 -m examples.bench_exchange
TT_LINK=11 python3 -m examples.train_llama3 --check-ddp
TT_LINK=11 python3 -m examples.train_llama3 --ddp --bs 16 --seq 512 --steps 5
```

Use ordinary tensor copies, including inside `TinyJit`. For example, given a realized tensor `x` on `TT`,
`x.to("TT:1").realize()` copies it to the second card and `x.shard(("TT", "TT:1"), axis=0).realize()`
splits it along its leading axis. See [the two-card sum test](tests/test_link.py) for a graph with
both copies and compute. `DEBUG=2` shows the paired `tt_send` and `tt_recv` calls.

The [benchmark](examples/bench_link.py) times each direction separately, including host submission
and destination synchronization. Two P150As on one 400 Gb/s channel reached 48.7 GB/s in each
direction with 128 MiB buffers. Small copies pay a larger fraction of their time in submission.

### Exchanging tiles inside a kernel

`other = l1(exchange(a))` sends this worker's L1 view to the same worker on the other card and
returns that worker's view. Both directions stream at once. ERISC1 splits the transfer into
16 KiB packets and reuses eight slots per direction. The only size limit on a worker's view is
what fits alongside its other buffers in Tensix L1. Loop over views for larger tensors.

For example, sum two partial results and keep the sum on both cards. Here `partials` is a realized
float32 tensor with shape `(2, 9*32*4*256)` on `TT`.

```python
from tinybh import Tensor, cores, dst, exchange, kernel, l1, loop, tiles

@kernel
def sum_pair(x, y):
  c = cores(32)
  for i in loop(9):
    a = l1(tiles(x, 9, 32, 4)[i,c], depth=2)
    other = l1(exchange(a), depth=2)
    d = dst(a, at=0)
    d[:] = d + dst(other, at=4)
    tiles(y, 9, 32, 4)[i,c] = l1(d)

devs = ("TT", "TT:1")
x = partials.shard(devs, axis=0).realize()
y = Tensor.empty(partials.shape[1], dtype=x.dtype, device=devs)
sum_pair(x, y)
y.realize()
```

The runtime launches both lanes of a sharded call together. For separate calls, realize both outputs
together with `a.realize(b)`. Use the same fixed worker count, bytes per worker and number of
exchanges on both cards. Each kernel uses one exchange size, contiguous 64-byte aligned L1
views in multiples of 64 bytes, and fixed loop counts. Every worker must participate.

[bench_exchange](examples/bench_exchange.py) loads each worker's source once, repeatedly exchanges
in place with `a[:] = exchange(a)` and stores the last result. Each round sends the previous
round's output. Timing includes those loads and stores, submission and both synchronizations.
On two P150As with 64 workers and 65 rounds, one 400 Gb/s channel
carried the following payload rates simultaneously in both directions.

| KiB per worker per round | GB/s each way | GB/s combined |
| ---: | ---: | ---: |
| 16 | 38.44 | 76.89 |
| 64 | 46.50 | 93.00 |
| 256 | 48.34 | 96.68 |
| 544 | 48.58 | 97.16 |
| 1024 | 48.69 | 97.38 |

Use `--kib`, `--workers`, `--rounds` and `--reps` to reproduce other sizes. The
[streaming tests](tests/test_link.py) also check distinct data on every round, including short
final packets and transitions between worker exchanges and ordinary peer copies.

## License & Credits

MIT License — Copyright (c) 2026 boop. See [LICENSE](LICENSE) and [NOTICE](NOTICE) (credits [tinygrad](https://github.com/tinygrad/tinygrad), MIT License).
