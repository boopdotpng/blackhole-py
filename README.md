# tinybh

Standalone Tenstorrent Blackhole kernel compiler, tracing DSL (`@tinybh.kernel`), RISC-V firmware, HCQ2 runtime + `TinyJit`, VIZ/PMC profiler, and Lean 4 precision verifier.

## Layout

- `tinybh/` — Python package (`pip install -e .`, zero collision with `tinygrad`)
  - `tinybh/dsl.py` — `@tinybh.kernel`: kernels as plain Python, traced to one UOp a statement, in the order written
  - `tinybh/ir/` — UOp IR, `UPat` pattern matcher, symbolic simplifier, text UIR
  - `tinybh/hw/` — Blackhole Tensix ISA, config registers, firmware ABI/loader, disassembler, PMC
  - `tinybh/compiler/` — 2-layer Blackhole compiler (`lower`, `tensix`, `lregs`, `dstrows`, `math`), `rv32`, `linearizer`, `regalloc`
  - `tinybh/runtime/` — Blackhole KMD/PCIe device (`tt.py`), HCQ2 command queues, `realize`, multi-device, host submitter (`cpu.py`, `sys/`)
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
DEV=CPU python3 -m unittest discover -s tests -v
python3 -m unittest discover -s tests -v        # on the card
lake -d lean build
python3 examples/inkling.py --golden
python3 examples/inkling.py --prompt "The capital of France is"
```

The card is used if there is one, `DEV=:1+TT` is the second and `DEV=CPU` none. Its workers and DRAM banks are read from the card: `tinybh.grid()`.
Kernels run on all workers unless you say otherwise.

```python
import numpy as np
from tinybh import Tensor, cores, dst, dtypes, kernel, l1, loop, mvmul, tiles, when

@kernel
def matvec(y, W, x, row, *, n, k):               # Tensors and numbers, then what the kernel is specialized for
  c, X = cores(n), l1(tiles(x, k, rows=1, dtype=dtypes.bf16))
  d = dst(4, rows=1)
  d[:] = 0                                       # a store: to Dst, L1 or DRAM, by what is on the left
  for i in loop(k): d += mvmul(l1(tiles(W, -1, n, k, 4, dtype=dtypes.bf16)[row, c, i], depth=4), X[i])
  with when(c.eq(0)): d += 1.0                   # arithmetic on tiles of Dst is the SFPU's
  tiles(y, n, 4, rows=1)[c] = l1(d)

matvec(y, W, x, 3, n=8, k=16)                    # y is updated in place, lazily
print(y.numpy())
```

`row` is passed to the card with each launch, so every row is the same program. Each value of `n` and `k` is another. A Tensor can be a slice,
`W[4:8]`. What the compiler refuses names the buffer and the line. The top of [dsl.py](tinybh/dsl.py) has all of the syntax,
[inkling.py](examples/inkling.py) a whole model in it, and `tinybh.compiler` the same ops without the tracing.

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

HCQ launches both lanes of a sharded call together. For separate calls, realize both outputs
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
