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
- `lean/` — Lean 4 precision & kernel verification (`lake -d lean build`)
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

## License & Credits

MIT License — Copyright (c) 2026 boop. See [LICENSE](LICENSE) and [NOTICE](NOTICE) (credits [tinygrad](https://github.com/tinygrad/tinygrad), MIT License).
