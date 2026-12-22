# tinybh

Standalone Tenstorrent Blackhole kernel compiler, Python-AST DSL (`@tinybh.kernel`), RISC-V firmware, HCQ2 runtime + `TinyJit`, VIZ/PMC profiler, and Lean 4 precision verifier.

## Layout

- `tinybh/` — Python package (`pip install -e .`, zero collision with `tinygrad`)
  - `tinybh/dsl.py` — `@tinybh.kernel` Python-AST frontend (`for`/`if`/`+=` → Layer 1/2 UOps)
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
import tinybh, numpy as np
from tinybh.io import load_safetensors, repack_bf16, to_device

w = load_safetensors("model.safetensors", "norm.weight")["norm.weight"]  # on the card, BF16 as it is
tinybh.launch(my_kernel, y, w, x)                                        # y is updated in place, lazily
print(y.numpy())
```

`DEBUG=2` prints every launch, `PMC=1` counts what the hardware did, `VIZ=1` shows how each kernel was compiled. See [VIZ](tinybh/viz/README.md).

## License & Credits

MIT License — Copyright (c) 2026 boop. See [LICENSE](LICENSE) and [NOTICE](NOTICE) (credits [tinygrad](https://github.com/tinygrad/tinygrad), MIT License).
