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
  - `tinybh/viz/` — profiler CLI & server (`python3 -m tinybh.viz.cli`)
- `fw/` — Resident Blackhole RISC-V firmware (`make` builds `fw/build/*.bin`)
- `lean/` — Lean 4 precision & kernel verification (`lake -d lean build`)
- `examples/` — `inkling.py` (full Inkling 2 Mini looped MoE transformer), `gemv.py`, `matmul.py` (92% of peak 2D multicast BF16), `bench_matmul.py`
- `tests/` — Unit, DSL, profile/VIZ, and on-card Blackhole tests

## Quick start

```bash
make                 # build RISC-V firmware -> fw/build/*.bin
DEV=CPU python3 -m unittest discover -s tests -v
DEV=TT  python3 -m unittest discover -s tests -v
lake -d lean build
DEV=TT  python3 examples/inkling.py --golden
DEV=TT  python3 examples/inkling.py --prompt "The capital of France is"
```

## License & Credits

MIT License — Copyright (c) 2026 boop. See [LICENSE](LICENSE) and [NOTICE](NOTICE) (credits [tinygrad](https://github.com/tinygrad/tinygrad), MIT License).
