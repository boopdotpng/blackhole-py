# tinybh

Standalone Tenstorrent Blackhole kernel compiler, Python-AST DSL (`@tinybh.kernel`), RISC-V firmware, HCQ2 runtime + `TinyJit`, VIZ/PMC profiler, and Lean 4 precision verifier.

## Layout

- `tinybh/` — Python package (`pip install -e .`, zero collision with `tinygrad`)
  - `tinybh/dsl.py` — `@tinybh.kernel` Python-AST frontend (`for`/`if`/`+=` → Layer 1/2 UOps)
  - `tinybh/renderer/tt/` — 2-layer Blackhole compiler (`lower`, `tensix`, `lregs`, `dstrows`, `math`) + `rv32.py`
  - `tinybh/runtime/` — `ops_tt.py`, firmware loader, PMC counters, disassembler, VIZ hooks, host CPU/HCQ2
  - `tinybh/viz/` — VIZ web server & CLI profiler (`make viz`, `make viz-cli`)
- `fw/` — Resident Blackhole RISC-V firmware (`dma0`, `dma1`, `cp`, `worker`, `lib`)
- `lean/` — Lean 4 precision & kernel verification (`make lean`)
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
