# blackhole-py (`tinybh`)

Standalone Tenstorrent Blackhole kernel compiler, memory SSA kernel DSL (`@kernel`), 5-RISC firmware, Python command queues, and VIZ/PMC profiler. Zero `tinygrad` / `UOp` dependency, zero AST rewriting.

## Architecture

The [kernel spec](SPEC.md) has ten effects and two control forms. Tensor slices determine L1 staging. The kernel chooses SrcA/B contents, Dst regions and read formats. The compiler versions each write and schedules the five RISCs.

## Layout

- `tinybh/kernel/` — Zero-UOp Blackhole compiler (`sym.py`, `view.py`, `ir.py`, `verify.py`, `padding.py`, `place.py`, `sync.py`, `lregs.py`, `tensix.py`, `asm.py`, `emit.py`, `dsl.py`)
- `tinybh/hw/` — Blackhole Tensix ISA (`tensix.py`), config fields (`cfg.py`), program layout (`program.py`), disassembler (`disasm.py`), PMC (`pmc.py`), hang diagnostics (`debug.py`)
- `tinybh/` — `card.py` (KMD/PCIe + multi-card `Cluster`), `queue.py` (`CommandGraph`/`CompiledGraph`), `tensor.py` (typed tiled `Tensor`), `dtype.py`, `viz.py`
- `fw/` — Resident Blackhole RISC-V firmware (`CCACHE_DISABLE=1 make -C fw` -> `fw/build/*.bin`)
- `examples/` — `inkling.py` (full Inkling 2 Mini looped MoE transformer), `train_llama3.py` (Llama 3.2 1B forward/backward/Adam + 2-card DDP), `d4drc.py` (D4-equivariant DRC), `bench_link.py`, `bench_exchange.py`
- `lean/` — Lean 4 precision and kernel proofs

## Quick Start

Run `./smi.py` for live power, temperature, clock, PCIe and Ethernet status. Press `q` to quit. It uses Python's standard library and Linux tt-kmd, so you can monitor a running workload without installing NumPy or building firmware.

```bash
./smi.py -c 1                    # One snapshot of all cards
./smi.py -d 0 --csv -n 2 -c 10   # Ten samples of /dev/tenstorrent/0, two seconds apart
```

The `limit` field shows what constrained the AI clock. `avg power` means the firmware capped the clock based on average board input power, so a single wattage reading can be below the limit. `thermal` and `GDDR thermal` identify temperature limits. CSV includes the decoded `throttle` field (empty when uncapped) and raw `ppm_info` ([firmware tag 69](https://docs.tenstorrent.com/tt-system-firmware/doxygen/group__telemetry__tags.html)). Older firmware without this tag uses an estimate from the clock ceiling.

Device numbers are physical and ignore `TT_DEVICES`. The separate `./smi.py --reset` command resets **all cards** together and refuses to proceed if the driver reports a card in use, unless you pass `--force`.

```bash
# Build resident 5-RISC firmware
CCACHE_DISABLE=1 make -C fw

# Offline schedule and lowering checks
PYTHONPATH=. python3 -m unittest discover -s tests -p "test_*.py"
lake -d lean build

# Offline compile checks (no hardware required)
python3 -m examples.inkling --check
python3 -m examples.d4drc --offline
python3 -m examples.train_llama3 --offline

# Live Blackhole silicon verification
flock /tmp/tt-device.lock env PYTHONPATH=. python3 tests/check_dst.py
python3 -m examples.inkling --golden --tokens 31
python3 -m examples.d4drc --check
python3 -m examples.train_llama3 --check
```

### Two projections sharing SrcB

```python
from tinybh import A, B, D, BF16, ArgSpec, copy, empty, kernel, loop, mm, output, pack, silu

@kernel(cores=1)
def gate_up(x, w):
  shape = (4, 16, 16)
  g, u = empty(shape), empty(shape)
  for i in loop(x.shape[0]):
    b = B(copy(x[i]))
    g = mm(g, A(copy(w[0, i], d=4)), b)
    u = mm(u, A(copy(w[1, i], d=4)), b)
  y = output(shape, BF16)
  copy(pack(D(silu(g) * u), dtype=BF16), y)
  return y

gate_up.compile(ArgSpec((12, 1, 16, 16), BF16), ArgSpec((2, 12, 4, 16, 16), BF16))
```

The second `mm` is the last use of `b`, so the compiler releases SrcB there. Bind each updated accumulator to carry it into the next iteration. Use `loop` for hardware loops. Python `range` unrolls at trace time.

Worker code lives in static 2×32 KiB ping-pong slots (`0x6000..0x16000`); scratch starts at `0x16000` and persistent L1 grows down from `0x180000`. Rebuild the firmware with `CCACHE_DISABLE=1 make -C fw` when changing `fw/src/abi.hpp`. Run `python3 fw/bench.py --only launch` to check launch latency on hardware.

### Inspect a full training step offline

```sh
VIZ=1 python3 -m examples.train_llama3 --offline-1b --bs 16 --seq 512
python3 -m tinybh.viz
python3 -m tinybh.viz gemm_4x4 --asm NCRISC
```

The offline trace lists compiled binaries, static active workers, L1 usage, spills and warnings. Timings and counters require a run on silicon. Rebuild with `CCACHE_DISABLE=1 make -C fw` before running on a card. The loader checks the NoC library ABI because NCRISC now performs multicast reads as well as writes.

A kernel can use `x.tiled(mb, 4, kt)` to group existing faces without moving them. `Tensor.zeros` fills dense tiled float buffers on the device. `Tensor.cast` converts between dense tiled FP32 and BF16 buffers using the packer.

### Profiling & Multi-Card TT-Link

- `VIZ=1` records IR, L1/Dst placement, and hardware timings; `VIZ=2` adds Tensix PMC counters. Inspect with `python3 -m tinybh.viz [kernel] [--asm] [--workers] [--json]`.
- `TT_LINK=auto` enables multi-link striped 400G Ethernet between linked cards (`examples/bench_link.py`, `examples/bench_exchange.py`, `examples/train_llama3.py --check-ddp`).

## License & Credits

MIT License — Copyright (c) 2026 boop. See [LICENSE](LICENSE).
