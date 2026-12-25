# blackhole-py (`tinybh`)

Standalone Blackhole kernel compiler, five-RISC firmware, Python command queues and VIZ/PMC profiler. The [Python DSL](ramp/3-dsl.md) traces directly into a kernel without AST rewriting or a tinygrad dependency. See [SPEC.md](SPEC.md) for the authoring contract and worked kernels.

## Architecture

An `@kernel` traces one **choreography** of copies, compute, loops and guards. The compiler checks the views, places L1 and Dst storage, and derives channels for the handoffs. It projects the same scopes onto BRISC, unpack, math, pack and NCRISC. Each lane advances independently. The compiler checks the projected waits, posts and DMA descriptors against the choreography before emitting RV32 and Tensix instructions.

## Layout

- `tinybh/kernel/` — the [DSL](tinybh/kernel/dsl.py), [tracer](tinybh/kernel/trace.py), [views](tinybh/kernel/values.py), [topology](tinybh/kernel/topology.py), [IR](tinybh/kernel/ir.py), and [SFPU fusion](tinybh/kernel/fusion.py), verification and scheduling (`verify.py`, `place.py`, `sync.py`, `streams.py`), code generation (`emit.py`, `noc.py`, `lregs.py`, `tensix.py`, `asm.py`)
- `tinybh/hw/` — Blackhole Tensix ISA (`tensix.py`), config fields (`cfg.py`), program layout (`program.py`), disassembler (`disasm.py`), PMC (`pmc.py`), hang diagnostics (`debug.py`)
- `tinybh/` — `card.py` (KMD/PCIe + multi-card `Cluster`), `queue.py` (`CommandGraph`/`CompiledGraph`), `tensor.py` (typed tiled `Tensor`), `dtype.py`, `viz.py`
- `fw/` — Resident Blackhole RISC-V firmware (`CCACHE_DISABLE=1 make -C fw` -> `fw/build/*.bin`)
- `examples/` — `inkling.py` (full Inkling 2 Mini looped MoE transformer), `train_llama3.py` (Llama 3.2 1B forward/backward/Adam + 2-card DDP), `d4drc.py` (D4-equivariant DRC), [gdn.py](examples/gdn.py) (native SFPU FP32 recurrent step), `bench_link.py`, `bench_exchange.py`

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

# Offline compile checks (no hardware required)
python3 -m examples.inkling --check
python3 -m examples.d4drc --offline
python3 -m examples.train_llama3 --offline
python3 -m examples.gdn

# Live Blackhole silicon verification
flock /tmp/tt-device.lock env PYTHONPATH=. python3 tests/check_dst.py
flock /tmp/tt-device.lock env PYTHONPATH=. python3 tests/check_validity.py
flock /tmp/tt-device.lock python3 -m examples.inkling --golden --tokens 31
flock /tmp/tt-device.lock python3 -m examples.d4drc --check
flock /tmp/tt-device.lock python3 -m examples.gdn --check
flock /tmp/tt-device.lock python3 -m examples.train_llama3 --check
```

### Two projections sharing SrcB

```python
from tinybh import Tile, bf16, dram, dst, f32, fpu, kernel, loop, noc, pack, silu, unpack

@kernel(cores=1)
def gate_up(x:Tile[bf16,12,1], w:Tile[bf16,2,12,4]):
  g, u = dst.alloc(Tile[f32,1,4]), dst.alloc(Tile[f32,1,4])
  for i in loop(12):
    b = unpack.b(noc.read(x[i]))
    fpu.mvmul(g, b, unpack.a(noc.read(w[0,i], stages=4)))
    fpu.mvmul(u, b, unpack.a(noc.read(w[1,i], stages=4)))
  y = dram.alloc(Tile[bf16,1,4])
  noc.write(pack(silu(g) * u, dtype=bf16), to=y)
  return y

gate_up.compile()
gate_up.explain()
```

Both multiplies share the same SrcB value. The compiler releases SrcB after the second multiply. Each Dst accumulator starts at zero and keeps its value across iterations. Use `loop` for a hardware loop and Python `range` to unroll at trace time.

Worker code lives in static 2×32 KiB ping-pong slots (`0x6000..0x16000`); scratch starts at `0x16000` and persistent L1 grows down from `0x180000`. Rebuild the firmware with `CCACHE_DISABLE=1 make -C fw` when changing `fw/src/abi.hpp`. Run `python3 fw/bench.py --only launch` to check launch latency on hardware.

### Inspect a kernel

```sh
VIZ=1 python3 -m examples.inkling --check
python3 -m tinybh.viz --html /tmp/tinybh.html
python3 -m tinybh.viz moe_down --diff
python3 -m tinybh.viz --svg /tmp/kernels
```

Open the HTML locally and pick a kernel variant. **Schedule** shows loop and guard scopes across the five lanes. Hover over an arrow for its channel. Dashed arrows return credits for a later visit, dotted arrows show SrcA/B validity, and `FW_STREAM` marks DMA loops executed by firmware. **Hardware** ties source lines to transfers, fidelity, live storage, and register use. **Passes** shows each transformation and its diff. Use **Streams** to see the exact waits and posts or **Assembly** to inspect the corresponding worker instructions.

### Inspect a full training step offline

```sh
VIZ=1 python3 -m examples.train_llama3 --offline-1b --bs 16 --seq 512
python3 -m tinybh.viz
python3 -m tinybh.viz gemm_4x4 --asm NCRISC
```

The offline trace lists compiled binaries, static active workers, L1 usage, spills and warnings. Timings and counters require a run on silicon. Rebuild with `CCACHE_DISABLE=1 make -C fw` before running on a card. The loader checks the NoC library ABI because NCRISC now performs multicast reads as well as writes.

A kernel can use `x.axes(mb, 4, kt)` to group existing faces without moving them. `Tensor.zeros` fills dense tiled float buffers on the device. `Tensor.cast` converts between dense tiled FP32 and BF16 buffers using the packer.

### Profiling & Multi-Card TT-Link

- `VIZ=1` records IR, L1/Dst placement, and hardware timings; `VIZ=2` adds Tensix PMC counters. Inspect with `python3 -m tinybh.viz [kernel] [--asm] [--workers] [--json]`.
- `TT_LINK=auto` enables multi-link striped 400G Ethernet between linked cards (`examples/bench_link.py`, `examples/bench_exchange.py`, `examples/train_llama3.py --check-ddp`).

## License & Credits

MIT License — Copyright (c) 2026 boop. See [LICENSE](LICENSE).
