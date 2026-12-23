# Blackhole firmware

Freestanding C++23 RV32IM firmware for the `tinybh` Blackhole runtime.
The full host/compiler/firmware contract lives in [`src/abi.hpp`](src/abi.hpp).

## Images

| Binary | Core / RISC | L1 Base | Max Size | Purpose |
|---|---|---:|---:|---|
| `cp.bin` | CP BRISC, (right, 10) | `0x0200` | `0x3E00` | HCQ2 compute queue, FIFO program cache, static 2×32 KiB worker slots |
| `dma0.bin` | DMA core BRISC, (right, 11) | `0x0200` | `0x3E00` | HCQ2 copy queue (engine 0) |
| `dma1.bin` | DMA core NCRISC | `0x4000` | `0x4000` | Parallel DRAM/PCIe DMA engine (engine 1) |
| `erisc.bin` | Ethernet ERISC1 | `0x20000` | `0x8000` | Optional TT-link DRAM and worker L1 streaming |
| `worker.bin` | Tensix workers (all 5 RISCs) | `0x0200` | `0x4600` | Unified worker runtime, Tensix reset, PMC, and NoC library jump table |

All images validate against a single `FW_ABI_VERSION` (`src/abi.hpp`) at load/boot time.

## Worker L1 layout & compute queue

- `0x0000..0x0200`: boot jump, core info (`CORE_*`, `GRID_*`, `LINK_*`), handshakes, `READ_STAGE`.
  Reserve `0x10` on every Tensix for the [ARC throttle counter](https://github.com/tenstorrent/tt-system-firmware/blob/v19.17.1/lib/tenstorrent/bh_arc/throttler.c#L158-L175).
  ARC can overwrite this word during a kernel when board power stays high at minimum clock.
- `0x0200..0x4A00`: unified `worker.bin` (`0x200..0x4800`) + flag/send staging (`0x4800..0x4A00`)
- `0x4A00..0x4E00`: 2 × 512 B double-buffered `DispatchSlot`s (`a0` = kernargs)
- `0x4E00..0x5000`: `WRITE_STAGE` (512 B)
- `0x5000..0x5C00`: `KERNEL_CTRL` (3 KiB CB counters, zeroed per launch up to `hdr.ctrl`)
- `0x5C00..0x6000`: PMC selector table and row staging (1 KiB)
- `0x6000..0x16000`: static **2 × 32 KiB** ping-pong worker program slots (`PROG_SLOT0`, `PROG_SLOT1`)
- `0x16000..0x180000`: scratch grows upward from `DATA_BASE = 0x16000`; persistent L1 grows downward from `0x180000`

The CP keeps programs in a variable-size FIFO ring in its own L1 (`0xC000..0x180000`, metadata at `0xA000..0xC000`).
On a worker slot hit, the CP reuses the loaded image; on a miss, it broadcasts into the inactive 32 KiB slot on
NoC0 VC4 while the active slot executes, with zero drains. Inline `PKT_EXEC` carries up to 128 B of kernargs;
larger argument lists (up to 448 B) set `EXEC_INDIRECT`.

The completion barrier is a column tree: workers count into their column's leader, whose NCRISC counts the
column into the CP (~0.55 us on 138 workers).

## NoC library (`FW_*` jump table at `0x204..0x21C`)

Kernels call entries via `jalr ra, FW_*(zero)`. All calls preserve `t1..t6` (`WORKER_ABI` in `Makefile`).
BRISC reads on NoC0, NCRISC writes on NoC1; calls queue requests through NIU request FIFOs and retire
completions in order.

| Entry | Signature | Purpose |
|---|---|---|
| `FW_WAIT` | `(addr, target)` | Wait for `*addr >= target` while retiring transfers, or drain all if `addr == 0` |
| `FW_INC` | `(addr, coord_niu)` | Posted remote 32-bit atomic `+1` (credits/arrivals) |
| `FW_ATOMIC` | `(addr, delta, resp)` | Acknowledged local 32-bit NoC increment |
| `FW_BCAST` | `(addr, size, rect_niu, sent, val)` | L1 multicast (`RECT_ALL` or rect) or barrier release (`size == 0`) |
| `FW_SEND` | `(coord, dst, src, size, flag, val)` | NCRISC peer L1 write + optional ordered flag |
| `FW_STREAM` | `(const StreamDesc *, n)` | N concurrent 1D/2D/N-D DRAM/L1/Share/Peer streams |
| `FW_EXCHANGE` | `(src, dst, size, workers, desc)` | Multi-link worker L1 exchange over ERISC1 |

- **DRAM ports (SYS-1419).** Each bank endpoint belongs to one NoC. Writes get two of three ports by
  default. Setting `PROG_READ_PORTS` gives the second port to reads instead.
- **Routing.** NoC0 goes right then down. NoC1 goes up then left. Worker DRAM writes use a separate
  static virtual channel for each destination column (X=17 on VC1, X=18 on VC0) so traffic for one
  column can pass traffic stalled on the other. Peer sends keep payload and flag together on VC1.

On P150A, 138 workers streaming 4 KiB at a time (1 MiB each) measured about 428 GB/s read and
482 GB/s write with the default split, or 494 GB/s read and 348 GB/s write with `PROG_READ_PORTS`.
These are separate single-direction runs of the stream benchmark.

## TT-link protocol

`dma0.bin` pairs `PKT_LINK` send/receive operations across cards via `erisc.bin` (ERISC1 on NoC1 + TXQ2;
ERISC0 keeps vendor firmware). [`src/link.hpp`](src/link.hpp) places two 8 × 16 KiB circular rings below `0x70000`.
Worker exchanges post aligned 16 B descriptors at `link_work(slot)` and stream full-duplex with implicit
8-slot pipeline backpressure.

## Build & benchmark

Requires `clang++` (RISC-V target, C++23), `lld`, and `llvm-objcopy`:

```bash
CCACHE_DISABLE=1 make -C fw
```

Artifacts are written to `fw/build/{erisc,dma0,dma1,cp,worker}.bin` along with SHA-256 digests.
Run `python3 fw/bench.py --only launch` (or `dram`, `noc`, `dma`) from the repo root to benchmark on hardware.
Run `PYTHONPATH=. python3 tests/check_gemm.py` to check worker columns and bitwise GEMM replay across a throttle event.
