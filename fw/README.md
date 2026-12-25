# Blackhole firmware

Freestanding C++23 RV32IM firmware for the `tinybh` Blackhole runtime.
The host submits command buffers to two independent rings. The command processor (CP)
launches programs on Tensix workers. The copy engine (DMA) moves data between host memory,
DRAM, worker L1 and other cards. Both queues use the [same decoder](src/common/queue.hpp).

[`include/abi/`](include/abi) defines the wire format. [`include/hw/`](include/hw) contains
the register interface and address calculations. Each engine boots from its own
`src/<engine>/main.cpp`. Shared transport and queue code lives in [`src/common/`](src/common).

## Images

| Binary | Core / RISC | L1 Base | Link budget | Purpose |
|---|---|---:|---:|---|
| `cp.bin` | CP BRISC, (right, 10) | `0x0200` | `0x1400` | HCQ2 compute queue, FIFO program cache, static 2×32 KiB worker slots |
| `dma0.bin` | DMA core BRISC, (right, 11) | `0x0200` | `0x1600` | HCQ2 copy queue (engine 0) |
| `dma1.bin` | DMA core NCRISC | `0x4000` | `0x0C00` | Parallel DRAM/PCIe DMA engine (engine 1) |
| `erisc.bin` | Ethernet ERISC1 | `0x20000` | `0x1800` | Optional TT-link DRAM and worker L1 streaming |
| `worker.bin` | Tensix workers (all 5 RISCs) | `0x0200` | `0x4200` | Unified worker runtime, Tensix reset, PMC, and NoC library jump table |

The [linker](linker/image.ld.in) enforces a per-image growth limit within each existing L1 reservation.
The host checks the worker version word before upload and the CP, DMA0 and ERISC versions
at boot. Build and deploy the DMA pair together. DMA1 boots through DMA0's private handshake.

## Submission and completion

1. The host writes the command address and length to entry `sequence % 64`, then publishes
   `WPTR`. Entries are 32 bytes. Sequence numbers start at one and wrap modulo 2³².
2. Firmware stages up to 16 KiB at a time. [Packets](include/abi/packets.hpp) start on
   64-byte boundaries. An inline EXEC spanning two windows is fetched again from its
   first byte. A packet extending beyond the submitted length faults the queue.
3. CP accepts EXEC, DMA accepts COPY and LINK. Both accept WAIT, SIGNAL and TIMESTAMP.
   WAIT polls a 64-bit value for equality or a lower bound. It can overlap a running kernel.
   A CP SIGNAL waits for all active worker columns. DMA completes outstanding link operations
   before a non-LINK command.
4. Firmware advances `RPTR` after consuming the whole buffer. Use a timeline SIGNAL to
   establish completion of work. Keep programs, indirect arguments and data alive until then.

The CP owns the NoC0 multicast command buffer and reuses its route until the active worker
count changes. It can stage the next dispatch before the previous kernel finishes. The
STEP_EPOCH write that starts execution waits for the previous column barrier.

DMA0 handles unaligned copies and short host reads alone. For larger aligned host reads,
the two engines alternate 128 KiB batches. For aligned DRAM reads, DMA0 produces staging
slots and DMA1 consumes them in order. A slot may be reused once its outgoing data has
left the NIU. Completion requires acknowledgements for all outstanding writes.

## Diagnosing a stalled queue

`Card.hang_report()` reports queue pointers, CP column completions, cache fills, code
broadcasts, PMC arrivals and the DMA mailbox and pipeline counters. On a decode error the
engine records the submission sequence, byte offset, opcode, expected packet size and
remaining bytes in [`FaultRecord`](include/abi/packets.hpp) at `0x88`. Expected size is zero
when no valid size exists. The fault code is published last. The engine stops until reboot
and leaves `RPTR` at the last complete submission. Earlier commands may have executed.
Close and reopen the card before resubmitting corrected work.

The decoder checks framing, engine, flags and sizes. The runtime still owns buffer lifetimes,
valid device addresses, executable program contents and dependency ordering. An unsatisfied
WAIT can still time out without a decode fault. To see the last opcode and byte offset
in the hang report, build with `OUT=build/debug EXTRA=-DFW_QUEUE_DEBUG` and run the host
with `TT_LOCAL_FW=$PWD/fw/build/debug` from the repo root. The release path omits these writes.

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

## Worker calls (ABI v5)

The firmware jumps to each role's entry with the dispatch argument pointer in `a0` and a
return trampoline in `ra`. The trampoline resets the stack and resumes dispatch. A kernel
can use `s0..s11` without saving their incoming values. Referencing `S0` in the assembler
requests a copy of the original argument pointer.

Use [the typed builder](../tinybh/kernel/firmware.py) for firmware calls. Each argument
accepts a register or an integer. The assembler puts the arguments in `a0..a7` in the order
shown below. A drain only sets `a0` to zero because the firmware ignores the target in this
case. The service table records argument counts and conservative side effects.

```python
from tinybh.kernel import RV32Builder, assemble_rv32
from tinybh.runtime import abi

def build_worker(peer_coord):
    b = RV32Builder()
    b.fw.atomic(abi.KERNEL_CTRL, peer_coord)  # post one credit on NoC0
    b.fw.wait(abi.KERNEL_CTRL + 16, 1)       # wait for a local arrival
    return assemble_rv32(b.insts)
```

Services preserve `s0..s11`, `sp`, `gp`, `tp` and `t1..t6`. Calls can overwrite `ra`,
`t0` and `a0..a7`. A normal call uses `jalr ra, offset(zero)`. The assembler keeps the
trampoline address in an unused saved register or a 16-byte-aligned stack frame. A final
call uses `jalr zero, offset(zero)` with the trampoline address in `ra`, so the service
returns directly to dispatch.

The six jump slots occupy `0x204..0x218`. The ABI version word is at `0x21C`.
Rebuild firmware and reassemble kernels together when changing this table.

| Entry | Signature | Purpose |
|---|---|---|
| `FW_WAIT` | `(addr, target)` | Wait for `*addr >= target` while retiring transfers, or drain all if `addr == 0` |
| `FW_ATOMIC` | `(addr, coord_niu, delta, response)` | Post a 32-bit add or wait for the old value in local L1 |
| `FW_BCAST` | `(addr, size, rect_niu, sent, val)` | L1 multicast (`RECT_ALL` or rect) or barrier release (`size == 0`) |
| `FW_SEND` | `(coord, dst, src, size, flag, val)` | Queue a same-card NoC1 write with an optional ordered flag |
| `FW_STREAM` | `(const StreamDesc *, n)` | N concurrent 1D/2D/N-D DRAM/L1/Share/Peer streams |
| `FW_EXCHANGE` | `(src, dst, size, workers, desc)` | Exchange worker L1 data with another card through ERISC and wait for completion |

For `atomic`, pack the destination tile into bits 0..11 of `coord_niu` and the NoC
index into bit 24. Clear all other bits. Use a word-aligned address. The defaults
`delta=1, response=0` post a credit without waiting for a reply. Counters at the start
of a 16-byte line use the fastest path. A nonzero `response` names a 16-byte-aligned
line on the caller. The old value is available at `response + (addr & 15)` on return.
Use the local tile coordinate for a local fetch-add.

`send` queues a one-way transfer. Keep its source live until the queue drains.
`exchange` requires matching worker counts, sizes and rounds on both cards with
`PROG_EXCHANGE` set. Each caller needs 20 writable descriptor bytes in low L1.
Give each NoC command buffer a single issuing RISC at a time.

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
ERISC0 keeps vendor firmware). [`include/abi/link.hpp`](include/abi/link.hpp) places two 8 × 16 KiB circular rings below `0x70000`.
Worker exchanges post aligned 16 B descriptors at `link_work(slot)` and stream full-duplex with implicit
8-slot pipeline backpressure.

## Build and verification

Run these commands from the repository root with the Python environment active. Building
requires GNU Make 4.3+, Clang with RV32 and C++23 support, LLD and llvm-objcopy.
The host tests also use Clang's ASan and UBSan runtimes, llvm-nm and the Python runtime.
Disassembly uses llvm-objdump.

```bash
export CCACHE_DISABLE=1
make -C fw -j5             # build all images and print SHA-256 digests
make -C fw test            # native unit tests, RV32 ABI checks and image verification
make -C fw size            # linked bytes and headroom
make -C fw asm             # write build/*.asm with demangled symbols
make -C fw test-hw         # fresh device boot for each integration test
make -C fw bench           # or ARGS="--only launch" (launch, dram, noc, dma)
make -C fw bench-calls     # generated worker kernels, one worker and full grid
```

[Native tests](tests/unit.cpp) exercise the production decoder, FIFO, code slots, DMA
splitting, bank striping and multicast geometry. [ABI checks](tests/verify.py) compile
the Python constants and field offsets against RV32 headers and check ELF entry points,
binary lengths, undefined symbols and each worker jump target. [Hardware tests](tests/hardware.py)
cover replay, wrapping, eviction, DMA boundaries, fault reporting, local and remote
atomics on both NoCs, peer sends and inter-card transfers.
The latter require two visible cards. Ethernet is exercised when links are trained.

[Call benchmarks](bench_calls.py) time batches of 256 warm launches, including dispatch,
and check output on each active worker. Use `ARGS="--save build/calls.json"` to keep code
bytes and samples. For compiler or ABI changes, use `--only calls --baseline-scripts /path/to/old/fw`
in the comparison arguments so each image runs with its own assembler and runtime. Both
source directories must contain the same benchmark cases.

Hardware targets acquire `/tmp/tt-device.lock` and load images from `OUT`. Use a separate
output directory for each set of compiler flags. To compare a change, first save an
unchanged build, then build the candidate and run both on the same cards.

```bash
# Before editing
make -C fw OUT=build/baseline

# After editing
make -C fw test test-hw
make -C fw compare BASELINE=build/baseline ARGS="--pairs 15 --limit 2 --save build/comparison.json"
```

[`compare.py`](compare.py) alternates run order and reports medians of unrounded samples.
It exits unsuccessfully if a median latency or inverse throughput increases beyond the
selected percentage (default 3%). The optional JSON contains baseline and candidate samples,
in that order. Inspect small differences across repeated runs before drawing conclusions.
