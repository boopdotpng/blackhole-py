# tt-tinygrad-firmware

Minimal resident RISC-V (RV32IM) firmware for tinygrad's Tenstorrent Blackhole backend (`DEV=TT`).

## Images

| Binary | Core / RISC | L1 Base | Max Size | Purpose |
|---|---|---:|---:|---|
| `cp.bin` | CP BRISC, (right, 10) | `0x0200` | `0x3E00` | HCQ2 compute queue, program cache and multicast dispatch |
| `dma0.bin` | DMA core BRISC, (right, 11) | `0x0200` | `0x3E00` | HCQ2 copy queue (engine 0) |
| `erisc.bin` | Ethernet ERISC1 | `0x20000` | `0x8000` | Optional TT-link DRAM and worker L1 streaming |
| `dma1.bin` | DMA core NCRISC | `0x4000` | `0x4000` | Parallel DRAM/PCIe DMA engine (engine 1) |
| `lib.bin` | Tensix workers | `0x0200` | `0x3800` | The NoC library kernels call through its jump table (below) |
| `worker.bin` | Tensix workers (all 5 RISCs) | `0x3A00` | `0x1000` | Tensix and NoC reset, two execution slots and direct completion signals |

## TT-link copy protocol

HCQ pairs a send on the source DMA queue with a receive on the destination DMA queue, in the
same order on both sides. Each `PKT_LINK` has a direction, local DRAM address, byte count and
local Ethernet coordinate. The DMA BRISC writes a descriptor and then a doorbell on NoC0.
It waits for ERISC1 to finish accessing the local buffer before retiring the packet. This
lets the regular HCQ dependency tracker order compute and copies on each card.

ERISC1 uses NoC1 for DRAM and TX queue 2 for TT-link. ERISC0 keeps running the vendor firmware.
[link.h](src/link.h) places two circular buffers of eight 16 KiB slots below the vendor region.
The send and receive sequence numbers start at 1 and persist across packets and JIT replays.

1. To send sequence `n`, wait for credit `n - 8` in slot `n % 8`. The first eight credits are
   initialized at boot. Read up to three slots ahead directly from striped DRAM.
2. After the NoC reads complete, send a slot with a 16-byte trailer containing the sequence
   and valid byte count. A short tail sends the trailer separately on the same ordered queue.
3. The receiver checks the trailer, issues up to two DRAM writes concurrently and sends the
   trailer back as credit only after the corresponding writes are acknowledged.

A sender can reuse its source DRAM once the reads finish. The receiver's timeline covers delivery.
The host installs a KMD cleanup action to return ERISC1 to reset when the device file closes.

### Worker exchanges

HCQ checks the worker count, bytes and round count in each paired program header before submission.
It puts DRAM link copies in separate batches so they cannot race the kernels for the rings.

Each BRISC drains earlier reads and uses `FW_WRITE` on NoC0 to publish one aligned 16-byte request at
`LINK_WORK(CORE_ID)`. Its words hold the source address, destination address with the local NoC coordinate
in bits 31..21, byte count, and worker count above the 16-bit completion address. ERISC1 visits workers in
order, using NoC1 to read the source directly into TX slots and write RX slots into the destination. It
clears the request and writes a 1 behind the last payload on the same static VC. BRISC waits for that
word before releasing the source or posting the destination to a consumer.

The duplex loop issues a read at step `j`, sends packet `j-2`, receives `j-4` and retires write `j-6`.
Before sending packet `k+8`, the peer has received our packet `k+5`, which we could send only after
retiring our receive of `k`. The eight slots therefore provide backpressure without a return message on
every packet. The first use of each slot waits for its previous credit and the last use returns one.
This also works when the two directions start at different sequence numbers after a one-way copy.

## Compute queue

The command processor (CP) keeps programs in its own L1 from `0xA000` to `0x180000` (1,496 KiB).
On first use it reads a program from the address in the EXEC packet. Later launches look up the
64-bit program ID in a hash table at `0x5800`. The cache allocates 64-byte-aligned spans and evicts
the oldest images only when it needs space. The CP uses reserved bytes after the first seven words
in the program header for its index. The counter at `0x4090` counts cache fills.

Each worker has two 48 KiB execution slots at `0x5A00` and `0x11A00`. Kernel data starts at `0x1DA00`.
The CP sends code and arguments to the inactive slot while the other slot runs, and arms the go signal
on the same ordered NoC channel. It sends it once every column of workers has reported done. A zero worker count in the image header selects the whole grid. A positive count selects
that many workers in column-major order.

The barrier between launches is a tree: workers count into their column's leader, whose NCRISC counts the
column into the CP. Leaders and NoCs are chosen for short routes to the CP (`worker.c` `set_column`). From the
last kernel's exit to the next one's entry takes about 0.55 us on 138 workers.

The firmware manages slot selection and resets. Each routine receives its arguments in a0 and
the program base in a1. EXEC packets can carry up to 32 bytes of arguments inline. Larger argument
lists use a separate buffer. Use matching CP and worker images and rebuild kernels that place data
at fixed L1 addresses below `0x1DA00`.

## Optional performance counters

The same CP, worker and library images handle both modes. The CP advertises the ABI version and maximum record size at `CP_PMC_ABI` (0xA8).
Words 4 and 5 of a compute queue timestamp carry an optional pinned host destination for the next EXEC.
The CP copies it into `SLOT_PMC` and consumes it once. Zero disables collection.

For profiling, tinygrad reserves the top 1 KiB of the low L1 control region. It writes the selector table at
`0x5600` once at boot. Each BRISC starts the five counter blocks before launching the other RISCs and freezes
them after completion, before reset. Workers increment `CP_PMC_DONE`. Once every worker has finished,
the CP writes the end timestamp and multicasts `PMC_RELEASE`. Only then does `FW_PMC` read the counters,
stage a record at `0x5800` and write it to the host at `destination + CORE_ID * stride`. The normal
completion barrier still waits for every write before signalling the host or launching another kernel.

The stride is the selected words plus one word, rounded up to 64 bytes (default 64, maximum 448).
The last word carries the launched worker count, or zero on a selector error. The counter words follow
table order. The next start command resets the counters. Readout costs time between launches.

The CP uses NoC0 multicast VC4 for code, dispatch slots and go words. Worker
broadcasts use VC5. Keeping those channels separate lets the CP fill the next
code slot while workers multicast tiles from the preceding launch.

## NoC library

Kernels call it at fixed addresses (`FW_*` in `src/hw.h`, which has each call's arguments). BRISC reads on NoC0, NCRISC writes on
NoC1, and every request goes through the NIU request FIFOs. Calls return once their requests are queued. Completions are published
to L1 counters in order.

| Call | |
|---|---|
| `STREAM` | a whole loop over a ring of slots in one call: waits for room, issues, publishes. Optionally multicasts each slot, or takes offsets from a table. The fastest: use it when nothing else happens in the loop |
| `OPEN`, `NEXT` | the same a slot at a time. The channel is a struct in the RISC's private RAM, so a kernel only stores the fields that change |
| `DMA`, `DMA2D`, `INDEXED` | one transfer, rows with a pitch, gather / scatter |
| `SHARE`, `BCAST` | a read that is multicast once it lands; a multicast, or a credit |
| `SEND` | NCRISC: write to another tile's L1 and set a flag there. `DMA` with a `TILE_ADDR` buffer address reads (BRISC) or writes one |
| `WAIT` | until a counter reaches a value, or everything queued is done |

- **DRAM ports.** Both NoCs must not use one DRAM endpoint at a high rate (SYS-1419, which tt-metal can reproduce), so each belongs to
  one NoC. By default writes get two of a bank's three (138 cores: reads 425 GB/s, writes 440). A program with `PROG_READ_PORTS` in its
  header flags gives reads two (reads 500, writes 300).
- **Direction.** NoC0 moves data right and down, NoC1 left and up. Pull from the tile above or to the left, send to it. The other way
  circles the torus: 138 cores sending 4 KiB one tile the wrong way got 375 GB/s, the right way 1995.
- **Sizes.** Slots may straddle 4 KiB DRAM pages (0.6-3% slower). Reads under 512 B are limited by DRAM requests.

`bench/noc.py` measures the calls and checks the data, `bench/paths.py` checks the less common paths and `bench/barrier.py` that no
worker starts a launch before all have finished the last:

```bash
DEV=:1+TT PYTHONPATH=/path/to/tinygrad python3 bench/noc.py --node 1 read_stream --cores 138 --sizes 2048 --depths 8 --read-ports
```

## Build

Requires `clang` (with RISC-V target), `lld`, and `llvm-objcopy`:

```bash
make
```

Artifacts are written to `build/{erisc,dma0,dma1,cp,worker,lib}.bin` along with their SHA-256 digests.

## Local Development with tinygrad

Point `TT_LOCAL_FW` at the build directory (skips remote fetch and SHA-256 checks):

```bash
TT_LOCAL_FW=/path/to/tt-tinygrad-firmware/build DEV=TT python3 ...
```

To measure warm launch gaps on card 1, run from the matching tinygrad checkout.

```bash
DEV=:1+TT TT_LOCAL_FW=/path/to/tt-tinygrad-firmware/build python3 -m extra.tt.bench_launch
```
