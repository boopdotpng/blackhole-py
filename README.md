# tinybh

Bare-metal Python runtime and HCQ2 command processor for Tenstorrent Blackhole (p150), and the firmware
(`tinybh/fw`) tinygrad's TT backend builds and boots. No `tt-metal`, no `ttnn`, no `tt-umd`, no `tt-llk`.

```sh
pip install -e .
```

### The firmware

`tinybh/fw` is the C firmware of every core: the CP (`cp.c`, the compute queue: launches kernels on the workers), the
DMA core (`dma.c`, the copy queue) and the workers (`worker.c`, with the data movers' DMA engine `engine.c` a kernel's
BRISC and NCRISC call through `DM_*`). `hw.h` has the L1 layout of every core and the packet format;
`fw.worker_image(cols)`, `fw.cp_image()` and `fw.dma_images()` build the images (clang, cached; `DM_PROFILE=1` builds an
engine that counts cycles per phase).

### Data movers: kernels say what to move, the firmware drives the NoC

A kernel's BRISC / NCRISC program never builds a NoC request. It hands the engine a table of CBs and computes each
slot's addresses itself (any gather, box, `cat`, scatter or `X[indices]`); the engine splits DRAM pages, merges
consecutive slots, issues through the NIU request FIFO with one transaction ID per batch (later batches stay on the
wire while earlier ones land, each CB publishing its own in order), paces the requests in flight and runs the
multicasts. The API (`fw/mover.h`, jumps at fixed addresses in `hw.h`):

| call | |
|---|---|
| `dm_begin(table, slot)` (`DM_BEGIN`) | start the engine on this RISC's CBs of the table and return |
| `dm_slot(cb, arg, off, bytes, runs, stride)` (`DM_SLOT`) | the next slot of this RISC's cb-th CB: `runs` runs of `bytes`, `stride` apart, from kernel argument `arg`'s buffer at `off`. `dm_part` (`bytes \| DM_MORE`): the slot continues with the next call (N-D boxes, two buffers) |
| `dm_wait(addr, value)` (`DM_WAIT`) | keep every CB moving until a word reaches a value (an index CB's full count) |
| `dm_end()` (`DM_END`) | run until everything queued has moved |

The table is `{CBs | DM_NO_FIFO, window}` then per CB `{L1 slot 0, slot bytes, depth | DM_WRITE | share | group << 16,
control block}` (`streams.Stream.words`). The routes are the firmware's, not the kernel's: BRISC reads (always on
NoC0), NCRISC writes (NoC1). A read that every member of a row, a column or the whole launch queues identically is
shared (`DM_ROW` / `DM_COL` / `DM_ALL`; rows and columns optionally in groups along the line): one member reads each
slot from DRAM (rotating slot by slot; core 0 for `DM_ALL`) and multicasts it, rows and the whole grid on NoC0 from
BRISC, columns on NoC1 from NCRISC; NCRISC also runs the members' side (arrival words, publishing, credits), so a
kernel with a shared read has an NCRISC program. `DM_ALL` leaves out a short last column with the broadcast's exclude
quadrant (the CP and DMA cores on the full 138-core grid). Up to 12 CBs per RISC, depth up to 8. `test/test_streams.py`
(affine walks) and `test/test_fetch.py` (address programs, `test/fetch_movers.c`) check them on card 1;
`bench/fetch.py` (streams, boxes, matmul and projection traffic) and `bench/stream_tiles.py` time them
([bench/dm_card1.md](bench/dm_card1.md)).

### Overlap copies with kernels

The DMA core runs its own HCQ2 queue (COPY / WAIT / SIGNAL packets, own timeline), independent of the CP.
`dev.copy` / `dev.copies` return an `Event` immediately; `after=` orders a copy behind kernels (or copies) on
the device, and `dev.wait_for(ev)` makes later kernels wait for a copy. Copies to and from `bh.Pinned(n)` memory
are pure DMA: ~55 GB/s each way and ~63 GB/s DRAM to DRAM on a p150a (gen5 x16).

```python
import numpy as np
import tinybh as bh
dev = bh.Device(0)
y = bh.array(np.arange(1 << 20, dtype=np.uint32))  # a DRAM buffer on card 0
pm = bh.Pinned(y.nbytes)                           # pinned into a card on its first copy there
ev = dev.copy(pm, y, after=dev.last_event())       # copy-out runs once queued kernels finish, host returns at once
ev.wait()
```

### Requirements & commands

- Linux (`/dev/tenstorrent` with IOMMU) or macOS (`macos/ttgpu-dext`), Python 3.11+, `numpy`, RISC-V `clang`/`lld`/`llvm-objcopy`
- `./smi.py` / `./smi.py -r` — telemetry and card reset (bare `python3`, no install or numpy needed)
- Hardware reference (ISA + measured timing): [boop-docs](https://boopdotpng.github.io/tenstorrent-docs/), ISA page at `isa/index.html`
