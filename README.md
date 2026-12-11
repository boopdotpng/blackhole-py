# tinybh

Bare-metal Python runtime and HCQ2 command processor for Tenstorrent Blackhole (p150), and the firmware
(`tinybh/fw`) tinygrad's TT backend builds and boots. No `tt-metal`, no `ttnn`, no `tt-umd`, no `tt-llk`.

```sh
pip install -e .
```

### The firmware

`tinybh/fw` is the C firmware of every core: the CP (`cp.c`, the compute queue: launches kernels on the workers), the
DMA core (`dma.c`, the copy queue) and the workers (`worker.c`, with the stream engine `streams.c` a kernel's BRISC
and NCRISC call through `KAPI_*`). `hw.h` has the L1 layout of every core and the packet format;
`fw.worker_image(cols)`, `fw.cp_image()` and `fw.dma_images()` build the images (clang, cached).

### The stream engine: kernels say what to move, the firmware drives the NoC

A kernel's BRISC / NCRISC program never builds a NoC request. It hands the engine a table of streams and, for anything
that isn't an affine walk, computes slot addresses itself and queues them; the engine merges requests across slots,
splits them at DRAM pages, keeps the NIU request FIFO full, rotates DRAM ports and runs multicast, round robin over every
stream, so a stalled CB never holds up another. The API (`fw/kapi.h`, jumps at fixed addresses in `hw.h`):

| call | |
|---|---|
| `KAPI_STREAMS(table, slot, role)` | run a table to completion: a table-only kernel's whole program (`streams.stub`) |
| `KAPI_BEGIN(table, slot, role)` | start the engine on the table's streams of this role and return |
| `eng_fetch(j, arg, off, bytes, runs, stride)` | the next slot of queue stream j (`S_QUEUE`): `runs` runs of `bytes`, `stride` apart, from kernel argument `arg`'s buffer. Inline: stores into a ring in private RAM, a `KAPI_KICK` call once a batch is pending |
| `KAPI_WAIT(addr, value)` | keep every stream moving until a word reaches a value (an index CB's full count) |
| `KAPI_END()` | close the queues, finish every stream |

A walk stream (the table's affine walk, dealt over cores, multicast along a grid row or a whole column group with
`members=255`) and a queue stream (gathers, pads, `cat`, scatters, `X[indices]`) share one CB protocol and one issuer.
Up to 12 streams per engine, 8 of them queues (the state is in each RISC's private RAM), depth up to 8.
`test/test_streams.py` (walks) and `test/test_fetch.py` (queues, `test/fetch_movers.c`) check them on card 0;
`bench/stream_tiles.py` and `bench/fetch.py` (walk vs queue, matmul and projection traffic on 138 cores) time them.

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
