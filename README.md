# tinybh

Bare-metal Python runtime and HCQ2 command processor for Tenstorrent Blackhole (p150), and the firmware
(`tinybh/fw`) tinygrad's TT backend builds and boots. No `tt-metal`, no `ttnn`, no `tt-umd`, no `tt-llk`.

```sh
pip install -e .
```

### The firmware

`tinybh/fw` is the C firmware of every core: the CP (`cp.c`, the compute queue: launches kernels on the workers), the
DMA core (`dma.c`, the copy queue) and the workers (`worker.c`, with the stream engine `streams.c` a kernel's BRISC
and NCRISC call through `KAPI_STREAMS`). `hw.h` has the L1 layout of every core and the packet format;
`fw.worker_image(cols)`, `fw.cp_image()` and `fw.dma_images()` build the images (clang, cached).
`test/test_streams.py` and `bench/stream_tiles.py` exercise the stream engine on card 0.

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
