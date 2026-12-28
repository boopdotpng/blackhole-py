# Blackhole firmware

Freestanding C++23 RV32IM firmware for the `tinybh` Blackhole runtime.
The host submits command buffers to two independent rings: the command processor (`cp.cpp`)
launches programs on Tensix workers, and the copy engine (`dma.cpp`) moves data between
host memory, DRAM, worker L1 and other cards. Both share [`queue.cpp`](queue.cpp).

[`abi.hpp`](abi.hpp) defines the wire format and L1 memory maps. [`mmio.hpp`](mmio.hpp) and
[`noc.hpp`](noc.hpp) / [`noc.cpp`](noc.cpp) provide register access, DRAM striping, and NoC
transport.

## Images

| Binary | Source | Core / RISC | L1 Base | Budget | Purpose |
|---|---|---|---:|---:|---|
| `cp.bin` | [`cp.cpp`](cp.cpp) | CP BRISC, (right, 10) | `0x0200` | `0x1400` | Compute queue, FIFO program cache, 2×32 KiB worker slots |
| `dma0.bin` | [`dma.cpp`](dma.cpp) | DMA BRISC, (right, 11) | `0x0200` | `0x1600` | Copy queue (engine 0) |
| `dma1.bin` | [`dma.cpp`](dma.cpp) | DMA NCRISC | `0x4000` | `0x0C00` | Parallel DRAM/PCIe DMA engine (engine 1) |
| `erisc.bin` | [`erisc.cpp`](erisc.cpp) | Ethernet ERISC1 | `0x20000` | `0x1800` | Optional TT-link DRAM and worker L1 streaming |
| `worker.bin` | [`worker.cpp`](worker.cpp) + [`worker_services.hpp`](worker_services.hpp) | Tensix workers (all 5 RISCs) | `0x0200` | `0x4200` | Unified worker runtime, Tensix reset, PMC, and NoC jump table |

[`image.ld.in`](image.ld.in) enforces each image's L1 budget. The host checks the worker ABI
version before upload and the CP, DMA0, and ERISC versions at boot.

## Worker L1 layout

- `0x0000..0x0200`: boot jump, core info (`CORE_*`, `CP_NOC`, `LINK_*`), handshakes, `READ_STAGE` (`0x10` reserved for ARC throttle)
- `0x0200..0x4A00`: unified `worker.bin` (`0x200..0x4800`) + flag/send staging (`0x4800..0x4A00`)
- `0x4A00..0x4E00`: 2 × 512 B double-buffered `DispatchSlot`s (`a0` = kernargs)
- `0x4E00..0x5000`: `WRITE_STAGE` (512 B)
- `0x5000..0x5C00`: `KERNEL_CTRL` (3 KiB CB counters, zeroed per launch up to `hdr.ctrl`)
- `0x5C00..0x6000`: PMC selector table and row staging (1 KiB)
- `0x6000..0x16000`: static **2 × 32 KiB** ping-pong worker program slots (`PROG_SLOT0`, `PROG_SLOT1`)
- `0x16000..0x180000`: scratch grows upward from `DATA_BASE = 0x16000`; persistent L1 grows downward from `0x180000`

## Worker calls (ABI v7)

The six jump slots occupy `0x204..0x218` with the ABI version word at `0x21C`. Services
preserve `s0..s11`, `sp`, `gp`, `tp`, and `t1..t6`. Calls may clobber `ra`, `t0`, and `a0..a7`.

| Entry | Signature | Purpose |
|---|---|---|
| `FW_WAIT` | `(addr, target)` | Wait for `*addr >= target` while retiring transfers, or drain all if `addr == 0` |
| `FW_ATOMIC` | `(addr, coord_niu, response)` | Post a 32-bit `+1` to a 16B-aligned counter, or blocking fetch-add into `response` |
| `FW_BCAST` | `(addr, size, rect_niu, sent, val)` | L1 multicast (`RECT_ALL` or rect) or barrier release (`size == 0`) |
| `FW_SEND` | `(coord, dst, src, size, flag, val)` | Queue a same-card NoC1 write with an optional ordered flag |
| `FW_DMA` | `(buf_ptr, off, local, size_rows, out, val, rect, pitch)` | 1D/2D DRAM/L1/Peer transfer (if `pitch != 0`, `size_rows = (rows << 20) \| size`) |
| `FW_EXCHANGE` | `(src, dst, size)` | Exchange worker L1 data with another card through ERISC |

## Build

Requires GNU Make 4.3+, Clang (RV32 + C++23), LLD, and `llvm-objcopy`.

```bash
export CCACHE_DISABLE=1
make -C fw -j5        # build all images and print SHA-256 digests
make -C fw verify     # cross-check Python/RV32 ABI, ELF budgets, and worker jump table
make -C fw size       # linked bytes and headroom
make -C fw asm        # write build/*.asm with demangled symbols
```
