# blackhole-py

Bare-metal firmware and host runtime for Tenstorrent Blackhole: boot the cards, move data, and launch 5-core
(`BRISC`, `NCRISC`, `TRISC0–2`) programs through a resident Command Processor. Talks directly to `/dev/tenstorrent`
(Linux) or DriverKit (macOS) over PCIe/DMA/NoC.

No TTRV, no TTNN, no tt-metal. Programs are raw RV32IM + Tensix machine code; the `BHTPU` assembler
([`docs/bhtpu_isa.md`](docs/bhtpu_isa.md)) will sit on top of this.

---

## Planned: `BHTPU` assembler

[`docs/bhtpu_isa.md`](docs/bhtpu_isa.md) specifies a small TPU-v7-style virtual ISA. You write one sequential
`.bhtpu` program and a light Python assembler projects it into the five per-RISC binaries that `Device.run` launches.
It slots in between this runtime and a future compiler (the tinygrad `tt` UIR).

- **One stream, five cores.** The scalar ops (`s0..s15`, `loop`/`if`) are copied onto every core that needs them.
  The instruction class decides the core:
  - `dma.*` runs on BRISC/NCRISC (NoC0/NoC1);
  - `upk.*` runs on TRISC0 (L1 → SrcA/SrcB/Dst);
  - `fpu.*` and `sfp.tile { ... }` run on TRISC1 (FPU `MVMUL`/elementwise and SFPU);
  - `pack` runs on TRISC2 (Dst → L1).
- **TPU-like state.** Dst is 64 FP32 `8×16` faces (`d0..d63`), the SFPU has registers `l0..l15`, and there are
  32 monotonic sync flags (`sf0..sf31`) stored in L1. `wait`/`sync.add` work the same way as TPU `vwait`/`vsyncadd`.
- **No compiler magic.** The author (or a later compiler) chooses double-buffering, the L1 layout, Src bank reuse,
  and SFPU register allocation. The assembler only handles the mechanical parts:
  - cross-core interlocks (`STALLWAIT`/`SEMWAIT`, Dst bank flips, config waits);
  - `MOP`/`REPLAY` emission and `SFPLOADMACRO` folding;
  - `SFPNOP` hazard padding using [`hw/sfpu_lat.py`](hw/sfpu_lat.py);
  - NoC routing and DRAM port rotation.
- **Layout contract.** Activations use `8×16` faces and weights use `16×16` faces. Padding contents are
  don't-care. Only the tail face of a reduce or contract axis gets masked.

---

## Launching a program

```python
import struct
from device import Device
from compiler import isa

# store 42 to L1 0x20000 on one worker, from BRISC
code = struct.pack("<4I", isa.lui(rd=6, imm=0x20), isa.addi(rd=7, imm=42), isa.sw(rs1=6, rs2=7), isa.addi())
dev = Device(0)
dev.run({"brisc": code}, cores=[dev.workers[0]])
dev.synchronize()
print(struct.unpack("<I", dev.read_l1(dev.workers[0], 0x20000, 4)))
dev.close()
```

`Device.run(images, args, cores)` takes per-role code (`brisc`, `ncrisc`, `trisc0`, `trisc1`, `trisc2`) and
up to 128 bytes of args. It packs the code with `fw.pack_kernel` and uploads each bundle once to DRAM.
The command processor (CP) fetches missing code and multicasts it into worker L1. It can stage the next
program while workers execute the previous one if the code ranges fit. For multi-packet command buffers (waits, signals, timestamps, barriers,
kernargs), use [`hcq.ComputeQueue`](hcq.py). To compile C kernels, use `fw.compile_kernel`
(see [`test/kernels/abi.c`](test/kernels/abi.c)).

### Kernel ABI

- Every worker core receives the same program. Each RISC is entered at its role's offset with `a0` = the
  dispatch slot, and the kernel args are at `a0 + 0`.
- The kernel may clobber every register. It returns by falling off the end of its code into `fw.RET_STUB`.
- Before returning, the kernel must complete all of its NoC transactions (sent and acked).
- The firmware does not drain the NoC, and it resets Tensix and sync state only at boot.
- Core info is read-only at fixed L1 addresses, written once by BRISC at boot: `CORE_X`, `CORE_Y`,
  `CORE_ID` (dense, `0..NUM_WORKERS-1`), `CORE_NOC`, `GRID_X`, `GRID_Y`, `NUM_WORKERS`, `NUM_DRAM_BANKS`.

### Worker L1 map ([`fw/hw.h`](fw/hw.h))

```
0x00000  jal → firmware
0x00010  core info (8 × u32, written by BRISC at boot)
0x00030  NCRISC_GO, WORK_READY, STEP_EPOCH
0x00040  dispatch slot 0 ┐ 192 B each: args[128] | pc[5] | cache epoch
0x00100  dispatch slot 1 ┘ the CP fills the next slot while the current launch runs
0x001C0  column completion counter (full-grid launches)
0x00200  resident firmware (one image for all 5 RISCs, 1.43 KiB)
0x00800  worker executable code area
0x08000  kernel data start
0x180000 end of worker L1 (exclusive)
```

Use `dev.kernel_data_base` for the first byte available for CBs and other persistent kernel data.
Each worker has 30 KiB for packed executable code and 1504 KiB for kernel data.

### Launch cost

`python3 test/bench_launch.py` on a P150 with all 138 workers:

| | per launch |
|---|---|
| back-to-back no-op kernels in one command buffer | ~1.0 µs |
| `run` + `synchronize` round trip from the host | ~7 µs |
| back-to-back with a new 4 KiB program every launch | ~2.6 µs |

---

## Requirements

- Linux with `/dev/tenstorrent` (IOMMU enabled) or macOS with `macos/ttgpu-dext`
- Python 3, `numpy`
- `clang`, `lld`, and `llvm-objcopy` with RISC-V target support (for `fw/`)

If a card hangs after an aborted workload, reset attached cards with:

```sh
python3 smi.py -r
```

---

## Layout

- [`fw/`](fw/) — resident RISC-V firmware: command processor (`cp.c`), DMA engines (`dma.c`), worker dispatch loop (`worker.c`, `call.S`), NoC helpers (`noc.c`), and the L1 layout / MMIO map (`hw.h`)
- [`hw/`](hw/) — Blackhole RV32IM + Tensix instruction encodings (`isa.py`), Tensix config fields (`cfg.py`), and measured SFPU latency/hazard model (`sfpu_lat.py`)
- [`device.py`](device.py) — card bring-up, DRAM/host buffers, DMA, `FaceBuffer`, and kernel launch
- [`hcq.py`](hcq.py) — HCQ2 command queue builder for the CP
- [`pci.py`](pci.py), [`pci_linux.py`](pci_linux.py), [`pci_macos.py`](pci_macos.py) — PCIe/TLB/DMA access
- [`smi.py`](smi.py) — telemetry and reset
- [`docs/`](docs/) — Blackhole hardware reference (`index.html`) and the `BHTPU` ISA spec

---

## Tests

```sh
python3 -m pytest -q test           # firmware builds, program packing, CP packet encoding
BH_HW=1 python3 -m pytest -q test   # hardware tests on both P150 cards (BH_DEVICE=N for one)
python3 test/bench_launch.py        # launch latency / throughput
```
