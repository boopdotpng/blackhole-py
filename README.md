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
from hw import isa

# store 42 to L1 0x20000 on one worker, from BRISC
code = struct.pack("<4I", isa.lui(rd=6, imm=0x20), isa.addi(rd=7, imm=42), isa.sw(rs1=6, rs2=7), isa.addi())
dev = Device(0)
dev.run({"brisc": code}, cores=[dev.workers[0]])
dev.synchronize()
print(struct.unpack("<I", dev.read_l1(dev.workers[0], 0x20000, 4)))
dev.close()
```

`Device.run` takes per-role code images (`brisc`, `ncrisc`, `trisc0`, `trisc1`, `trisc2`), packs them with
`fw.pack_kernel`, caches them in L1, and dispatches over the resident CP. For multi-packet command buffers
(waits, signals, timestamps, barriers, kernargs) build them with [`hcq.ComputeQueue`](hcq.py).
C kernels can be compiled with `fw.compile_kernel` (see [`test/kernels/noc_mcast.c`](test/kernels/noc_mcast.c)).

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

- [`fw/`](fw/) — resident RISC-V firmware: Command Processor (`cp.c`), DMA engines (`dma.c`), 5-RISC worker loop (`worker.c`), NoC/multicast helpers (`noc.c`), and the L1 layout / MMIO map (`hw.h`)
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
```
