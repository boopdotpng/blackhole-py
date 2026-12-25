# what is a blackhole chip?

There are a lot of resources available to understand how kernels run on blackhole, including:

- [intro to kernel writing on blackhole](https://anuraagw.me/blog/blackhole-kernel-example)
- [tt-isa-documentation](https://github.com/tenstorrent/tt-isa-documentation)
- tt-metal and tenstorrent's other code repos
- reading the compiler in this repo yourself

Here is the shortest mental model needed for the rest of this repo.

A Blackhole chip (e.g. P150A) is a 2D grid of **140 Tensix cores** (14×10; we reserve 2 for command dispatch and DMA, leaving **138 workers**), **8 GDDR6 DRAM banks** (32 GiB), PCIe, and Ethernet tiles (`ERISC`) for 400G card-to-card links.

Every Tensix worker is a small computer with **1.5 MiB of flat, software-managed L1 SRAM** (no hardware cache—data stays until overwritten), **2 network interfaces (NIUs)**, a **matrix/vector compute engine**, and **5 tiny 32-bit RISC-V cores** sharing that L1. Everything on a worker splits across those 5 cores:

## data movement: BRISC and NCRISC

Every tile on the grid sits on two 2D torus networks: **NoC0** (right, then down) and **NoC1** (up, then left).

- **BRISC** and **NCRISC** program the two NIUs to move bytes between L1 and anywhere else on the grid. Neither core is hardwired to reads or writes—by convention here **BRISC** handles reads (NoC0) and **NCRISC** handles writes (NoC1), though **NCRISC** also issues reads in certain multicast configurations.
- **One-sided transfers**: You give an NIU `(src, dst, size, dst_xy)` to read/write DRAM, write directly into another worker's L1, or multicast to a rectangle of workers. The receiver runs zero code, so both sides must synchronize (atomic increments / credits) before reading or reusing buffers.
- **DRAM & Ethernet**: The 8 DRAM banks (3 ports each) hit ~500 GB/s only with large contiguous bursts across multiple banks in flight; small strided transfers kill throughput. `ERISC` tiles stream L1/DRAM directly between cards without going through the host.

## compute: TRISC0, TRISC1, and TRISC2

The other three RISCs don't do tensor math themselves—they push instructions into the Tensix hardware pipeline:

```text
L1 -> Unpack -> SrcA/SrcB -> FPU -> Dst -> Pack -> L1
     (TRISC0)              (TRISC1)  ^   (TRISC2)
                                     v
                              SFPU (TRISC1/2)
```

- **TRISC0 (Unpack)**: Streams tiles from L1 into double-buffered `SrcA`/`SrcB` banks (up to **4 faces** each), or straight into `Dst`.
- **TRISC1 (Math — FPU & SFPU)**:
  - **FPU**: Matrix engine running `Dst += SrcB @ SrcA` and elementwise ops across **1–4 fidelity phases** (trading throughput for mantissa precision).
  - **Dst**: Accumulator register file split into 2 ping-pong halves (**16 f32** or **32 bf16** faces per half) so math writes one half while pack drains the other.
  - **SFPU** (also runnable on **TRISC2**): 32-lane FP32/INT32 SIMD unit with **8 vector registers (`L0..L7`)** talking directly to `Dst`—used for nonlinearities (`exp`, `rsqrt`, `silu`), reductions, and full FP32 math.
- **TRISC2 (Pack)**: Converts/rounds `Dst` back to L1 (optionally accumulating into L1 or untileizing to row-major).

## why 16×16 tiles exist (row-major vs. tilized)

The entire compute pipeline (`Unpack`, `SrcA/B`, `FPU`, `Dst`, `Pack`) operates on 16-wide rows and **`16×16` tiles** (faces) because the FPU's `MVMUL` is natively `16×16`. (Tenstorrent's stack bundles 4 of these into `32×32`; this repo uses `16×16` directly.)

- **What tilized actually is**: In row-major `(M, N)`, row 0 and row 1 of the same `16×16` block sit `N` elements apart in memory. **Tilized** reshapes `(M, N)` into `(M/16, N/16, 16, 16)`: the matrix is cut into a grid of `16×16` tiles, with all 256 elements of each tile stored contiguously (row-major inside each tile).
- **Shorter slices**: You *can* unpack and compute on `1, 2, 4, or 8 × 16` slices (common in decode / small batches), but `MVMUL` is still `16×16` hardware—anything under 16 rows just wastes FPU compute.
- **The row-major vs. tilized dilemma**: Compute wants contiguous `16×16` tiles, not row-major rows. Keeping tensors **row-major** forces a bad trade:
  1. Reading a `16×16` tile out of a row-major tensor over the NoC means 16 tiny strided reads, which destroys DRAM/NoC bandwidth; **or**
  2. Reading wider contiguous row-major strips into L1 means rearranging data in L1 or using hardware unpacker tilize—both slower than just keeping it tilized.
- Storing tensors **tilized** lets `BRISC`/`NCRISC` stream big contiguous bursts and lets `TRISC0` unpack straight at full speed. Only tilize/untilize at the boundaries if you have to.

## blackhole quirks & features

- **Five async cores**: `BRISC`, `NCRISC`, `TRISC0`, `TRISC1`, `TRISC2` run independently with deep hardware queues. Missing a wait silently gives garbage; an extra wait hangs the chip.
- **Persistent L1 across kernels**: No cache eviction—you can pin weights, activations, or KV state in worker L1 across kernel launches.
- **Hardware multicast & peer L1 writes**: One worker can read from DRAM and blast a copy to a rectangle of workers in a single NoC op, or write straight into another worker's L1.
- **Native `bfp8` / `bfp4`**: Unpack/pack natively decode/encode block floating point—one shared 8-bit exponent per 16-element row (`272 B` / `144 B` per `16×16` tile vs `512 B` for `bf16`).
- **Hardware `MOP` / `REPLAY` loops**: The Tensix coprocessor replays stored instruction sequences in hardware so the slow RV32 TRISCs don't bottleneck issue rate.
- **Asymmetric `SrcA` vs `SrcB`**: `SrcA` supports hardware transpose on unpack (`TRISC0`); `SrcB` does not (1-face transpose needs `TRNSPSRCB` on `TRISC1`).
- **NoC alignment & torus wrap**: DRAM→L1 reads require `src % 64 == dst % 64` (writes/L1→L1 need `% 16`). Because the toruses are unidirectional, reading from a neighbor 1 hop away on NoC0 sends the response 16 hops around the ring.
- **FPU fidelity & mantissa grouping**: `MVMUL` groups products in eights with limited fractional bits; even with 4 fidelity phases and `f32` `Dst`, tiny terms can drop out before large ones cancel.
- **Split-precision, statically-indexed `Dst`**: An `f32` row physically spans two 16-bit rows (unpacking `bf16` to `Dst` and reading `f32` leaks stale low bits), and `SFPLOAD`/`SFPSTORE` require compile-time constant `Dst` offsets.
- **Path-dependent rounding**: `SFPSTORE` to `bf16` `Dst` truncates; packing `f32` `Dst` to `bf16` rounds ties away from zero; `l1_acc` rounds again ties-to-even.
- **Sneaky hazards**: `ZEROACC` clears valid bits rather than zeroing SRAM (FPU sees 0, SFPU reads stale data); `SFPSTORE`→`MVMUL` on the same rows needs an explicit wait; `PACR` completes long before bytes are visible to the NIU.
- **ARC throttle word (`0x10`)**: Board firmware can overwrite L1 address `0x10` on every Tensix mid-kernel under power/thermal throttling.

Next: [2-firmware-and-runtime.md](2-firmware-and-runtime.md)
