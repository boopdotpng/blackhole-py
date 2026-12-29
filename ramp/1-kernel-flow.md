# how a kernel flows through Blackhole

A Blackhole P150 is a grid of Tensix cores connected to DRAM and each other by two networks on chip (NoCs). Each worker core has ~1.4 MB of local SRAM called **L1** and five tiny RISC-V processors—two for data movement (BRISC and NCRISC) and three to drive the compute engines (TRISC0–2). What happens between the NoC read into L1 and the NoC write back out?

If you've worked on a TPU, this part should look familiar. Inside each Tensix core we have a matrix unit (FPU), a vector unit (SFPU), and an accumulator they share called `dst`.

```text
           ┌─ unpack 0 → srcA ─┐
NoC → L1 ──┤                   ├→ FPU → dst → pack → L1 → NoC
           └─ unpack 1 → srcB ─┘         ↕
                                        SFPU
```

The nice thing about `dst` is that the SFPU can work on a matmul result without ever sending it back to L1. Either math engine can also run on its own. The packer can take the FPU result straight out, and unpacker 0 has a direct path to `dst` for vector math.

## tiles, faces, and rows

In Blackhole docs, *tile* can mean a node on the NoC, and in tt-metal it also means a 32×32 block of a tensor. Split that 32×32 block in half in each direction and you get four **16×16 faces**.

```text
      16 cols   16 cols
     ┌─────────┬─────────┐
     │    A    │    B    │ 16 rows
     ├─────────┼─────────┤
     │    C    │    D    │ 16 rows
     └─────────┴─────────┘
```

Say we want face A. Where's its second row in memory?

- **Row-major** (`ROW_MAJOR`) stores whole matrix rows, like NumPy. After the first 16 elements of A we have to skip 16 elements of B to get to the next row of A.
- **Tilized** (`TILED`) stores all of A, then B, then C, then D. The rows within A are still in order, so we can read all 256 elements in one shot.

In `tinybh` we work in faces. A 16×16 matrix takes just one face. We also support short faces of 1, 2, 4, or 8 rows, so a 1×64 vector is four 1×16 faces.

## why we tilize

The NoC can read a big contiguous chunk in either layout. The difference shows up **after the bytes land in L1**, when the unpacker has to assemble face A for the FPU.

A BF16 face is 512 bytes. On a P150, one worker [streaming large reads over the NoC](https://boopdotpng.github.io/tenstorrent-docs/noc/dram-core.html) can receive about 63 bytes/cycle. That's a face's worth of data every **8 cycles**.

| Layout in L1 | Work to unpack one BF16 face | [Measured cycles](https://boopdotpng.github.io/tenstorrent-docs/unpack-pack/unpack-band.html) |
| --- | --- | ---: |
| Tilized | One contiguous unpack | 4 |
| Row-major, wider than 16 columns | 16 row unpacks at about 2 cycles each | 33 |

By the time we've unpacked one face row by row, the NoC could have delivered four. A deeper circular buffer just buys us a little time before it fills up.

> Blackhole does have a hardware tilize mode. For BF16 it reads 32 elements per row, so we get alternating rows of A and B in the source registers. Matmul needs 16 consecutive rows of A. We'd still have to separate them.

For dense matrices, `Buffer.from_numpy(..., tilize=True)` handles the rearrangement and padding on the host. A single row or a matrix exactly 16 columns wide already has the same byte order either way.

## unpacking and block floating point

In `tinybh` we use TRISC0 to drive both unpackers. Unpacker 0 feeds `srcA` and can transpose a face on the way in. Unpacker 1 feeds `srcB`. Both convert formats as they read, which is particularly useful for Tensix's quantized **block floating point** formats.

In BFP8 and BFP4, the 16 numbers in a face row share one 8-bit exponent. The largest magnitude sets the scale for the row, so one outlier can cause its smaller neighbors to round to zero.

| Format | Bits per value | Bytes per 16×16 face |
| --- | --- | ---: |
| BF16 | 1 sign + 8 exponent + 7 fraction | 512 |
| BFP8 | 1 sign + 7 magnitude | 16 + 256 = 272 |
| BFP4 | 1 sign + 3 magnitude | 16 + 128 = 144 |

The extra 16 bytes hold the row exponents. We keep [BFP weights](../extra/bfp.py) in full, compressed faces all the way through DRAM, the NoC, and L1. The unpackers expand them as they fill the source registers.

## the FPU

How small a piece of a matrix can we actually compute on? A standard matmul step takes **8 rows** of the left face and the **entire** right face.

```text
dst[8×16] += srcB[8×16] @ srcA[16×16]
```

Yes, the left operand goes in `srcB`. Two steps cover the top and bottom halves of a 16×16 output face. For a longer dot product, we bring in the next 16 columns of the left matrix and 16 rows of the right and keep adding into the same `dst` rows. The FPU also does elementwise math on 8×16 blocks.

### fidelity and phases

There's a catch. The multiplier takes just 5 bits of the significand from `srcA` and 7 from `srcB` at a time. Think of long multiplication. We start with high × high, then we can add low × high, high × low, and finally low × low.

Each partial product takes one **phase** over the same inputs. **Fidelity** tells us how many phases to run. Here's what `tinybh` [picks by default](../tinybh/autogen/cfg.py) when both inputs have the same format.

| Inputs | Fidelity | Phases |
| --- | --- | ---: |
| BFP4 or FP8 (E4M3) | LoFi | 1 |
| BFP8 | HiFi2 | 2 |
| BF16 | HiFi3 | 3 |
| FP16 or TF32 | HiFi4 | 4 |

So a BF16 face pair takes 2 halves × 3 phases = **6 matmul steps**. Dropping to HiFi2 skips a cross product and saves a third of the FPU work. We read exactly the same bytes from DRAM.

## dst and the SFPU

We accumulate in FP32, but FP32 inputs going through `srcA` or `srcB` get truncated to TF32. Extra fidelity phases can't bring those bits back. For FP32 vector math, unpacker 0 can copy FP32 directly into `dst` with every bit intact.

The SFPU loads **32 values at a time** from `dst` into its vector registers, does math on them, and stores the result back. That's 8 groups of 32 per face. We can chain operations like adds, comparisons, and activations together before writing back to `dst`.

## packing and overlapping the work

The packer reads `dst`, converts to the output format, and writes to L1. It can even apply ReLU for free on the way out. For partial sums, `Pack_L1_Acc` adds to what's already in L1. That add uses the L1 format, so accumulating into BF16 loses precision compared with keeping the sum in FP32.

## the 5-RISC pipeline

To overlap data movement with compute, workers stage data in L1 circular buffers so the next chunk can arrive while the engines work on the current one. Here's how we split the work across the 5 RISCs in `tinybh`.

```text
BRISC         TRISC0       TRISC1       TRISC2       NCRISC
NoC read  →   unpack   →   FPU/SFPU  →  pack     →   NoC write
```

This is a **`tinybh` convention**. On Blackhole, any of the three TRISCs can issue instructions to any Tensix engine. Each TRISC can even program both NoCs. We give reads to BRISC and writes to NCRISC so the TRISCs can keep issuing unpack, math, and pack instructions in parallel.

Both `srcA` and `srcB` are **double buffered**. Each has two banks of 64×16 values, or four full faces per bank. While the FPU reads one bank, the unpacker can fill the other. The two inputs can switch banks independently, so we can keep one operand around and stream the other.

We can double buffer `dst` too. In FP32 it holds 512 rows of 16 values, or 32 full faces. When the loop allows it, `tinybh` splits that space into two halves of **16 FP32 faces each**. TRISC1 hands a finished half to TRISC2 and starts computing in the other. Before TRISC1 can reuse the first half, TRISC2 has to finish packing it. That's **`dst` half-sync**.

### can the FPU and SFPU run at the same time?

Yes. We normally issue both from TRISC1, but if we give them separate threads and independent work on opposite halves of `dst`, they can overlap completely. Imagine the SFPU applying SiLU to the previous matmul result while the FPU computes the next one.

In [a timing test on Blackhole](https://boopdotpng.github.io/tenstorrent-docs/overlap/epilogue.html), TRISC1 issued 128 cycles of matmul work and TRISC2 issued 130 cycles of SiLU work. Together they took **130 cycles**. Moving both to the same half of `dst` made them take turns accessing it, and the same test took **258 cycles**.

## staying in sync

Every time we pass data between two RISCs and reuse the storage, we need to send two messages.

```text
producer ─── ready, you can read it now ───→ consumer
producer ←── free, you can overwrite it ─── consumer
```

Here's how that same ready/free pattern shows up across the core in our usual schedule.

| What we're reusing | Producer | Consumer | How they communicate |
| --- | --- | --- | --- |
| Input slots in L1 | BRISC | TRISC0 | L1 counters |
| `srcA` and `srcB` banks | TRISC0 | TRISC1 | Hardware data-valid bits (`DValid`) |
| `dst` halves | TRISC1 | TRISC2 | Tensix semaphores (8 per core) |
| Output slots in L1 | TRISC2 | NCRISC | L1 counters |

With `@raw_kernel` (from `tinybh.raw`) you wire these handoffs explicitly. With `@bh.kernel` the compiler works out which ones you need (we'll see how in [ramp 4](4-lowering-to-5-riscvs.py)).

<details>
<summary>What about the other units on the Tensix block diagram?</summary>

The sync unit provides semaphores for handoffs like the one between math and pack. The scalar unit does arithmetic on thread registers, the configuration unit sets up the engines, and the miscellaneous unit updates address counters. There's also a mover for bulk copies within a core, which we don't use in this pipeline.

</details>

Next: [2-first-kernel.py](2-first-kernel.py) — writing all 5 RISCs (and all four handoffs above) by hand with `@raw_kernel`, then watching the DSL collapse it into a few lines.
