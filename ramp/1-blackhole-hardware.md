## what is a core?

In [0](0-what-is-this-repo.md) I mentioned that we compile your kernel to code for 5 risc-v cores. I left out a fairly important detail. That's *per core*.

Blackhole is tenstorrent's AI accelerator. What tenstorrent calls a core (a tensix) is basically a small computer. It has 1.5 MiB of ram, 5 little 32 bit risc-v cpus, some hardware to do a ridiculous number of matrix multiplies, and 2 network interfaces. There are 140 of these on the p150a I'm using.

I'll call one of these computers a worker. Say we want to run `y = x @ w` (a matrix multiply, or matmul) on one worker. Where do we put `x` and `w`?

## L1

That 1.5 MiB is a chunk of fast memory on the chip (SRAM) called L1. If you've written cuda, the closest analogy is shared memory. You pick an address, put some data there, and it'll stay there until something overwrites it. There's no cache eviction. You can run a kernel, leave the result in L1, and have a completely different kernel use it later.

All 5 cpus on the worker see the same L1. If I write to address `0x20000` on two different workers I've written to two different places. This is pretty convenient, e.g. we can give every worker the exact same program and have them all use `0x20000` for scratch space.

Here's one worker. The 5 dark boxes are the cpus. For now just look at everything above L1. I've only drawn the connections to the left and right neighbors. There are also connections to the workers above and below.

![A Tensix at (4, 7). Its two routers connect to neighboring workers, each NIU can read and write L1, and five risc-v cores issue commands to the network and compute hardware.](assets/bh-tile-arch.svg)

Say I want to copy 512 bytes from my L1 to the worker to my right. I need to specify

- where in my L1 the 512 bytes are
- which worker I want to send them to (an x and y coordinate)
- where in *its* L1 to put them

One of the risc-v cores writes this information to a network interface unit (NIU) and tells it to go. The NIU reads the bytes from L1 and sends them over the network on chip (NoC). The other worker's NIU writes them into its L1. How much code does the other worker have to run to receive these bytes? 0.

This is also a pretty good way to corrupt whatever the other worker was doing. We have to agree on when that space is free and how the other worker finds out the data has arrived.

## where's the rest of the memory?

The card has 32 GiB of GDDR6 (DRAM). How do you read from it? Basically the same way you read from another worker. You send a request over the NoC and tell it where in your L1 you'd like the result.

![The 17 by 12 blackhole grid. DRAM ports occupy columns 0 and 9. A blue read response goes right then down to (4, 7), and an orange write goes up then left to D3.](assets/bh-grid-noc.svg)

This is the full chip, drawn using NoC0 coordinates. Find our worker at `(4, 7)`.

- There are 7 columns of tensixes on either side of the 2 middle columns, 10 rows each. We use the last 2 tensixes to launch kernels (CP) and move data (DMA), leaving `14 * 10 - 2 = 138` green squares. That's where the seemingly arbitrary number 138 in this repo comes from. The number of enabled columns [depends on the card](../tinybh/card.py).
- The purple squares in columns 0 and 9 are ports to the DRAM chips on the board. Every square labeled D2 gets you to the *same* 4 GiB. There are 8 banks, each with 3 ports.
- Your computer (the host) talks to the chip over PCIe. The yellow squares are ethernet tiles for talking to other cards. The CPUs down the middle are separate from the little risc-v cores inside each tensix. The grid shows all the hardware, including ports that may be disabled on your card.

There are actually 2 networks connecting all of these squares (hence the 2 NIUs). For a packet going to a single destination, NoC0 goes right then down. NoC1 goes up then left. Both wrap around at the edges. You can read and write on either one.

Follow the blue line. This is the **response** to a read. Our worker asked D2 at `(0, 4)` for some weights. The weights travel 4 hops to the right, then 3 down. The workers along the way don't have to do anything. Their routers just forward the packet. The orange line is us writing the output to D3 over NoC1.

A somewhat unintuitive consequence of this is that if you read from the worker immediately to your right on NoC0, your request takes 1 hop and the response takes 16 hops to get back to you. You might as well have read from any other worker in that row (assuming no other traffic).

## ok, how do you actually do a matmul?

Let's make `x` and `w` both 16x16 matrices of bf16s (2 bytes per number). So we've read 512 bytes of each into L1. We want to multiply each row of `x` by each column of `w` and sum the 16 products to get one number in `y`.

You could write a triple for loop on one of the risc-v cores to do this. This would be unbelievably slow.

Look at the bottom half of the [first diagram](assets/bh-tile-arch.svg). The 3 cpus labeled TRISC can queue up instructions for the hardware that actually does the math (the tensix coprocessor). One of those instructions, `MVMUL`, works on 128 of these dot products at once!

The matrix unit (FPU) can't read `x` and `w` from L1. It gets them from two small sets of registers, `SrcB` and `SrcA`, and adds the result into a third, `Dst`. Moving data from L1 into the registers is called unpacking. Going back to L1 is called packing. There's dedicated hardware for both.

Here's what each of the 5 programs does for our matmul.

| risc-v core | what it asks the hardware to do |
|---|---|
| BRISC | read `x` and `w` from DRAM into L1 |
| TRISC0 | unpack `x` from L1 into `SrcB` and `w` into `SrcA` |
| TRISC1 | clear `Dst`, then do `Dst += SrcB @ SrcA` |
| TRISC2 | pack `Dst` back into L1, converting the result to bf16 |
| NCRISC | write those 512 bytes from L1 to DRAM |

This is how we usually split up the work in tinybh. The names are a little unfortunate (yes, the left hand side of the matmul goes in B).

## why 16x16?

`MVMUL` takes 8 rows of `x` and all 16 columns of `w`. So we do the top half of the output, then the bottom half.

```
y[0:8,  :] += x[0:8,  :] @ w
y[8:16, :] += x[8:16, :] @ w
```

That's 2 instructions at the lowest precision. You can repeat these instructions with different subsets of the bits of the inputs to get more precision. Each pass is called a phase. More on this later.

This is why you'll see 16x16 everywhere in this repo. We call a 16x16 matrix a tile. Confusingly, tenstorrent also calls the little computer from above a tile, and in tt-metal a normal 32x32 tile consists of 4 16x16 *faces*. In tinybh `Tile[bf16]` is one face.

Say `x` is actually 16x4096. If we store it one row after the other (row major), each row is 8192 bytes. To get the first tile we take 32 bytes, skip 8160 bytes, take another 32 bytes, skip 8160 bytes, etc. We could read the whole thing into L1 and have the unpacker pick out those 16 rows one at a time (~33 cycles per tile). Or we could just store the 512 bytes we want next to each other in DRAM to begin with (~4 cycles to unpack). This is why [tensors](../tinybh/tensor.py) default to tiled storage.

## why 4x4?

Now let's make `w` 4096x16 so our output is still 16x16. We can leave `y` in `Dst` and do the exact same thing as above 256 times, each time taking the next 16 columns of `x` and the corresponding 16 rows of `w`.

This is a pretty bad matmul. We unpack 2 tiles, do 2 instructions worth of math at the lowest precision, then throw away both inputs. Also, while we can issue a new `MVMUL` every cycle, we have to wait 6 cycles to accumulate into the same 8 rows again. We only have 2 sets of 8 rows to alternate between.

What if we computed more of the output at once? Let's give the worker 64 rows of `x` and 64 columns of `w`. We still only look at 16 numbers along the dimension we're summing over at a time.

![Four tiles of x multiplied by four tiles of w. Each input is reused four times to update sixteen output tiles in Dst.](assets/bh-dst-geometry.svg)

We can fit 4 tiles at a time in each of `SrcB` and `SrcA`. So we can take a 64x16 slice of `x` and a 16x64 slice of `w` and multiply every tile on the left by every tile on the right. We've unpacked 8 tiles and done 16 tile matmuls. Each input gets used 4 times, and by the time we come back to the first 8 rows of `Dst` we've had 31 other instructions to do.

Additionally, `Dst` is 32 KiB. A 64x64 output with 32 bit floats takes up `64 * 64 * 4 = 16384` bytes, i.e. exactly half of `Dst`. So we can start on the next 64x64 output while we pack the last one.

That's basically where the `4x4` in [gemm_4x4](../examples/train_llama3.py) comes from. It computes 4x4 *tiles*, i.e. 4096 numbers.

## why do you need 5 cpus?

A 2 KiB DRAM read (4 bf16 tiles) takes ~480 cycles to come back on a p150a at 1.35 GHz. We just figured out how to do all the math for one step of our 4x4 matmul in as few as 32 cycles. If we wait for both reads, unpack, do the math, and then go issue the next reads, we're going to spend basically all of our time waiting on DRAM.

The nice thing about having 5 separate programs is that they can all be at different iterations of the same loop. While TRISC1 is doing the matmul, TRISC0 can be unpacking the next inputs, and BRISC can have a bunch more reads outstanding.

Where do you put the next inputs if you're still using the current ones?

- In L1 we just allocate the buffer twice. BRISC fills buffer 0, then 1, then 0, etc. Before writing to 0 again it has to know that TRISC0 is done reading it. We use a pair of counters to keep track of this. This is a circular buffer (CB) of depth 2.
- `SrcA` and `SrcB` each have 2 banks. The unpacker fills one while the FPU reads the other. Here the hardware actually keeps track of who owns each bank. If the math program forgets to give a bank back, the unpacker can sit there waiting for it forever.
- For `Dst` we can alternate between the 2 halves as described above. TRISC1 and TRISC2 use little hardware counters (semaphores) to tell each other when they're done with a half.

There's a fun subtlety here. When is BRISC allowed to overwrite the first copy of `x` in L1? As soon as the unpacker has finished reading it. The matmul using that `x` doesn't even have to have *started* yet.

## what does this look like in tinybh?

Here's a whole single worker kernel for `(64, 128) @ (128, 64)`. The dimension we're summing over (usually called K) is 128, so we go around the loop 8 times. I've put those 8 groups on the outside of both input buffers so we can load 4 consecutive tiles of each per iteration.

```python
from tinybh import Tile, bf16, f32, full, kernel, load, loop, mm, output

@kernel(cores=1)
def matmul(x: Tile[bf16, 8, 4], w: Tile[bf16, 8, 4]):
  acc = full(Tile[f32, 4, 4], 0.)
  for k in loop(8):
    left = load(x[k], stages=2)
    right = load(w[k], stages=2)
    acc += mm(left, right, phases=2)
  y = output(Tile[bf16, 4, 4])
  y[...] = acc
  return y

matmul.compile()
```

`x[k, i]` is the tile in row `i`, column `k` of the original matrix. `w[k, j]` is the tile in row `k`, column `j`. So the one `mm` line does `acc[i, j] += x[k, i] @ w[k, j]` for all 16 pairs of `i, j`.

`stages=2` gives us the 2 L1 buffers. `acc` lives in `Dst` for the entire loop. `y[...] = acc` packs the result to L1 and writes it out to DRAM. You can run the above without a card. It just compiles the 5 programs.

## what about the other 137 workers?

Say we have a 128x128 output. Let's give each of 4 workers a 64x64 piece of it.

![Four neighboring workers each compute a 64x64 block of y. The left two send x to the right on NoC0 and the bottom two send w up on NoC1.](assets/bh-share.svg)

Workers 0 and 1 need the exact same `x`. If you've written GPU kernels you might be hoping the second read hits in L2. There's no shared L2 cache for these reads on blackhole. If both workers ask DRAM for the same data we'll read it twice.

But we already know how to write into another worker's L1. So have worker 0 read its half of `x` once and send it to worker 1. Similarly worker 2 can read its half of `w` and send it up to worker 0. Do the same thing for the other row and column and we've cut the amount we read from DRAM in half. The NoC can even send the same write to an entire rectangle of workers (multicast), so we can do this for a whole row or column.

This is what `route=row` and `route=col` are doing in [the actual llama matmul](../examples/train_llama3.py). One worker reads a chunk of the input from DRAM and multicasts it across a row on NoC0. We do the same thing for the weights down a column on NoC1. We still have to make sure *everyone* is done with their old copy before we overwrite it.

## what if you want to do something other than a matmul?

Say we want `silu(x @ w)`, i.e. we want to apply `f(t) = t / (1 + exp(-t))` to every number in the output. We just spent all this effort getting the result into `Dst`. It would be pretty annoying to have to write it out to DRAM and read it back in to do the silu.

There's another piece of hardware attached to `Dst` called the SFPU. It's a vector processor with 8 registers (`LReg0` through `LReg7`), each holding 32 numbers. You can load 32 numbers out of `Dst`, do some math on them, and write them back. So you can do the silu right there before you pack.

For a slightly more involved example look at `moe_up` in [inkling.py](../examples/inkling.py). We do 2 matmuls with the same input and different weights. We can keep the input in `SrcB`, swap out the weights in `SrcA`, and have the SFPU combine the two results in `Dst` before writing anything back to L1.

You can also unpack straight from L1 into `Dst` and use the SFPU without ever touching the matrix unit. E.g. in [rmsnorm_fwd](../examples/train_llama3.py) we square the inputs, sum them across each row and compute a scale using a reciprocal square root. We can keep the inputs in f32 the whole time. Why does it matter how we get them into `Dst`?

## how many bits are in a float?

Say we have an f32 in L1 and want to get it into an f32 register in `Dst`. There are a few ways to do this.

![Unpacking 1.0001220703125 directly to Dst preserves the number. Copying it through SrcA drops the bit in position 13 and gives us 1.0.](assets/bh-precision-edges.svg)

We lost bits doing a copy! `SrcA` and `SrcB` are both 19 bits wide (1 sign bit, 8 exponent bits and 10 fraction bits). An f32 has 23 fraction bits. Going through `SrcA` in TF32 mode truncates the bottom 13. The number above is `1 + 2**-13`.

Even for bf16 inputs, which fit just fine in 19 bits, what does `bf16 @ bf16` accumulating into f32 mean? Here's one dot product of length 16, with every element of `x` set to `1 + 2**-7` and every element of `w` set to `1 + 2**-5`. We're looking at the value in `Dst` before packing.

| phases | result |
|---|---:|
| 1 (LoFi) | 16 |
| 2 (HiFi2) | 16.5 |
| 3 (HiFi3) | 16.625 |
| 4 (HiFi4) | 16.62890625 |

The multiplier only looks at a few bits of each input per instruction. Try expanding `16 * (1 + 2**-7) * (1 + 2**-5)` by hand. The 4 terms are `16`, `0.5`, `0.125` and `0.00390625`. In this example each phase adds in one more of those terms. All 4 answers have the exact same input and output dtypes. The little kernel above explicitly picks the second one.

This is part of what I was getting at in [0](0-what-is-this-repo.md). If an LLM changes `phases=3` to `phases=1` and your matmul gets 3x faster, did it write a better kernel? You need to know what precision you asked for in the first place. This is why [tinybh/spec](../tinybh/spec/precision.py) cares about both the instructions and how you got the data into them.

## some numbers and weird things you can run into

I'd skip this on a first read. The timings below are from microbenchmarks on a p150a at 1.35 GHz. A cycle is ~0.74 ns.

<details>
<summary>how fast should my matmul be?</summary>

One `MVMUL` does `8 * 16 * 16` multiplies and as many adds at LoFi. At one instruction per cycle on all 138 workers that's `4096 * 138 * 1.35e9`, or ~763 TFLOP/s. For HiFi2 we do twice as many instructions for the same matmul, so divide by 2.

Here are some numbers from an earlier 4096x4096x4096 matmul benchmark using the tinygrad backend. These count all the 64x64 blocks computed across the grid, including padding (~1% extra work).

| inputs | phases | peak TFLOP/s | measured TFLOP/s |
|---|---:|---:|---:|
| bfp4 weights | 1 | 763.1 | 721.3 |
| fp8 | 1 | 763.1 | 654.6 |
| bfp8 weights | 2 | 381.5 | 358.6 |
| bf16 | 2 | 381.5 | 337.5 |
| bf16 | 3 | 254.4 | 238.7 |

Two easy ways to get this wrong

- Do all the phases for one 8x16 block before moving to the next one. You're immediately reading the same accumulator you just wrote. Instead do phase 0 for all 32 blocks, then phase 1 for all 32 blocks, etc.
- Insist on 4x4 even if this leaves most of the chip idle. E.g. for a 16x1024 output with K=8192, a 1x4 kernel on 16 workers took 54 µs. Using 1x1 blocks and splitting K between workers took 28.7 µs on 130 workers, including combining the partial sums. We're mostly waiting on weights at this point.

</details>

<details>
<summary>how fast can you move data?</summary>

| operation | cycles |
|---|---:|
| one way L1 to L1 write | ~32 + 9 per hop |
| 64 byte read from another worker, same column / same row / neither | ~159 / 199 / 309 |
| DRAM read, 64 bytes / 2 KiB / 4 KiB / 16 KiB | ~429 / 480 / 529 / 789 |
| DRAM write acknowledgement, same sizes | ~319 / 359 / 389 / 609 |

The DRAM controller acknowledges writes early. These are round trip times unless specified otherwise.

A single NoC link can move ~63 bytes/cycle. At 60 bytes/cycle and 529 cycles per 4 KiB read you need ~31 KiB of reads in flight, i.e. 8 requests, to keep it busy. One DRAM bank tops out at ~47 bytes/cycle even if you use all 3 ports. You'll need to read from multiple banks.

A few reasons you might get substantially less than that

- Small reads. Reading a 16x16 f32 tile from one DRAM bank in 16 separate 64 byte pieces took ~191–290 cycles per tile vs ~21 for one contiguous read. These numbers are averaged over a stream of reads.
- Competing for a link. Routers take turns forwarding whole packets. Two streams of 16 KiB and 4 KiB packets sharing a link got 48 and 12 bytes/cycle respectively.
- Picking the wrong NoC. Look at the [grid](assets/bh-grid-noc.svg) and imagine all the DRAM read responses going vertically first. Almost all of that traffic has to go through just 2 columns! In an 88 worker read benchmark NoC0 got 350 bytes/cycle across the chip (~470 GB/s), NoC1 got 163 and splitting the reads evenly got 276. Writes on NoC1 start in the workers' own columns and got 338 bytes/cycle.
- Concurrent streams to the same DRAM bank a multiple of 128 KiB apart can conflict. Try staggering them by a few hundred bytes.

For DRAM to L1 reads you need `src % 64 == dst % 64`. For L1 to DRAM and L1 to L1 writes you need `src % 16 == dst % 16`. This matters for correctness too. See the staging copies in [worker.cpp](../fw/src/worker.cpp).

</details>

<details>
<summary>what exactly am I waiting on?</summary>

There are a bunch of different meanings of "done" here.

| where | what has to happen before you reuse the memory |
|---|---|
| input CB in L1 | the read has landed and the unpacker has finished reading that slot |
| `SrcA` or `SrcB` | math releases the bank by clearing its valid bit (`clear_dvalid` on the last use) |
| `Dst` | all users of those rows, including the packer, have finished with them |
| output CB in L1 | the NIU has finished reading the bytes to send |
| another worker's L1 | the other worker has told you it's done with the previous contents |

Issuing the last pack instruction (`PACR`) doesn't mean the result is visible to the NIU. In one test this took another ~104–121 cycles. Similarly, waiting for all of *my* NoC writes to finish tells me nothing about your writes into my L1. For a multicast we need both directions of communication. The receivers tell the sender when their buffers are free, then the sender sends the data followed by an ordered arrival flag.

This is a lot of what [sync.py](../tinybh/kernel/sync.py) and [protocol.py](../tinybh/kernel/protocol.py) are for. A missing wait can give you garbage. An extra wait for something that never happens can hang the card.

</details>

<details>
<summary>tile sizes, register sizes and precision</summary>

| format | bytes per 16x16 tile in L1 |
|---|---:|
| f32 / i32 | 1024 |
| bf16 / f16 | 512 |
| fp8 | 256 |
| bfp8 | 272 |
| bfp4 | 144 |

The extra 16 bytes in the block floating point formats are one shared exponent per row. We also have `Row[bf16]` for 1x16 and `Tile[bf16](rows=8)` for 8x16 (2 and 4 work too). Unpacking fewer rows leaves the other rows alone, so be careful if you were expecting zeros.

- Each source bank is 64x16. Each half of `Dst` fits 16 f32 tiles or 32 bf16 tiles. Physically an f32 row is split between two 16 bit rows. Unpacking bf16 directly to `Dst` and reading it back as f32 can give you whatever was previously in the low 16 bits.
- `ZEROACC` clears row valid bits. The FPU treats invalid rows as zero. You can't rely on an SFPU load from those rows giving you zeros.
- Even with 4 phases and f32 accumulation, try dotting `[1, -1, 2**-12, 0, ...]` with all ones. You get 0. The FPU groups products in eights and aligns them to the largest product in each group with 10 fractional bits. The small term is gone before the big ones cancel.
- Storing f32 from the SFPU to bf16 `Dst` truncates. Packing f32 `Dst` to bf16 with rounding enabled rounds ties away from zero. If you also ask the packer to add to the bf16 already in L1 (`l1_acc`), you round again on the add, this time ties to even.
- `SFPSTORE` followed immediately by `MVMUL` accumulating into the same rows can read stale data. The reverse direction has a hardware wait. The compiler has to know the difference.

For a longer example see [intro to kernel writing on blackhole](https://anuraagw.me/blog/blackhole-kernel-example). For the rounding details see [the precision model](../lean/Blackhole/Precision.lean) and [the code that emits the tensix instructions](../tinybh/kernel/tensix.py).

</details>

So how do we actually get 5 programs onto each of 138 workers and tell them to start? [2-firmware-and-runtime.md](2-firmware-and-runtime.md)
