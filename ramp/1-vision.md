# the overall plan

It started with [this video](https://www.youtube.com/watch?v=Ol485J8biQM) or a twitter post about tenstorrent, I can't remember. I needed a new project to work on. 

This repository has gone through a lot of iterations, each with the goal of making it easier to write really fast kernels and eventually write a functioning, merge-able tenstorrent backend in tinygrad. Nothing in Tenstorrent's software stack would have let me write a tinygrad backend that was actually mergeable.

Their software stack is insanely fragmented: there are like 15 repos that all overlap (`tt-metal`, `ttnn`, `tt-llk`, `tt-umd`, `tt-mlir`, `tt-xla`, `tt-lang`, `sfpi`, etc.), and none of it adds up to a maintainable compiler or general-purpose framework you can actually use to train things fast. It's also not accessible on macOS and has stricter host/hardware requirements than the card actually needs. So this repo drops everything above `tt-kmd` and builds directly on the hardware.

The problem with building directly on the hardware is that the programming model Blackhole gives you out of the box is not really very usable or easy to understand. To write a kernel manually you have to write 5 individual programs that stay in sync using semaphores, choose what operations happen on each core, keep track of config writes and config state that multiple cores have modified, manage register allocation/pressure, manually configure MOPs, Replay buffers, and niche unpacker registers, etc. It's way too low level to emit directly in a tinygrad renderer. It's as if AMD exposed a level below RDNA/CDNA. You can write a compiler to simplify this, but I don't think it belongs in tinygrad. 

To put numbers on it, here's the simplest rmsnorm I can write (one tile per core, no loop) next to tinygrad's rmsnorm on AMD (RDNA3):

| | blackhole | amd |
|---|---|---|
| what you write | 13 instructions, 1 stream | 1 line of tinygrad |
| programs | 5 (one per core) | 2 kernels, 1 stream each |
| machine instructions | 673 (2.7 KB) | 473 (2.9 KB) |
| sync | 23 sync instructions + 12 CB ops, placed across cores | 34 `s_waitcnt`/`s_barrier`, inserted by the compiler |
| config writes | 46, shared between cores | 0 |

The size is about the same. What's different is that after splitting your 13 instructions across 5 cores, 32 of the 45 per-core IR ops are bookkeeping (circular buffers, stalls, semaphores, dst bank flips) that have to agree across 5 programs. Imagine if AMD made you write the load unit, the VALU and the store unit as separate programs that hand off registers with semaphores, set data formats through shared mode registers, and gave the VALU no loop instructions. That's the tenstorrent programming model.

And that's only inside one core. Around it:
- everything is in awkward tile shapes. the FPU works on 32x32 tiles made of 16x16 faces, Dst (the accumulator register file) is 8x16, and tensors live in DRAM face-tiled, so every buffer is padded and every index goes through the tile layout.
- you shard every op across up to 140 cores by hand: who owns which rows, who multicasts activations down a column, who reduces the K-split partials.
- you read interleaved tensors from 8 DRAM banks (3 ports each) yourself. pages rotate across banks, and if you put too many readers in one column or forget to rotate ports, bandwidth halves.

Early on, when writing kernels in old versions of the repo (you can go rewind in git and see the multiple iterations), I crashed the chip hundreds of times, missed syncs that caused invalid outputs, issued bad noc transactions that crashed a device, and hit countless other bugs that were impossible to diagnose (a crash gave you almost zero signal about what broke).

## the compiler

Until late November 2026, my plan was to write the entire compiler in tinygrad using OPS.INS and their graph rewrite rules. Sync instructions would be injected at edges between two different memory spaces, the linearizer would lower 5 different instruction streams (1 per core), unpacks would be inserted between an l1 and fpu boundary, etc... Kind of like a weird mix between RDNA and x86 assembly. Eventually I decided that merging a 4000-line blackhole-specific compiler / instruction lowerer would not go well.

Instead, I started looking at TPUs in more detail, specifically Google's TPU v7x, and realized there were a lot of parallels to blackhole. This repo is the final iteration of a compiler that automates all the difficult parts of writing a blackhole kernel: you describe a compute "schedule" (the actual compute operations) in TPU-like python instructions, and it turns that into 5 individual risc-v programs with all the syncs, config words, noc writes, etc. A Tensix tile is basically a small TPU core: DMA engines, a scratchpad (L1), a matrix unit (FPU) and a vector unit (SFPU), all fed from one instruction stream. On a TPU, libtpu's backend takes that stream and handles the sync, delays and buffering. Here, the compiler in `tinybh/compiler` does that job:

| TPU (LLO) | tinybh |
|---|---|
| `dma.hbm_to_vmem` / `dma.vmem_to_hbm` | `dma_read` / `dma_write` |
| `vld` / `vst` | `load` / `store` (unpack / pack) |
| `vmatmul` | `mvmul` / `mvmul_tile` |
| VPU ops | `+`, `*`, `rsqrt`, `sum`, ... on Dst |
| `vsyncadd` / `vwait` | `sync_add` / `wait` |
| buffering level | `l1(..., depth=2)` |

You write one stream, like the rmsnorm in the README. The compiler picks which core runs each instruction, inserts every circular buffer op, semaphore and stall, tracks config state, allocates Dst, and emits MOPs. In the rmsnorm, that's 13 ops in and 5 programs out. Later in the ramp, we'll read the generated RISC-V assembly for a simple kernel to see every sync the compiler adds. You can also skip the python DSL and build the IR directly with `ir.Kernel`; the two produce identical binaries.

## the tinygrad side

tinygrad's default lowering (linearize into one loop nest per kernel, upcast, local memory) is built around GPUs, and it doesn't map well onto this chip. Instead, I have a tinygrad branch with a UIR representation (mostly correct) that sits where HLO sits in XLA. tinygrad's graph lowers to UIR with our own passes: tiling, sharding across cores, picking DRAM layouts, and deciding what stays resident in L1. From there, UIR to this IR is mostly a one-to-one mapping: a copy from DRAM to L1 is a `dma_read`, a `wmma` is an `mvmul`, a `range` is a `loop`. The hard part is the graph compiler before that: getting from the base `Tensor` uop expression to tilized buffers and a schedule that can actually lower to tenstorrent ops.

So the split is:
- tinygrad decides *what* each core does: tile shapes, sharding, DRAM bank placement, and fusion.
- tinybh decides *how* a core does it: five programs, sync, config, registers, and MOPs.

The tinygrad backend stays small and looks like the other backends, and the blackhole-specific compiler lives here. Emitting raw RDNA from a graph is reasonable; emitting 5 risc-v binaries that have to stay in sync for one tenstorrent program is not.
