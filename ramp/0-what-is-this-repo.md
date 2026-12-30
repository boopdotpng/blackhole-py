# what is this repo? 

Give `AGENTS.md` a read quickly, then come back here. The main thesis is that instead of building a full-fledged model compiler for tenstorrent cards, the LLM becomes the compiler, essentially taking on the role of tinygrad's graph compiler / PatternMatchers, before the flattened UOp list hits the Renderer for the particular backend. Developing that for tenstorrent was quite difficult and required a lot of hacks and questionable code—tinygrad's model doesn't work quite as well for blackhole... Convs with weird strides and DRAM read patterns broke the NoC's performance constraint (requiring contiguous reads), massively hurting performance. Getting models of any complexity to run straight from a Tensor graph wasn't in my capacity to do (or maybe I'm not smart enough, I'm not sure).

A week ago, geohot wrote

> but the software side of tinygrad has to be seriously reconsidered. It’s not just going to fall, it’s going to 0.

which I took to mean, "the LLM writes all the kernels, and you provide a really fast, really good "runtime" or "harness" for hillclimbing and kernel optimization." This repository basically breaks down into four rules:

1. The LLM should not be able to hang or crash the device. 
2. The LLM should not be able to break the checker or formalization spec. 
3. The LLM should be able to optimize and write kernels with incredible speed and token efficiency.
4. The LLM must have access to 100% of the hardware, within reason (see future ramps)—there should not be a case where the compiler bottlenecks performance.

Unlike Tenstorrent's repos, there is no C++ in the host runtime or compiler here, only Python (aside from the tiny freestanding device firmware in `fw/`). The entire end to end development process (simulation, precision checks, formalization against a Tensor spec, and compilation) all run in under 250ms. Additionally, you can do 90% of kernel development and hillclimbing offline, without a card. And, I think this is the nicest, shortest DSL to write tenstorrent kernels in. A significant improvement over tt-lang.

We'll start by following [the data through a Tensix core](1-kernel-flow.md), write our [first DSL kernel](2-first-kernel.py) and inspect its 5-RISC lowering & disassembly, step up through [DSL patterns and hardware quirks](3-dsl-and-quirks.py), walk through [lowering to 5 RISC-V binaries](4-lowering-to-5-riscvs.py) and [Dst allocation & explicit L1 spilling](4.5-dst-spilling.py), and finish with [verification, precision, and simulation](5-verify-precision-and-sim.py).

Next: [1-kernel-flow.md](1-kernel-flow.md)
