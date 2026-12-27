# what is this repo? 

Give `AGENTS.md` a read quickly, then come back here. The main thesis is that instead of building a full-fledged model compiler for tenstorrent cards, the LLM becomes the compiler, essentially taking on the role of tinygrad's graph compiler / PatternMatchers, before the flattened UOp list hits the Renderer for the particular backend. Developing that for tenstorrent was quite difficult and required a lot of hacks and questionable code—tinygrad's model doesn't work quite as well for blackhole... Convs with weird strides and DRAM read patterns broke the NoC's performance constraint (requiring contigious reads), massively hurting performance. Getting models of any complexity to run straight from a Tensor graph wasn't in my capacity to do (or maybe I'm not smart enough, I'm not sure). 

A week ago, geohot wrote

> but the software side of tinygrad has to be seriously reconsidered. It’s not just going to fall, it’s going to 0.

which I took to mean, "the LLM writes all the kernels, and you provide a really fast, really good "runtime" or "harness" for hillclimbing and kernel optimization. This repository basically breaks down into four rules:

1. The LLM should not be able to hang or crash the device. 
2. The LLM should not be able to break the checker or formalization spec. 
3. The LLM should be able to optimize and write kernels with incredible speed and token efficiency.
4. The LLM must have access to 100% of the hardware, within reason (see future ramps)—there should not be a case where the compiler bottlenecks performance.

Unlike Tenstorrent's repos, there is no C++ here, only Python. The entire end to end development process (simulation, precision checks, formalization against a Tensor spec, and compilation) all run in under 1s. Additionally, you can do 90% of kernel development and hillclimbing offline, without a card. And, I think this is the nicest, shortest DSL to write tenstorrent kernels in. A significant improvement over tt-lang.

The next few ramps go over the layout of this repo, how Tenstorrent cards work, the firmware, and the lowering process from a DSL kernel all the way to 5 risc-v binaries.
