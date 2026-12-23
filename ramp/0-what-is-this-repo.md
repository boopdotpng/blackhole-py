## thesis

> but the software side of tinygrad has to be seriously reconsidered. It’s not just going to fall, it’s going to 0.

As LLMs become better than compilers at writing kernels (for basically any architecture), there needs to be a shift in what libraries like tinygrad, pytorch, xla, etc provide to users (and llms!).

Additionally, for really strange and non-standard architectures like tenstorrent, it is ~impossible to write a performant graph compiler (i.e a tinygrad backend. I tried for 3 weeks but ran into a lot of issues and friction). 

I suspect, in a few months, that tinygrad's graph compiler frontend will completely vanish, and may only be used for correctness checks and as a reference spec (describing very clearly what exactly you want the llm to implement). There are a few important metrics that a modern kernel-writing library should be benchmarked on: 

1. How fast and cheap is one hillclimbing iteration (both wall time and LLM tokens)? How concise is the language, and how much time does the library waste compiling, running, and benchmarking?

For tenstorrent libraries, changes to your kernel or model inference require a full incremental C++ compile, which slows down iteration a lot.

2. Does the language expose 100% of the hardware's capabilities?

3. Can the LLM crash or hang the device, or cheat/break your correctness checker?

This library attempts to solve all of these problems specifically for tenstorrent hardware. The typical flow: 

- You write a reference spec for the model or training loop you want to run on blackhole. 
- An LLM then writes kernels in tinybh (DSL) to implement that training loop, and at every iteration can check to make sure its kernels are accurate, will not crash on hardware, and run at the correct precision (blackhole has a lot of weird edges where you can lose bits, round weirdly, or truncate that may impact accuracy).
- Hardware runs are only necessary to test performance, and VIZ=1/2 can quickly show you which kernels are slow, which ones are the most off roofline, and why they're slow. 
- All of the above happens in <5 seconds, without ever having to run a reference model on the CPU to check logits.

This repo breaks down into a few distinct areas:

- `fw/` blackhole firmware implementing command queues, a DMA engine, data movement primitives, multi-device communication over ethernet, etc. 
- `tinybh/` host runtime (`card.py`, `queue.py`, `tensor.py`) and `VIZ=1/2` profiler (`viz.py`).
- `tinybh/kernel` the DSL and compiler that lowers kernels from python DSL to code for the 5 risc-v cores. 
- `tinybh/spec/` a wip `UOp` frontend that will eventually be used as the baseline for writing reference models to compare your blackhole models against. 
- `lean/` a wip formalization of precision, tensor methods, and blackhole hardware quirks
- `examples/` end-to-end workloads (`inkling.py`, `train_llama3.py`, `d4drc.py`).

Next: [1-blackhole-hardware.md](1-blackhole-hardware.md) (or jump to [2-firmware-and-runtime.md](2-firmware-and-runtime.md) if you already know the chip).
