# Following a kernel through the compiler

```python
import tinybh as bh
from examples.gdn import CORES, SPECS, gdn_step_sfpu

trace = bh.kernel(gdn_step_sfpu, cores=CORES).lower(*SPECS, to="trace")
selected = trace.lower("select")
placed = selected.lower("place")
streams = placed.lower("streams")
program = streams.lower()
print(placed.summary())
```

Each call returns a new `KernelProgram`. Keep an earlier result to try several lowerings without tracing again. Operations retain their source locations in `op.origin`.

## Stages

1. **Trace** specializes the descriptors and static options. [Graph authoring](../tinybh/compiler/authored.py) builds a DAG of pure math with ordered effects. As the effects request values, [the tracer](../tinybh/compiler/trace.py) creates [typed references, operations and regions](../tinybh/compiler/ir.py). The builder can run again when a launch parameter needs tighter bounds.
2. **Select** in [lower.py](../tinybh/compiler/lower.py) checks worker channel schedules and turns TRISC operations into instruction plans. It chooses source-bank releases, fidelity phases and precision conversions. The [SFPU planner](../tinybh/compiler/sfpu.py) groups lane expressions into passes that fit eight LRegs, including the cost of loads, stores, stalls and constant placement. The trace records the chosen groups for [UIR](5-uir.md).
3. **Place** coalesces results with dead inputs, inserts copies for live inputs and branch joins, assigns Dst rows and sizes L1 rings. The scheduler adds a `SYNC` for each required handoff.
4. **Split** projects regions onto their participating RISCs. Each `SYNC` appears on the sender and receiver. SrcA and SrcB have hardware DValid handshakes. TRISCs can use eight bounded hardware semaphores. The other handoffs use L1 counters.
5. **Emit** in [emit.py](../tinybh/compiler/emit.py) hoists invariant configuration, chooses loop fast paths, programs MOP and REPLAY, and inserts hazard stalls. It packs five position-independent entries into one worker image.

The ten op kinds stay the same at every stage. `COPY` handles movement, `UNPACK` moves L1 operands into registers, `FPU` and `SFPU` do math, and `PACK` writes Dst to L1. `RANGE`, `IF`, `ELSE` and `END` delimit regions. A `RANGE` names the loop index, initial tile and scalar carries, and optional pre-test. `END` supplies the next values. Placement introduces the tenth kind, `SYNC`.

## Reusing a kernel after an edit

An unchanged specialization can reuse the program on its Python kernel object. The key includes the target grid, available L1, input layouts, scalar bounds and static arguments. Changing a runtime scalar inside its bounds uses the same code. Mutable captures and external Python helpers can require a new trace.

A new kernel object or Python process can still reuse the [worker image](../tinybh/compiler/__init__.py). The compiler hashes the ordered DSL trace, including the concrete operands and control flow, with the compiler and ABI version. Editing a helper only changes the keys of the bodies it changes. Kernel names and source positions stay out of the key. The disk entry contains the binary, scratch limit and a checksum. Its default location is `$XDG_CACHE_HOME/tinybh/kernels` or `~/.cache/tinybh/kernels`.

A disk hit skips selection through assembly for launches and `lower()`. Inspecting `ops`, `placement` or `streams` reconstructs the schedule from this trace. Reading `assembly` also runs emission and compares the result to the cached binary. `VIZ=1` and intermediate lowering stages bypass the disk cache.

Use `TT_KERNEL_CACHE=0` for a cold compile benchmark. This disables both compiler caches. A model's offline graph can still record many launches of the same program.

## How the five streams synchronize

Each process issues its own operations in order. SrcA and SrcB have hardware DValid handshakes. L1 and Dst need explicit coordination because writes can reuse a physical slot. The scheduler splits overlapping storage at slot boundaries and tracks the last reader and writer on each process. A ring of depth `d` can accept `d - 1` more writes before the producer must wait for a release. Region entry and loop backedges are the handoff points for work across control boundaries.

At a handoff, the sender passes along everything it has already waited for. For example, if unpack waits for DMA and math waits for unpack, that path can carry the DMA dependency to math. A forward pass records which of the five processes each signal has caught up with. A backward pass keeps signals needed by later consumers. Current values and future ring releases have separate deadlines. This avoids deleting one signal at a time and replaying the whole schedule after each deletion.

A cold `kernel.lower(*inputs)` traces the body and emits all five streams. The compiler checks instruction encodings, storage limits and semaphore capacity. Use `VIZ=1` to inspect the IR, worker placement and handoffs at each stage. The [DSL contract](3-dsl.md) covers output ownership and agreement across workers.

## Programming the five streams directly

A `@bh.raw_kernel` function receives a `RawStreams` object. Each method emits instructions on a specific RISC. This example copies one 512-byte block through L1. BRISC signals completion after its read drains. NCRISC waits for that signal before writing the block.

```python
import tinybh as bh
from tinybh.runtime.abi import DATA_BASE, KERNEL_CTRL

@bh.raw_kernel(cores=1, scratch=(DATA_BASE + 512,))
def manual_copy(s):
  ready = KERNEL_CTRL + 160
  s.brisc.read(arg=0, to=DATA_BASE, nbytes=512)
  s.brisc.signal(ready)
  s.ncrisc.wait(ready)
  s.ncrisc.write(src=DATA_BASE, arg=1, nbytes=512)

prog = manual_copy.compile()
```

The three compute streams are `s.unpack`, `s.math` and `s.pack`. Use `.cfg(...)` for configuration, `.tx(...)` for Tensix instructions and `with s.math.loop(n):` for a hardware loop. The scoreboard checks local instruction hazards. The author controls synchronization, addresses and scratch bounds. See [the five-stream example](../tests/test_compiler.py) for an unpack and math sequence.
