# Following a kernel through the compiler

```python
from examples.gdn import gdn_step_sfpu

trace = gdn_step_sfpu.lower(to="trace")
selected = trace.lower("select")
placed = selected.lower("place")
streams = placed.lower("streams")
program = streams.lower()
print(placed.summary())
```

Each call returns a new `KernelProgram`. Keep an earlier result to try several lowerings without tracing again. Operations retain their source locations in `op.origin`.

The compiler is six files, read in this order:

| File | What it holds |
| --- | --- |
| [dsl.py](../tinybh/compiler/dsl.py) | The frontend: the tracer, the store types and their verbs, control flow, topology, and `Kernel` |
| [ir.py](../tinybh/compiler/ir.py) | Ranged scalars (`Val`), value references (`MemRef`), ops, regions, and `KernelProgram` with its stages |
| [sfpu.py](../tinybh/compiler/sfpu.py) | Lane expressions, the math library, LReg allocation and SFPU macros |
| [lower.py](../tinybh/compiler/lower.py) | `select`, `place` and `split`, in that order |
| [emit.py](../tinybh/compiler/emit.py) | The scoreboard, REPLAY and MOP buffers, raw streams, the emitter, DMA and collectives |
| [\_\_init\_\_.py](../tinybh/compiler/__init__.py) | The content-addressed kernel cache |

1. **Trace.** `Kernel` specializes the input descriptors and runs the body once. Every verb records one [ordered SSA op](../tinybh/compiler/ir.py) with the process that executes it. There are ten kinds of op. Five move or compute tokens: `COPY` (BRISC and NCRISC: DRAM reads and writes, and the collectives between workers), `UNPACK` (TRISC0), `FPU` and `SFPU` (TRISC1) and `PACK` (TRISC2). Four delimit regions: `RANGE`, `IF`, `ELSE` and `END`. `SYNC` is the tenth, and only placement adds it. The op's `arg` says which form of the kind it is, for example a `Matrix` on an `FPU` op or `Lanes`, `Reduce`, `Bcast` or `Stack` on an `SFPU` op. `RANGE` takes initial values and defines the arguments visible to the loop body. The sources of `END` are the values the body hands back, and its results are the values after the region. In a branch, `ELSE` takes what the taken arm hands on and `END` what the other arm does. An accumulator updated inside a loop or branch becomes one such carried value, in declaration order. The scalar index lives on `op.arg.index`. A slice carries an offset, shape and pitch with its value.
2. **Select** lowers every TRISC op (`UNPACK`, `FPU`, `SFPU`, `PACK`) into a typed instruction plan of config writes, base addresses and Tensix words. It resolves source-bank releases, fidelity and precision hops, and compiles each run of consecutive lane operations into [SFPU passes](../tinybh/compiler/sfpu.py). A run ends at any other op that touches Dst, so no pass moves across an unpack or a pack. Inside a run the passes are found by search: every candidate set of operations is compiled and priced in Tensix words, a pass may store several results, and a set that does not fit the eight LRegs is not taken. On the card a pass costs its words plus about 7 cycles. `fuse` runs the same search on a trace and writes the result into it as a `group` on each lane op, which selection then follows. The planners are grouped by process: unpackers, FPU, SFPU, packer.
3. **Place** ties dead inputs to destructive results, inserts copies for live inputs and for values an arm hands to its join, sizes automatic L1 rings against the available per-worker memory and assigns Dst rows. The scheduler then emits a single `SYNC` for each required handoff between processes.
4. **Split** projects the control regions onto the participating RISCs and gives each `SYNC` its channel. The op then appears in both of its processes: the sender signals and the receiver waits. Source banks use hardware DValid, TRISC handoffs use bounded hardware semaphores, and DMA handoffs use L1 counters with async `FW_STREAM` retirement posts.
5. **Emit** walks each stream recursively: a loop or branch is one call that hoists loop-invariant config, tries the loop fast paths (a whole loop as one MOP, hardware address stepping, resident base addresses), emits its body and restores what it changed. The scoreboard inserts `STALLWAIT` and `SFPNOP`, and the result is packed as five PIC entries.

## Reusing a kernel after an edit

An unchanged specialization can reuse the program on its Python kernel object. The key includes the target grid, available L1, input layouts, scalar bounds and static arguments. Changing a runtime scalar inside its bounds uses the same code. Mutable captures and external Python helpers can require a new trace.

A new kernel object or Python process can still reuse the [worker image](../tinybh/compiler/__init__.py). The compiler hashes the ordered DSL trace, including the concrete operands and control flow, with the compiler and ABI version. Editing a helper only changes the keys of the bodies it changes. Kernel names and source positions stay out of the key. The disk entry contains the binary, scratch limit and a checksum. Its default location is `$XDG_CACHE_HOME/tinybh/kernels` or `~/.cache/tinybh/kernels`.

A disk hit skips selection through assembly for launches and `compile()`. Inspecting `ops`, `placement` or `streams` reconstructs the schedule from this trace. Reading `assembly` also runs emission and compares the result to the cached binary. `VIZ=1` and intermediate lowering stages bypass the disk cache.

Use `TT_KERNEL_CACHE=0` for a cold compile benchmark. This disables both compiler caches. A model's offline graph can still record many launches of the same program.

## How the five streams synchronize

Each process issues its own operations in order. SrcA and SrcB have hardware DValid handshakes. L1 and Dst need explicit coordination because writes can reuse a physical slot. The scheduler splits overlapping storage at slot boundaries and tracks the last reader and writer on each process. A ring of depth `d` can accept `d - 1` more writes before the producer must wait for a release. Region entry and loop backedges are the handoff points for work across control boundaries.

At a handoff, the sender passes along everything it has already waited for. For example, if unpack waits for DMA and math waits for unpack, that path can carry the DMA dependency to math. A forward pass records which of the five processes each signal has caught up with. A backward pass keeps signals needed by later consumers. Current values and future ring releases have separate deadlines. This avoids deleting one signal at a time and replaying the whole schedule after each deletion.

A cold `kernel.lower()` traces the body once and emits all five streams. The compiler checks instruction encodings, storage limits and semaphore capacity. Use `VIZ=1` to inspect the IR, worker placement and handoffs at each stage. The [DSL contract](3-dsl.md) covers output ownership and agreement across workers.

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
