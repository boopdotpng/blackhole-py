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

1. [Trace](../tinybh/compiler/dsl.py) records the [ordered SSA ops](../tinybh/compiler/uop.py). `RANGE` takes initial values and defines the arguments visible to the loop body. `YIELD` supplies the next tuple. `END` defines results outside the region. The scalar index lives on `op.arg.index`. A slice carries an offset, shape and pitch with its value.
2. [Select](../tinybh/compiler/select.py) lowers every TRISC op (`MOVE`, `FPU`, `MAP`, `REDUCE`, `PACK`) into one unified relocatable `InstPlan` of `CFG` + `Base` + `TX` instructions, resolving bank last-use releases, fidelity, precision hops, and SFPU fusion ([lregs.py](../tinybh/compiler/lregs.py)).
3. [Place](../tinybh/compiler/place.py) ties dead inputs to destructive results, inserts copies for live inputs and parallel yields, bump-allocates disjoint L1 scratch (recycling only at `L1_END`), and assigns Dst rows. It emits a single `SYNC` for each required handoff between processes.
4. [Split](../tinybh/compiler/split.py) projects the control regions onto participating RISCs and gives each `SYNC` a signal and wait. Source banks use hardware DValid; TRISC handoffs use bounded hardware semaphores; DMA handoffs use L1 counters with async `FW_STREAM` retirement posts.
5. [Emit](../tinybh/compiler/emit.py) binds rows and addresses, hoists loop-invariant CFGs and `REPLAY`/`MOP` buffers, runs the [scoreboard](../tinybh/compiler/hazard.py) (`STALLWAIT`/`SFPNOP`), and packs five PIC entries.

## Reusing a kernel after an edit

An unchanged specialization can reuse the program on its Python kernel object. The key includes the target grid, input layouts, scalar bounds and static arguments. Changing a runtime scalar inside its bounds uses the same code. Mutable captures and external Python helpers can require a new trace.

A new kernel object or Python process can still reuse the [worker image](../tinybh/compiler/__init__.py). The compiler hashes the ordered DSL trace, including the concrete operands and control flow, with the compiler and ABI version. Editing a helper only changes the keys of the bodies it changes. Kernel names and source positions stay out of the key. The disk entry contains the binary, scratch limit and a checksum. Its default location is `$XDG_CACHE_HOME/tinybh/kernels` or `~/.cache/tinybh/kernels`.

A disk hit skips selection through assembly for launches and `compile()`. Inspecting `ops`, `placement` or `streams` reconstructs the schedule from this trace. Reading `assembly` also runs emission and compares the result to the cached binary. `VIZ=1` and intermediate lowering stages bypass the disk cache.

Use `TT_KERNEL_CACHE=0` for a cold compile benchmark. This disables both compiler caches. A model's offline graph can still record many launches of the same program.

## How the five streams synchronize

Each process issues its own operations in order. SrcA and SrcB have hardware DValid handshakes. L1 and Dst need explicit coordination because writes can reuse a physical slot. The scheduler splits overlapping storage at slot boundaries and tracks the last reader and writer on each process. A ring of depth `d` can accept `d - 1` more writes before the producer must wait for a release. Region entry and loop backedges are the handoff points for work across control boundaries.

At a handoff, the sender passes along everything it has already waited for. For example, if unpack waits for DMA and math waits for unpack, that path can carry the DMA dependency to math. A forward pass records which of the five processes each signal has caught up with. A backward pass keeps signals needed by later consumers. Current values and future ring releases have separate deadlines. This avoids deleting one signal at a time and replaying the whole schedule after each deletion.

A cold `kernel.lower()` traces the body once and emits all five streams. The compiler checks instruction encodings, storage limits and semaphore capacity. Use `VIZ=1` to inspect the IR, worker placement and handoffs at each stage. The [DSL contract](3-dsl.md) covers output ownership and agreement across workers.

## Manual 5-stream hardware programming (teaching / bring-up)

For teaching how Blackhole's five cores interact — or running raw ISA experiments without writing RV32 assembly — `@raw_kernel` puts all five core streams (`brisc`, `ncrisc`, `unpack`, `math`, `pack`), every Tensix instruction, config registers, and NoC/loop helpers directly in scope:

```python
import tinybh as bh

@bh.raw_kernel(cores=1)
def manual_example(iters=2):
  with brisc:
    read(arg=0, to=0x16000, nbytes=512)
    signal(0x50a0, 1)

  with unpack:
    wait(0x50a0, 1)
    cfg(UNPACK[0].base_addr[0](0x16000 // 16 - 1))
    SETADCZW(counters="UNPACK0", mask=15)
    UNPACR(unpacker=0, per_ctx=1, set_dvalid=1, last=1)

  with math:
    for _ in loop(iters):
      ZEROACC(mode=1, fp32=1)
      SFPMAD(a=0, b=0, c=9, dest=0, mode=0)
      SFPSHFT2(src=0, dest=1, mode=3)
    SEMPOST(sems=1)

  with pack:
    SEMWAIT(stall="THREAD", sems=1, cond="STALL_ON_ZERO")
    SEMGET(sems=1)
    signal(0x50a8, 1)

  with ncrisc:
    wait(0x50a8, 1)
    write(src=0x16200, arg=1, nbytes=512)

prog = manual_example.compile()
```

Tensix calls and `cfg(...)` go through `Scoreboard` + `check_words()` automatically; `read()`/`write()`/`signal()`/`wait()`/`loop(n)` emit the RV32, firmware calls, and control-region sizing. `@raw_kernel` programs get local instruction checks only — their author owns synchronization and memory safety.
