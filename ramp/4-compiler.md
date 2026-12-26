# Following a kernel through the compiler

```python
from examples.two_products import two_products, four_faces

trace = two_products.lower(to="trace")
selected = trace.lower("select")
placed = selected.lower("place")
streams = placed.lower("streams")
program = streams.lower()
print(placed.summary())
assert program.binary.image == two_products.compile(mm=four_faces).image
```

Each call returns a new `KernelProgram`. Keep an earlier result to try several lowerings without tracing again. Operations retain their source locations in `op.origin`.

1. [Trace](../tinybh/compiler/dsl.py) records the [ordered SSA ops](../tinybh/compiler/uop.py). `RANGE` takes initial values and defines the arguments visible to the loop body. `YIELD` supplies the next tuple. `END` defines results outside the region. The scalar index lives on `op.arg.index`. A slice carries an offset, shape and pitch with its value.
2. [Select](../tinybh/compiler/select.py) lowers every TRISC op (`MOVE`, `FPU`, `MAP`, `REDUCE`, `PACK`, and inline `with tx.*` blocks) into one unified relocatable `InstPlan` of `CFG` + `Base` + `TX` instructions, resolving bank last-use releases, fidelity, precision hops, and SFPU fusion ([lregs.py](../tinybh/compiler/lregs.py)).
3. [Place](../tinybh/compiler/place.py) ties dead inputs to destructive results, inserts copies for live inputs and parallel yields, and assigns Dst rows and L1 slots. It inserts paired ordering constraints as single `SYNC` ops. A separate check follows ordering through the timeline and checks the reverse credits against ring depth.
4. [Split](../tinybh/compiler/split.py) projects the control regions onto participating RISCs and gives each `SYNC` a signal and wait. Source banks use hardware DValid. Other handoffs use semaphores or L1 counters.
5. [Emit](../tinybh/compiler/emit.py) binds rows and addresses, emits firmware calls and Tensix instructions, and packs five PIC entries. The [scoreboard](../tinybh/compiler/hazard.py) tracks configuration and outstanding work, draining conservatively at control boundaries.

## Inspect a handoff

```python
from tinybh.compiler.split import semaphore
from tinybh.autogen import tensix as tt

wait = next(o for s in streams.streams for o in s if o.kind == "WAIT" and o.arg.kind == "sem")
edited = streams.replace(wait, tt.NOP(), *semaphore(wait))
edited.check()
binary = edited.lower().binary
```

A stream edit preserves the chosen semaphore protocol (or replaces any TRISC op with validated Tensix words). Missing waits, different channels and incomplete wait sequences fail validation. Bump-first L1 placement keeps independent scratch slots disjoint automatically to avoid unnecessary alias `SYNC`s.

## Current limits

Placement uses one 16-face FP32 Dst half. The compiler handles per-worker DRAM transfers and resident L1 inputs. Inter-worker collectives, general padded matrix operations and lifting a kernel into a reference `SpecGraph` are still planned. `KernelProgram.check()` checks scheduling and stream structure, without proving numerical equivalence.

For raw assembly, `tinybh.compiler.FiveStreams()` exposes `brisc`, `ncrisc`, `unpack`, `math` and `pack` as RV32 builders. Use `.tx(*words)` and `.cfg(*settings)` on TRISCs, then `.compile(cores=...)` on the builder. Raw code gets local instruction checks only. Its author is responsible for synchronization, memory safety and progress.
