# Following a kernel through the compiler

```python
from examples.two_products import two_products, four_faces

trace = two_products.lower(to="trace")
selected = trace.lower("select")
placed = selected.lower("place")
streams = placed.lower("streams")
program = streams.lower()
print(placed.summary())
assert program.binary.image == two_products.compile(impl=four_faces).image
```

Each call returns a new `KernelProgram`. Keep an earlier result to try several lowerings without tracing again. Operations retain their source locations in `op.origin`.

1. [Trace](../tinybh/compiler/dsl.py) records the [ordered SSA ops](../tinybh/compiler/uop.py). `RANGE` takes initial values and defines the arguments visible to the loop body. `YIELD` supplies the next tuple. `END` defines results outside the region. The scalar index lives on `op.arg.index`. A slice carries an offset, shape and pitch with its value.
2. [Select](../tinybh/compiler/select.py) records precision conversions, matrix phases and last-use releases, and fuses single-use SFPU expressions. The [LReg allocator](../tinybh/compiler/lregs.py) selects lane instructions. A custom `impl=` receives a symbolic Dst row and the selected release mask. The current checker accepts the selected MVMUL sequence with optional NOPs.
3. [Place](../tinybh/compiler/place.py) ties dead inputs to destructive results, inserts copies for live inputs and parallel yields, and assigns Dst rows and L1 slots. It inserts paired ordering constraints as single `SYNC` ops. A separate check follows ordering through the timeline and checks the reverse credits against ring depth.
4. [Split](../tinybh/compiler/split.py) projects the control regions onto participating RISCs and gives each `SYNC` a signal and wait. Source banks use hardware DValid. Other handoffs use semaphores or L1 counters.
5. [Emit](../tinybh/compiler/emit.py) binds rows and addresses, emits firmware calls and Tensix instructions, and packs five PIC entries. The [scoreboard](../tinybh/compiler/hazard.py) tracks configuration and outstanding work, draining conservatively at control boundaries.

## Inspect a handoff

```python
from tinybh.compiler.split import semaphore
from tinybh.autogen import tensix as tt

wait = next(o for s in streams.streams for o in s if o.kind == "WAIT" and o.arg.kind == "sem")
edited = streams.replace(wait, tt.NOP(), *semaphore(wait), exact=True)
edited.check()
binary = edited.lower().binary
```

An exact edit preserves the chosen semaphore protocol. Missing waits, different channels and incomplete wait sequences fail validation. To see how placement affects synchronization, compare `activate.lower(n=11, to="place")` with the same call using `pin=0x16800` in [activate](../examples/activate.py). Moving the packed output away from the bias removes the L1 alias handoff.

## Current limits

Placement uses one 16-face FP32 Dst half. The compiler handles per-worker DRAM transfers and resident L1 inputs. Inter-worker collectives, general padded matrix operations and lifting a kernel into a reference `SpecGraph` are still planned. `KernelProgram.check()` checks scheduling and stream structure, without proving numerical equivalence.

For raw assembly, `tinybh.compiler.FiveStreams()` exposes `brisc`, `ncrisc`, `unpack`, `math` and `pack` as RV32 builders. Use `.tx(*words)` and `.cfg(*settings)` on TRISCs, then `.compile(cores=...)` on the builder. Raw code gets local instruction checks only. Its author is responsible for synchronization, memory safety and progress.
