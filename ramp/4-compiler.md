# Following a kernel through the compiler

```python
from examples.two_products import two_products

trace = two_products.lower(to="trace")
selected = trace.lower("select")
placed = selected.lower("place")
streams = placed.lower("streams")
program = streams.lower()
print(placed.summary())
```

Each call returns a new `KernelProgram`. Keep an earlier result to try several lowerings without tracing again. Operations retain their source locations in `op.origin`.

1. [Trace](../tinybh/compiler/dsl.py) records the [ordered SSA ops](../tinybh/compiler/uop.py). `RANGE` takes initial values and defines the arguments visible to the loop body. `YIELD` supplies the next tuple. `END` defines results outside the region. The scalar index lives on `op.arg.index`. A slice carries an offset, shape and pitch with its value.
2. [Select](../tinybh/compiler/select.py) lowers every TRISC op (`MOVE`, `FPU`, `MAP`, `REDUCE`, `PACK`) into one unified relocatable `InstPlan` of `CFG` + `Base` + `TX` instructions, resolving bank last-use releases, fidelity, precision hops, and SFPU fusion ([lregs.py](../tinybh/compiler/lregs.py)).
3. [Place](../tinybh/compiler/place.py) ties dead inputs to destructive results, inserts copies for live inputs and parallel yields, bump-allocates disjoint L1 scratch (recycling only at `L1_END`), and assigns Dst rows. It inserts paired ordering constraints as single `SYNC` ops and proves happens-before independently via `check_schedule`.
4. [Split](../tinybh/compiler/split.py) projects the control regions onto participating RISCs and gives each `SYNC` a signal and wait. Source banks use hardware DValid; TRISC handoffs use bounded hardware semaphores; DMA handoffs use L1 counters with async `FW_STREAM` retirement posts.
5. [Emit](../tinybh/compiler/emit.py) binds rows and addresses, hoists loop-invariant CFGs and `REPLAY`/`MOP` buffers, runs the [scoreboard](../tinybh/compiler/hazard.py) (`STALLWAIT`/`SFPNOP`), and packs five PIC entries.

## Manual 5-stream hardware programming (teaching / bring-up)

For teaching how Blackhole's five cores interact — or running raw ISA experiments without writing RV32 assembly — `FiveStreams()` exposes `brisc`, `ncrisc`, `unpack`, `math`, and `pack`:

```python
from tinybh import FiveStreams
from tinybh.autogen import cfg, tensix as tt

s = FiveStreams()
s.brisc.read(arg=0, to=0x16000, nbytes=512)
s.brisc.signal(0x50a0, 1)

s.unpack.wait(0x50a0, 1)
s.unpack.cfg(cfg.UNPACK[0].base_addr[0](0x16000 // 16 - 1))
s.unpack.ten(tt.SETADCZW(counters=tt.Adc.UNPACK0, mask=15),
             tt.UNPACR(unpacker=0, per_ctx=1, set_dvalid=1, last=1))

s.math.ten(tt.ZEROACC(mode=1, fp32=1), tt.SEMPOST(sems=1))

s.pack.ten(tt.SEMWAIT(stall=tt.Stall.THREAD, sems=1, cond=tt.SemWait.STALL_ON_ZERO),
           tt.SEMGET(sems=1))
s.pack.signal(0x50a8, 1)

s.ncrisc.wait(0x50a8, 1)
s.ncrisc.write(src=0x16200, arg=1, nbytes=512)

prog = s.compile(cores=1, name="manual_example")
```

`.ten(*words)` and `.cfg(*settings)` emit Tensix instructions and config writes through `Scoreboard` + `check_words()`; `.read()`/`.write()`/`.signal()`/`.wait()`/`.loop(n)` emit the RV32 and firmware calls automatically. Raw `FiveStreams` programs get local instruction checks only — their author owns synchronization and memory safety.
