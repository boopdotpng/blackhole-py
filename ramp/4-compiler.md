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

For teaching how Blackhole's five cores interact — or running raw ISA experiments without writing RV32 assembly — `@raw_kernel` puts all five core streams (`brisc`, `ncrisc`, `unpack`, `math`, `pack`), every Tensix instruction, config registers, and NoC/loop helpers directly in scope:

```python
from tinybh import raw_kernel

@raw_kernel(cores=1)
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
