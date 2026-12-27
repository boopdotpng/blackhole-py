# Writing a Blackhole kernel

A kernel describes one worker. Python traces the body once, and each worker's five RISCs run the resulting program with their own worker ID. Run the snippets below from the repository root without opening a device.

## The model

A worker is five processes that pass tokens between five stores. Each verb fires one process: it takes a token from one store and puts a token in another.

```text
DRAM --read--> L1 --unpack--> SrcA/SrcB/Dst --math--> Dst --pack--> L1 --write--> DRAM
     BRISC        TRISC0                    TRISC1        TRISC2       NCRISC
```

A value's type is the store it lives in, and each type only has the verbs that are legal there.

| Type | Verbs |
| --- | --- |
| `bh.DRAM` | `x[i]`, `.read(depth=)`, `.multicast(to=, root=, depth=)`, `x[i] = l1_value` |
| `bh.L1` | `x[i]`, `.unpack_a(T=)`, `.unpack_b()`, `.unpack_dst(T=)`, `.scalar(i, clamp=)`, `.multicast()`, `.send()`, `.gather()`, `.exchange()` |
| `bh.SrcA`, `bh.SrcB` | One token each, consumed by `mvmul` or `elwadd`. `SrcA` also has `.widen()` |
| `bh.Dst` | Operators, math, `.sum(over=)`, `.max(over=)`, `.bcast(row=, col=)`, `.cast(dtype)`, `v[i]`, `.eval()`, `.pack(...)` |
| `bh.Acc` | A mutable `Dst` variable: everything above plus `.mvmul(b, a, fidelity=)`, `+=`, `-=`, `*=`, `.set(v)`, `.value` |
| `bh.Int` | A ranged RV32 scalar: integer operators, comparisons, `.clamp(lo, hi)` |

You write the token flow. The compiler owns everything else: MOP and REPLAY programming, config hoisting, address stepping, Dst rows and double buffering, SrcA/SrcB release, hazard stalls, handshakes, L1 addresses and ring depths. `explain()` shows what it chose, and [the roofline tests](7-roofline.md) pin it. After the ops it prints three lists: the depth of every ring, every handshake with its mechanism (DValid, a hardware semaphore or an L1 counter), and for each loop the fast path each process gave it or the reason it got none, such as `TRISC1: one MOP runs all 8 trips`.

## Choose workers

```python
import tinybh as bh
from tinybh import dtypes
from tinybh.compiler import dsl

@dsl.kernel
def activate(x: bh.dram(("n", 16, 16), dtypes.bf16), bias: bh.dram((16, 16))):
  out = bh.dram.empty(x)
  b = bias.read().unpack_dst()
  for i in bh.shard(x.shape[0]):
    out[i] = (x[i].read().unpack_dst() + b).silu().pack(dtypes.bf16)
  return out

activate.explain(n=150, grid=bh.P100A)
```

`bh.dram(shape, dtype)` describes a shared argument and `bh.l1(shape, dtype)` one that already lives on each worker. The dtype defaults to FP32. A live buffer binds `"n"` at launch. For offline compilation, pass `n=150` or a concrete descriptor such as `bh.Buffer((150, 16, 16), dtypes.bf16)`. Keyword-only arguments without an annotation are trace-time constants.

`@dsl.kernel` uses all workers on the input device. The offline default is `bh.P150`. Use `@dsl.kernel(cores=4)` for the first four workers or `@dsl.kernel(cores=dev.all)` to bind a particular device. Every live input must be on that device.

`bh.shard(n)` divides a range into contiguous chunks. On the 118 workers of a P100A, the first 32 workers process two of the 150 matrices each and the remaining 86 process one each. The bias read happens once per worker. Worker IDs run down columns, so `bh.core.id == bh.core.x * bh.core.grid.rows + bh.core.y`.

## Choose a block shape

The last two dimensions of a tiled buffer are height and width in **elements**. All earlier axes select blocks, and `x[i]` never reaches inside a matrix. The same convention applies to `view`, `dram.empty`, `l1.empty`, `zeros` and `var`.

| Shape | What the kernel can select |
| --- | --- |
| `(1, 64)` | One 64-element vector |
| `(4, 1, 16)` | Four independently indexed vectors of length 16 |
| `(8, 16, 64)` | Eight matrices, each with 16 rows and 64 columns |
| `(2, 8, 16, 64)` | Two groups of eight such matrices |

The first two shapes occupy the same bytes. Use `x.view(4, 1, 16)` on a host buffer to expose four blocks without copying. A view preserves storage order. To convert a dense NumPy matrix to hardware order, use `bh.Buffer.from_numpy(a, tilize=True)`. To upload prepacked faces, use `layout=bh.TILED`. A weight is an ordinary input buffer. Its dtype and layout determine how the kernel unpacks it.

Each native face has 16 columns and 1, 2, 4, 8 or 16 rows. Wider matrices use multiple faces. Heights above 16 must be multiples of 16. BFP4 and BFP8 require full faces. Use `.storage_shape` to inspect the physical representation, including exponent bytes.

Every index is proven in range at trace time from the ranges of the scalars involved. Loop indices, `bh.core.id`, `dtypes.i32[lo:hi]` parameters and `.clamp(lo, hi)` carry ranges, and `when` narrows them inside its block.

## Move data and accumulate

```python
@dsl.kernel(cores=1)
def project(x: bh.dram(("k", 1, 16), dtypes.bf16), w: bh.dram(("k", 16, 64), dtypes.bf16)):
  acc = bh.zeros((1, 64))
  for k in bh.loop(x.shape[0]):
    acc.mvmul(x[k].read().unpack_b(), w[k].read().unpack_a())
  out = bh.dram.empty((1, 64))
  out[...] = acc.pack()
  return out

project.explain(k=8)
```

Each iteration contracts 16 elements. Here `k=8` means 128 input elements and the result has 64 columns. `read` moves DRAM into worker L1. The unpackers move L1 into SrcB (the left operand), SrcA (the right operand) or Dst (pointwise arithmetic). `mvmul` adds the product to the accumulator. The compiler assigns Dst rows and selects zeroing and double buffering where possible.

Use `bh.loop(n)` for a device loop and Python `range(n)` for trace-time unrolling. `bh.blocks(n, size)` yields spans with a start and length, including a short final span when necessary. Index a buffer with the span directly. A slab in [peak matmul](../examples/matmul_peak.py) is a group of consecutive K blocks transferred together.

A loop traces once, so state that survives an iteration lives in an accumulator. `bh.zeros(shape)` starts one at zero, `bh.full(shape, value)` at a constant, and `bh.var(value)` from a Dst value. Reading an accumulator gives its value at that moment, `acc.value` takes a snapshot that later updates do not change, and `acc.set(v)`, `+=`, `-=`, `*=` and `mvmul` replace the value. A value made inside a loop is gone after the loop.

```python
@dsl.kernel(cores=1)
def swap(x: bh.l1((8, 16, 16)), *, trips=5):
  u, v = bh.var(x[:4].unpack_dst()), bh.var(x[4:].unpack_dst())
  for _ in bh.loop(trips):
    old = u.value
    u.set(v)
    v.set(old)
  return u.pack(), v.pack()

swap.explain()
```

## Branch

```python
@dsl.kernel(cores=1)
def step(x: bh.l1((4, 16, 16)), *, trips=6):
  v = bh.var(x.unpack_dst())
  for i in bh.loop(trips):
    with bh.when(i % 2 == 0): v *= -1.0
    with bh.otherwise(): v += 1.0
  return v.pack()

step.explain()
```

`with bh.when(pred):` runs its block on the workers and iterations where the scalar predicate holds, and `with bh.otherwise():` directly after it is the else branch. An accumulator that a branch does not touch keeps its value. To select between two values that only exist inside the branches, declare `v = bh.var()` and `set` it in both.

`bh.where(pred, x, y)` computes both sides and selects. It works per lane on Dst predicates and per worker on scalars.

## Pack

`v.pack(dtype=None, *, to=None, add=None, round=None, relu=False, layout=bh.TILED, depth=1)` is the only way out of Dst, so format changes, rounding, ReLU and L1 accumulation are always visible at the call.

```python
@dsl.kernel(cores=1)
def accumulate(x: bh.dram(("n", 1, 64))):
  total = bh.l1.empty((1, 64))
  for i in bh.loop(x.shape[0]):
    x[i].read().unpack_dst().pack(to=total, add=i > 0)
  return total

accumulate.explain(n=8)
```

Without `to`, `pack` returns a fresh L1 token. `to=buf[i]` packs into scratch, an L1 argument or an L1 output, and `add=pred` makes the packer add to what is already there when the predicate holds. BF16 packing rounds to nearest unless `add` is given. Set `round=` to override that choice. Use `layout=bh.ROW_MAJOR` for a contiguous horizontal strip in L1.

`l1.empty` allocates uninitialized worker storage. Returning the whole allocation makes it persistent. On the host, read a worker's result with `result.numpy(worker=0)`.

## Budget worker L1

Read depth counts the slots in the L1 circular buffer. By default the compiler targets the worker firmware's eight outstanding transfers, bounded by the loop trip count, and reuses space across disjoint lifetimes. It accounts for scratch and the active workers' persistent allocations. Graph compilation rechecks the budget after all launches have been recorded. If a multi-trip read cannot fit two slots, shrink the block or opt into `x[i].read(depth=1)`. Explicit depths stay fixed. Inspect the selected depths with `explain()`.

## Outputs and communication

Declare fresh DRAM outputs outside control flow with `bh.dram.empty`. Assigning an L1 value to a block writes it. Write each fresh output block once across the launch. Return each fresh buffer whole and exactly once. The compiler checks the returned objects but cannot prove coverage of every block.

To update an input in place, assign to its slices. Untouched blocks retain their values. The runtime records the write for scheduling even when the function returns nothing.

`x.multicast()` distributes a shared input, or an L1 value, to all workers. Use `to=bh.core.row` or `to=bh.core.col` for groups that account for partially populated grids. Use `bh.rect(x, y, width, height)` for a custom group. The default root is its first worker. All members must agree on the group, root, input slice and loop bounds. A mismatch can hang the workers.

`l.send(to=(x, y))` is a point-to-point transfer, `l.gather(root=, at=, count=)` collects worker contributions into slots at a root, and `l.exchange()` swaps a block with the paired card. When the routing depends only on `bh.core`, the compiler evaluates it for every worker and rejects mismatched peers, roots and slots.

## Dst arithmetic and precision

Python arithmetic and comparisons operate lane by lane on Dst values. The math functions use tinygrad's names and exist as methods and as free functions, so `x.exp()` and `bh.exp(x)` are the same op: `exp`, `exp2`, `log`, `log2`, `recip`, `sqrt`, `rsqrt`, `sigmoid`, `silu`, `tanh`, `gelu`, `maximum`, `minimum`. Pass `fast=True` for the cheaper approximation where one exists. Use `bh.stack(a, b)` to add a leading axis.

| Expression | Result |
| --- | --- |
| `x.sum(over=bh.cols)` | Each face's row sums repeated across 16 columns |
| `x.sum(over=bh.rows)` | One 1×16 row per face |
| `x.sum()` | The total repeated in every lane of a 1×16 row |
| `x.bcast(row=3)` | Row 3 repeated across 16 rows |
| `x.bcast(col=0)` | Column zero repeated across each row |
| `x.bcast(row=3, col=0)` | Element (3, 0) repeated across each face |

`max` takes the same axes. [Gated DeltaNet](../examples/gdn.py) combines reductions, broadcasts and pointwise math.

Integer and bit work uses the same values with `x.cast(dtypes.i32)`, `x.bitcast(dtypes.i32)`, `&`, `|`, `^`, `<<`, `>>`, and `~` on a predicate. The raw SFPU intrinsics `bh.sfpu.exexp(x)`, `exman`, `setexp`, `ror8` and `lut6` take Dst values too.

`bh.lane_row()` and `bh.lane_col()` are zero-based i32 coordinates that restart at each face. For instance, `bh.where(bh.lane_row() >= bh.lane_col(), x, -1e30)` keeps the lower triangle of each face. `bh.lane()` counts elements from zero within each group of four rows.

`bh.splat(rem)` copies an RV32 integer into a 1×16 i32 Dst value. Use `bh.splat(rem, shape=x.shape)` to fill a larger value. For a runtime column limit, write `bh.where(bh.lane_col() < bh.splat(rem, shape=x.shape), x, 0.)`.

**SFPU passes.** One pass loads its operands from Dst into LRegs, computes, and stores its results. The compiler chooses the passes. You write the math, and what is left to you is where the Dst values come from:

- Any other verb that touches Dst ends a run of lane operations: an unpack, a reduction, a broadcast, an `mvmul`, a pack. Passes are chosen inside a run, so unpack the operands first when the whole expression should be able to become one pass.
- Inside a run the compiler searches for the cheapest split into passes. It starts from one pass per operation and takes the merge that saves the most Tensix words until none saves any. Each candidate is compiled, so the eight LRegs, the one `lut6` table, constant placement, SFPNOPs and two-way interleaving are all priced.
- A pass may store several results. A value that is read twice is computed once in LRegs and is stored only if something outside the pass reads it.
- An expression that needs more than eight LRegs is split where that costs least. There is no error to fix by hand.
- `fast=True` lets the compiler pick the cheapest approximation. Alone in a pass, with an operand nothing reads again, a fast function runs as an SFPLOADMACRO. That form is coarser than the same function compiled into LRegs: about 3% for `exp` and `exp2`, and 9 bits for `recip`. [The precision report](6-formalization.md) names the form each one got.
- `v.eval()` is a hint that keeps `v` out of the pass that reads it.

In a graph kernel (`bh.kernel(fn)`, see [examples/authored.py](../examples/authored.py)) the frontend makes the runs for you. Math there is written only as methods, `(a + b).exp()`, `x.maximum(y)`, `pred.where(a, b)`, `acc + a @ b`, the FPU elementwise ops on two L1 values `a.elwadd(b)`, `a.elwsub(b)` and `a.elwmul(b, fidelity=)` (they run at L1 bandwidth with TF32 operands, where `a + b`, `a - b` and `a * b` are the FP32 SFPU ops; one operand may be transposed, for a difference the left one; `acc + a.elwmul(b)` accumulates like `acc + a @ b`), and the sources and constants `bh.zeros`, `bh.full`, `bh.splat`, `bh.stack`, `bh.lane_row()` and `bh.sfpu.*` need no builder. `bh.const(1 / 127, "inv_scale")` is the number with a name that UIR prints. It is pure: identical expressions are one node, and math that no read, write, pack, collective or `carry.next` reaches is never emitted. At each such effect the compiler emits the math it needs, together with the lane math a later effect needs that extends it, as long as the extra operands fit Dst. Each group runs its reductions and broadcasts as early as their inputs allow and its lane operations contiguously, so a run is as large as the expression allows, wherever the statements stand. A read happens at its first use, in program order. Graph kernels write no clamps: `l1.scalar(i)` loads an i32 of unknown range, and indexing a buffer axis with it clamps it to the axis. A `g.param(name)` takes the bounds of every buffer axis it indexes, intersected with any you give, and the launch checks the value on the host. Give a lower bound yourself when the arithmetic needs one, as `pos // 16` does.

The choice is written into the trace. Where a run has more than one lane operation, each carries the number of its pass, and UIR prints it as `pass=3`. Editing those numbers in UIR overrides the search: operations in one run that share a number become one pass.

FP32 can unpack directly to Dst. Going through SrcA or SrcB truncates to TF32 precision, including `x.unpack_dst(T=True)`. Transposition operates within full faces.
