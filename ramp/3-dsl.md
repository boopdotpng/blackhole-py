# Writing a Blackhole kernel

A Python function describes one worker. You decide what to load, which workers cooperate, and how much work each block does. The compiler assigns L1 addresses, register banks, Dst rows, ring depths and synchronization between the five RISCs. All Python examples in this guide compile offline from the repository root.

```python
import tinybh as bh
from tinybh import dtypes

@bh.kernel
def activate(g, x, bias):
  out = g.dram(x)
  b = g.eval(bias.read())
  for i in g.shard(x.shape[0]):
    out[i] = (x[i].read() + b).silu()
  return out

inputs = bh.Buffer((150, 16, 16), dtypes.bf16), bh.Buffer((16, 16))
activate.explain(*inputs, grid=bh.P100A)
```

`bh.Buffer` describes a DRAM input. `bh.l1(shape, dtype)` describes data already resident on each worker. Dtypes default to FP32. Pass live buffers instead of descriptors to launch with `activate(x, bias)`. Use `activate.build(*inputs)` to keep a particular specialization and `activate.lower(*inputs, to="trace")` to inspect [UIR](5-uir.md). A function with static options after `*` can bind them with `bh.kernel(fn, cores=4, size=8)` or `kernel.specialize(size=8)`. Launch keywords supply runtime scalars.

## Workers, shapes and addresses

`@bh.kernel` selects every available worker on the input device, defaulting to P150 offline. `cores=4` selects the first four workers and `cores=dev.all` binds a device. `g.core.id == g.core.x * g.grid.rows + g.core.y`. `g.shard(n)` gives each worker a contiguous chunk. On a P100A with 118 workers the first 32 process two of the 150 blocks above, the rest process one. `g.shard(m, n)` splits the flattened range and yields pairs.

The last two dimensions are height and width **in elements**. Earlier axes select blocks. For instance, `(4, 1, 16)` holds four independently indexed vectors and `(1, 64)` holds one vector of equal total size. `x.view(4, 1, 16)` changes the grouping without moving bytes. Each native face has 16 columns and 1, 2, 4, 8 or 16 rows. Larger heights are multiples of 16. BFP4 and BFP8 require full faces. `storage_shape` includes exponent bytes. Upload a dense matrix with `bh.Buffer.from_numpy(a, tilize=True)` or prepacked faces with `layout=bh.TILED`.

`g.param("pos", 0, n)` declares a launch scalar in `[0, n)`. The compiler intersects explicit bounds with the axes a parameter indexes and the host checks them before launch. Give division and remainder nonnegative inputs. Loop indices and `g.when` predicates also narrow ranges. `tile.scalar(i)` reads a signed RV32 word from contiguous i32/u32 L1 in face order. When a loaded word or a carried scalar indexes a buffer, the compiler clamps it to the axis. Use `g.store_l1(tile, i, value)` or `tile.store_l1(i, value)` for a word store.

## Movement and math

```text
DRAM --read--> L1 --unpack--> SrcA/SrcB/Dst --math--> Dst --pack--> L1 --write--> DRAM
     BRISC        TRISC0                    TRISC1        TRISC2       NCRISC
```

Reads, packs, writes and communication are ordered effects. Math is lazy. The graph shares identical expressions, drops unused ones and emits the math each effect needs. `g.eval(x)` materializes a value in Dst at that point. In `activate` the bias stays in Dst across iterations. `x.eval()` on lane math keeps it out of the SFPU pass that consumes it.

```python
@bh.kernel(cores=1)
def project(g, x, w):
  a, b = x.read(), w.read()
  k = g.range(x.shape[0])
  y = g.dram((1, 64))
  y[...] = (a[k] @ b[k]).sum(k)
  return y

args = bh.Buffer((8, 1, 16), dtypes.bf16), bh.Buffer((8, 16, 64), dtypes.bf16)
project.explain(*args)
```

This computes a 128-element vector times a 128×64 matrix. `g.range(n)` creates a positive reduction axis. Keep movement outside it. For a streamed product, use `for i, s in g.loop(n, carry=dict(acc=bh.zeros(shape)))` and `s.next(acc=s.acc + x[i].read() @ w[i].read())`. Both forms use the matrix engine. `a.matmul(b, T=True, fidelity=3)` transposes the right operand within each full face and requests three fidelity phases. `a @ b.T` uses the default fidelity for the dtypes.

`a.elwadd(b)`, `a.elwsub(b)` and `a.elwmul(b, fidelity=...)` use the FPU on matching full L1 faces. Only SrcA can be transposed, so a difference can transpose its left operand. FP32 inputs passing through SrcA/B lose precision to TF32. Regular `+`, `-` and `*` use the SFPU and can load FP32 directly into Dst. `g.eval(x, via_srca=True)` explicitly selects the SrcA path.

## Loops, branches and persistent state

Python `range` unrolls at trace time. `g.loop(n)` emits a counted device loop, including zero trips. `g.blocks(n, size, first=..., last=...)` peels optional boundary blocks, yields full spans and handles a short remainder. Index a leading axis with a span directly. [Peak matmul](../examples/matmul_peak.py) uses this to overlap multicast, matrix work and output writes.

```python
@bh.kernel(cores=1)
def offsets(g, counts):
  limit = g.param("limit", 0, 17)
  x = counts.read()
  y = g.l1(counts)
  for i, s in g.while_loop(lambda i, s: (i < limit) & (x.scalar(i) != 0),
                           max_trips=16, carry=dict(total=0)):
    y.store_l1(i, s.total)
    s.next(total=s.total + x.scalar(i))
  y.store_l1(16, s.total)
  return y

offsets.explain(bh.Buffer((2, 16), dtypes.i32))
```

`while_loop` tests before each trip and stops at a positive static `max_trips`. The condition takes `i`, or `i, s` with a carry. Keep the predicate free of effects. In this example only the visited prefix and word 16 are initialized. Both loop forms accept tiles and RV32 integers in one `carry` dictionary. `s.next(...)` updates them simultaneously. After the loop `s.total` is the final value, or its initial value for zero trips. A temporary made inside a region cannot escape it.

Use `with g.when(pred):` followed by an optional `with g.otherwise():` for conditional effects. `pred.where(a, b)` selects per worker for a scalar predicate and per element for a lane predicate. Use `bh.splat(i, shape).cast(dtypes.f32)` to include an RV32 integer in floating-point math. Pure sources such as `bh.zeros(shape)` and `bh.full(shape, value)` acquire a graph when combined with another graph value, assigned to a buffer or passed to `g.eval`.

## Outputs and memory

* `g.dram(shape, dtype)` creates a shared output. Write every block once and return the whole buffer. Use an input for in-place or dynamic DRAM updates. The runtime tracks writes even when the function returns nothing. Coverage of every output block is the author's responsibility.
* `g.l1(shape, dtype)` allocates uninitialized worker scratch. Returning the allocation makes it persistent. Read one worker with `result.numpy(worker=0)`.
* `out[i] = expr` packs math to the output dtype. `v.pack(dtype, to=buf[i], add=pred, relu=True)` makes conversion and conditional L1 accumulation explicit. `buf[i] += v` initializes a fresh slot on its first visit. FP16 L1 accumulation can produce NaNs, so use BF16 or FP32. BF16 defaults to nearest rounding unless `add` is present. `round=` overrides this. `layout=bh.ROW_MAJOR` packs a horizontal strip.
* `x.read()` inside a loop can use up to eight outstanding transfers. Placement shrinks automatic rings to fit and reuses L1 between disjoint lifetimes. Set `depth=1` to opt out of double buffering. Explicit depths stay fixed. `explain()` lists ring sizes, handoffs and loop optimizations.

## Communicating between workers

`x.mcast(to=g.core.row)` distributes a DRAM or L1 block across a row. `g.core.col` and `g.core.all` also account for partial grids. `bh.rect(x, y, w, h)` defines a rectangle. All participants must agree on the group, root, input slice and number of calls. `x.send(to=(x, y), source=...)` exchanges L1 blocks between peers, `x.gather(root=..., at=..., count=...)` fills slots at a root, and `x.exchange()` swaps with a paired card.

`x.l1_copy()` makes a bitwise local NoC copy, including BFP exponent bytes. To let peers pull a cache, allocate `w = g.l1(shape, dtype, shared=True)`, fill it, then call `g.barrier(g.core.col)` outside control flow. The barrier publishes initialized shared storage as read-only. `w.from_core(g.core.x, 0).read()` pulls from the column leader. `w.remote_read(peer)` accepts a logical worker ID or coordinate pair inside the published group.

```python
@bh.kernel(cores=3)
def stream(g, x):
  out = g.dram(x)
  workers = g.core[1:]
  ch = g.channel((16, 16), x.dtype, depth=2, src=0, dst=workers)
  with g.role(0):
    for i in g.loop(x.shape[0]): ch.push(x[i].read(), to=1 + i % 2)
  with g.role(workers) as rank:
    for i in g.loop(x.shape[0] // 2): out[2 * i + rank] = ch.pop().silu()
  return out

stream.explain(bh.Buffer((32, 16, 16)))
```

A channel has one bounded FIFO per sender/receiver pair. Specify `from_=` when a receiver can hear from several workers. The compiler checks roles, static peers, counts, cycles and blocked queues. This example requires an even number of blocks. A sender waits for space, and a receiver returns a credit after copying the message. All workers share one image with role-specific branches.

For data-dependent dispatch, `inbox, n = token.route(to_core=expert, capacity=cap, group=g.core.all)` sends one block per worker. Every group member must participate. A target outside the group drops the block. Atomic reservation keeps at most `cap` arrivals in unspecified order. Only `inbox[0:n]` is initialized. Consume the prefix with `for i in g.loop(n)`. See [the communication tests](../tests/test_primitives.py).

## Lane operations

* Use methods such as `x.exp()`, `x.rsqrt()`, `x.silu()`, `x.maximum(y)` and `x.cast(dtypes.i32)`. `fast=True` opts into cheaper approximations where available. `bh.const(1 / 127, "inv_scale")` names an FP32 constant in UIR. `bh.stack(a, b)` adds a leading axis.
* `x.sum(over=bh.cols)` repeats each face's row sums across 16 columns. `over=bh.rows` produces one row per face. `x.sum()` repeats the total in a 1×16 row. `max` takes the same axes. `x.bcast(row=0)` repeats a row and `x.bcast(col=0)` repeats the first column. [Gated DeltaNet](../examples/gdn.py) uses both.
* `bh.lane_row()` and `bh.lane_col()` restart at each face. `(bh.lane_row() >= bh.lane_col()).where(x, -1e30)` masks the upper triangle. `bh.sfpu` exposes lane intrinsics.
* `shift_rows(by)` shifts down and `shift_cols(by)` shifts right within a face. Negative distances reverse direction and vacated lanes become zero. `swap_adjacent()` swaps column pairs. `x.rope(cos, sin)` applies interleaved rotary embeddings with cosine and sine repeated across each pair.
* `x.sort(descending=True)` sorts each 16-column row with ten bitonic compare-exchange steps. `x.sort_step(distance, size)` exposes one stage. Shuffles require unpadded faces and sorting takes floating-point values.

The compiler fuses consecutive lane math into passes that fit eight LRegs. A pass may store several outputs. Matrix work, reductions, broadcasts, unpacks and packs end a run. Inspect `pass=` in [UIR](5-uir.md) to see the chosen grouping. [The precision guide](6-formalization.md) covers the impact of precision choices.
