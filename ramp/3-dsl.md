# Writing a Blackhole kernel

A kernel describes one worker. Python runs the body once per trace. Each worker's five RISCs then execute the resulting program with their own worker ID. Try the following snippets from the repository root without opening a device.

## Choose workers

`@bh.kernel` uses all workers on the input device. For a fixed subset, `@bh.kernel(cores=4)` runs the first four workers. All live inputs must belong to the same device. With no live inputs, offline lowering defaults to `bh.P150`. Pass `grid=bh.P100A` to try a smaller target.

```python
import tinybh as bh

@bh.kernel
def activate(x: bh.Tile[bh.bf16, "n"], bias: bh.Tile[bh.f32]):
  out = bh.dram.alloc(x)
  b = bh.load(bias)
  for i in bh.shard(x.tiles[0]):
    out[i] = bh.silu(bh.load(x[i]) + b)
  return out

activate.explain(n=150, grid=bh.P100A)
```

On hardware, `dev = bh.device(1)` opens the second visible card. Pass `device=dev` to `bh.Buffer.from_numpy` to put inputs there. Use `@bh.kernel(cores=dev.all)` to bind a kernel to that card, including a kernel with no inputs. The same selection works in `@bh.raw_kernel` and `bh.Buffer.l1(bh.Tile[bh.f32], cores=dev.all)`.

`len(dev.all)` counts compute workers. Reserving one command processor and one DMA core leaves 118 workers on a 120-tile card and 138 on a 140-tile card. In the kernel, `bh.core.count` gives the launch size and `bh.core.grid` gives the target geometry. The worker ID is `bh.core.x * bh.core.grid.rows + bh.core.y`.

## Follow a tile

The activation kernel reads its bias once per worker. `bh.shard` gives the first 32 workers two tiles each and the other 86 workers one each. `bh.load` transfers a DRAM tile through L1 into Dst, using a two-stage ring inside the loop. Loading an L1 tile only unpacks it. For explicit staging or SrcA/SrcB operands, use `bh.noc.read` and `bh.unpack` separately.

`bh.dram.alloc(x)` declares a fresh output matching the shape and dtype of `x`. Assignment packs the Dst value into the output format and issues the DRAM write. Here the SFPU can fuse the add, SiLU and BF16 rounding. Assigning an existing L1 value to DRAM only issues the write.

To return separate L1 buffers on each worker, assign directly to the local result.

```python
@bh.kernel
def double(x: bh.L1[bh.Tile[bh.f32]]):
  out = bh.L1.alloc(x)
  out[...] = bh.load(x) * 2
  return out

double.compile(grid=bh.P100A)
```

Use `result.numpy(worker=0)` to read one worker's shard. An assignment to an L1 output packs directly into that buffer. You can also return a whole terminal L1 value such as `bh.noc.read(x)`. For a single worker, `bh.noc.write(value)` creates and writes a whole DRAM result.

Declare outputs outside control flow and return each buffer once, using a tuple for multiple results. Inputs are immutable and allocated outputs are write-only. Write each fresh DRAM tile exactly once across the launch and each local tile once per worker. The tracer catches missing buffers and some duplicate writes. It does not enumerate tiles to prove coverage. Use `bh.dram.update(x)` for sparse writes that preserve untouched input tiles.

In `bh.Tile[bh.f32, 2, 3]`, `x.tiles == (2, 3)` and `x.face == (16, 16)`. Indexing selects whole faces. `bh.Row[bh.bf16, 8]` has eight 1×16 faces. `bh.L1[bh.Row[bh.bf16, 8]]` describes data already resident on each participating worker. A BF16 16×16 face takes 512 bytes.

Use symbolic names like `"n"` for dimensions shared by arguments. Supply their sizes to `.lower()` or `.compile()` for offline compilation. Calling a kernel on live `bh.Buffer` arguments infers the dimensions and runs the program. Inside `@bh.jit` the call records a launch for replay.

## Carry values through a loop

```python
import tinybh as bh

@bh.kernel(cores=1)
def two_products(x: bh.L1[bh.Row[bh.bf16, 8]], w: bh.Tile[bh.bf16, 2, 8, 4]):
  def step(k, a, b):
    left = bh.unpack.b(x[k])
    return (
      bh.fpu.mvmul(a, left, bh.unpack.a(bh.noc.read(w[0, k]))),
      bh.fpu.mvmul(b, left, bh.unpack.a(bh.noc.read(w[1, k]))),
    )

  products = bh.fold(8, (bh.dst.zeros(bh.Row[bh.f32, 4]), bh.dst.zeros(bh.Row[bh.f32, 4])), step)
  return bh.noc.write(bh.dst.stack(products))

two_products.compile()
```

`bh.fold(n, init, fn)` traces `fn` once. A single Dst value gives `fn(i, acc)`. A tuple gives `fn(i, a, b, ...)`. Return the same structure, face dimensions, shape, dtype and valid extent. Each iteration sees the previous iteration's results together. A worker with zero trips gets `init`. The compiler can reuse a dead accumulator's rows even though `bh.fpu.mvmul` returns a new value.

- Use `for i in bh.loop(n):` for a device loop without carried state. Python `range` unrolls at trace time.
- Use `bh.cond(bh.core.id < 2, lambda: a, lambda: b)` to return Dst values. Both functions trace once. Each worker executes one branch.
- Use `with bh.on(pred):` for conditional work without a result and `bh.where(pred, x, y)` for scalar index selection. Python `if` requires a concrete condition.

The two multiplies share SrcB. Selection releases SrcA after each multiply and SrcB after the second. Each bank holds up to four faces. Finish using a bank within its control region. Use L1 indexing for dynamic selection, including a strided column such as `left[:, k]`. Dst offsets must be static.

## Share inputs and carry L1 blocks

Use `bh.noc.read(x, multicast=bh.all_cores())` for one shared DRAM read. For independent row or column groups, pass `bh.rect(x, y, width, height, root=bh.coord(rx, ry), noc=0)` or select NoC1. Every member must agree on the group, root, input slice and loop bounds. The author owns that agreement. A mismatch can hang the workers. The tracer checks the route form and static limits without simulating every member. A 2D DRAM slice with a gap between contiguous rows, such as `b[bh.core.x, :, start:start + size]`, is consumed directly by `bh.noc.read`.

A large result can stay in L1 across K slabs. In [peak matmul](../examples/matmul_peak.py), the fold body traces a generator once. Each trip through its nested loops produces one block.

```python
def blocks(s, prev):
  for r in bh.loop(rm):
    for j in bh.loop(rn):
      yield bh.pack(product(s, r, j), add=prev[r, j])

partial = bh.fold(slabs, bh.L1[bh.Tile[bh.bf16, rm, rn, 4, 4]], blocks)
```

The descriptor represents a zero start and requires at least one slab. The first pack overwrites its block. Later packs accumulate in L1 using the hardware BF16 conversion. The nested loop sizes and indices must match the leading axes of the carry in order. Only the corresponding pack may consume the previous value. A private 16-face Dst product can alternate halves automatically so math and packing overlap.

## Work with Dst values

Arithmetic, comparisons and `bh.where` operate lane by lane. For example, `bh.where(v < 0., -v, v)` computes `abs(v)`. Use `v.cast(bh.i32)` to truncate toward zero and `.cast(bh.f32)` before packing. The compiler can keep the expression in SFPU registers or store intermediate predicates and integers in Dst.

Indexing a strip selects a face. Python `sum(strip)` adds faces at corresponding positions along the first tile axis. `bh.dst.stack(values)` adds a leading tile axis. Arithmetic can reuse a single face across a strip of matching face height. Both `strip[0]` and `strip[:1]` work, so a `bh.Tile[bh.f32]` bias needs no extra indexing.

| Operation | Result |
|---|---|
| `bh.sfpu.sum(x, over=bh.cols)` | One sum per row, repeated across its 16 columns |
| `bh.sfpu.sum(x, over=bh.rows)` | One 1×16 row per face |
| `bh.sfpu.sum(x)` | One 1×16 row containing the total in every lane |
| `x.bcast(bh.rows, row=3)` | Row 3 of each face repeated across 16 rows |
| `x.bcast(bh.cols)` | Column zero repeated across each row |
| `x.bcast(bh.Broadcast.SCALAR, row=3)` | Element (3, 0) repeated across each face |
| `x.elem[3]` | Lane 3 of one L1 or Dst row, repeated across a row |

`bh.sfpu.max` accepts the same axes. The row and element indices are static. [Gated DeltaNet](../examples/gdn.py) combines these operations to compute a fresh state and output. Run `flock /tmp/tt-device.lock python3 -m examples.gdn --check` to compare three decode steps against NumPy and check that each input state is unchanged.

## Accumulate in L1

A fold can carry a private tiled pack. For example, given a positive static `n` and L1 blocks `x`, this returns their sum in L1.

```python
first = bh.pack(bh.unpack.dst(x[0]))
return bh.fold(n - 1, first, lambda i, prev: bh.pack(bh.unpack.dst(x[i + 1]), add=prev))
```

The packer adds in the accumulator's format (FP32, BF16 or FP16). With `add=(prev, pred)` it overwrites on false and adds on true. The compiler reuses the whole L1 slot at the previous value's last use. Inputs, slices, staged rings and values still needed elsewhere cannot serve as accumulators.

## Precision and tails

FP32 L1 tiles can unpack directly to Dst. Passing through SrcA or SrcB truncates FP32 to TF32 precision. This includes `bh.unpack.dst(x, T=True)`, which transposes full faces through SrcA. `bh.pack` supports FP32, BF16, FP16 and FP8 E4M3, plus BFP4 and BFP8 in groups of one to four full tiled faces. Use `bh.pack(v, layout=bh.ROW_MAJOR)` for a contiguous horizontal strip in L1. The matrix path selects fidelity from the input formats. Pointwise SFPU functions use the full implementation by default. Request a faster approximation explicitly, for example `bh.sfpu.exp2(v, approx="fast")`. Use `bh.sfpu.map(lambda x: x * x + 1., v)` for a custom lane expression.

`bh.sfpu.row_max` and `bh.sfpu.row_sum` broadcast a reduction across the 16 columns of each face. For a padded single row, consider a `bh.Buffer.from_numpy(x, face=1, tilize=True)` with `x.shape == (1, 100)`. The last face has four live lanes. The reduction masks the other twelve **after** exponentiation because exp(0) is 1.

See [the compiler walkthrough](4-compiler.md) to inspect a pass or write the five streams directly.
