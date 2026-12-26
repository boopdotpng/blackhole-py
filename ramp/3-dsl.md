# Writing a Blackhole kernel

A kernel describes one worker. Python runs the body once per trace. Each worker's five RISCs then execute the resulting program with their own worker ID. Try the following snippets from the repository root without opening a device.

## Follow a tile

```python
from tinybh import Tile, bf16, dram, f32, kernel, noc, pack, shard, silu, unpack

@kernel(cores=4)
def activate(x: Tile[bf16, "n"], bias: Tile[f32]):
  out = dram.alloc(x)
  b = unpack.dst(noc.read(bias))
  for i in shard(x.tiles[0]):
    v = unpack.dst(noc.read(x[i], stages=2))
    out[i] = pack(silu(v + b), dtype=bf16)
  return out

activate.explain(n=11)
```

1. `dram.alloc(x)` declares a fresh output with the shape and dtype of `x`. Inputs are immutable. Each output tile must be written exactly once across all workers.
2. Each worker reads the bias once into L1 and unpacks it into Dst. With 11 tiles, the four workers process 3, 3, 3 and 2 tiles. The two-slot input ring lets DMA run one tile ahead.
3. The SFPU adds the bias, applies SiLU and rounds to BF16. Selection can fuse all three into one instruction sequence.
4. `pack` writes L1. Assignment to `out[i]` emits `noc.write(..., to=out[i])`. Return every allocated output once.

For a single worker writing a whole result, `return noc.write(pack(v))` allocates the matching DRAM output. For a separate L1 result on each worker, use `return pack(v)`. Read a worker's shard with `result.numpy(worker=0)`. A tuple can return several buffers.

In `Tile[f32, 2, 3]`, `x.tiles == (2, 3)` and `x.face == (16, 16)`. Indexing selects whole faces. `Row[bf16, 8]` has eight 1×16 faces. `L1[Row[bf16, 8]]` describes data already resident on each participating worker. A BF16 16×16 face takes 512 bytes.

Use symbolic names like `"n"` for dimensions shared by arguments. Supply their sizes to `.lower()` or `.compile()` for offline compilation. Calling a kernel on live `Buffer` arguments infers the dimensions and runs the program. Inside `@jit` the call records a launch for replay.

## Carry values through a loop

```python
from tinybh import L1, Row, dst, fold, fpu

@kernel(cores=1)
def two_products(x: L1[Row[bf16, 8]], w: Tile[bf16, 2, 8, 4]):
  def step(k, a, b):
    left = unpack.b(x[k])
    return (
      fpu.mvmul(a, left, unpack.a(noc.read(w[0, k]))),
      fpu.mvmul(b, left, unpack.a(noc.read(w[1, k]))),
    )

  products = fold(8, (dst.zeros(Row[f32, 4]), dst.zeros(Row[f32, 4])), step)
  return noc.write(pack(dst.stack(products)))

two_products.compile()
```

`fold(n, init, fn)` traces `fn` once. A single Dst value gives `fn(i, acc)`. A tuple gives `fn(i, a, b, ...)`. Return the same structure, face dimensions, shape, dtype and valid extent. Each iteration sees the previous iteration's results together. A worker with zero trips gets `init`. The compiler can reuse a dead accumulator's rows even though `fpu.mvmul` returns a new value.

- Use `for i in loop(n):` for a device loop without carried state. Python `range` unrolls at trace time.
- Use `cond(core.id < 2, lambda: a, lambda: b)` to return Dst values. Both functions trace once. Each worker executes one branch.
- Use `with on(pred):` for conditional work without a result and `where(pred, x, y)` for scalar index selection. Python `if` requires a concrete condition.

The two multiplies share SrcB. Selection releases SrcA after each multiply and SrcB after the second. Each bank holds up to four faces. Finish using a bank within its control region. Use L1 indexing for dynamic selection, including a strided column such as `left[:, k]` in [matmul](../examples/fold_matmul.py). Dst offsets must be static.

## Share inputs and carry L1 blocks

Use `noc.read(x, multicast=all_cores())` for one shared DRAM read. For independent row or column groups, pass `rect(x, y, width, height, root=coord(rx, ry), noc=0)` or select NoC1. Every member must agree on the group, root, input slice and loop bounds. A 2D DRAM slice with a gap between contiguous rows, such as `b[core.x, :, start:start + size]`, is consumed directly by `noc.read`.

A large result can stay in L1 across K slabs. In [peak matmul](../examples/matmul_peak.py), the fold body traces a generator once. Each trip through its nested loops produces one block.

```python
def blocks(s, prev):
  for r in loop(rm):
    for j in loop(rn):
      yield pack(product(s, r, j), add=prev[r, j])

partial = fold(slabs, L1[Tile[bf16, rm, rn, 4, 4]], blocks)
```

The descriptor represents a zero start and requires at least one slab. The first pack overwrites its block. Later packs accumulate in L1 using the hardware BF16 conversion. The nested loop sizes and indices must match the leading axes of the carry in order. Only the corresponding pack may consume the previous value. A private 16-face Dst product can alternate halves automatically so math and packing overlap.

## Work with Dst values

Arithmetic, comparisons and `where` operate lane by lane. For example, `where(v < 0., -v, v)` computes `abs(v)`. Use `v.cast(i32)` to truncate toward zero and `.cast(f32)` before packing. The compiler can keep the expression in SFPU registers or store intermediate predicates and integers in Dst.

Indexing a strip selects a face. Python `sum(strip)` adds faces at corresponding positions along the first tile axis. `dst.stack(values)` adds a leading tile axis. Arithmetic can reuse a single face across a strip of matching face height. Both `strip[0]` and `strip[:1]` work, so a `Tile[f32]` bias needs no extra indexing.

| Operation | Result |
|---|---|
| `sfpu.sum(x, over=cols)` | One sum per row, repeated across its 16 columns |
| `sfpu.sum(x, over=rows)` | One 1×16 row per face |
| `sfpu.sum(x)` | One 1×16 row containing the total in every lane |
| `x.bcast(rows, row=3)` | Row 3 of each face repeated across 16 rows |
| `x.bcast(cols)` | Column zero repeated across each row |
| `x.bcast(Broadcast.SCALAR, row=3)` | Element (3, 0) repeated across each face |
| `x.elem[3]` | Lane 3 of one L1 or Dst row, repeated across a row |

`sfpu.max` accepts the same axes. The row and element indices are static. [Gated DeltaNet](../examples/gdn.py) combines these operations to compute a fresh state and output. Run `flock /tmp/tt-device.lock python3 -m examples.gdn --check` to compare three decode steps against NumPy and check that each input state is unchanged.

## Accumulate in L1

A fold can carry a private tiled pack. For example, given a positive static `n` and L1 blocks `x`, this returns their sum in L1.

```python
first = pack(unpack.dst(x[0]))
return fold(n - 1, first, lambda i, prev: pack(unpack.dst(x[i + 1]), add=prev))
```

The packer adds in the accumulator's format (FP32, BF16 or FP16). With `add=(prev, pred)` it overwrites on false and adds on true. The compiler reuses the whole L1 slot at the previous value's last use. Inputs, slices, staged rings and values still needed elsewhere cannot serve as accumulators.

## Precision and tails

FP32 L1 tiles can unpack directly to Dst. Passing through SrcA or SrcB truncates FP32 to TF32 precision. This includes `unpack.dst(x, T=True)`, which transposes full faces through SrcA. `pack` supports FP32, BF16, FP16 and FP8 E4M3, plus BFP4 and BFP8 in groups of one to four full tiled faces. Use `pack(v, layout=ROW_MAJOR)` for a contiguous horizontal strip in L1. The matrix path selects fidelity from the input formats. Pointwise SFPU functions use the full implementation by default. Request a faster approximation explicitly, for example `sfpu.exp2(v, approx="fast")`. Use `sfpu.map(lambda x: x * x + 1., v)` for a custom lane expression.

`sfpu.row_max` and `sfpu.row_sum` broadcast a reduction across the 16 columns of each face. [Online softmax](../examples/online_softmax.py) carries a running maximum, normalizer and weighted sum. The attention kernel in the same file computes both matrix products and keeps the normalizer in FP32 while SrcB receives TF32 probabilities.

[sum_exp](../examples/activate.py) accepts a tiled single row, for example a `Buffer.from_numpy(x, face=1, tilize=True)` with `x.shape == (1, 100)`. The last face has four live lanes. The reduction masks the other twelve **after** exponentiation because exp(0) is 1.

See [the compiler walkthrough](4-compiler.md) to inspect a pass or change an instruction.
