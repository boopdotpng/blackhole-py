# Writing a Blackhole kernel

A kernel describes one worker. Python runs the body once per trace. Each worker's five RISCs then execute the resulting program with their own worker ID. Try the following snippets from the repository root without opening a device.

## Follow a tile

```python
from tinybh import Tile, bf16, dram, f32, kernel, noc, pack, shard, silu, unpack

@kernel(cores=4)
def activate(x: Tile[bf16, "n"], bias: Tile[f32]):
  out = dram.alloc(x)
  b = unpack.dst(noc.read(bias[0]))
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

  a, b = fold(8, (dst.zeros(Row[f32, 4]), dst.zeros(Row[f32, 4])), step)
  out = dram.alloc(Row[f32, 2, 4])
  out[0] = pack(a)
  out[1] = pack(b)
  return out

two_products.compile()
```

`fold(n, init, fn)` traces `fn` once. A single Dst value gives `fn(i, acc)`. A tuple gives `fn(i, a, b, ...)`. Return the same structure, face dimensions, shape, dtype and valid extent. Each iteration sees the previous iteration's results together. A worker with zero trips gets `init`. The compiler can reuse a dead accumulator's rows even though `fpu.mvmul` returns a new value.

- Use `for i in loop(n):` for a device loop without carried state. Python `range` unrolls at trace time.
- Use `cond(core.id < 2, lambda: a, lambda: b)` to return Dst values. Both functions trace once. Each worker executes one branch.
- Use `with on(pred):` for conditional work without a result and `where(pred, x, y)` for scalar index selection. Python `if` requires a concrete condition.

The two multiplies share SrcB. Selection releases SrcA after each multiply and SrcB after the second. Each bank holds up to four faces. Finish using a bank within its control region. Use L1 indexing for dynamic selection, including a strided column such as `left[:, k]` in [matmul](../examples/fold_matmul.py). Dst offsets must be static.

## Precision and tails

FP32 L1 tiles can unpack directly to Dst. Passing through SrcA or SrcB truncates FP32 to TF32 precision. The matrix path selects fidelity from the input formats. Pointwise SFPU functions use the full implementation by default. Request a faster approximation explicitly, for example `sfpu.exp2(v, approx="fast")`. Use `sfpu.map(lambda x: x * x + 1., v)` for a custom lane expression.

`sfpu.row_max` and `sfpu.row_sum` broadcast a reduction across the 16 columns of each face. [Online softmax](../examples/online_softmax.py) carries a running maximum, normalizer and weighted sum. The attention kernel in the same file computes both matrix products and keeps the normalizer in FP32 while SrcB receives TF32 probabilities.

[sum_exp](../examples/activate.py) accepts a tiled single row, for example a `Buffer.from_numpy(x, face=1, tilize=True)` with `x.shape == (1, 100)`. The last face has four live lanes. The reduction masks the other twelve **after** exponentiation because exp(0) is 1.

See [the compiler walkthrough](4-compiler.md) to inspect a pass or change an instruction.
