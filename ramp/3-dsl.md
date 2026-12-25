# Writing a Blackhole kernel

A kernel is a Python function that describes what one worker does. All launched workers run the same function. Their coordinates select different data and communication partners. Python builds a schedule once per specialization. The five RISCs execute that schedule independently on the card.

## Follow a tile

Run this example from the repository root. It compiles and explains a kernel without opening a device.

```python
from tinybh import Tile, bf16, dram, f32, kernel, noc, pack, shard, silu, unpack

@kernel(cores=4)
def activate(x: Tile[bf16, "n"], bias: Tile[f32]):
  y = dram.alloc(x.spec)
  b = unpack.dst(noc.read(bias))
  for i in shard(x.tiles[0]):
    local = noc.read(x[i], stages=2)
    v = unpack.dst(local)
    noc.write(pack(silu(v + b), dtype=bf16), to=y[i])
  return y

activate.compile(n=11)
activate.explain(n=11)
```

Read the body in data-flow order.

1. `dram.alloc` declares an output. The caller supplies storage for the inputs and receives the returned output.
2. `noc.read` transfers DRAM bytes to worker-local L1. The first read runs once per worker. The second uses a ring of two L1 slots to overlap loads with compute.
3. `unpack.dst` moves the data into the Dst register file. SFPU arithmetic on these values produces an immutable result.
4. `pack` converts the result to BF16 in L1. `noc.write` transfers those bytes to DRAM.

The compiler assigns addresses, source-bank releases, ring credits, and waits. `explain()` shows the selected instructions and storage costs next to their source lines. Look for the transfer size, ring depth, conversion points, and peak Dst and LReg usage.

## Storage and shapes

| Annotation | What one declared index selects |
|---|---|
| `Tile[bf16, 8]` | One 16×16 BF16 face |
| `Tile[f32, 8](rows=4)` | One 4×16 FP32 face |
| `Row[i32, 8]` | One 1×16 integer row |
| `RowMajor[f32, 8, 64]` | One contiguous 64-element row |
| `Tile[bfp4 \| bfp8, 8]` | One logical 16×16 face in the caller's packed format |

In `Tile[f32, 2, 3]`, the declared axes are `x.tiles == (2, 3)` and `x.face == (16, 16)`. Write `x[i, j]` for a face, `x[i, j].row[r]` for a row, and `x[i, j].elem[r, c]` for a storage element. `ids.elem[e]` indexes a flat row of IDs. A RowMajor view has only declared element axes. Its `.face` is `None`.

- `x.axes(6)` regroups the declared axes in storage order. One `-1` can infer a size.
- `x.flatten(start, end)` combines adjacent axes. `x.split(axis, size)` splits one into groups of that size. `x.chunk(size, axis=-1)` applies the same split to the last axis.
- `x.as_rows()` and `x.as_faces(rows=8)` change face height. A RowMajor view can group a flat final axis or contiguous trailing `(rows, 16)` dimensions into faces. To tileize a matrix across rows, read a rectangular strip into L1 and call `unpack.dst(strip)`. Use `pack(value, layout=ROW_MAJOR)` for the reverse operation.
- Physical Dst slots have a 16-row stride. A row slice or height change can require a lossless move through SrcB. The compiler emits that move on use and reports it in `explain()`. A bank already holding a live operand is unavailable for the move.

A BF16 face occupies 512 bytes. A BFP4 or BFP8 face occupies 144 or 272 bytes including exponents. Kernel signatures and `Tensor.shape` keep the logical 16×16 face. For BFP, host upload and download use the encoded bytes.

## Ownership

DRAM is the default. `L1[Row[f32, 4]]` describes an existing per-worker buffer. Wrap a parameter in `Mut[...]` to authorize writes, including partial updates. A kernel may use `Spec` or `Mut[Spec]` to specialize on a caller's entire layout. Prefer named dimensions and dtype unions when they capture that contract.

Return each `dram.alloc` once. Every byte of a functional DRAM output must be written exactly once. Returning a whole contiguous regrouping is fine. Returning an L1 allocation makes it persistent on the workers that fully initialized it. The compiler tracks that ownership on later launches. Use `l1.alloc` for scratch that multiple statements populate, then target it with `noc.read(src, to=buf[i])` or `pack(v, to=buf[i])`.

Use `cache.zero_()` to clear state in place between runs of a compiled graph. Existing views keep the same address. Persistent L1 resets require whole 32-byte rows and run only on the owning workers. A tensor with a verified `value_range` is read-only.

## Choose the compute engine

The FPU multiplies SrcB by SrcA and adds into a mutable Dst handle. This example pins a row in SrcB across two projections. The compiler releases it after the second multiply.

```python
from tinybh import L1, Row, dst, fpu, loop

@kernel(cores=1)
def two_products(x: L1[Row[bf16, 8]], w: Tile[bf16, 2, 8, 4]):
  out = dram.alloc(Row[f32, 2, 4])
  a, b = dst.alloc(Row[f32, 4]), dst.alloc(Row[f32, 4])
  for k in loop(8):
    left = unpack.b(x[k])
    fpu.mvmul(a, left, unpack.a(noc.read(w[0, k])), fidelity=3)
    fpu.mvmul(b, left, unpack.a(noc.read(w[1, k])), fidelity=3)
  noc.write(pack(a), to=out[0])
  noc.write(pack(b), to=out[1])
  return out

two_products.compile()
```

Each source bank holds up to four faces. `unpack.a(x, T=True)` transposes full faces from L1. `unpack.dst(x, T=True)` uses that same path through SrcA. For one full SrcB face, `b.T` issues a bank transpose. `unpack.dst(a)`, `unpack.dst(b)`, and `unpack.a(b)` request explicit bank moves. Passing FP32 through an FPU source bank can truncate its mantissa. Use direct L1-to-Dst unpack and native SFPU FP32 arithmetic for paths that need the extra precision.

`dst.alloc(spec)` starts at zero. Use `fill=None` only when every read follows a write. Both `dst.alloc` and `unpack.dst` return mutable handles. Use `.set(value)`, `.set_lane(i, value)` on one row, or `+=`, `-=`, and `*=`. Expressions snapshot their operands when constructed. In `old = v * 2` followed by `v.set(0)`, `old` still contains twice the original value.

The compiler fuses compatible single-use expressions. If a fused body runs out of the eight general-purpose LRegs, it keeps the intermediate in Dst and reports the split. A runtime loop carries state through a Dst handle. Use `loop` for a hardware loop and `range` to unroll a small fixed loop. Dst indices must be static. To select a tile at runtime, index its L1 view before unpacking.

## Tails and reductions

```python
from tinybh import exp, sfpu

@kernel(cores=1)
def sum_exp(x: Row[f32, 7](valid=100)):
  out = dram.alloc(Row[f32])
  v = unpack.dst(noc.read(x))
  noc.write(pack(sfpu.sum(exp(v), over=all)), to=out)
  return out

sum_exp.compile()
```

Six rows are full and four lanes of the seventh are live. A dense host array of shape `(100,)` uploads with `Tensor.from_numpy(data, shape=Row[f32, 7](valid=100))`. For a 29×43 matrix use `Tile[f32, 2, 3](valid=(29, 43))`. The compiler tracks the logical extent through pointwise operations. It substitutes zero before a sum, matrix product or pack, and negative infinity before a floating maximum. Integer maxima use the smallest signed value.

An integer reduction axis selects a declared tile axis. `rows` and `cols` select the two face dimensions. A column reduction broadcasts its result across columns. A row reduction returns one row. `over=all` returns one row containing the scalar in every lane. Combine axes with a tuple such as `over=(0, cols)`.

Use `for span in blocks(144, 10)` to process fourteen full blocks and one static four-tile tail. Index a view with `x[span]`. Use `zip_tiles(a, b)` for a hardware loop over matching leading axes. Runtime lengths still need an explicit mask, for example `where(lane() < live, v, 0.)`. Use `scalar(ids.elem[e], clamp=(0, W.tiles[0] - 1))` for bounded indirect addressing. Both clamp endpoints are inclusive.

## Workers and communication

- `shard(m, n)` partitions independent jobs. `per_row=` sets the number of jobs for each physical worker row. `partition` returns the starting linear job and count directly.
- `shard(count, uniform=True)` gives all workers equal collective rounds. Surplus workers read the last valid index. Guard final writes with `where=job.active`. Keep the collective itself unconditional.
- `workers = core.map(split=5, head=24)` assigns the fastest-varying axis to `head`. Guard work with `on(workers.active)` and use `workers.at(split=0)` for the worker sharing the current head.
- `noc.send(src, to=dst, peer=core.offset(dx=-1), where=odd)` lets odd columns send left. The compiler derives the reciprocal receive side. `wrap=True` wraps inside the launch rectangle and rejects inactive destinations. `core.remote(device=1)` selects the corresponding worker on a configured Ethernet peer.
- Use `noc.gather` for multiple senders writing disjoint slices at one root. Use `noc.broadcast` or `noc.read(..., multicast=group)` for shared inputs. A group can be `all_cores()` or a rectangle such as `rect(0, core.y, 8, 1, root=coord(0, core.y))`.

## Inspect the result

```sh
VIZ=1 python3 -m examples.inkling --check
python3 -m tinybh.viz moe_down --ir
python3 -m tinybh.viz --html /tmp/tinybh.html
```

The hardware report and schedule are available offline. Timings and hardware counters require a card. See [the DSL specification](../SPEC.md), [Gated DeltaNet](../examples/gdn.py), [Inkling attention](../examples/inkling.py), and [the trainer](../examples/train_llama3.py) for larger examples.
