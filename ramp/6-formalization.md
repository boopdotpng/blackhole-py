# Formal verification and precision auditing

Instead of proving the compiler backend itself or running kernels on silicon to check math, `tinybh.verify` lifts **Stage 2 (`select`) IR** directly into pure indexed `tinybh.Tensor` UOps (`SpecGraph`) and checks every kernel — or multi-kernel `@jit` pipeline — offline in milliseconds.

```python
from tinybh import check, compare, trace, dtypes
from examples.activate import activate

# 1. Inspect lifted math + best-case Blackhole precision notes
tr = trace(activate, n=11)
print(tr.summary())

# 2. Prove mathematical equivalence + enforce best-case Blackhole precision
res = check(activate, lambda x, b: (x.cast(dtypes.f32) + b).silu(), n=11)
assert res.verdict == "EQUAL"

# 3. Compare two implementations directly (e.g. split vs fused, HiFi3 vs HiFi2)
cmp = compare(impl_a, impl_b, x_buf, w_buf)
print(cmp.summary())
```

## How Stage 2 lifting works ([lift.py](../tinybh/verify/lift.py))

At Stage 2 (`select`), every hardware-semantic choice is explicit — matmul fidelity, `f32 -> tf32` unpack hops, `LaneExpr` SFPU formulas, valid-lane reduction masks, and `Pack_L1_Acc` predicates — while synchronization (`SYNC`), ring placement, and 5-stream splitting have not happened yet.

1. **Coordinate lifting**: every `MemRef` is lifted to a pure function `FaceFn(face, r, c) -> UOp` over logical `AxisType.LOOP` output coordinates. Tiled `16x16` faces, `valid=(r, c)` padded masks, `row_pitch` 2D slices, `row_major` strips, and multi-core sharding (`shard`, affine mixed-radix grids like 138-core `matmul_peak`) invert in O(1).
2. **O(1) loop lifting**: associative accumulator loops (including `mvmul` K-loops and sliced `Pack_L1_Acc` L1 slab folds) lift symbolically to canonical `Ops.REDUCE` over `AxisType.WEAK` ranges rather than unrolling K. Contiguous slab reductions (such as `matmul_peak`'s `22*8 + 80` split over `K = 4096`) merge into a single flat reduction axis.
3. **Multi-kernel composition**: `trace()` hooks `Kernel.__call__` (and unwraps `@jit`) offline with zero hardware access, substituting each intermediate `Buffer` read with its producer's lifted expression.

## 3-valued equivalence ([compare.py](../tinybh/verify/compare.py))

`check()` and `compare()` never silently accept an unverified kernel:

| Verdict | Meaning |
|---|---|
| `EQUAL` | Structurally identical canonical `UOp` DAGs after float-cast stripping and range canonicalization — proven for all inputs of the declared shape. |
| `DIFFERENT` | Shape mismatch or a concrete diverging coordinate (`COUNTEREXAMPLE`). Always raises `ValueError`. |
| `UNKNOWN` | Structural check was inconclusive (e.g. algebraically different `softplus` forms, or an opaque op). Raises `ValueError` unless `probe=True`. |
| `PROBED_OK` | Only returned under explicit `probe=True`: localized float64 micro-probing agreed within `tol` across randomized (or user-supplied `data=`) inputs and coordinates. Never claims `EQUAL`. |

## Best-case Blackhole precision

By default, `check()` enforces one hardware rule: run at the highest precision Blackhole can physically execute for the declared `Buffer.dtype`s. Deviations must be explicitly budgeted:

- **`fidelity=N`**: allow matmuls down to fidelity `N` below `cfg.fidelity_plan(a, b, exact=False)` (`bf16 -> 3`, `f16/tf32 -> 4`, `bfp8 -> 2`, `bfp4 -> 1`).
- **`tf32=True`**: allow `f32 -> tf32` truncation unpacking into SrcA/SrcB (e.g. `examples/online_softmax.py:attention`).
- **`approx=True`**: allow the `fast=True` approximate SFPU ops (e.g. `x.silu(fast=True)`).
- **`narrow=True`**: allow intermediate `f32 -> bf16/f16` L1 packing (e.g. `matmul_peak`'s BF16 `Pack_L1_Acc` between K-slabs). Final packs to a declared lower-precision output buffer are informational (`severity="info"`) and allowed by default.

## Automatic differentiation (`.backward()`)

`tinybh.Tensor.backward()` works symbolically on `param(...)` tensors with zero execution. Use `grad_spec(fwd_fn)` or `vjp_spec(fwd_fn)` to verify backward kernels against forward-only references without writing backward math by hand:

```python
from tinybh import check, vjp_spec

# Forward kernel saves intermediates (e.g. rstd, gate, up, act); backward consumes them.
# trace() keeps kernel outputs as Ops.STAGE boundaries and proves the composed train step
# matches tinygrad's automatic .backward() whether intermediates are saved or recomputed.
res = check(rmsnorm_fwd_bwd, vjp_spec(rmsnorm_spec, return_out=True), bdy, bx, bg, probe=True)
```

## Isolation invariant

`tinybh.verify` (and its slim `tinygrad/` frontend) is lazily imported from `tinybh/__init__.py` and never imported by `tinybh.runtime`, `tinybh.compiler`, or `smi.py`.
