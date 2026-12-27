# Formal verification and precision auditing

[The verifier](../tinybh/verify/lift.py) lifts supported `select` operations into indexed `tinybh.Tensor` expressions. These checks run offline and cover model math and precision. They do not prove emitted instructions or inter-worker synchronization. Use the [device tests](../tests/test_primitives.py) for RV32 recurrences, face shuffles and the new worker transfers.

```python
import tinybh as bh
from tests.kernels import activate, activation_args

args = activation_args(11)
print(bh.trace(activate, *args).summary())
result = bh.check(activate, lambda x, b: (x + b).silu(), *args)
assert result.verdict == bh.EQUAL
```

Use `bh.compare(impl_a, impl_b, *args)` to compare two implementations directly.

## How Stage 2 lifting works ([lift.py](../tinybh/verify/lift.py))

At Stage 2 (`select`), every hardware-semantic choice is explicit — matmul fidelity, `f32 -> tf32` unpack hops, `LaneExpr` SFPU formulas, valid-lane reduction masks, and `Pack_L1_Acc` predicates — while synchronization (`SYNC`), ring placement, and 5-stream splitting have not happened yet.

1. **Coordinate lifting**: every `MemRef` is lifted to a pure function `FaceFn(face, r, c) -> UOp` over logical `AxisType.LOOP` output coordinates. Tiled `16x16` faces, `valid=(r, c)` padded masks, `row_pitch` 2D slices, `row_major` strips, and multi-core sharding (`shard`, affine mixed-radix grids like 138-core `matmul_peak`) invert in O(1).
2. **O(1) loop lifting**: associative accumulator loops (including `mvmul` K-loops and sliced `Pack_L1_Acc` L1 slab folds) lift symbolically to canonical `Ops.REDUCE` over `AxisType.WEAK` ranges rather than unrolling K. Contiguous slab reductions merge into a single flat reduction axis.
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
- **`tf32=True`**: allow `f32 -> tf32` truncation unpacking into SrcA/SrcB (see [attention](../tests/kernels.py)).
- **`approx=True`**: allow the `fast=True` approximate SFPU ops (e.g. `x.silu(fast=True)`).
- **`narrow=True`**: allow intermediate `f32 -> bf16/f16` L1 packing (e.g. `matmul_peak`'s BF16 `Pack_L1_Acc` between K-slabs). Final packs to a declared lower-precision output buffer are informational (`severity="info"`) and allowed by default.

## Automatic differentiation (`.backward()`)

`tinybh.Tensor.backward()` works symbolically on `param(...)` tensors with zero execution. Use `grad_spec(fwd_fn)` or `vjp_spec(fwd_fn)` to verify backward kernels against forward-only references without writing backward math by hand:

```python
import tinybh as bh

@bh.kernel(cores=1)
def twice(g, x):
  return (x.read() * 2.).pack()

x = bh.Buffer((16, 16))
spec = bh.grad_spec(lambda t: (t * t).sum(), return_loss=False)
assert bh.check(twice, spec, x, probe=True).verdict == bh.EQUAL
```

See [the verification tests](../tests/test_verify.py) for a multi-kernel forward and backward example.

## Isolation invariant

`tinybh.verify` (and its slim `tinygrad/` frontend) is lazily imported from `tinybh/__init__.py` and never imported by `tinybh.runtime`, `tinybh.compiler`, or `smi.py`.
