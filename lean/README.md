# Checking a workload against UOps

Run from the repository root with Lean installed.

```sh
DEV=CPU python3 -m examples.verify_gemv
lake -d lean build
```

The example asks for one result, `relu(W @ x)`, written directly as a general tinygrad-style `Tensor` graph (no bespoke spec dataclass needed). It builds the UOps for two implementations: one applies ReLU while packing the matrix product, and the other launches a second kernel that reads the first kernel's result. Both verify against the same `Tensor` spec.

```python
from tinybh import Tensor, dtypes
from tinybh.verify.spec import verify_tensor_spec

W = Tensor.empty(256, 128, dtype=dtypes.bfloat16)
x = Tensor.empty(128, dtype=dtypes.bfloat16)
spec = (W @ x).require("proj", accumulate=dtypes.float32, full_product=True).relu()

source = verify_tensor_spec(spec, output, inputs=(W, x), impl_inputs=(w_flat, x_flat))
```

## General Tensor-Graph Spec Layer

- [Blackhole/Spec/Tensor.lean](Blackhole/Spec/Tensor.lean) defines a 100% model- and hardware-agnostic `Expr` IR mirroring tinygrad's closed Tensor UOp dialect (`param`, `const`, the 5 movement ops `reshape`/`permute`/`expand`/`pad`/`shrink`, `index`, `reduce`, elementwise ALU, `where`, `cast`), plus clean semantic primitives (`iota`, `topk`) and transparent `contract` markers for precision/accuracy policies. Its denotational semantics evaluates every `Expr` as a pure function `Idx → V` over any algebra `MathOps V` (`Int`, `Rat`, or future symbolic/transcendental algebras).
- [Blackhole/Spec/TensorLaws.lean](Blackhole/Spec/TensorLaws.lean) proves general algebraic laws over `Expr` (reshape roundtrip, transpose involution, leading-axis `index`/`take`, shrink/pad cancellation, 2D matmul `A @ B` contraction, and exact rational normalization).
- [Blackhole/Verify/TensorBridge.lean](Blackhole/Verify/TensorBridge.lean) connects `Spec.Expr` directly to Blackhole kernel graphs (`Graph.Program`) via a verified (untrusted-free) symbolic analyzer `analyzeSpec`, proving `RefinesTensor specExpr width candidate` directly against `Expr.evalInt` and attached `PrecisionContract`s.
- [tinybh/verify/spec.py](../tinybh/verify/spec.py) exports any `Tensor` UOp DAG (`export_tensor_expr`) with `let`-sharing and checks Blackhole kernels against it (`verify_tensor_spec`).

Pass a lazy output before realizing or scheduling it. Both `verify_tensor_spec` and the older `verify_graph`/`verify_gemv` return Lean source after Lean checks the proof. The device and golden outputs are unnecessary; `DEV=CPU` builds symbolic tensors without opening a card.

## What a pass means

1. Python follows the actual `CALL` and `AFTER` dependencies from the output. It checks the model inputs by identity, requires distinct outputs, and reads each kernel's ordered `Lower.root` loop tree. This preserves the operands, loop bounds and store destinations lost in the older precision report.
2. The adapter accepts a streamed BF16 GEMV with FP32 Dst and output, optionally followed by FP32 copy or ReLU pack kernels. It checks wiring and shapes and exports the tile address expressions, pack behavior, and the compiler's phase count and increment. Input delivery may be direct or a single NoC1 multicast down the first column from worker zero.
3. [GemvCheck.lean](Blackhole/GemvCheck.lean) checks the addresses against the packed weight layout. It proves every row has a unique writer and its integer expression is the specified dot product with the requested activation. With `full_product=True`, all four BF16 significand phases are required. This checks the partial products separately from the exact expression.
4. [Graph.lean](Blackhole/Graph.lean) composes those expressions across launches and checks the final activation. The request has no kernel count, core count, tile size or fusion decisions.

The current fragment assumes correctly packed input buffers, logical memory, successful transfers and synchronization. It trusts Python extraction, view arithmetic and the model of primitive operations. It does not check the emitted RV32/Tensix binary, physical aliases, firmware, floating-point accumulation, or arbitrary model graphs. Unsupported fragments and failed proof obligations stop verification. A failed check can also mean that a correct optimization is outside this proof's scope.

## Numerical contracts

The policy belongs to the mathematical value, even if a kernel keeps the value in registers and never writes a buffer. The current executable policy covers BF16 significand products and specific buffer formats. A larger model needs three separate kinds of requirements.

| Value | Example requirement | Evidence still needed |
|---|---|---|
| Quantized weights | Use the exact values decoded from the specified checkpoint | Codec, byte layout and input identity |
| Attention scores, maximum and sum | Preserve the specified precision through the reduction | Every conversion, accumulation order and SFPU instruction, including finite ranges |
| Probabilities or attention output | Bound absolute error per probability, or a norm of the output | Bounds for exp, reduction, division and pack, propagated through the actual expression |
| Router, argmax | Exact decision with declared tie behavior | A margin proof or an explicit policy for ambiguous cases |
| Decode or training step | Preserve next state, including caches, optimizer slots and RNG | State invariants across iterations and a bound on accumulated error |

The older `pipelineErrUnits` adds estimates. Its total alone cannot certify any of these output conditions.

[Reciprocal.lean](Blackhole/Reciprocal.lean) bounds the internal SFPARECIP mode 0 seed for normal inputs with magnitude in `[2^-126, 2^126)`. The relative error is at most `183/32768`. This table is separate from the programmable six-piece SFPLUTFP32 used for fast activations.

[Normalization.lean](Blackhole/Normalization.lean) proves a conditional error formula for a normalized value. Let the ideal value be `p = term / total` and the computed output be `out`. Let `n` and `d` be the computed numerator and denominator, `r` the refined reciprocal and `refine(d, seed)` the exact polynomial in the implementation. The theorem uses exact rational arithmetic and these premises.

| Name | Upper bound on |
|---|---|
| M, G | Magnitudes of p and r, respectively |
| N, D | Absolute errors of n and d, respectively |
| R | Absolute value of d × (r − refine(d, seed)) |
| F | Absolute value of out − n × r |

Given a positive ideal denominator and the seed relation, the theorem concludes

```text
|out − p| ≤ F + (N + M × D) × G + M × (R + (183/32768)³)
```

For a probability, M can be 1. For a weighted average, M depends on the values being averaged. The cubic term follows from the algebra of the reciprocal correction. It is only one part of the bound. This lemma is separate from the GEMV checker. The verifier does not yet derive N, D, R, F or G from an attention kernel. Measured approximation errors are useful for testing hardware assumptions, but they do not discharge those premises.
