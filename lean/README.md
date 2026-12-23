# Checking Blackhole kernels

Run from the repository root with the project Python environment and Lean installed.

```sh
lake -d lean build Blackhole.Verify.Banks Blackhole.Verify.Qkv
PYTHONPATH=. python3 lean/check.py
```

[Banks](Blackhole/Verify/Banks.lean) proves the occupancy checker sound for all finite traces of the exported program. Loops and guards allow arbitrary finite repetition. The check accepts keeping B across a loop and rejects releasing it before a second use.

[Qkv](Blackhole/Verify/Qkv.lean) checks that the emitted list of aligned destination blocks covers exactly the live range once per launch. Duplicating one destination fails the check.

Python is trusted for projection, shapes, address evaluation, loop bounds and grid mapping. The theorems cover logical ownership and write destinations. Value identity, numerical results, hardware timing, instruction selection and firmware remain outside these proofs.

## Historical UOp experiments

The following notes describe the former frontend. Its commands and imports are obsolete.

# Checking a workload against UOps

Run from the repository root with Lean installed.

```sh
DEV=CPU python3 -m examples.verify_gemv
lake -d lean build
```

The [example](../examples/verify_gemv.py) checks the same logical `relu(W @ x)` with ReLU fused into the projection or computed in a second launch. It also checks two tilings and rejects a kernel that discards a column. The proof covers all inputs in the exact integer model. It does not establish floating-point accuracy or correctness of an Inkling decode step.

```python
from examples.verify_gemv import model
from tinybh import Tensor, dtypes
from tinybh.verify.spec import verify_tensor_spec

W = Tensor.empty(256, 128, dtype=dtypes.bfloat16)
x = Tensor.empty(128, dtype=dtypes.bfloat16)
spec = (W @ x).require("proj", accumulate=dtypes.float32, full_product=True).relu()

w_flat = Tensor.empty(256*128, dtype=dtypes.uint16)
x_flat = Tensor.empty(128, dtype=dtypes.uint16)
output = model(w_flat, x_flat, fused=True)
source = verify_tensor_spec(spec, output, inputs=(W, x), impl_inputs=(w_flat, x_flat))
```

Pass the lazy output before realization or scheduling. The caller specifies how logical inputs correspond to packed buffers. A bare kernel `SINK` checks a parameterized plan with fixed slots and no concrete buffer bindings.

## Export and verification

- [spec.py](../tinybh/verify/spec.py) serializes tensor expressions. Export alone proves nothing. [TensorLaws.lean](Blackhole/Spec/TensorLaws.lean) proves selected identities, including 2D matmul and rational normalization.
- [Tensor.lean](Blackhole/Spec/Tensor.lean) represents more operations than the checker verifies. In particular, `topk` evaluates to zero, and the integer and rational instances return zero for `exp2`, `sqrt` and other unsupported unary operations. Casts preserve the exact value. A shape check on a softmax or router graph says nothing about its values.
- [TensorBridge.lean](Blackhole/Verify/TensorBridge.lean) recognizes a two-input GEMV with optional ReLU and proves that recognition preserves the integer expression. Only the full-product flag and FP32 accumulation request are supported. The Python adapter requires FP32 Dst. Lean rejects storage requests, other accumulator formats, and absolute or relative error limits.
- `verify_tensor_spec` returns proof source only after Lean accepts it. Rejection can mean an unsupported expression, an unsupported schedule or a violated condition. A tool failure also stops the check.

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

The older `pipelineErrUnits` adds estimates. The default exporter sets the budget to its own computed total. Checking that sum cannot certify an output error bound. Even four phases leave room for cancellation error. With weights `[1, -1, 2^-12, 0, …]` and an all-ones input, the exact dot product is `2^-12` while the CPU model in [hw_arith.py](../tinybh/verify/hw_arith.py) returns zero after lane alignment.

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

## Extending the check to Inkling

Use a fixed reference and a fixed checker outside the optimizer's editable files. Keep the reference independent of tile sizes, kernel boundaries and device placement. A useful target is a single decode step from a token, position, weights and old state to logits and new state. The [runner](../examples/inkling.py) realizes tensors between layers, so capture the logical reads and writes at each boundary.

1. **Start with the actual QKV projection.** Give the checker prepared input rows first. Validate the weight packing, which row feeds each Q/K/V block, row multicast, 136 and 138 block variants, and live versus padded lanes. Then bring normalization and stream mixing inside the proof. Mutating an input row or K tile should fail, while changing a legal tiling should pass.
2. **Compose kernels by value and state.** Represent each write as a new buffer version, including untouched slices. Check bounds, initialized reads and unique writes across branches, runtime loops, multiple outputs and aliases. Prove that cache and convolution reads retrieve the correct history at initialization, wraparound and each loop pass. Slot arithmetic alone cannot show what a slot contains.
3. **Model the nonlinear and discrete operations.** Give normalization, online attention with its sink, top-8 routing, expert gathers and gated BFP4/8 projections meaningful semantics. Check expert IDs and weights together. For token selection specify ties and exclude padded vocabulary entries. Test ties across cores and an all-negative set of live logits.
4. **Check numerical obligations where they matter.** Compare against the declared decoded weights. Track actual casts, lane alignment, reduction order, SFPU approximations and finite ranges. If every score has absolute error at most ε, a gap greater than 2ε between the eighth and ninth scores preserves the selected set. Smaller gaps need more evidence or an explicit ambiguity policy. Apply the same reasoning to the two highest logits.
5. **Prove repeated steps by induction.** Start from reset and show each step preserves the state relation. For training, specify backward computation, optimizer state and randomness separately. Keep compiler, firmware and hardware assumptions explicit.

To keep proofs small, normalize views into index maps and reductions into a shared expression language. Reuse proved rules for maps, reductions and state updates across different fusions. A candidate can supply a partition into regions and the proposed rewrites. Lean must check each rewrite and coverage of every observable output and state update.
