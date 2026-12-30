# Verification & Precision (`bh.verify`)

Both checks run offline and can be used independently. Build the Lean tools once with
`cd lean && lake build` from the repository root.

```python
bh.verify.check(kernel, lambda x: x.silu(), x_spec)
kernel.precision(x_spec).check(max_bits_off=1.0)
```

`bh.verify.check` runs the Stage 4 safety checker and proves functional equivalence.
Use `bh.verify.check_equiv_lean` for the math proof alone. Neither runs a precision audit.
The optional `allow_hazards` and `max_bits_off` arguments belong to the precision report's
`check()` method, for both kernels and queues. It rejects fatal hazards by default.

## Authoring a proof

The Python model and captured implementation fix the question. Lean proofs are replaceable.
First try `bh.verify.check(...)`. If the default proof doesn't close the goals, keep the
reference fixed and write a proof. Build with `lake build` after changing the Lean library.
Checking an authored file requires Linux, `bwrap` (bubblewrap) and user namespaces.

```python
task = bh.verify.obligation(kernel, reference, *specs)
path = task.emit("/tmp/myproof")   # refresh Problem.lean; create Proof.lean only if absent
# Edit /tmp/myproof/Proof.lean, then:
task.check(path)                   # this particular frozen task
bh.verify.check(kernel, reference, *specs, proof=path)  # regenerate from the current program
```

For the CLI, expose a zero-argument Python function returning `bh.verify.obligation(...)`.
For example, try the reverse-scatter kernel. The default guess is a contiguous write map;
it's wrong here. Compare it with the checked-in solution:

```bash
python3 -m tinybh.verify emit examples.proofs.reverse:task /tmp/reverse
cat /tmp/reverse/Problem.lean
cp examples/proofs/reverse.lean /tmp/reverse/Proof.lean
python3 -m tinybh.verify check examples.proofs.reverse:task /tmp/reverse/Proof.lean
```

`Problem.lean` contains the Stage 4 program (`ops0`, ...), its output write sets
(`k0o0Writes` = kernel 0 output 0), the tensor terms (`spec0`, ...), and a closed
`Obligation`. `Proof.lean` imports `Problem` and must provide `theorem certificate : Obligation`.
You can supply auxiliary definitions and theorems. The first subgoals validate the inverse
maps for **every** launch output; the rest prove equality for **every** observed tensor.
Fresh outputs must cover every face, regardless of any `hit` supplied by the author.

```lean
import Problem
open Blackhole.Equiv BHField Stage

def reversed : Maps where
  k0o0 := { invCid := fun f => 3 - f, invI := fun _ => 0, invLf := fun _ => 0 }

theorem certificate : Obligation := by
  refine ⟨reversed, ?_, ?_⟩
  · bh_writes [reversed, k0o0Writes, ops0]
  · unfold Output0
    bh_reduce [spec0] [reversed, ops0, k0o0, k0o0Writes]
    rw [← right_distrib]
    bh_finish
```

`bh_equiv` combines `bh_reduce` and `bh_finish`. To inspect the residual goal, split it
as above and use `trace_state` or leave the goal unfinished. Avoid unfolding a long
recurrence; state a prefix invariant and prove the step instead. An unsupported export
is different from an unfinished proof: the interpreter must support the operation first.

### Reusable pieces

All of the following are available from `import Problem` in `Blackhole.Equiv` and its
`BHField` and `Stage` namespaces. Add general lemmas to `lean/Blackhole/Equiv/` rather
than adding kernel-name checks in Python.

| Need | Start with |
| --- | --- |
| Face ownership | `WriteWitness.blocks`, `ValidBijection`, `writes_disjoint_of_bijection` |
| Shape/index arithmetic | `flatIndex_unflatIndex`, `bh_nat`, `omega` |
| Reindex a reduction | `sumN_congr`, `sumN_tile`, `sumN_split`, `sumN_swap`, `maxN_split` |
| Loop state and scratch | `loopFold_one`, `loopFold_invariant`, `loopFold_map`, `loopFold_patchTile`, `loopFold_l1_acc` |
| Matmul and attention | `loopFold_fpuMma_zero`, `loopFold_onlineSoftmaxBlock`, `onlineSoftmaxBlock_invariant` |
| In-place updates | `evalPartialOut_written`, `evalPartialOut_untouched`, `evalPartialOut_unique` |
| Composition | `pipeline_congr`, `runLayers_congr`, `shifted_layers_equiv` |

See `examples/proofs/` for `prefix` (writes inside a carried loop), `swiglu` (the
trainer's one-chunk specialization) and `loss` (a captured queue using the trainer's
`sum_loss` and updating an EMA). `loss.lean` proves the reduction once and uses its
postcondition to prove the second output without reopening the reduction.

## What Lean checks

Python normalizes a tinygrad reference, binds pure `@function` calls, and exports the
tensor DAG and the value-producing operations of Stage 4. Lean evaluates both at arbitrary
coordinates and arbitrary inputs. Each worker, card and loop iteration can have different
values. The `BHField` scalar laws idealize casts, rounding and approximations; `negInf`
is the max identity, not IEEE infinity. The separate safety checker examines Stage 4
control flow, placement and synchronization. There is no proof of instruction emission,
concurrent hardware execution or numerical error bounds here.

- Single-kernel external L1 inputs on multiple workers have a leading worker axis in the
  spec. Multi-worker L1 outputs and multi-worker L1 queue buffers aren't supported.
- For a single kernel, observe **all** `p.outputs`, including updated inputs. Distinct
  lowered input slots represent disjoint storage. Supported updates are disjoint writes
  to DRAM; reads of an updated input must precede its stores and match a store in the same
  scope. Unwritten faces retain their prior value. Ordered scatter-add is not modeled.
- For `Queue.capture`, pass all external buffers explicitly and return all mutated inputs
  at their final versions. The graph binds reads to storage versions, including zero-copy
  views that preserve flat order. Return order matters. Ambiguous aliases, storage slices,
  host calls, queue launch parameters and unsupported control flow are rejected.
- `check_layers_equiv_lean` lifts a pure shape-preserving kernel over a list of weights;
  that doesn't by itself prove an arbitrary transformer or training loop.

## Trust boundary

Treat the Python task factory, reference, capture, exporters, compiler metadata, Lean
library, checker and toolchain as trusted. Freeze or review them separately from submitted
proofs. `check` generates a fresh `Problem.lean`; it does not read the workspace's version.
Authored modules elaborate under bubblewrap. Only serialized Lean declarations cross back,
not the submitter's compiled module. `lean/Certificate.lean` replays them against a fresh
import of the generated problem, requires the exact closed certificate type, and inspects
transitive dependencies. Only `propext`, `Classical.choice`, and `Quot.sound` are allowed
axioms. An edited theorem, `sorry`, or a printed success message isn't a certificate.
Local helper definitions and theorems are supported, not new axioms or inductive types.
The automatic starter is trusted generated code, but its proof goes through the same replay.

## Verification entry point

::: tinybh.verify.compare.check
::: tinybh.verify.compare.obligation
::: tinybh.verify.proof.ProofTask

## Lean 4 Safety & Equivalence Verifiers

::: tinybh.verify.safety.check_safe
::: tinybh.verify.safety.check_safe_program
::: tinybh.verify.safety.bh_check_path
::: tinybh.verify.proof.lean_available
::: tinybh.verify.lean_equiv.check_equiv_lean
::: tinybh.verify.lean_equiv.check_queue_equiv_lean
::: tinybh.verify.lean_equiv.check_layers_equiv_lean
::: tinybh.verify.lean_equiv.check_2card_equiv_lean

## Symbolic Reference Spec Helpers (`bh.verify.tg`)

::: tinybh.verify.tg.param
::: tinybh.verify.tg.from_spec
::: tinybh.verify.tg.bind_params

## Precision Auditor (`bh.verify.precision`)

::: tinybh.verify.precision.analyze
::: tinybh.verify.precision.KernelReport
::: tinybh.verify.precision.GraphReport
::: tinybh.verify.precision.OpPrecision
::: tinybh.verify.precision.Quirk
::: tinybh.verify.precision.mvmul_max_rel_err
::: tinybh.verify.precision.graph_intermediate_outputs
