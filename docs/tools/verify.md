# Verification & Precision (`bh.verify`)

All verification tools run **completely offline** without touching a Blackhole card:

1. **Functional equivalence & safety (`bh.verify.check`)**: proves mathematical equivalence between your kernel/queue and a tinygrad `Tensor` specification in Lean 4 (zero `sorryAx`), while also verifying Stage-4 deadlock-freedom and memory safety (`check_safe`).
2. **Offline precision auditing (`bh.verify.precision` / `.precision()`)**: audits every `UNPACK`, `FPU`, `SFPU`, `PACK`, and `Pack_L1_Acc` op against Blackhole's hardware maximum precision for the declared dtypes.

## Unified Verification Entry Point

::: tinybh.verify.compare.check

## Lean 4 Safety & Equivalence Verifiers

::: tinybh.verify.safety.check_safe
::: tinybh.verify.safety.check_safe_program
::: tinybh.verify.safety.bh_check_path
::: tinybh.verify.lean_equiv.lean_available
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
