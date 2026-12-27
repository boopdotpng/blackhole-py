"""Pure-symbolic formal spec, Stage 2 IR lifting, algebraic e-graph verification, and precision enforcement."""
from tinybh.verify.compare import (CheckResult, CompareResult, DIFFERENT, EQUAL, UNKNOWN, check, compare,
                                   grad_spec, vjp_spec)
from tinybh.verify.egraph import prove_equal
from tinybh.verify.lift import LiftedKernel, TraceResult, lift_kernel, trace
from tinybh.verify.tg import (SpecGraph, Tensor, UOp, bind_params, canonicalize_ranges, from_spec, function, lower_inline,
                              lower_model, lower_spec, nn, param)

__all__ = [
  "CheckResult", "CompareResult", "DIFFERENT", "EQUAL", "LiftedKernel",
  "SpecGraph", "Tensor", "TraceResult", "UNKNOWN", "UOp",
  "bind_params", "canonicalize_ranges", "check", "compare", "from_spec", "function",
  "grad_spec", "lift_kernel", "lower_inline", "lower_model", "lower_spec", "nn", "param", "prove_equal", "trace", "vjp_spec",
]
