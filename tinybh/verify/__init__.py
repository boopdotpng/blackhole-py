"""Formal spec, Stage 2 IR lifting, precision auditing, and verification API."""
from tinybh.verify.compare import (CheckResult, CompareResult, DIFFERENT, EQUAL, PROBED_OK, UNKNOWN, check, compare,
                                   grad_spec, vjp_spec)
from tinybh.verify.lift import (LiftedKernel, PrecisionNote, TraceResult, audit_precision, lift_kernel, trace)
from tinybh.verify.tg import (SpecGraph, Tensor, UOp, canonicalize_ranges, from_spec, function, lower_inline,
                              lower_spec, param, to_tg_dtype)

__all__ = [
  "CheckResult", "CompareResult", "DIFFERENT", "EQUAL", "LiftedKernel", "PROBED_OK", "PrecisionNote",
  "SpecGraph", "Tensor", "TraceResult", "UNKNOWN", "UOp",
  "audit_precision", "canonicalize_ranges", "check", "compare", "from_spec", "function",
  "grad_spec", "lift_kernel", "lower_inline", "lower_spec", "param", "to_tg_dtype", "trace", "vjp_spec",
]
