"""Tensor-UOp specification frontend, Blackhole kernel lifter, rewrite equivalence, and precision audit."""
from tinybh.spec.lift import audit_kernel, kernel_steps, lift_kernel
from tinybh.spec.precision import (ERR_SCALE, EdgeStep, PrecisionReport, PrecisionWarning, audit_steps, cast_err_units,
                                   fpu_phase_err_units)
from tinybh.spec.rewrite import EquivResult, RewriteStep, equivalent, normalize
from tinybh.spec.uop import PrecisionContract, UOp, const, eval_np, iota, maximum, minimum, param, where

__all__ = [
  "UOp", "PrecisionContract", "param", "const", "iota", "where", "maximum", "minimum", "eval_np",
  "normalize", "equivalent", "EquivResult", "RewriteStep",
  "ERR_SCALE", "EdgeStep", "PrecisionReport", "PrecisionWarning", "audit_steps", "cast_err_units", "fpu_phase_err_units",
  "kernel_steps", "audit_kernel", "lift_kernel",
]
