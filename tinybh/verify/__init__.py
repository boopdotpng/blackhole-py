"""Formal verification, bit-accurate Blackhole arithmetic, and Layer-1 precision analysis."""
from tinybh.verify.hw_arith import (
  bf16_round, bf16_truncate, bfp_decode, bfp_encode, fpu_matvec, fpu_matvec_split_l1acc, fpu_mul, fpu_mul_sig,
  fp8_bh, fp16_bh, sfpu_exp, sfpu_exp2, sfpu_log2, sfpu_recip, sfpu_rsqrt, sfpu_sigmoid,
  sfpu_sqrt, sfpu_tanh, sfpu_tanh_fast, tf32_truncate,
)
from tinybh.verify.graph import GraphReport, GraphStep, HANDLED_NATIVES, Hazard, analyze_kernel
from tinybh.verify.export_lean import export_kernel_lean, run_lake_build

__all__ = [
  "bf16_round", "bf16_truncate", "bfp_decode", "bfp_encode", "fpu_matvec", "fpu_matvec_split_l1acc", "fpu_mul", "fpu_mul_sig",
  "fp8_bh", "fp16_bh", "sfpu_exp", "sfpu_exp2", "sfpu_log2", "sfpu_recip", "sfpu_rsqrt", "sfpu_sigmoid",
  "sfpu_sqrt", "sfpu_tanh", "sfpu_tanh_fast", "tf32_truncate",
  "GraphReport", "GraphStep", "HANDLED_NATIVES", "Hazard", "analyze_kernel",
  "export_kernel_lean", "run_lake_build",
]
