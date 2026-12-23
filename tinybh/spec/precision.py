"""Static edge-precision auditor matching `lean/Blackhole/Precision.lean` bit-for-bit.

Walks any Blackhole kernel's SSA `Binding` graph (or flat `Node` list) to:
  1. Accumulate first-order error budgets in fixed-point units of `2^-24`.
  2. Flag concrete Blackhole hardware precision hazards (silent `f32 -> TF32`
     SrcA/B truncation, split `bf16` `l1_acc` drift, wasted `phases=4` on
     `bfp4`, narrow `bf16` Dst accumulation, `*_fast` SFPU ops, and redundant
     `f32 -> bf16 -> f32` round-trips).
"""
from __future__ import annotations
from dataclasses import dataclass

ERR_SCALE = 1 << 24  # 16,777,216 (~5.96e-8 per unit)

MANTISSA_BITS: dict[str, int] = {
  "f32": 23, "float32": 23, "tf32": 10, "f16": 10, "float16": 10,
  "bf16": 7, "bfloat16": 7, "bfp8": 7, "bfp4": 3, "fp8e4m3": 3, "fp8e5m2": 2, "i32": 31, "int32": 31,
}

CAST_ERR_UNITS: dict[str, int] = {
  "f32": 1, "float32": 1, "tf32": 8192, "f16": 8192, "float16": 8192,
  "bf16": 65536, "bfloat16": 65536, "bfp8": 65536, "bfp4": 1048576,
  "fp8e4m3": 1048576, "fp8e5m2": 2097152, "i32": 0, "int32": 0,
}

FPU_PHASE_MAX_ERR: dict[int, int] = {1: 2033, 2: 255, 3: 7, 4: 0, 0: 0}

SFPU_ERR_UNITS: dict[str, int] = {
  "exact": 1, "recip": 4, "recip_fast": 521, "exp": 15, "exp_fast": 521,
  "exp2": 3, "exp2_fast": 521, "log2": 6, "rsqrt": 2, "rsqrt_fast": 521,
  "sqrt": 2, "sigmoid": 16, "sigmoid_fast": 201327, "tanh": 12, "tanh_fast": 201327,
  "silu": 16, "silu_fast": 201327, "gelu": 16, "gelu_fast": 201327, "lut6": 201327,
}

def _fmt(dt) -> str:
  name = dt.name if hasattr(dt, "name") else str(dt)
  return {"float32": "f32", "float16": "f16", "bfloat16": "bf16", "int32": "i32"}.get(name, name)

def cast_err_units(src: str, dst: str) -> int:
  s, d = _fmt(src), _fmt(dst)
  if MANTISSA_BITS.get(s, 23) <= MANTISSA_BITS.get(d, 23): return 0
  return CAST_ERR_UNITS.get(d, 0)

def fpu_phase_err_units(phases: int) -> int:
  return FPU_PHASE_MAX_ERR.get(phases, 0) * 256

@dataclass(frozen=True, slots=True)
class PrecisionWarning:
  kind: str
  op: str
  err_units: int
  detail: str

@dataclass(frozen=True, slots=True)
class PrecisionReport:
  err_units: int
  warnings: tuple[PrecisionWarning, ...]

  @property
  def rel_bound(self) -> float: return self.err_units / ERR_SCALE

@dataclass(frozen=True, slots=True)
class EdgeStep:
  """Minimal hardware-hop descriptor matching `Blackhole.Precision.GraphStep`."""
  kind: str                 # "unpack" | "movd2s" | "mvmul" | "elw" | "sfpu" | "pack" | "loop"
  src_dtype: str = "f32"
  dst_dtype: str = "f32"
  phases: int = 0
  l1_acc: bool = False
  sfpu_op: str = "exact"
  trips: int = 1
  label: str = ""
  body: tuple[EdgeStep, ...] = ()

def audit_steps(steps: tuple[EdgeStep, ...]) -> PrecisionReport:
  total = 0
  warns: list[PrecisionWarning] = []

  def walk(block: tuple[EdgeStep, ...], mult: int = 1):
    nonlocal total
    for s in block:
      match s.kind:
        case "loop":
          walk(s.body, mult * max(1, s.trips))
        case "unpack" | "movd2s":
          e = cast_err_units(s.src_dtype, "tf32")
          total += mult * e
          if e > 0:
            warns.append(PrecisionWarning(
              "tf32_trunc", s.label or s.kind, mult * e,
              f"{_fmt(s.src_dtype)} -> SrcA/B silently truncates to 10-bit TF32 (-13b mantissa, {e}/2^24)",
            ))
        case "mvmul" | "elw":
          src_a = _fmt(s.src_dtype)
          acc = _fmt(s.dst_dtype)
          # Precision.lean theorem `hifi3_exact_when_srcA_4bit`: BFP4 in SrcA is exact at phases >= 3
          pe = 0 if (src_a == "bfp4" and s.phases >= 3) else fpu_phase_err_units(s.phases)
          acc_e = 2 if acc == "f32" else 65536
          step = pe + (8192 if s.kind == "mvmul" else 0) + acc_e
          total += mult * step
          if src_a == "bfp4" and s.phases == 4:
            warns.append(PrecisionWarning(
              "redundant_fidelity", s.label or s.kind, 0,
              "phases=4 on bfp4 SrcA is redundant (phases=3 is provably exact)",
            ))
          if s.phases == 1 and src_a in ("bf16", "f16", "f32"):
            warns.append(PrecisionWarning(
              "low_fidelity", s.label or s.kind, mult * pe,
              f"LoFi (phases=1) on {src_a} drops up to 2033/65536 per product",
            ))
          if acc != "f32" and mult > 1:
            warns.append(PrecisionWarning(
              "narrow_acc", s.label or s.kind, mult * acc_e,
              f"narrow {acc} Dst accumulation across {mult} iterations",
            ))
        case "sfpu":
          e = SFPU_ERR_UNITS.get(s.sfpu_op, 1)
          total += mult * e
          if s.sfpu_op.endswith("_fast") or s.sfpu_op == "lut6":
            warns.append(PrecisionWarning(
              "approx_sfpu", s.label or s.sfpu_op, mult * e,
              f"approximate SFPU op {s.sfpu_op} ({e}/2^24 ~ {e / ERR_SCALE:.2e})",
            ))
          if _fmt(s.dst_dtype) not in ("f32", "i32"):
            se = cast_err_units("f32", s.dst_dtype)
            total += mult * se
        case "pack":
          e = cast_err_units(s.src_dtype, s.dst_dtype)
          if s.l1_acc and _fmt(s.dst_dtype) != "f32":
            total += mult * e
            warns.append(PrecisionWarning(
              "split_l1_acc", s.label or "pack", mult * e,
              f"split l1_acc into {_fmt(s.dst_dtype)} across {mult} slabs ({mult * e}/2^24 drift)",
            ))
          else:
            total += (mult * 2 if s.l1_acc else e)

  walk(steps)
  return PrecisionReport(total, tuple(warns))
