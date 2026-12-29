"""Offline hardware precision and quirk auditor for Blackhole kernels and graphs."""
from __future__ import annotations
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence, cast
from tinybh.autogen import cfg
from tinybh.compiler import sfpu as lr
from tinybh.compiler.ir import KernelProgram, Op, Region
from tinybh.compiler.lower import InstPlan, MatrixPlan, PackPlan, SfpuPlan, UnpackPlan, fmt
from tinygrad.dtype import DType, dtypes

DF, FP32_EPS = cfg.DF, 2.0**-24
FATAL_HAZARDS = frozenset({
  "dst_16b_acc", "mma_duplicate_phase", "elwmul_duplicate_phase", "gmpool_fp16_wrong_exp",
  "fp16_l1_acc_underflow_saturate", "fp16_pack_in16_no_round10b", "l1_acc_fp8_invalid",
  "l1_acc_bfp_ub", "l1_acc_int32_sign_mag", "bfp_a_wrong_exp_width", "unmodeled_pack_format",
})

_SFPU_FAST: dict[str, tuple[float, float, str, str, str]] = {
  "recip_fast":   (3.814697e-6, FP32_EPS,    "rel", "sfpu_recip_fast",   "1-step NR from ~9b SFPARECIP (vs 3rd-order Halley)"),
  "exp2_fast":    (7.539586e-5, 1.039570e-7, "rel", "sfpu_exp2_fast",    "degree-3 exp2 polynomial on [-0.5, 0.5] (vs degree-5)"),
  "exp_fast":     (7.539586e-5, 1.075900e-7, "rel", "sfpu_exp_fast",     "degree-3 base-2 exp polynomial (vs degree-5 natural exp)"),
  "rsqrt_fast":   (8.801212e-4, 1.208489e-7, "rel", "sfpu_rsqrt_fast",   "Quake fast inv-sqrt 0x5F0B3892 + 1 Newton step (vs degree-4 polynomial)"),
  "tanh_fast":    (1.172127e-2, 1.075900e-7, "abs", "sfpu_tanh_fast",    "6-piece FP16 LUT tanh (max abs error 0.0117)"),
  "sigmoid_fast": (1.798621e-2, 1.075900e-7, "abs", "sfpu_sigmoid_fast", "6-piece FP16 LUT sigmoid (max abs error 0.0180)"),
  "silu_fast":    (7.194484e-2, 1.075900e-7, "abs", "sfpu_silu_fast",    "6-piece FP16 LUT silu (max abs error 0.0719)"),
  "gelu_fast":    (1.160519e-2, 1.075900e-7, "abs", "sfpu_gelu_fast",    "6-piece FP16 LUT gelu (max abs error 0.0116)"),
}
_SFPU_MACRO = _SFPU_FAST | {
  "recip_fast": (2.0**-9, FP32_EPS,    "rel", "sfpu_recip_macro", "load macro: unrefined SFPARECIP, ~9-bit"),
  "exp2_fast":  (3.13e-2, 1.039570e-7, "rel", "sfpu_exp2_macro",  "load macro: piecewise-linear 2^x with 8 fraction bits"),
  "exp_fast":   (3.13e-2, 1.075900e-7, "rel", "sfpu_exp_macro",   "load macro: piecewise-linear 2^x with 8 fraction bits"),
}
_FMT_MAN_BITS: dict[DType, int] = {
  dtypes.f32: 23, dtypes.tf32: 10, dtypes.f16: 10, dtypes.bf16: 7, dtypes.bfp8: 6, dtypes.fp8e4m3: 3, dtypes.bfp4: 2,
}

def _short_origin(origin: str) -> str:
  if not origin: return ""
  return ", ".join(f"{Path(p).name}:{l}" if s else x for x in origin.split(", ") for p, s, l in (x.rpartition(":"),))

def _bits_off(err: float, hw_max: float) -> float:
  return 0.0 if err <= hw_max else max(0.0, math.log2(max(err, FP32_EPS) / max(hw_max, FP32_EPS)))

def _eff_bits(err: float) -> float:
  return 24.0 if err <= FP32_EPS else max(0.0, min(24.0, -math.log2(err)))

def mvmul_max_rel_err(a_man_bits: int, b_man_bits: int, phases: frozenset[int]) -> float:
  """Return the worst-case relative error of Blackhole MVMUL/ELWMUL for SrcA/SrcB mantissa widths and active fidelity `phases`."""
  if not (0 <= a_man_bits <= 10 and 0 <= b_man_bits <= 10): raise ValueError(f"unsupported Src mantissa widths ({a_man_bits}, {b_man_bits})")
  a_lo_max, a_drop_max = (63 & ~((1 << (10 - a_man_bits)) - 1)) & ~1, int(a_man_bits == 10)
  b_lo_max = 15 & ~((1 << (10 - b_man_bits)) - 1)
  worst = 0.0
  for a_lo in (0, a_lo_max):
    for a_drop in (0, a_drop_max):
      for b_lo in (0, b_lo_max):
        A, B = 1024 + a_lo + a_drop, 1024 + b_lo
        got = (1024 * 1024 if 0 in phases else 0) + (a_lo * 1024 if 1 in phases else 0) + (1024 * b_lo if 2 in phases else 0) + (a_lo * b_lo if 3 in phases else 0)
        worst = max(worst, (A * B - got) / (A * B))
  return worst

@dataclass(frozen=True)
class Quirk:
  """Hardware precision hazard, avoidable loss, or informational note attached to an audited op."""
  code: str
  severity: str  # "hazard" | "loss" | "info"
  detail: str

@dataclass(frozen=True)
class OpPrecision:
  """Per-op precision audit comparing actual Blackhole execution error against the hardware maximum for its dtypes."""
  op_id: int
  origin: str
  unit: str
  kind: str
  rel_err: float
  hw_max_err: float
  avoidable_err: float
  effective_bits: float
  hw_max_bits: float
  bits_off: float
  intermediate: bool = False
  acc_steps: int = 0
  err_kind: str = "rel"
  quirks: tuple[Quirk, ...] = ()
  @property
  def hazards(self) -> tuple[Quirk, ...]:
    """Hardware-hazard quirks (`severity == 'hazard'`) on this op."""
    return tuple(q for q in self.quirks if q.severity == "hazard")
  @property
  def short_origin(self) -> str:
    """Basename-shortened source location string for this op."""
    return _short_origin(self.origin)
  def to_dict(self) -> dict[str, Any]:
    """Serialize this op's precision audit record to a JSON-friendly dictionary."""
    return {**asdict(self), "short_origin": self.short_origin}

def _fmt_op_line(o: OpPrecision, *, verbose: bool = False, indent: str = "  ") -> str:
  tag = f"{o.bits_off:.2f}b off" if o.bits_off > 0 else "hw-max"
  extra = f" [{', '.join(q.code for q in o.quirks)}]" if o.quirks else ""
  loc = o.origin if verbose else (o.short_origin or o.origin)
  return f"{indent}#{o.op_id:<3d} {o.unit:<6s} {o.kind:<34s} {tag:<12s} err={o.rel_err:.3e} ({o.err_kind}) hw_max={o.hw_max_err:.3e}{extra} @ {loc}"

@dataclass(frozen=True)
class KernelReport:
  """Offline precision and hardware-quirk audit report for a single kernel."""
  name: str
  ops: tuple[OpPrecision, ...]
  unknowns: tuple[str, ...] = ()
  @property
  def bits_off(self) -> float:
    """Maximum avoidable precision loss (in bits below hardware-optimal) across all ops."""
    return max((o.bits_off for o in self.ops), default=0.0)
  @property
  def avoidable_err(self) -> float:
    """Maximum avoidable error above hardware-optimal across all audited ops."""
    return max((o.avoidable_err for o in self.ops), default=0.0)
  @property
  def max_err(self) -> float:
    """Maximum raw execution error across all audited ops."""
    return max((o.rel_err for o in self.ops), default=0.0)
  @property
  def by_unit(self) -> dict[str, float]:
    """Maximum `bits_off` per hardware execution unit (`unpack`, `fpu`, `sfpu`, `pack`, `l1_acc`)."""
    out: dict[str, float] = {}
    for o in self.ops: out[o.unit] = max(out.get(o.unit, 0.0), o.bits_off)
    return out
  @property
  def quirks(self) -> tuple[Quirk, ...]:
    """Deduplicated tuple of all hardware quirks observed in this kernel."""
    return tuple({q.code: q for o in self.ops for q in o.quirks}.values())
  @property
  def hazards(self) -> tuple[Quirk, ...]:
    """Deduplicated tuple of hardware-hazard quirks (`severity == 'hazard'`) in this kernel."""
    return tuple(q for q in self.quirks if q.severity == "hazard")
  @property
  def worst_op(self) -> OpPrecision | None:
    """Single op with the highest precision loss/hazard severity, or `None` if empty."""
    return max(self.ops, key=lambda o: (o.bits_off, o.avoidable_err, len(o.hazards), o.rel_err)) if self.ops else None
  def sites(self, *, include_info: bool = False) -> tuple[OpPrecision, ...]:
    """Return ops with avoidable precision loss or hazards (or all quirks when `include_info=True`)."""
    return tuple(o for o in self.ops if o.bits_off > 0 or (o.quirks if include_info else o.hazards))
  def to_dict(self) -> dict[str, Any]:
    """Serialize this kernel precision report to a JSON-friendly dictionary."""
    return {"name": self.name, "bits_off": round(self.bits_off, 4), "avoidable_err": self.avoidable_err, "max_err": self.max_err,
            "hazard_count": len(self.hazards), "quirk_count": len(self.quirks),
            "by_unit": {u: round(v, 4) for u, v in sorted(self.by_unit.items())},
            "ops": [o.to_dict() for o in self.ops], "quirks": [asdict(q) for q in self.quirks], "unknowns": list(self.unknowns)}
  def __str__(self) -> str: return self.format()
  def format(self, *, verbose: bool = False) -> str:
    """Format this precision report as a human-readable multi-line string."""
    head = f"KernelReport({self.name}): bits_off={self.bits_off:.2f} avoidable_err={self.avoidable_err:.3e} hazards={len(self.hazards)} ops={len(self.ops)}"
    return "\n".join([head, *(_fmt_op_line(o, verbose=verbose) for o in self.sites(include_info=verbose)), *(f"  [UNKNOWN] {u}" for u in self.unknowns)])

@dataclass(frozen=True)
class GraphReport:
  """Offline precision and hardware-quirk audit aggregated across a `Queue`, `CompiledQueue`, or `@bh.jit`."""
  kernels: tuple[KernelReport, ...]
  launch_counts: dict[str, int]
  total_launches: int
  missing_kernels: tuple[str, ...] = ()
  spec_counts: tuple[int, ...] = ()
  def _count_for(self, idx: int, k: KernelReport) -> int:
    return self.spec_counts[idx] if idx < len(self.spec_counts) else self.launch_counts.get(k.name, 1)
  @property
  def bits_off(self) -> float:
    """Maximum avoidable precision loss (in bits) across all kernels in this graph."""
    return max((k.bits_off for k in self.kernels), default=0.0)
  @property
  def avoidable_err(self) -> float:
    """Maximum avoidable error above hardware-optimal across all kernels in this graph."""
    return max((k.avoidable_err for k in self.kernels), default=0.0)
  @property
  def max_err(self) -> float:
    """Maximum raw execution error across all kernels in this graph."""
    return max((k.max_err for k in self.kernels), default=0.0)
  @property
  def quirks(self) -> tuple[Quirk, ...]:
    """Deduplicated tuple of all hardware quirks observed across this graph."""
    return tuple({q.code: q for k in self.kernels for q in k.quirks}.values())
  @property
  def hazards(self) -> tuple[Quirk, ...]:
    """Deduplicated tuple of hardware-hazard quirks across this graph."""
    return tuple(q for q in self.quirks if q.severity == "hazard")
  @property
  def by_unit(self) -> dict[str, float]:
    """Maximum `bits_off` per hardware execution unit across all kernels in this graph."""
    out: dict[str, float] = {}
    for k in self.kernels:
      for o in k.ops: out[o.unit] = max(out.get(o.unit, 0.0), o.bits_off)
    return out
  def sites(self, *, include_info: bool = False) -> tuple[tuple[str, int, OpPrecision], ...]:
    """Return `(kernel_name, launch_count, op)` rows sorted by worst precision loss and hazard count."""
    rows = [(k.name, self._count_for(i, k), o) for i, k in enumerate(self.kernels) for o in k.sites(include_info=include_info)]
    return tuple(sorted(rows, key=lambda r: (-r[2].bits_off, -r[2].avoidable_err, -len(r[2].hazards), r[0], r[2].op_id)))
  def __str__(self) -> str: return self.format()
  def format(self, *, verbose: bool = False) -> str:
    """Format this aggregated graph precision report as a human-readable multi-line string."""
    lines = [f"GraphReport: bits_off={self.bits_off:.2f} avoidable_err={self.avoidable_err:.3e} hazards={len(self.hazards)} unique_kernels={len(self.kernels)} launches={self.total_launches}"]
    if self.by_unit: lines.append("  by_unit: " + " ".join(f"{u}={v:.2f}b" for u, v in sorted(self.by_unit.items())))
    groups: dict[tuple, list[Any]] = {}
    for idx, k in enumerate(self.kernels):
      if not (k.sites() or k.unknowns): continue
      w = k.worst_op
      gkey = (k.name, round(k.bits_off, 4), round(k.avoidable_err, 12), (w.unit, w.kind, w.short_origin) if w else None, tuple(q.code for q in k.hazards))
      cnt = self._count_for(idx, k)
      if gkey in groups: groups[gkey][0] += 1; groups[gkey][1] += cnt
      else: groups[gkey] = [1, cnt, k]
    for n_specs, cnt, k in sorted(groups.values(), key=lambda g: (-g[2].bits_off, -g[2].avoidable_err, -len(g[2].hazards), g[2].name)):
      w, ksites = k.worst_op, k.sites()
      wstr = f" worst={w.unit}:{w.kind}" if w else ""
      loc = f" @ {w.short_origin}" if w and w.short_origin else ""
      more = f" (+{len(ksites) - 1} more)" if len(ksites) > 1 and not verbose else ""
      hstr = f" hazards=[{', '.join(q.code for q in k.hazards)}]" if k.hazards else ""
      sstr = f" ({n_specs} specs)" if n_specs > 1 else ""
      lines.append(f"  {k.name:<28s} x{cnt:<3d} bits_off={k.bits_off:5.2f} err={k.avoidable_err:.3e}{wstr}{loc}{more}{hstr}{sstr}")
      if verbose: lines.extend(_fmt_op_line(o, verbose=True, indent="      ") for o in ksites)
    lines.extend(f"  [UNKNOWN] missing KernelProgram IR for {m}" for m in self.missing_kernels)
    return "\n".join(lines)

def _cfg_map(plan: InstPlan) -> dict[str, Any]: return {s.field.name: s.value for s in plan.cfg if hasattr(s, "field")}

def _make_op(op: Op, unit: str, kind: str, rel_err: float, hw_max: float, *, origin: str | None = None,
             intermediate: bool = False, acc_steps: int = 0, err_kind: str = "rel", quirks: Sequence[Quirk] = ()) -> OpPrecision:
  return OpPrecision(op.id, op.origin if origin is None else origin, unit, kind, rel_err, hw_max, max(0.0, rel_err - hw_max),
                     _eff_bits(rel_err), _eff_bits(hw_max), _bits_off(rel_err, hw_max), intermediate, acc_steps, err_kind, tuple(quirks))

def _analyze_unpack(op: Op, plan: UnpackPlan, users: dict[int, list[Op]]) -> OpPrecision:
  if not op.src:
    dt = plan.target or op.dst[0].dtype
    return _make_op(op, "unpack", f"{plan.kind} {dt.name} ({op.dst[0].space})", 0.0, 0.0)
  cm, src_dt, dst_dt = _cfg_map(plan), plan.source or op.src[0].dtype, plan.target or op.dst[0].dtype
  u = int(op.dst[0].space == "B")
  in_fmt, out_fmt, lf8_e4m3 = cm.get(f"unpack[{u}].in_fmt"), cm.get(f"unpack[{u}].out_fmt"), bool(cm.get(f"unpack[{u}].lf8_e4m3", 0))
  to_dst = bool(cm.get(f"unpack[{u}].unpack_to_dst[0]", op.dst[0].space == "Dst"))
  quirks, rel_err, hw_max = [], 0.0, 0.0
  if src_dt is dtypes.f32 and not to_dst:
    if out_fmt == DF.TF32 or dst_dt is dtypes.tf32:
      dst_users = users.get(op.dst[0].id, ()) if op.dst else ()
      mma_only = bool(dst_users) and all(x.kind == "FPU" and isinstance(x.arg, InstPlan) and x.arg.kind in ("mma", "mul") for x in dst_users)
      rel_err, hw_max = 2.0**-10, (2.0**-10 if mma_only else 0.0)
      quirks.append(Quirk("unpack_f32_to_tf32_trunc", "info" if mma_only else "loss",
                          "UNPACR FP32->TF32 truncates low 13 mantissa bits" + (" (Src HW max)" if mma_only else " (use unpack_dst for exact FP32)")))
    elif out_fmt == DF.FLOAT16_B or dst_dt is dtypes.bf16:
      rel_err = 2.0**-7
      quirks += [Quirk("unpack_truncates_not_rounds", "hazard", "UNPACR FP32->BF16 truncates low 16 mantissa bits and flushes denormals"),
                 Quirk("denormal_ftz", "info", "FP32 denormals flushed to zero on unpack")]
    elif out_fmt == DF.FLOAT16 or dst_dt is dtypes.f16:
      rel_err = 2.0**-10
      quirks += [Quirk("unpack_truncates_not_rounds", "hazard", "UNPACR FP32->FP16 truncates mantissa bits"),
                 Quirk("fp16_corrupt_2e-15_to_2e-14", "hazard", "FP32->FP16 corrupts 2^-15 <= |x| < 2^-14"),
                 Quirk("fp16_no_inf_nan", "info", "Blackhole FP16 saturates >65504 and has no Inf/NaN")]
  elif src_dt is dtypes.f16:
    quirks.append(Quirk("fp16_no_inf_nan", "info", "Blackhole FP16 has no Inf/NaN (exp=31 is normal up to 65504)"))
  elif in_fmt == DF.LF8 or src_dt is dtypes.fp8e4m3:
    quirks += [Quirk("fp8_e4m3_subnormal_ftz", "hazard", "FP8 E4M3 subnormals (|x| < 2^-6) flush to zero in FPU"),
               Quirk("fp8_e4m3_max_not_nan", "info", "FP8 E4M3 0x7F/0xFF unpacks as max finite FP16 (not NaN)")]
  elif src_dt in (dtypes.bfp8, dtypes.bfp4) or in_fmt in (DF.BFP8, DF.BFP4, DF.BFP8_B, DF.BFP4_B):
    quirks.append(Quirk("bfp_neg_zero_to_neg_inf", "info", "BFP negative zero unpacks as -Inf"))
    if in_fmt in (DF.BFP8, DF.BFP4): quirks.append(Quirk("bfp_a_exp_wrap_and_sat", "hazard", "BFP*a unpack wraps 5-bit exponents and saturates all-ones"))
  return _make_op(op, "unpack", f"{plan.kind} {src_dt.name}->{dst_dt.name} ({op.dst[0].space})", rel_err, hw_max, quirks=quirks)

def _analyze_movd2src(op: Op, plan: InstPlan, users: dict[int, list[Op]]) -> OpPrecision:
  dst_users = users.get(op.dst[0].id, ()) if op.dst else ()
  mma_only = bool(dst_users) and all(x.kind == "FPU" and isinstance(x.arg, InstPlan) and x.arg.kind in ("mma", "mul") for x in dst_users)
  rel_err, hw_max = 2.0**-10, (2.0**-10 if mma_only else 0.0)
  quirk = Quirk("movd2src_f32_to_tf32_trunc", "info" if mma_only else "loss",
                f"{plan.kind.upper()} FP32->TF32 truncates low 13 mantissa bits" + (" (Src HW max)" if mma_only else ""))
  return _make_op(op, "fpu", f"{plan.kind} f32->tf32 ({op.dst[0].space})", rel_err, hw_max, quirks=(quirk,))

def _analyze_fpu(op: Op, plan: MatrixPlan) -> OpPrecision:
  cm = _cfg_map(plan)
  fp32_dst = bool(cm.get("math.fp32_dst_acc", 1))
  quirks = [] if fp32_dst else [Quirk("dst_16b_acc", "hazard", "16-bit Dst truncates lane alignment to 10b and exposes DstLow() bug")]
  if plan.kind in ("add", "sub"):
    quirks.append(Quirk("fpu_lane_10b_align", "info", "FPU lane alignment rounds operands to 10 fractional bits"))
    return _make_op(op, "fpu", "elw" + plan.kind, 0.0 if fp32_dst else 2.0**-10, 0.0, quirks=quirks)
  if plan.kind == "gmpool":
    src_dt = op.src[-1].dtype
    if fp32_dst and src_dt in (dtypes.f16, dtypes.fp8e4m3):
      quirks.append(Quirk("gmpool_fp16_wrong_exp", "hazard", f"GMPOOL {src_dt.name} into FP32 Dst writes unrebiased exponent (value * 2^32) with 7b mantissa"))
      return _make_op(op, "fpu", f"gmpool {src_dt.name}", 1.0, 0.0, quirks=quirks)
    return _make_op(op, "fpu", f"gmpool {src_dt.name}", 0.0 if fp32_dst else 2.0**-10, 0.0, quirks=quirks)
  if plan.kind == "sum_rows":
    a = op.src[-1]
    dfa = cfg.DTYPE_FMT.get(fmt(a.dtype))
    ma = (2 if a.dtype is dtypes.bfp4 else dfa.man_bits) if dfa is not None else 0
    phases_n = plan.fidelity or 1
    incr = int(cm.get("addr_mod[6].fidelity_incr", 1)) if phases_n > 1 else 0
    active = frozenset((k * incr) & 3 for k in range(phases_n))
    rel_err, hw_max = mvmul_max_rel_err(ma, 0, active), mvmul_max_rel_err(ma, 0, frozenset({0, 1, 2, 3}))
    quirks.append(Quirk("fpu_lane_10b_align", "info", "FPU lane alignment rounds products to 10 fractional bits"))
    return _make_op(op, "fpu", f"sum_rows {a.dtype.name} HiFi{phases_n}", rel_err if fp32_dst else max(rel_err, 2.0**-10), hw_max, quirks=quirks)
  name, inst = ("mma", "MVMUL") if plan.kind == "mma" else ("elwmul", "ELWMUL")
  b, a = op.src[-2:]
  dfa, dfb = cfg.DTYPE_FMT.get(fmt(a.dtype)), cfg.DTYPE_FMT.get(fmt(b.dtype))
  if dfa is None or dfb is None:
    return _make_op(op, "fpu", f"{name} {a.dtype.name}x{b.dtype.name}", 0.0, 0.0,
                    quirks=(Quirk("unmodeled_fpu_format", "info", f"Unmodeled FPU formats ({a.dtype.name}, {b.dtype.name})"),))
  ma, mb = (2 if a.dtype is dtypes.bfp4 else dfa.man_bits), (2 if b.dtype is dtypes.bfp4 else dfb.man_bits)
  if not (0 <= ma <= 10 and 0 <= mb <= 10):
    return _make_op(op, "fpu", f"{name} {a.dtype.name}x{b.dtype.name}", 0.0, 0.0,
                    quirks=(Quirk("unmodeled_fpu_format", "info", f"Unsupported Src mantissa widths ({ma}, {mb})"),))
  phases_n = plan.fidelity or 1
  incr = int(cm.get("addr_mod[6].fidelity_incr", 1)) if phases_n > 1 else 0
  active = frozenset((k * incr) & 3 for k in range(phases_n))
  if phases_n > 1 and len(active) < phases_n:
    quirks.append(Quirk(f"{name}_duplicate_phase", "hazard", f"{inst} repeats phases {sorted(active)} with fidelity_incr={incr}"))
  rel_err, hw_max = mvmul_max_rel_err(ma, mb, active), mvmul_max_rel_err(ma, mb, frozenset({0, 1, 2, 3}))
  if ma == 10: quirks.append(Quirk("srca_tf32_lsb_drop", "info", "FPU drops SrcA mantissa bit 0 (1/1025 floor even at HiFi4)"))
  quirks.append(Quirk("fpu_lane_10b_align", "info", "FPU lane alignment rounds products to 10 fractional bits"))
  if rel_err > hw_max:
    quirks.append(Quirk(f"{name}_hifi{phases_n}_partial_omit", "loss", f"{inst} {a.dtype.name}x{b.dtype.name} HiFi{phases_n} omits up to {rel_err * 100:.4f}%"))
  return _make_op(op, "fpu", f"{name} {a.dtype.name}x{b.dtype.name} HiFi{phases_n}", rel_err if fp32_dst else max(rel_err, 2.0**-10), hw_max, quirks=quirks)

def _analyze_sfpu(op: Op, plan: SfpuPlan) -> list[OpPrecision]:
  if not plan.exprs: return []
  origin = ", ".join(dict.fromkeys(o for o in plan.origins if o)) or op.origin
  nodes, out, seen_fast, seen_lut = tuple(lr.iter_lane(*plan.exprs)), [], set(), False
  for u in nodes:
    if isinstance(u, lr.LUnary) and u.op in _SFPU_FAST and u.op not in seen_fast:
      seen_fast.add(u.op)
      err, hw_max, ekind, code, detail = (_SFPU_MACRO if plan.macro else _SFPU_FAST)[u.op]
      out.append(_make_op(op, "sfpu", u.op, err, hw_max, origin=origin, err_kind=ekind, quirks=(Quirk(code, "loss", detail),)))
    elif (isinstance(u, lr.LUnary) and u.op == "stoch_round") or (isinstance(u, lr.LSf) and u.op == "stoch_round_i32"):
      man = _FMT_MAN_BITS.get(u.dtype, 7)
      err = 2.0**-man if dtypes.is_float(u.dtype) else 0.0
      hw_max = 2.0**-(man + 1) if dtypes.is_float(u.dtype) else 0.0
      out.append(_make_op(op, "sfpu", f"stoch_round({u.dtype.name})", err, hw_max, origin=origin,
                          quirks=(Quirk("stoch_round_bias", "hazard", "SFPSTOCHRND >= count biases exact inputs upward when count=0"),)))
    elif isinstance(u, lr.LUnary) and u.op == "arecip" and not any(isinstance(p, lr.LUnary) and p.op in ("recip", "recip_fast") for p in nodes):
      out.append(_make_op(op, "sfpu", "arecip", 2.0**-9, FP32_EPS, origin=origin, quirks=(Quirk("sfpu_raw_arecip", "loss", "Unrefined SFPARECIP (~9-bit)"),)))
    elif isinstance(u, lr.LSf) and u.op == "lut" and not seen_lut:
      seen_lut = True
      out.append(_make_op(op, "sfpu", "lut6", 0.0, 0.0, origin=origin, quirks=(Quirk("sfpu_lut6_fp16_coeff", "info", "Custom 6-piece SFPLUTFP32 LUT uses FP16 coefficients"),)))
  return out

def _l1_acc_steps(op: Op, plan: PackPlan, ranges: dict[int, Op]) -> int:
  acc = plan.accumulate
  if acc is None: return int(bool(_cfg_map(plan).get("pack.ctx[0].l1_acc", 0)))
  if acc.op == "const":
    if not acc.arg: return 0
    return math.prod(
      max(1, int(cast(Region, ranges[s].arg).bound.vmax)) for s in op.scope if s in ranges and any(x.space == "L1" for x in ranges[s].dst))
  def idx_ids(v):
    if v.op == "index": yield v.arg
    for s in v.src: yield from idx_ids(s)
  pred_loops, steps = set(idx_ids(acc)), 1
  for s in op.scope:
    if s in ranges and (s in pred_loops or any(x.space == "L1" for x in ranges[s].dst)):
      n = max(1, int(cast(Region, ranges[s].arg).bound.vmax))
      steps *= (n - 1) if s in pred_loops else n
  return max(1, steps)

def _analyze_pack(op: Op, plan: PackPlan, *, rounded_bf16: bool, intermediate: bool, ranges: dict[int, Op]) -> OpPrecision:
  cm, src_dt, dst_dt = _cfg_map(plan), plan.source or op.src[0].dtype, plan.target or op.dst[0].dtype
  in_fmt, out_fmt, lf8_e4m3, round_10b = cm.get("pack.ctx[0].in_fmt"), cm.get("pack.ctx[0].out_fmt"), bool(cm.get("pack.lf8_e4m3", 0)), bool(cm.get("pack.round_10b", 0))
  acc_steps = _l1_acc_steps(op, plan, ranges)
  l1_acc, unit = acc_steps > 0, ("l1_acc" if acc_steps > 0 else "pack")
  kind = f"{unit} {src_dt.name}->{dst_dt.name} ({'intermediate' if intermediate else 'output'}{f', {acc_steps} adds' if l1_acc else ''})"
  quirks: list[Quirk] = []
  if not isinstance(plan.relu, bool) and plan.relu:
    quirks.append(Quirk("pack_relu_thresh_bf16", "info", "Packer MAX_THRESHOLD compares high 19 bits against BF16 threshold (column-dependent tie bug)"))
  def finish(rel_err: float, hw_max: float): return _make_op(op, unit, kind, rel_err, hw_max, intermediate=intermediate, acc_steps=acc_steps, quirks=quirks)

  if dst_dt in (dtypes.i32, dtypes.u32):
    if l1_acc:
      quirks.append(Quirk("l1_acc_int32_sign_mag", "hazard", "Pack_L1_Acc on INT32 uses sign-magnitude saturating addition (wrong for two's complement)"))
      return finish(1.0, 0.0)
    return finish(0.0, 0.0)
  if dst_dt is dtypes.f32:
    if l1_acc: quirks.append(Quirk("denormal_ftz", "info", "L1 FP32 accumulate flushes denormals to zero"))
    return finish(0.0, 0.0)
  if dst_dt is dtypes.bf16:
    if rounded_bf16 and not l1_acc:
      rel_err = 2.0**-8
      quirks.append(Quirk("denormal_ftz", "info", "SFPU round_bf16 flushes denormals to zero"))
    else:
      rel_err = 1.0 - (1.0 - 2.0**-7) * ((1.0 - 2.0**-8) ** acc_steps) if l1_acc else 2.0**-7
      quirks.append(Quirk("pack_truncates_not_rounds", "hazard", "Packer FP32->BF16 late conversion truncates (2^-7 rel err)"))
    if l1_acc:
      quirks += [Quirk("l1_acc_bf16_narrow", "hazard", f"BF16 Pack_L1_Acc ({acc_steps} narrow 7-bit L1 additions)"),
                 Quirk("l1_acc_bf16_nan_as_finite", "hazard", "BF16 L1 adder treats NaN as finite exp=255 and flushes |sum|<2^-126")]
    return finish(rel_err, 0.0 if (intermediate or l1_acc) else 2.0**-8)
  if dst_dt is dtypes.f16:
    if in_fmt == DF.FLOAT16 and not round_10b:
      quirks.append(Quirk("fp16_pack_in16_no_round10b", "hazard", "Packer Dst32b FP32->FP16 with in_fmt=FP16 and round_10b=0 writes garbage (1.0 -> 0x7c00)"))
      return finish(1.0, 0.0)
    early_round = in_fmt == DF.FLOAT16 and round_10b
    step = 2.0**-11 if early_round else 2.0**-10
    rel_err = 1.0 - (1.0 - step) * ((1.0 - 2.0**-11) ** acc_steps) if l1_acc else step
    if not early_round:
      quirks.append(Quirk("pack_truncates_not_rounds", "hazard", "Packer late FP32->FP16 (in_fmt=FP32) truncates mantissa (use in_fmt=FP16 + round_10b=1 for early rounding)"))
    quirks += [Quirk("fp16_corrupt_2e-15_to_2e-14", "hazard", "Packer FP32->FP16 corrupts 2^-15 <= |x| < 2^-14"),
               Quirk("fp16_no_inf_nan", "info", "Blackhole FP16 saturates >65504 and has no Inf/NaN")]
    if l1_acc:
      quirks += [Quirk("fp16_l1_acc_underflow_saturate", "hazard", "FP16 L1 adder bug: 0 < |sum| < 2^-15 saturates to +-65504"),
                 Quirk("l1_acc_fp16_narrow", "hazard", f"FP16 Pack_L1_Acc ({acc_steps} narrow 10-bit/5-exp L1 additions)")]
    return finish(rel_err, 0.0 if (intermediate or l1_acc) else 2.0**-11)
  if dst_dt is dtypes.fp8e4m3 or (out_fmt == DF.LF8 and lf8_e4m3):
    quirks += [Quirk("fp8_e4m3_flush_below_2e-7", "hazard", "FP16ToE4M3 flushes |x| < 2^-7 to signed zero"),
               Quirk("fp8_e4m3_corrupt_2e-7_to_2e-6", "hazard", "FP16ToE4M3 corrupts 2^-7 <= |x| < 2^-6"),
               Quirk("pack_truncates_not_rounds", "hazard", "FP16ToE4M3 truncates mantissa (12.5% rel err)"),
               Quirk("fp8_e4m3_saturate_no_nan", "info", "Packed E4M3 saturates |x| >= 512 to 0x7F with no Inf/NaN")]
    if l1_acc: quirks.append(Quirk("l1_acc_fp8_invalid", "hazard", "L1 accumulate on FP8 adds 4-byte groups as FP32"))
    return finish(2.0**-3, 0.0 if intermediate else 2.0**-4)
  if dst_dt in (dtypes.bfp8, dtypes.bfp4) or out_fmt in (DF.BFP8, DF.BFP8_B, DF.BFP4, DF.BFP4_B):
    is4 = dst_dt is dtypes.bfp4 or out_fmt in (DF.BFP4, DF.BFP4_B)
    if is4:
      quirks += [Quirk("bfp4_truncates_from_bfp8", "hazard", "Packer converts to BFP8 then truncates to BFP4"),
                 Quirk("bfp4_shared_exp_flush", "hazard", "BFP4 shares 1 exp per 16 datums; values < 2^-3 * max flush to +0")]
    else:
      quirks += [Quirk("pack_truncates_not_rounds", "loss", "Packer FP32->BFP8 truncates to BF16 before shared-exp rounding"),
                 Quirk("bfp8_shared_exp_flush", "hazard", "BFP8 shares 1 exp per 16 datums; values < 2^-7 * max flush to +0")]
    if out_fmt in (DF.BFP8, DF.BFP4) and in_fmt == DF.FLOAT32:
      quirks.append(Quirk("bfp_a_wrong_exp_width", "hazard", "BFP*a from FP32 writes 8-bit shared exp instead of 5-bit"))
    if l1_acc: quirks.append(Quirk("l1_acc_bfp_ub", "hazard", "Pack_L1_Acc with BFP output is undefined behavior"))
    return finish(2.0**-2 if is4 else 2.0**-7, 0.0 if intermediate else (2.0**-3 if is4 else 2.0**-7))
  quirks.append(Quirk("unmodeled_pack_format", "hazard", f"Unmodeled pack conversion {src_dt}->{dst_dt}"))
  return finish(1.0, 0.0)

def _intermediate_pack_ids(p: KernelProgram, intermediate_outputs: frozenset[int]) -> set[int]:
  out_idx = {x.id: i for i, x in enumerate(p.outputs)}
  readers: dict[int, list[Op]] = {}
  for o in p.ops:
    for s in o.src: readers.setdefault(s.id, []).append(o)
  ends = {o.arg.opener: o for o in p.ops if o.kind == "END" and isinstance(o.arg, Region)}
  region_out: dict[int, list[int]] = {}
  for o in p.ops:
    if o.kind in ("ELSE", "END") and isinstance(o.arg, Region):
      for s, d in zip(o.src, ends[o.arg.opener].dst): region_out.setdefault(s.id, []).append(d.id)
  def is_consumed(vid: int, seen: set[int]) -> bool:
    if vid in seen: return False
    seen.add(vid)
    if (oi := out_idx.get(vid)) is not None: return oi in intermediate_outputs
    if any(is_consumed(n, seen) for n in region_out.get(vid, ())): return True
    for r in readers.get(vid, ()):
      if r.kind == "DMA" and r.arg == "write":
        did = r.dst[0].id
        if did not in out_idx or out_idx[did] in intermediate_outputs or any(u.kind == "DMA" and u.arg == "read" for u in readers.get(did, ())):
          return True
      elif r.kind not in ("ELSE", "END"): return True
    return False
  res, latest = set(), {}
  for o in p.ops:
    if o.kind != "PACK": continue
    dst = o.dst[0]
    if is_consumed(dst.id, set()): res.add(o.id)
    key = (dst.id, id(dst.offset), dst.nbytes)
    if isinstance(o.arg, PackPlan) and o.arg.accumulate is not None and o.arg.accumulate.vmax and key in latest: res.add(latest[key])
    latest[key] = o.id
  return res

def _analyze_kernel(p: KernelProgram, *, intermediate_outputs: Iterable[int] = (), _cache_trace: KernelProgram | None = None) -> KernelReport:
  from tinybh.compiler.lower import select
  p = select(p) if p.stage == "trace" else (select(p.trace) if p.trace is not None else p)
  inter_packs = _intermediate_pack_ids(p, frozenset(intermediate_outputs))
  users: dict[int, list[Op]] = {}
  producers: dict[int, Op] = {}
  ranges = {o.id: o for o in p.ops if o.kind == "RANGE"}
  for o in p.ops:
    for s in o.src: users.setdefault(s.id, []).append(o)
    for d in o.dst: producers[d.id] = o
  records: list[OpPrecision] = []
  for o in p.ops:
    plan = o.arg
    if not isinstance(plan, InstPlan): continue
    if o.kind == "UNPACK" and isinstance(plan, UnpackPlan): records.append(_analyze_unpack(o, plan, users))
    elif o.kind == "FPU" and plan.kind in ("movd2a", "movd2b"): records.append(_analyze_movd2src(o, plan, users))
    elif o.kind == "FPU" and isinstance(plan, MatrixPlan): records.append(_analyze_fpu(o, plan))
    elif isinstance(plan, SfpuPlan): records.extend(_analyze_sfpu(o, plan))
    elif o.kind == "PACK" and isinstance(plan, PackPlan):
      prod_op = producers.get(o.src[0].id)
      rounded = prod_op is not None and isinstance(prod_op.arg, SfpuPlan) and any(isinstance(u, lr.LUnary) and u.op == "round_bf16" for u in lr.iter_lane(*prod_op.arg.exprs))
      records.append(_analyze_pack(o, plan, rounded_bf16=rounded, intermediate=o.id in inter_packs, ranges=ranges))
  return KernelReport(p.name, tuple(records))

def _span_overlaps(a, b) -> bool:
  if not hasattr(a, "addr") or not hasattr(b, "addr"): return a is b
  return a.card is b.card and a.space == b.space and (a.space != "pending" or a.root is b.root) and a.addr < b.addr + b.nbytes and b.addr < a.addr + a.nbytes

def graph_intermediate_outputs(graph) -> dict[int, set[int]]:
  """Map each kernel key in `graph` to the set of its output indices that are read by subsequent launches."""
  if not hasattr(graph, "ops"): return {}
  out: dict[int, set[int]] = {}
  for i, op in enumerate(graph.ops):
    if op.kind != "exec": continue
    later = [m for nxt in graph.ops[i + 1:] for m in nxt.reads]
    if inter := {oi for oi, w in enumerate(op.writes) if any(_span_overlaps(w, r) for r in later)}:
      key = op.payload[0].pid if hasattr(op.payload[0], "pid") else id(op.payload[0])
      out.setdefault(key, set()).update(inter)
  return out

def _aggregate(entries: Iterable[tuple[Any, KernelProgram | None, frozenset[int], str]]) -> GraphReport:
  cache_idx: dict[Any, int] = {}
  reports: list[KernelReport] = []
  spec_counts: list[int] = []
  launch_counts: Counter[str] = Counter()
  missing: list[str] = []
  total = 0
  for key, kp, inter, label in entries:
    total += 1
    if kp is None: missing.append(label); continue
    if (pos := cache_idx.get(key)) is None:
      pos = cache_idx[key] = len(reports)
      reports.append(_analyze_kernel(kp, intermediate_outputs=inter))
      spec_counts.append(0)
    spec_counts[pos] += 1
    launch_counts[reports[pos].name] += 1
  return GraphReport(tuple(reports), dict(launch_counts), total, tuple(dict.fromkeys(missing)), tuple(spec_counts))

def _analyze_graph(graph) -> GraphReport:
  if hasattr(graph, "compiled") and hasattr(graph, "queue") and callable(graph):
    if (inner := graph.compiled or graph.queue) is None:
      return GraphReport((), {}, 0, (f"{getattr(graph, '__name__', repr(graph))} (not yet captured)",))
    return _analyze_graph(inner)
  if hasattr(graph, "ops") and hasattr(graph, "_kernels"):
    ops, by_pid = graph.ops, graph._kernels
    def execs():
      for i, op in enumerate(ops):
        if op.kind != "exec": continue
        p0 = op.payload[0]
        kp = p0 if isinstance(p0, KernelProgram) else by_pid.get(p0.pid)
        key_id = id(kp) if isinstance(p0, KernelProgram) else p0.pid
        later = [m for nxt in ops[i + 1:] for m in nxt.reads]
        inter = frozenset(oi for oi, w in enumerate(op.writes) if any(_span_overlaps(w, r) for r in later))
        yield (key_id, inter), kp, inter, op.name
    return _aggregate(execs())
  items = list(graph.values()) if isinstance(graph, dict) else list(graph)
  return _aggregate(((kp.binary.pid if isinstance(kp, KernelProgram) and kp.binary else id(kp), kp if isinstance(kp, KernelProgram) else None, frozenset(), repr(kp)) for kp in items))

def analyze(target: Any, *args: Any, grid: Any = None, intermediate_outputs: Iterable[int] = (), **kwargs: Any) -> KernelReport | GraphReport:
  """Audit hardware precision and Blackhole quirks offline for a kernel or multi-kernel graph.

  Inspects every `UNPACK`, `FPU`, `SFPU`, `PACK`, and `Pack_L1_Acc` op against the highest precision
  Blackhole can physically execute for the declared dtypes, flagging truncation, TF32 conversion,
  fast transcendental approximations, and FP16/FP8/BFP hazards.

  Args:
    target: A `Kernel`, `BuiltKernel`, `KernelProgram`, `Queue`, `CompiledQueue`, or `@bh.jit`.
    *args: Input `Buffer` descriptors when auditing an unbuilt `Kernel`.
    grid: Optional `Grid` override for offline lowering.
    intermediate_outputs: Output indices treated as intermediate (consumed by a later kernel).
    **kwargs: Optional scalar bounds forwarded to `target.lower(...)`.

  Returns:
    `KernelReport` for a single kernel, or `GraphReport` for a `Queue` / `@bh.jit`.

  ```python exec="true" source="above" result="python"
  import tinybh as bh
  from tinybh import dtypes

  @bh.kernel
  def fast_silu(g, x):
    out = g.dram(x)
    for i in g.shard(x.shape[0]):
      out[i] = x[i].read().silu(fast=True)
    return out

  rep = bh.verify.precision.analyze(fast_silu, bh.Buffer((140, 16, 16), dtypes.bf16))
  print(rep)
  ```
  """
  if isinstance(target, KernelProgram): return _analyze_kernel(target, intermediate_outputs=intermediate_outputs)
  if hasattr(target, "lower") and callable(target.lower):
    kp = cast(KernelProgram, target.lower(*args, grid=grid, to="select", **kwargs))
    return _analyze_kernel(kp, intermediate_outputs=intermediate_outputs)
  return _analyze_graph(target)
