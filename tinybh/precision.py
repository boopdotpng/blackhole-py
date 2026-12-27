"""Offline hardware precision and quirk auditor for Blackhole kernels and graphs.

Compares every UNPACK, FPU (MVMUL/ELW*), SFPU, PACK, and Pack_L1_Acc operation against
the highest precision Blackhole can physically execute for the declared buffer dtypes.
Entry points: `analyze(target, *args)`, `analyze_kernel(p)`, `analyze_graph(g)`, and `trace(fn, *args)`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import tempfile
from collections import Counter
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any, Iterable, Sequence

from tinybh.autogen import cfg
from tinybh import compiler
from tinybh.compiler import sfpu as lr
from tinybh.compiler.lower import InstPlan, MatrixPlan, PackPlan, SfpuPlan, UnpackPlan, fmt
from tinybh.compiler.ir import KernelProgram, Op
from tinybh.dtype import DType, dtypes
from tinybh.helpers import CACHE_DIR

DF = cfg.DF

# IEEE 754 binary32 machine rounding unit (half-ULP = 2^-24, 24 bits of significand precision).
FP32_EPS = 2.0**-24

# Exact worst-case errors of Blackhole SFPU polynomials / 6-piece LUTs (from tinybh/compiler/sfpu.py).
# Tuple: (actual_err, hw_max_err, err_kind, quirk_code, detail)
_SFPU_FAST_TABLE: dict[str, tuple[float, float, str, str, str]] = {
  "recip_fast":   (3.814697e-6,  FP32_EPS,     "rel", "sfpu_recip_fast",   "1-step Newton-Raphson from ~9b SFPARECIP (vs 3rd-order Halley)"),
  "exp2_fast":    (7.539586e-5,  1.039570e-7,  "rel", "sfpu_exp2_fast",    "degree-3 exp2 polynomial on [-0.5, 0.5] (vs degree-5)"),
  "exp_fast":     (7.539586e-5,  1.075900e-7,  "rel", "sfpu_exp_fast",     "degree-3 base-2 exp polynomial (vs degree-5 natural exp)"),
  "rsqrt_fast":   (8.801212e-4,  1.208489e-7,  "rel", "sfpu_rsqrt_fast",   "10-bit SQRT_10-bits 1-step rsqrt (vs degree-4 polynomial)"),
  "tanh_fast":    (1.172127e-2,  1.075900e-7,  "abs", "sfpu_tanh_fast",    "6-piece FP16 LUT tanh (max abs error 0.0117)"),
  "sigmoid_fast": (1.798621e-2,  1.075900e-7,  "abs", "sfpu_sigmoid_fast", "6-piece FP16 LUT sigmoid (max abs error 0.0180)"),
  "silu_fast":    (7.194484e-2,  1.075900e-7,  "abs", "sfpu_silu_fast",    "6-piece FP16 LUT silu (max abs error 0.0719)"),
  "gelu_fast":    (1.160519e-2,  1.075900e-7,  "abs", "sfpu_gelu_fast",    "6-piece FP16 LUT gelu (max abs error 0.0116)"),
}

# The same functions as SFPLOADMACRO sequences, which a fast function gets when it is alone in its pass. The LUT ones compute
# what the LReg forms do. The reciprocal skips its Newton step and the exponentials build the float from a fixed-point product.
_SFPU_MACRO_TABLE: dict[str, tuple[float, float, str, str, str]] = _SFPU_FAST_TABLE | {
  "recip_fast": (2.0**-9,     FP32_EPS,     "rel", "sfpu_recip_macro", "load macro: unrefined SFPARECIP, ~9-bit (vs 1-step Newton-Raphson in LRegs)"),
  "exp2_fast":  (3.13e-2,     1.039570e-7,  "rel", "sfpu_exp2_macro",  "load macro: piecewise-linear 2^x with 8 fraction bits (vs degree-3 polynomial in LRegs)"),
  "exp_fast":   (3.13e-2,     1.075900e-7,  "rel", "sfpu_exp_macro",   "load macro: piecewise-linear 2^x with 8 fraction bits (vs degree-3 polynomial in LRegs)"),
}

# Format mantissa bits on normal values.
_FMT_MAN_BITS: dict[DType, int] = {
  dtypes.f32: 23,
  dtypes.tf32: 10,
  dtypes.f16: 10,
  dtypes.bf16: 7,
  dtypes.bfp8: 6,
  dtypes.fp8e4m3: 3,
  dtypes.fp8e5m2: 2,
  dtypes.bfp4: 2,
}

_report_cache: dict[bytes, KernelReport] = {}


def _short_origin(origin: str) -> str:
  if not origin:
    return ""
  parts = []
  for item in origin.split(", "):
    path, sep, line = item.rpartition(":")
    parts.append(f"{Path(path).name}:{line}" if sep else item)
  return ", ".join(parts)


def _bits_off(err: float, hw_max_err: float) -> float:
  if err <= hw_max_err:
    return 0.0
  return max(0.0, math.log2(max(err, FP32_EPS) / max(hw_max_err, FP32_EPS)))


def _eff_bits(err: float) -> float:
  if err <= FP32_EPS:
    return 24.0
  return max(0.0, min(24.0, -math.log2(err)))


def mvmul_max_rel_err(a_man_bits: int, b_man_bits: int, phases: frozenset[int]) -> float:
  # Exact worst-case relative omitted-product error for Blackhole MVMUL (5b SrcA x 7b SrcB).
  #
  # Matches tt-isa-documentation/TensixTile/TensixCoprocessor/MatrixUnitArithmetic.md:
  #   - Phase 0: SrcA[9:6] (with implicit 1) x SrcB[9:4] (with implicit 1)
  #   - Phase 1: SrcA[5:1]                   x SrcB[9:4] (with implicit 1)
  #   - Phase 2: SrcA[9:6] (with implicit 1) x SrcB[3:0]
  #   - Phase 3: SrcA[5:1]                   x SrcB[3:0]
  #   - SrcA[0] (bit 0 of 10-bit TF32/FP16 mantissa) is NEVER multiplied in any phase.
  if not (0 <= a_man_bits <= 10 and 0 <= b_man_bits <= 10):
    raise ValueError(f"unsupported Src mantissa widths ({a_man_bits}, {b_man_bits})")
  a_step = 1 << (10 - a_man_bits)
  b_step = 1 << (10 - b_man_bits)
  a_hi = 1024
  a_lo_max = (63 & ~(a_step - 1)) & ~1  # bits 5..1
  a_drop_max = 1 if a_man_bits == 10 else 0  # bit 0 (always dropped by hardware)
  b_hi = 1024
  b_lo_max = 15 & ~(b_step - 1)  # bits 3..0
  worst = 0.0
  for a_lo in (0, a_lo_max):
    for a_drop in (0, a_drop_max):
      for b_lo in (0, b_lo_max):
        A = a_hi + a_lo + a_drop
        B = b_hi + b_lo
        got = 0
        if 0 in phases:
          got += a_hi * b_hi
        if 1 in phases:
          got += a_lo * b_hi
        if 2 in phases:
          got += a_hi * b_lo
        if 3 in phases:
          got += a_lo * b_lo
        err = (A * B - got) / (A * B)
        if err > worst:
          worst = err
  return worst


@dataclass(frozen=True)
class Quirk:
  code: str
  severity: str  # "hazard" | "loss" | "info"
  detail: str

  def to_dict(self) -> dict[str, str]:
    return {"code": self.code, "severity": self.severity, "detail": self.detail}

  @classmethod
  def from_dict(cls, d: dict[str, Any]) -> Quirk:
    return cls(str(d["code"]), str(d["severity"]), str(d["detail"]))


@dataclass(frozen=True)
class OpPrecision:
  op_id: int
  origin: str
  unit: str  # "unpack" | "fpu" | "sfpu" | "pack" | "l1_acc"
  kind: str
  rel_err: float
  hw_max_err: float
  avoidable_err: float
  effective_bits: float
  hw_max_bits: float
  bits_off: float
  intermediate: bool = False
  acc_steps: int = 0  # number of narrow L1-acc additions (0 unless l1_acc fires)
  err_kind: str = "rel"  # "rel" | "abs"
  quirks: tuple[Quirk, ...] = ()

  @property
  def hazards(self) -> tuple[Quirk, ...]:
    return tuple(q for q in self.quirks if q.severity == "hazard")

  @property
  def short_origin(self) -> str:
    return _short_origin(self.origin)

  def to_dict(self) -> dict[str, Any]:
    return {
      "op_id": self.op_id,
      "origin": self.origin,
      "short_origin": self.short_origin,
      "unit": self.unit,
      "kind": self.kind,
      "rel_err": self.rel_err,
      "hw_max_err": self.hw_max_err,
      "avoidable_err": self.avoidable_err,
      "effective_bits": self.effective_bits,
      "hw_max_bits": self.hw_max_bits,
      "bits_off": self.bits_off,
      "intermediate": self.intermediate,
      "acc_steps": self.acc_steps,
      "err_kind": self.err_kind,
      "quirks": [q.to_dict() for q in self.quirks],
    }

  @classmethod
  def from_dict(cls, d: dict[str, Any]) -> OpPrecision:
    return cls(
      op_id=int(d["op_id"]),
      origin=str(d.get("origin", "")),
      unit=str(d["unit"]),
      kind=str(d["kind"]),
      rel_err=float(d["rel_err"]),
      hw_max_err=float(d["hw_max_err"]),
      avoidable_err=float(d["avoidable_err"]),
      effective_bits=float(d["effective_bits"]),
      hw_max_bits=float(d["hw_max_bits"]),
      bits_off=float(d["bits_off"]),
      intermediate=bool(d.get("intermediate", False)),
      acc_steps=int(d.get("acc_steps", 0)),
      err_kind=str(d.get("err_kind", "rel")),
      quirks=tuple(Quirk.from_dict(q) for q in d.get("quirks", ())),
    )


@dataclass(frozen=True)
class KernelReport:
  name: str
  ops: tuple[OpPrecision, ...]
  unknowns: tuple[str, ...] = ()

  @property
  def bits_off(self) -> float:
    return max((o.bits_off for o in self.ops), default=0.0)

  @property
  def avoidable_err(self) -> float:
    return max((o.avoidable_err for o in self.ops), default=0.0)

  @property
  def max_err(self) -> float:
    return max((o.rel_err for o in self.ops), default=0.0)

  @property
  def by_unit(self) -> dict[str, float]:
    out: dict[str, float] = {}
    for o in self.ops:
      out[o.unit] = max(out.get(o.unit, 0.0), o.bits_off)
    return out

  @property
  def quirks(self) -> tuple[Quirk, ...]:
    seen: dict[str, Quirk] = {}
    for o in self.ops:
      for q in o.quirks:
        seen.setdefault(q.code, q)
    return tuple(seen.values())

  @property
  def hazards(self) -> tuple[Quirk, ...]:
    return tuple(q for q in self.quirks if q.severity == "hazard")

  @property
  def worst_op(self) -> OpPrecision | None:
    if not self.ops:
      return None
    return max(self.ops, key=lambda o: (o.bits_off, o.avoidable_err, len(o.hazards), o.rel_err))

  def sites(self, *, include_info: bool = False) -> tuple[OpPrecision, ...]:
    if include_info:
      return tuple(o for o in self.ops if o.bits_off > 0 or o.quirks)
    return tuple(o for o in self.ops if o.bits_off > 0 or o.hazards)

  def to_dict(self) -> dict[str, Any]:
    return {
      "name": self.name,
      "bits_off": round(self.bits_off, 4),
      "avoidable_err": self.avoidable_err,
      "max_err": self.max_err,
      "hazard_count": len(self.hazards),
      "quirk_count": len(self.quirks),
      "by_unit": {u: round(v, 4) for u, v in sorted(self.by_unit.items())},
      "ops": [o.to_dict() for o in self.ops],
      "quirks": [q.to_dict() for q in self.quirks],
      "unknowns": list(self.unknowns),
    }

  @classmethod
  def from_dict(cls, d: dict[str, Any]) -> KernelReport:
    return cls(
      name=str(d.get("name", "")),
      ops=tuple(OpPrecision.from_dict(o) for o in d.get("ops", ())),
      unknowns=tuple(str(u) for u in d.get("unknowns", ())),
    )

  def summary(self, *, verbose: bool = False) -> str:
    head = (
      f"KernelReport({self.name}): bits_off={self.bits_off:.2f} "
      f"avoidable_err={self.avoidable_err:.3e} hazards={len(self.hazards)} ops={len(self.ops)}"
    )
    lines = [head]
    for o in self.sites(include_info=verbose):
      tag = f"{o.bits_off:.2f}b off" if o.bits_off > 0 else "hw-max"
      qcodes = ", ".join(q.code for q in o.quirks)
      extra = f" [{qcodes}]" if qcodes else ""
      loc = o.origin if verbose else (o.short_origin or o.origin)
      lines.append(
        f"  #{o.op_id:<3d} {o.unit:<6s} {o.kind:<34s} {tag:<12s} "
        f"err={o.rel_err:.3e} ({o.err_kind}) hw_max={o.hw_max_err:.3e}{extra} @ {loc}"
      )
    for u in self.unknowns:
      lines.append(f"  [UNKNOWN] {u}")
    return "\n".join(lines)


@dataclass(frozen=True)
class GraphReport:
  kernels: tuple[KernelReport, ...]
  launch_counts: dict[str, int]
  total_launches: int
  missing_kernels: tuple[str, ...] = ()
  spec_counts: tuple[int, ...] = ()

  def _count_for(self, idx: int, k: KernelReport) -> int:
    if idx < len(self.spec_counts):
      return self.spec_counts[idx]
    return self.launch_counts.get(k.name, 1)

  @property
  def bits_off(self) -> float:
    return max((k.bits_off for k in self.kernels), default=0.0)

  @property
  def avoidable_err(self) -> float:
    return max((k.avoidable_err for k in self.kernels), default=0.0)

  @property
  def max_err(self) -> float:
    return max((k.max_err for k in self.kernels), default=0.0)

  @property
  def quirks(self) -> tuple[Quirk, ...]:
    seen: dict[str, Quirk] = {}
    for k in self.kernels:
      for q in k.quirks:
        seen.setdefault(q.code, q)
    return tuple(seen.values())

  @property
  def hazards(self) -> tuple[Quirk, ...]:
    return tuple(q for q in self.quirks if q.severity == "hazard")

  @property
  def by_unit(self) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in self.kernels:
      for o in k.ops:
        out[o.unit] = max(out.get(o.unit, 0.0), o.bits_off)
    return out

  def sites(self, *, include_info: bool = False) -> tuple[tuple[str, int, OpPrecision], ...]:
    rows: list[tuple[str, int, OpPrecision]] = []
    for idx, k in enumerate(self.kernels):
      cnt = self._count_for(idx, k)
      for o in k.sites(include_info=include_info):
        rows.append((k.name, cnt, o))
    rows.sort(key=lambda r: (-r[2].bits_off, -r[2].avoidable_err, -len(r[2].hazards), r[0], r[2].op_id))
    return tuple(rows)

  def summary(self, *, verbose: bool = False) -> str:
    head = (
      f"GraphReport: bits_off={self.bits_off:.2f} avoidable_err={self.avoidable_err:.3e} "
      f"hazards={len(self.hazards)} unique_kernels={len(self.kernels)} launches={self.total_launches}"
    )
    lines = [head]
    if self.by_unit:
      unit_str = " ".join(f"{u}={v:.2f}b" for u, v in sorted(self.by_unit.items()))
      lines.append(f"  by_unit: {unit_str}")
    # Group specializations sharing the same precision profile with EXACT per-profile launch counts.
    groups: dict[tuple, list[Any]] = {}
    for idx, k in enumerate(self.kernels):
      ksites = k.sites()
      if not (ksites or k.unknowns):
        continue
      w = k.worst_op
      gkey = (
        k.name,
        round(k.bits_off, 4),
        round(k.avoidable_err, 12),
        (w.unit, w.kind, w.short_origin) if w else None,
        tuple(q.code for q in k.hazards),
      )
      cnt = self._count_for(idx, k)
      if gkey in groups:
        groups[gkey][0] += 1
        groups[gkey][1] += cnt
      else:
        groups[gkey] = [1, cnt, k]
    ranked = sorted(groups.values(), key=lambda g: (-g[2].bits_off, -g[2].avoidable_err, -len(g[2].hazards), g[2].name))
    for n_specs, cnt, k in ranked:
      qcodes = ", ".join(q.code for q in k.hazards)
      hstr = f" hazards=[{qcodes}]" if qcodes else ""
      w = k.worst_op
      wstr = f" worst={w.unit}:{w.kind}" if w is not None else ""
      loc = f" @ {w.short_origin}" if (w is not None and w.short_origin) else ""
      ksites = k.sites()
      more = f" (+{len(ksites) - 1} more)" if len(ksites) > 1 and not verbose else ""
      sstr = f" ({n_specs} specs)" if n_specs > 1 else ""
      lines.append(f"  {k.name:<28s} x{cnt:<3d} bits_off={k.bits_off:5.2f} err={k.avoidable_err:.3e}{wstr}{loc}{more}{hstr}{sstr}")
      if verbose:
        for o in ksites:
          tag = f"{o.bits_off:.2f}b off" if o.bits_off > 0 else "hw-max"
          oq = ", ".join(q.code for q in o.quirks)
          extra = f" [{oq}]" if oq else ""
          lines.append(f"      #{o.op_id:<3d} {o.unit:<6s} {o.kind:<32s} {tag:<10s}{extra} @ {o.origin}")
    for m in self.missing_kernels:
      lines.append(f"  [UNKNOWN] missing KernelProgram IR for {m}")
    return "\n".join(lines)


# **** Content-addressed report cache (matching tinybh.compiler) ****


@cache
def _precision_version() -> bytes:
  h = hashlib.sha256(compiler._version())
  h.update(hashlib.sha256(Path(__file__).read_bytes()).digest())
  return h.digest()


def _cache_key(p: KernelProgram, inter_outs: frozenset[int]) -> bytes | None:
  try:
    ops = [(o.id, o.kind, o.src, o.dst, o.arg, o.role, o.scope) for o in p.ops]
    body = (p.stage, p.grid, p.cores, p.inputs, p.outputs, p.params, p.updates, ops, tuple(sorted(inter_outs)))
    # Pickle feeds the hash only; disk entries are always JSON, never unpickled.
    return hashlib.sha256(_precision_version() + pickle.dumps(body, protocol=5)).digest()
  except (OSError, pickle.PickleError, TypeError, RecursionError):
    return None


def _cache_read(path: Path, key: bytes) -> KernelReport | None:
  with path.open("rb") as f:
    data = f.read()
  if len(data) <= 32 or hashlib.sha256(key + data[32:]).digest() != data[:32]:
    return None
  return KernelReport.from_dict(json.loads(data[32:].decode("utf-8")))


def _cache_write(path: Path, key: bytes, rep: KernelReport) -> None:
  payload = json.dumps(rep.to_dict(), separators=(",", ":")).encode("utf-8")
  path.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
    try:
      f.write(hashlib.sha256(key + payload).digest() + payload)
      f.close()
      os.replace(f.name, path)
    finally:
      Path(f.name).unlink(missing_ok=True)


def _rebind_origins(rep: KernelReport, p: KernelProgram) -> KernelReport:
  src_ops = p._trace.ops if (hasattr(p, "_trace") and "ops" not in getattr(p, "__dict__", {})) else p.ops
  origins = {o.id: o.origin for o in src_ops}
  ops = tuple(replace(o, origin=origins.get(o.op_id, o.origin)) for o in rep.ops)
  return KernelReport(p.name, ops, rep.unknowns)


def _cfg_map(plan: InstPlan) -> dict[str, object]:
  return {s.field.name: s.value for s in plan.cfg if hasattr(s, "field")}


def _make_op(
  op: Op,
  unit: str,
  kind: str,
  rel_err: float,
  hw_max_err: float,
  *,
  origin: str | None = None,
  intermediate: bool = False,
  acc_steps: int = 0,
  err_kind: str = "rel",
  quirks: Sequence[Quirk] = (),
) -> OpPrecision:
  return OpPrecision(
    op_id=op.id,
    origin=op.origin if origin is None else origin,
    unit=unit,
    kind=kind,
    rel_err=rel_err,
    hw_max_err=hw_max_err,
    avoidable_err=max(0.0, rel_err - hw_max_err),
    effective_bits=_eff_bits(rel_err),
    hw_max_bits=_eff_bits(hw_max_err),
    bits_off=_bits_off(rel_err, hw_max_err),
    intermediate=intermediate,
    acc_steps=acc_steps,
    err_kind=err_kind,
    quirks=tuple(quirks),
  )


def _analyze_unpack(op: Op, plan: UnpackPlan, users: dict[int, list[Op]]) -> OpPrecision:
  cm = _cfg_map(plan)
  src_dt = plan.source or op.src[0].dtype
  dst_dt = plan.target or op.dst[0].dtype
  unit_idx = 1 if op.dst[0].space == "B" else 0
  in_fmt = cm.get(f"unpack[{unit_idx}].in_fmt")
  out_fmt = cm.get(f"unpack[{unit_idx}].out_fmt")
  lf8_e4m3 = bool(cm.get(f"unpack[{unit_idx}].lf8_e4m3", 0))
  to_dst = bool(cm.get(f"unpack[{unit_idx}].unpack_to_dst[0]", op.dst[0].space == "Dst"))

  quirks: list[Quirk] = []
  rel_err = 0.0
  hw_max_err = 0.0
  kind = f"{plan.kind} {src_dt.name}->{dst_dt.name} ({op.dst[0].space})"

  if src_dt is dtypes.f32 and not to_dst:
    if out_fmt == DF.TF32 or dst_dt is dtypes.tf32:
      # UNPACR FP32->TF32 truncates low 13 mantissa bits (DatumBits >> 13).
      # For MVMUL and ELWMUL, Blackhole SrcA/SrcB cannot hold FP32 so TF32 is the hardware max (info);
      # for ELWADD/ELWSUB/widen, direct FP32 unpack to Dst (`unpack_dst`) is lossless (14b off!).
      dst_users = users.get(op.dst[0].id, ()) if op.dst else ()
      mma_only = bool(dst_users) and all(
        u.kind == "FPU" and isinstance(u.arg, InstPlan) and u.arg.kind in ("mma", "mul") for u in dst_users
      )
      rel_err = 2.0**-10
      if mma_only:
        hw_max_err = 2.0**-10
        quirks.append(Quirk("unpack_f32_to_tf32_trunc", "info", "UNPACR FP32->TF32 (Src HW 19b max format; truncates low 13 mantissa bits)"))
      else:
        hw_max_err = 0.0
        quirks.append(Quirk("unpack_f32_to_tf32_trunc", "loss", "UNPACR truncates FP32->TF32 (low 13 mantissa bits dropped; use unpack_dst for exact FP32)"))
    elif out_fmt == DF.FLOAT16_B or dst_dt is dtypes.bf16:
      rel_err = 2.0**-7
      quirks.append(Quirk("unpack_truncates_not_rounds", "hazard", "UNPACR FP32->BF16 truncates low 16 mantissa bits and flushes denormals"))
      quirks.append(Quirk("denormal_ftz", "info", "FP32 denormals flushed to zero on unpack"))
    elif out_fmt == DF.FLOAT16 or dst_dt is dtypes.f16:
      rel_err = 2.0**-10
      quirks.append(Quirk("unpack_truncates_not_rounds", "hazard", "UNPACR FP32->FP16 truncates mantissa bits"))
      quirks.append(Quirk("fp16_corrupt_2e-15_to_2e-14", "hazard", "FP32->FP16 corrupts 2^-15 <= |x| < 2^-14 (drops implicit leading 1 under exp=0)"))
      quirks.append(Quirk("fp16_no_inf_nan", "info", "Blackhole FP16 saturates >65504 and has no Inf/NaN"))
  elif src_dt is dtypes.f16:
    quirks.append(Quirk("fp16_no_inf_nan", "info", "Blackhole FP16 has no Inf/NaN (exp=31 is normal up to 65504)"))
  elif in_fmt == DF.LF8 or src_dt in (dtypes.fp8e4m3, dtypes.fp8e5m2):
    if lf8_e4m3 or src_dt is dtypes.fp8e4m3:
      quirks.append(Quirk("fp8_e4m3_subnormal_ftz", "hazard", "FP8 E4M3 subnormals (|x| < 2^-6) unpack with FP16 exp=0 and flush to zero in FPU"))
      quirks.append(Quirk("fp8_e4m3_max_not_nan", "info", "FP8 E4M3 0x7F/0xFF unpacks as max finite FP16 (not NaN)"))
    else:
      quirks.append(Quirk("fp8_e5m2_no_inf_nan", "info", "FP8 E5M2 0x7F/0xFF unpacks as max finite FP16 (no Inf/NaN)"))
  elif src_dt in (dtypes.bfp8, dtypes.bfp4) or in_fmt in (DF.BFP8, DF.BFP4, DF.BFP8_B, DF.BFP4_B):
    quirks.append(Quirk("bfp_neg_zero_to_neg_inf", "info", "BFP negative zero (sign=1, mag=0) unpacks as -Inf (0xFF80/0xFC00)"))
    if in_fmt in (DF.BFP8, DF.BFP4):
      quirks.append(Quirk("bfp_a_exp_wrap_and_sat", "hazard", "BFP*a unpack wraps out-of-range 5-bit exponents and saturates all-ones"))

  return _make_op(op, "unpack", kind, rel_err, hw_max_err, quirks=quirks)


def _analyze_fpu(op: Op, plan: MatrixPlan) -> OpPrecision:
  cm = _cfg_map(plan)
  fp32_dst = bool(cm.get("math.fp32_dst_acc", 1))
  quirks: list[Quirk] = []
  if not fp32_dst:
    quirks.append(Quirk("dst_16b_acc", "hazard", "16-bit Dst truncates lane alignment to 10b and exposes DstLow() unpredictable bit-12 bug"))

  if plan.kind in ("add", "sub"):
    # ELWADD and ELWSUB present SrcA*1 +- 1*SrcB at full 10-bit Src precision (after unpack).
    quirks.append(Quirk("fpu_lane_10b_align", "info", "FPU lane alignment rounds operands to 10 fractional bits"))
    rel_err = 0.0 if fp32_dst else 2.0**-10
    hw_max_err = 0.0
    return _make_op(op, "fpu", "elw" + plan.kind, rel_err, hw_max_err, quirks=quirks)
  # ELWMUL multiplies through the same 5-bit SrcA by 7-bit SrcB multipliers as MVMUL, one product per lane, so the phase analysis is shared.
  name, inst = ("mma", "MVMUL") if plan.kind == "mma" else ("elwmul", "ELWMUL")

  b, a = op.src[-2:]
  af, bf = fmt(a.dtype), fmt(b.dtype)
  dfa, dfb = cfg.DTYPE_FMT.get(af), cfg.DTYPE_FMT.get(bf)
  if dfa is None or dfb is None:
    return _make_op(
      op,
      "fpu",
      f"{name} {a.dtype.name}x{b.dtype.name}",
      0.0,
      0.0,
      quirks=(Quirk("unmodeled_fpu_format", "info", f"Unmodeled FPU operand formats ({a.dtype.name}, {b.dtype.name})"),),
    )
  ma, mb = dfa.man_bits, dfb.man_bits
  # BFP4 has 1 sign + 3 magnitude bits -> at most 2 mantissa bits after implicit leading 1.
  if a.dtype is dtypes.bfp4:
    ma = 2
  if b.dtype is dtypes.bfp4:
    mb = 2
  if not (0 <= ma <= 10 and 0 <= mb <= 10):
    return _make_op(
      op,
      "fpu",
      f"{name} {a.dtype.name}x{b.dtype.name}",
      0.0,
      0.0,
      quirks=(Quirk("unmodeled_fpu_format", "info", f"Unsupported Src mantissa widths ({ma}, {mb})"),),
    )

  phases_n = plan.fidelity or 1
  incr = int(cm.get("addr_mod[6].fidelity_incr", 1)) if phases_n > 1 else 0
  active_phases = frozenset((k * incr) & 3 for k in range(phases_n))
  if phases_n > 1 and len(active_phases) < phases_n:
    quirks.append(Quirk(f"{name}_duplicate_phase", "hazard", f"{inst} runs {phases_n} phases with fidelity_incr={incr}, repeating phases {sorted(active_phases)}"))

  rel_err = mvmul_max_rel_err(ma, mb, active_phases)
  hw_max_err = mvmul_max_rel_err(ma, mb, frozenset({0, 1, 2, 3}))

  if ma == 10:
    quirks.append(Quirk("srca_tf32_lsb_drop", "info", "Blackhole FPU never multiplies SrcA mantissa bit 0 (1/1025 floor even at HiFi4)"))
  quirks.append(Quirk("fpu_lane_10b_align", "info", ("FPU 8-product lane alignment" if plan.kind == "mma" else "FPU lane alignment") + " rounds each product to 10 fractional bits"))
  if rel_err > hw_max_err:
    quirks.append(Quirk(
      f"{name}_hifi{phases_n}_partial_omit",
      "loss",
      f"{inst} {a.dtype.name}x{b.dtype.name} HiFi{phases_n} (phases={sorted(active_phases)}) omits up to {rel_err * 100:.4f}% of each product",
    ))
  if not fp32_dst:
    rel_err = max(rel_err, 2.0**-10)

  kind = f"{name} {a.dtype.name}x{b.dtype.name} HiFi{phases_n}"
  return _make_op(op, "fpu", kind, rel_err, hw_max_err, quirks=quirks)


def _sfpu_origin(op: Op, plan: SfpuPlan) -> str:
  if plan.origins:
    uniq = tuple(dict.fromkeys(o for o in plan.origins if o))
    if uniq:
      return ", ".join(uniq)
  return op.origin


def _analyze_sfpu(op: Op, plan: SfpuPlan) -> list[OpPrecision]:
  out: list[OpPrecision] = []
  if not plan.exprs:
    return out
  origin = _sfpu_origin(op, plan)
  nodes = tuple(lr.iter_lane(*plan.exprs))
  seen_fast: set[str] = set()
  seen_lut = False
  for u in nodes:
    if isinstance(u, lr.LUnary) and u.op in _SFPU_FAST_TABLE and u.op not in seen_fast:
      seen_fast.add(u.op)
      err, hw_max, ekind, code, detail = (_SFPU_MACRO_TABLE if plan.macro else _SFPU_FAST_TABLE)[u.op]
      out.append(_make_op(
        op,
        "sfpu",
        u.op,
        err,
        hw_max,
        origin=origin,
        err_kind=ekind,
        quirks=(Quirk(code, "loss", detail),),
      ))
    elif isinstance(u, lr.LUnary) and u.op == "stoch_round":
      man = _FMT_MAN_BITS.get(u.dtype, 7)
      err = 2.0**-man  # stochastic rounding can step by 1 ULP, plus >= bias on exact values
      hw_max = 2.0**-(man + 1)
      out.append(_make_op(
        op,
        "sfpu",
        f"stoch_round({u.dtype.name})",
        err,
        hw_max,
        origin=origin,
        quirks=(Quirk("stoch_round_bias", "hazard", "Blackhole SFPSTOCHRND compares >= count, biasing exact inputs upward when count=0"),),
      ))
    elif isinstance(u, lr.LUnary) and u.op == "arecip":
      # Raw hardware 9-10b reciprocal without Newton-Raphson refinement
      if not any(isinstance(p, lr.LUnary) and p.op in ("recip", "recip_fast") for p in nodes):
        out.append(_make_op(
          op,
          "sfpu",
          "arecip",
          2.0**-9,
          FP32_EPS,
          origin=origin,
          quirks=(Quirk("sfpu_raw_arecip", "loss", "Unrefined SFPARECIP has ~9-bit accuracy (~2^-9 max rel err)"),),
        ))
    elif isinstance(u, lr.LSf) and u.op == "lut" and not seen_lut:
      seen_lut = True
      out.append(_make_op(
        op,
        "sfpu",
        "lut6",
        0.0,
        0.0,
        origin=origin,
        quirks=(Quirk("sfpu_lut6_fp16_coeff", "info", "Custom 6-piece SFPLUTFP32 LUT uses FP16-quantized piecewise-linear coefficients"),),
      ))
  return out


def _l1_acc_steps(op: Op, plan: PackPlan, ranges: dict[int, Op]) -> int:
  acc = plan.accumulate
  if acc is None:
    return 1 if bool(_cfg_map(plan).get("pack.ctx[0].l1_acc", 0)) else 0
  if acc.op == "const":
    if not acc.arg:
      return 0
    # Unconditional accumulate (e.g. a second fold continuing an existing L1 accumulator)
    # Count only outer slab loops carrying an L1 accumulator (exclude spatial rm/rn loops).
    steps = 1
    for sid in op.scope:
      if sid >= 0 and (r := ranges.get(sid)) is not None and any(x.space == "L1" for x in r.dst):
        steps *= max(1, int(r.arg.bound.vmax))
    return steps

  # Dynamic predicate like `s > 0`: accumulates on every trip after the first overwrite!
  def _idx_ids(v):
    if v.op == "index":
      yield v.arg
    for s in v.src:
      yield from _idx_ids(s)

  pred_loops = set(_idx_ids(acc))
  steps = 1
  for sid in op.scope:
    if sid >= 0 and (r := ranges.get(sid)) is not None and (sid in pred_loops or any(x.space == "L1" for x in r.dst)):
      n = max(1, int(r.arg.bound.vmax))
      steps *= (n - 1) if sid in pred_loops else n
  return max(1, steps)


def _analyze_pack(
  op: Op,
  plan: PackPlan,
  *,
  rounded_bf16: bool,
  intermediate: bool,
  ranges: dict[int, Op],
) -> OpPrecision:
  cm = _cfg_map(plan)
  src_dt = plan.source or op.src[0].dtype
  dst_dt = plan.target or op.dst[0].dtype
  in_fmt = cm.get("pack.ctx[0].in_fmt")
  out_fmt = cm.get("pack.ctx[0].out_fmt")
  lf8_e4m3 = bool(cm.get("pack.lf8_e4m3", 0))
  round_10b = bool(cm.get("pack.round_10b", 0))
  acc_steps = _l1_acc_steps(op, plan, ranges)
  l1_acc = acc_steps > 0

  unit = "l1_acc" if l1_acc else "pack"
  role = "intermediate" if intermediate else "output"
  step_tag = f", {acc_steps} adds" if l1_acc else ""
  kind = f"{unit} {src_dt.name}->{dst_dt.name} ({role}{step_tag})"
  quirks: list[Quirk] = []

  if dst_dt in (dtypes.i32, dtypes.u32):
    return _make_op(op, unit, kind, 0.0, 0.0, intermediate=intermediate, acc_steps=acc_steps)

  if dst_dt is dtypes.f32:
    if l1_acc:
      quirks.append(Quirk("denormal_ftz", "info", "L1 FP32 accumulate flushes denormals to zero"))
    return _make_op(op, unit, kind, 0.0, 0.0, intermediate=intermediate, acc_steps=acc_steps, quirks=quirks)

  if dst_dt is dtypes.bf16:
    if rounded_bf16 and not l1_acc:
      rel_err = 2.0**-8  # rounded to nearest (7b mantissa -> 0.5 ULP = 2^-8)
      quirks.append(Quirk("denormal_ftz", "info", "SFPU round_bf16 flushes denormals to zero"))
    else:
      # Late conversion FP32->BF16 truncates low 16 mantissa bits (2^-7 biased toward 0).
      # When Pack_L1_Acc runs across S slabs, each truncated slab adds in 7b BF16 (2^-8 per add).
      rel_err = 1.0 - (1.0 - 2.0**-7) * ((1.0 - 2.0**-8) ** acc_steps) if l1_acc else 2.0**-7
      quirks.append(Quirk("pack_truncates_not_rounds", "hazard", "Packer FP32->BF16 late conversion truncates (2^-7 rel err, biased toward 0)"))
    if l1_acc:
      quirks.append(Quirk("l1_acc_bf16_narrow", "hazard", f"Hybrid FP32-Dst + BF16 Pack_L1_Acc ({acc_steps} narrow 7-bit L1 additions; use l1.empty(shape, f32) for full FP32 acc)"))
      quirks.append(Quirk("l1_acc_bf16_nan_as_finite", "hazard", "Blackhole BF16 L1 adder treats NaN as finite exp=255 and flushes |sum|<2^-126 before rounding"))
    hw_max_err = 0.0 if (intermediate or l1_acc) else 2.0**-8
    return _make_op(op, unit, kind, rel_err, hw_max_err, intermediate=intermediate, acc_steps=acc_steps, quirks=quirks)

  if dst_dt is dtypes.f16:
    step_err = 2.0**-11 if round_10b else 2.0**-10
    rel_err = 1.0 - (1.0 - step_err) * ((1.0 - 2.0**-11) ** acc_steps) if l1_acc else step_err
    if not round_10b:
      quirks.append(Quirk("pack_truncates_not_rounds", "hazard", "Packer FP32->FP16 without round_10b truncates mantissa"))
    quirks.append(Quirk("fp16_corrupt_2e-15_to_2e-14", "hazard", "Packer FP32->FP16 corrupts 2^-15 <= |x| < 2^-14 (keeps mantissa under exp=0, dropping implicit 1)"))
    quirks.append(Quirk("fp16_no_inf_nan", "info", "Blackhole FP16 saturates >65504 and converts NaN to Inf/max"))
    if l1_acc:
      quirks.append(Quirk("fp16_l1_acc_underflow_saturate", "hazard", "Blackhole FP16 L1 adder bug: 0 < |sum| < 2^-15 saturates to +-65504 (Sign | 0x7FFF)!"))
      quirks.append(Quirk("l1_acc_fp16_narrow", "hazard", f"Hybrid FP32-Dst + FP16 Pack_L1_Acc ({acc_steps} narrow 10-bit/5-exp L1 additions)"))
    hw_max_err = 0.0 if (intermediate or l1_acc) else 2.0**-11
    return _make_op(op, unit, kind, rel_err, hw_max_err, intermediate=intermediate, acc_steps=acc_steps, quirks=quirks)

  if dst_dt is dtypes.fp8e4m3 or (out_fmt == DF.LF8 and lf8_e4m3):
    # select.py sets in_fmt=FLOAT16, round_10b=1, lf8_e4m3=1 -> early rounds to TF32->FP16, late FP16ToE4M3 truncates!
    rel_err = 2.0**-3  # 3-bit mantissa truncated (Man >> 7) -> 12.5% worst-case on normals
    quirks.append(Quirk("fp8_e4m3_flush_below_2e-7", "hazard", "Blackhole packer FP16ToE4M3 flushes ALL |x| < 2^-7 (FP16 Exp<8) to signed zero (drops IEEE E4M3 subnormals)"))
    quirks.append(Quirk("fp8_e4m3_corrupt_2e-7_to_2e-6", "hazard", "Blackhole packer FP16ToE4M3 corrupts 2^-7 <= |x| < 2^-6 (keeps top 3 mantissa bits under Exp=0, dropping implicit 1)"))
    quirks.append(Quirk("pack_truncates_not_rounds", "hazard", "Packer FP16ToE4M3 truncates mantissa (Man >> 7, 12.5% rel err vs 6.25% rounded) after early TF32 rounding (double conversion)"))
    quirks.append(Quirk("fp8_e4m3_saturate_no_nan", "info", "Packed E4M3 saturates |x| >= 512 to 0x7F (480) with no Inf/NaN"))
    if l1_acc:
      quirks.append(Quirk("l1_acc_fp8_invalid", "hazard", "L1 accumulate on FP8 adds 4-byte groups as FP32 instead of FP8 datums!"))
    hw_max_err = 0.0 if intermediate else 2.0**-4
    return _make_op(op, unit, kind, rel_err, hw_max_err, intermediate=intermediate, quirks=quirks)

  if dst_dt is dtypes.bfp8 or out_fmt in (DF.BFP8, DF.BFP8_B):
    rel_err = 2.0**-7  # 6-bit mantissa rounded for group max; smaller elements lose more
    quirks.append(Quirk("pack_truncates_not_rounds", "loss", "Packer FP32->BFP8 late path truncates to BF16 before rounding to 16-datum shared-exp BFP8"))
    quirks.append(Quirk("bfp8_shared_exp_flush", "hazard", "BFP8 shares one exponent per 16 datums; values < 2^-7 * group_max flush to +0"))
    if out_fmt == DF.BFP8 and in_fmt == DF.FLOAT32:
      quirks.append(Quirk("bfp_a_wrong_exp_width", "hazard", "Blackhole BFP8a from FP32 intermediate writes 8-bit shared exp (BFP8) instead of 5-bit BFP8a!"))
    if l1_acc:
      quirks.append(Quirk("l1_acc_bfp_ub", "hazard", "Pack_L1_Acc with BFP output is UndefinedBehavior on Blackhole!"))
    hw_max_err = 0.0 if intermediate else 2.0**-7
    return _make_op(op, unit, kind, rel_err, hw_max_err, intermediate=intermediate, quirks=quirks)

  if dst_dt is dtypes.bfp4 or out_fmt in (DF.BFP4, DF.BFP4_B):
    rel_err = 2.0**-2  # 2 mantissa bits for group max, truncated from BFP8 -> 25% worst-case
    quirks.append(Quirk("bfp4_truncates_from_bfp8", "hazard", "Packer converts to BFP8 then TRUNCATES to 3-bit magnitude BFP4"))
    quirks.append(Quirk("bfp4_shared_exp_flush", "hazard", "BFP4 shares one exponent per 16 datums; values < 2^-3 * group_max flush to +0"))
    if out_fmt == DF.BFP4 and in_fmt == DF.FLOAT32:
      quirks.append(Quirk("bfp_a_wrong_exp_width", "hazard", "Blackhole BFP4a from FP32 intermediate writes 8-bit shared exp (BFP4) instead of 5-bit BFP4a!"))
    if l1_acc:
      quirks.append(Quirk("l1_acc_bfp_ub", "hazard", "Pack_L1_Acc with BFP output is UndefinedBehavior on Blackhole!"))
    hw_max_err = 0.0 if intermediate else 2.0**-3
    return _make_op(op, unit, kind, rel_err, hw_max_err, intermediate=intermediate, quirks=quirks)

  return _make_op(
    op,
    unit,
    kind,
    1.0,
    0.0,
    intermediate=intermediate,
    quirks=(Quirk("unmodeled_pack_format", "hazard", f"Unmodeled pack conversion {src_dt}->{dst_dt}"),),
  )


def _select_program(p: KernelProgram) -> KernelProgram:
  from tinybh.compiler.lower import select

  if p.stage == "trace":
    return select(p)
  # Avoid running full place/split on disk-cached _CachedProgram when select suffices.
  if p.trace is not None: return select(p.trace)
  return p


def _intermediate_pack_ids(p: KernelProgram, intermediate_outputs: frozenset[int]) -> set[int]:
  out_idx_by_id = {x.id: i for i, x in enumerate(p.outputs)}
  readers: dict[int, list[Op]] = {}
  for o in p.ops:
    for s in o.src:
      readers.setdefault(s.id, []).append(o)
  # The sources of an ELSE or END are the values its arm forwards to the END's results.
  ends_by_opener = {o.arg.opener: o for o in p.ops if o.kind == "END"}
  region_out: dict[int, list[int]] = {}
  for o in p.ops:
    if o.kind in ("ELSE", "END"):
      for s, d in zip(o.src, ends_by_opener[o.arg.opener].dst):
        region_out.setdefault(s.id, []).append(d.id)

  def is_consumed(val_id: int, seen: set[int]) -> bool:
    if val_id in seen:
      return False
    seen.add(val_id)
    if (oi := out_idx_by_id.get(val_id)) is not None:
      return oi in intermediate_outputs
    for nxt in region_out.get(val_id, ()):
      if is_consumed(nxt, seen):
        return True
    for r in readers.get(val_id, ()):
      if r.kind == "COPY" and r.arg == "write":
        dst_id = r.dst[0].id
        if dst_id in out_idx_by_id:
          if out_idx_by_id[dst_id] in intermediate_outputs:
            return True
          if any(u.kind == "COPY" and u.arg == "read" for u in readers.get(dst_id, ())):
            return True
        else:
          return True
      elif r.kind in ("ELSE", "END"):
        continue
      else:
        # Consumed by an unpack, L1_ACC, collective, outer loop carry, etc. -> intermediate!
        return True
    return False

  res: set[int] = set()
  latest = {}
  for o in p.ops:
    if o.kind != "PACK": continue
    dst = o.dst[0]
    if is_consumed(dst.id, set()): res.add(o.id)
    # A later L1 accumulation reads the preceding pack through its destination.
    key = dst.id, id(dst.offset), dst.nbytes
    if o.arg.accumulate is not None and o.arg.accumulate.vmax and key in latest:
      res.add(latest[key])
    latest[key] = o.id
  return res


def _compute_kernel_report(p: KernelProgram, inter_outs: frozenset[int]) -> KernelReport:
  p = _select_program(p)
  inter_packs = _intermediate_pack_ids(p, inter_outs)

  users: dict[int, list[Op]] = {}
  producers: dict[int, Op] = {}
  ranges: dict[int, Op] = {}
  for o in p.ops:
    if o.kind == "RANGE":
      ranges[o.id] = o
    for s in o.src:
      users.setdefault(s.id, []).append(o)
    for d in o.dst:
      producers[d.id] = o

  records: list[OpPrecision] = []
  unknowns: list[str] = []
  for o in p.ops:
    plan = o.arg
    if not isinstance(plan, InstPlan):
      continue
    if o.kind == "UNPACK":
      records.append(_analyze_unpack(o, plan, users))
    elif o.kind == "FPU" and plan.kind != "widen":
      records.append(_analyze_fpu(o, plan))
    elif isinstance(plan, SfpuPlan):
      records.extend(_analyze_sfpu(o, plan))
    elif o.kind == "PACK":
      prod_op = producers.get(o.src[0].id)
      rounded_bf16 = (
        prod_op is not None
        and isinstance(prod_op.arg, SfpuPlan)
        and any(isinstance(u, lr.LUnary) and u.op == "round_bf16" for u in lr.iter_lane(*prod_op.arg.exprs))
      )
      records.append(_analyze_pack(o, plan, rounded_bf16=rounded_bf16, intermediate=o.id in inter_packs, ranges=ranges))
  return KernelReport(p.name, tuple(records), tuple(unknowns))


def analyze_kernel(
  p: KernelProgram,
  *,
  intermediate_outputs: Iterable[int] = (),
  _cache_trace: KernelProgram | None = None,
) -> KernelReport:
  inter_outs = frozenset(intermediate_outputs)
  key_src = (
    _cache_trace
    if _cache_trace is not None
    else (p._trace if (hasattr(p, "_trace") and getattr(p._trace, "stage", None) == "trace") else p)
  )
  key = _cache_key(key_src, inter_outs) if compiler.TT_KERNEL_CACHE else None
  if key is not None:
    if (hit := _report_cache.get(key)) is not None:
      return _rebind_origins(hit, p)
    path = Path(CACHE_DIR) / "precision" / f"{key.hex()}.json"
    try:
      if (disk := _cache_read(path, key)) is not None:
        _report_cache[key] = disk
        return _rebind_origins(disk, p)
    except (OSError, ValueError, KeyError, TypeError):
      pass

  rep = _compute_kernel_report(p, inter_outs)
  if key is not None:
    _report_cache[key] = rep
    try:
      _cache_write(Path(CACHE_DIR) / "precision" / f"{key.hex()}.json", key, rep)
    except OSError:
      pass
  return rep


def _span_overlaps(a, b) -> bool:
  if a.card is not b.card or a.space != b.space:
    return False
  if a.space == "pending" and a.root is not b.root:
    return False
  return a.addr < b.addr + b.nbytes and b.addr < a.addr + a.nbytes


def graph_intermediate_outputs(graph) -> dict[int, set[int]]:
  if not hasattr(graph, "ops"):
    return {}
  ops = graph.ops
  out: dict[int, set[int]] = {}
  for idx, op in enumerate(ops):
    if op.kind != "exec":
      continue
    prog = op.payload[0]
    later_reads = [m for later in ops[idx + 1 :] for m in later.reads]
    inter = {oi for oi, w in enumerate(op.writes) if any(_span_overlaps(w, r) for r in later_reads)}
    if inter:
      out.setdefault(prog.pid, set()).update(inter)
  return out


def analyze_graph(graph) -> GraphReport:
  # Case 0: @jit wrapper (inspects .compiled or .graph without executing)
  if hasattr(graph, "compiled") and hasattr(graph, "graph") and callable(graph):
    inner = graph.compiled or graph.graph
    if inner is None:
      name = getattr(graph, "__name__", repr(graph))
      return GraphReport((), {}, 0, (f"{name} (not yet traced; call it once or use precision.trace(fn, *args))",))
    return analyze_graph(inner)

  # Case 1: CommandGraph or CompiledGraph (has .ops and ._kernels)
  if hasattr(graph, "ops") and hasattr(graph, "_kernels"):
    ops = graph.ops
    kernels_by_pid = graph._kernels
    exec_indices = [i for i, op in enumerate(ops) if op.kind == "exec"]
    cache_idx: dict[tuple[int, frozenset[int]], int] = {}
    reports: list[KernelReport] = []
    spec_counts: list[int] = []
    launch_counts: Counter[str] = Counter()
    missing: list[str] = []

    for idx in exec_indices:
      op = ops[idx]
      prog = op.payload[0]
      kp = kernels_by_pid.get(prog.pid)
      if kp is None:
        missing.append(op.name)
        continue
      later_reads = [m for later in ops[idx + 1 :] for m in later.reads]
      inter_outs = frozenset(
        oi for oi, w in enumerate(op.writes) if any(_span_overlaps(w, r) for r in later_reads)
      )
      key = (prog.pid, inter_outs)
      if (pos := cache_idx.get(key)) is None:
        rep = analyze_kernel(kp, intermediate_outputs=inter_outs)
        pos = cache_idx[key] = len(reports)
        reports.append(rep)
        spec_counts.append(0)
      spec_counts[pos] += 1
      launch_counts[reports[pos].name] += 1
    return GraphReport(tuple(reports), dict(launch_counts), len(exec_indices), tuple(dict.fromkeys(missing)), tuple(spec_counts))

  # Case 2: _OfflineGraph (examples/inkling.py, examples/train_llama3.py: has .launches and optional .programs)
  if hasattr(graph, "launches"):
    launches = graph.launches
    by_pid: dict[int, KernelProgram] = {}
    for kp in getattr(graph, "programs", {}).values():
      if isinstance(kp, KernelProgram) and kp.binary is not None:
        by_pid[kp.binary.pid] = kp
    cache_off: dict[int, int] = {}
    reports = []
    spec_counts = []
    launch_counts = Counter()
    missing = []
    for item in launches:
      raw = item[1] if isinstance(item, tuple) else item
      kp = raw if isinstance(raw, KernelProgram) else by_pid.get(getattr(raw, "pid", None))
      if kp is None:
        missing.append(item[0] if isinstance(item, tuple) else str(raw))
        continue
      pid = kp.binary.pid if kp.binary is not None else id(kp)
      if (pos := cache_off.get(pid)) is None:
        rep = analyze_kernel(kp)
        pos = cache_off[pid] = len(reports)
        reports.append(rep)
        spec_counts.append(0)
      spec_counts[pos] += 1
      launch_counts[reports[pos].name] += 1
    return GraphReport(tuple(reports), dict(launch_counts), len(launches), tuple(dict.fromkeys(missing)), tuple(spec_counts))

  # Case 3: Iterable / mapping of KernelPrograms
  items = list(graph.values()) if isinstance(graph, dict) else list(graph)
  reports = []
  spec_counts = []
  launch_counts = Counter()
  seen: dict[int, int] = {}
  missing = []
  for kp in items:
    if not isinstance(kp, KernelProgram):
      missing.append(repr(kp))
      continue
    key = kp.binary.pid if getattr(kp, "binary", None) is not None else id(kp)
    if (pos := seen.get(key)) is None:
      rep = analyze_kernel(kp)
      pos = seen[key] = len(reports)
      reports.append(rep)
      spec_counts.append(0)
    spec_counts[pos] += 1
    launch_counts[reports[pos].name] += 1
  return GraphReport(tuple(reports), dict(launch_counts), len(items), tuple(dict.fromkeys(missing)), tuple(spec_counts))


def trace(fn, *args, grid=None, **kwargs) -> GraphReport:
  from tinybh.compiler.authored import _trace_hook
  launches: list[tuple[KernelProgram, tuple[int, ...], tuple[int, ...]]] = []

  def hook(k, kargs, kkwargs):
    ins = [a for a in kargs if a is not None]
    p = k.lower(*kargs, grid=grid, to="trace", **kkwargs)
    upd = dict(p.updates)
    out = tuple(ins[upd[i]] if i in upd else x.buffer() for i, x in enumerate(p.outputs))
    launches.append((p, tuple(id(x) for x in ins), tuple(id(x) for x in out)))
    return p.result(out)

  token = _trace_hook.set(hook)
  try:
    fn(*args, **kwargs)
  finally:
    _trace_hook.reset(token)

  # Backward pass: find every buffer id read by a later launch in the traced step.
  later_reads: list[frozenset[int]] = [frozenset()] * len(launches)
  seen_reads: set[int] = set()
  for i in range(len(launches) - 1, -1, -1):
    later_reads[i] = frozenset(seen_reads)
    seen_reads.update(launches[i][1])

  cache_idx: dict[tuple[bytes | int, frozenset[int]], int] = {}
  reports: list[KernelReport] = []
  spec_counts: list[int] = []
  launch_counts: Counter[str] = Counter()

  for i, (p, _, out_ids) in enumerate(launches):
    inter_outs = frozenset(oi for oi, oid in enumerate(out_ids) if oid in later_reads[i])
    ck = _cache_key(p, inter_outs)
    key = (ck if ck is not None else id(p), inter_outs)
    if (pos := cache_idx.get(key)) is None:
      rep = analyze_kernel(p, intermediate_outputs=inter_outs)
      pos = cache_idx[key] = len(reports)
      reports.append(rep)
      spec_counts.append(0)
    spec_counts[pos] += 1
    launch_counts[reports[pos].name] += 1
  return GraphReport(tuple(reports), dict(launch_counts), len(launches), (), tuple(spec_counts))


def analyze(target, *args, grid=None, intermediate_outputs: Iterable[int] = (), **kwargs) -> KernelReport | GraphReport:
  """Audit hardware precision for a `@bh.kernel`, `BuiltKernel`, `KernelProgram`, `CommandGraph`, `CompiledGraph`, or `@jit`."""
  if isinstance(target, KernelProgram):
    return analyze_kernel(target, intermediate_outputs=intermediate_outputs)
  if hasattr(target, "lower") and callable(target.lower):
    p = target.lower(*args, grid=grid, to="select", **kwargs)
    return analyze_kernel(p, intermediate_outputs=intermediate_outputs)
  return analyze_graph(target)
