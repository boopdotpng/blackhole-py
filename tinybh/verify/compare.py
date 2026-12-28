"""Unified pure-symbolic functional verification API: `check()` and `compare()`."""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Any
from tinygrad import Tensor, graph_rewrite
from tinybh.autogen import cfg
from tinybh.compiler.lower import fmt
from tinybh.dtype import dtypes as bh_dtypes
from tinybh.precision import GraphReport, OpPrecision
from tinybh.runtime.buffer import Buffer
from tinybh.runtime.grid import P150
from tinybh.verify.egraph import prove_equal
from tinybh.verify.lift import TraceResult, _logical_shape, _pm_canonicalize_reduces, pm_strip_float_casts, trace
from tinybh.verify.tg import SpecGraph, canonicalize_ranges, lower_spec, param

EQUAL, DIFFERENT, UNKNOWN = "EQUAL", "DIFFERENT", "UNKNOWN"
_FPU_FID_RE = re.compile(r"^(?:mma|elwmul)\s+(\w+)x(\w+)\s+HiFi(\d+)$")
_DT_BY_NAME = {dt.name: dt for dt in (bh_dtypes.f32, bh_dtypes.tf32, bh_dtypes.f16, bh_dtypes.bf16, bh_dtypes.bfp8, bh_dtypes.bfp4, bh_dtypes.fp8e4m3, bh_dtypes.fp8e5m2)}

@dataclass(frozen=True)
class CheckResult:
  verdict: str
  trace: TraceResult
  ref: SpecGraph
  precision: GraphReport
  detail: str = ""
  def summary(self) -> str:
    return "\n".join([f"CheckResult({self.verdict}): outputs={self.trace.math.shapes}" + (f" ({self.detail})" if self.detail else ""), self.precision.summary()])

@dataclass(frozen=True)
class CompareResult:
  verdict: str
  a: TraceResult
  b: TraceResult
  precision_diff: tuple[tuple[OpPrecision, ...], tuple[OpPrecision, ...]]
  static_delta: dict[str, Any]
  detail: str = ""
  def summary(self) -> str:
    lines = [f"CompareResult({self.verdict}): outputs={self.a.math.shapes}", *([f"  detail: {self.detail}"] if self.detail else []), f"  static_delta: {self.static_delta}"]
    for sign, label, ops in (("-", "A", self.precision_diff[0]), ("+", "B", self.precision_diff[1])):
      lines.extend(f"  {sign} only in {label} [{o.unit}] {o.kind} ({o.bits_off:.2f}b off): {', '.join(q.code for q in o.quirks)}" for o in ops)
    return "\n".join(lines)

def _compare_specs(want_spec: SpecGraph, got_spec: SpecGraph) -> tuple[str, str]:
  if want_spec.shapes != got_spec.shapes: raise ValueError(f"{DIFFERENT}: expected output shapes {want_spec.shapes}, got {got_spec.shapes}")
  used_egraph, rules = False, pm_strip_float_casts + _pm_canonicalize_reduces
  for i in range(len(want_spec.outputs)):
    w, g = (canonicalize_ranges(graph_rewrite(s.inline_output(i), rules)) for s in (want_spec, got_spec))
    if w is g: continue
    if prove_equal(w, g): used_egraph = True; continue
    raise ValueError(f"{UNKNOWN} at output {i} {want_spec.shapes[i]}: could not prove symbolic equivalence")
  return EQUAL, ("symbolic e-graph proof" if used_egraph else "exact symbolic match")

def _fpu_fidelity_gap(o: OpPrecision) -> tuple[int, int] | None:
  if o.unit != "fpu" or not any(q.code.endswith("_partial_omit") for q in o.quirks): return None
  if (m := _FPU_FID_RE.match(o.kind)) is None: return (1, 4)
  a_dt, b_dt, got_fid = _DT_BY_NAME.get(m.group(1)), _DT_BY_NAME.get(m.group(2)), int(m.group(3))
  if a_dt is None or b_dt is None: return (got_fid, 4)
  best, _ = cfg.fidelity_plan(fmt(a_dt), fmt(b_dt), exact=False)
  return (got_fid, best) if got_fid < best else None

def _precision_sites(report: GraphReport) -> tuple[OpPrecision, ...]:
  return tuple(o for kr in report.kernels for o in kr.ops if
               any(q.code == "unpack_f32_to_tf32_trunc" for q in o.quirks) or _fpu_fidelity_gap(o) is not None or
               (o.unit == "sfpu" and o.bits_off > 0) or (o.unit in ("pack", "l1_acc") and (o.intermediate or o.unit == "l1_acc") and o.bits_off > 0))

def _check_precision(report: GraphReport, *, fidelity: int | None = None, approx: bool = False, tf32: bool = False, narrow: bool = False) -> None:
  bad: list[tuple[str, OpPrecision, str]] = []
  for o in _precision_sites(report):
    if any(q.code == "unpack_f32_to_tf32_trunc" for q in o.quirks):
      if not tf32: bad.append(("tf32_trunc", o, next(q.detail for q in o.quirks if q.code == "unpack_f32_to_tf32_trunc")))
    elif (gap := _fpu_fidelity_gap(o)) is not None:
      if fidelity is None or gap[0] < fidelity: bad.append(("fidelity", o, next(q.detail for q in o.quirks if q.code.endswith("_partial_omit"))))
    elif o.unit == "sfpu" and not approx: bad.append(("approx", o, "; ".join(q.detail for q in o.quirks) or o.kind))
    elif o.unit in ("pack", "l1_acc") and not narrow: bad.append(("narrow_pack", o, "; ".join(q.detail for q in o.quirks) or o.kind))
  if bad:
    raise ValueError("\n".join(["PRECISION: unbudgeted deviation(s) from best-case Blackhole precision:",
                                *(f"  [{t}] {o.origin}: {o.kind} ({o.bits_off:.2f}b off) — {m}" for t, o, m in bad)]))

def _build_ref_spec(ref, tr: TraceResult, args: tuple, assume: dict[int, Any] | None = None) -> SpecGraph:
  if isinstance(ref, SpecGraph): return ref
  if isinstance(ref, Tensor) or (isinstance(ref, tuple) and all(isinstance(t, Tensor) for t in ref)): return lower_spec(ref)
  if callable(ref):
    buf_args = [a for a in args if isinstance(a, Buffer)]
    sym = [param(s, b.shape, b.dtype) for s, b in enumerate(buf_args)] if buf_args else [param(s, _logical_shape(x), x.dtype) for s, x in enumerate(tr.kernels[0].program.inputs)]
    if assume: sym = [assume[s](t) if s in assume else t for s, t in enumerate(sym)]
    out = ref(*sym)
    return out if isinstance(out, SpecGraph) else lower_spec(out)
  raise TypeError(f"unsupported reference type {type(ref).__name__}")

def grad_spec(fwd_fn, *, wrt: tuple[int, ...] | None = None, return_loss: bool = True):
  def ref(*sym: Tensor):
    loss = fwd_fn(*sym)
    grads = tuple(loss.gradient(*(sym[i] for i in (range(len(sym)) if wrt is None else wrt))))
    return (loss, *grads) if return_loss else (grads[0] if len(grads) == 1 else grads)
  return ref

def vjp_spec(fwd_fn, *, wrt: tuple[int, ...] | None = None, return_out: bool = False):
  def ref(dout: Tensor, *sym: Tensor):
    out = fwd_fn(*sym)
    grads = tuple(out.gradient(*(sym[i] for i in (range(len(sym)) if wrt is None else wrt)), gradient=dout))
    return (out, *grads) if return_out else (grads[0] if len(grads) == 1 else grads)
  return ref

def check(impl, ref, *args, grid=P150, to: str = "select", fidelity: int | None = None, approx: bool = False,
          tf32: bool = False, narrow: bool = False, assume: dict[int, Any] | None = None, **kwargs) -> CheckResult:
  tr = trace(impl, *args, grid=grid, to=to, assume=assume, **kwargs)
  if tr.opaque: raise ValueError(f"{UNKNOWN}: opaque op(s) prevented verification: {tr.opaque}")
  from tinybh.verify.lift import _kernels
  ref_spec = _build_ref_spec(ref, tr, () if isinstance(impl, _kernels()) else (*args, *kwargs.values()), assume=assume)
  verdict, detail = _compare_specs(ref_spec, tr.math)
  _check_precision(tr.precision, fidelity=fidelity, approx=approx, tf32=tf32, narrow=narrow)
  return CheckResult(verdict, tr, ref_spec, tr.precision, detail)

def compare(impl_a, impl_b, *args, grid=P150, to: str = "select", assume: dict[int, Any] | None = None, **kwargs) -> CompareResult:
  ta, tb = (trace(impl, *args, grid=grid, to=to, assume=assume, **kwargs) for impl in (impl_a, impl_b))
  if ta.opaque or tb.opaque: raise ValueError(f"{UNKNOWN}: opaque op(s) prevented comparison: a={ta.opaque}, b={tb.opaque}")
  verdict, detail = _compare_specs(ta.math, tb.math)
  def sig(o: OpPrecision): return (o.unit, o.kind, round(o.bits_off, 4), o.intermediate, tuple(q.code for q in o.quirks))
  sites_a, sites_b = _precision_sites(ta.precision), _precision_sites(tb.precision)
  sa, sb = {sig(o) for o in sites_a}, {sig(o) for o in sites_b}
  delta = {"kernels": (len(ta.kernels), len(tb.kernels)), "ops": (sum(len(k.program.ops) for k in ta.kernels), sum(len(k.program.ops) for k in tb.kernels))}
  return CompareResult(verdict, ta, tb, (tuple(o for o in sites_a if sig(o) not in sb), tuple(o for o in sites_b if sig(o) not in sa)), delta, detail)
