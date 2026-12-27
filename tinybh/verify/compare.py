"""Unified pure-symbolic functional verification API: `check()` and `compare()`.

Proves mathematical equivalence purely symbolically via UOp normalization + algebraic e-graph
saturation (`EQUAL`, `DIFFERENT` on shape mismatch, `UNKNOWN` when equivalence cannot be proven),
with zero numerical probing or random sampling. Precision enforcement delegates directly to
`tinybh.precision` (`GraphReport` / `KernelReport` / `OpPrecision`).
"""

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

EQUAL = "EQUAL"
DIFFERENT = "DIFFERENT"
UNKNOWN = "UNKNOWN"

_FPU_FID_RE = re.compile(r"^(?:mma|elwmul)\s+(\w+)x(\w+)\s+HiFi(\d+)$")
_DT_BY_NAME = {dt.name: dt for dt in (bh_dtypes.f32, bh_dtypes.tf32, bh_dtypes.f16, bh_dtypes.bf16,
                                      bh_dtypes.bfp8, bh_dtypes.bfp4, bh_dtypes.fp8e4m3, bh_dtypes.fp8e5m2)}


@dataclass(frozen=True)
class CheckResult:
  """Result of `check(impl, ref, ...)`."""

  verdict: str  # EQUAL
  trace: TraceResult
  ref: SpecGraph
  precision: GraphReport
  detail: str = ""

  def summary(self) -> str:
    head = f"CheckResult({self.verdict}): outputs={self.trace.math.shapes}"
    if self.detail:
      head += f" ({self.detail})"
    return "\n".join([head, self.precision.summary()])


@dataclass(frozen=True)
class CompareResult:
  """Result of `compare(impl_a, impl_b, ...)`."""

  verdict: str  # EQUAL
  a: TraceResult
  b: TraceResult
  precision_diff: tuple[tuple[OpPrecision, ...], tuple[OpPrecision, ...]]  # (only_in_a, only_in_b)
  static_delta: dict[str, Any]
  detail: str = ""

  def summary(self) -> str:
    lines = [f"CompareResult({self.verdict}): outputs={self.a.math.shapes}"]
    if self.detail:
      lines.append(f"  detail: {self.detail}")
    lines.append(f"  static_delta: {self.static_delta}")
    only_a, only_b = self.precision_diff
    for o in only_a:
      lines.append(f"  - only in A [{o.unit}] {o.kind} ({o.bits_off:.2f}b off): {', '.join(q.code for q in o.quirks)}")
    for o in only_b:
      lines.append(f"  + only in B [{o.unit}] {o.kind} ({o.bits_off:.2f}b off): {', '.join(q.code for q in o.quirks)}")
    return "\n".join(lines)


# ---- Pure-symbolic SpecGraph equivalence ----

def _compare_specs(want_spec: SpecGraph, got_spec: SpecGraph) -> tuple[str, str]:
  if want_spec.shapes != got_spec.shapes:
    raise ValueError(f"{DIFFERENT}: expected output shapes {want_spec.shapes}, got {got_spec.shapes}")
  used_egraph = False
  rules = pm_strip_float_casts + _pm_canonicalize_reduces
  for i in range(len(want_spec.outputs)):
    wi = want_spec.inline_output(i)
    gi = got_spec.inline_output(i)
    w = canonicalize_ranges(graph_rewrite(wi, rules))
    g = canonicalize_ranges(graph_rewrite(gi, rules))
    if w is g:
      continue
    if prove_equal(w, g):
      used_egraph = True
      continue
    raise ValueError(f"{UNKNOWN} at output {i} {want_spec.shapes[i]}: could not prove symbolic equivalence")
  return EQUAL, ("symbolic e-graph proof" if used_egraph else "exact symbolic match")


# ---- Precision enforcement delegated to tinybh.precision ----

def _fpu_fidelity_gap(o: OpPrecision) -> tuple[int, int] | None:
  """Return (got_fidelity, default_best_fidelity) if an FPU multiply runs below Blackhole's default fidelity."""
  if o.unit != "fpu" or not any(q.code.endswith("_partial_omit") for q in o.quirks):
    return None
  m = _FPU_FID_RE.match(o.kind)
  if m is None:
    return (1, 4)
  a_dt, b_dt, got_fid = _DT_BY_NAME.get(m.group(1)), _DT_BY_NAME.get(m.group(2)), int(m.group(3))
  if a_dt is None or b_dt is None:
    return (got_fid, 4)
  best, _ = cfg.fidelity_plan(fmt(a_dt), fmt(b_dt), exact=False)
  return (got_fid, best) if got_fid < best else None


def _precision_sites(report: GraphReport) -> tuple[OpPrecision, ...]:
  out: list[OpPrecision] = []
  for kr in report.kernels:
    for o in kr.ops:
      codes = {q.code for q in o.quirks}
      if "unpack_f32_to_tf32_trunc" in codes:
        out.append(o)
      elif o.unit == "fpu":
        if _fpu_fidelity_gap(o) is not None:
          out.append(o)
      elif o.unit == "sfpu" and o.bits_off > 0:
        out.append(o)
      elif o.unit in ("pack", "l1_acc") and (o.intermediate or o.unit == "l1_acc") and o.bits_off > 0:
        out.append(o)
  return tuple(out)


def _check_precision(
  report: GraphReport,
  *,
  fidelity: int | None = None,
  approx: bool = False,
  tf32: bool = False,
  narrow: bool = False,
) -> None:
  bad: list[tuple[str, OpPrecision, str]] = []
  for kr in report.kernels:
    for o in kr.ops:
      codes = {q.code for q in o.quirks}
      if "unpack_f32_to_tf32_trunc" in codes:
        if not tf32:
          bad.append(("tf32_trunc", o, next(q.detail for q in o.quirks if q.code == "unpack_f32_to_tf32_trunc")))
        continue
      if (gap := _fpu_fidelity_gap(o)) is not None:
        got_fid, _ = gap
        if fidelity is None or got_fid < fidelity:
          bad.append(("fidelity", o, next(q.detail for q in o.quirks if q.code.endswith("_partial_omit"))))
        continue
      if o.unit == "sfpu" and o.bits_off > 0:
        if not approx:
          detail = "; ".join(q.detail for q in o.quirks) or o.kind
          bad.append(("approx", o, detail))
        continue
      if o.unit in ("pack", "l1_acc") and (o.intermediate or o.unit == "l1_acc") and o.bits_off > 0:
        if not narrow:
          detail = "; ".join(q.detail for q in o.quirks) or o.kind
          bad.append(("narrow_pack", o, detail))
  if bad:
    lines = ["PRECISION: unbudgeted deviation(s) from best-case Blackhole precision:"]
    for tag, o, msg in bad:
      lines.append(f"  [{tag}] {o.origin}: {o.kind} ({o.bits_off:.2f}b off) — {msg}")
    raise ValueError("\n".join(lines))


def _build_ref_spec(ref, tr: TraceResult, args: tuple, assume: dict[int, Any] | None = None) -> SpecGraph:
  if isinstance(ref, SpecGraph):
    return ref
  if isinstance(ref, Tensor) or (isinstance(ref, tuple) and all(isinstance(t, Tensor) for t in ref)):
    return lower_spec(ref)
  if callable(ref):
    buf_args = [a for a in args if isinstance(a, Buffer)]
    if buf_args:
      sym_args = [param(slot, b.shape, b.dtype) for slot, b in enumerate(buf_args)]
    else:
      sym_args = [param(slot, _logical_shape(x), x.dtype) for slot, x in enumerate(tr.kernels[0].program.inputs)]
    if assume:
      sym_args = [assume[s](t) if s in assume else t for s, t in enumerate(sym_args)]
    out = ref(*sym_args)
    return out if isinstance(out, SpecGraph) else lower_spec(out)
  raise TypeError(f"unsupported reference type {type(ref).__name__}")


def grad_spec(fwd_fn, *, wrt: tuple[int, ...] | None = None, return_loss: bool = True):
  """Turn a forward-only `Tensor` function `(*inputs) -> scalar_loss` into a reference using `loss.gradient()`."""
  def ref(*sym_args: Tensor):
    targets = tuple(sym_args[i] for i in (range(len(sym_args)) if wrt is None else wrt))
    loss = fwd_fn(*sym_args)
    grads = tuple(loss.gradient(*targets))
    return (loss, *grads) if return_loss else (grads[0] if len(grads) == 1 else grads)
  return ref


def vjp_spec(fwd_fn, *, wrt: tuple[int, ...] | None = None, return_out: bool = False):
  """Turn a forward-only `Tensor` function `(*inputs) -> out` into a VJP reference `(dout, *inputs) -> grads` via `.gradient()`."""
  def ref(dout: Tensor, *sym_args: Tensor):
    targets = tuple(sym_args[i] for i in (range(len(sym_args)) if wrt is None else wrt))
    out = fwd_fn(*sym_args)
    grads = tuple(out.gradient(*targets, gradient=dout))
    if return_out:
      return (out, *grads)
    return grads[0] if len(grads) == 1 else grads
  return ref


def check(
  impl,
  ref,
  *args,
  grid=P150,
  to: str = "select",
  fidelity: int | None = None,
  approx: bool = False,
  tf32: bool = False,
  narrow: bool = False,
  assume: dict[int, Any] | None = None,
  **kwargs,
) -> CheckResult:
  """Verify a standalone @kernel or multi-kernel function against a tinybh.Tensor reference offline.

  Proves mathematical equivalence purely symbolically (no numerical probing) AND enforces
  Best-Case Blackhole Precision via `tinybh.precision` (unless explicitly budgeted via
  `fidelity=`, `approx=`, `tf32=`, `narrow=`).

  Use `assume={slot: lambda t: ...}` to declare a sound host-side input invariant (e.g. a
  pre-broadcast buffer axis) applied to both implementation and reference.
  """
  tr = trace(impl, *args, grid=grid, to=to, assume=assume, **kwargs)
  if tr.opaque:
    raise ValueError(f"{UNKNOWN}: opaque op(s) prevented verification: {tr.opaque}")
  from tinybh.verify.lift import _kernels
  ref_spec = _build_ref_spec(ref, tr, () if isinstance(impl, _kernels()) else (*args, *kwargs.values()), assume=assume)
  verdict, detail = _compare_specs(ref_spec, tr.math)
  _check_precision(tr.precision, fidelity=fidelity, approx=approx, tf32=tf32, narrow=narrow)
  return CheckResult(verdict, tr, ref_spec, tr.precision, detail)


def compare(
  impl_a,
  impl_b,
  *args,
  grid=P150,
  to: str = "select",
  assume: dict[int, Any] | None = None,
  **kwargs,
) -> CompareResult:
  """Compare two kernel or multi-kernel implementations offline (pure-symbolic math + precision & static delta)."""
  ta = trace(impl_a, *args, grid=grid, to=to, assume=assume, **kwargs)
  tb = trace(impl_b, *args, grid=grid, to=to, assume=assume, **kwargs)
  if ta.opaque or tb.opaque:
    raise ValueError(f"{UNKNOWN}: opaque op(s) prevented comparison: a={ta.opaque}, b={tb.opaque}")
  verdict, detail = _compare_specs(ta.math, tb.math)

  def sig(o: OpPrecision):
    return (o.unit, o.kind, round(o.bits_off, 4), o.intermediate, tuple(q.code for q in o.quirks))

  sites_a, sites_b = _precision_sites(ta.precision), _precision_sites(tb.precision)
  sa, sb = {sig(o) for o in sites_a}, {sig(o) for o in sites_b}
  only_a = tuple(o for o in sites_a if sig(o) not in sb)
  only_b = tuple(o for o in sites_b if sig(o) not in sa)

  delta = {
    "kernels": (len(ta.kernels), len(tb.kernels)),
    "ops": (sum(len(k.program.ops) for k in ta.kernels), sum(len(k.program.ops) for k in tb.kernels)),
  }
  return CompareResult(verdict, ta, tb, (only_a, only_b), delta, detail)
