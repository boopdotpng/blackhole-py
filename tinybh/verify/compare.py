"""Unified functional verification API: `check()` and `compare()`.

3-valued equivalence (`EQUAL`, `DIFFERENT`, `UNKNOWN`, plus explicit `PROBED_OK` under `probe=True`)
and Best-Case Blackhole Precision enforcement (SPEC.md §6.2–6.4).
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Any

from tinygrad import Ops, PatternMatcher, Tensor, UOp, UPat, dtypes as tg_dtypes, graph_rewrite

from tinybh.runtime.buffer import Buffer
from tinybh.runtime.grid import P150
from tinybh.verify.lift import PrecisionNote, TraceResult, _logical_shape, trace
from tinybh.verify.tg import SpecGraph, _structural_key, lower_spec, param

EQUAL = "EQUAL"
DIFFERENT = "DIFFERENT"
UNKNOWN = "UNKNOWN"
PROBED_OK = "PROBED_OK"


@dataclass(frozen=True)
class CheckResult:
  """Result of `check(impl, ref, ...)`."""

  verdict: str  # EQUAL | PROBED_OK
  trace: TraceResult
  ref: SpecGraph
  precision: tuple[PrecisionNote, ...]
  detail: str = ""

  def summary(self) -> str:
    head = f"CheckResult({self.verdict}): outputs={self.trace.math.shapes}"
    if self.detail:
      head += f" ({self.detail})"
    notes = [f"  [{n.severity}] {n.kind} ({n.origin}): {n.message}" for n in self.precision]
    return "\n".join([head, *notes])


@dataclass(frozen=True)
class CompareResult:
  """Result of `compare(impl_a, impl_b, ...)`."""

  verdict: str  # EQUAL | PROBED_OK
  a: TraceResult
  b: TraceResult
  precision_diff: tuple[tuple[PrecisionNote, ...], tuple[PrecisionNote, ...]]  # (only_in_a, only_in_b)
  static_delta: dict[str, Any]
  detail: str = ""

  def summary(self) -> str:
    lines = [f"CompareResult({self.verdict}): outputs={self.a.math.shapes}"]
    if self.detail:
      lines.append(f"  detail: {self.detail}")
    lines.append(f"  static_delta: {self.static_delta}")
    only_a, only_b = self.precision_diff
    for n in only_a:
      lines.append(f"  - only in A [{n.severity}] {n.kind}: {n.message}")
    for n in only_b:
      lines.append(f"  + only in B [{n.severity}] {n.kind}: {n.message}")
    return "\n".join(lines)


# ---- Localized float64 UOp micro-prober (only used when probe=True) ----

def _collect_params(uops: tuple[UOp, ...]) -> tuple[dict[int, int], dict[str, tuple[int, int]]]:
  """Map buffer param slot -> flat element count, and scalar variable name -> (vmin, vmax)."""
  params: dict[int, int] = {}
  scalars: dict[str, tuple[int, int]] = {}
  for root in uops:
    for u in root.toposort():
      if u.op is Ops.PARAM:
        if u.arg.slot >= 0:
          sz = int(u.src[0].arg) if u.src and u.src[0].op is Ops.CONST else 1
          params[u.arg.slot] = max(params.get(u.arg.slot, 0), sz)
        elif u.arg.name is not None and u.arg.vmin_vmax is not None:
          scalars[u.arg.name] = u.arg.vmin_vmax
  return params, scalars


def _eval_uop_f64(
  u: UOp,
  arrays: dict[int, Any],
  env: dict[UOp, int | float | bool],
  _free: dict[UOp, tuple[UOp, ...]] | None = None,
  _memo: dict | None = None,
  scalars: dict[str, int] | None = None,
):
  if _free is None:
    _free = {}
    for n in u.toposort():
      if n.op is Ops.RANGE:
        _free[n] = (n,)
      elif n.op is Ops.REDUCE:
        bound = set(n.src[1:])
        _free[n] = tuple(r for r in _free[n.src[0]] if r not in bound)
      else:
        seen: dict[UOp, None] = {}
        for s in n.src:
          for r in _free[s]:
            seen[r] = None
        _free[n] = tuple(seen)
  memo = {} if _memo is None else _memo

  def go(node: UOp, e: dict) -> Any:
    rngs = _free[node]
    key = (node, tuple(e[r] for r in rngs)) if rngs else node
    if (hit := memo.get(key)) is not None:
      return hit
    op = node.op
    if op is Ops.CONST:
      v = node.arg
      res = float(v) if isinstance(v, float) or tg_dtypes.is_float(node.dtype) else (bool(v) if isinstance(v, bool) else int(v))
    elif op is Ops.RANGE:
      res = e[node]
    elif op is Ops.PARAM:
      res = arrays[node.arg.slot] if node.arg.slot >= 0 else scalars[node.arg.name]
    elif op is Ops.INDEX:
      arr = go(node.src[0], e)
      idx = int(go(node.src[1], e))
      res = float(arr[idx])
    elif op is Ops.CAST:
      v = go(node.src[0], e)
      if tg_dtypes.is_float(node.dtype):
        res = float(v)
      elif node.dtype == tg_dtypes.bool:
        res = bool(v)
      else:
        res = int(v)
    elif op is Ops.ADD:
      res = go(node.src[0], e) + go(node.src[1], e)
    elif op is Ops.SUB:
      res = go(node.src[0], e) - go(node.src[1], e)
    elif op is Ops.MUL:
      res = go(node.src[0], e) * go(node.src[1], e)
    elif op is Ops.DIV:
      res = int(go(node.src[0], e)) // int(go(node.src[1], e))
    elif op is Ops.TRUNCDIV:
      a, b = int(go(node.src[0], e)), int(go(node.src[1], e))
      res = int(math.trunc(a / b))
    elif op is Ops.MOD:
      res = int(go(node.src[0], e)) % int(go(node.src[1], e))
    elif op is Ops.TRUNCMOD:
      a, b = int(go(node.src[0], e)), int(go(node.src[1], e))
      res = a - int(math.trunc(a / b)) * b
    elif op is Ops.SHL:
      res = int(go(node.src[0], e)) << int(go(node.src[1], e))
    elif op is Ops.SHR:
      res = int(go(node.src[0], e)) >> int(go(node.src[1], e))
    elif op is Ops.MULACC:
      res = go(node.src[0], e) * go(node.src[1], e) + go(node.src[2], e)
    elif op is Ops.FDIV:
      res = float(go(node.src[0], e)) / float(go(node.src[1], e))
    elif op is Ops.RECIP:
      res = 1.0 / float(go(node.src[0], e))
    elif op is Ops.NEG:
      res = -go(node.src[0], e)
    elif op is Ops.EXP2:
      x = float(go(node.src[0], e))
      res = 0.0 if x < -1022.0 else (float("inf") if x > 1023.0 else 2.0**x)
    elif op is Ops.LOG2:
      res = math.log2(float(go(node.src[0], e)))
    elif op is Ops.SQRT:
      res = math.sqrt(float(go(node.src[0], e)))
    elif op is Ops.MAX:
      res = max(go(node.src[0], e), go(node.src[1], e))
    elif op is Ops.CMPLT:
      res = go(node.src[0], e) < go(node.src[1], e)
    elif op is Ops.CMPEQ:
      res = go(node.src[0], e) == go(node.src[1], e)
    elif op is Ops.CMPNE:
      res = go(node.src[0], e) != go(node.src[1], e)
    elif op is Ops.AND:
      a, b = go(node.src[0], e), go(node.src[1], e)
      res = (a and b) if isinstance(a, bool) else (int(a) & int(b))
    elif op is Ops.OR:
      a, b = go(node.src[0], e), go(node.src[1], e)
      res = (a or b) if isinstance(a, bool) else (int(a) | int(b))
    elif op is Ops.XOR:
      a, b = go(node.src[0], e), go(node.src[1], e)
      res = (a ^ b) if isinstance(a, bool) else (int(a) ^ int(b))
    elif op is Ops.WHERE:
      res = go(node.src[1], e) if go(node.src[0], e) else go(node.src[2], e)
    elif op is Ops.TRUNC:
      res = math.trunc(float(go(node.src[0], e)))
    elif op is Ops.REDUCE:
      rop = node.arg[0]
      rrngs = node.src[1:]
      bounds = [int(r.src[0].arg) for r in rrngs]
      acc = float("-inf") if rop is Ops.MAX else 0.0
      import itertools
      for vals in itertools.product(*(range(b) for b in bounds)):
        sub_e = {**e, **dict(zip(rrngs, vals))}
        v = float(go(node.src[0], sub_e))
        acc = max(acc, v) if rop is Ops.MAX else (acc + v)
      res = acc
    else:
      raise NotImplementedError(f"micro-prober cannot evaluate UOp {op}")
    memo[key] = res
    return res

  return go(u, env)


def _probe_pair(
  want: UOp,
  got: UOp,
  shape: tuple[int, ...],
  *,
  tol: float,
  samples: int,
  trials: int = 2,
  data: dict[int, Any] | tuple | list | None = None,
) -> tuple[bool, str]:
  """Compare two indexed f(LOOP...)->val UOps in float64 on deterministic randomized (or user-supplied) inputs."""
  import random
  rng = random.Random(0)
  p_sizes, s_bounds = _collect_params((want, got))
  want_loops = {x.arg[1]: x for x in want.toposort() if x.op is Ops.RANGE and x.arg[0].name == "LOOP"}
  got_loops = {x.arg[1]: x for x in got.toposort() if x.op is Ops.RANGE and x.arg[0].name == "LOOP"}

  coords = []
  total = math.prod(shape) if shape else 1
  if total <= samples:
    import itertools
    coords = list(itertools.product(*(range(d) for d in shape))) if shape else [()]
  else:
    seen = set()
    coords.append(tuple(0 for _ in shape))
    coords.append(tuple(d - 1 for d in shape))
    seen.update(coords)
    while len(coords) < samples:
      c = tuple(rng.randrange(d) for d in shape)
      if c not in seen:
        seen.add(c)
        coords.append(c)

  if data is not None:
    arr_map = data if isinstance(data, dict) else {i: v for i, v in enumerate(data)}
    flat_data = {slot: (arr.ravel().tolist() if hasattr(arr, "ravel") else list(arr)) for slot, arr in arr_map.items() if isinstance(slot, int)}
    scalar_data = {k: int(v) for k, v in arr_map.items() if isinstance(k, str)}
    run_trials = 1
  else:
    flat_data = None
    scalar_data = None
    run_trials = trials

  def _build_free(root: UOp) -> dict[UOp, tuple[UOp, ...]]:
    free: dict[UOp, tuple[UOp, ...]] = {}
    for n in root.toposort():
      if n.op is Ops.RANGE:
        free[n] = (n,)
      elif n.op is Ops.REDUCE:
        bound = set(n.src[1:])
        free[n] = tuple(r for r in free[n.src[0]] if r not in bound)
      else:
        seen: dict[UOp, None] = {}
        for s in n.src:
          for r in free[s]:
            seen[r] = None
        free[n] = tuple(seen)
    return free

  w_free, g_free = _build_free(want), _build_free(got)
  max_err = 0.0
  for trial in range(run_trials):
    arrays = flat_data if flat_data is not None else {slot: [rng.uniform(-1.5, 1.5) for _ in range(sz)] for slot, sz in p_sizes.items()}
    sc_vals = scalar_data if scalar_data is not None else {name: rng.randint(lo, hi) for name, (lo, hi) in s_bounds.items()}
    w_memo, g_memo = {}, {}
    for coord in coords:
      w_env = {want_loops[i]: coord[i] for i in range(len(coord)) if i in want_loops}
      g_env = {got_loops[i]: coord[i] for i in range(len(coord)) if i in got_loops}
      wv = float(_eval_uop_f64(want, arrays, w_env, w_free, w_memo, scalars=sc_vals))
      gv = float(_eval_uop_f64(got, arrays, g_env, g_free, g_memo, scalars=sc_vals))
      if math.isnan(wv) != math.isnan(gv) or math.isinf(wv) != math.isinf(gv):
        return False, f"COUNTEREXAMPLE at coord={coord} trial={trial}: want={wv!r}, got={gv!r}"
      if not math.isnan(wv) and not math.isinf(wv):
        err = abs(wv - gv)
        scale = max(1.0, abs(wv), abs(gv))
        max_err = max(max_err, err / scale)
        if err > tol * scale:
          return False, f"COUNTEREXAMPLE at coord={coord} trial={trial}: want={wv:.8g}, got={gv:.8g} (rel_err={err/scale:.2e} > tol={tol:.1e})"
  return True, f"max_rel_err={max_err:.2e} across {run_trials}x{len(coords)} probes"


# ---- SpecGraph equivalence & precision checking ----

def _f32_const(c: UOp) -> UOp | None:
  if tg_dtypes.is_float(c.dtype) and isinstance(c.arg, float) and math.isfinite(c.arg):
    try:
      r = struct.unpack("<f", struct.pack("<f", c.arg))[0]
    except OverflowError:
      return None
    if r != c.arg:
      return UOp.const(r, c.dtype)
  return None


_pm_f32_consts = PatternMatcher([(UPat(Ops.CONST, name="c"), _f32_const)])


def _compare_specs(
  want_spec: SpecGraph,
  got_spec: SpecGraph,
  *,
  probe: bool = False,
  tol: float = 1e-4,
  samples: int = 8,
  data=None,
) -> tuple[str, str]:
  if want_spec.shapes != got_spec.shapes:
    raise ValueError(f"{DIFFERENT}: expected output shapes {want_spec.shapes}, got {got_spec.shapes}")
  probed_notes = []
  for i in range(len(want_spec.outputs)):
    w = graph_rewrite(want_spec.inline_output(i, strip_casts=True), _pm_f32_consts)
    g = graph_rewrite(got_spec.inline_output(i, strip_casts=True), _pm_f32_consts)
    if _structural_key(w) is _structural_key(g):
      continue
    if not probe:
      raise ValueError(
        f"{UNKNOWN} at output {i} {want_spec.shapes[i]}: indexed expressions do not match "
        "(pass probe=True for localized float64 micro-probing)"
      )
    ok, msg = _probe_pair(w, g, want_spec.shapes[i], tol=tol, samples=samples, data=data)
    if not ok:
      raise ValueError(f"{DIFFERENT} at output {i} {want_spec.shapes[i]}: {msg}")
    probed_notes.append(f"out[{i}]: {msg}")
  if probed_notes:
    return PROBED_OK, "; ".join(probed_notes)
  return EQUAL, "exact symbolic match"


def _check_precision(
  notes: tuple[PrecisionNote, ...],
  *,
  fidelity: int | None = None,
  approx: bool = False,
  tf32: bool = False,
  narrow: bool = False,
) -> None:
  bad: list[PrecisionNote] = []
  for n in notes:
    if n.severity != "warn":
      continue
    if n.kind == "tf32_trunc" and tf32:
      continue
    if n.kind == "approx" and approx:
      continue
    if n.kind == "narrow_pack" and narrow:
      continue
    if n.kind == "fidelity" and fidelity is not None and n.fidelity is not None and n.fidelity >= fidelity:
      continue
    bad.append(n)
  if bad:
    lines = ["PRECISION: unbudgeted deviation(s) from best-case Blackhole precision:"]
    for n in bad:
      lines.append(f"  [{n.kind}] {n.origin}: {n.message}")
    raise ValueError("\n".join(lines))


def _build_ref_spec(ref, tr: TraceResult, args: tuple) -> SpecGraph:
  if isinstance(ref, SpecGraph):
    return ref
  if isinstance(ref, Tensor) or (isinstance(ref, tuple) and all(isinstance(t, Tensor) for t in ref)):
    return lower_spec(ref, strip_casts=True)
  if callable(ref):
    buf_args = [a for a in args if isinstance(a, Buffer)]
    if buf_args:
      sym_args = [param(slot, b.logical_shape, b.dtype) for slot, b in enumerate(buf_args)]
    else:
      sym_args = [param(slot, _logical_shape(x), x.dtype) for slot, x in enumerate(tr.kernels[0].program.inputs)]
    out = ref(*sym_args)
    return out if isinstance(out, SpecGraph) else lower_spec(out, strip_casts=True)
  raise TypeError(f"unsupported reference type {type(ref).__name__}")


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
  probe: bool = False,
  tol: float = 1e-4,
  samples: int = 8,
  data=None,
  **kwargs,
) -> CheckResult:
  """Verify a standalone @kernel or multi-kernel function against a tinybh.Tensor reference offline.

  Enforces exact math equivalence (or localized f64 micro-probing when `probe=True`) AND
  Best-Case Blackhole Precision (unless explicitly budgeted via `fidelity=`, `approx=`, `tf32=`, `narrow=`).
  """
  tr = trace(impl, *args, grid=grid, to=to, **kwargs)
  if tr.opaque:
    raise ValueError(f"{UNKNOWN}: opaque op(s) prevented verification: {tr.opaque}")
  ref_spec = _build_ref_spec(ref, tr, args)
  verdict, detail = _compare_specs(ref_spec, tr.math, probe=probe, tol=tol, samples=samples, data=data)
  _check_precision(tr.precision, fidelity=fidelity, approx=approx, tf32=tf32, narrow=narrow)
  return CheckResult(verdict, tr, ref_spec, tr.precision, detail)


def compare(
  impl_a,
  impl_b,
  *args,
  grid=P150,
  to: str = "select",
  probe: bool = False,
  tol: float = 1e-4,
  samples: int = 8,
  **kwargs,
) -> CompareResult:
  """Compare two kernel or multi-kernel implementations offline (math equivalence + precision & static delta)."""
  ta = trace(impl_a, *args, grid=grid, to=to, **kwargs)
  tb = trace(impl_b, *args, grid=grid, to=to, **kwargs)
  if ta.opaque or tb.opaque:
    raise ValueError(f"{UNKNOWN}: opaque op(s) prevented comparison: a={ta.opaque}, b={tb.opaque}")
  verdict, detail = _compare_specs(ta.math, tb.math, probe=probe, tol=tol, samples=samples)

  sig = lambda n: (n.kind, n.severity, n.fidelity, n.best_fidelity, n.approx)
  sa = {sig(n) for n in ta.precision}
  sb = {sig(n) for n in tb.precision}
  only_a = tuple(n for n in ta.precision if sig(n) not in sb)
  only_b = tuple(n for n in tb.precision if sig(n) not in sa)

  delta = {
    "kernels": (len(ta.kernels), len(tb.kernels)),
    "ops": (sum(len(k.program.ops) for k in ta.kernels), sum(len(k.program.ops) for k in tb.kernels)),
  }
  return CompareResult(verdict, ta, tb, (only_a, only_b), delta, detail)
