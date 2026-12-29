"""Pure-symbolic functional verification API: `check()`."""
from __future__ import annotations
from typing import Any
from tinygrad import Tensor, graph_rewrite
from tinybh.runtime.buffer import Buffer
from tinybh.runtime.grid import P150
from tinybh.verify.egraph import prove_equal
from tinybh.verify.lift import _kernels, _logical_shape, _pm_canonicalize_reduces, pm_strip_float_casts, trace
from tinybh.verify.tg import SpecGraph, canonicalize_ranges, lower_spec, param

def _compare_specs(want_spec: SpecGraph, got_spec: SpecGraph) -> bool:
  if want_spec.shapes != got_spec.shapes: raise ValueError(f"DIFFERENT: expected output shapes {want_spec.shapes}, got {got_spec.shapes}")
  rules = pm_strip_float_casts + _pm_canonicalize_reduces
  for i in range(len(want_spec.outputs)):
    w, g = (canonicalize_ranges(graph_rewrite(s.inline_output(i), rules)) for s in (want_spec, got_spec))
    if w is g: continue
    if not prove_equal(w, g): raise ValueError(f"UNKNOWN at output {i} {want_spec.shapes[i]}: could not prove symbolic equivalence")
  return True

def _build_ref_spec(ref, tr, args: tuple, assume: dict[int, Any] | None = None) -> SpecGraph:
  if isinstance(ref, SpecGraph): return ref
  if isinstance(ref, Tensor) or (isinstance(ref, tuple) and all(isinstance(t, Tensor) for t in ref)): return lower_spec(ref)
  if not callable(ref): raise TypeError(f"unsupported reference type {type(ref).__name__}")
  sym = ([param(s, b.shape, b.dtype) for s, b in enumerate(args)] if args else
         [param(s, _logical_shape(x), x.dtype) for s, x in enumerate(tr.kernels[0].program.inputs)])
  if assume: sym = [assume[s](t) if s in assume else t for s, t in enumerate(sym)]
  return out if isinstance(out := ref(*sym), SpecGraph) else lower_spec(out)

def _queue_ext_refs(q) -> tuple:
  from tinybh.compiler.ir import KernelProgram
  from tinybh.verify.lift import _mem_key
  seen, refs = set(), []
  for b in getattr(q, "_inputs", ()):
    if isinstance(b, Buffer) and (k := _mem_key(b)) not in seen: seen.add(k); refs.append(b)
  for op in q.ops:
    if op.kind != "exec": continue
    p0 = op.payload[0]
    p = p0 if isinstance(p0, KernelProgram) else q._kernels.get(p0.pid)
    ins, outs = (op.payload[1], op.payload[2]) if isinstance(p0, KernelProgram) else (op.reads, op.writes)
    for x, ref in zip(ins, p.inputs):
      if (k := _mem_key(x)) not in seen: seen.add(k); refs.append(ref)
    for x in outs: seen.add(_mem_key(x))
  return tuple(refs)

def _check_precision(tr, *, allow_hazards: bool, max_bits_off: float | None) -> None:
  if allow_hazards and max_bits_off is None: return
  from tinybh.verify.precision import FATAL_HAZARDS, _analyze_kernel
  for lk in tr.kernels:
    rep = _analyze_kernel(lk.program)
    if not allow_hazards and (bad := [q for q in rep.hazards if q.code in FATAL_HAZARDS]):
      raise ValueError(f"HAZARD in {rep.name}: {', '.join(f'{q.code} ({q.detail})' for q in bad)}")
    if max_bits_off is not None and rep.bits_off > max_bits_off:
      raise ValueError(f"PRECISION in {rep.name}: bits_off={rep.bits_off:.2f} exceeds max_bits_off={max_bits_off:.2f}")

def _check_safety(tr) -> None:
  from tinybh.verify.safety import check_safe
  for lk in tr.kernels: check_safe(lk.program)

def check(impl, ref, *args, grid=P150, assume: dict[int, Any] | None = None,
          allow_hazards: bool = False, max_bits_off: float | None = None, **kwargs) -> bool:
  """Prove pure-symbolic math equivalence between `impl` (kernel, `Queue`, `@bh.jit`, or function) and `ref`.
  Also runs the Lean 4 Stage-4 safety verifier (`check_safe`), rejects fatal precision/UB hazards unless
  `allow_hazards=True`, and optionally enforces `max_bits_off`."""
  from tinybh.runtime.graph import CompiledQueue, Queue, jit
  tr = trace(impl, *args, grid=grid, assume=assume, **kwargs)
  if tr.opaque: raise ValueError(f"UNKNOWN: opaque op(s) prevented verification: {tr.opaque}")
  _check_safety(tr)
  _check_precision(tr, allow_hazards=allow_hazards, max_bits_off=max_bits_off)
  if isinstance(impl, (Queue, CompiledQueue)): ref_args = _queue_ext_refs(impl)
  elif isinstance(impl, jit) and not args and not kwargs and impl.queue is not None: ref_args = _queue_ext_refs(impl.queue)
  else: ref_args = () if isinstance(impl, _kernels()) else tuple(a for a in (*args, *kwargs.values()) if isinstance(a, Buffer))
  ref_spec = _build_ref_spec(ref, tr, ref_args, assume=assume)
  return _compare_specs(ref_spec, tr.math)
