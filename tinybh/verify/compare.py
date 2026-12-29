"""Unified Lean 4 functional, safety, and precision verification API: `check()`."""
from __future__ import annotations

from typing import Any

from tinybh.runtime.grid import P150


def _extract_target_and_programs(impl, args: tuple, grid, kwargs: dict[str, Any]):
  from tinybh.compiler.dsl import BuiltKernel, Kernel
  from tinybh.compiler.ir import KernelProgram
  from tinybh.runtime.graph import CompiledQueue, Queue, jit

  if isinstance(impl, KernelProgram):
    return impl, [impl]
  if isinstance(impl, (Queue, CompiledQueue)):
    progs = [op.payload[0] if isinstance(op.payload[0], KernelProgram) else impl._kernels.get(op.payload[0].pid)
             for op in impl.ops if op.kind == "exec"]
    return impl, progs
  if isinstance(impl, jit) and not args and not kwargs and impl.queue is not None:
    progs = [op.payload[0] if isinstance(op.payload[0], KernelProgram) else impl.queue._kernels.get(op.payload[0].pid)
             for op in impl.queue.ops if op.kind == "exec"]
    return impl.queue, progs
  if isinstance(impl, (Kernel, BuiltKernel)):
    prog = impl.lower(*args, grid=grid, to="streams", **kwargs)
    return prog, [prog]
  if callable(impl):
    q = Queue.capture(impl, *args, grid=grid, stage="streams", **kwargs)
    progs = [op.payload[0] if isinstance(op.payload[0], KernelProgram) else q._kernels.get(op.payload[0].pid)
             for op in q.ops if op.kind == "exec"]
    return q, progs
  raise TypeError(f"unsupported verification target {type(impl).__name__}")


def _check_programs(progs, *, allow_hazards: bool, max_bits_off: float | None) -> None:
  from tinybh.verify.precision import FATAL_HAZARDS, _analyze_kernel
  from tinybh.verify.safety import check_safe

  for pr in progs:
    if pr is None: continue
    check_safe(pr)
    if allow_hazards and max_bits_off is None: continue
    rep = _analyze_kernel(pr)
    if not allow_hazards and (bad := [q for q in rep.hazards if q.code in FATAL_HAZARDS]):
      raise ValueError(f"HAZARD in {rep.name}: {', '.join(f'{q.code} ({q.detail})' for q in bad)}")
    if max_bits_off is not None and rep.bits_off > max_bits_off:
      raise ValueError(f"PRECISION in {rep.name}: bits_off={rep.bits_off:.2f} exceeds max_bits_off={max_bits_off:.2f}")


def check(impl: Any, ref: Any, *args: Any, grid: Any = P150, allow_hazards: bool = False,
          max_bits_off: float | None = None, timeout: float = 30.0, **kwargs: Any) -> bool:
  """Prove functional math equivalence between `impl` and a tinygrad `Tensor` spec `ref` in Lean 4.

  Also runs the Lean 4 Stage-4 safety & deadlock verifier (`check_safe`), rejects fatal hardware
  precision/UB hazards unless `allow_hazards=True`, and optionally enforces `max_bits_off`.

  Args:
    impl: Single `Kernel`, `BuiltKernel`, `KernelProgram`, multi-kernel `Queue`/`CompiledQueue`,
      `@bh.jit` callable, or plain Python function.
    ref: Reference tinygrad `Tensor`, tuple of `Tensor`s, or callable accepting symbolic `bh.verify.Tensor`s.
    *args: Offline `Buffer` descriptors (or live buffers) describing the inputs to `impl`.
    grid: Target `Grid` for offline lowering (defaults to `P150`).
    allow_hazards: If `True`, skip rejecting fatal precision/UB hardware hazards.
    max_bits_off: Optional maximum allowable avoidable precision loss (in bits).
    timeout: Maximum Lean 4 proof verification time in seconds.
    **kwargs: Optional launch scalar `Param`/`Variable` bounds forwarded to `impl`.

  Returns:
    `True` when Lean 4 verifies equivalence and safety with zero `sorryAx` (raises `ValueError` otherwise).

  ```python
  import tinybh as bh
  from tinybh import dtypes

  @bh.kernel
  def activate(g, x):
    out = g.dram(x)
    for i in g.shard(x.shape[0]):
      out[i] = x[i].read().silu()
    return out

  x = bh.Buffer((256, 16, 16), dtypes.bf16)
  bh.verify.check(activate, lambda x: x.silu(), x)
  ```
  """
  from tinybh.verify.lean_equiv import check_equiv_lean

  target, progs = _extract_target_and_programs(impl, args, grid, kwargs)
  _check_programs(progs, allow_hazards=allow_hazards, max_bits_off=max_bits_off)
  return check_equiv_lean(target, ref, grid=grid, timeout=timeout)
