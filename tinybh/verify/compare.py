"""Offline Lean 4 safety and functional verification."""
from tinybh.runtime.grid import P150
from tinybh.verify.lean_equiv import _obligation, _target
from tinybh.verify.proof import ProofTask
from tinybh.verify.safety import check_safe


def obligation(impl, ref, *args, grid=P150, **kwargs) -> ProofTask:
  """Check safety, freeze the spec and the Stage 4 program, and generate a Lean proof task."""
  target = _target(impl, args, grid, kwargs)
  check_safe(target)
  return _obligation(target, ref)


def check(impl, ref, *args, grid=P150, proof=None, timeout=60., **kwargs) -> bool:
  """Check safety and prove equivalence using a Lean file or the generated starter.

  The reference receives symbolic tensors and returns the observed tensor(s).
  Precision audits are separate. Use `obligation(...).emit(directory)` to edit a proof.
  """
  return obligation(impl, ref, *args, grid=grid, **kwargs).check(proof, timeout=timeout)
