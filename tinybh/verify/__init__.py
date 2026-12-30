"""Pure-symbolic functional verification, Lean 4 IR safety & equivalence verification, and offline precision auditing."""
from tinybh.verify import precision as precision
from tinybh.verify.compare import check, obligation
from tinybh.verify.lean_equiv import (
  check_2card_equiv_lean, check_equiv_lean, check_layers_equiv_lean, check_queue_equiv_lean, lean_available,
)
from tinybh.verify.precision import GraphReport, KernelReport
from tinybh.verify.safety import check_safe
from tinybh.verify.tg import Tensor, function, nn

__all__ = [
  "GraphReport", "KernelReport", "Tensor",
  "check", "obligation", "check_2card_equiv_lean", "check_equiv_lean", "check_layers_equiv_lean", "check_queue_equiv_lean",
  "check_safe", "function", "lean_available", "nn", "precision",
]

def __dir__(): return __all__
