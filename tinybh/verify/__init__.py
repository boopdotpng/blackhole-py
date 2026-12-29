"""Pure-symbolic functional verification, Lean 4 IR safety verification, and offline precision auditing."""
from tinybh.verify import precision as precision
from tinybh.verify.compare import check
from tinybh.verify.precision import GraphReport, KernelReport
from tinybh.verify.safety import check_safe
from tinybh.verify.tg import Tensor, function, nn

__all__ = ["GraphReport", "KernelReport", "Tensor", "check", "check_safe", "function", "nn", "precision"]

def __dir__(): return __all__
