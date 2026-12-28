"""Pure-symbolic functional verification against tinygrad Tensor specs (`check`, `Tensor`, `nn`, `function`)."""
from tinybh.verify.compare import check
from tinybh.verify.tg import Tensor, function, nn

__all__ = ["Tensor", "check", "function", "nn"]

def __dir__(): return __all__
