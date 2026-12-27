"""Small stdlib utilities and environment-backed `ContextVar` flags (`TT_GRID`, `VIZ`, `CACHE_DIR`)."""
from __future__ import annotations
import contextlib, ctypes, functools, operator, os
from typing import Any, ClassVar, Generic, Iterable, TypeVar, overload

T = TypeVar("T")

def prod(x:Iterable[T]) -> T|int: return functools.reduce(operator.mul, x, 1)
def round_up(num:int, amt:int) -> int: return (num + amt - 1) // amt * amt
def to_mv(ptr:int, sz:int) -> memoryview: return memoryview((ctypes.c_uint8 * sz).from_address(ptr)).cast("B")

@overload
def getenv(key:str) -> int: ...
@overload
def getenv(key:str, default:T) -> T: ...
@functools.cache
def getenv(key:str, default:Any=0): return type(default)(os.getenv(key, default))

class Context(contextlib.ContextDecorator):
  def __init__(self, **kwargs): self.kwargs = kwargs
  def _recreate_cm(self): return Context(**self.kwargs)
  def __enter__(self):
    self.old_context: dict[str, Any] = {k: ContextVar._cache[k].value for k in self.kwargs}
    for k, v in self.kwargs.items(): ContextVar._cache[k].value = v
  def __exit__(self, *args):
    for k, v in self.old_context.items(): ContextVar._cache[k].value = v

class ContextVar(Generic[T]):
  _cache: ClassVar[dict[str, ContextVar]] = {}
  value: T
  key: str
  def __init__(self, key:str, default_value:T):
    if key in ContextVar._cache: raise RuntimeError(f"attempt to recreate ContextVar {key}")
    ContextVar._cache[key] = self
    self.value, self.key = getenv(key, default_value), key
  def __bool__(self): return bool(self.value)
  def __eq__(self, x): return self.value == x
  def __ge__(self, x): return self.value >= x
  def __gt__(self, x): return self.value > x
  def __lt__(self, x): return self.value < x

CACHE_DIR = os.path.join(os.getenv("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "tinybh")
TT_GRID = ContextVar("TT_GRID", "")
VIZ = ContextVar("VIZ", 0)  # 0=off, 1=trace (IR/layout/disasm/timings), 2=trace + FW_PMC hardware counters
