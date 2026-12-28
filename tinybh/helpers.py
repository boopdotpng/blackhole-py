"""Small stdlib utilities and environment-backed `ContextVar` flags (`TT_GRID`, `VIZ`, `CACHE_DIR`)."""
from __future__ import annotations
import contextlib, ctypes, functools, operator, os
from typing import Any, ClassVar, Generic, Iterable, TypeVar

T = TypeVar("T")
def prod(x:Iterable[T]) -> T|int: return functools.reduce(operator.mul, x, 1)
def round_up(num:int, amt:int) -> int: return (num + amt - 1) // amt * amt
def to_mv(ptr:int, sz:int) -> memoryview: return memoryview((ctypes.c_uint8 * sz).from_address(ptr)).cast("B")

@functools.cache
def getenv(key:str, default:Any=0): return type(default)(os.getenv(key, default))

class Context(contextlib.ContextDecorator):
  def __init__(self, **kwargs): self.kwargs = kwargs
  def __enter__(self):
    self.old: dict[str, Any] = {k: ContextVar._cache[k].value for k in self.kwargs}
    for k, v in self.kwargs.items(): ContextVar._cache[k].value = v
  def __exit__(self, *args):
    for k, v in self.old.items(): ContextVar._cache[k].value = v

class ContextVar(Generic[T]):
  _cache: ClassVar[dict[str, ContextVar]] = {}
  def __init__(self, key:str, default_value:T):
    if key in ContextVar._cache: raise RuntimeError(f"attempt to recreate ContextVar {key}")
    ContextVar._cache[key] = self
    self.value: T = getenv(key, default_value)
    self.key = key
  def __bool__(self): return bool(self.value)

CACHE_DIR = os.path.join(os.getenv("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "tinybh")
TT_GRID, VIZ = ContextVar("TT_GRID", ""), ContextVar("VIZ", 0)
