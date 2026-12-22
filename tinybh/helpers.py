"""Minimal utilities and environment ContextVars for tinybh."""
from __future__ import annotations
import contextlib, ctypes, functools, math, operator, os, pathlib, re
from typing import Any, ClassVar, Generic, Iterable, TypeVar, overload

T = TypeVar("T")
BASEDIR = pathlib.Path(__file__).parent

def prod(x:Iterable[T]) -> T|int: return functools.reduce(operator.mul, x, 1)
def round_up(num:int, amt:int) -> int: return (num + amt - 1) // amt * amt
def ceildiv(num, amt): return math.ceil(num / amt) if any(isinstance(x, float) for x in (num, amt)) else -(num // -amt)
def cdiv(x:int, y:int) -> int: return abs(x) // abs(y) * (1, -1)[x * y < 0] if y != 0 else 0
def cmod(x:int, y:int) -> int: return x - cdiv(x, y) * y
def floordiv(x:int, y:int) -> int: return x // y if y != 0 else 0
def floormod(x:int, y:int) -> int: return x - floordiv(x, y) * y
def ansistrip(s:str) -> str: return re.sub(r"\x1b\[(K|.*?m)", "", s)
def to_mv(ptr:int, sz:int) -> memoryview: return memoryview((ctypes.c_uint8 * sz).from_address(ptr)).cast("B")
def mv_address(mv) -> int: return ctypes.addressof(ctypes.c_char.from_buffer(mv))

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

class _DebugVar(ContextVar[int|str]):
  def __init__(self, key:str, default_value:int=0):
    if key in ContextVar._cache: raise RuntimeError(f"attempt to recreate ContextVar {key}")
    ContextVar._cache[key] = self
    raw = os.getenv(key)
    self.key = key
    self.value = default_value if raw is None else int(raw) if raw.strip().isdecimal() else raw
  @property
  def level(self) -> int:
    if isinstance(self.value, int): return self.value
    return max((int(s) for p in str(self.value).split(",") if (s := p.strip()).isdecimal()), default=0)
  def __bool__(self): return bool(self.value) and str(self.value).strip() != "0"
  def __eq__(self, x): return self.level == x if isinstance(x, int) else self.value == x
  def __ge__(self, x): return self.level >= x
  def __gt__(self, x): return self.level > x
  def __lt__(self, x): return self.level < x

class _LinkVar(ContextVar[int|str]):
  """TT_LINK: -1 (off), single channel '11', multi-channel '11,13', or 'auto'/'all'."""
  def __init__(self, key:str, default_value:int=-1):
    if key in ContextVar._cache: raise RuntimeError(f"attempt to recreate ContextVar {key}")
    ContextVar._cache[key] = self
    raw = os.getenv(key)
    self.key = key
    if raw is None: self.value = default_value
    else:
      s = raw.strip()
      self.value = int(s) if (s.isdecimal() or (s.startswith("-") and s[1:].isdecimal())) else s
  @property
  def enabled(self) -> bool:
    if isinstance(self.value, int): return self.value >= 0
    s = str(self.value).strip().lower()
    return bool(s) and s not in ("-1", "0", "off", "none", "false")
  @property
  def auto(self) -> bool: return isinstance(self.value, str) and self.value.strip().lower() in ("auto", "all")
  @property
  def channels(self) -> tuple[int, ...]:
    if not self.enabled or self.auto: return ()
    if isinstance(self.value, int): return (self.value,)
    return tuple(int(p.strip()) for p in str(self.value).split(",") if p.strip())
  def __bool__(self): return self.enabled
  def __ge__(self, x): return (0 if self.enabled else -1) >= x
  def __gt__(self, x): return (0 if self.enabled else -1) > x
  def __lt__(self, x): return (0 if self.enabled else -1) < x

class ProfileEvent: pass

TT_GRID = ContextVar("TT_GRID", "")
TT_LINK = _LinkVar("TT_LINK", -1)
DEBUG = _DebugVar("DEBUG", 0)
PMC = ContextVar("PMC", 0)
DEFAULT_FLOAT = ContextVar("DEFAULT_FLOAT", "float32")
DEFAULT_INT = ContextVar("DEFAULT_INT", "int32")
