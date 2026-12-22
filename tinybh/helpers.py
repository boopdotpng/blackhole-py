from __future__ import annotations
import time
START_TIME = time.perf_counter()
import os, functools, re, contextlib, operator, hashlib, pickle, sqlite3, tempfile, pathlib, string, ctypes, sys, getpass, gc, threading
from collections import defaultdict
import math, types, copyreg, inspect, importlib, decimal, itertools
from dataclasses import dataclass, field
from typing import ClassVar, Iterable, Any, TypeVar, Callable, Sequence, TypeGuard, Generic, overload, TYPE_CHECKING
if TYPE_CHECKING: import numpy

T = TypeVar("T")
U = TypeVar("U")
# NOTE: it returns int 1 if x is empty regardless of the type of x
def prod(x:Iterable[T]) -> T|int: return functools.reduce(operator.mul, x, 1)

BASEDIR = pathlib.Path(__file__).parent

def dedup(x:Iterable[T]): return list(dict.fromkeys(x))   # retains list order
def to_name(*parts:str) -> str: return "_".join(parts).replace(":", "_").lower()
def argfix(*x):
  if x and x[0].__class__ in (tuple, list):
    if len(x) != 1: raise ValueError(f"bad arg {x}")
    return tuple(x[0])
  return x
# https://stackoverflow.com/questions/3382352/equivalent-of-numpy-argsort-in-basic-python
def argsort(x): return type(x)(sorted(range(len(x)), key=x.__getitem__))
def all_same(items:Sequence): return all(x == items[0] for x in items)  # works for empty input
def get_shape(x) -> tuple[int, ...]:
  # NOTE: str is special because iterating it still yields strs
  if not hasattr(x, "__len__") or isinstance(x, str) or getattr(x, "shape", None) == (): return ()
  if not all_same(subs:=[get_shape(xi) for xi in x]): raise ValueError(f"inhomogeneous shape from {x}")
  return (len(subs),) + (subs[0] if subs else ())
def all_int(t: Sequence[Any]) -> TypeGuard[tuple[int, ...]]: return all(isinstance(s, int) for s in t)
def is_numpy_ndarray(x) -> TypeGuard[numpy.ndarray]: return str(type(x)) == "<class 'numpy.ndarray'>"
def colored(st, color:str|None, background=False): # replace the termcolor library
  if NO_COLOR: return st
  if isinstance(color, str) and color.startswith("#"):  # hex -> truecolor
    r, g, b = int(color[1:3], 16), int(color[3:5], 16), int(color[5:7], 16)
    return f"\u001b[{48 if background else 38};2;{r};{g};{b}m{st}\u001b[0m"
  colors = ['black', 'red', 'green', 'yellow', 'blue', 'magenta', 'cyan', 'white']
  return f"\u001b[{10*background+60*(color.upper() == color)+30+colors.index(color.lower())}m{st}\u001b[0m" if color is not None else st
def time_to_str(t:float, w=8) -> str: return next((f"{t * d:{w}.2f}{pr}" for d,pr in [(1, "s "),(1e3, "ms")] if t > 10/d), f"{t * 1e6:{w}.2f}us")
def size_to_str(s:int) -> str: return next((f"{s / d:.2f} {pr}" for d,pr in [(1<<30, "GB"),(1<<20, "MB"),(1<<10, "KB")] if s >= d), f"{s} B")
def ansistrip(s:str): return re.sub('\x1b\\[(K|.*?m)', '', s)
def ansilen(s:str): return len(ansistrip(s))
def ansipad(s:str, w:int): return s+' '*max(w-ansilen(s), 0)
def make_tuple(x:int|Sequence[int], cnt:int) -> tuple[int, ...]: return (x,)*cnt if isinstance(x, int) else tuple(x)
def to_tuple(x:T|tuple[T, ...]) -> tuple[T, ...]: return x if isinstance(x, tuple) else (x,)
@functools.cache
def canonicalize_device_name(device:str) -> str:
  device = device.upper()
  if device in ("TT", "TT:0"): return "TT"
  if device == "HOST" or re.fullmatch(r"TT:[1-9][0-9]*", device): return device
  raise ValueError(f"expected a Blackhole card (TT, TT:1, ...), got {device!r}")
def canonicalize_device(device:str|tuple|list|None) -> str|tuple[str, ...]:
  if device is None: return "TT"
  if not isinstance(device, (tuple, list)): return canonicalize_device_name(device)
  return canonical[0] if len(canonical:=tuple(canonicalize_device_name(d) for d in device)) == 1 else canonical
def flatten(l:Iterable[Iterable[T]]): return [item for sublist in l for item in sublist]
def fully_flatten(l):
  if not (hasattr(l, "__len__") and hasattr(l, "__getitem__")) or isinstance(l, str): return [l]
  return [l[()]] if hasattr(l, "shape") and l.shape == () else [x for li in l for x in fully_flatten(li)]
#  `(padding_left, padding_right, padding_top, padding_bottom, ...)` ->  `(..., (padding_top, padding_bottom), (padding_left, padding_right))`
def _is_balanced(s:str) -> bool: return (d := 0, all((d := d + (c == '(') - (c == ')')) >= 0 for c in s))[1] and d == 0
def strip_parens(fst:str) -> str: return fst[1:-1] if fst[:1]=='(' and fst[-1:]==')' and _is_balanced(fst[1:-1]) else fst
def ceildiv(num, amt):
  # use (num + amt - 1) // amt when num is a UOp and non-negative to avoid C/Python division mismatch
  if hasattr(num, 'vmin') and num.vmin >= 0 and (amt > 0 if isinstance(amt, int) else amt.vmin > 0): return (num + amt - 1) // amt
  return math.ceil(num / amt) if any(isinstance(x, float) for x in (num, amt)) else -(num//-amt)
def round_up(num:int, amt:int) -> int: return (num+amt-1)//amt * amt
# cstyle div and mod
def cdiv(x:int, y:int) -> int: return abs(x)//abs(y)*(1,-1)[x*y<0] if y != 0 else 0
def cmod(x:int, y:int) -> int: return x-cdiv(x,y)*y
# python floor div and mod
def floordiv(x:int, y:int) -> int: return x//y if y != 0 else 0
def floormod(x:int, y:int) -> int: return x-floordiv(x,y)*y
def getbits(value: int, start: int, end: int): return (value >> start) & ((1 << (end - start + 1)) - 1)
def i2u(bits: int, value: int): return value if value >= 0 else (1<<bits)+value
def merge_dicts(ds:Iterable[dict[T,U]]) -> dict[T,U]:
  kvs = set([(k,v) for d in ds for k,v in d.items()])
  if len(kvs) != len(set(kv[0] for kv in kvs)): raise RuntimeError(f"{kvs} contains different values for the same key")
  return {k:v for d in ds for k,v in d.items()}
def partition(itr:Iterable[T], fxn:Callable[[T],bool]) -> tuple[list[T], list[T]]:
  ret:tuple[list[T], list[T]] = ([], [])
  for s in itr: (ret[0] if fxn(s) else ret[1]).append(s)
  return ret
def unwrap(x:T|None) -> T:
  assert x is not None
  return x
def get_single_element(x:Sequence[T]) -> T:
  assert len(x) == 1, f"{x} must only have 1 element"
  return x[0]
def word_wrap(x, wrap=80):
  if len(ansistrip(x)) <= wrap: return x
  if len(lines:=x.splitlines()) > 1: return "\n".join(word_wrap(line, wrap) for line in lines)
  i = vis = 0
  while vis < wrap and i < len(x): i, vis = (i + m.end(), vis) if (m:=re.match('\x1b\\[(K|.*?m)', x[i:])) is not None else (i+1, vis+1)
  return x[:i] + "\n" + word_wrap(x[i:], wrap)

# NOTE: you must create the exception inside the function where it's raised or you will get a GC cycle!
def panic(e:type[Exception]|None=None, *arg): raise e(*arg) if e is not None else RuntimeError("PANIC!")

@functools.cache
def strides_for_shape(shape:tuple[T, ...]) -> tuple[T|int, ...]:
  strides = tuple(itertools.accumulate(reversed(shape[1:]), operator.mul, initial=1))[::-1]
  return tuple(0 if s == 1 else st for s, st in zip(shape, strides))

def suppress_finalizing(func):
  def wrapper(*args, **kwargs):
    try: return func(*args, **kwargs)
    except (RuntimeError, AttributeError, TypeError, ImportError, OSError):
      if not getattr(sys, 'is_finalizing', lambda: True)(): raise # re-raise if not finalizing
  return wrapper

def pluralize(st:str, cnt:int): return f"{cnt} {st}"+('' if cnt == 1 else 's')

# for length N coefficients `p`, returns p[0] * x**(N-1) + p[1] * x**(N-2) + ... + p[-2] * x + p[-1]

@functools.cache
def to_function_name(s:str): return ''.join([c if c in (string.ascii_letters+string.digits+'_') else f'{ord(c):02X}' for c in ansistrip(s)])
@overload
def getenv(key:str) -> int: ...
@overload
def getenv(key:str, default:T) -> T: ...
@functools.cache
def getenv(key:str, default:Any=0): return type(default)(os.getenv(key, default))

def temp(x:str, append_user:bool=False) -> str:
  return (pathlib.Path(tempfile.gettempdir()) / (f"{x}.{getpass.getuser()}" if append_user else x)).as_posix()


class Context(contextlib.ContextDecorator):
  def __init__(self, **kwargs): self.kwargs = kwargs
  # ContextDecorator otherwise reuses self, so recursive calls overwrite old_context.
  def _recreate_cm(self): return Context(**self.kwargs)
  def __enter__(self):
    self.old_context:dict[str, Any] = {k: ContextVar._cache[k].value for k in self.kwargs}
    for k,v in self.kwargs.items(): ContextVar._cache[k].value = v
  def __exit__(self, *args):
    for k,v in self.old_context.items(): ContextVar._cache[k].value = v

class ContextVar(Generic[T]):
  _cache: ClassVar[dict[str, ContextVar]] = {}
  value: T
  key: str
  def __init__(self, key: str, default_value: T):
    if key in ContextVar._cache: raise RuntimeError(f"attempt to recreate ContextVar {key}")
    ContextVar._cache[key] = self
    self.value, self.key = getenv(key, default_value), key
  def __bool__(self): return bool(self.value)
  def __eq__(self, x): return self.value == x
  def __ge__(self, x): return self.value >= x
  def __gt__(self, x): return self.value > x
  def __lt__(self, x): return self.value < x
  def tolist(self, obj=None):
    assert isinstance(self.value, str)
    return [getattr(obj, x) if obj else x for x in self.value.split(',') if x]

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
    return max((int(s) for p in str(self.value).split(",") if (s:=p.strip()).isdecimal()), default=0)
  def __bool__(self): return bool(self.value) and str(self.value).strip() != "0"
  def __eq__(self, x): return self.level == x if isinstance(x, int) else self.value == x
  def __ge__(self, x): return self.level >= x
  def __gt__(self, x): return self.level > x
  def __lt__(self, x): return self.level < x

class _LinkVar(ContextVar[int|str]):
  """TT_LINK: -1 (off), single channel '11', multi-channel '11,13', or 'auto'/'all' for auto-discovered Ethernet links."""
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

TT_GRID = ContextVar("TT_GRID", "")
TT_LINK = _LinkVar("TT_LINK", -1)
DEBUG, JIT = _DebugVar("DEBUG", 0), ContextVar("JIT", 1)
CAPTURING, NO_COLOR = ContextVar("CAPTURING", 1), ContextVar("NO_COLOR", 0)
NO_MEMORY_PLANNER, LRU = ContextVar("NO_MEMORY_PLANNER", 0), ContextVar("LRU", 1)
CACHELEVEL = ContextVar("CACHELEVEL", 2)
ALLOW_DEVICE_USAGE, MAX_BUFFER_SIZE = ContextVar("ALLOW_DEVICE_USAGE", 1), ContextVar("MAX_BUFFER_SIZE", 0)
DEFAULT_FLOAT, DEFAULT_INT = ContextVar("DEFAULT_FLOAT", "float32"), ContextVar("DEFAULT_INT", "int32")
def _get_cpu_count() -> int:
  # os.process_cpu_count is available in 3.13+, then try affinity, then fallback to cpu_count
  count = (os.process_cpu_count() if hasattr(os, "process_cpu_count") else
           len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()) or 1
  # limit with cgroup v2 (containers with --cpus=N)
  try:
    with open("/sys/fs/cgroup/cpu.max") as f:
      quota, period = f.read().strip().split()
      if quota != "max": count = min(count, max(1, int(quota) // int(period)))
  except (FileNotFoundError, ValueError, ZeroDivisionError): pass
  return count
CPU_COUNT = _get_cpu_count()
# VIZ=1 records the device timeline and every rewrite, PMC=1 the timeline and each launch's hardware counters. VIZ=2 is both
VIZ = ContextVar("VIZ", 0)
PMC = ContextVar("PMC", int(abs(VIZ.value)>=2))
def profiling() -> bool: return bool(VIZ or PMC)
# this PARALLEL is for compilation, it's currently disabled if you are using VIZ
# pytest-xdist workers share the CPU budget, and a share of one CPU defaults to no pool. explicit PARALLEL still overrides this default
_cpu_share = CPU_COUNT // max(1, getenv("PYTEST_XDIST_WORKER_COUNT", 1))
PARALLEL = ContextVar("PARALLEL", _cpu_share if VIZ == 0 and _cpu_share > 1 else 0)
SPEC = ContextVar("SPEC", 1)
# set to 0 to disable the compiler cache
CCACHE = ContextVar("CCACHE", 1)
# set to 0 to disable the scheduler cache, 2 to also persist it to disk
SCACHE = ContextVar("SCACHE", 2)
# **************** global state Counters ****************

class GlobalCounters:
  global_ops: ClassVar[int] = 0
  global_mem: ClassVar[int] = 0
  time_sum_s: ClassVar[float] = 0.0
  kernel_count: ClassVar[int] = 0
  mem_used: ClassVar[int] = 0   # NOTE: this is not reset
  mem_used_per_device: ClassVar[defaultdict] = defaultdict(int)   # NOTE: this is not reset
  @staticmethod
  def reset(): GlobalCounters.global_ops, GlobalCounters.global_mem, GlobalCounters.time_sum_s, GlobalCounters.kernel_count = 0,0,0.0,0

# **************** timer and profiler ****************



def perf_counter_us() -> decimal.Decimal: return decimal.Decimal(time.perf_counter_ns())/1000

@functools.cache
def lines(fn) -> list[str]:
  try:
    with open(fn, encoding="utf-8") as f: return f.readlines()
  except (FileNotFoundError, OSError): return []

def printable(loc:tuple[str, int]) -> str:
  try: return lines(loc[0])[loc[1]-1].strip()
  except IndexError: return "<missing>"

def get_stacktrace(frm, max_frames=30) -> tuple[tuple, ...]:
  ret:list[tuple] = []
  for i in range(max_frames):
    if (frm:=frm.f_back) is None: break
    ret.append(((fc:=frm.f_code).co_filename, frm.f_lineno, fc.co_name, printable((fc.co_filename, frm.f_lineno))))
  return tuple(ret)

class ProfileEvent: pass

@dataclass(frozen=True)
class ProfilePointEvent(ProfileEvent):
  device:str; name:str; key:Any; arg:Any=field(default_factory=dict); ts:decimal.Decimal=field(default_factory=perf_counter_us) # noqa: E702

cpu_events:list[ProfileEvent] = []
def profile_marker(name:str, color="gray") -> None:
  cpu_events.append(ProfilePointEvent("MARKER", "marker", None, {"name":name, "color":color}))

# *** universal database cache ***

cache_dir: str = getenv("TINYBH_CACHE_DIR", os.path.join(getenv("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "tinybh"))
CACHEDB: str = getenv("CACHEDB", os.path.abspath(os.path.join(cache_dir, "cache.db")))

VERSION = 28
_db_connection = threading.local()
def db_connection():
  if (conn:=getattr(_db_connection, "conn", None)) is None:
    os.makedirs(CACHEDB.rsplit(os.sep, 1)[0], exist_ok=True)
    conn = _db_connection.conn = sqlite3.connect(CACHEDB, timeout=60, isolation_level="IMMEDIATE")
    # another connection has set it already or is in the process of setting it
    # that connection will lock the database
    with contextlib.suppress(sqlite3.OperationalError): conn.execute("PRAGMA journal_mode=WAL").fetchone()
    conn.execute("PRAGMA synchronous=NORMAL")
    if DEBUG >= 8: conn.set_trace_callback(print)
  return conn


def diskcache_get(table:str, key:dict|str|int) -> Any:
  if CACHELEVEL < 1: return None
  if isinstance(key, (str,int)): key = {"key": key}
  cur = db_connection().cursor()
  try:
    res = cur.execute(f"SELECT val FROM '{table}_{VERSION}' WHERE {' AND '.join([f'{x}=?' for x in key.keys()])}", tuple(key.values()))
  except sqlite3.OperationalError:
    return None  # table doesn't exist
  if (val:=res.fetchone()) is not None:
    try: return pickle.loads(val[0])
    except (ModuleNotFoundError, AttributeError, TypeError, pickle.UnpicklingError): return None
  return None

def diskcache_put(table:str, key:dict|str|int, val:Any, prepickled=False):
  if CACHELEVEL < 1: return val
  if isinstance(key, (str,int)): key = {"key": key}
  conn = db_connection()
  cur = conn.cursor()
  TYPES = {str: "text", bool: "integer", int: "integer", float: "numeric", bytes: "blob"}
  ltypes = ', '.join(f"{k} {TYPES[type(key[k])]}" for k in key.keys())
  cur.execute(f"CREATE TABLE IF NOT EXISTS '{table}_{VERSION}' ({ltypes}, val blob, PRIMARY KEY ({', '.join(key.keys())}))")
  cur.execute(f"REPLACE INTO '{table}_{VERSION}' ({', '.join(key.keys())}, val) VALUES ({', '.join(['?']*len(key))}, ?)",
              tuple(key.values()) + (val if prepickled else pickle.dumps(val),))
  conn.commit()
  cur.close()
  return val

source_key = functools.cache(lambda: hashlib.sha256(repr(sorted((str(p), p.stat().st_mtime_ns) for p in BASEDIR.rglob("*.py"))).encode()).hexdigest())
def srccache_get(table:str, key:dict|str|int): return hit[-1] if (hit:=diskcache_get(table, key)) and hit[0] == source_key() else None
def srccache_put(table:str, key:dict|str|int, val:Any): return diskcache_put(table, key, (source_key(), [*val.toposort(enter_calls=True)], val))[-1]


def to_mv(ptr:int, sz:int) -> memoryview: return memoryview((ctypes.c_uint8 * sz).from_address(ptr)).cast("B")
def mv_address(mv): return ctypes.addressof(ctypes.c_char.from_buffer(mv))

class disable_gc(contextlib.ContextDecorator):
  # ContextDecorator otherwise reuses self, so recursive calls overwrite _was_enabled.
  def _recreate_cm(self): return type(self)()
  def __enter__(self):
    self._was_enabled = gc.isenabled()
    if self._was_enabled: gc.disable()
  def __exit__(self, *exc):
    if self._was_enabled: gc.enable()

# *** universal support for code object pickling

def _reconstruct_code(*args): return types.CodeType(*args)
def _serialize_code(code:types.CodeType):
  args = inspect.signature(types.CodeType).parameters  # NOTE: this works in Python 3.10 and up
  return _reconstruct_code, tuple(code.__getattribute__('co_'+x.replace('codestring', 'code').replace('constants', 'consts')) for x in args)
copyreg.pickle(types.CodeType, _serialize_code)

def _serialize_module(module:types.ModuleType): return importlib.import_module, (module.__name__,)
copyreg.pickle(types.ModuleType, _serialize_module)

class count:
  def __init__(self, start:int=0, step:int=1):
    self.n, self.step = start, step
  def __next__(self) -> int:
    cur = self.n
    self.n += self.step
    return cur
