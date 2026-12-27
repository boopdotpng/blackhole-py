import hashlib
import os
import pickle
import struct
import tempfile
from functools import cache
from pathlib import Path
from types import CodeType, ModuleType
from weakref import WeakValueDictionary

from tinybh.dtype import DType
from tinybh.helpers import CACHE_DIR, ContextVar
from tinybh.runtime.abi import PROG_HDR_BYTES, PROG_MAX_BYTES, Program

from .emit import RawKernel, RawStreams, raw_kernel
from .uop import BRISC, MATH, NCRISC, PACK, UNPACK, KernelProgram, MemRef, Op, Val

__all__ = ["BRISC", "MATH", "NCRISC", "PACK", "UNPACK", "KernelProgram", "MemRef", "Op", "RawKernel", "RawStreams", "Val", "raw_kernel"]

TT_KERNEL_CACHE = ContextVar("TT_KERNEL_CACHE", 1)
_images = WeakValueDictionary()


def _names(code):
  yield from code.co_names
  for c in code.co_consts:
    if isinstance(c, CodeType):
      yield from _names(c)


def _static(x):
  if type(x) in (int, str, bool, bytes, type(None), DType):
    return type(x), x
  if type(x) is float:
    return struct.pack("<d", x)
  if type(x) is tuple:
    return tuple(map(_static, x))
  if type(x) is dict:
    return dict, _static(tuple(x.items()))
  module = x.__name__ if isinstance(x, ModuleType) else getattr(x, "__module__", "")
  if module == "tinybh" or module.startswith("tinybh."):
    return x
  raise TypeError


def specialization(fn, args):
  # Only skip tracing when the Python inputs are stable. Arbitrary helpers
  # and mutable captures get the content lookup after running the DSL.
  try:
    globals_ = tuple(_static(fn.__globals__[k]) for k in _names(fn.__code__) if k in fn.__globals__)
    closed = tuple(_static(c.cell_contents) for c in fn.__closure__ or ())
    key = fn.__code__, globals_, closed, _static(args)
    hash(key)
    return key
  except (AttributeError, TypeError, ValueError, RecursionError):
    return None


@cache
def _version():
  # Compiler and ABI changes invalidate images. Model source files, verifier
  # edits, Python filenames and line numbers are deliberately absent.
  root = Path(__file__).resolve().parents[1]
  files = ("arch", "asm", "dtype", "helpers", "runtime/abi", "runtime/grid", "autogen/cfg", "autogen/rv32", "autogen/tensix",
           "compiler/__init__", "compiler/dsl", "compiler/uop", "compiler/select", "compiler/lregs", "compiler/place", "compiler/split",
           "compiler/emit", "compiler/hazard")
  h = hashlib.sha256()
  for name in files:
    h.update(hashlib.sha256((root / f"{name}.py").read_bytes()).digest())
  return h.digest()


def _key(p):
  # Preserve sharing within the expression DAG. The trace contains concrete
  # layouts and scalar bounds, never host buffer addresses or runtime values.
  ops = [(o.id, o.kind, o.src, o.dst, o.arg, o.role, o.scope) for o in p.ops]
  body = (p.grid, p.cores, p.inputs, p.outputs, p.params, p.updates, ops)
  # Pickle is used only to feed the hash. Never unpickle a disk entry.
  return hashlib.sha256(_version() + pickle.dumps(body, protocol=5)).digest()


class _CachedProgram(KernelProgram):
  __slots__ = ("_trace",)

  @classmethod
  def hit(cls, trace, binary):
    p = object.__new__(cls)
    for field in ("name", "grid", "cores", "inputs", "outputs", "params", "updates"):
      object.__setattr__(p, field, getattr(trace, field))
    object.__setattr__(p, "_trace", trace)
    object.__setattr__(p, "stage", "emit")
    object.__setattr__(p, "binary", binary)
    return p

  def __getattr__(self, name):
    if name not in ("ops", "placement", "streams", "assembly"):
      raise AttributeError(name)
    # Reconstruct debug data from this caller's trace, including current
    # source locations. A schedule inspection doesn't need the assembler.
    if self._trace.stage == "trace":
      streams = self._trace.lower("streams")
      for field in ("ops", "placement", "streams"):
        object.__setattr__(self, field, getattr(streams, field))
      object.__setattr__(self, "_trace", streams)
    if name == "assembly":
      from .emit import emit

      full = emit(self._trace)
      if full.binary != self.binary:
        raise RuntimeError("cached kernel differs from current assembly")
      object.__setattr__(self, "assembly", full.assembly)
    return object.__getattribute__(self, name)


def _read(path, key, p):
  with path.open("rb") as f:
    data = f.read(32 + 4 + PROG_MAX_BYTES + 1)
  payload = data[32:]
  if not 4 + PROG_HDR_BYTES <= len(payload) <= 4 + PROG_MAX_BYTES or hashlib.sha256(key + payload).digest() != data[:32]:
    return None
  (end,) = struct.unpack_from("<I", payload)
  return Program(payload[4:], p.name, (end,) * p.cores)


def _write(path, key, binary):
  payload = struct.pack("<I", binary.l1_end) + binary.image
  path.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
    try:
      f.write(hashlib.sha256(key + payload).digest() + payload)
      f.close()
      os.replace(f.name, path)
    finally:
      Path(f.name).unlink(missing_ok=True)


def cached_emit(p):
  try:
    key = _key(p)
  except (OSError, pickle.PickleError, TypeError, RecursionError):
    return p.lower()
  path = Path(CACHE_DIR) / "kernels" / key.hex()
  binary = _images.get(key)
  if binary is None:
    try:
      binary = _read(path, key, p)
    except OSError:
      pass
  if binary is not None:
    if binary.name != p.name:
      binary = Program(binary.image, p.name, binary.scratch)
    _images[key] = binary
    return _CachedProgram.hit(p, binary)
  full = p.lower()
  _images[key] = full.binary
  try:
    _write(path, key, full.binary)
  except OSError:
    pass
  return full
