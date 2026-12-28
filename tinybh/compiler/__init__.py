"""Blackhole kernel compiler package: specialization caching and disk binary cache."""
from __future__ import annotations
import hashlib, os, pickle, struct, tempfile
from dataclasses import fields
from functools import cache
from pathlib import Path
from types import ModuleType
from weakref import WeakValueDictionary
from tinybh.dtype import DType
from tinybh.helpers import CACHE_DIR, ContextVar
from tinybh.runtime.abi import PROG_HDR_BYTES, PROG_MAX_BYTES, Program
from .ir import KernelProgram

TT_KERNEL_CACHE = ContextVar("TT_KERNEL_CACHE", 1)
_images: WeakValueDictionary = WeakValueDictionary()
_LAZY = ("ops", "placement", "streams", "assembly", "notes")

def _static(x):
  if type(x) in (int, str, bool, bytes, type(None), DType): return type(x), x
  if type(x) is float: return struct.pack("<d", x)
  if type(x) is tuple: return tuple(map(_static, x))
  if type(x) is dict: return dict, _static(tuple(x.items()))
  if (m := x.__name__ if isinstance(x, ModuleType) else getattr(x, "__module__", "")) == "tinybh" or m.startswith("tinybh."): return x
  raise TypeError

def specialization(fn):
  try:
    key = tuple(_static(c.cell_contents) for c in fn.__closure__ or ())
    hash(key)
    return key
  except (AttributeError, TypeError, ValueError, RecursionError): return None

@cache
def _version() -> bytes:
  root = Path(__file__).resolve().parents[1]
  files = ("asm", "dtype", "helpers", "runtime/abi", "runtime/grid", "runtime/buffer", "autogen/cfg", "autogen/rv32", "autogen/tensix",
           *(f"compiler/{m}" for m in ("__init__", "ir", "sfpu", "authored", "trace", "lower", "emit")))
  return hashlib.sha256(b"".join(hashlib.sha256((root / f"{name}.py").read_bytes()).digest() for name in files)).digest()

def _key(p: KernelProgram) -> bytes:
  ops = [(o.id, o.kind, o.src, o.dst, o.arg, o.role, o.scope) for o in p.ops]
  body = (p.grid, p.cores, p.inputs, p.outputs, p.params, p.updates, p.scratch, p.l1_limit, ops)
  return hashlib.sha256(_version() + pickle.dumps(body, protocol=5)).digest()

class _CachedProgram(KernelProgram):
  __slots__ = ("_trace",)

  @classmethod
  def hit(cls, trace: KernelProgram, binary: Program):
    p = object.__new__(cls)
    for f in fields(KernelProgram):
      if f.name not in _LAZY: object.__setattr__(p, f.name, getattr(trace, f.name))
    for k, v in (("trace", trace), ("_trace", trace), ("stage", "emit"), ("binary", binary)): object.__setattr__(p, k, v)
    return p

  def __getattr__(self, name: str):
    if name not in _LAZY: raise AttributeError(name)
    if self._trace.stage == "trace":
      streams = self._trace.lower("streams")
      for f in _LAZY[:3]: object.__setattr__(self, f, getattr(streams, f))
      object.__setattr__(self, "_trace", streams)
    if name in _LAZY[3:]:
      from .emit import emit
      if (full := emit(self._trace)).binary != self.binary: raise RuntimeError("cached kernel differs from current assembly")
      for f in _LAZY[3:]: object.__setattr__(self, f, getattr(full, f))
    return object.__getattribute__(self, name)

def _read(path: Path, key: bytes, p: KernelProgram) -> Program | None:
  with path.open("rb") as f: data = f.read(32 + 4 + PROG_MAX_BYTES + 1)
  payload = data[32:]
  if not 4 + PROG_HDR_BYTES <= len(payload) <= 4 + PROG_MAX_BYTES or hashlib.sha256(key + payload).digest() != data[:32]: return None
  return Program(payload[4:], p.name, (struct.unpack_from("<I", payload)[0],) * p.cores)

def _write(path: Path, key: bytes, binary: Program):
  payload = struct.pack("<I", binary.l1_end) + binary.image
  path.parent.mkdir(parents=True, exist_ok=True)
  with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
    try:
      f.write(hashlib.sha256(key + payload).digest() + payload)
      f.close()
      os.replace(f.name, path)
    finally: Path(f.name).unlink(missing_ok=True)

def cached_emit(p: KernelProgram) -> KernelProgram:
  try: key = _key(p)
  except (OSError, pickle.PickleError, TypeError, RecursionError): return p.lower()
  path = Path(CACHE_DIR) / "kernels" / key.hex()
  if (binary := _images.get(key)) is None:
    try: binary = _read(path, key, p)
    except OSError: pass
  if binary is not None:
    _images[key] = binary = binary if binary.name == p.name else Program(binary.image, p.name, binary.scratch)
    return _CachedProgram.hit(p, binary)
  full = p.lower()
  _images[key] = full.binary
  try: _write(path, key, full.binary)
  except OSError: pass
  return full
