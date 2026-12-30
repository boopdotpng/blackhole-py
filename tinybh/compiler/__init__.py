"""Blackhole kernel compiler package: specialization caching and disk binary cache."""
from __future__ import annotations
import hashlib, os, pickle, struct
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import ModuleType
from weakref import WeakValueDictionary
from tinygrad.dtype import DType
from tinybh.helpers import CACHE_DIR, ContextVar
from tinybh.runtime.abi import PROG_HDR_BYTES, PROG_MAX_BYTES, Program
from .ir import KernelProgram

TT_KERNEL_CACHE = ContextVar("TT_KERNEL_CACHE", 1)
_images: WeakValueDictionary = WeakValueDictionary()

def _static(x):
  t = type(x)
  if t in (int, str, bool, bytes, type(None), DType): return t, x
  if t is float: return struct.pack("<d", x)
  if t is tuple: return tuple(map(_static, x))
  if t is dict: return dict, _static(tuple(x.items()))
  m = x.__name__ if isinstance(x, ModuleType) else getattr(x, "__module__", "")
  if m == "tinybh" or m.startswith("tinybh."): return x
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
  files = sorted(p for p in root.rglob("*.py") if p.relative_to(root).parts[0] not in ("tools", "sim", "verify"))
  return hashlib.sha256(b"".join(hashlib.sha256(p.read_bytes()).digest() for p in files)).digest()

def _cache_slot(p: KernelProgram) -> tuple[bytes, Path] | None:
  try:
    ops = [(o.id, o.kind, o.src, o.dst, o.arg, o.role, o.scope) for o in p.ops]
    key = hashlib.sha256(_version() + pickle.dumps((p.grid, p.cores, p.inputs, p.outputs, p.params, p.updates, p.scratch, p.l1_limit, ops), protocol=5)).digest()
    return key, Path(CACHE_DIR) / "kernels" / key.hex()
  except (OSError, pickle.PickleError, TypeError, RecursionError): return None

def cached_emit(p: KernelProgram, full: KernelProgram | None = None) -> KernelProgram:
  if (slot := _cache_slot(p)) is None: return p.lower() if full is None else full
  key, path = slot
  if full is None:
    if (binary := _images.get(key)) is None:
      try:
        with path.open("rb") as f: data = f.read(32 + 4 + PROG_MAX_BYTES + 1)
        payload = data[32:]
        if 4 + PROG_HDR_BYTES <= len(payload) <= 4 + PROG_MAX_BYTES and hashlib.sha256(key + payload).digest() == data[:32]:
          binary = Program(payload[4:], p.name, (struct.unpack_from("<I", payload)[0],) * p.cores)
      except OSError: pass
    if binary is not None:
      _images[key] = binary = binary if binary.name == p.name else Program(binary.image, p.name, binary.scratch)
      return replace(p, stage="emit", binary=binary, trace=p)
    full = p.lower()
  if full.binary is not None:
    _images[key] = full.binary
    payload = struct.pack("<I", full.binary.l1_end) + full.binary.image
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    try:
      path.parent.mkdir(parents=True, exist_ok=True)
      tmp.write_bytes(hashlib.sha256(key + payload).digest() + payload)
      os.replace(tmp, path)
    except OSError: pass
    finally: tmp.unlink(missing_ok=True)
  return full
