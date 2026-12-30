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
  files = sorted(p for p in root.rglob("*.py") if p.relative_to(root).parts[0] not in ("tools", "sim", "verify"))
  return hashlib.sha256(b"".join(hashlib.sha256(p.read_bytes()).digest() for p in files)).digest()

def _cache_slot(p: KernelProgram) -> tuple[bytes, Path] | None:
  try:
    ops = [(o.id, o.kind, o.src, o.dst, o.arg, o.role, o.scope) for o in p.ops]
    key = hashlib.sha256(_version() + pickle.dumps((p.grid, p.cores, p.inputs, p.outputs, p.params, p.updates, p.scratch, p.l1_limit, ops), protocol=5)).digest()
    return key, Path(CACHE_DIR) / "kernels" / key.hex()
  except (OSError, pickle.PickleError, TypeError, RecursionError): return None

def _read(path: Path, key: bytes, p: KernelProgram) -> Program | None:
  with path.open("rb") as f: data = f.read(32 + 4 + PROG_MAX_BYTES + 1)
  payload = data[32:]
  if not 4 + PROG_HDR_BYTES <= len(payload) <= 4 + PROG_MAX_BYTES or hashlib.sha256(key + payload).digest() != data[:32]: return None
  return Program(payload[4:], p.name, (struct.unpack_from("<I", payload)[0],) * p.cores)

def _write(path: Path, key: bytes, binary: Program):
  payload = struct.pack("<I", binary.l1_end) + binary.image
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_suffix(f".{os.getpid()}.tmp")
  try:
    tmp.write_bytes(hashlib.sha256(key + payload).digest() + payload)
    os.replace(tmp, path)
  finally: tmp.unlink(missing_ok=True)

def cache_put(p: KernelProgram, full: KernelProgram) -> KernelProgram:
  if full.binary is None or (slot := _cache_slot(p)) is None: return full
  key, path = slot
  _images[key] = full.binary
  try: _write(path, key, full.binary)
  except OSError: pass
  return full

def cached_emit(p: KernelProgram) -> KernelProgram:
  if (slot := _cache_slot(p)) is None: return p.lower()
  key, path = slot
  if (binary := _images.get(key)) is None:
    try: binary = _read(path, key, p)
    except OSError: pass
  if binary is not None:
    _images[key] = binary = binary if binary.name == p.name else Program(binary.image, p.name, binary.scratch)
    return replace(p, stage="emit", binary=binary, trace=p)
  return cache_put(p, p.lower())
