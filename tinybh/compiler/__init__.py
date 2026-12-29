"""Blackhole kernel compiler package: specialization caching and disk binary cache."""
from __future__ import annotations
import hashlib, os, pickle, struct, tempfile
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
  files = ("asm", "helpers", "raw", "runtime/abi", "runtime/grid", "runtime/buffer", "autogen/cfg", "autogen/rv32", "autogen/tensix",
           *(f"compiler/{m}" for m in ("__init__", "ir", "sfpu", "dsl", "trace", "lower", "emit")))
  existing = [root / f"{name}.py" for name in files if (root / f"{name}.py").exists()]
  return hashlib.sha256(b"".join(hashlib.sha256(p.read_bytes()).digest() for p in existing)).digest()

def _key(p: KernelProgram) -> bytes:
  ops = [(o.id, o.kind, o.src, o.dst, o.arg, o.role, o.scope) for o in p.ops]
  body = (p.grid, p.cores, p.inputs, p.outputs, p.params, p.updates, p.scratch, p.l1_limit, ops)
  return hashlib.sha256(_version() + pickle.dumps(body, protocol=5)).digest()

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

def cache_put(p: KernelProgram, full: KernelProgram) -> KernelProgram:
  if full.binary is None: return full
  try: key = _key(p)
  except (OSError, pickle.PickleError, TypeError, RecursionError): return full
  _images[key] = full.binary
  try: _write(Path(CACHE_DIR) / "kernels" / key.hex(), key, full.binary)
  except OSError: pass
  return full

def cached_emit(p: KernelProgram) -> KernelProgram:
  try: key = _key(p)
  except (OSError, pickle.PickleError, TypeError, RecursionError): return p.lower()
  path = Path(CACHE_DIR) / "kernels" / key.hex()
  if (binary := _images.get(key)) is None:
    try: binary = _read(path, key, p)
    except OSError: pass
  if binary is not None:
    _images[key] = binary = binary if binary.name == p.name else Program(binary.image, p.name, binary.scratch)
    return replace(p, stage="emit", binary=binary, trace=p)
  return cache_put(p, p.lower())
