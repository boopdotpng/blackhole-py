"""Physical Blackhole DRAM/L1 Buffer, BufferSpec, ShardPlan, and host packing."""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any
import ml_dtypes
import numpy as np
from tinybh.dtype import AddrSpace, DType, DTypeUnion, dtypes
from tinybh.helpers import prod
from tinybh.runtime import cluster
from tinybh.runtime.card import Card, Mem
from tinybh.runtime.cluster import get_card
from tinybh.runtime.graph import CommandGraph, _capture

class Layout(Enum):
  TILED = "tiled"
  ROW_MAJOR = "row_major"

TILED, ROW_MAJOR = Layout

def storage_shape(shape:tuple[int, ...], dtype:DType) -> tuple[int, ...]:
  if dtype not in dtypes.bfps: return shape
  if shape[-2:] != (16, 16): raise ValueError("BFP requires whole 16x16 faces")
  return (*shape[:-2], 17 if dtype is dtypes.bfp8 else 9, 16)

def storage_bytes(shape:tuple[int, ...], dtype:DType) -> int:
  return int(prod(storage_shape(shape, dtype))) * dtype.itemsize

@dataclass(frozen=True, slots=True)
class BufferSpec:
  """Minimal storage specification shared between Buffer and kernel signatures."""
  shape: tuple[int|str, ...]
  dtype: DType | DTypeUnion
  space: AddrSpace = AddrSpace.GLOBAL
  name: str = field(default="", compare=False)
  layout: Layout = TILED
  core_mask: int | None = None
  valid: tuple[int, int] | None = None
  mutable: bool = False

  @property
  def tiles(self) -> tuple[int|str, ...]: return self.shape[:-2] if self.layout is TILED else self.shape
  @property
  def face(self) -> tuple[int|str, ...] | None: return self.shape[-2:] if self.layout is TILED else None
  @property
  def nbytes(self) -> int: return storage_bytes(self.shape, self.dtype)  # type: ignore[arg-type]
  @property
  def logical_shape(self) -> tuple[int, ...]: return (*self.shape[:-4], *self.valid) if self.valid else self.shape  # type: ignore[return-value]

  def unpack(self, raw:np.ndarray) -> np.ndarray:
    if not self.valid or self.dtype in dtypes.bfps: return raw
    nr, nc, h, w = self.shape[-4:]  # type: ignore[misc]
    dense = raw.reshape(*self.shape[:-4], nr, nc, h, w).swapaxes(-3, -2).reshape(*self.shape[:-4], nr * h, nc * w)
    return dense[..., :self.valid[0], :self.valid[1]]

  def concrete(self, dims:dict[str, int]) -> BufferSpec:
    if isinstance(self.dtype, DTypeUnion): raise TypeError(f"provide a concrete tensor to specialize {self.dtype}")
    shape = tuple(dims.get(d, d) for d in self.shape)
    if any(type(d) is not int or d < 1 for d in shape): raise ValueError(f"unbound or invalid dimension in {shape}")
    return replace(self, shape=shape)

_NP_TO_DT: dict[Any, DType] = {
  np.float32: dtypes.float32, np.float16: dtypes.float16, np.float64: dtypes.float64,
  np.int8: dtypes.int8, np.int16: dtypes.int16, np.int32: dtypes.int32, np.int64: dtypes.int64,
  np.uint8: dtypes.uint8, np.uint16: dtypes.uint16, np.uint32: dtypes.uint32, np.uint64: dtypes.uint64, np.bool_: dtypes.bool,
}
_DT_TO_NP = {dt: npdt for npdt, dt in _NP_TO_DT.items()} | dict.fromkeys(dtypes.bfps + dtypes.fp8s, np.uint8) | {dtypes.bf16: np.uint16}

def _host_array(a, dtype=None):
  a = np.ascontiguousarray(a)
  if a.dtype == ml_dtypes.bfloat16:
    if dtype not in (None, dtypes.bf16): raise TypeError("expected dtypes.bf16")
    return a.view(np.uint16), dtypes.bf16
  if dtype == dtypes.bf16 and a.dtype.kind == "f": a = a.astype(ml_dtypes.bfloat16).view(np.uint16)
  dtype = dtype or _NP_TO_DT.get(a.dtype.type)
  if dtype is None or a.dtype != _DT_TO_NP[dtype]: raise TypeError(f"cannot upload {a.dtype} as {dtype}")
  return a, dtype

@dataclass(frozen=True, slots=True)
class ShardPlan:
  """Source indices and logical workers on one card, independent of addresses and DMA."""
  rank: int
  groups: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]

  @property
  def mask(self) -> int: return sum(1 << cid for _, ids in self.groups for cid in ids)

  @classmethod
  def build(cls, grid, rank:int, select):
    groups: dict[tuple[int, ...], list[int]] = {}
    for cid in range(grid.workers):
      key = select(rank, *divmod(cid, grid.rows))
      if key is None: continue
      if type(key) is int: key = (key,)
      if not isinstance(key, tuple) or any(type(i) is not int or i < 0 for i in key): raise ValueError(f"invalid shard index {key!r}")
      groups.setdefault(key, []).append(cid)
    return cls(rank, tuple((k, tuple(ids)) for k, ids in groups.items()))

  def local_shape(self, shape):
    if not self.groups: raise ValueError("no workers selected")
    depth = len(self.groups[0][0])
    for key, _ in self.groups:
      if len(key) != depth or depth >= len(shape) or any(i >= n for i, n in zip(key, shape)):
        raise ValueError(f"incompatible shard index {key} for {shape}")
    return shape[depth:]

_scope = ContextVar("l1_scope", default=None)

@contextmanager
def l1_scope():
  """Release persistent L1 allocations made within this scope, including on exceptions."""
  local: list[Mem] = []
  token = _scope.set(local)
  try: yield
  finally:
    _scope.reset(token)
    for mem in local: mem.free()

Shape = tuple[int, ...] | int | BufferSpec

def _storage(shape:Shape, dtype=None, layout=None, space=None) -> BufferSpec:
  if isinstance(shape, BufferSpec):
    if dtype not in (None, shape.dtype) or layout not in (None, shape.layout): raise ValueError("dtype or layout conflicts with spec")
    if space is AddrSpace.GLOBAL and shape.space is AddrSpace.LOCAL: raise ValueError("expected a DRAM buffer spec")
    return replace(shape, space=space or shape.space).concrete({})
  return BufferSpec((shape,) if isinstance(shape, int) else tuple(shape), dtype or dtypes.f32, space or AddrSpace.GLOBAL, layout=layout or TILED).concrete({})

class Buffer:
  """Handle to a Blackhole DRAM or persistent worker-L1 allocation (`Mem`)."""
  __slots__ = ("mem", "shape", "dtype", "space", "name", "layout", "core_mask", "valid")

  def __init__(self, mem:Mem, shape:tuple[int, ...], dtype:DType=dtypes.float32,
               space:AddrSpace=AddrSpace.GLOBAL, name:str="", *, layout:Layout=TILED,
               cores:int|None=None, valid:tuple[int, int]|None=None):
    if not shape or any(type(n) is not int or n <= 0 for n in shape): raise ValueError(f"invalid tensor shape {shape}")
    if not isinstance(layout, Layout): raise TypeError("expected TILED or ROW_MAJOR")
    self.mem, self.shape, self.dtype, self.space, self.name = mem, tuple(shape), dtype, space, name
    self.layout, self.core_mask, self.valid = layout, cores, valid
    if mem.nbytes < self.nbytes or mem.space != ("l1" if space is AddrSpace.LOCAL else "dram"):
      raise ValueError("tensor exceeds its backing allocation or uses the wrong address space")
    if mem.space == "l1" and (region := mem.card.l1_allocs.get(id(mem.root))):
      mask = ((1 << len(mem.card.workers)) - 1) if cores is None else cores
      if mask & ~region[2]: raise ValueError("tensor exceeds its backing worker mask")

  @property
  def card(self) -> Card: return self.mem.card
  @property
  def numel(self) -> int: return int(prod(self.shape))
  @property
  def nbytes(self) -> int: return storage_bytes(self.shape, self.dtype)
  @property
  def tiles(self) -> tuple[int, ...]: return self.shape[:-2] if self.layout is TILED else self.shape
  @property
  def face(self) -> tuple[int, int] | None: return self.shape[-2:] if self.layout is TILED else None  # type: ignore[return-value]
  @property
  def logical_shape(self) -> tuple[int, ...]: return (*self.shape[:-4], *self.valid) if self.valid else self.shape

  def arg_spec(self, name:str="") -> BufferSpec:
    return BufferSpec(self.shape, self.dtype, self.space, name or self.name, self.layout, self.core_mask, self.valid)

  def view(self, *shape:int, dtype:DType|None=None) -> Buffer:
    dt = self.dtype if dtype is None else dtype
    shp = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
    if shp.count(-1) > 1 or any(d == 0 or d < -1 for d in shp): raise ValueError(f"invalid shape {shp}")
    if -1 in shp:
      known = storage_bytes(tuple(1 if d == -1 else d for d in shp), dt)
      if self.nbytes % known != 0: raise ValueError(f"cannot view {self.nbytes} B as {shp} {dt.name}")
      shp = tuple(self.nbytes // known if d == -1 else int(d) for d in shp)
    else: shp = tuple(int(d) for d in shp)
    if storage_bytes(shp, dt) != self.nbytes: raise ValueError(f"cannot view {self.shape} {self.dtype.name} as {shp} {dt.name}")
    if self.valid and (dt is not self.dtype or self.shape != shp): raise ValueError("view changes a padded face")
    return Buffer(self.mem, shp, dt, self.space, self.name, layout=self.layout, cores=self.core_mask, valid=self.valid)

  @classmethod
  def empty(cls, shape:Shape, dtype:DType|None=None, device:int|str|Card=0, *, layout=None) -> Buffer:
    s = _storage(shape, dtype, layout, AddrSpace.GLOBAL)
    return cls(get_card(device).alloc_dram(s.nbytes), s.shape, s.dtype, layout=s.layout, valid=s.valid)  # type: ignore[arg-type]

  @classmethod
  def l1(cls, shape:Shape, dtype:DType|None=None, device:int|str|Card=0, *, layout=None, cores=None) -> Buffer:
    s = _storage(shape, dtype, layout, AddrSpace.LOCAL)
    cores = s.core_mask if cores is None else cores
    mem = get_card(device).alloc_l1(s.nbytes, cores)
    if (scope := _scope.get()) is not None: scope.append(mem)
    return cls(mem, s.shape, s.dtype, s.space, layout=s.layout, cores=cores, valid=s.valid)  # type: ignore[arg-type]

  def free(self):
    if _capture.get() is not None: raise ValueError("cannot free a tensor during graph capture")
    self.mem.free()

  @staticmethod
  def pack_numpy(arr:np.ndarray, dtype=None, *, shape=None, layout=None, tilize=False):
    """Prepare physical storage offline. tilize=True zero-pads and packs the last two axes into 16x16 faces."""
    arr, dtype = _host_array(arr, dtype or getattr(shape, "dtype", None))
    valid = None
    if tilize:
      if layout is ROW_MAJOR or shape is not None or arr.ndim < 2 or dtype in dtypes.bfps:
        raise ValueError("tilize requires dense matrices without a physical shape override")
      h, w = arr.shape[-2:]
      nr, nc = (h + 15) // 16, (w + 15) // 16
      shape, valid = (*arr.shape[:-2], nr, nc, 16, 16), (h, w)
      if (h, w) != (nr * 16, nc * 16): arr = np.pad(arr, [(0, 0)] * (arr.ndim - 2) + [(0, nr * 16 - h), (0, nc * 16 - w)])
      arr = np.ascontiguousarray(arr.reshape(*arr.shape[:-2], nr, 16, nc, 16).swapaxes(-3, -2))
    s = _storage(arr.shape if shape is None else shape, dtype, layout, AddrSpace.GLOBAL)
    if valid: s = replace(s, valid=valid)
    physical = storage_shape(s.shape, s.dtype)  # type: ignore[arg-type]
    if s.nbytes != arr.nbytes: raise ValueError(f"from_numpy: array has {arr.nbytes} B, shape {physical} {s.dtype.name} needs {s.nbytes} B")
    return arr.reshape(physical), s

  @classmethod
  def from_numpy(cls, arr:np.ndarray, dtype:DType|None=None, device:int|str|Card=0, *,
                 shape:Shape|None=None, layout=None, tilize:bool=False) -> Buffer:
    arr, s = cls.pack_numpy(arr, dtype, shape=shape, layout=layout, tilize=tilize)
    t = cls.empty(s, device=device)
    if graph := _capture.get(): graph.copy(t.mem, memoryview(arr.tobytes()))
    else: t.card.copy_host(True, t.mem.addr, arr)
    return t

  @classmethod
  def from_safetensors(cls, file, name:str, *, index=(), **kwargs) -> Buffer:
    if not hasattr(file, "get_slice"):
      from safetensors import safe_open
      with safe_open(str(file), framework="np") as f: return cls.from_safetensors(f, name, index=index, **kwargs)
    return cls.from_numpy(file.get_slice(name)[index], **kwargs)

  @staticmethod
  def shard_l1(src, cards, select, *, dtype=None, layout=None, tilize=False):
    graph = _capture.get() or CommandGraph()
    out = graph.shard_l1(src, cards, select, dtype=dtype, layout=layout, tilize=tilize)
    if _capture.get() is None and graph.ops: graph.compile().run(wait=True)
    return out

  @classmethod
  def zeros(cls, shape:Shape, dtype:DType|None=None, device:int|str|Card=0, *, layout=None) -> Buffer:
    return cls.empty(_storage(shape, dtype, layout, AddrSpace.GLOBAL), device=device).zero_()

  def zero_(self) -> Buffer:
    if self.space is AddrSpace.LOCAL: raise NotImplementedError("L1 zero_ requires the v4 kernel compiler")
    if graph := _capture.get(): graph.copy(self.mem, bytearray(self.nbytes), nbytes=self.nbytes)
    else: self.card.copy_host(True, self.mem.addr, bytearray(self.nbytes), self.nbytes)
    return self

  def numpy(self, *, worker:int|None=None, raw:bool=False) -> np.ndarray:
    """Read storage bits, selecting one logical worker for persistent L1."""
    self.mem.check()
    out = np.empty(storage_shape(self.shape, self.dtype), dtype=_DT_TO_NP[self.dtype])
    if self.space is AddrSpace.LOCAL:
      if type(worker) is not int or not 0 <= worker < len(self.card.workers) or (self.core_mask is not None and not (self.core_mask >> worker & 1)):
        raise ValueError("select a worker that owns this L1 buffer")
      self.card.sync()
      memoryview(out).cast("B")[:] = self.card.at(self.card.workers[worker], self.mem.addr).mv[:self.nbytes]
    else:
      if worker is not None: raise ValueError("worker is only valid for L1")
      self.card.copy_host(False, self.mem.addr, out)
    return out if raw else self.arg_spec().unpack(out)

  def to(self, device:int|str|Card, *, via:str|None=None) -> Buffer:
    dst = Buffer.empty(self.shape, self.dtype, device=device, layout=self.layout)
    dst.valid = self.valid
    cl = cluster._cluster
    graph = _capture.get() or CommandGraph(cl if cl and self.card in cl.cards and dst.card in cl.cards else None)
    graph.copy(dst.mem, self.mem, via=via)
    if _capture.get() is None: graph.compile().run(wait=True)
    return dst

  def __repr__(self) -> str:
    tag = f", {self.name!r}" if self.name else ""
    return f"Buffer({self.shape}, {self.dtype.name}, {self.space.name}, {self.card.name}{tag})"
