"""Thin Tensor over Blackhole Card, Cluster, Mem, and CommandGraph (compiler-independent)."""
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
from tinybh.runtime.card import Card, Mem
from tinybh.runtime import cluster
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
class _Matrix:
  extent: tuple[int, int]

  def logical(self, shape): return (*shape[:-4], *self.extent)
  def grid(self, shape): return shape[-4:-2]

@dataclass(frozen=True, slots=True)
class TensorSpec:
  """Minimal storage specification shared between Tensor and kernel signatures."""
  shape: tuple[int|str, ...]
  dtype: DType | DTypeUnion
  space: AddrSpace = AddrSpace.GLOBAL
  name: str = field(default="", compare=False)
  layout: Layout = TILED
  core_mask: int | None = None
  valid: Any = None
  mutable: bool = False

  @property
  def tiles(self) -> tuple[int|str, ...]: return self.shape[:-2] if self.layout is TILED else self.shape
  @property
  def face(self) -> tuple[int|str, ...] | None: return self.shape[-2:] if self.layout is TILED else None
  @property
  def nbytes(self) -> int: return storage_bytes(self.shape, self.dtype)  # type: ignore[arg-type]
  @property
  def logical_shape(self) -> tuple[int, ...]: return self.valid.logical(self.shape) if self.valid else self.shape  # type: ignore[return-value]

  def unpack(self, raw:np.ndarray) -> np.ndarray:
    """Recover logical values from physical faces without a device."""
    if not self.valid or self.dtype in dtypes.bfps: return raw
    if len(self.valid.extent) == 1: return raw.reshape(*self.logical_shape[:-1], -1)[..., :self.logical_shape[-1]]
    nr, nc = self.valid.grid(self.shape)
    h, w = self.shape[-2:]
    dense = raw.reshape(*self.logical_shape[:-2], nr, nc, h, w).swapaxes(-3, -2).reshape(*self.logical_shape[:-2], nr*h, nc*w)
    return dense[..., :self.logical_shape[-2], :self.logical_shape[-1]]

  def concrete(self, dims:dict[str, int]) -> TensorSpec:
    if isinstance(self.dtype, DTypeUnion): raise TypeError(f"provide a concrete tensor to specialize {self.dtype}")
    shape = tuple(dims.get(d, d) for d in self.shape)
    if any(type(d) is not int or d < 1 for d in shape): raise ValueError(f"unbound or invalid dimension in {shape}")
    return replace(self, shape=shape)

_NP_TO_DT: dict[Any, DType] = {
  np.float32: dtypes.float32, np.float16: dtypes.float16, np.float64: dtypes.float64,
  np.int8: dtypes.int8, np.int16: dtypes.int16, np.int32: dtypes.int32, np.int64: dtypes.int64,
  np.uint8: dtypes.uint8, np.uint16: dtypes.uint16, np.uint32: dtypes.uint32, np.uint64: dtypes.uint64,
  np.bool_: dtypes.bool,
}
_DT_TO_NP = {dt: npdt for npdt, dt in _NP_TO_DT.items()}
_DT_TO_NP.update(dict.fromkeys(dtypes.bfps + dtypes.fp8s, np.uint8))
_DT_TO_NP[dtypes.bf16] = np.uint16

def _host_array(a, dtype=None):
  # Convert floats numerically. Preserve already packed BF16 bits.
  a = np.ascontiguousarray(a)
  if a.dtype == ml_dtypes.bfloat16:
    if dtype not in (None, dtypes.bf16): raise TypeError("expected dtypes.bf16")
    return a.view(np.uint16), dtypes.bf16
  if dtype == dtypes.bf16 and a.dtype.kind == "f":
    a = a.astype(ml_dtypes.bfloat16).view(np.uint16)
  dtype = dtype or _NP_TO_DT.get(a.dtype.type)
  if dtype is None or a.dtype != _DT_TO_NP[dtype]: raise TypeError(f"cannot upload {a.dtype} as {dtype}")
  return a, dtype

@dataclass(frozen=True, slots=True)
class ShardPlan:
  """Source indices and logical workers on one card, independent of addresses and DMA."""
  rank: int
  groups: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]

  @property
  def mask(self): return sum(1 << cid for _, ids in self.groups for cid in ids)

  @classmethod
  def build(cls, grid, rank:int, select):
    groups = {}
    for cid in range(grid.workers):
      key = select(rank, *divmod(cid, grid.rows))
      if key is None: continue
      if type(key) is int: key = (key,)
      if not isinstance(key, tuple) or any(type(i) is not int or i < 0 for i in key):
        raise ValueError(f"invalid shard index {key!r}")
      groups.setdefault(key, []).append(cid)
    return cls(rank, tuple((k, tuple(ids)) for k, ids in groups.items()))

  def local_shape(self, shape):
    if not self.groups: raise ValueError("no workers selected")
    depth = len(self.groups[0][0])
    for key, _ in self.groups:
      if len(key) != depth or depth >= len(shape) or any(i >= n for i,n in zip(key, shape)):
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

Shape = tuple[int, ...] | int | TensorSpec

def _storage(shape:Shape, dtype=None, layout=None, space=None) -> TensorSpec:
  if hasattr(shape, "concrete") and hasattr(shape, "dtype") and hasattr(shape, "layout"):
    if dtype is not None and dtype is not shape.dtype or layout is not None and layout is not shape.layout:
      raise ValueError("dtype or layout conflicts with the tensor spec")
    if space is AddrSpace.GLOBAL and shape.space is AddrSpace.LOCAL: raise ValueError("expected a DRAM tensor spec")
    return replace(shape, space=space or shape.space).concrete({})
  dims = (shape,) if isinstance(shape, int) else tuple(shape)
  return TensorSpec(dims, dtype or dtypes.f32, space or AddrSpace.GLOBAL, layout=layout or TILED).concrete({})

class Tensor:
  """Handle to a Blackhole DRAM/persistent-L1 allocation (`Mem`), or an abstract offline tensor (`mem=None`)."""
  __slots__ = ("mem", "shape", "dtype", "space", "name", "storage", "layout", "core_mask", "valid")

  def __init__(self, mem:Mem|None, shape:tuple[int, ...], dtype:DType=dtypes.float32,
               space:AddrSpace=AddrSpace.GLOBAL, name:str="", *, layout:Layout=TILED,
               cores:int|None=None, valid:Any=None):
    self.valid = valid
    if not shape or any(type(n) is not int or n <= 0 for n in shape): raise ValueError(f"invalid tensor shape {shape}")
    if not isinstance(layout, Layout): raise TypeError("expected TILED or ROW_MAJOR")
    self.layout, self.core_mask = layout, cores
    self.storage = mem.root if mem is not None else object()
    self.mem, self.shape, self.dtype, self.space, self.name = mem, tuple(shape), dtype, space, name
    if mem is not None:
      if mem.nbytes < self.nbytes or mem.space not in ("pending", "l1" if space is AddrSpace.LOCAL else "dram"):
        raise ValueError("tensor exceeds its backing allocation or uses the wrong address space")
      if mem.space == "l1" and (region := mem.card.l1_allocs.get(id(mem.root))):
        mask = ((1 << len(mem.card.workers)) - 1) if cores is None else cores
        if mask & ~region[2]: raise ValueError("tensor exceeds its backing worker mask")

  @property
  def logical_shape(self) -> tuple[int, ...]: return self.valid.logical(self.shape) if self.valid else self.shape

  @property
  def is_abstract(self) -> bool: return self.mem is None
  @property
  def card(self) -> Card:
    if self.mem is None: raise RuntimeError(f"abstract Tensor {self.name or self.shape} has no physical Card")
    return self.mem.card
  @property
  def numel(self) -> int: return int(prod(self.shape))
  @property
  def nbytes(self) -> int: return storage_bytes(self.shape, self.dtype)
  @property
  def tiles(self) -> tuple[int, ...]: return self.shape[:-2] if self.layout is TILED else self.shape
  @property
  def face(self) -> tuple[int, int] | None: return self.shape[-2:] if self.layout is TILED else None  # type: ignore[return-value]

  def arg_spec(self, name:str="") -> TensorSpec:
    return TensorSpec(self.shape, self.dtype, self.space, name or self.name, self.layout, self.core_mask, self.valid)

  def view(self, *shape:int, dtype:DType|None=None) -> Tensor:
    dt = self.dtype if dtype is None else dtype
    shp = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
    if shp.count(-1) > 1 or any(d == 0 or d < -1 for d in shp): raise ValueError(f"invalid shape {shp}")
    if -1 in shp:
      known = storage_bytes(tuple(1 if d == -1 else d for d in shp), dt)
      if self.nbytes % known != 0: raise ValueError(f"cannot view {self.nbytes} B as {shp} {dt.name}")
      shp = tuple(self.nbytes // known if d == -1 else int(d) for d in shp)
    else:
      shp = tuple(int(d) for d in shp)
    if storage_bytes(shp, dt) != self.nbytes:
      raise ValueError(f"cannot view {self.shape} {self.dtype.name} ({self.nbytes} B) as {shp} {dt.name}")
    if self.valid and (dt is not self.dtype or self.shape != shp): raise ValueError("view changes a padded face")
    view = Tensor(self.mem, shp, dt, self.space, self.name, layout=self.layout, cores=self.core_mask, valid=self.valid)
    view.storage = self.storage
    return view

  @classmethod
  def abstract(cls, shape:Shape, dtype:DType|None=None, *, space=None, name:str="", layout=None, **meta) -> Tensor:
    s = _storage(shape, dtype, layout, space)
    meta.setdefault("valid", s.valid)
    meta.setdefault("cores", s.core_mask)
    return cls(None, s.shape, s.dtype, s.space, name or s.name, layout=s.layout, **meta)  # type: ignore[arg-type]

  @classmethod
  def abstract_l1(cls, shape:Shape, dtype:DType|None=None, *, name:str="", **meta) -> Tensor:
    return cls.abstract(shape, dtype, space=AddrSpace.LOCAL, name=name, **meta)

  @classmethod
  def empty(cls, shape:Shape, dtype:DType|None=None, device:int|str|Card=0, *, layout=None) -> Tensor:
    s = _storage(shape, dtype, layout, AddrSpace.GLOBAL)
    mem = get_card(device).alloc_dram(s.nbytes)
    return cls(mem, s.shape, s.dtype, layout=s.layout, valid=s.valid)  # type: ignore[arg-type]

  @classmethod
  def l1(cls, shape:Shape, dtype:DType|None=None, device:int|str|Card=0, *, layout=None, cores=None) -> Tensor:
    s = _storage(shape, dtype, layout, AddrSpace.LOCAL)
    if cores is None: cores = s.core_mask
    mem = get_card(device).alloc_l1(s.nbytes, cores)
    if (scope := _scope.get()) is not None: scope.append(mem)
    return cls(mem, s.shape, s.dtype, s.space, layout=s.layout, cores=cores, valid=s.valid)  # type: ignore[arg-type]

  def free(self):
    if _capture.get() is not None: raise ValueError("cannot free a tensor during graph capture")
    if self.mem is not None: self.mem.free()

  @staticmethod
  def pack_numpy(arr:np.ndarray, dtype=None, *, shape=None, layout=None, tilize=False):
    """Prepare physical storage offline. tilize packs the final two axes into 16x16 faces."""
    arr, dtype = _host_array(arr, dtype or getattr(shape, "dtype", None))
    if tilize:
      if layout is ROW_MAJOR or shape is not None or arr.ndim < 2 or dtype in dtypes.bfps:
        raise ValueError("tilize requires dense matrices without a physical shape override")
      h, w = arr.shape[-2:]
      shape = (*arr.shape[:-2], (h+15)//16, (w+15)//16, 16, 16)
    s = _storage(arr.shape if shape is None else shape, dtype, layout, AddrSpace.GLOBAL)
    if tilize: s = replace(s, valid=_Matrix((h, w)))
    physical, dt, valid = storage_shape(s.shape, s.dtype), s.dtype, s.valid  # type: ignore[arg-type]
    if valid and dt not in dtypes.bfps:
      logical = s.logical_shape
      if arr.shape != logical: raise ValueError(f"expected a logical array of shape {logical}")
      rank = len(valid.extent)
      if rank == 1:
        arr = np.pad(arr, [(0, 0)] * (arr.ndim - 1) + [(0, prod(physical[-3:]) - logical[-1])])
      else:
        nr, nc = valid.grid(physical)
        h, w = physical[-2:]
        if logical[-2:] != (nr*h, nc*w):
          arr = np.pad(arr, [(0, 0)] * (arr.ndim - 2) + [(0, nr * h - logical[-2]), (0, nc * w - logical[-1])])
        arr = arr.reshape(*logical[:-2], nr, h, nc, w).swapaxes(-3, -2)
      arr = np.ascontiguousarray(arr.reshape(physical))
    if s.nbytes != arr.nbytes:
      raise ValueError(f"from_numpy: array has {arr.nbytes} B, shape {physical} {dt.name} needs {s.nbytes} B")
    return arr.reshape(physical), s

  @classmethod
  def from_numpy(cls, arr:np.ndarray, dtype:DType|None=None, device:int|str|Card=0, *,
                 shape:Shape|None=None, layout=None, tilize:bool=False) -> Tensor:
    if graph := _capture.get():
      return graph.from_numpy(arr, dtype, device, shape=shape, layout=layout, tilize=tilize)
    arr, s = cls.pack_numpy(arr, dtype, shape=shape, layout=layout, tilize=tilize)
    t = cls.empty(s, device=device)
    t.card.copy_host(True, t.mem.addr, arr)
    return t

  @classmethod
  def from_safetensors(cls, file, name:str, *, index=(), **kwargs) -> Tensor:
    """Upload one tensor or slice from a path or an open safe_open(..., framework="np")."""
    if not hasattr(file, "get_slice"):
      from safetensors import safe_open
      with safe_open(str(file), framework="np") as f: return cls.from_safetensors(f, name, index=index, **kwargs)
    src = file.get_slice(name)
    return cls.from_numpy(src[index], **kwargs)

  @staticmethod
  def shard_l1(src, cards, select, *, dtype=None, layout=None, tilize=False):
    """Map (rank, x, y) to leading source indices, () for replicas or None to skip."""
    graph = _capture.get() or CommandGraph()
    out = graph.shard_l1(src, cards, select, dtype=dtype, layout=layout, tilize=tilize)
    if _capture.get() is None and graph.ops: graph.compile(outputs=out).run(wait=True)
    return out

  @classmethod
  def zeros(cls, shape:Shape, dtype:DType|None=None, device:int|str|Card=0, *, layout=None) -> Tensor:
    return cls.empty(_storage(shape, dtype, layout, AddrSpace.GLOBAL), device=device).zero_()

  def zero_(self) -> Tensor:
    if self.space is AddrSpace.LOCAL: raise NotImplementedError("L1 zero_ requires the v4 kernel compiler")
    if not self.is_abstract:
      if graph := _capture.get(): graph.copy(self.mem, bytearray(self.nbytes), nbytes=self.nbytes)
      else: self.card.copy_host(True, self.mem.addr, bytearray(self.nbytes), self.nbytes)
    return self

  def numpy(self, *, worker:int|None=None, raw:bool=False) -> np.ndarray:
    """Read storage bits, selecting one logical worker for persistent L1."""
    if self.mem is None: raise ValueError("cannot read an abstract tensor")
    self.mem.check()
    out = np.empty(storage_shape(self.shape, self.dtype), dtype=_DT_TO_NP[self.dtype])
    if self.space is AddrSpace.LOCAL:
      if type(worker) is not int or not 0 <= worker < len(self.card.workers) or (self.core_mask is not None and not (self.core_mask >> worker & 1)):
        raise ValueError("select a worker that owns this L1 tensor")
      self.card.sync()
      memoryview(out).cast("B")[:] = self.card.at(self.card.workers[worker], self.mem.addr).mv[:self.nbytes]
    else:
      if worker is not None: raise ValueError("worker is only valid for L1")
      self.card.copy_host(False, self.mem.addr, out)
    return out if raw else self.arg_spec().unpack(out)

  def to(self, device:int|str|Card, *, via:str|None=None) -> Tensor:
    dst = Tensor.empty(self.shape, self.dtype, device=device, layout=self.layout)
    cl = cluster._cluster
    g = CommandGraph(cl if cl and self.card in cl.cards and dst.card in cl.cards else None)
    g.copy(dst.mem, self.mem, via=via)
    g.compile().run(wait=True)
    dst.valid = self.valid
    return dst

  def __repr__(self) -> str:
    where = "abstract" if self.mem is None else self.card.name
    tag = f", {self.name!r}" if self.name else ""
    return f"Tensor({self.shape}, {self.dtype.name}, {self.space.name}, {where}{tag})"
