"""Blackhole storage descriptor and live DRAM/L1 Buffer, ShardPlan, and host packing."""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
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

Shape = tuple[int | str, ...] | int | "Buffer"

def _resolve_spec(shape:Shape, dtype=None, layout=None, space=None) -> Buffer:
  if isinstance(shape, Buffer):
    if dtype not in (None, shape.dtype) or layout not in (None, shape.layout): raise ValueError("dtype or layout conflicts with buffer")
    if space is AddrSpace.GLOBAL and shape.space is AddrSpace.LOCAL: raise ValueError("expected a DRAM buffer")
    return shape.replace(space=space or shape.space, mem=None).concrete({})
  dims = (shape,) if isinstance(shape, int) else tuple(shape)
  return Buffer(dims, dtype or dtypes.f32, space or AddrSpace.GLOBAL, layout=layout or TILED).concrete({})

class Buffer:
  """Blackhole storage layout/type (mem=None offline or in kernel signatures; mem=Mem when allocated on a Card)."""
  __slots__ = ("shape", "dtype", "space", "name", "layout", "core_mask", "valid", "mutable", "mem")

  def __init__(self, shape:tuple[int | str, ...] | int, dtype:DType | DTypeUnion=dtypes.float32,
               space:AddrSpace=AddrSpace.GLOBAL, name:str="", *, layout:Layout=TILED,
               cores:int | None=None, valid:tuple[int, int] | None=None, mutable:bool=False, mem:Mem | None=None):
    shp = (shape,) if isinstance(shape, int) else tuple(shape)
    if not shp or any(type(n) not in (int, str) or (type(n) is int and n <= 0) for n in shp):
      raise ValueError(f"invalid buffer shape {shp}")
    if not isinstance(layout, Layout): raise TypeError("expected TILED or ROW_MAJOR")
    self.shape, self.dtype, self.space, self.name = shp, dtype, space, name
    self.layout, self.core_mask, self.valid, self.mutable, self.mem = layout, cores, valid, mutable, mem
    if mem is not None:
      if any(type(n) is not int for n in shp) or isinstance(dtype, DTypeUnion):
        raise ValueError("live Buffer requires concrete shape and dtype")
      if mem.nbytes < self.nbytes or mem.space != ("l1" if space is AddrSpace.LOCAL else "dram"):
        raise ValueError("buffer exceeds its backing allocation or uses the wrong address space")
      if mem.space == "l1" and (region := mem.card.l1_allocs.get(id(mem.root))):
        mask = ((1 << len(mem.card.workers)) - 1) if cores is None else cores
        if mask & ~region[2]: raise ValueError("buffer exceeds its backing worker mask")

  @property
  def key(self) -> tuple: return (self.shape, self.dtype, self.space, self.layout, self.core_mask, self.valid, self.mutable)
  @property
  def card(self) -> Card:
    if self.mem is None: raise RuntimeError(f"offline Buffer {self.name or self.shape} has no physical Card")
    return self.mem.card
  @property
  def numel(self) -> int: return int(prod(self.shape))  # type: ignore[arg-type]
  @property
  def nbytes(self) -> int: return storage_bytes(self.shape, self.dtype)  # type: ignore[arg-type]
  @property
  def tiles(self) -> tuple[int | str, ...]: return self.shape[:-2] if self.layout is TILED else self.shape
  @property
  def face(self) -> tuple[int | str, ...] | None: return self.shape[-2:] if self.layout is TILED else None
  @property
  def logical_shape(self) -> tuple[int, ...]: return (*self.shape[:-4], *self.valid) if self.valid else self.shape  # type: ignore[return-value]

  def replace(self, **kw) -> Buffer:
    return Buffer(kw.get("shape", self.shape), kw.get("dtype", self.dtype), kw.get("space", self.space),
                  kw.get("name", self.name), layout=kw.get("layout", self.layout), cores=kw.get("cores", self.core_mask),
                  valid=kw.get("valid", self.valid), mutable=kw.get("mutable", self.mutable), mem=kw.get("mem", self.mem))

  def concrete(self, dims:dict[str, int]) -> Buffer:
    if isinstance(self.dtype, DTypeUnion): raise TypeError(f"provide a concrete buffer to specialize {self.dtype}")
    shape = tuple(dims.get(d, d) if isinstance(d, str) else d for d in self.shape)
    if any(type(d) is not int or d < 1 for d in shape): raise ValueError(f"unbound or invalid dimension in {shape}")
    return self.replace(shape=shape)

  def unpack(self, raw:np.ndarray) -> np.ndarray:
    """Recover logical values from physical 16x16 faces without a device."""
    if not self.valid or self.dtype in dtypes.bfps: return raw
    nr, nc, h, w = self.shape[-4:]  # type: ignore[misc]
    dense = raw.reshape(*self.shape[:-4], nr, nc, h, w).swapaxes(-3, -2).reshape(*self.shape[:-4], nr * h, nc * w)
    return dense[..., :self.valid[0], :self.valid[1]]

  def to_tensor(self, slot:int):
    """Build a symbolic tinybh.Tensor (tinygrad) matching this Buffer's logical shape & dtype."""
    from tinybh.verify.tg import param
    return param(slot, self.logical_shape, self.dtype)  # type: ignore[arg-type]

  def view(self, *shape:int, dtype:DType | None=None) -> Buffer:
    dt = self.dtype if dtype is None else dtype
    shp = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
    if shp.count(-1) > 1 or any(d == 0 or d < -1 for d in shp): raise ValueError(f"invalid shape {shp}")
    if -1 in shp:
      known = storage_bytes(tuple(1 if d == -1 else d for d in shp), dt)  # type: ignore[arg-type]
      if self.nbytes % known != 0: raise ValueError(f"cannot view {self.nbytes} B as {shp} {dt.name}")  # type: ignore[union-attr]
      shp = tuple(self.nbytes // known if d == -1 else int(d) for d in shp)
    else: shp = tuple(int(d) for d in shp)
    if storage_bytes(shp, dt) != self.nbytes: raise ValueError(f"cannot view {self.shape} {self.dtype} as {shp} {dt}")  # type: ignore[arg-type]
    if self.valid and (dt is not self.dtype or self.shape != shp): raise ValueError("view changes a padded face")
    return self.replace(shape=shp, dtype=dt)

  @classmethod
  def empty(cls, shape:Shape, dtype:DType | None=None, device:int | str | Card=0, *, layout=None) -> Buffer:
    s = _resolve_spec(shape, dtype, layout, AddrSpace.GLOBAL)
    return s.replace(mem=get_card(device).alloc_dram(s.nbytes))

  @classmethod
  def l1(cls, shape:Shape, dtype:DType | None=None, device:int | str | Card=0, *, layout=None, cores=None) -> Buffer:
    s = _resolve_spec(shape, dtype, layout, AddrSpace.LOCAL)
    cores = s.core_mask if cores is None else cores
    mem = get_card(device).alloc_l1(s.nbytes, cores)
    if (scope := _scope.get()) is not None: scope.append(mem)
    return s.replace(cores=cores, mem=mem)

  def free(self):
    if _capture.get() is not None: raise ValueError("cannot free a buffer during graph capture")
    if self.mem is not None: self.mem.free()

  @staticmethod
  def pack_numpy(arr:np.ndarray, dtype=None, *, shape=None, layout=None, tilize=False) -> tuple[np.ndarray, Buffer]:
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
    s = _resolve_spec(arr.shape if shape is None else shape, dtype, layout, AddrSpace.GLOBAL)
    if valid: s = s.replace(valid=valid)
    physical = storage_shape(s.shape, s.dtype)  # type: ignore[arg-type]
    if s.nbytes != arr.nbytes: raise ValueError(f"from_numpy: array has {arr.nbytes} B, shape {physical} {s.dtype} needs {s.nbytes} B")
    return arr.reshape(physical), s

  @classmethod
  def from_numpy(cls, arr:np.ndarray, dtype:DType | None=None, device:int | str | Card=0, *,
                 shape:Shape | None=None, layout=None, tilize:bool=False) -> Buffer:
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
  def zeros(cls, shape:Shape, dtype:DType | None=None, device:int | str | Card=0, *, layout=None) -> Buffer:
    return cls.empty(_resolve_spec(shape, dtype, layout, AddrSpace.GLOBAL), device=device).zero_()

  def zero_(self) -> Buffer:
    if self.space is AddrSpace.LOCAL: raise NotImplementedError("L1 zero_ requires the v4 kernel compiler")
    if self.mem is not None:
      if graph := _capture.get(): graph.copy(self.mem, bytearray(self.nbytes), nbytes=self.nbytes)
      else: self.card.copy_host(True, self.mem.addr, bytearray(self.nbytes), self.nbytes)
    return self

  def numpy(self, *, worker:int | None=None, raw:bool=False) -> np.ndarray:
    """Read storage bits, selecting one logical worker for persistent L1."""
    if self.mem is None: raise ValueError("cannot read an offline Buffer")
    self.mem.check()
    out = np.empty(storage_shape(self.shape, self.dtype), dtype=_DT_TO_NP[self.dtype])  # type: ignore[arg-type,index]
    if self.space is AddrSpace.LOCAL:
      if type(worker) is not int or not 0 <= worker < len(self.card.workers) or (self.core_mask is not None and not (self.core_mask >> worker & 1)):
        raise ValueError("select a worker that owns this L1 buffer")
      self.card.sync()
      memoryview(out).cast("B")[:] = self.card.at(self.card.workers[worker], self.mem.addr).mv[:self.nbytes]
    else:
      if worker is not None: raise ValueError("worker is only valid for L1")
      self.card.copy_host(False, self.mem.addr, out)
    return out if raw else self.unpack(out)

  def to(self, device:int | str | Card, *, via:str | None=None) -> Buffer:
    dst = Buffer.empty(self.replace(mem=None), device=device)
    cl = cluster._cluster
    graph = _capture.get() or CommandGraph(cl if cl and self.card in cl.cards and dst.card in cl.cards else None)
    graph.copy(dst.mem, self.mem, via=via)
    if _capture.get() is None: graph.compile().run(wait=True)
    return dst

  def __repr__(self) -> str:
    where = "offline" if self.mem is None else self.card.name
    tag = f", {self.name!r}" if self.name else ""
    return f"Buffer({self.shape}, {self.dtype}, {self.space.name}, {where}{tag})"
