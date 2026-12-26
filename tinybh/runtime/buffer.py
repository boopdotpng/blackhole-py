"""Blackhole storage descriptor and live DRAM/L1 Buffer, ShardPlan, and host packing."""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from typing import Any
import ml_dtypes
import numpy as np
from tinybh.arch import FACE_COLS, FACE_ROWS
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

def _norm_face(face:int | tuple[int, int] | None, layout:Layout, dtype:DType | DTypeUnion) -> tuple[int, int] | None:
  if layout is ROW_MAJOR:
    if face is not None: raise ValueError("ROW_MAJOR buffer cannot have a face shape")
    return None
  f = (16, FACE_COLS) if face is None else (face, FACE_COLS) if type(face) is int else tuple(face)
  if len(f) != 2 or f[0] not in FACE_ROWS or f[1] != FACE_COLS:
    raise ValueError(f"invalid Tensix face {face!r}; expected height in {FACE_ROWS} and width {FACE_COLS}")
  if isinstance(dtype, DType) and dtype in dtypes.bfps and f != (16, 16):
    raise ValueError("BFP requires 16x16 faces")
  return f

def storage_shape(shape:tuple[int, ...], dtype:DType, face:tuple[int, int] | None=None) -> tuple[int, ...]:
  if face is None:
    if dtype in dtypes.bfps: raise ValueError("BFP requires TILED 16x16 faces")
    return shape
  if dtype in dtypes.bfps:
    if face != (16, 16): raise ValueError("BFP requires 16x16 faces")
    return (*shape, 17 if dtype is dtypes.bfp8 else 9, 16)
  return (*shape, *face)

def storage_bytes(shape:tuple[int, ...], dtype:DType, face:tuple[int, int] | None=None) -> int:
  return int(prod(storage_shape(shape, dtype, face))) * dtype.itemsize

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

def _resolve_spec(shape:Shape, dtype=None, layout=None, face=None, space=None) -> Buffer:
  if isinstance(shape, Buffer):
    if dtype not in (None, shape.dtype) or layout not in (None, shape.layout): raise ValueError("dtype or layout conflicts with buffer")
    if face is not None and _norm_face(face, shape.layout, shape.dtype) != shape.face: raise ValueError("face conflicts with buffer")
    if space is AddrSpace.GLOBAL and shape.space is AddrSpace.LOCAL: raise ValueError("expected a DRAM buffer")
    return shape.replace(space=space or shape.space, mem=None).concrete({})
  dims = (shape,) if isinstance(shape, int) else tuple(shape)
  return Buffer(dims, dtype or dtypes.f32, space or AddrSpace.GLOBAL, layout=layout or TILED, face=face).concrete({})

class Buffer:
  """Blackhole storage descriptor and live DRAM/L1 allocation.
  TILED buffers always specify `shape` in tiles with `face=(h, 16)` (`h` in 1,2,4,8,16); ROW_MAJOR uses element shape."""
  __slots__ = ("shape", "dtype", "space", "name", "layout", "face", "core_mask", "valid", "mem")

  def __init__(self, shape:tuple[int | str, ...] | int, dtype:DType | DTypeUnion=dtypes.float32,
               space:AddrSpace=AddrSpace.GLOBAL, name:str="", *, layout:Layout=TILED,
               face:int | tuple[int, int] | None=None,
               cores:int | None=None, valid:tuple[int, int] | None=None, mem:Mem | None=None):
    shp = (shape,) if isinstance(shape, int) else tuple(shape)
    if not shp or any(type(n) not in (int, str) or (type(n) is int and n <= 0) for n in shp):
      raise ValueError(f"invalid buffer shape {shp}")
    if not isinstance(layout, Layout): raise TypeError("expected TILED or ROW_MAJOR")
    f = _norm_face(face, layout, dtype)
    if valid is not None:
      if layout is not TILED or len(shp) < 2 or len(valid) != 2 or any(type(v) is not int or v <= 0 for v in valid):
        raise ValueError(f"invalid valid bounds {valid!r} for {layout.name} shape {shp}")
      if type(shp[-2]) is int and valid[0] > shp[-2] * f[0] or type(shp[-1]) is int and valid[1] > shp[-1] * f[1]:  # type: ignore[index]
        raise ValueError(f"valid {valid} exceeds tiled extent {(shp[-2], shp[-1])} x {f}")
    self.shape, self.dtype, self.space, self.name = shp, dtype, space, name
    self.layout, self.face, self.core_mask, self.valid, self.mem = layout, f, cores, valid, mem
    if mem is not None:
      if any(type(n) is not int for n in shp) or isinstance(dtype, DTypeUnion):
        raise ValueError("live Buffer requires concrete shape and dtype")
      if mem.nbytes < self.nbytes or (mem.space != "l1" if space is AddrSpace.LOCAL else mem.space not in ("dram", "pending")):
        raise ValueError("buffer exceeds its backing allocation or uses the wrong address space")
      if mem.space == "l1" and (region := mem.card.l1_allocs.get(id(mem.root))):
        mask = ((1 << len(mem.card.workers)) - 1) if cores is None else cores
        if mask & ~region[2]: raise ValueError("buffer exceeds its backing worker mask")

  @property
  def key(self) -> tuple: return (self.shape, self.dtype, self.space, self.layout, self.face, self.core_mask, self.valid)
  @property
  def card(self) -> Card:
    if self.mem is None: raise RuntimeError(f"Buffer {self.name or self.shape} has no physical Card")
    return self.mem.card
  @property
  def tiles(self) -> tuple[int | str, ...]: return self.shape
  @property
  def storage_shape(self) -> tuple[int, ...]: return storage_shape(self.shape, self.dtype, self.face)  # type: ignore[arg-type]
  @property
  def numel(self) -> int: return int(prod(self.logical_shape))
  @property
  def nbytes(self) -> int: return storage_bytes(self.shape, self.dtype, self.face)  # type: ignore[arg-type]
  @property
  def logical_shape(self) -> tuple[int, ...]:
    if self.layout is ROW_MAJOR: return self.shape  # type: ignore[return-value]
    if self.valid is not None: return (*self.shape[:-2], *self.valid)  # type: ignore[return-value]
    fh, fw = self.face  # type: ignore[misc]
    return (*self.shape[:-2], self.shape[-2] * fh, self.shape[-1] * fw) if len(self.shape) >= 2 else (*self.shape, fh, fw)  # type: ignore[operator,return-value]

  def replace(self, **kw) -> Buffer:
    layout = kw.get("layout", self.layout)
    face = kw["face"] if "face" in kw else (None if layout is ROW_MAJOR else self.face)
    return Buffer(kw.get("shape", self.shape), kw.get("dtype", self.dtype), kw.get("space", self.space),
                  kw.get("name", self.name), layout=layout, face=face, cores=kw.get("cores", self.core_mask),
                  valid=kw.get("valid", self.valid), mem=kw.get("mem", self.mem))

  def concrete(self, dims:dict[str, int]) -> Buffer:
    if isinstance(self.dtype, DTypeUnion): raise TypeError(f"provide a concrete buffer to specialize {self.dtype}")
    shape = tuple(dims.get(d, d) if isinstance(d, str) else d for d in self.shape)
    if any(type(d) is not int or d < 1 for d in shape): raise ValueError(f"unbound or invalid dimension in {shape}")
    return self.replace(shape=shape)

  def unpack(self, raw:np.ndarray) -> np.ndarray:
    """Recover logical values from physical tiled faces (unpadding `valid` if set)."""
    if self.layout is ROW_MAJOR or len(self.shape) < 2 or self.dtype in dtypes.bfps: return raw
    fh, fw = self.face  # type: ignore[misc]
    nr, nc = self.shape[-2:]  # type: ignore[misc]
    dense = raw.reshape(*self.shape[:-2], nr, nc, fh, fw).swapaxes(-3, -2).reshape(*self.shape[:-2], nr * fh, nc * fw)
    return dense[..., :self.valid[0], :self.valid[1]] if self.valid else dense

  def to_tensor(self, slot:int):
    """Build a symbolic tinybh.Tensor matching this Buffer's logical shape & dtype."""
    from tinybh.verify.tg import param
    return param(slot, self.logical_shape, self.dtype)  # type: ignore[arg-type]

  def view(self, *shape:int, dtype:DType | None=None, face:int | tuple[int, int] | None=None) -> Buffer:
    dt = self.dtype if dtype is None else dtype
    f = self.face if face is None else _norm_face(face, self.layout, dt)
    shp = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
    if shp.count(-1) > 1 or any(d == 0 or d < -1 for d in shp): raise ValueError(f"invalid shape {shp}")
    if -1 in shp:
      known = storage_bytes(tuple(1 if d == -1 else d for d in shp), dt, f)  # type: ignore[arg-type]
      if self.nbytes % known != 0: raise ValueError(f"cannot view {self.nbytes} B as {shp} {dt.name}")  # type: ignore[union-attr]
      shp = tuple(self.nbytes // known if d == -1 else int(d) for d in shp)
    else: shp = tuple(int(d) for d in shp)
    if storage_bytes(shp, dt, f) != self.nbytes: raise ValueError(f"cannot view {self.shape} {self.dtype} as {shp} {dt}")  # type: ignore[arg-type]
    if self.valid and (dt is not self.dtype or self.shape != shp or f != self.face): raise ValueError("view changes a padded face")
    return self.replace(shape=shp, dtype=dt, face=f)

  @classmethod
  def empty(cls, shape:Shape, dtype:DType | None=None, device:int | str | Card=0, *, layout=None, face=None) -> Buffer:
    s = _resolve_spec(shape, dtype, layout, face, AddrSpace.GLOBAL)
    card = get_card(device)
    if (graph := _capture.get()) is not None: return s.replace(mem=graph.alloc_dram(card, s.nbytes))
    return s.replace(mem=card.alloc_dram(s.nbytes))

  @classmethod
  def l1(cls, shape:Shape, dtype:DType | None=None, device:int | str | Card=0, *, layout=None, face=None, cores=None) -> Buffer:
    s = _resolve_spec(shape, dtype, layout, face, AddrSpace.LOCAL)
    cores = s.core_mask if cores is None else cores
    mem = get_card(device).alloc_l1(s.nbytes, cores)
    if (scope := _scope.get()) is not None: scope.append(mem)
    return s.replace(cores=cores, mem=mem)

  def free(self):
    if _capture.get() is not None: raise ValueError("cannot free a buffer during graph capture")
    if self.mem is not None: self.mem.free()

  @staticmethod
  def pack_numpy(arr:np.ndarray, dtype=None, *, shape=None, layout=None, face=None, tilize=False) -> tuple[np.ndarray, Buffer]:
    """Pack a host NumPy array into physical storage.
    `tilize=True` (or specifying `face`) zero-pads the last two axes to `(face_h, 16)` tiles and records `valid`."""
    arr, dtype = _host_array(arr, dtype or getattr(shape, "dtype", None))
    valid = None
    if tilize:
      if layout is ROW_MAJOR or shape is not None or arr.ndim < 2 or dtype in dtypes.bfps:
        raise ValueError("tilize requires dense matrices without a physical shape override")
      fh, fw = _norm_face(face, TILED, dtype)  # type: ignore[misc]
      h, w = arr.shape[-2:]
      nr, nc = (h + fh - 1) // fh, (w + fw - 1) // fw
      shape, layout, face = (*arr.shape[:-2], nr, nc), TILED, (fh, fw)
      if (h, w) != (nr * fh, nc * fw):
        valid = (h, w)
        arr = np.pad(arr, [(0, 0)] * (arr.ndim - 2) + [(0, nr * fh - h), (0, nc * fw - w)])
      arr = np.ascontiguousarray(arr.reshape(*arr.shape[:-2], nr, fh, nc, fw).swapaxes(-3, -2))
    elif layout is TILED and shape is None:
      if arr.ndim < 2: raise ValueError("TILED array requires trailing face dimensions")
      if dtype in dtypes.bfps:
        want = (17 if dtype is dtypes.bfp8 else 9, 16)
        if arr.shape[-2:] != want: raise ValueError(f"expected trailing {want} for {dtype.name}")
        shape, face = arr.shape[:-2] or (1,), (16, 16)
      else:
        f = _norm_face(face if face is not None else arr.shape[-2:], TILED, dtype)
        if arr.shape[-2:] != f: raise ValueError(f"expected trailing face {f}, got {arr.shape[-2:]}")
        shape, face = arr.shape[:-2] or (1,), f
    elif layout is None and shape is None and face is None:
      layout = ROW_MAJOR
    s = _resolve_spec(arr.shape if shape is None else shape, dtype, layout, face, AddrSpace.GLOBAL)
    if valid: s = s.replace(valid=valid)
    physical = s.storage_shape
    if s.nbytes != arr.nbytes: raise ValueError(f"from_numpy: array has {arr.nbytes} B, shape {physical} {s.dtype} needs {s.nbytes} B")
    return arr.reshape(physical), s

  @classmethod
  def from_numpy(cls, arr:np.ndarray, dtype:DType | None=None, device:int | str | Card=0, *,
                 shape:Shape | None=None, layout=None, face=None, tilize:bool=False) -> Buffer:
    arr, s = cls.pack_numpy(arr, dtype, shape=shape, layout=layout, face=face, tilize=tilize)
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
  def shard_l1(src, cards, select, *, dtype=None, layout=None, face=None, tilize=False):
    graph = _capture.get() or CommandGraph()
    out = graph.shard_l1(src, cards, select, dtype=dtype, layout=layout, face=face, tilize=tilize)
    if _capture.get() is None and graph.ops: graph.compile().run(wait=True)
    return out

  @classmethod
  def zeros(cls, shape:Shape, dtype:DType | None=None, device:int | str | Card=0, *, layout=None, face=None) -> Buffer:
    return cls.empty(_resolve_spec(shape, dtype, layout, face, AddrSpace.GLOBAL), device=device).zero_()

  def zero_(self) -> Buffer:
    if self.space is AddrSpace.LOCAL: raise NotImplementedError("L1 zero_ requires the v4 compiler")
    if self.mem is not None:
      if graph := _capture.get(): graph.copy(self.mem, bytearray(self.nbytes), nbytes=self.nbytes)
      else: self.card.copy_host(True, self.mem.addr, bytearray(self.nbytes), self.nbytes)
    return self

  def numpy(self, *, worker:int | None=None, raw:bool=False) -> np.ndarray:
    """Read storage bits, selecting one logical worker for persistent L1."""
    if self.mem is None: raise ValueError("cannot read a Buffer without device memory")
    self.mem.check()
    out = np.empty(self.storage_shape, dtype=_DT_TO_NP[self.dtype])  # type: ignore[index]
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
    where = "descriptor" if self.mem is None else self.card.name
    face = f", face={self.face[0]}" if self.face not in (None, (16, 16)) else ""
    tag = f", {self.name!r}" if self.name else ""
    return f"Buffer({self.shape}, {self.dtype}, {self.space.name}, {where}{face}{tag})"
