"""Device memory descriptors and live buffers (`Buffer`), layouts (`TILED`, `ROW_MAJOR`), and L1 sharding (`ShardPlan`).

Blackhole Tensix math operates on native 16x16 (or short {1,2,4,8}x16) faces rather than 32x32 tiles.
A `Buffer` without backing device memory is an offline descriptor for tracing/compiling kernels.
"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from enum import Enum
from typing import Any
import ml_dtypes
import numpy as np
from tinybh.arch import FACE_COLS, FACE_ROWS
from tinybh.dtype import AddrSpace, DType, dtypes
from tinybh.helpers import prod
from tinybh.runtime import cluster
from tinybh.runtime.card import Card, Mem, Workers
from tinybh.runtime.cluster import get_card
from tinybh.runtime.graph import CommandGraph, _capture

class Layout(Enum):
  TILED = "tiled"
  ROW_MAJOR = "row_major"

TILED, ROW_MAJOR = Layout

def _norm_face(face:int | tuple[int, int] | None, layout:Layout, dtype:DType) -> tuple[int, int] | None:
  if layout is ROW_MAJOR:
    if face is not None: raise ValueError("ROW_MAJOR buffer cannot have a face shape")
    return None
  f = (16, FACE_COLS) if face is None else (face, FACE_COLS) if type(face) is int else tuple(face)
  if len(f) != 2 or f[0] not in FACE_ROWS or f[1] != FACE_COLS:
    raise ValueError(f"invalid Tensix face {face!r}; expected height in {FACE_ROWS} and width {FACE_COLS}")
  if dtype in dtypes.bfps and f != (16, 16):
    raise ValueError("BFP requires 16x16 faces")
  return f

def split_shape(shape):
  """Translate (..., matrix_height, matrix_width) into a grid of native faces."""
  dims = tuple(shape) if isinstance(shape, (tuple, list)) else (shape,)
  if len(dims) < 2: raise ValueError(f"expected (..., height, width) in elements, got {dims}")
  *prefix, h, w = dims
  if type(h) is not int or h <= 0 or (h not in FACE_ROWS and h % 16):
    raise ValueError(f"unsupported matrix height {h}: expected 1, 2, 4, 8 or a multiple of 16")
  if type(w) is not int or w <= 0 or w % FACE_COLS:
    raise ValueError(f"matrix width {w} must be a positive multiple of {FACE_COLS}")
  rows = min(h, 16)
  grid = (h // rows, w // FACE_COLS)
  match grid:
    case (1, 1): tail = ()
    case (1, n): tail = (n,)
    case _: tail = grid
  return (*prefix, *tail), rows, (h, w)

def element_shape(tiles, face, block):
  if block is None:
    if len(tiles) < 2: return (*tiles, *face)
    return (*tiles[:-2], tiles[-2] * face[0], tiles[-1] * face[1])
  h, w = block
  prefix = tiles[:-2] if h > face[0] else tiles[:-1] if w > FACE_COLS else tiles
  return (*prefix, h, w)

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

Shape = tuple[int, ...] | int | "Buffer"

def _resolve_spec(shape:Shape, dtype=None, layout=None, face=None, space=None) -> Buffer:
  if isinstance(shape, Buffer):
    if dtype not in (None, shape.dtype) or layout not in (None, shape.layout): raise ValueError("dtype or layout conflicts with buffer")
    if face is not None and _norm_face(face, shape.layout, shape.dtype) != shape.face: raise ValueError("face conflicts with buffer")
    if space is AddrSpace.GLOBAL and shape.space is AddrSpace.LOCAL: raise ValueError("expected a DRAM buffer")
    return shape.replace(space=space or shape.space, mem=None)
  dims = (shape,) if isinstance(shape, int) else tuple(shape)
  return Buffer(dims, dtype or dtypes.f32, space or AddrSpace.GLOBAL, layout=layout or TILED, _face=face)

class Buffer:
  __slots__ = ("tiles", "block", "dtype", "space", "name", "layout", "face", "core_mask", "valid", "mem")

  def __init__(self, shape:tuple[int, ...] | int, dtype:DType=dtypes.float32,
               space:AddrSpace=AddrSpace.GLOBAL, name:str="", *, layout:Layout=TILED,
               _face:int | tuple[int, int] | None=None,
               cores:int | None=None, valid:tuple[int, int] | None=None, mem:Mem | None=None, _block=None):
    shp = (shape,) if isinstance(shape, int) else tuple(shape)
    face, self.block = _face, _block
    if layout is TILED and face is None:
      shp, face, self.block = split_shape(shp)
    if not isinstance(dtype, DType): raise TypeError("expected a concrete buffer dtype")
    if any(type(n) is not int or n <= 0 for n in shp):
      raise ValueError(f"invalid buffer shape {shp}")
    if not isinstance(layout, Layout): raise TypeError("expected TILED or ROW_MAJOR")
    f = _norm_face(face, layout, dtype)
    if valid is not None:
      if layout is not TILED or len(shp) < 2 or len(valid) != 2 or any(type(v) is not int or v <= 0 for v in valid):
        raise ValueError(f"invalid valid bounds {valid!r} for {layout.name} shape {shp}")
      if valid[0] > shp[-2] * f[0] or valid[1] > shp[-1] * f[1]:  # type: ignore[index]
        raise ValueError(f"valid {valid} exceeds tiled extent {(shp[-2], shp[-1])} x {f}")
    self.tiles, self.dtype, self.space, self.name = shp, dtype, space, name
    self.layout, self.face, self.core_mask, self.valid, self.mem = layout, f, cores, valid, mem
    if mem is not None:
      if mem.nbytes < self.nbytes or (mem.space != "l1" if space is AddrSpace.LOCAL else mem.space not in ("dram", "pending")):
        raise ValueError("buffer exceeds its backing allocation or uses the wrong address space")
      if mem.space == "l1" and (region := mem.card.l1_allocs.get(id(mem.root))):
        mask = ((1 << len(mem.card.workers)) - 1) if cores is None else cores
        if mask & ~region[2]: raise ValueError("buffer exceeds its backing worker mask")

  @property
  def key(self) -> tuple: return (self.tiles, self.block, self.dtype, self.space, self.layout, self.face, self.core_mask, self.valid)
  @property
  def card(self) -> Card:
    if self.mem is None: raise RuntimeError(f"Buffer {self.name or self.tiles} has no physical Card")
    return self.mem.card
  @property
  def shape(self) -> tuple[int, ...]:
    if self.face is None: return self.tiles
    if self.valid: return (*self.tiles[:-2], *self.valid)
    return element_shape(self.tiles, self.face, self.block)
  @property
  def storage_shape(self) -> tuple[int, ...]: return storage_shape(self.tiles, self.dtype, self.face)  # type: ignore[arg-type]
  @property
  def numel(self) -> int: return int(prod(self.shape))
  @property
  def nbytes(self) -> int: return storage_bytes(self.tiles, self.dtype, self.face)  # type: ignore[arg-type]

  def replace(self, **kw) -> Buffer:
    layout = kw.get("layout", self.layout)
    if "face" in kw: raise TypeError("include height and width in the buffer shape")
    face = None if "shape" in kw or layout is ROW_MAJOR else self.face
    return Buffer(kw.get("shape", kw.get("_tiles", self.tiles)), kw.get("dtype", self.dtype), kw.get("space", self.space),
                  kw.get("name", self.name), layout=layout, _face=face, cores=kw.get("cores", self.core_mask),
                  valid=kw.get("valid", self.valid), mem=kw.get("mem", self.mem), _block=kw.get("_block", self.block if face == self.face else None))

  def unpack(self, raw:np.ndarray) -> np.ndarray:
    """Recover logical values from physical tiled faces (unpadding `valid` if set)."""
    if self.layout is ROW_MAJOR or self.dtype in dtypes.bfps: return raw
    if self.block is not None and not self.valid:
      h, w = self.block
      fh, fw = self.face
      return raw.reshape(*self.shape[:-2], h // fh, w // fw, fh, fw).swapaxes(-3, -2).reshape(self.shape)
    if len(self.tiles) < 2: return raw
    fh, fw = self.face  # type: ignore[misc]
    nr, nc = self.tiles[-2:]  # type: ignore[misc]
    dense = raw.reshape(*self.tiles[:-2], nr, nc, fh, fw).swapaxes(-3, -2).reshape(*self.tiles[:-2], nr * fh, nc * fw)
    return dense[..., :self.valid[0], :self.valid[1]] if self.valid else dense

  def to_tensor(self, slot:int):
    """Build a symbolic tinybh.Tensor matching this Buffer's logical shape & dtype."""
    from tinybh.verify.tg import param
    return param(slot, self.shape, self.dtype)  # type: ignore[arg-type]

  def view(self, *shape:int, dtype:DType | None=None) -> Buffer:
    """Reinterpret the same storage. Matrix dimensions are in elements, as in Buffer()."""
    dt = self.dtype if dtype is None else dtype
    dims = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
    if self.valid:
      if dims == self.shape and dt == self.dtype: return self
      raise ValueError("view changes a padded matrix")
    if dims.count(-1) > 1 or any(d == 0 or d < -1 for d in dims): raise ValueError(f"invalid shape {dims}")
    if -1 in dims:
      if self.layout is TILED and -1 in dims[-2:]: raise ValueError("infer only leading dimensions of tiled views")
      unit = Buffer(tuple(1 if d == -1 else d for d in dims), dt, layout=self.layout).nbytes
      if self.nbytes % unit: raise ValueError(f"cannot view {self.nbytes} B as {dims} {dt}")
      dims = tuple(self.nbytes // unit if d == -1 else d for d in dims)
    out = self.replace(shape=dims, dtype=dt)
    if out.nbytes != self.nbytes: raise ValueError(f"cannot view {self.shape} {self.dtype} as {dims} {dt}")
    return out

  @classmethod
  def empty(cls, shape:Shape, dtype:DType | None=None, device:int | str | Card=0, *, layout=None) -> Buffer:
    s = _resolve_spec(shape, dtype, layout, space=AddrSpace.GLOBAL)
    card = get_card(device)
    if (graph := _capture.get()) is not None: return s.replace(mem=graph.alloc_dram(card, s.nbytes))
    return s.replace(mem=card.alloc_dram(s.nbytes))

  @classmethod
  def l1(cls, shape:Shape, dtype:DType | None=None, device:int | str | Card | None=None, *, layout=None, cores=None) -> Buffer:
    s = _resolve_spec(shape, dtype, layout, space=AddrSpace.LOCAL)
    cores = s.core_mask if cores is None else cores
    if isinstance(cores, Workers):
      if device is not None and get_card(device) is not cores.card:
        raise ValueError("workers belong to a different device")
      device, cores = cores.card, cores.mask
    mem = get_card(0 if device is None else device).alloc_l1(s.nbytes, cores)
    if (scope := _scope.get()) is not None: scope.append(mem)
    return s.replace(cores=cores, mem=mem)

  def free(self):
    if _capture.get() is not None: raise ValueError("cannot free a buffer during graph capture")
    if self.mem is not None: self.mem.free()

  @staticmethod
  def pack_numpy(arr:np.ndarray, dtype=None, *, shape=None, layout=None, face=None, tilize=False) -> tuple[np.ndarray, Buffer]:
    """Pack a host NumPy array into physical storage.
    `tilize=True` zero-pads the last two axes to `(face_h, 16)` tiles and records `valid`."""
    arr, dtype = _host_array(arr, dtype or getattr(shape, "dtype", None))
    valid = None
    if shape is not None and face is not None: raise ValueError("include height and width in shape")
    if tilize:
      if layout is ROW_MAJOR or shape is not None or arr.ndim < 2 or dtype in dtypes.bfps:
        raise ValueError("tilize requires dense matrices without a physical shape override")
      h, w = arr.shape[-2:]
      if face is None and h in FACE_ROWS: face = h
      fh, fw = _norm_face(face, TILED, dtype)  # type: ignore[misc]
      nr, nc = (h + fh - 1) // fh, (w + fw - 1) // fw
      shape, layout, face = (*arr.shape[:-2], nr, nc), TILED, (fh, fw)
      if (h, w) == (nr * fh, nc * fw) and fh == min(h, 16):
        shape, face = arr.shape, None
      if (h, w) != (nr * fh, nc * fw):
        valid = (h, w)
        arr = np.pad(arr, [(0, 0)] * (arr.ndim - 2) + [(0, nr * fh - h), (0, nc * fw - w)])
      arr = np.ascontiguousarray(arr.reshape(*arr.shape[:-2], nr, fh, nc, fw).swapaxes(-3, -2))
    elif layout is TILED and shape is None:
      if arr.ndim < 2: raise ValueError("TILED array requires trailing face dimensions")
      if dtype in dtypes.bfps:
        want = (17 if dtype is dtypes.bfp8 else 9, 16)
        if arr.shape[-2:] != want: raise ValueError(f"expected trailing {want} for {dtype.name}")
        shape, face = (*arr.shape[:-2], 16, 16), None
      else:
        f = _norm_face(face if face is not None else arr.shape[-2:], TILED, dtype)
        if arr.shape[-2:] != f: raise ValueError(f"expected trailing face {f}, got {arr.shape[-2:]}")
        shape, face = arr.shape, None
    elif layout is None and shape is None and face is None:
      layout = ROW_MAJOR
    s = _resolve_spec(arr.shape if shape is None else shape, dtype, layout, face, AddrSpace.GLOBAL)
    if valid: s = s.replace(valid=valid)
    physical = s.storage_shape
    if s.nbytes != arr.nbytes: raise ValueError(f"from_numpy: array has {arr.nbytes} B, shape {physical} {s.dtype} needs {s.nbytes} B")
    return arr.reshape(physical), s

  @classmethod
  def from_numpy(cls, arr:np.ndarray, dtype:DType | None=None, device:int | str | Card=0, *,
                 shape:Shape | None=None, layout=None, face=None, tilize:bool=False,
                 l1:bool=False, cores=None) -> Buffer:
    """Upload a NumPy array to device DRAM (default) or worker L1 (`l1=True` or `cores=...`).

    With `tilize=True`, pads the trailing `(H, W)` axes to native 16x16 (or short) faces.
    With `l1=True` / `cores=...`, replicates the array into each selected worker's L1 SRAM.
    """
    if l1 or cores is not None:
      if shape is not None: raise ValueError("cannot combine shape override with l1=True")
      card = cores.card if isinstance(cores, Workers) else get_card(device)
      if cores is None:
        sel = "replicate"
      elif isinstance(cores, Workers):
        if device not in (0, card): raise ValueError("workers belong to a different device")
        mask = cores.mask
        sel = lambda r, x, y, m=mask, rows=card.grid.rows: () if (m >> (x * rows + y) & 1) else None
      elif type(cores) is int and 0 < cores <= len(card.workers):
        sel = lambda r, x, y, n=cores, rows=card.grid.rows: () if x * rows + y < n else None
      else:
        raise ValueError(f"invalid cores selection {cores!r}")
      return cls.shard_l1(arr, card, sel, dtype=dtype, layout=layout, face=face, tilize=tilize)
    arr, s = cls.pack_numpy(arr, dtype, shape=shape, layout=layout, face=face, tilize=tilize)
    t = cls.empty(s, device=device)
    if graph := _capture.get(): graph.copy(t.mem, memoryview(arr.tobytes()))
    else: t.card.copy_host(True, t.mem.addr, arr)
    return t

  @classmethod
  def from_safetensors(cls, file, name:str, *, index=(), **kwargs) -> Buffer:
    """Upload a safetensors tensor (or slice via `index=`) using `Buffer.from_numpy`."""
    if not hasattr(file, "get_slice"):
      from safetensors import safe_open
      with safe_open(str(file), framework="np") as f: return cls.from_safetensors(f, name, index=index, **kwargs)
    return cls.from_numpy(file.get_slice(name)[index], **kwargs)

  @staticmethod
  def shard_l1(src, cards=None, select=None, *, dtype=None, layout=None, face=None, tilize=False):
    """Scatter a NumPy array, safetensors slice, or DRAM Buffer into persistent worker L1.

    - `cards`: a single card (`0`, `dev`) returns one `Buffer | None`; a sequence (`[c0, c1]`) returns a tuple.
      Defaults to `src.card` for a DRAM `Buffer`, or `0` otherwise.
    - `select`: `None` shards axis 0 by worker ID (`cid < shape[0]`), `"replicate"` copies the full tensor
      to every worker, or pass `lambda rank, x, y: key | () | None`.
    """
    graph = _capture.get() or CommandGraph()
    out = graph.shard_l1(src, cards, select, dtype=dtype, layout=layout, face=face, tilize=tilize)
    if _capture.get() is None and graph.ops: graph.compile().run(wait=True)
    return out

  @classmethod
  def zeros(cls, shape:Shape, dtype:DType | None=None, device:int | str | Card=0, *, layout=None) -> Buffer:
    """Allocate a zero-initialized DRAM Buffer."""
    return cls.empty(_resolve_spec(shape, dtype, layout, space=AddrSpace.GLOBAL), device=device).zero_()

  def zero_(self) -> Buffer:
    """Fill this Buffer's device storage with zeros in place."""
    if self.mem is None: return self
    if self.space is AddrSpace.LOCAL:
      if _capture.get() is not None: raise ValueError("cannot zero_ an L1 buffer during graph capture")
      self.mem.check()
      self.card.sync()
      zeros = bytes(self.nbytes)
      for cid, w in enumerate(self.card.workers):
        if self.core_mask is None or (self.core_mask >> cid & 1):
          self.card.at(w, self.mem.addr).mv[:self.nbytes] = zeros
      return self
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
    tag = f", {self.name!r}" if self.name else ""
    return f"Buffer({self.shape}, {self.dtype}, {self.space.name}, {where}{tag})"
