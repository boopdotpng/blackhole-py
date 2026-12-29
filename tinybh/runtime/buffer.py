"""Device memory descriptors and live buffers (`Buffer`), layouts (`TILED`, `ROW_MAJOR`), and L1 sharding (`ShardPlan`)."""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Sequence, TypeAlias
import ml_dtypes
import numpy as np
from tinybh.runtime.abi import FACE_COLS, FACE_ROWS
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinybh.helpers import prod
from tinybh.runtime.card import Card, Mem, Workers
from tinybh.runtime.cluster import get_card
from tinybh.runtime.graph import Queue, _capture

class Layout(Enum):
  """Physical memory layout of a `Buffer` (`TILED` 16-column Tensix faces or `ROW_MAJOR` contiguous rows)."""
  TILED = "tiled"
  ROW_MAJOR = "row_major"

TILED, ROW_MAJOR = Layout

def _norm_face(face:int | tuple[int, int] | None, layout:Layout, dtype:DType) -> tuple[int, int] | None:
  if layout is ROW_MAJOR:
    if face is not None: raise ValueError("ROW_MAJOR buffer cannot have a face shape")
    if dtype in dtypes.bfps: raise ValueError("BFP requires TILED 16x16 faces")
    return None
  if face is None: f: tuple[int, ...] = (16, FACE_COLS)
  elif isinstance(face, int):
    if type(face) is not int: raise ValueError(f"invalid Tensix face {face!r}; expected height in {FACE_ROWS} and width {FACE_COLS}")
    f = (face, FACE_COLS)
  else: f = tuple(face)
  if len(f) != 2 or f[0] not in FACE_ROWS or f[1] != FACE_COLS:
    raise ValueError(f"invalid Tensix face {face!r}; expected height in {FACE_ROWS} and width {FACE_COLS}")
  if dtype in dtypes.bfps and f != (16, 16): raise ValueError("BFP requires 16x16 faces")
  return (f[0], f[1])

def split_shape(shape):
  """Translate (..., matrix_height, matrix_width) (or 1D `(width,)` -> `(1, width)`) into a grid of native faces."""
  dims = tuple(shape) if isinstance(shape, (tuple, list)) else (shape,)
  if len(dims) == 1: dims = (1, dims[0])
  if len(dims) < 2: raise ValueError(f"expected (..., height, width) in elements, got {dims}")
  *prefix, h, w = dims
  if type(h) is not int or h <= 0 or (h not in FACE_ROWS and h % 16):
    raise ValueError(f"unsupported matrix height {h}: expected 1, 2, 4, 8 or a multiple of 16")
  if type(w) is not int or w <= 0 or w % FACE_COLS: raise ValueError(f"matrix width {w} must be a positive multiple of {FACE_COLS}")
  rows = min(h, 16)
  grid = (h // rows, w // FACE_COLS)
  tail = () if grid == (1, 1) else (grid[1],) if grid[0] == 1 else grid
  return (*prefix, *tail), rows, (h, w)

def element_shape(tiles, face, block):
  """Compute the dense logical element shape from a tiled grid `tiles`, `face` `(H, W)`, and optional `block`."""
  if block is None: return (*tiles, *face) if len(tiles) < 2 else (*tiles[:-2], tiles[-2] * face[0], tiles[-1] * face[1])
  h, w = block
  return (*(tiles[:-2] if h > face[0] else tiles[:-1] if w > FACE_COLS else tiles), h, w)

_NP_TO_DT = {np.dtype(dt.fmt).type: dt for dt in (dtypes.bool, *dtypes.ints, dtypes.f16, dtypes.f32, dtypes.f64)}
_DT_TO_NP = {dt: npdt for npdt, dt in _NP_TO_DT.items()} | dict.fromkeys(dtypes.bfps + dtypes.fp8s, np.uint8) | {dtypes.bf16: np.uint16}
_ML_FLOAT = {dtypes.bf16: ml_dtypes.bfloat16, dtypes.fp8e4m3: ml_dtypes.float8_e4m3fn}
_ML_TO_DT = {np.dtype(v): k for k, v in _ML_FLOAT.items()}

def _bfp_group(block, group:int | None=None) -> int:
  if group is not None: return group
  if block is not None and 1 <= (faces := (block[0] // 16) * (block[1] // 16)) <= 4: return faces
  return 1

def _pack_bfp(faces:np.ndarray, dt:DType, group:int) -> np.ndarray:
  mag_bits, out_rows = (7, 17) if dt is dtypes.bfp8 else (3, 9)
  prefix = faces.shape[:-2]
  nfaces = int(prod(prefix)) if prefix else 1
  if group < 1 or nfaces % group: raise ValueError(f"BFP group={group} does not divide {nfaces} faces")
  f = np.ascontiguousarray(faces, dtype=np.float32).reshape(nfaces // group, group, 16, 16)
  bits = f.view(np.uint32)
  sign, exp, mant = ((bits >> 31) & 1).astype(np.uint8), ((bits >> 23) & 0xFF).astype(np.int32), (bits & 0x7FFFFF).astype(np.int32)
  is_nz = (exp > 0) & (exp < 0xFF)
  eff_exp = np.where(is_nz, exp, 0)
  se = eff_exp.max(axis=-1, keepdims=True)
  shift = np.clip(se - eff_exp, 0, 24)
  rshift = (24 - mag_bits) + shift
  sig = np.where(is_nz & (shift <= mag_bits), (1 << 23) | mant, 0)
  half = np.where(rshift > 0, np.left_shift(1, np.minimum(rshift - 1, 30)), 0)
  mag = np.minimum(np.where(sig > 0, (sig + half) >> np.minimum(rshift, 30), 0), (1 << mag_bits) - 1).astype(np.uint8)
  if mag_bits == 7: m_bytes = np.where(mag == 0, 0, (sign << 7) | mag).astype(np.uint8)
  else:
    nib = np.where(mag == 0, 0, (sign << 3) | mag).astype(np.uint8)
    m_bytes = (nib[..., 0::2] | (nib[..., 1::2] << 4)).astype(np.uint8)
  exps = se[..., 0].astype(np.uint8).reshape(nfaces // group, group * 16)
  return np.ascontiguousarray(np.concatenate([exps, m_bytes.reshape(nfaces // group, -1)], axis=-1).reshape(*prefix, out_rows, 16))

def _unpack_bfp(raw:np.ndarray, dt:DType, group:int) -> np.ndarray:
  mag_bits, out_rows = (7, 17) if dt is dtypes.bfp8 else (3, 9)
  a = np.asarray(raw, dtype=np.uint8)
  prefix = a.shape[:-2]
  nfaces = int(prod(prefix)) if prefix else 1
  if a.ndim < 2 or a.shape[-2:] != (out_rows, 16) or group < 1 or nfaces % group:
    raise ValueError(f"invalid {dt} storage shape {a.shape} for group={group}")
  flat = a.reshape(nfaces // group, group * out_rows * 16)
  e = flat[:, :group * 16].reshape(nfaces // group, group, 16, 1).astype(np.int32)
  m_raw = flat[:, group * 16:]
  if mag_bits == 7:
    m = m_raw.reshape(nfaces // group, group, 16, 16)
    val = np.where((m & 0x80) != 0, -1.0, 1.0).astype(np.float32) * (m & 0x7F).astype(np.float32) * np.ldexp(np.float32(1.0), e - 127 - 6)
  else:
    mp = m_raw.reshape(nfaces // group, group, 16, 8)
    m = np.empty((nfaces // group, group, 16, 16), dtype=np.uint8)
    m[..., 0::2], m[..., 1::2] = mp & 0xF, (mp >> 4) & 0xF
    val = np.where((m & 0x8) != 0, -1.0, 1.0).astype(np.float32) * (m & 0x7).astype(np.float32) * np.ldexp(np.float32(1.0), e - 127 - 2)
  return np.ascontiguousarray(val.reshape(*prefix, 16, 16))

def _host_array(a, dtype=None):
  a = np.ascontiguousarray(a)
  if (dt := _ML_TO_DT.get(a.dtype)) is not None:
    if dtype not in (None, dt): raise TypeError(f"expected {dt}")
    return a.view(_DT_TO_NP[dt]), dt
  if dtype in _ML_FLOAT and a.dtype.kind == "f": return a.astype(_ML_FLOAT[dtype]).view(_DT_TO_NP[dtype]), dtype
  dtype = dtype or _NP_TO_DT.get(a.dtype.type)
  if dtype is None or a.dtype != _DT_TO_NP[dtype]: raise TypeError(f"cannot upload {a.dtype} as {dtype}")
  return a, dtype

@dataclass(frozen=True, slots=True)
class ShardPlan:
  """Mapping from logical shard keys to worker core IDs on one device."""
  rank: int
  groups: tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]
  @property
  def mask(self) -> int:
    """Bitmask of all worker core IDs participating in this shard plan."""
    return sum(1 << cid for _, ids in self.groups for cid in ids)
  @classmethod
  def build(cls, grid, rank:int, select:Callable[[int, int, int], int | tuple[int, ...] | None]) -> ShardPlan:
    """Evaluate `select(rank, x, y)` across every worker on `grid` and group workers sharing a shard key."""
    groups: dict[tuple[int, ...], list[int]] = {}
    for cid in range(grid.workers):
      if (key := select(rank, *divmod(cid, grid.rows))) is None: continue
      if type(key) is int: key = (key,)
      if not isinstance(key, tuple) or any(type(i) is not int or i < 0 for i in key): raise ValueError(f"invalid shard index {key!r}")
      groups.setdefault(key, []).append(cid)
    return cls(rank, tuple((k, tuple(ids)) for k, ids in groups.items()))
  def local_shape(self, shape:tuple[int, ...]) -> tuple[int, ...]:
    """Return the per-worker slice shape after indexing `shape` by each shard key."""
    if not self.groups: raise ValueError("no workers selected")
    depth = len(self.groups[0][0])
    if any(len(k) != depth or depth >= len(shape) or any(i >= n for i, n in zip(k, shape)) for k, _ in self.groups):
      raise ValueError(f"incompatible shard index for {shape}")
    return shape[depth:]

def _eager(fn, cl=None):
  if (g := _capture.get()) is not None: return fn(g)
  g = Queue(cl)
  out = fn(g)
  if g.ops: g.compile().run(wait=True)
  return out

Shape: TypeAlias = "tuple[int, ...] | int | Buffer"
DeviceLike: TypeAlias = int | str | Card
CoresLike: TypeAlias = int | Workers | None

def _shape_dtype(args:tuple[Any, ...], dtype:DType | None) -> tuple[Shape, DType | None]:
  if not args: raise TypeError("missing required shape argument")
  if args[-1] is None or isinstance(args[-1], DType):
    if args[-1] is not None and dtype is not None: raise TypeError("got multiple values for argument 'dtype'")
    args, dt = args[:-1], args[-1]
    dtype = dt if dt is not None else dtype
  return (args[0] if len(args) == 1 else tuple(args)), dtype

def _resolve_spec(shape:Shape, dtype:DType | None=None, layout:Layout | None=None, face:int | tuple[int, int] | None=None,
                  space:AddrSpace | None=None) -> Buffer:
  if isinstance(shape, Buffer):
    if dtype not in (None, shape.dtype) or layout not in (None, shape.layout): raise ValueError("dtype or layout conflicts with buffer")
    if face is not None and _norm_face(face, shape.layout, shape.dtype) != shape.face: raise ValueError("face conflicts with buffer")
    if space is AddrSpace.GLOBAL and shape.space is AddrSpace.LOCAL: raise ValueError("expected a DRAM buffer")
    return shape.replace(space=space or shape.space, mem=None)
  return Buffer((shape,) if isinstance(shape, int) else tuple(shape), dtype=dtype or dtypes.f32, space=space or AddrSpace.GLOBAL,
                layout=layout or TILED, _face=face)

class Buffer:
  """Device memory descriptor or live allocation in DRAM (`l1=False`) or per-worker L1 SRAM (`l1=True`).

  Constructing `Buffer(shape, dtype)` creates an offline descriptor (`mem is None`) usable with
  `kernel.lower()`, `kernel.precision()`, `kernel.cycles()`, `Queue.capture()`, and `bh.verify.check()`
  without touching a card. Factory methods (`from_numpy`, `empty`, `zeros`, `randn`, `l1`, `shard_l1`)
  allocate live backing memory on hardware or under `NULL=1`.

  The last two dimensions of a `TILED` shape are `(H, W)` in elements, partitioned into native Blackhole
  `{1, 2, 4, 8, 16} x 16` hardware faces; earlier dimensions are leading block axes.

  ```python exec="true" source="above" result="python"
  import tinybh as bh
  from tinybh import dtypes

  spec = bh.Buffer((4, 32, 48), dtypes.bf16)
  print(spec)
  print("tiles:", spec.tiles, "face:", spec.face, "storage_shape:", spec.storage_shape, "nbytes:", spec.nbytes)
  ```
  """
  __slots__ = ("tiles", "block", "dtype", "space", "name", "layout", "face", "core_mask", "valid", "mem")

  def __init__(self, *shape:Any, dtype:DType | None=None, space:AddrSpace=AddrSpace.GLOBAL, name:str="",
               layout:Layout=TILED, l1:bool=False, _face:int | tuple[int, int] | None=None,
               cores:int | None=None, core_mask:int | None=None,
               valid:tuple[int, int] | None=None, mem:Mem | None=None, _block:tuple[int, int] | None=None):
    """Create a buffer descriptor (or wrap an existing `Mem` allocation).

    Args:
      *shape: Logical shape `(..., H, W)` (or 1D width `W` promoted to `(1, W)`), optionally followed by `dtype`.
      dtype: Element dtype (defaults to `dtypes.f32`).
      space: `AddrSpace.GLOBAL` (DRAM) or `AddrSpace.LOCAL` (worker L1).
      name: Optional debug label.
      layout: `bh.TILED` (default, 16-column hardware faces) or `bh.ROW_MAJOR` (contiguous host rows).
      l1: Shorthand for `space=AddrSpace.LOCAL`.
      cores: Worker count for per-worker L1 descriptors (mutually exclusive with `core_mask`).
      core_mask: Explicit worker bitmask for per-worker L1 descriptors.
      valid: Optional unpadded `(H, W)` extent within the trailing tiled face grid.
      mem: Optional backing `Mem` allocation.
    """
    shp_arg, dt = _shape_dtype(shape, dtype)
    dtype = dtypes.float32 if dt is None else dt
    if l1: space = AddrSpace.LOCAL
    if cores is not None and core_mask is not None: raise ValueError("pass either cores or core_mask, not both")
    if cores is not None:
      if type(cores) is not int or cores <= 0: raise ValueError(f"invalid worker count {cores!r}")
      core_mask = (1 << cores) - 1
    if isinstance(shp_arg, Buffer): raise TypeError("expected a shape tuple or int, not Buffer")
    shp, face, self.block = (shp_arg,) if isinstance(shp_arg, int) else tuple(shp_arg), _face, _block
    if layout is TILED and face is None: shp, face, self.block = split_shape(shp)
    if not isinstance(dtype, DType): raise TypeError("expected a concrete buffer dtype")
    if any(type(n) is not int or n <= 0 for n in shp): raise ValueError(f"invalid buffer shape {shp}")
    if not isinstance(layout, Layout): raise TypeError("expected TILED or ROW_MAJOR")
    f = _norm_face(face, layout, dtype)
    if valid is not None:
      if layout is not TILED or len(shp) < 2 or len(valid) != 2 or any(type(v) is not int or v <= 0 for v in valid):
        raise ValueError(f"invalid valid bounds {valid!r} for {layout.name} shape {shp}")
      if valid[0] > shp[-2] * f[0] or valid[1] > shp[-1] * f[1]:  # type: ignore[index]
        raise ValueError(f"valid {valid} exceeds tiled extent {(shp[-2], shp[-1])} x {f}")
    self.tiles: tuple[int, ...] = shp
    self.dtype, self.space, self.name = dtype, space, name
    self.layout, self.face, self.core_mask, self.valid, self.mem = layout, f, core_mask, valid, mem
    if mem is not None:
      if mem.nbytes < self.nbytes or (mem.space != "l1" if space is AddrSpace.LOCAL else mem.space not in ("dram", "pending")):
        raise ValueError("buffer exceeds its backing allocation or uses the wrong address space")
      if mem.space == "l1" and (region := mem.card.l1_allocs.get(id(mem.root))):
        mask = ((1 << len(mem.card.workers)) - 1) if core_mask is None else core_mask
        if mask & ~region[2]: raise ValueError("buffer exceeds its backing worker mask")

  @property
  def key(self) -> tuple[Any, ...]:
    """Hashable layout signature used for kernel specialization caching."""
    return (self.tiles, self.block, self.dtype, self.space, self.layout, self.face, self.core_mask, self.valid)
  @property
  def card(self) -> Card:
    """Physical (or `NULL=1`) `Card` owning this buffer's device allocation."""
    if self.mem is None: raise RuntimeError(f"Buffer {self.name or self.tiles} has no physical Card")
    return self.mem.card
  @property
  def shape(self) -> tuple[int, ...]:
    """Logical element shape (unpadded `(..., H, W)` when `valid` is set)."""
    if self.face is None: return self.tiles
    return (*self.tiles[:-2], *self.valid) if self.valid else element_shape(self.tiles, self.face, self.block)
  @property
  def storage_shape(self) -> tuple[int, ...]:
    """Physical storage array shape including face dimensions (and BFP exponent rows)."""
    if self.face is None: return self.tiles
    return (*self.tiles, 17 if self.dtype is dtypes.bfp8 else 9, 16) if self.dtype in dtypes.bfps else (*self.tiles, *self.face)
  @property
  def numel(self) -> int:
    """Total number of logical elements."""
    return int(prod(self.shape))
  @property
  def faces(self) -> int:
    """Total number of Tensix faces (`1` for `ROW_MAJOR`)."""
    return int(prod(self.tiles)) if self.face is not None else 1
  @property
  def nbytes(self) -> int:
    """Total physical storage size in bytes (per worker for L1 buffers)."""
    return int(prod(self.storage_shape)) * self.dtype.itemsize

  def replace(self, **kw:Any) -> Buffer:
    """Return a shallow copy of this buffer with selected metadata fields updated."""
    layout = kw.get("layout", self.layout)
    if "face" in kw: raise TypeError("include height and width in the buffer shape")
    if "cores" in kw and "core_mask" in kw: raise ValueError("pass either cores or core_mask, not both")
    face = None if "shape" in kw or layout is ROW_MAJOR else self.face
    if "cores" in kw: cores, core_mask = kw["cores"], None
    else: cores, core_mask = None, kw.get("core_mask", self.core_mask)
    return Buffer(kw.get("shape", kw.get("_tiles", self.tiles)), dtype=kw.get("dtype", self.dtype), space=kw.get("space", self.space),
                  name=kw.get("name", self.name), layout=layout, _face=face, cores=cores, core_mask=core_mask,
                  valid=kw.get("valid", self.valid), mem=kw.get("mem", self.mem),
                  _block=kw.get("_block", self.block if face == self.face else None))

  def unpack(self, raw:np.ndarray, *, group:int | None=None) -> np.ndarray:
    """Decode raw physical storage bytes/faces into a dense logical NumPy array (stripping `valid` padding)."""
    if self.dtype in dtypes.bfps:
      blk = self.block or ((self.tiles[-2] * 16, self.tiles[-1] * 16) if len(self.tiles) >= 2 else (16, 16))
      raw = _unpack_bfp(raw, self.dtype, _bfp_group(blk, group))
    if self.layout is ROW_MAJOR or (self.block is None and len(self.tiles) < 2): return raw
    fh, fw = self.face  # type: ignore[misc]
    if self.block and not self.valid: prefix, nr, nc = self.shape[:-2], self.block[0] // fh, self.block[1] // fw
    else:
      assert len(self.tiles) >= 2
      prefix, nr, nc = self.tiles[:-2], self.tiles[-2], self.tiles[-1]
    dense = raw.reshape(*prefix, nr, nc, fh, fw).swapaxes(-3, -2).reshape(*prefix, nr * fh, nc * fw)
    return dense[..., :self.valid[0], :self.valid[1]] if self.valid else dense

  def view(self, *shape:int | tuple[int, ...], dtype:DType | None=None) -> Buffer:
    """Zero-copy reshape/reinterpret of this buffer with matching byte size (supports one `-1` leading dimension)."""
    dt = self.dtype if dtype is None else dtype
    dims: tuple[int, ...] = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape  # type: ignore[assignment]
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
  def empty(cls, *shape:Any, dtype:DType | None=None, device:DeviceLike=0, layout:Layout | None=None) -> Buffer:
    """Allocate an uninitialized DRAM buffer on `device` (or a descriptor during offline `Queue.capture`)."""
    shp, dtype = _shape_dtype(shape, dtype)
    s = _resolve_spec(shp, dtype, layout, space=AddrSpace.GLOBAL)
    if (graph := _capture.get()) is not None and graph._offline: return s
    card = get_card(device)
    return s.replace(mem=(graph._alloc_dram(card, s.nbytes) if graph is not None else card.alloc_dram(s.nbytes)))

  @classmethod
  def l1(cls, *shape:Any, dtype:DType | None=None, device:DeviceLike | None=None,
         layout:Layout | None=None, cores:CoresLike=None, core_mask:int | None=None) -> Buffer:
    """Allocate a persistent per-worker L1 SRAM buffer across `cores` (worker count, `Workers`, or default all active workers)."""
    shp, dtype = _shape_dtype(shape, dtype)
    if cores is not None and core_mask is not None: raise ValueError("pass either cores or core_mask, not both")
    s = _resolve_spec(shp, dtype, layout, space=AddrSpace.LOCAL)
    if isinstance(cores, Workers):
      if device is not None and get_card(device) is not cores.card: raise ValueError("workers belong to a different device")
      card, mask = cores.card, cores.mask
    else:
      card = get_card(0 if device is None else device)
      if cores is not None:
        if type(cores) is not int or not 0 < cores <= len(card.workers): raise ValueError(f"invalid worker count {cores!r}")
        mask = (1 << cores) - 1
      else: mask = s.core_mask if core_mask is None else core_mask
    mem = card.alloc_l1(s.nbytes, mask)
    return s.replace(core_mask=mask, mem=mem)

  def free(self) -> None:
    """Release the underlying DRAM or persistent L1 allocation once queued work finishes."""
    if _capture.get() is not None: raise ValueError("cannot free a buffer during graph capture")
    if self.mem is not None: self.mem.free()

  @staticmethod
  def pack_numpy(arr:np.ndarray, dtype:DType | None=None, *, shape:Shape | None=None, layout:Layout | None=None,
                 face:int | tuple[int, int] | None=None, tilize:bool=False, group:int | None=None) -> tuple[np.ndarray, Buffer]:
    """Convert a host NumPy array into device-ordered storage bytes (tilizing/padding or BFP-packing) and its descriptor."""
    raw_in = np.ascontiguousarray(arr)
    target_dt = dtype or getattr(shape, "dtype", None)
    if target_dt in dtypes.bfps and (raw_in.dtype.kind == "f" or raw_in.dtype in _ML_TO_DT):
      if layout is ROW_MAJOR: raise ValueError("BFP requires TILED 16x16 faces")
      if shape is not None and face is not None: raise ValueError("include height and width in shape")
      arr_f32 = raw_in.astype(np.float32, copy=False)
      valid, blk = None, None
      if tilize:
        if shape is not None or arr_f32.ndim < 2: raise ValueError("tilize requires dense matrices without a physical shape override")
        h, w = arr_f32.shape[-2:]
        _norm_face(face, TILED, target_dt)
        nr, nc = (h + 15) // 16, (w + 15) // 16
        exact, blk = (h, w) == (nr * 16, nc * 16), (nr * 16, nc * 16)
        shape, face = (arr_f32.shape, None) if exact else ((*arr_f32.shape[:-2], nr, nc), (16, 16))
        if not exact:
          valid = (h, w)
          arr_f32 = np.pad(arr_f32, [(0, 0)] * (arr_f32.ndim - 2) + [(0, nr * 16 - h), (0, nc * 16 - w)])
        faces = np.ascontiguousarray(arr_f32.reshape(*arr_f32.shape[:-2], nr, 16, nc, 16).swapaxes(-3, -2))
      else:
        if arr_f32.ndim < 2 or arr_f32.shape[-2:] != (16, 16): raise ValueError(f"expected trailing (16, 16) faces, got {arr_f32.shape}")
        faces, shape = arr_f32, arr_f32.shape if shape is None else shape
      s = _resolve_spec(shape, target_dt, TILED, face, AddrSpace.GLOBAL)
      if valid: s = s.replace(valid=valid)
      packed = _pack_bfp(faces, target_dt, _bfp_group(blk or s.block, group))
      return packed.reshape(s.storage_shape), s
    arr, dtype = _host_array(raw_in, target_dt)
    valid = None
    if shape is not None and face is not None: raise ValueError("include height and width in shape")
    if tilize:
      if layout is ROW_MAJOR or shape is not None or arr.ndim < 1 or dtype in dtypes.bfps:
        raise ValueError("tilize requires dense matrices/vectors without a physical shape override")
      if arr.ndim == 1: arr = arr[None, :]
      h, w = arr.shape[-2:]
      fh, fw = _norm_face(h if face is None and h in FACE_ROWS else face, TILED, dtype)  # type: ignore[misc]
      nr, nc = (h + fh - 1) // fh, (w + fw - 1) // fw
      exact = (h, w) == (nr * fh, nc * fw)
      shape, layout, face = (arr.shape, TILED, None) if exact and fh == min(h, 16) else ((*arr.shape[:-2], nr, nc), TILED, (fh, fw))
      if not exact:
        valid = (h, w)
        arr = np.pad(arr, [(0, 0)] * (arr.ndim - 2) + [(0, nr * fh - h), (0, nc * fw - w)])
      arr = np.ascontiguousarray(arr.reshape(*arr.shape[:-2], nr, fh, nc, fw).swapaxes(-3, -2))
    elif layout is TILED and shape is None:
      if arr.ndim < 2: raise ValueError("TILED array requires trailing face dimensions")
      want = ((17 if dtype is dtypes.bfp8 else 9, 16) if dtype in dtypes.bfps
              else _norm_face(face if face is not None else arr.shape[-2:], TILED, dtype))
      if arr.shape[-2:] != want: raise ValueError(f"expected trailing {want}, got {arr.shape[-2:]}")
      shape, face = ((*arr.shape[:-2], 16, 16) if dtype in dtypes.bfps else arr.shape), None
    elif layout is None and shape is None and face is None: layout = ROW_MAJOR
    s = _resolve_spec(arr.shape if shape is None else shape, dtype, layout, face, AddrSpace.GLOBAL)
    if valid: s = s.replace(valid=valid)
    if s.nbytes != arr.nbytes: raise ValueError(f"from_numpy: array has {arr.nbytes} B, shape {s.storage_shape} {s.dtype} needs {s.nbytes} B")
    return arr.reshape(s.storage_shape), s

  @classmethod
  def from_numpy(cls, arr:np.ndarray, dtype:DType | None=None, device:DeviceLike=0, *,
                 shape:Shape | None=None, layout:Layout | None=None, face:int | tuple[int, int] | None=None,
                 tilize:bool=False, l1:bool=False, cores:CoresLike=None, group:int | None=None) -> Buffer:
    """Upload a NumPy array to device DRAM, or replicate it directly into worker L1 SRAM.

    Args:
      arr: Host NumPy array (`float32`, `bfloat16`, `float8_e4m3fn`, `int32`, etc.).
      dtype: Target device dtype (`dtypes.bf16`, `dtypes.f32`, `dtypes.bfp8`, `dtypes.bfp4`, ...).
        Defaults to the matching dtype of `arr`.
      device: Target device index (`0`), string (`'TT:0'`, `'NULL:0'`), or `Card`.
      shape: Optional explicit logical shape override (DRAM only).
      layout: `bh.TILED` or `bh.ROW_MAJOR` (inferred automatically when `tilize=True` or omitted).
      face: Optional hardware face height override (`1`, `2`, `4`, `8`, or `16`).
      tilize: If `True`, pack dense `(..., H, W)` matrices (or 1D `(W,)` vectors) into Tensix faces,
        auto-padding to face multiples and recording `valid=(H, W)`. Required for `bfp8`/`bfp4` dense arrays.
      l1: If `True`, replicate directly to worker L1 across all active cores.
      cores: Worker count (`int`) or `card.all` (`Workers`) to replicate into L1.
      group: Optional BFP shared-exponent face group size (`1..4`).

    Returns:
      Live device `Buffer`.
    """
    if l1 or cores is not None:
      if shape is not None: raise ValueError("cannot combine shape override with l1=True")
      sel: str | Callable[[int, int, int], int | tuple[int, ...] | None]
      if isinstance(cores, Workers):
        if device not in (0, cores.card): raise ValueError("workers belong to a different device")
        card, sel = cores.card, "replicate"
      else:
        card = get_card(device)
        if cores is None: sel = "replicate"
        elif type(cores) is int and 0 < cores <= len(card.workers):
          def _sel(r:int, x:int, y:int, n:int=cores, rows:int=card.grid.rows) -> tuple[int, ...] | None:
            return () if x * rows + y < n else None
          sel = _sel
        else: raise ValueError(f"invalid cores selection {cores!r}")
      return cls.shard_l1(arr, card, sel, dtype=dtype, layout=layout, face=face, tilize=tilize, group=group)
    arr, s = cls.pack_numpy(arr, dtype, shape=shape, layout=layout, face=face, tilize=tilize, group=group)
    t = cls.empty(s, device=device)
    if graph := _capture.get(): graph.copy(t, memoryview(arr.tobytes()))
    else:
      assert t.mem is not None
      t.card.copy_host(True, t.mem.addr, arr)
    return t

  @classmethod
  def from_safetensors(cls, file:str | Path | Any, name:str, *, index:Any=(), **kwargs:Any) -> Buffer:
    """Load tensor `name` (optionally sliced by `index`) from a `.safetensors` path or `safe_open` handle into a `Buffer`."""
    if (get_slice := getattr(file, "get_slice", None)) is not None: return cls.from_numpy(get_slice(name)[index], **kwargs)
    from safetensors import safe_open
    with safe_open(str(file), framework="np") as f: return cls.from_numpy(f.get_slice(name)[index], **kwargs)

  @staticmethod
  def shard_l1(src:np.ndarray | Buffer | Any, cards:DeviceLike | Sequence[DeviceLike] | None=None,
               select:str | Callable[[int, int, int], int | tuple[int, ...] | None] | None=None, *,
               dtype:DType | None=None, layout:Layout | None=None, face:int | tuple[int, int] | None=None,
               tilize:bool=False, group:int | None=None) -> Any:
    """Upload and shard a NumPy array, safetensors slice, or DRAM `Buffer` directly into worker L1 SRAM.

    Args:
      src: Source NumPy array, safetensors `PySafeSlice`, or existing DRAM `Buffer`.
      cards: Single card (`0`, `Card`) or sequence of cards for multi-card sharding.
      select: Sharding policy:
        - `None`: shard axis 0 contiguously by logical worker ID `cid = x * rows + y`.
        - `'replicate'`: broadcast the full tensor to every active worker.
        - `callable(rank, x, y) -> int | tuple[int, ...] | None`: return the shard index tuple for
          worker `(x, y)` on card `rank`, or `None` to skip that worker.
      dtype: Target device dtype (required when converting NumPy/safetensors data).
      layout: `bh.TILED` or `bh.ROW_MAJOR`.
      face: Optional hardware face height override.
      tilize: Pack dense matrices into Tensix faces before uploading.
      group: Optional BFP shared-exponent face group size.

    Returns:
      A single L1 `Buffer` when `cards` is one device, or a tuple of per-card L1 `Buffer | None`s.
    """
    return _eager(lambda g: g.shard_l1(src, cards, select, dtype=dtype, layout=layout, face=face, tilize=tilize, group=group))

  @classmethod
  def _make(cls, shape:Shape, dtype:DType | None, device:DeviceLike, layout:Layout | None, l1:bool, cores:CoresLike,
            fn:Callable[[tuple[int, ...], Any], np.ndarray], group:int | None=None) -> Buffer:
    if isinstance(shape, Buffer): shape, dtype, layout = shape.shape, dtype or shape.dtype, layout or shape.layout
    dims = (shape,) if isinstance(shape, int) else tuple(shape)
    dt, lay = dtype or dtypes.f32, TILED if layout is None else layout
    npdt = np.float32 if dt in (*_ML_FLOAT, *dtypes.bfps) else _DT_TO_NP[dt]  # type: ignore[index]
    arr = fn(dims, npdt)
    return cls.from_numpy(arr, dt, device, layout=None if lay is TILED else lay, tilize=lay is TILED, l1=l1, cores=cores, group=group)

  @classmethod
  def randn(cls, *shape:Any, dtype:DType | None=None, device:DeviceLike=0,
            seed:int | None=None, layout:Layout | None=None, l1:bool=False, cores:CoresLike=None, group:int | None=None) -> Buffer:
    """Create a device buffer filled with standard normal `N(0, 1)` samples (defaults to `TILED` and `dtypes.f32`)."""
    shp, dtype = _shape_dtype(shape, dtype)
    return cls._make(shp, dtype, device, layout, l1, cores,
                     lambda d, npdt: np.random.default_rng(seed).standard_normal(d, dtype=np.float32).astype(npdt, copy=False), group)

  @classmethod
  def full(cls, *shape:Any, value:Any=None, dtype:DType | None=None, device:DeviceLike=0,
           layout:Layout | None=None, l1:bool=False, cores:CoresLike=None, group:int | None=None) -> Buffer:
    """Create a device buffer filled with scalar `value` (defaults to `TILED` and `dtypes.f32`)."""
    shp, dtype = _shape_dtype(shape, dtype)
    if value is None:
      if not isinstance(shp, tuple) or len(shp) < 2: raise TypeError("full() missing required argument 'value'")
      *dims, value = shp
      shp = dims[0] if len(dims) == 1 else tuple(dims)
    return cls._make(shp, dtype, device, layout, l1, cores, lambda d, npdt: np.full(d, value, dtype=npdt), group)

  @classmethod
  def ones(cls, *shape:Any, dtype:DType | None=None, device:DeviceLike=0,
           layout:Layout | None=None, l1:bool=False, cores:CoresLike=None, group:int | None=None) -> Buffer:
    """Create a device buffer filled with ones (defaults to `TILED` and `dtypes.f32`)."""
    shp, dtype = _shape_dtype(shape, dtype)
    return cls.full(shp, value=1, dtype=dtype, device=device, layout=layout, l1=l1, cores=cores, group=group)

  @classmethod
  def arange(cls, *shape:Any, dtype:DType | None=None, device:DeviceLike=0,
             layout:Layout | None=None, l1:bool=False, cores:CoresLike=None, group:int | None=None) -> Buffer:
    """Create a device buffer filled with `0..numel-1` reshaped to `shape` (defaults to `TILED` and `dtypes.f32`)."""
    shp, dtype = _shape_dtype(shape, dtype)
    return cls._make(shp, dtype, device, layout, l1, cores, lambda d, npdt: np.arange(prod(d), dtype=npdt).reshape(d), group)

  @classmethod
  def zeros(cls, *shape:Any, dtype:DType | None=None, device:DeviceLike=0,
            layout:Layout | None=None, l1:bool=False, cores:CoresLike=None, group:int | None=None) -> Buffer:
    """Allocate a zero-initialized DRAM or worker L1 buffer on `device` (defaults to `TILED` and `dtypes.f32`)."""
    shp, dtype = _shape_dtype(shape, dtype)
    if l1 or cores is not None: return cls.l1(shp, dtype=dtype, device=device, layout=layout, cores=cores).zero_()
    return cls.empty(shp, dtype=dtype, device=device, layout=layout).zero_()

  def zero_(self) -> Buffer:
    """Fill this buffer with zero bytes in place and return `self`."""
    if self.mem is None: return self
    if self.space is AddrSpace.LOCAL:
      from tinybh.runtime.card import NullCard
      if _capture.get() is not None: raise ValueError("cannot zero_ an L1 buffer during graph capture")
      self.mem.check()
      if isinstance(self.card, NullCard): return self
      self.card.sync()
      zeros = bytes(self.nbytes)
      for cid, w in enumerate(self.card.workers):
        if self.core_mask is None or (self.core_mask >> cid & 1): self.card.at(w, self.mem.addr).mv[:self.nbytes] = zeros
      return self
    if graph := _capture.get(): graph.copy(self, bytearray(self.nbytes), nbytes=self.nbytes)
    else: self.card.copy_host(True, self.mem.addr, bytearray(self.nbytes), self.nbytes)
    return self

  def numpy(self, *, worker:int | None=None, raw:bool=False, group:int | None=None) -> np.ndarray:
    """Copy this buffer back to host memory as a NumPy array.

    Automatically un-tilizes Tensix faces, decodes BFP8/BFP4, converts BF16/FP8 to `float32`, and strips
    `valid` padding unless `raw=True`.

    Args:
      worker: Logical core ID (`0..cores-1`) required when reading back a per-worker L1 buffer.
      raw: If `True`, return the raw physical storage array without un-tilizing or decoding.
      group: Optional BFP shared-exponent face group size override.

    Returns:
      Host `np.ndarray`.
    """
    if self.mem is None: raise ValueError("cannot read a Buffer without device memory")
    self.mem.check()
    out = np.empty(self.storage_shape, dtype=_DT_TO_NP[self.dtype])  # type: ignore[index]
    if self.space is AddrSpace.LOCAL:
      from tinybh.runtime.card import NullCard
      if isinstance(self.card, NullCard): raise RuntimeError("no copyout on NULL")
      if type(worker) is not int or not 0 <= worker < len(self.card.workers) or (self.core_mask is not None and not (self.core_mask >> worker & 1)):
        raise ValueError("select a worker that owns this L1 buffer")
      self.card.sync()
      memoryview(out).cast("B")[:] = self.card.at(self.card.workers[worker], self.mem.addr).mv[:self.nbytes]
    else:
      if worker is not None: raise ValueError("worker is only valid for L1")
      self.card.copy_host(False, self.mem.addr, out)
    if raw: return out
    out = self.unpack(out, group=group)
    return out.view(_ML_FLOAT[self.dtype]).astype(np.float32) if self.dtype in _ML_FLOAT else out

  def to(self, device:DeviceLike, *, via:str | None=None) -> Buffer:
    """Copy this DRAM buffer to another `device` over Ethernet (`via='eth'`) or PCIe (`via='pcie'`)."""
    dst = Buffer.empty(self.replace(mem=None), device=device)
    _eager(lambda g: g.copy(dst, self, via=via))
    return dst

  def __repr__(self) -> str:
    where = "descriptor" if self.mem is None else self.card.name
    return f"Buffer({self.shape}, {self.dtype}, {self.space.name}, {where}{f', {self.name!r}' if self.name else ''})"
