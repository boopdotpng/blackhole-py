"""Device memory descriptors and live buffers (`Buffer`), layouts (`TILED`, `ROW_MAJOR`), and L1 sharding."""
from __future__ import annotations
from enum import Enum
from typing import Any, Callable, TypeAlias
import ml_dtypes, numpy as np
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinybh.helpers import prod
from tinybh.runtime.abi import FACE_COLS, FACE_ROWS
from tinybh.runtime.card import Card, Mem, NullCard, Workers, get_card
from tinybh.runtime.graph import Queue, _Op, _capture

class Layout(Enum):
  TILED = "tiled"
  ROW_MAJOR = "row_major"

TILED, ROW_MAJOR = Layout

def _norm_face(face: int | tuple[int, int] | None, layout: Layout, dtype: DType) -> tuple[int, int] | None:
  if layout is ROW_MAJOR:
    if face is not None or dtype in dtypes.bfps: raise ValueError("ROW_MAJOR buffer cannot have a face shape or BFP dtype")
    return None
  f = (16, FACE_COLS) if face is None else ((face, FACE_COLS) if type(face) is int else (tuple(face) if isinstance(face, (tuple, list)) else ()))
  if len(f) != 2 or f[0] not in FACE_ROWS or f[1] != FACE_COLS:
    raise ValueError(f"invalid Tensix face {face!r}; expected height in {FACE_ROWS} and width {FACE_COLS}")
  if dtype in dtypes.bfps and f != (16, 16): raise ValueError("BFP requires 16x16 faces")
  return (f[0], f[1])

def split_shape(shape):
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
  if block is None: return (*tiles, *face) if len(tiles) < 2 else (*tiles[:-2], tiles[-2] * face[0], tiles[-1] * face[1])
  h, w = block
  return (*(tiles[:-2] if h > face[0] else tiles[:-1] if w > FACE_COLS else tiles), h, w)

_NP_TO_DT = {np.dtype(dt.fmt).type: dt for dt in (dtypes.bool, *dtypes.ints, dtypes.f16, dtypes.f32, dtypes.f64)}
_DT_TO_NP = {dt: npdt for npdt, dt in _NP_TO_DT.items()} | dict.fromkeys(dtypes.bfps + dtypes.fp8s, np.uint8) | {dtypes.bf16: np.uint16}
_ML_FLOAT = {dtypes.bf16: ml_dtypes.bfloat16, dtypes.fp8e4m3: ml_dtypes.float8_e4m3fn}
_ML_TO_DT = {np.dtype(v): k for k, v in _ML_FLOAT.items()}

Shape: TypeAlias = "tuple[int, ...] | int | Buffer"
DeviceLike: TypeAlias = int | Card
CoresLike: TypeAlias = int | Workers | None

def _shape_dtype(args: tuple[Any, ...], dtype: DType | None) -> tuple[Shape, DType | None]:
  if not args: raise TypeError("missing required shape argument")
  if args[-1] is None or isinstance(args[-1], DType):
    if args[-1] is not None and dtype is not None: raise TypeError("got multiple values for argument 'dtype'")
    args, dtype = args[:-1], args[-1] if args[-1] is not None else dtype
  return (args[0] if len(args) == 1 else tuple(args)), dtype

def _resolve_spec(shape: Shape, dtype: DType | None = None, layout: Layout | None = None, face: int | tuple[int, int] | None = None,
                  space: AddrSpace | None = None) -> Buffer:
  if isinstance(shape, Buffer):
    if dtype not in (None, shape.dtype) or layout not in (None, shape.layout): raise ValueError("dtype or layout conflicts with buffer")
    if face is not None and _norm_face(face, shape.layout, shape.dtype) != shape.face: raise ValueError("face conflicts with buffer")
    if space is AddrSpace.GLOBAL and shape.space is AddrSpace.LOCAL: raise ValueError("expected a DRAM buffer")
    return shape.replace(space=space or shape.space, mem=None)
  return Buffer((shape,) if isinstance(shape, int) else tuple(shape), dtype=dtype or dtypes.f32, space=space or AddrSpace.GLOBAL,
                layout=layout or TILED, _face=face)

def _l1_target(device: DeviceLike | None, cores: CoresLike, core_mask: int | None = None, default_mask: int | None = None) -> tuple[Card, int | None]:
  if cores is not None and core_mask is not None: raise ValueError("pass either cores or core_mask, not both")
  if isinstance(cores, Workers):
    if device not in (None, 0, cores.card) and get_card(device) is not cores.card: raise ValueError("workers belong to a different device")
    return cores.card, cores.mask
  card = get_card(0 if device is None else device)
  if cores is None: return card, (default_mask if core_mask is None else core_mask)
  if type(cores) is not int or not 0 < cores <= len(card.workers): raise ValueError(f"invalid worker count {cores!r}")
  return card, (1 << cores) - 1

class Buffer:
  """Device memory descriptor or live allocation in DRAM (`l1=False`) or per-worker L1 SRAM (`l1=True`)."""
  __slots__ = ("tiles", "block", "dtype", "space", "name", "layout", "face", "core_mask", "valid", "mem", "_offline_root")

  def __init__(self, *shape: Any, dtype: DType | None = None, space: AddrSpace = AddrSpace.GLOBAL, name: str = "",
               layout: Layout = TILED, l1: bool = False, _face: int | tuple[int, int] | None = None,
               cores: int | None = None, core_mask: int | None = None,
               valid: tuple[int, int] | None = None, mem: Mem | None = None, _block: tuple[int, int] | None = None):
    shp_arg, dt = _shape_dtype(shape, dtype)
    dtype, space = (dtypes.float32 if dt is None else dt), (AddrSpace.LOCAL if l1 else space)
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
    if valid is not None and (layout is not TILED or len(shp) < 2 or len(valid) != 2 or any(type(v) is not int or v <= 0 for v in valid)
                              or valid[0] > shp[-2] * f[0] or valid[1] > shp[-1] * f[1]):  # type: ignore[index]
      raise ValueError(f"invalid valid bounds {valid!r} for {layout.name} shape {shp}")
    self.tiles: tuple[int, ...] = shp
    self._offline_root: Buffer | None = None
    self.dtype, self.space, self.name, self.layout, self.face, self.core_mask, self.valid, self.mem = dtype, space, name, layout, f, core_mask, valid, mem
    if mem is not None:
      if mem.nbytes < self.nbytes or mem.space != ("l1" if space is AddrSpace.LOCAL else "dram"):
        raise ValueError("buffer exceeds its backing allocation or uses the wrong address space")
      if mem.space == "l1" and (region := mem.card.l1_allocs.get(id(mem.root))):
        if (((1 << len(mem.card.workers)) - 1) if core_mask is None else core_mask) & ~region[2]:
          raise ValueError("buffer exceeds its backing worker mask")

  @property
  def key(self) -> tuple[Any, ...]: return (self.tiles, self.block, self.dtype, self.space, self.layout, self.face, self.core_mask, self.valid)
  @property
  def card(self) -> Card:
    if self.mem is None: raise RuntimeError(f"Buffer {self.name or self.tiles} has no physical Card")
    return self.mem.card
  @property
  def shape(self) -> tuple[int, ...]:
    if self.face is None: return self.tiles
    return (*self.tiles[:-2], *self.valid) if self.valid else element_shape(self.tiles, self.face, self.block)
  @property
  def storage_shape(self) -> tuple[int, ...]:
    if self.face is None: return self.tiles
    return (*self.tiles, 17 if self.dtype is dtypes.bfp8 else 9, 16) if self.dtype in dtypes.bfps else (*self.tiles, *self.face)
  @property
  def numel(self) -> int: return int(prod(self.shape))
  @property
  def faces(self) -> int: return int(prod(self.tiles)) if self.face is not None else 1
  @property
  def nbytes(self) -> int: return int(prod(self.storage_shape)) * self.dtype.itemsize

  def replace(self, **kw: Any) -> Buffer:
    if "face" in kw: raise TypeError("include height and width in the buffer shape")
    if "cores" in kw and "core_mask" in kw: raise ValueError("pass either cores or core_mask, not both")
    layout = kw.get("layout", self.layout)
    face = None if "shape" in kw or layout is ROW_MAJOR else self.face
    cores, core_mask = (kw["cores"], None) if "cores" in kw else (None, kw.get("core_mask", self.core_mask))
    return Buffer(kw.get("shape", kw.get("_tiles", self.tiles)), dtype=kw.get("dtype", self.dtype), space=kw.get("space", self.space),
                  name=kw.get("name", self.name), layout=layout, _face=face, cores=cores, core_mask=core_mask,
                  valid=kw.get("valid", self.valid), mem=kw.get("mem", self.mem),
                  _block=kw.get("_block", self.block if face == self.face else None))

  def unpack(self, raw: np.ndarray) -> np.ndarray:
    if self.layout is ROW_MAJOR or self.dtype in dtypes.bfps or (self.block is None and len(self.tiles) < 2): return raw
    fh, fw = self.face  # type: ignore[misc]
    prefix, nr, nc = (self.shape[:-2], self.block[0] // fh, self.block[1] // fw) if self.block and not self.valid else (self.tiles[:-2], self.tiles[-2], self.tiles[-1])
    dense = raw.reshape(*prefix, nr, nc, fh, fw).swapaxes(-3, -2).reshape(*prefix, nr * fh, nc * fw)
    return dense[..., :self.valid[0], :self.valid[1]] if self.valid else dense

  def view(self, *shape: int | tuple[int, ...], dtype: DType | None = None) -> Buffer:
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
    if (out := self.replace(shape=dims, dtype=dt)).nbytes != self.nbytes:
      raise ValueError(f"cannot view {self.shape} {self.dtype} as {dims} {dt}")
    if self.mem is None: out._offline_root = self._offline_root or self
    return out

  @classmethod
  def empty(cls, *shape: Any, dtype: DType | None = None, device: DeviceLike = 0, layout: Layout | None = None) -> Buffer:
    shp, dtype = _shape_dtype(shape, dtype)
    s = _resolve_spec(shp, dtype, layout, space=AddrSpace.GLOBAL)
    return s if (g := _capture.get()) is not None and g._offline else s.replace(mem=get_card(device).alloc_dram(s.nbytes))

  @classmethod
  def l1(cls, *shape: Any, dtype: DType | None = None, device: DeviceLike | None = None,
         layout: Layout | None = None, cores: CoresLike = None, core_mask: int | None = None) -> Buffer:
    shp, dtype = _shape_dtype(shape, dtype)
    s = _resolve_spec(shp, dtype, layout, space=AddrSpace.LOCAL)
    card, mask = _l1_target(device, cores, core_mask, s.core_mask)
    return s.replace(core_mask=mask, mem=card.alloc_l1(s.nbytes, mask))

  def free(self) -> None:
    if _capture.get() is not None: raise ValueError("cannot free a buffer during graph capture")
    if self.mem is not None: self.mem.free()

  @staticmethod
  def pack_numpy(arr: np.ndarray, dtype: DType | None = None, *, shape: Shape | None = None,
                 layout: Layout | None = None, tilize: bool = False) -> tuple[np.ndarray, Buffer]:
    raw_in, target_dt = np.ascontiguousarray(arr), dtype or getattr(shape, "dtype", None)
    if (ml_dt := _ML_TO_DT.get(raw_in.dtype)) is not None:
      if target_dt not in (None, ml_dt): raise TypeError(f"expected {ml_dt}")
      arr, dtype = raw_in.view(_DT_TO_NP[ml_dt]), ml_dt
    elif target_dt in _ML_FLOAT and raw_in.dtype.kind == "f":
      arr, dtype = raw_in.astype(_ML_FLOAT[target_dt]).view(_DT_TO_NP[target_dt]), target_dt
    else:
      dtype = target_dt or _NP_TO_DT.get(raw_in.dtype.type)
      if dtype is None or raw_in.dtype != _DT_TO_NP[dtype]: raise TypeError(f"cannot upload {raw_in.dtype} as {dtype}")
      arr = raw_in
    valid, face = None, None
    if tilize:
      if layout is ROW_MAJOR or shape is not None or arr.ndim < 1 or dtype in dtypes.bfps:
        raise ValueError("tilize requires dense non-BFP matrices/vectors without a physical shape override")
      if arr.ndim == 1: arr = arr[None, :]
      h, w = arr.shape[-2:]
      fh, fw = _norm_face(h if h in FACE_ROWS else 16, TILED, dtype)  # type: ignore[misc]
      nr, nc = (h + fh - 1) // fh, (w + fw - 1) // fw
      exact = (h, w) == (nr * fh, nc * fw)
      shape, layout, face = (arr.shape, TILED, None) if exact and fh == min(h, 16) else ((*arr.shape[:-2], nr, nc), TILED, (fh, fw))
      if not exact:
        valid = (h, w)
        arr = np.pad(arr, [(0, 0)] * (arr.ndim - 2) + [(0, nr * fh - h), (0, nc * fw - w)])
      arr = np.ascontiguousarray(arr.reshape(*arr.shape[:-2], nr, fh, nc, fw).swapaxes(-3, -2))
    elif layout is TILED and shape is None:
      want = ((17 if dtype is dtypes.bfp8 else 9, 16) if dtype in dtypes.bfps else _norm_face(arr.shape[-2:], TILED, dtype)) if arr.ndim >= 2 else None
      if arr.ndim < 2 or arr.shape[-2:] != want: raise ValueError(f"expected trailing {want}, got {arr.shape}")
      shape = (*arr.shape[:-2], 16, 16) if dtype in dtypes.bfps else arr.shape
    elif layout is None and shape is None: layout = ROW_MAJOR
    s = _resolve_spec(arr.shape if shape is None else shape, dtype, layout, face, AddrSpace.GLOBAL)
    if valid: s = s.replace(valid=valid)
    if s.nbytes != arr.nbytes: raise ValueError(f"from_numpy: array has {arr.nbytes} B, shape {s.storage_shape} {s.dtype} needs {s.nbytes} B")
    return arr.reshape(s.storage_shape), s

  @classmethod
  def from_numpy(cls, arr: np.ndarray, dtype: DType | None = None, device: DeviceLike = 0, *,
                 shape: Shape | None = None, layout: Layout | None = None, tilize: bool = False,
                 l1: bool = False, cores: CoresLike = None) -> Buffer:
    if l1 or cores is not None:
      if shape is not None: raise ValueError("cannot combine shape override with l1=True")
      card, mask = _l1_target(device, cores)
      sel = "replicate" if mask is None or mask == card.all.mask else (lambda x, y, m=mask, rows=card.grid.rows: () if (m >> (x * rows + y)) & 1 else None)
      return cls.shard_l1(arr, card, sel, dtype=dtype, layout=layout, tilize=tilize)
    arr, s = cls.pack_numpy(arr, dtype, shape=shape, layout=layout, tilize=tilize)
    t = cls.empty(s, device=device)
    if graph := _capture.get():
      h = t.card.alloc_host(arr.nbytes); assert h.host is not None; h.host[:] = memoryview(arr).cast("B")
      graph.copy(t, h)
    else: assert t.mem is not None; t.card.copy_host(True, t.mem.addr, arr)
    return t

  @staticmethod
  def shard_l1(src: np.ndarray | Buffer, device: DeviceLike | None = None,
               select: str | Callable[[int, int], int | tuple[int, ...] | None] | None = None, *,
               dtype: DType | None = None, layout: Layout | None = None, tilize: bool = False) -> Buffer:
    """Upload and shard a NumPy array or DRAM `Buffer` directly into worker L1 SRAM on one card."""
    is_buf = isinstance(src, Buffer)
    card = get_card((src.card if is_buf else 0) if device is None else device)
    if is_buf:
      if tilize or src.space != AddrSpace.GLOBAL or dtype not in (None, src.dtype) or layout not in (None, src.layout) or card is not src.card or src.dtype in dtypes.bfps:
        raise ValueError("expected a local non-BFP DRAM buffer with matching dtype and layout")
      assert src.mem is not None; src.mem.check()
      shape, dtype, layout = src.shape, src.dtype, src.layout
    else: shape = src.shape
    if select is None and len(shape) < (3 if (tilize or (is_buf and src.face is not None)) else 2):
      raise ValueError(f"default axis-0 sharding requires more dims for {shape}; use select='replicate'")
    if select not in (None, "replicate") and not callable(select): raise TypeError(f"invalid select {select!r}")
    groups_map: dict[tuple[int, ...], list[int]] = {}
    for cid in range(card.grid.workers):
      key = select(*divmod(cid, card.grid.rows)) if callable(select) else (() if select == "replicate" else ((cid,) if cid < shape[0] else None))
      if key is None: continue
      if type(key) is int: key = (key,)
      if not isinstance(key, tuple) or any(type(i) is not int or i < 0 for i in key): raise ValueError(f"invalid shard index {key!r}")
      groups_map.setdefault(key, []).append(cid)
    if not groups_map: raise ValueError("shard_l1 selected no workers")
    depth = len(next(iter(groups_map)))
    if any(len(k) != depth or depth >= len(shape) or any(i >= n for i, n in zip(k, shape)) for k in groups_map):
      raise ValueError(f"incompatible shard index for {shape}")
    local, mask, uploads = shape[depth:], sum(1 << cid for ids in groups_map.values() for cid in ids), []
    if is_buf:
      assert src.mem is not None
      if src.face and len(local) < 2: raise ValueError("shard only the leading buffer dimensions")
      dst = Buffer.l1(src.replace(_tiles=src.tiles[depth:], mem=None), device=card, core_mask=mask)
      for key, ids in groups_map.items():
        off = 0
        for n, idx in zip(src.tiles, key): off = off * n + idx
        uploads.append((src.mem.view(off * dst.nbytes, dst.nbytes), ids))
    else:
      for key, ids in groups_map.items():
        a, spec = Buffer.pack_numpy(src[key], dtype, layout=layout, tilize=tilize)
        if spec.shape != local: raise ValueError("unexpected shard shape")
        buf = card.alloc_host(a.nbytes); assert buf.host is not None; buf.host[:] = memoryview(a).cast("B")
        uploads.append((buf, ids))
      dst = Buffer.l1(spec, device=card, core_mask=mask)
    assert dst.mem is not None
    g = _capture.get() or Queue()
    g._ref(dst.mem, *(buf for buf, _ in uploads))
    for buf, ids in uploads:
      for cid in ids:
        g.ops.append(_Op("copy_local", card, False, "shard_l1", ((1 << 62) | (card.grid.core_noc(cid) << 32) | dst.mem.addr, buf, dst.nbytes), (buf,), (dst.mem,)))
    if _capture.get() is None and g.ops: g.compile().run()
    return dst

  @classmethod
  def zeros(cls, *shape: Any, dtype: DType | None = None, device: DeviceLike = 0, layout: Layout | None = None) -> Buffer:
    t = cls.empty(*shape, dtype=dtype, device=device, layout=layout)
    if t.mem is None: return t
    if graph := _capture.get():
      h = t.card.alloc_host(t.nbytes); assert h.host is not None; h.host[:] = bytes(t.nbytes)
      graph.copy(t, h)
    else: t.card.copy_host(True, t.mem.addr, bytearray(t.nbytes), t.nbytes)
    return t

  def numpy(self, *, worker: int | None = None, raw: bool = False) -> np.ndarray:
    if self.mem is None: raise ValueError("cannot read a Buffer without device memory")
    self.mem.check()
    out = np.empty(self.storage_shape, dtype=_DT_TO_NP[self.dtype])  # type: ignore[index]
    if self.space is AddrSpace.LOCAL:
      if isinstance(self.card, NullCard): raise RuntimeError("no copyout on NULL")
      if type(worker) is not int or not 0 <= worker < len(self.card.workers) or (self.core_mask is not None and not (self.core_mask >> worker & 1)):
        raise ValueError("select a worker that owns this L1 buffer")
      self.card.sync()
      memoryview(out).cast("B")[:] = self.card.at(self.card.workers[worker], self.mem.addr).mv[:self.nbytes]
    else:
      if worker is not None: raise ValueError("worker is only valid for L1")
      self.card.copy_host(False, self.mem.addr, out)
    if raw: return out
    out = self.unpack(out)
    return out.view(_ML_FLOAT[self.dtype]).astype(np.float32) if self.dtype in _ML_FLOAT else out

  def to(self, device: DeviceLike, *, via: str | None = None) -> Buffer:
    dst = Buffer.empty(self.replace(mem=None), device=device)
    g = _capture.get() or Queue()
    g.copy(dst, self, via=via)
    if _capture.get() is None and g.ops: g.compile().run()
    return dst

  def __repr__(self) -> str:
    return f"Buffer({self.shape}, {self.dtype}, {self.space.name}, {'descriptor' if self.mem is None else self.card.name}{f', {self.name!r}' if self.name else ''})"
