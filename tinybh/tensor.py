"""Thin Tensor over Blackhole Card, Cluster, Mem, and CommandGraph."""
from __future__ import annotations
import atexit
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from typing import Any
import numpy as np
from tinybh.card import Card, Cluster, Mem
from tinybh.dtype import AddrSpace, DType, dtypes
from tinybh.helpers import prod
from tinybh.kernel.dsl import ArgSpec, D, axis, copy, empty, grid, kernel, loop, output, pack
from tinybh.kernel.view import Layout, ROW_MAJOR, TILED, check_range, dimensions
from tinybh.queue import CommandGraph, _capture

_NP_TO_DT: dict[Any, DType] = {
  np.float32: dtypes.float32, np.float16: dtypes.float16, np.float64: dtypes.float64,
  np.int8: dtypes.int8, np.int16: dtypes.int16, np.int32: dtypes.int32, np.int64: dtypes.int64,
  np.uint8: dtypes.uint8, np.uint16: dtypes.uint16, np.uint32: dtypes.uint32, np.uint64: dtypes.uint64,
  np.bool_: dtypes.bool,
}
_DT_TO_NP: dict[DType, Any] = {
  dtypes.float32: np.float32, dtypes.float16: np.float16, dtypes.float64: np.float64,
  dtypes.bfloat16: np.uint16, dtypes.fp8e4m3: np.uint8, dtypes.fp8e5m2: np.uint8,
  dtypes.bfp8: np.uint8, dtypes.bfp4: np.uint8,
  dtypes.int8: np.int8, dtypes.int16: np.int16, dtypes.int32: np.int32, dtypes.int64: np.int64,
  dtypes.uint8: np.uint8, dtypes.uint16: np.uint16, dtypes.uint32: np.uint32, dtypes.uint64: np.uint64,
  dtypes.bool: np.bool_,
}

_cards: dict[int, Card] = {}
_cluster: Cluster|None = None

def get_card(idx:int|str|Card=0) -> Card:
  if isinstance(idx, Card): return idx
  if isinstance(idx, str):
    u = idx.upper()
    i = 0 if u in ("TT", "TT:0") else int(u.split(":")[1])
  else:
    i = int(idx)
  if i not in _cards: _cards[i] = Card(i)
  return _cards[i]

def get_cluster() -> Cluster:
  global _cluster
  if _cluster is None:
    _cluster = Cluster()
    for i, c in enumerate(_cluster.cards): _cards[i] = c
  return _cluster

def _cleanup():
  global _cluster
  if _cluster is not None:
    try: _cluster.close()
    except Exception: pass
    _cluster = None
  for c in list(_cards.values()):
    try: c.close()
    except Exception: pass
  _cards.clear()

atexit.register(_cleanup)

_scope = ContextVar("l1_scope", default=None)

@contextmanager
def l1_scope():
  """Release persistent L1 allocations made within this scope, including on exceptions."""
  local = []
  token = _scope.set(local)
  try: yield
  finally:
    _scope.reset(token)
    for mem in local: mem.free()

def _blocks(x):
  rows = 16 if x.numel % 256 == 0 else 1
  width = next(n for n in (4,2,1) if x.numel % (n*rows*16) == 0)
  return x.tiled(-1, width, rows=rows)

@kernel(cores=grid().workers)
def _zero(dst):
  blocks = _blocks(dst)
  zero = pack(empty(blocks.shape[1:], dst.dtype))
  start, count = axis(blocks.shape[0], "core")
  for i in loop(start, start+count): copy(zero, blocks[i])

@kernel(cores=grid().workers)
def _cast(src, *, dtype):
  out = output(src.shape, dtype)
  x, y = _blocks(src), _blocks(out)
  start, count = axis(x.shape[0], "core")
  for i in loop(start, start+count): copy(pack(D(copy(x[i])), dtype=dtype), y[i])
  return out

class Tensor:
  """Handle to a Blackhole DRAM/persistent-L1 allocation (`Mem`), or an abstract offline tensor (`mem=None`)."""
  __slots__ = ("mem", "shape", "dtype", "space", "name", "storage", "layout", "_value_range", "core_mask", "pad")
  def __init__(self, mem:Mem|None, shape:tuple[int, ...], dtype:DType=dtypes.float32,
               space:AddrSpace=AddrSpace.GLOBAL, name:str="", *, layout=TILED, value_range=None, cores=None, pad=None):
    shape,self.pad = dimensions(shape,layout,pad)
    check_range(dtype, value_range)
    if not shape or any(type(n) is not int or n <= 0 for n in shape): raise ValueError(f"invalid tensor shape {shape}")
    if not isinstance(layout, Layout): raise TypeError("expected TILED or ROW_MAJOR")
    self.layout, self._value_range, self.core_mask = layout, value_range, cores
    self.storage = mem.root if mem is not None else object()
    self.mem, self.shape, self.dtype, self.space, self.name = mem, tuple(shape), dtype, space, name
    if mem is not None:
      if mem.nbytes < self.nbytes or mem.space not in ("pending", "l1" if space is AddrSpace.LOCAL else "dram"):
        raise ValueError("tensor exceeds its backing allocation or uses the wrong address space")
      if mem.space == "l1" and (region := mem.card.l1_allocs.get(id(mem.root))):
        mask = (1 << len(mem.card.workers))-1 if cores is None else cores
        if mask & ~region[2]: raise ValueError("tensor exceeds its backing worker mask")
      self._check_contract()

  @property
  def value_range(self): return self._value_range
  @property
  def logical_shape(self): return self.pad.logical(self.shape,self.layout) if self.pad else self.shape

  def _contract(self):
    if self.pad and self.pad.fill is not None:
      tail = self.shape[-4:] if self.layout is ROW_MAJOR else self.shape[-2:]
      return self.dtype, self.value_range, self.layout, tail, self.pad
    if self.value_range: return self.dtype, self.value_range

  def _check_contract(self):
    if self.mem is not None and self.mem.space != "pending" and (contract := self._contract()):
      root = self.mem.root
      stride = self.dtype.itemsize * (prod(contract[3]) if len(contract)>2 else 1)
      if root._contract != contract or (self.mem.addr-root.addr) % stride:
        raise ValueError("value_range or padding must be verified on upload or by the producing kernel")

  def _certify(self, bounds, pad):
    self._value_range, self.pad = bounds, pad
    if self.mem is not None: self.mem.root._contract = self._contract()

  @property
  def is_abstract(self) -> bool: return self.mem is None
  @property
  def card(self) -> Card:
    if self.mem is None: raise RuntimeError(f"abstract Tensor {self.name or self.shape} has no physical Card")
    return self.mem.card
  @property
  def numel(self) -> int: return int(prod(self.shape))
  @property
  def nbytes(self) -> int: return self.numel * self.dtype.itemsize

  def arg_spec(self, name:str="") -> ArgSpec:
    self._check_contract()
    return ArgSpec(self.shape, self.dtype, self.space, name or self.name, self.layout, self.value_range, self.core_mask, self.pad)

  def view(self, *shape:int, dtype:DType|None=None) -> Tensor:
    """Zero-copy typed/tiled metadata view over the same DRAM/L1 allocation."""
    dt = self.dtype if dtype is None else dtype
    shp = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
    if shp.count(-1) > 1 or any(d == 0 or d < -1 for d in shp): raise ValueError(f"invalid shape {shp}")
    if -1 in shp:
      known = int(prod([d for d in shp if d != -1])) * dt.itemsize
      if self.nbytes % known != 0: raise ValueError(f"cannot view {self.nbytes} B as {shp} {dt.name}")
      shp = tuple(self.nbytes // known if d == -1 else int(d) for d in shp)
    else:
      shp = tuple(int(d) for d in shp)
    if int(prod(shp)) * dt.itemsize != self.nbytes:
      raise ValueError(f"cannot view {self.shape} {self.dtype.name} ({self.nbytes} B) as {shp} {dt.name}")
    n = 4 if self.layout is ROW_MAJOR and len(self.shape) >= 4 else 2
    if self.pad and (dt is not self.dtype or self.shape[-n:] != shp[-n:]): raise ValueError("view changes a padded face")
    view = Tensor(self.mem, shp, dt, self.space, self.name, layout=self.layout, cores=self.core_mask, pad=self.pad,
                  value_range=self.value_range if dt == self.dtype else None)
    view.storage = self.storage
    return view

  def tiled(self, *n:int, rows:int=16, dtype:DType|None=None) -> Tensor:
    """Zero-copy tiled view `(*n, stored_rows(rows, dt), 16)` on the host and in kernels."""
    from tinybh.kernel.view import stored_rows
    dt = self.dtype if dtype is None else dtype
    return self.view(*n, stored_rows(rows, dt), 16, dtype=dt)

  @classmethod
  def abstract(cls, shape:tuple[int, ...]|int, dtype:DType=dtypes.float32, *,
               space:AddrSpace=AddrSpace.GLOBAL, name:str="", **meta) -> Tensor:
    shp = (shape,) if isinstance(shape, int) else tuple(shape)
    return cls(None, shp, dtype, space, name, **meta)

  @classmethod
  def abstract_l1(cls, shape:tuple[int, ...]|int, dtype:DType=dtypes.float32, *, name:str="", **meta) -> Tensor:
    return cls.abstract(shape, dtype, space=AddrSpace.LOCAL, name=name, **meta)

  @classmethod
  def empty(cls, shape:tuple[int, ...]|int, dtype:DType=dtypes.float32, device:int|str|Card=0, *, layout=TILED) -> Tensor:
    shp = (shape,) if isinstance(shape, int) else tuple(shape)
    c = get_card(device)
    physical,pad = dimensions(shp,layout)
    return cls(c.alloc_dram(int(prod(physical))*dtype.itemsize), physical, dtype, layout=layout, pad=replace(pad,fill=None) if pad else None)

  @classmethod
  def l1(cls, shape:tuple[int, ...]|int, dtype:DType=dtypes.float32, device:int|str|Card=0, *, layout=TILED, cores=None) -> Tensor:
    shp = (shape,) if isinstance(shape, int) else tuple(shape)
    c = get_card(device)
    shp,pad = dimensions(shp,layout)
    mem = c.alloc_l1(int(prod(shp)) * dtype.itemsize, cores)
    if (scope := _scope.get()) is not None: scope.append(mem)
    return cls(mem, shp, dtype, AddrSpace.LOCAL, layout=layout, cores=cores, pad=replace(pad,fill=None) if pad else None)

  def free(self):
    if _capture.get() is not None: raise ValueError("cannot free a tensor during graph capture")
    if self.mem is not None: self.mem.free()

  @classmethod
  def from_numpy(cls, arr:np.ndarray, dtype:DType|None=None, device:int|str|Card=0, *,
                 shape:tuple[int, ...]|None=None, layout=TILED, value_range=None) -> Tensor:
    arr = np.ascontiguousarray(arr)
    dt = dtype or _NP_TO_DT.get(arr.dtype.type)
    if dt is None: raise TypeError(f"unsupported numpy dtype {arr.dtype}")
    shp = arr.shape if shape is None else tuple(shape)
    physical,pad = dimensions(shp,layout)
    if pad:
      logical = pad.logical(physical,layout)
      if arr.shape != logical: raise ValueError(f"expected a logical array of shape {logical}")
      arr = np.pad(arr,[(0,n-m) for m,n in zip(logical,physical)])
    if int(prod(physical)) * dt.itemsize != arr.nbytes:
      raise ValueError(f"from_numpy: array has {arr.nbytes} B, shape {shp} {dt.name} needs {int(prod(physical)) * dt.itemsize} B")
    check_range(dt, value_range)
    if value_range is not None:
      lo, hi = value_range
      values = arr.view(_DT_TO_NP[dt])
      if values.min() < lo or values.max() >= hi: raise ValueError(f"host data outside value_range {value_range}")
    t = cls.empty(shp, dt, device=device, layout=layout)
    g = CommandGraph()
    g.copy(t.mem, memoryview(arr))
    g.compile().run(wait=True)
    t._certify(value_range,pad)
    return t

  @classmethod
  def zeros(cls, shape:tuple[int, ...]|int, dtype:DType=dtypes.float32, device:int|str|Card=0, *, layout=TILED) -> Tensor:
    shp = (shape,) if isinstance(shape, int) else tuple(shape)
    physical, pad = dimensions(shp, layout)
    if layout is TILED and not pad and dtype in (dtypes.f32, dtypes.bf16, dtypes.f16) and prod(physical) % 16 == 0:
      dst = cls.empty(shp, dtype, device)
      _zero(dst)
      return dst
    return cls.from_numpy(np.zeros(shp, dtype=_DT_TO_NP[dtype]), shape=shp, dtype=dtype, device=device, layout=layout)

  def cast(self, dtype:DType) -> Tensor:
    """Convert dense tiled floats using Blackhole pack rounding."""
    if dtype is self.dtype: return self
    floats = (dtypes.f32, dtypes.bf16)
    if (self.space is not AddrSpace.GLOBAL or self.layout is not TILED or self.pad or self.numel % 16
        or self.dtype not in floats or dtype not in floats):
      raise ValueError("cast requires dense tiled FP32/BF16 DRAM and complete rows")
    return _cast(self, dtype=dtype)

  def numpy(self) -> np.ndarray:
    if self.space is not AddrSpace.GLOBAL: raise ValueError("cannot read L1 Tensor directly; copy to DRAM first")
    out = np.empty(self.shape, dtype=_DT_TO_NP[self.dtype])
    g = CommandGraph()
    g.copy(memoryview(out), self.mem)
    g.compile().run(wait=True)
    return out[tuple(slice(n) for n in self.logical_shape)] if self.pad else out

  def to(self, device:int|str|Card, *, via:str|None=None) -> Tensor:
    dst = Tensor.empty(self.shape, self.dtype, device=device, layout=self.layout)
    cl = _cluster if (_cluster is not None and self.card in _cluster.cards and dst.card in _cluster.cards) else None
    g = CommandGraph(cl)
    g.copy(dst.mem, self.mem, via=via)
    g.compile().run(wait=True)
    dst._certify(self.value_range,self.pad)
    return dst

  def __repr__(self) -> str:
    where = "abstract" if self.mem is None else self.card.name
    tag = f", {self.name!r}" if self.name else ""
    return f"Tensor({self.shape}, {self.dtype.name}, {self.space.name}, {where}{tag})"
