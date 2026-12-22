"""Thin zero-UOp Tensor over Blackhole Card, Cluster, Mem, and CommandGraph."""
from __future__ import annotations
import atexit
from typing import Any
import numpy as np
from tinybh.card import Card, Cluster, Mem
from tinybh.dtype import AddrSpace, DType, dtypes
from tinybh.helpers import prod
from tinybh.kernel.dsl import ArgSpec
from tinybh.queue import CommandGraph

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

class Tensor:
  """Direct handle to a Blackhole DRAM or persistent L1 allocation (`Mem`) with shape & dtype."""
  __slots__ = ("mem", "shape", "dtype", "space")
  def __init__(self, mem:Mem, shape:tuple[int, ...], dtype:DType=dtypes.float32, space:AddrSpace=AddrSpace.GLOBAL):
    self.mem, self.shape, self.dtype, self.space = mem, tuple(shape), dtype, space

  @property
  def card(self) -> Card: return self.mem.card
  @property
  def numel(self) -> int: return int(prod(self.shape))
  @property
  def nbytes(self) -> int: return self.numel * self.dtype.itemsize

  def arg_spec(self, name:str="") -> ArgSpec:
    return ArgSpec(self.shape, self.dtype, self.space, name)

  @classmethod
  def empty(cls, shape:tuple[int, ...]|int, dtype:DType=dtypes.float32, device:int|str|Card=0) -> Tensor:
    shp = (shape,) if isinstance(shape, int) else tuple(shape)
    c = get_card(device)
    return cls(c.alloc_dram(max(1, int(prod(shp)) * dtype.itemsize)), shp, dtype, AddrSpace.GLOBAL)

  @classmethod
  def l1(cls, shape:tuple[int, ...]|int, dtype:DType=dtypes.float32, device:int|str|Card=0) -> Tensor:
    shp = (shape,) if isinstance(shape, int) else tuple(shape)
    c = get_card(device)
    return cls(c.alloc_l1(max(1, int(prod(shp)) * dtype.itemsize)), shp, dtype, AddrSpace.LOCAL)

  @classmethod
  def from_numpy(cls, arr:np.ndarray, dtype:DType|None=None, device:int|str|Card=0) -> Tensor:
    arr = np.ascontiguousarray(arr)
    dt = dtype or _NP_TO_DT.get(arr.dtype.type)
    if dt is None: raise TypeError(f"unsupported numpy dtype {arr.dtype}")
    t = cls.empty(arr.shape, dt, device=device)
    g = CommandGraph()
    g.copy(t.mem, memoryview(arr))
    g.compile().run(wait=True)
    return t

  @classmethod
  def zeros(cls, shape:tuple[int, ...]|int, dtype:DType=dtypes.float32, device:int|str|Card=0) -> Tensor:
    shp = (shape,) if isinstance(shape, int) else tuple(shape)
    return cls.from_numpy(np.zeros(shp, dtype=_DT_TO_NP[dtype]), dtype=dtype, device=device)

  def numpy(self) -> np.ndarray:
    if self.space is not AddrSpace.GLOBAL: raise ValueError("cannot read L1 Tensor directly; copy to DRAM first")
    out = np.empty(self.shape, dtype=_DT_TO_NP[self.dtype])
    g = CommandGraph()
    g.copy(memoryview(out), self.mem)
    g.compile().run(wait=True)
    return out

  def to(self, device:int|str|Card, *, via:str|None=None) -> Tensor:
    dst = Tensor.empty(self.shape, self.dtype, device=device)
    cl = _cluster if (_cluster is not None and self.card in _cluster.cards and dst.card in _cluster.cards) else None
    g = CommandGraph(cl)
    g.copy(dst.mem, self.mem, via=via)
    g.compile().run(wait=True)
    return dst

  def __repr__(self) -> str:
    return f"Tensor({self.shape}, {self.dtype.name}, {self.space.name}, {self.card.name})"
