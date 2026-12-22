"""Closed-form strided memory views and Blackhole buffer descriptors (DRAM, L1, Dst).

Replaces tinygrad's MovementOp graph (RESHAPE/SHRINK/PERMUTE/EXPAND/PAD/INDEX), runtime/indexing.py,
and tile.py's view decoder — every slice, index, reshape, permute, and bitcast updates (shape, offset, strides)
directly in O(ndim)."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
from tinybh.dtype import AddrSpace, DType, dtypes
from tinybh.helpers import prod
from tinybh.kernel.sym import Const, Sym, sym

def _contiguous_strides(shape:tuple[int|Sym, ...]) -> tuple[int|Sym, ...]:
  if not shape: return ()
  out: list[int|Sym] = [1] * len(shape)
  acc: int|Sym = 1
  for i in range(len(shape) - 1, -1, -1):
    out[i] = acc
    acc = acc * shape[i]
  return tuple(out)

def _stored_rows(rows:int, dtype:DType) -> int:
  if dtype is dtypes.bfp8: return rows * 17 // 16
  if dtype is dtypes.bfp4: return rows * 9 // 16
  return rows

@dataclass(eq=False)
class Buf:
  """Identity-based Blackhole storage descriptor (DRAM/L1 param, L1 scratch ring, or Dst ring)."""
  id: int
  space: AddrSpace
  dtype: DType
  shape: tuple[int, ...]
  name: str = ""
  slot: int = -1         # kernarg slot for GLOBAL/LOCAL params (-1 for local scratch)
  depth: int = 1         # ring depth (0 = auto-chosen by placer)
  at: int|None = None    # explicit L1 byte address or Dst tile slot (None = auto-placed)

  @property
  def is_param(self) -> bool: return self.slot >= 0
  @property
  def l1(self) -> bool: return self.space is AddrSpace.LOCAL
  @property
  def dst(self) -> bool: return self.space is AddrSpace.REG
  @property
  def dram(self) -> bool: return self.space is AddrSpace.GLOBAL
  @property
  def numel(self) -> int: return int(prod(self.shape))
  @property
  def slot_bytes(self) -> int: return self.numel * self.dtype.itemsize
  @property
  def total_bytes(self) -> int: return max(1, self.depth) * self.slot_bytes
  @property
  def label(self) -> str:
    if self.is_param: return f"{'L1' if self.l1 else 'DRAM'} p{self.slot}" + (f"({self.name})" if self.name else "")
    kind = "L1" if self.l1 else "Dst"
    tag = self.name or f"b{self.id}"
    return f"{kind} {tag} ({self.dtype.name} {self.shape}" + (f" x{self.depth})" if self.depth > 1 else ")")

  def view(self) -> View:
    return View(self, self.shape, Const(0), _contiguous_strides(self.shape), self.dtype)

@dataclass(frozen=True, slots=True)
class View:
  """Closed-form strided view over a Buf: element address is offset + sum(idx_i * stride_i)."""
  buf: Buf
  shape: tuple[int|Sym, ...]
  offset: Sym
  strides: tuple[int|Sym, ...]
  dtype: DType

  @property
  def ndim(self) -> int: return len(self.shape)
  @property
  def space(self) -> AddrSpace: return self.buf.space
  @property
  def numel(self) -> int|Sym: return prod(self.shape) if self.shape else 1
  @property
  def nbytes(self) -> int|Sym: return self.numel * self.dtype.itemsize

  def __getitem__(self, idx) -> View:
    idxs = idx if isinstance(idx, tuple) else (idx,)
    # Expand Ellipsis
    if any(x is Ellipsis for x in idxs):
      pos = idxs.index(Ellipsis)
      fill = self.ndim - (len(idxs) - 1)
      if fill < 0: raise IndexError(f"too many indices for shape {self.shape}")
      idxs = idxs[:pos] + (slice(None),) * fill + idxs[pos + 1:]
    if len(idxs) > self.ndim: raise IndexError(f"too many indices ({len(idxs)}) for shape {self.shape}")
    idxs = idxs + (slice(None),) * (self.ndim - len(idxs))
    new_shape: list[int|Sym] = []
    new_strides: list[int|Sym] = []
    off = self.offset
    for dim, stride, ix in zip(self.shape, self.strides, idxs):
      if isinstance(ix, slice):
        step = 1 if ix.step is None else ix.step
        if not isinstance(step, int) or step <= 0: raise ValueError(f"only positive integer slice steps supported, got {step}")
        start = 0 if ix.start is None else (dim + ix.start if isinstance(ix.start, int) and ix.start < 0 else ix.start)
        stop = dim if ix.stop is None else (dim + ix.stop if isinstance(ix.stop, int) and ix.stop < 0 else ix.stop)
        length = (stop - start + (step - 1)) // step if step > 1 else stop - start
        if isinstance(length, Const): length = int(length.val)
        off = off + sym(start) * sym(stride)
        new_shape.append(length)
        ns = stride * step
        new_strides.append(int(ns.val) if isinstance(ns, Const) else ns)
      else:
        if isinstance(ix, int) and ix < 0: ix = dim + ix
        off = off + sym(ix) * sym(stride)
    return View(self.buf, tuple(new_shape), off, tuple(new_strides), self.dtype)

  def permute(self, order:tuple[int, ...]) -> View:
    if sorted(order) != list(range(self.ndim)): raise ValueError(f"invalid permute {order} for ndim {self.ndim}")
    return View(self.buf, tuple(self.shape[i] for i in order), self.offset, tuple(self.strides[i] for i in order), self.dtype)

  def reshape(self, *shape) -> View:
    target = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
    if -1 in target:
      known = prod([d for d in target if d != -1])
      rem = self.numel // known
      target = tuple(rem if d == -1 else d for d in target)
    target = tuple(target)
    if target == self.shape: return self
    # Coalesce contiguous runs of the current view, then split them across target dims.
    runs = self.runs()
    if not runs:
      return View(self.buf, target, self.offset, _contiguous_strides(target), self.dtype)
    if len(runs) == 1 and runs[0][1] == 1:
      return View(self.buf, target, self.offset, _contiguous_strides(target), self.dtype)
    # General strided reshape: match runs from innermost outward
    new_strides: list[int|Sym] = [0] * len(target)
    ri, r_rem, r_stride = len(runs) - 1, runs[-1][0], runs[-1][1]
    for ti in range(len(target) - 1, -1, -1):
      d = target[ti]
      if d == 1:
        new_strides[ti] = r_stride
        continue
      if isinstance(r_rem, int) and isinstance(d, int) and r_rem >= d and r_rem % d == 0:
        new_strides[ti] = r_stride
        r_stride = r_stride * d
        r_rem //= d
        if r_rem == 1 and ri > 0:
          ri -= 1; r_rem, r_stride = runs[ri]
      else:
        raise ValueError(f"cannot reshape non-contiguous view {self.shape} (strides {self.strides}) to {target}")
    return View(self.buf, target, self.offset, tuple(new_strides), self.dtype)

  def bitcast(self, dtype:DType) -> View:
    if dtype is self.dtype: return self
    old_sz, new_sz = self.dtype.itemsize, dtype.itemsize
    if old_sz == new_sz: return View(self.buf, self.shape, self.offset, self.strides, dtype)
    if not self.shape or self.strides[-1] != 1: raise ValueError("bitcast changing width requires unit-stride innermost dim")
    last = self.shape[-1]
    if isinstance(last, int) and (last * old_sz) % new_sz: raise ValueError(f"cannot bitcast dim {last} from {self.dtype} to {dtype}")
    new_shape = (*self.shape[:-1], (last * old_sz) // new_sz)
    new_strides = tuple((s * old_sz) // new_sz for s in self.strides[:-1]) + (1,)
    new_off = (self.offset * old_sz) // new_sz
    return View(self.buf, new_shape, new_off, new_strides, dtype)

  def runs(self) -> list[tuple[int|Sym, int|Sym]]:
    """Coalesced (count, element_stride) runs from outermost to innermost (for FW_DMA2D / FW_STREAM / UNPACK)."""
    out: list[tuple[int|Sym, int|Sym]] = []
    for dim, stride in zip(self.shape, self.strides):
      if dim == 1: continue
      if out and out[-1][1] == dim * stride:
        out[-1] = (out[-1][0] * dim, stride)
      else:
        out.append((dim, stride))
    return out

  def is_contiguous(self) -> bool:
    r = self.runs()
    return not r or (len(r) == 1 and r[0][1] == 1)

  def extent_bytes(self) -> int|Sym:
    """Byte span from first accessed element to one past last accessed element."""
    if not self.shape: return self.dtype.itemsize
    span: int|Sym = 1
    for dim, stride in zip(self.shape, self.strides):
      if dim != 1: span = span + (dim - 1) * stride
    return span * self.dtype.itemsize

  def render(self) -> str:
    off = "" if self.offset == Const(0) else f"+{self.offset.render()}"
    shp = "x".join(str(d) for d in self.shape)
    return f"{self.buf.name or f'b{self.buf.id}'}{off}:{self.dtype.name}[{shp}]"

def tiled_view(buf:Buf|View, *n:int, rows:int=16, dtype:DType|None=None) -> View:
  """View flat storage as (*n, stored_rows, 16) tiles (16x16 faces, BFP8/BFP4 packed rows handled)."""
  v = buf.view() if isinstance(buf, Buf) else buf
  dt = v.dtype if dtype is None else dtype
  if dt is not v.dtype: v = v.bitcast(dt)
  return v.reshape((*n, _stored_rows(rows, dt), 16))
