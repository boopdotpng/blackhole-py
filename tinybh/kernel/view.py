"""Immutable physical storage descriptors and strided views."""
from __future__ import annotations
from dataclasses import dataclass, replace
from enum import Enum
from tinybh.dtype import AddrSpace, DType, dtypes
from tinybh.helpers import prod
from tinybh.kernel.sym import Const, Sym, Var, sym

class Layout(Enum):
  TILED = "tiled"
  ROW_MAJOR = "row_major"

TILED, ROW_MAJOR = Layout
Range = tuple[int, int]  # half-open [lo, hi)

class Tile(int):
  """A logical extent, padded to one physical face dimension on allocation."""

@dataclass(frozen=True, slots=True)
class Pad:
  rows: int
  cols: int
  fill: float|None = 0.

  def logical(self, shape, layout=TILED):
    if layout is ROW_MAJOR and len(shape) >= 4: return (*shape[:-4], self.rows, *shape[-3:-1], self.cols)
    return (*shape[:-2], self.rows, self.cols)

def dimensions(shape, layout=TILED, pad=None):
  shape = tuple(shape)
  if not any(isinstance(d,Tile) for d in shape): return shape, pad
  physical = tuple(16 if isinstance(d,Tile) else d for d in shape)
  row = -4 if layout is ROW_MAJOR and len(shape) >= 4 else -2
  if len(shape) < 2 or physical[-1] != 16 or not 1 <= physical[row] <= 16:
    raise ValueError("tile axes require one face of at most 16 rows and 16 columns")
  valid = Pad(int(shape[row]),int(shape[-1]))
  if valid.logical(physical,layout) != shape: raise ValueError("tile axes belong on face rows and columns")
  return physical, valid if physical != shape else None


def check_range(dtype:DType, bounds:Range|None):
  if bounds is not None:
    lo, hi = bounds
    if type(lo) is not int or type(hi) is not int or dtype not in (dtypes.i32, dtypes.u32) or not (0 if dtype is dtypes.u32 else -2**31) <= lo < hi <= 2**31:
      raise ValueError("value_range requires a nonempty 32-bit integer interval [lo, hi)")

def _contiguous_strides(shape:tuple[int|Sym, ...]) -> tuple[int|Sym, ...]:
  if not shape: return ()
  out: list[int|Sym] = [1] * len(shape)
  acc: int|Sym = 1
  for i in range(len(shape) - 1, -1, -1):
    out[i] = acc
    acc = acc * shape[i]
  return tuple(out)

def stored_rows(rows:int, dtype:DType) -> int:
  if dtype is dtypes.bfp8: return rows * 17 // 16
  if dtype is dtypes.bfp4: return rows * 9 // 16
  return rows

@dataclass(eq=False, frozen=True, slots=True)
class Buf:
  """Identity-based Blackhole storage descriptor (DRAM/L1 param, L1 scratch ring, or Dst ring)."""
  id: int
  space: AddrSpace
  dtype: DType
  shape: tuple[int, ...]
  name: str = ""
  slot: int = -1         # kernarg slot for GLOBAL/LOCAL params (-1 for local scratch)
  depth: int|None = 1    # ring depth (None = auto up to 8 for L1, or auto 1/2 for Dst)
  at: int|None = None    # explicit L1 byte address or Dst tile slot (None = auto-placed)
  origin: str = ""       # source location `file.py:line` where this buffer was allocated

  layout: Layout = TILED
  value_range: Range|None = None
  output: bool = False
  core_mask: int|None = None
  pad: Pad|None = None

  def __post_init__(self):
    if not self.shape or any(type(n) is not int or n < 1 for n in self.shape): raise ValueError(f"invalid shape {self.shape}")
    if not isinstance(self.layout, Layout): raise TypeError("expected TILED or ROW_MAJOR")
    check_range(self.dtype, self.value_range)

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
  def total_bytes(self) -> int: return (self.depth or 1) * self.slot_bytes
  @property
  def label(self) -> str:
    if self.is_param: return f"{'L1' if self.l1 else 'DRAM'} p{self.slot}" + (f"({self.name})" if self.name else "")
    kind = "L1" if self.l1 else "Dst"
    tag = self.name or f"b{self.id}"
    return f"{kind} {tag} ({self.dtype.name} {self.shape}" + (f" x{self.depth})" if (self.depth or 1) > 1 else ")")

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

  stamp: int = 0
  checks: tuple[Sym, ...] = ()

  @property
  def layout(self) -> Layout: return self.buf.layout
  @property
  def logical_shape(self):
    return self.buf.pad.logical(self.shape, self.layout) if self.buf.pad else self.shape
  def _check_tail(self, shape, strides):
    if self.buf.pad:
      n = 4 if self.layout is ROW_MAJOR and len(self.shape) >= 4 else 2
      if self.shape[-n:] != shape[-n:] or self.strides[-n:] != strides[-n:]:
        raise ValueError("cannot change the face dimensions of a padded view")
  def _scalar(self) -> Var:
    if not self.buf.l1 or self.numel != 1 or self.dtype.itemsize != 4:
      raise ValueError(f"expected a 32-bit L1 scalar, got {self.render()}")
    lo, hi = (self.buf.value_range if self.dtype == self.buf.dtype else None) or (-2**31, 2**31)
    return Var(f"sc_{self.buf.id}", lo, hi - 1, "scalar", ref=self)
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
    checks = list(self.checks)
    def require(cond:Sym):
      if not cond.vmin: checks.append(cond)
    for dim, stride, ix in zip(self.shape, self.strides, idxs):
      if isinstance(ix, slice):
        step = 1 if ix.step is None else ix.step
        if not isinstance(step, int) or step <= 0: raise ValueError(f"only positive integer slice steps supported, got {step}")
        start = 0 if ix.start is None else (dim + ix.start if isinstance(ix.start, int) and ix.start < 0 else ix.start)
        stop = dim if ix.stop is None else (dim + ix.stop if isinstance(ix.stop, int) and ix.stop < 0 else ix.stop)
        if isinstance(dim, int):
          if isinstance(start, int) and not (0 <= start <= dim): raise IndexError(f"slice start {ix.start} out of bounds for dim {dim} in {self.render()}")
          if isinstance(stop, int) and not (0 <= stop <= dim): raise IndexError(f"slice stop {ix.stop} out of bounds for dim {dim} in {self.render()}")
        require(sym(start) >= 0)
        require(sym(stop) <= dim)
        length = (stop - start + (step - 1)) // step if step > 1 else stop - start
        if isinstance(length, Const): length = int(length.val)
        if isinstance(length, int) and length < 0: raise IndexError(f"empty/negative slice {ix} for dim {dim} in {self.render()}")
        off = off + sym(start) * sym(stride)
        new_shape.append(length)
        ns = stride * step
        new_strides.append(int(ns.val) if isinstance(ns, Const) else ns)
      else:
        if isinstance(ix, View):
          if not dtypes.is_int(ix.dtype): raise TypeError("indirect indexing requires an integer")
          ix = ix._scalar()
        orig_ix = ix
        if isinstance(ix, int) and ix < 0: ix = dim + ix
        if isinstance(dim, int):
          if isinstance(ix, int) and not (0 <= ix < dim): raise IndexError(f"index {orig_ix} out of bounds for dim {dim} in {self.render()}")
          if isinstance(ix, Const) and not (0 <= int(ix.val) < dim): raise IndexError(f"index {ix.val} out of bounds for dim {dim} in {self.render()}")
          if isinstance(ix, Sym) and (ix.vmax < 0 or ix.vmin >= dim):
            raise IndexError(f"index {ix.render()} (bounds [{ix.vmin}, {ix.vmax}]) out of bounds for dim {dim} in {self.render()}")
        require(sym(ix) >= 0)
        require(sym(ix) < dim)
        off = off + sym(ix) * sym(stride)
    self._check_tail(tuple(new_shape),tuple(new_strides))
    return replace(self, shape=tuple(new_shape), offset=off, strides=tuple(new_strides), checks=tuple(checks))

  def permute(self, order:tuple[int, ...]) -> View:
    if sorted(order) != list(range(self.ndim)): raise ValueError(f"invalid permute {order} for ndim {self.ndim}")
    shape, strides = tuple(self.shape[i] for i in order), tuple(self.strides[i] for i in order)
    self._check_tail(shape,strides)
    return replace(self, shape=shape, strides=strides)

  def tiled(self, *axes:int, rows:int=16) -> View:
    """Regroup physical faces without changing the storage order."""
    return self.reshape(*axes, stored_rows(rows, self.dtype), 16)

  def reshape(self, *shape) -> View:
    target = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
    if target.count(-1) > 1 or any(isinstance(d, int) and (d < -1 or d == 0) for d in target):
      raise ValueError(f"invalid shape {target}")
    if -1 in target:
      known = prod([d for d in target if d != -1])
      rem = self.numel // known
      target = tuple(rem if d == -1 else d for d in target)
    if int(prod(target)) != int(self.numel): raise ValueError(f"reshape changes element count: {self.shape} -> {target}")
    if target == self.shape: return self
    self._check_tail(target, _contiguous_strides(target))
    # Coalesce contiguous runs of the current view, then split them across target dims.
    runs = self.runs()
    if not runs or len(runs) == 1 and runs[0][1] == 1:
      return replace(self, shape=target, strides=_contiguous_strides(target))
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
    return replace(self, shape=target, strides=tuple(new_strides))

  def bitcast(self, dtype:DType) -> View:
    if dtype is self.dtype: return self
    if self.buf.pad: raise ValueError("cannot bitcast a padded view")
    old_sz, new_sz = self.dtype.itemsize, dtype.itemsize
    if old_sz == new_sz: return replace(self, dtype=dtype)
    if not self.shape or self.strides[-1] != 1: raise ValueError("bitcast changing width requires unit-stride innermost dim")
    last = self.shape[-1]
    if isinstance(last, int) and (last * old_sz) % new_sz: raise ValueError(f"cannot bitcast dim {last} from {self.dtype} to {dtype}")
    if (self.offset * old_sz % new_sz).vmax or any(int(s * old_sz) % new_sz for s in self.strides[:-1]):
      raise ValueError("unaligned bitcast")
    new_shape = (*self.shape[:-1], (last * old_sz) // new_sz)
    new_strides = tuple((s * old_sz) // new_sz for s in self.strides[:-1]) + (1,)
    new_off = (self.offset * old_sz) // new_sz
    return replace(self, shape=new_shape, offset=new_off, strides=new_strides, dtype=dtype)

  def runs(self) -> list[tuple[int|Sym, int|Sym]]:
    """Coalesced (count, element_stride) runs from outermost to innermost (for FW_STREAM / UNPACK)."""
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
    name = self.buf.name or f"b{self.buf.id}"
    if self.offset == Const(0) and self.shape == self.buf.shape and self.dtype is self.buf.dtype: return name
    off = "" if self.offset == Const(0) else f"+{self.offset.render()}"
    return f"{name}{off}:{self.dtype.name}[{'x'.join(str(d) for d in self.shape)}]"

def tiled_shape(*n:int, rows:int=16, dtype:DType=dtypes.float32) -> tuple[int, ...]:
  """Return Blackhole tile shape `(*n, stored_rows(rows, dtype), 16)`."""
  return (*map(int, n), stored_rows(rows, dtype), 16)
