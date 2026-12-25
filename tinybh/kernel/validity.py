"""Logical extents in face order, independent of the bits stored in inactive lanes."""
from __future__ import annotations
from dataclasses import dataclass
from math import prod
from tinybh.arch import FACE_COLS
from tinybh.kernel.sym import Const, Sym, Var

def _index(shape):
  return Var("face",0,prod(shape[:-2])-1,"face")

def _grids(shape, rank):
  yield ((1,)*rank + shape[:-2])[-rank:]
  # Reducing a matrix's horizontal tile axis leaves a vertical strip.
  if rank == 2 and len(shape) == 3 and shape[0] > 1: yield (shape[0],1)

def _counts(shape, extent):
  return tuple((m+d-1)//d for m,d in zip(extent,shape[-len(extent):]))

@dataclass(frozen=True, slots=True)
class Validity:
  # The two expressions are functions of the linear face number. A million
  # faces still take constant space. Slicing substitutes into these functions.
  index: Var
  rows: Sym
  cols: Sym
  extent: tuple[int,...]|None = None

  @classmethod
  def make(cls, shape, extent):
    h,w = shape[-2:]
    rank = 1 if h == 1 else 2
    if type(extent) is int: extent = (extent,)
    if not isinstance(extent,tuple) or len(extent) != rank or any(type(x) is not int or x <= 0 for x in extent):
      raise ValueError(f"valid requires {rank} positive logical extent(s)")
    if any(type(n) is not int or n <= 0 for n in shape):
      raise ValueError("static validity needs concrete tile dimensions")
    grid = _counts(shape,extent)
    if grid not in _grids(shape,rank):
      raise ValueError(f"logical extent {extent} does not match the tile grid {shape[:-2]}")
    i = _index(shape)
    def edge(pos,n,m,d):
      return pos.eq(n-1).where(m-(n-1)*d,d) if m % d else Const(d)
    c = edge(i % grid[-1],grid[-1],extent[-1],w)
    r = Const(h) if rank == 1 else edge(i // grid[1] % grid[0],grid[0],extent[0],h)
    return cls(i,r,c,extent)

  def at(self, i):
    return self.rows.substitute({self.index:i}), self.cols.substitute({self.index:i})

  def logical(self, shape):
    if self.extent is None: raise ValueError("this view has no single rectangular logical extent")
    return (*shape[:-2-len(self.extent)],*self.extent)

  def grid(self, shape):
    return _counts(shape,self.extent)

  def project(self, v, shape):
    if v.shape == v.buf.shape and v.offset == Const(0) and v.is_contiguous(): return self
    i = _index(shape)
    size = prod(v.buf.shape[-2:])
    offset = v.offset
    stride = 1
    for d,s in zip(reversed(v.shape[:-2]),reversed(v.strides[:-2])):
      offset += (i // stride % d) * s
      stride *= d
    r,c = self.at(offset // size)
    if v.shape[-2] != v.buf.shape[-2]:
      r = (r - offset % size // FACE_COLS).min(shape[-2])
      if r.vmin < 1: raise ValueError("row selection includes a completely inactive face")
    return Validity(i,r,c).normalize(shape)

  def normalize(self, shape):
    """Recover a dense/rectangular logical shape when a projection permits it."""
    h,w = shape[-2:]
    if self.rows.vmin == h and self.cols.vmin == w: return None
    r,c = self.at(self.index.hi)
    if not r.is_const or not c.is_const: return self
    rank = 1 if h == 1 else 2
    for grid in _grids(shape,rank):
      extent = tuple((n-1)*d+int(k) for n,d,k in zip(grid,shape[-rank:],(r,c)[-rank:]))
      candidate = Validity.make(shape,extent)
      if same(self,candidate): return candidate
    return self

  def reduce(self, shape, axes, out):
    # Reductions only operate on the bounded Dst file. A surviving lane
    # is valid when any contributing face supplies an active lane there.
    rank = len(shape)-2
    cells = [(Const(0),Const(0)) for _ in range(prod(out[:-2]))]
    for k in range(prod(shape[:-2])):
      j,step = 0,1
      for axis in reversed(range(rank)):
        if axis in axes: continue
        j += k//prod(shape[axis+1:-2]) % shape[axis] * step
        step *= shape[axis]
      r,c = self.at(k)
      u,v = cells[j]
      cells[j] = (Const(1) if rank in axes else u.max(r), Const(FACE_COLS) if rank+1 in axes else v.max(c))
    i = _index(out)
    r,c = cells[0]
    for k,(u,v) in enumerate(cells[1:],1):
      r,c = i.eq(k).where(u,r),i.eq(k).where(v,c)
    return Validity(i,r,c).normalize(out)

def same(a,b):
  if a is b: return True
  if a is None or b is None or a.index != b.index: return False
  if a.rows == b.rows and a.cols == b.cols: return True
  if (a.rows - b.rows).bounds == (0, 0) and (a.cols - b.cols).bounds == (0, 0): return True
  return a.index.hi < 4096 and all(a.at(i) == b.at(i) for i in range(a.index.hi+1))
