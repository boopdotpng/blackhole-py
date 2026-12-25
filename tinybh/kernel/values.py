"""Author-visible tile axes, intra-face selections and Dst value/handle distinction."""
from __future__ import annotations
from dataclasses import replace
from math import prod
from tinybh.arch import FACE_COLS, FACE_ROWS
from tinybh.dtype import AddrSpace, dtypes
from tinybh.kernel.ir import LaneExpr, LRef, MATH, Mov
from tinybh.kernel.sym import Const, Index
from tinybh.kernel.trace import Span, _trace
from tinybh.kernel.view import ROW_MAJOR, Spec, TILED, View, public_shape

def _index(x):
  if isinstance(x,Index): return x.expr
  if isinstance(x,Span): return slice(_index(x.start),_index(x.stop))
  if isinstance(x,slice): return slice(_index(x.start),_index(x.stop),x.step)
  return x

def _axis(i, rank):
  if type(i) is not int or not -rank <= i < rank: raise IndexError(f"axis {i} out of bounds for {rank} tile axes")
  return i % rank

class _Inside:
  def __init__(self, x, row):
    if x.layout is not TILED or x.dtype in dtypes.bfps: raise TypeError("intra-face indexing requires unpacked tiled data")
    self.x, self.row = x, row

  def __getitem__(self, key):
    v = self.x._view
    if self.row:
      r = _index(key)
      if not isinstance(r,slice):
        if isinstance(r,int):
          if not -v.rows <= r < v.rows: raise IndexError(f"row {r} out of bounds for {v.rows} rows")
          r %= v.rows
        if r is None: raise IndexError("expected a row index or slice")
        r = slice(r,r+1)
      y = v[...,r,:]
      if not y.rows: raise IndexError("empty row slice")
      return self.x._like(y)
    if v.buf.dst: raise TypeError("use set_lane() or lane() for individual Dst elements")
    if isinstance(key,tuple):
      if len(key) != 2: raise IndexError("elem[row, col] selects within a face")
      return TileView(v[..., _index(key[0]), _index(key[1])])
    i = _index(key)
    if v.buf.valid:
      if isinstance(i,int) and i < 0: i += v.numel
      if isinstance(i,int) and not 0 <= i < v.numel: raise IndexError("element out of bounds")
      n = v.rows*FACE_COLS
      return TileView(v.reshape(-1,v.rows,FACE_COLS)[i//n,i//FACE_COLS%v.rows,i%FACE_COLS])
    return TileView(v.reshape(-1)[i])

class TileView(LaneExpr):
  """A storage view. [] never consumes hidden face dimensions."""
  __slots__ = ("_view",)
  def __init__(self, view:View): self._view = view
  def _snapshot(self): return _trace().snapshot(self._view)
  def _like(self, v):
    if v.buf.dst and (not isinstance(v.offset,Const) or v.checks):
      raise ValueError("Dst indices must be static. Index L1 inside loop() or unroll with range()")
    return type(self)(v)

  dtype = property(lambda self: self._view.dtype)
  layout = property(lambda self: self._view.layout)
  shape = property(lambda self: public_shape(self._view.shape,self._view.dtype))
  tiles = property(lambda self: self.shape[:-2] if self.layout is TILED else self.shape)
  face = property(lambda self: self.shape[-2:] if self.layout is TILED else None)
  logical_shape = property(lambda self: self.spec.logical_shape)
  numel = property(lambda self: prod(self.shape))
  nbytes = property(lambda self: self._view.nbytes)
  row = property(lambda self: _Inside(self,True))
  elem = property(lambda self: _Inside(self,False))

  @property
  def spec(self):
    space = AddrSpace.LOCAL if self._view.buf.l1 else AddrSpace.GLOBAL
    return Spec(self.shape,self.dtype,space,layout=self.layout,valid=self._view.valid)

  def __getitem__(self, key):
    idx = tuple(map(_index, key if isinstance(key,tuple) else (key,)))
    n = sum(i is not Ellipsis for i in idx)
    if n > len(self.tiles) or len(idx)-n > 1:
      raise IndexError(f"too many indices for declared axes {self.tiles}. Use .row[] or .elem[] inside a face")
    tail = (slice(None),slice(None)) if self.layout is TILED else ()
    if n == len(idx): idx += (slice(None),)*(len(self.tiles)-n)
    return self._like(self._view[idx+tail])

  def _as_lane(self):
    v = self._snapshot()
    if v.buf.l1 and v.numel == 1: return LRef(v._scalar(),v.dtype)
    raise TypeError("SFPU arithmetic requires a Dst value. Stage DRAM with noc.read() and L1 with unpack.dst()")

  def axes(self, *dims):
    """Regroup declared axes, preserving the hidden face and its storage encoding."""
    if any(type(d) is not int or d == 0 or d < -1 for d in dims) or dims.count(-1)>1:
      raise ValueError("axes requires positive sizes and at most one inferred size")
    if not dims and self.layout is ROW_MAJOR: raise ValueError("a RowMajor view requires an element axis")
    tail = self._view.shape[-2:] if self.layout is TILED else ()
    return self._like(self._view.reshape(*dims,*tail))

  def split(self, axis, size):
    i = _axis(axis,len(self.tiles))
    if type(size) is not int or size < 1 or self.tiles[i] % size:
      raise ValueError(f"cannot split axis {i} of {self.tiles} into groups of {size}")
    return self.axes(*self.tiles[:i],self.tiles[i]//size,size,*self.tiles[i+1:])

  def chunk(self, size, axis=0): return self.split(axis,size)
  def flatten(self, start=0, end=-1):
    if not self.tiles and (start,end) == (0,-1): return self.axes(1)
    a,b = (_axis(i,len(self.tiles)) for i in (start,end))
    if a > b: raise ValueError("flatten start must precede end")
    return self.axes(*self.tiles[:a],prod(self.tiles[a:b+1]),*self.tiles[b+1:])

  def permute(self, *order):
    if sorted(order) != list(range(len(self.tiles))): raise ValueError(f"invalid axis order {order}")
    return self._like(self._view.permute((*order,*range(len(order),self._view.ndim))))

  def as_rows(self): return self.as_faces(rows=1)
  def as_faces(self, rows=16):
    if self.dtype in dtypes.bfps: raise ValueError("as_faces requires unpacked storage")
    if type(rows) is not int or rows not in FACE_ROWS: raise ValueError(f"face rows must be one of {FACE_ROWS}")
    if self.layout is ROW_MAJOR:
      if self.shape[-2:] == (rows,FACE_COLS) and self._view.strides[-2:] == (FACE_COLS,1):
        return self._like(replace(self._view,format=TILED))
      if not self.shape or self.shape[-1] % (rows*FACE_COLS) or self._view.strides[-1] != 1:
        raise ValueError("as_faces requires whole contiguous faces along the final axis")
      v = self._view.reshape(*self.shape[:-1],self.shape[-1]//(rows*FACE_COLS),rows,FACE_COLS)
      return self._like(replace(v,format=TILED))
    if self.face == (rows,FACE_COLS): return self
    axes = self.tiles or (1,)
    count, rem = divmod(axes[-1]*self.face[0],rows)
    if rem: raise ValueError(f"cannot group {self.shape} into whole {rows}-row faces")
    return self._like(self._view.reshape(*axes[:-1],count,rows,FACE_COLS))

  def bitcast(self, dtype): return TileView(self._view.bitcast(dtype))

class Value(TileView):
  """An immutable virtual SFPU definition, with shaped, statically indexable uses."""
  __slots__ = ("_type",)
  def __init__(self, v, dtype=None):
    super().__init__(v)
    self._type = dtype or v.dtype
  dtype = property(lambda self: self._type)
  def _like(self, v):
    x = super()._like(v)
    x._type = self._type
    return x
  def _snapshot(self):
    from tinybh.kernel.dsl import _reserve
    v = super()._snapshot()
    if not v.regrouped: return v
    if v.dtype is not v.buf.dtype: raise ValueError("cannot regroup a reinterpreted Dst view")
    tr = _trace()
    if v not in tr.cse:
      out = _reserve(v.shape,v.dtype,v.valid)
      tr.emit(Mov(out,v))
      tr.cse[v] = tr.snapshot(out)
    return tr.cse[v]

  def _as_lane(self): return LRef(self._snapshot(),self.dtype)
  bitcast = LaneExpr.bitcast
  def bcast(self, mode, row=0):
    from tinybh.kernel.dsl import _broadcast
    return _broadcast(self,mode,row)

class Dst(Value):
  """A mutable Dst allocation. Arithmetic produces separate immutable values."""
  __slots__ = ()
  def set(self, expr, *, thread=MATH):
    from tinybh.kernel.dsl import _reserve, _set
    v = _trace().snapshot(self._view)
    if not v.regrouped: return _set(v,expr,thread)
    tmp = _reserve(v.shape,v.dtype,v.valid)
    _set(tmp,expr,thread)
    _trace().emit(Mov(v,tmp))
  def set_lane(self, i, value, *, thread=MATH):
    from tinybh.kernel.ir import where
    from tinybh.kernel.lregs import lane
    if self.face != (1,16) or prod(self.tiles) != 1: raise ValueError("set_lane requires a single row")
    if not isinstance(i,(int,Index)) or isinstance(i,int) and not 0 <= i < 16: raise IndexError("invalid row lane")
    self.set(where(lane()==i,value,self),thread=thread)

  def __iadd__(self, x): self.set(self+x); return self
  def __isub__(self, x): self.set(self-x); return self
  def __imul__(self, x): self.set(self*x); return self
  def __itruediv__(self, x): self.set(self/x); return self
  def __setitem__(self, key, value):
    # Python writes an augmented subscript back after __iadd__ has emitted the update.
    if not isinstance(value,Dst) or self[key]._view != value._view: raise TypeError("use .set() to update a Dst slice")

  def read(self, dtype):
    """Read the same full physical Dst allocation through a different format."""
    v = self._snapshot()
    if v.buf.valid or v.shape != v.buf.shape or v.shape[-2:] != (16,16) or v.dtype is not v.buf.dtype:
      raise ValueError("select Dst read format on the full allocation before indexing")
    if dtype not in (dtypes.f32,dtypes.i32,dtypes.bf16,dtypes.f16) or dtype is v.dtype: raise ValueError("expected a different Dst format")
    n, rem = divmod(v.nbytes, 256*dtype.itemsize)
    if rem: raise ValueError("Dst read must cover whole tiles")
    return Value(replace(v,shape=(n,16,16),strides=(256,16,1),dtype=dtype))
