"""Kernel signatures, storage descriptors and strided views."""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from inspect import Parameter, signature
from itertools import combinations
from enum import Enum
from tinybh.dtype import AddrSpace, DType, dtypes
from tinybh.helpers import prod
from tinybh.kernel.sym import Const, Sym, Var, sym

class Layout(Enum):
  TILED = "tiled"
  ROW_MAJOR = "row_major"

TILED, ROW_MAJOR = Layout
Range = tuple[int, int]  # half-open [lo, hi)

@dataclass(frozen=True, slots=True)
class Pad:
  rows: int
  cols: int
  fill: float|None = 0.

  def logical(self, shape, layout=TILED):
    if layout is ROW_MAJOR and len(shape) >= 4: return (*shape[:-4], self.rows, *shape[-3:-1], self.cols)
    return (*shape[:-2], self.rows, self.cols)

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

  tag = property(lambda self: self.name or (f"p{self.slot}" if self.is_param else f"b{self.id}"))
  is_param = property(lambda self: self.slot >= 0)
  l1 = property(lambda self: self.space is AddrSpace.LOCAL)
  dst = property(lambda self: self.space is AddrSpace.REG)
  dram = property(lambda self: self.space is AddrSpace.GLOBAL)
  numel = property(lambda self: int(prod(self.shape)))
  slot_bytes = property(lambda self: self.numel * self.dtype.itemsize)
  total_bytes = property(lambda self: (self.depth or 1) * self.slot_bytes)
  @property
  def label(self) -> str:
    if self.is_param: return f"{'L1' if self.l1 else 'DRAM'} p{self.slot}" + (f"({self.name})" if self.name else "")
    kind = "L1" if self.l1 else "Dst"
    return f"{kind} {self.tag} ({self.dtype.name} {self.shape}" + (f" x{self.depth})" if (self.depth or 1) > 1 else ")")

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

  layout = property(lambda self: self.buf.layout)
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
  ndim = property(lambda self: len(self.shape))
  space = property(lambda self: self.buf.space)
  numel = property(lambda self: prod(self.shape) if self.shape else 1)
  nbytes = property(lambda self: self.numel * self.dtype.itemsize)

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
    strides = []
    remaining, stride = runs.pop()
    for d in reversed(target):
      strides.append(stride)
      if d == 1: continue
      if not (isinstance(remaining,int) and isinstance(d,int) and remaining >= d and remaining % d == 0):
        raise ValueError(f"cannot reshape non-contiguous view {self.shape} (strides {self.strides}) to {target}")
      remaining, stride = remaining//d, stride*d
      if remaining == 1 and runs: remaining, stride = runs.pop()
    return replace(self, shape=target, strides=tuple(reversed(strides)))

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
    return (1 + sum((d-1)*s for d,s in zip(self.shape,self.strides) if d!=1))*self.dtype.itemsize

  def render(self) -> str:
    name = self.buf.tag
    if self.offset == Const(0) and self.shape == self.buf.shape and self.dtype is self.buf.dtype: return name
    off = "" if self.offset == Const(0) else f"+{self.offset.render()}"
    return f"{name}{off}:{self.dtype.name}[{'x'.join(str(d) for d in self.shape)}]"

# **** Kernel parameter contracts ****

@dataclass(frozen=True, slots=True)
class Spec:
  shape: tuple[int|str,...]
  dtype: DType
  space: AddrSpace = AddrSpace.GLOBAL
  name: str = field(default="", compare=False)
  layout: Layout = TILED
  value_range: Range|None = None
  core_mask: int|None = None
  pad: Pad|None = None

  def __post_init__(self):
    if not isinstance(self.dtype,DType): raise TypeError("expected a storage dtype")
    if self.space not in (AddrSpace.GLOBAL, AddrSpace.LOCAL): raise ValueError("expected DRAM or SRAM storage")
    if not isinstance(self.layout,Layout): raise TypeError("expected TILED or ROW_MAJOR")
    if not self.shape or any(not (type(d) is int and (d > 0 or d == -1) or isinstance(d,str) and d.isidentifier()) for d in self.shape):
      raise ValueError(f"invalid dimensions {self.shape}")

  tiles = property(lambda self: self.shape[:-2] if self.layout is TILED else self.shape)

  logical_shape = property(lambda self: self.pad.logical(self.shape,self.layout) if self.pad else self.shape)

  def __call__(self, *, rows=None, pad=None):
    """Python subscriptions cannot contain keyword arguments. Attach face options to the spec."""
    if self.layout is not TILED or self.shape[-2:] != (16,16) or self.pad or rows is pad is None:
      raise ValueError("face options require a full Tile spec")
    if rows is not None and (type(rows) is not int or rows not in (2,4,8)): raise ValueError("partial Tile rows must be 2, 4 or 8")
    shape = (*self.tiles,rows or 16,16)
    if pad is not None:
      if len(pad) != 2 or any(type(x) is not int or not 1 <= x <= d for x,d in zip(pad,shape[-2:])):
        raise ValueError(f"invalid padding extents {pad}")
      pad = Pad(*pad)
    return replace(self,shape=shape,pad=pad)

  def concrete(self, dims):
    shape = tuple(dims.get(d,d) for d in self.shape)
    if any(type(d) is not int or d < 1 for d in shape): raise ValueError(f"unbound or invalid dimension in {shape}")
    return replace(self,shape=shape)

class _Layout:
  def __init__(self, rows): self.rows = rows

  def __getitem__(self, key):
    dtype, *dims = key if isinstance(key,tuple) else (key,)
    if self.rows is None: return Spec(tuple(dims),dtype,layout=ROW_MAJOR)
    if self.rows == 1 and dtype in dtypes.bfps: raise ValueError("BFP requires full tiles")
    return Spec((*dims,stored_rows(self.rows,dtype),16),dtype)

Tile, Row, RowMajor = _Layout(16), _Layout(1), _Layout(None)

class SRAM:
  def __class_getitem__(cls, spec):
    if not isinstance(spec,Spec) or spec.space is not AddrSpace.GLOBAL: raise TypeError("SRAM expects a tensor spec")
    return replace(spec,space=AddrSpace.LOCAL)

def _groups(pattern, shape):
  """Preserve axis order. One stored axis can be a product of adjacent logical axes or vice versa."""
  if len(pattern) == len(shape):
    yield tuple(((d,),n) for d,n in zip(pattern,shape))
    return
  split = len(pattern) > len(shape)
  longer, shorter = (pattern,shape) if split else (shape,pattern)
  for cuts in combinations(range(1,len(longer)),len(shorter)-1):
    chunks = (longer[a:b] for a,b in zip((0,*cuts),(*cuts,len(longer))))
    yield tuple((chunk,n) if split else ((n,),prod(chunk)) for chunk,n in zip(chunks,shorter))

def _solve(group, known):
  dims = known.copy()
  for terms,total in group:
    missing = [d for d in terms if isinstance(d,str) and d not in dims]
    scale = prod(dims.get(d,d) for d in terms if d not in missing)
    if total % scale: return None
    size = total // scale
    if not missing and size != 1: return None
    if len(missing) == 1: dims[missing[0]] = size
    elif size == 1: dims.update(dict.fromkeys(missing,1))
  return dims

def _unify(pairs, dims):
  # Solve the obvious dimensions first. A second argument can disambiguate
  # a grouping of the first, so argument order must never select a layout.
  while True:
    before = len(dims)
    for name,spec,arg in pairs:
      candidates = [d for g in _groups(spec.shape,arg.shape) if (d := _solve(g,dims)) is not None]
      if not candidates: raise ValueError(f"{name}: shape {arg.shape} does not match {spec.shape} with {dims}")
      dims.update(set.intersection(*(set(d.items()) for d in candidates)))
    if len(dims) == before: break
  for name,spec,arg in pairs:
    missing = set(d for d in spec.shape if isinstance(d,str)) - dims.keys()
    if missing: raise ValueError(f"{name}: under-constrained dimensions {', '.join(sorted(missing))}")
    if prod(spec.concrete(dims).shape) != prod(arg.shape): raise ValueError(f"{name}: grouped shape changes element count")

class Signature:
  def __init__(self, fn):
    sig = signature(fn,eval_str=True)
    self.args = []
    self.rest = None
    self.dims = set()
    self.keywords = set()
    for p in sig.parameters.values():
      if p.kind is Parameter.KEYWORD_ONLY:
        self.keywords.add(p.name)
        continue
      if p.kind is Parameter.VAR_KEYWORD: raise TypeError("@kernel expects explicit configuration keywords")
      a = p.annotation
      if not isinstance(a,Spec) and a is not int and a is not Spec:
        raise TypeError(f"{fn.__name__}: annotate {p.name} with a tensor spec or int")
      if p.default is not Parameter.empty and (p.default is not None or a is int):
        raise TypeError("only optional tensors may default to None. Put configuration after *")
      if isinstance(a,Spec):
        if -1 in a.shape: raise ValueError("-1 is only for reshape. Name the dimension in a kernel signature")
        self.dims.update(d for d in a.shape if isinstance(d,str))
      if p.kind is Parameter.VAR_POSITIONAL: self.rest = p
      else: self.args.append(p)
    self.required = sum(p.default is Parameter.empty for p in self.args)

  def bind(self, args, config):
    dims = {k:config[k] for k in self.dims if k in config}
    for name,value in dims.items():
      if type(value) is not int or value < 1: raise ValueError(f"invalid dimension {name}={value!r}")
      if name not in self.keywords: del config[name]
    if not args:
      params = self.args[:self.required]
      if any(p.annotation is Spec for p in params): raise TypeError("expected concrete tensor arguments")
      return tuple(0 if p.annotation is int else p.annotation.concrete(dims) for p in params)
    extra = len(args)-len(self.args)
    if len(args) < self.required or extra > 0 and self.rest is None:
      raise TypeError(f"expected {len(self.args)} kernel arguments, got {len(args)}")
    params = self.args + [self.rest]*extra
    pairs = []
    for p,arg in zip(params,args):
      a = p.annotation
      if a is int:
        if type(arg) is not int or not -2**31 <= arg < 2**31: raise TypeError(f"{p.name}: expected a signed 32-bit integer")
        continue
      if not isinstance(arg,Spec): raise TypeError(f"{p.name}: expected a tensor")
      arg.concrete({})
      if a is Spec: continue  # Storage-polymorphic kernels specialize on the caller's full spec.
      for attr in ("dtype","layout","space"):
        if getattr(a,attr) is not getattr(arg,attr): raise TypeError(f"{p.name}: expected {attr} {getattr(a,attr)}, got {getattr(arg,attr)}")
      if a.pad != arg.pad: raise ValueError(f"{p.name}: mismatched padding")
      pairs.append((p.name,a,arg))
    _unify(pairs,dims)
    return tuple(replace(x,shape=p.annotation.concrete(dims).shape) if isinstance(p.annotation,Spec) else x for p,x in zip(params,args))
