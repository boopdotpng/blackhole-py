"""Kernel signatures, storage descriptors and strided views."""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from inspect import Parameter, signature
from itertools import accumulate, combinations, product
from operator import mul
from enum import Enum
from tinybh.arch import FACE_COLS, FACE_ROWS
from tinybh.dtype import AddrSpace, DType, DTypeUnion, dtypes
from tinybh.helpers import prod
from tinybh.kernel.validity import Validity
from tinybh.kernel.sym import Const, Sym, Var, sym

class Layout(Enum):
  TILED = "tiled"
  ROW_MAJOR = "row_major"

TILED, ROW_MAJOR = Layout
Range = tuple[int, int]  # half-open [lo, hi)

def check_range(dtype:DType, bounds:Range|None):
  if bounds is not None:
    lo, hi = bounds
    if type(lo) is not int or type(hi) is not int or dtype not in (dtypes.i32, dtypes.u32) or not (0 if dtype is dtypes.u32 else -2**31) <= lo < hi <= 2**31:
      raise ValueError("value_range requires a nonempty 32-bit integer interval [lo, hi)")

def _contiguous_strides(shape:tuple[int|Sym, ...]) -> tuple[int|Sym, ...]:
  return tuple(accumulate(shape[:0:-1], mul, initial=1))[::-1] if shape else ()

def storage_shape(shape, dtype):
  """Kernel and host shapes count logical faces. Only address arithmetic sees packed BFP bytes."""
  if dtype not in dtypes.bfps: return shape
  if shape[-2:] != (16,16): raise ValueError("BFP requires whole 16x16 faces")
  return (*shape[:-2], 17 if dtype is dtypes.bfp8 else 9, 16)

def public_shape(shape, dtype):
  return (*shape[:-2],16,16) if dtype in dtypes.bfps else shape

def storage_bytes(shape, dtype):
  return int(prod(storage_shape(shape,dtype))) * dtype.itemsize

def source_line(origin):
  from linecache import getline
  file,_,line = origin.rpartition(":")
  return getline(file,int(line)).strip() if line.isdigit() else ""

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
  mutable: bool = False
  result: Spec|None = None
  core_mask: int|None = None
  valid: Validity|None = None

  def __post_init__(self):
    if not self.shape or any(type(n) is not int or n < 1 for n in self.shape): raise ValueError(f"invalid shape {self.shape}")
    if not isinstance(self.layout, Layout): raise TypeError("expected TILED or ROW_MAJOR")
    check_range(self.dtype, self.value_range)

  tag = property(lambda self: self.name or (f"p{self.slot}" if self.is_param else f"b{self.id}"))
  public_shape = property(lambda self: self.result.shape if self.result else public_shape(self.shape, self.dtype))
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

  @property
  def diagnostic(self):
    if not self.origin: return self.tag
    code = source_line(self.origin)
    return f"{self.tag} ({self.origin}{'  '+code if code else ''})"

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

  format: Layout|None = None

  layout = property(lambda self: self.format or self.buf.layout)
  @property
  def valid(self):
    return self.buf.valid.project(self,public_shape(self.shape,self.dtype)) if self.buf.valid and self.shape else None
  @property
  def logical_shape(self):
    return p.logical(self.shape) if (p := self.valid) else self.shape
  def _check_tail(self, shape, strides):
    if not self.buf.valid or self.shape[-2:] == shape[-2:] and self.strides[-2:] == strides[-2:]: return
    if (self.layout is TILED and self.dtype not in dtypes.bfps and len(shape) >= 2 and
        shape[-1] == FACE_COLS and shape[-2] in FACE_ROWS and shape[-2] <= self.buf.shape[-2] and
        strides[-2:] == (FACE_COLS,1)): return
    raise ValueError("cannot reinterpret a padded face")
  def _scalar(self) -> Var:
    if not self.buf.l1 or self.numel != 1 or self.dtype.itemsize != 4:
      raise ValueError(f"expected a 32-bit L1 scalar, got {self.render()}")
    lo, hi = (self.buf.value_range if self.dtype == self.buf.dtype else None) or (-2**31, 2**31)
    return Var(f"sc_{self.buf.id}", lo, hi - 1, "scalar", ref=self)
  faces = property(lambda self: int(prod(self.shape[:-2])))
  rows = property(lambda self: int(self.shape[-2]))
  ndim = property(lambda self: len(self.shape))
  space = property(lambda self: self.buf.space)
  numel = property(lambda self: prod(self.shape) if self.shape else 1)
  nbytes = property(lambda self: self.numel * self.dtype.itemsize)

  @property
  def regrouped(self):
    # Each Dst face starts at a multiple of 16 rows regardless of its height.
    return (self.buf.dst and (self.rows != self.buf.shape[-2] or not self.is_contiguous()
                              or int(self.offset) % (self.rows*FACE_COLS) != 0))

  def dst_rows(self):
    """Row indices relative to the original allocation, in view iteration order."""
    if self.checks or not isinstance(self.offset,Const) or self.shape[-1] != FACE_COLS or self.strides[-1] != 1:
      raise ValueError(f"expected static, whole Dst rows in {self.render()}")
    if int(self.offset)%FACE_COLS or any(s%FACE_COLS for s in self.strides[:-1]):
      raise ValueError(f"misaligned Dst row in {self.render()}")
    runs = (range(0,d*s,s) for d,s in zip(self.shape[:-1],self.strides[:-1]))
    return ((int(self.offset)+sum(parts))//FACE_COLS for parts in product(*runs))

  def __getitem__(self, idx) -> View:
    idxs = idx if isinstance(idx, tuple) else (idx,)
    if any(x is Ellipsis for x in idxs):
      pos = idxs.index(Ellipsis)
      idxs = idxs[:pos] + (slice(None),) * (self.ndim+1-len(idxs)) + idxs[pos+1:]
    if len(idxs) > self.ndim: raise IndexError(f"too many indices ({len(idxs)}) for shape {self.shape}")
    idxs += (slice(None),) * (self.ndim-len(idxs))
    shape, strides, off, checks = [], [], self.offset, list(self.checks)
    def require(*conds): checks.extend(c for c in conds if not c.vmin)
    def bound(dim, x, default, name):
      if x is None: return default
      val = dim+x if isinstance(x,int) and x<0 else x
      if isinstance(dim,int) and isinstance(val,int) and not 0 <= val <= dim:
        raise IndexError(f"slice {name} {x} out of bounds for dim {dim} in {self.render()}")
      return val
    for dim, stride, ix in zip(self.shape, self.strides, idxs):
      if isinstance(ix, slice):
        step = 1 if ix.step is None else ix.step
        if not isinstance(step, int) or step <= 0: raise ValueError(f"only positive integer slice steps supported, got {step}")
        start, stop = bound(dim,ix.start,0,"start"), bound(dim,ix.stop,dim,"stop")
        require(sym(start) >= 0, sym(stop) <= dim)
        length = (stop-start+(step-1))//step if step>1 else stop-start
        if isinstance(length,Const): length = int(length)
        if isinstance(length,int) and length<0: raise IndexError(f"empty/negative slice {ix} for dim {dim} in {self.render()}")
        shape.append(length)
        ns = stride*step
        strides.append(int(ns) if isinstance(ns,Const) else ns)
        ix = start
      else:
        if isinstance(ix, View):
          if not dtypes.is_int(ix.dtype): raise TypeError("indirect indexing requires an integer")
          ix = ix._scalar()
        orig = ix
        ix = sym(dim+ix if isinstance(ix,int) and ix<0 else ix)
        if isinstance(dim,int) and (ix.vmax<0 or ix.vmin>=dim):
          desc = str(orig) if isinstance(ix,Const) else f"{ix} (bounds [{ix.vmin}, {ix.vmax}])"
          raise IndexError(f"index {desc} out of bounds for dim {dim} in {self.render()}")
        require(ix >= 0, ix < dim)
      off += sym(ix) * stride
    if not shape and self.buf.valid:
      face = prod(self.buf.shape[-2:])
      r,c = self.buf.valid.at(off // face)
      if (off % face // FACE_COLS >= r).vmax or (off % FACE_COLS >= c).vmax:
        raise IndexError("element selection may address inactive padding")
    else: self._check_tail(tuple(shape),tuple(strides))
    return replace(self, shape=tuple(shape), offset=off, strides=tuple(strides), checks=tuple(checks))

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
    contiguous = _contiguous_strides(target)
    self._check_tail(target, contiguous)
    # Coalesce contiguous runs of the current view, then split them across target dims.
    runs = self.runs()
    if not runs or len(runs) == 1 and runs[0][1] == 1:
      return replace(self, shape=target, strides=contiguous)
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
    if self.buf.valid: raise ValueError("cannot bitcast a padded view")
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

  def row_runs(self):
    """Strided outer dimensions and the number of contiguous elements per row."""
    runs = self.runs()
    width = runs.pop()[0] if runs and runs[-1][1] == 1 else 1
    return runs, width

  def is_contiguous(self) -> bool: return not self.row_runs()[0]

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
  dtype: DType|DTypeUnion
  space: AddrSpace = AddrSpace.GLOBAL
  name: str = field(default="", compare=False)
  layout: Layout = TILED
  value_range: Range|None = None
  core_mask: int|None = None
  valid: Validity|None = None

  mutable: bool = False

  def __post_init__(self):
    if not isinstance(self.dtype,(DType,DTypeUnion)): raise TypeError("expected a storage dtype")
    if self.space not in (AddrSpace.GLOBAL, AddrSpace.LOCAL): raise ValueError("expected DRAM or SRAM storage")
    if not isinstance(self.layout,Layout): raise TypeError("expected TILED or ROW_MAJOR")
    if not self.shape or any(not (type(d) is int and (d > 0 or d == -1) or isinstance(d,str) and d.isidentifier()) for d in self.shape):
      raise ValueError(f"invalid dimensions {self.shape}")

  tiles = property(lambda self: self.shape[:-2] if self.layout is TILED else self.shape)

  face = property(lambda self: self.shape[-2:] if self.layout is TILED else None)
  nbytes = property(lambda self: storage_bytes(self.shape,self.dtype))
  logical_shape = property(lambda self: self.valid.logical(self.shape) if self.valid else self.shape)

  def __call__(self, *, rows=None, valid=None):
    """Python subscriptions cannot contain keyword arguments. Attach face options to the spec."""
    if self.layout is not TILED or self.valid or rows is valid is None:
      raise ValueError("face options require a Tile or Row spec")
    if rows is not None and (self.face != (16,16) or type(rows) is not int or rows not in FACE_ROWS):
      raise ValueError(f"Tile rows must be one of {FACE_ROWS}")
    if rows not in (None,16) and _has_bfp(self.dtype): raise ValueError("BFP requires full tiles")
    shape = (*self.tiles,rows or self.face[0],FACE_COLS)
    return replace(self,shape=shape,valid=Validity.make(shape,valid) if valid is not None else None)

  def concrete(self, dims):
    if isinstance(self.dtype,DTypeUnion): raise TypeError(f"provide a concrete tensor to specialize {self.dtype}")
    shape = tuple(dims.get(d,d) for d in self.shape)
    if any(type(d) is not int or d < 1 for d in shape): raise ValueError(f"unbound or invalid dimension in {shape}")
    return replace(self,shape=shape)

def _has_bfp(dtype):
  return not dtype.choices.isdisjoint(dtypes.bfps) if isinstance(dtype,DTypeUnion) else dtype in dtypes.bfps

class _Layout:
  def __init__(self, rows): self.rows = rows

  def __getitem__(self, key):
    dtype, *dims = key if isinstance(key,tuple) else (key,)
    if self.rows != 16 and _has_bfp(dtype): raise ValueError("BFP requires full tiles")
    if self.rows is None: return Spec(tuple(dims),dtype,layout=ROW_MAJOR)
    return Spec((*dims,self.rows,FACE_COLS),dtype)

Tile, Row, RowMajor = _Layout(16), _Layout(1), _Layout(None)

class L1:
  def __class_getitem__(cls, spec):
    if not isinstance(spec,Spec) or spec.space is not AddrSpace.GLOBAL: raise TypeError("L1 expects a tensor spec")
    return replace(spec,space=AddrSpace.LOCAL)

class Mut:
  def __class_getitem__(cls, spec):
    if spec is Spec: return cls
    if not isinstance(spec,Spec) or spec.mutable: raise TypeError("Mut expects a tensor spec")
    return replace(spec,mutable=True)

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
      candidates = [d for g in _groups(spec.tiles or (1,),arg.tiles or (1,)) if (d := _solve(g,dims)) is not None]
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
      if not isinstance(a,Spec) and a not in (int,Spec,Mut):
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
      if any(p.annotation in (Spec,Mut) for p in params): raise TypeError("expected concrete tensor arguments")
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
      if a in (Spec,Mut): continue  # Specialize on the caller's storage, never its write permission.
      if isinstance(a.dtype, DTypeUnion):
        if arg.dtype not in a.dtype.choices: raise TypeError(f"{p.name}: expected dtype {a.dtype}, got {arg.dtype}")
        a = replace(a,dtype=arg.dtype)
      for attr in ("dtype","layout","space"):
        if getattr(a,attr) is not getattr(arg,attr): raise TypeError(f"{p.name}: expected {attr} {getattr(a,attr)}, got {getattr(arg,attr)}")
      if a.face != arg.face:
        raise ValueError(f"{p.name}: face {arg.face} does not match {a.face}. Use a tensor view to change face height")
      if a.valid != arg.valid: raise ValueError(f"{p.name}: mismatched logical extents")
      pairs.append((p.name,a,arg))
    _unify(pairs,dims)
    def bind_one(a,x):
      if a is int: return x
      if a in (Spec,Mut): return replace(x, mutable=a is Mut)
      return replace(x,shape=replace(a,dtype=x.dtype).concrete(dims).shape,mutable=a.mutable)
    return tuple(bind_one(p.annotation,x) for p,x in zip(params,args))
