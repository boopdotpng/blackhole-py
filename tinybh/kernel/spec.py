"""Kernel parameter contracts. Only ordinary Python annotations are inspected."""
from __future__ import annotations
from dataclasses import dataclass, field, replace
from inspect import Parameter, signature
from itertools import combinations
from math import prod
from tinybh.dtype import AddrSpace, DType, dtypes
from tinybh.kernel.view import Layout, Pad, Range, ROW_MAJOR, TILED, stored_rows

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

  @property
  def tiles(self): return self.shape[:-2] if self.layout is TILED else self.shape

  @property
  def logical_shape(self): return self.pad.logical(self.shape,self.layout) if self.pad else self.shape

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
      for field in ("dtype","layout","space"):
        if getattr(a,field) is not getattr(arg,field): raise TypeError(f"{p.name}: expected {field} {getattr(a,field)}, got {getattr(arg,field)}")
      if a.pad != arg.pad: raise ValueError(f"{p.name}: mismatched padding")
      pairs.append((p.name,a,arg))
    _unify(pairs,dims)
    return tuple(replace(x,shape=p.annotation.concrete(dims).shape) if isinstance(p.annotation,Spec) else x for p,x in zip(params,args))
