"""Compact math, dtype, movement, and creation mixin shared by UOp and Tensor."""
from __future__ import annotations
import functools, math, operator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Self, Sequence
from tinybh.dtype import ConstType, DType, DTypeLike, Invalid, dtypes, commit_int, least_upper_dtype, strong_dtype, sum_acc_dtype, to_dtype, weak_dtype
from tinybh.helpers import all_int, argfix, argsort, canonicalize_device, ceildiv, dedup, flatten, make_tuple, prod, round_up
from tinybh.ir import Ops

@dataclass(frozen=True)
class SpecIota:
  """Semantic 0..n-1 index vector primitive for Lean Tensor specs."""
  n: int
  start: int = 0
  step: int = 1

@dataclass(frozen=True)
class SpecTopK:
  """Semantic top-k primitive with explicit tie-breaking policy."""
  k: int
  dim: int
  largest: bool = True
  ties: str = "lowest_index"
  output: Literal["values", "indices"] = "values"

@dataclass(frozen=True)
class SpecContract:
  """Logical precision/accuracy contract attached to a Tensor spec node."""
  name: str
  storage: DType|None = None
  accumulate: DType|None = None
  full_product: bool = False
  max_abs_err: tuple[int, int]|None = None  # exact rational (num, den)
  max_rel_err: tuple[int, int]|None = None  # exact rational (num, den)

def _spec_call(code, shape:tuple, dtype:DType, *args:UOp) -> UOp:
  from tinybh.ir.ops import UOp
  proto = UOp.param(-1, dtype, prod(shape)).reshape(shape) if shape else UOp.param(-1, dtype, ())
  return UOp.native(code, proto).call(*args)

if TYPE_CHECKING:
  from tinybh.ir.ops import UOp, sint

def remint(u:UOp, dt:DType) -> UOp:
  return u.ccast(dt) if u.op is Ops.CONST else u.replace(src=(remint(u.src[0], dt),)+u.src[1:])

def _promote(t, out_dtype:DType):
  if t.dtype is out_dtype or t._uop.base.is_invalid: return t
  if t.dtype in dtypes.weaks and t._uop.base.op is Ops.CONST:
    return t if t.dtype == (dt:=weak_dtype(out_dtype)) else t._wrap_uop(remint(t._uop, dt))
  return t.cast(out_dtype)

class Mixin:
  # required by subclasses (UOp, Tensor)
  @property
  def _uop(self) -> UOp: raise NotImplementedError
  @classmethod
  def _wrap_uop(cls, u:UOp) -> Self: raise NotImplementedError
  def alu(self, op:Ops, *src:Self) -> Self: raise NotImplementedError
  def _mop(self, op:Ops, arg) -> Self: raise NotImplementedError
  def _rop(self, op:Ops, axis:tuple[int, ...]) -> Self: raise NotImplementedError
  @staticmethod
  def const(b, dtype=None): raise NotImplementedError

  # **** dtype ****
  @property
  def dtype(self) -> DType: return self._uop.dtype
  def commit_dtype(self, default_int:DType|None=None) -> DType:
    return commit_int(self._uop.vmin, self._uop.vmax, default_int) if self.dtype is dtypes.weakint else strong_dtype(self.dtype)
  def cast(self, dtype:DTypeLike) -> Self:
    return self if self.dtype == (dt:=to_dtype(dtype)) else self._wrap_uop(self._uop.alu(Ops.CAST, arg=dt))
  def bitcast(self, dtype:DTypeLike) -> Self:
    dt = to_dtype(dtype)
    if self.dtype in dtypes.weaks or dt in dtypes.weaks: raise RuntimeError(f"bitcast requires concrete dtypes, got {self.dtype} -> {dt}")
    return self if self.dtype == dt else self._wrap_uop(self._uop.alu(Ops.BITCAST, arg=dt))
  def element_size(self) -> int:
    if self.dtype in dtypes.weaks: raise RuntimeError(f"element_size requires a concrete dtype, got {self.dtype}")
    return self.dtype.itemsize
  def is_floating_point(self) -> bool: return dtypes.is_float(self.dtype)
  def float(self) -> Self: return self.cast(dtypes.float32)
  def half(self) -> Self: return self.cast(dtypes.float16)
  def int(self) -> Self: return self.cast(dtypes.int32)
  def bool(self) -> Self: return self.cast(dtypes.bool)
  def bfloat16(self) -> Self: return self.cast(dtypes.bfloat16)
  def double(self) -> Self: return self.cast(dtypes.double)
  def long(self) -> Self: return self.cast(dtypes.long)
  def short(self) -> Self: return self.cast(dtypes.short)

  # **** shape & movement ****
  @property
  def shape(self) -> tuple[sint, ...]: return self._uop.shape
  @property
  def device(self) -> str|tuple[str, ...]|None: return self._uop.device
  @property
  def ndim(self) -> int: return len(self.shape)
  def numel(self) -> sint: return prod(self.shape)
  @property
  def max_shape(self) -> tuple[int, ...]:
    from tinybh.ir.ops import to_max_shape
    return to_max_shape(self.shape)
  def max_numel(self) -> int: return prod(self.max_shape)
  def nbytes(self) -> int: return self.max_numel() * self.element_size()
  def size(self, dim:int|None=None) -> sint|tuple[sint, ...]: return self.shape if dim is None else self.shape[dim]

  def _normalize_indices(self, indices:list) -> list:
    if len(ell := [i for i,x in enumerate(indices) if x is Ellipsis]) > 1: raise IndexError("indices can only have a single ellipsis")
    num_real = len(indices) - len(ell) - sum(1 for i in indices if i is None)
    if num_real > self.ndim: raise IndexError(f"too many indices ({num_real}) for {self.ndim}D")
    fill_idx = ell[0] if ell else len(indices)
    indices[fill_idx:fill_idx+1] = [slice(None)] * (self.ndim - num_real)
    return indices

  def _resolve_dim(self, dim:int, *, extra:int=0) -> int:
    total = self.ndim + extra
    if not -max(1, total) <= dim <= max(1, total) - 1: raise IndexError(f"{dim=} out of range {[-max(1, total), max(1, total) - 1]}")
    return dim + total if dim < 0 else dim

  def _parse_view_index(self, index, size:sint) -> dict:
    from tinybh.ir.ops import UOp, resolve, sint
    match index:
      case None: return {"size":1, "boundary":(0,1), "stride":1, "collapse_dim":False}
      case int() | UOp():
        if resolve(index >= size, False) or resolve(index < -size, False): raise IndexError(f"{index=} is out of bounds with {size=}")
        b = (index < 0).where(index + size, index) if isinstance(index, UOp) else index + size if index < 0 else index
        return {"size":size, "boundary":(b, b+1), "stride":1, "collapse_dim":True}
      case slice():
        if not all(s is None or isinstance(s, sint) for s in (index.start, index.stop, index.step)):
          raise TypeError(f"slice {index=} is not supported")
        if resolve(index.step == 0, False): raise ValueError(f"{index=} cannot have 0 as step")
        start, stop = 0 if index.start is None else index.start, size if index.stop is None else index.stop
        step = 1 if index.step is None else index.step
        if isinstance(start, int) and start < 0: start = start + size
        if isinstance(stop, int) and stop < 0: stop = stop + size
        if all_int((start, stop, step)):
          *bound, stride = index.indices(int(size.vmax) if isinstance(size, UOp) else size)
          bound = [0, 0] if stride * (bound[1] - bound[0]) < 0 else ([bound[1]+1, bound[0]+1] if stride < 0 else bound)
          return {"size":ceildiv(bound[1]-bound[0], abs(stride)), "boundary":tuple(bound), "stride":stride, "collapse_dim":False}
        if resolve(step == 1, False) and resolve((stop-start) >= 0, False):
          return {"size":stop-start, "boundary":(start, stop), "stride":step, "collapse_dim":False}
        raise TypeError(f"slice {index=} is not supported")
      case _: raise IndexError(f"{type(index).__name__} indexing is not supported")

  def __getitem__(self, indices) -> Self:
    idx = [indices] if not isinstance(indices, tuple) else list(indices)
    mops, dim = [], 0
    for index in self._normalize_indices(idx):
      size = 1 if index is None else self.shape[dim]
      mops.append(self._parse_view_index(index, size))
      if index is not None: dim += 1
    x = self.reshape(tuple(m["size"] for m in mops)) if any(i is None for i in idx) else self
    x = x.shrink(tuple(m["boundary"] for m in mops)).flip(tuple(i for i, m in enumerate(mops) if m["stride"] < 0))
    strides = tuple(abs(m["stride"]) for m in mops)
    if any(st != 1 for st in strides):
      if not all_int(x.shape): raise RuntimeError("symbolic shape not supported")
      x = x.pad_to(tuple(round_up(s, st) for s, st in zip(x.shape, strides)))
      x = x.reshape(tuple(flatten((s // st, st) for s, st in zip(x.shape, strides))))
      x = x.shrink_to(tuple(flatten((s, 1) for s in x.shape[::2]))).reshape(x.shape[::2])
    return x.reshape(tuple(s for s, m in zip(x.shape, mops) if not m["collapse_dim"]))

  def _broadcast_to(self, new_shape:tuple[sint, ...]) -> Self:
    from tinybh.ir.ops import _align_left, broadcast_axes
    if self.shape == new_shape: return self
    if self.ndim > len(new_shape): return self._broadcast_to(_align_left(self.shape, new_shape)[1]).reshape(new_shape)
    shape, _ = _align_left(self.shape, new_shape)
    if not all(s == ns or s == 1 for s, ns in zip(shape, new_shape)): raise ValueError(f"cannot broadcast {self.shape} to {new_shape=}")
    expand_at = broadcast_axes(self.shape, new_shape)
    kept = tuple(i for i in range(len(new_shape)) if i not in expand_at)
    expanded = self.reshape(tuple(shape[i] for i in kept))._mop(Ops.EXPAND, arg=tuple(new_shape[i] for i in expand_at))
    return expanded.permute(argsort(expand_at + kept))

  def expand(self, shape, *args) -> Self:
    from tinybh.ir.ops import _align_left
    return self._broadcast_to(tuple(f if to in (-1, None) else to for f, to in zip(*_align_left(self.shape, argfix(shape, *args)))))

  def reshape(self, shape, *args) -> Self:
    new_shape = tuple(s if s is not None else self.shape[i] for i, s in enumerate(argfix(shape, *args)))
    if (c := new_shape.count(-1)) > 1: raise RuntimeError(f"only one dimension can be inferred using -1, getting {new_shape}")
    if c: new_shape = tuple(-prod(self.shape) // prod(new_shape) if s == -1 else s for s in new_shape)
    if prod(self.shape) != prod(new_shape): raise ValueError(f"size mismatch, can't reshape ({self.shape}) -> ({new_shape})")
    return self._mop(Ops.RESHAPE, arg=new_shape)

  def view(self, shape, *args) -> Self: return self.reshape(shape, *args)
  def pad(self, arg:tuple[tuple[sint, sint]|None, ...]) -> Self:
    if self.ndim != len(arg): raise ValueError(f"{self.ndim=} != {len(arg)=}")
    return self._mop(Ops.PAD, tuple((x[0], s+x[0]+x[1]) if x is not None else (0, s) for x, s in zip(arg, self.shape)))
  def shrink(self, arg:tuple[tuple[sint, sint]|None, ...]) -> Self:
    if self.ndim != len(arg): raise ValueError(f"{self.ndim=} != {len(arg)=}")
    return self._mop(Ops.SHRINK, arg=[(x[0], x[1]-x[0]) if x is not None else (0, s) for x, s in zip(arg, self.shape)])
  def shrink_to(self, shape, *args) -> Self: return self.shrink(tuple(None if ns is None else (0, ns) for ns in argfix(shape, *args)))
  def pad_to(self, shape, *args) -> Self:
    return self._mop(Ops.PAD, tuple((0, s if ns is None else ns) for s, ns in zip(self.shape, argfix(shape, *args), strict=True)))
  def permute(self, order, *args) -> Self:
    order_arg = tuple(self._resolve_dim(x) for x in argfix(order, *args))
    if sorted(order_arg) != list(range(self.ndim)): raise RuntimeError(f"order is not a valid permutation, getting {order_arg}")
    return self._mop(Ops.PERMUTE, arg=order_arg)
  def transpose(self, dim0=1, dim1=0) -> Self:
    order = list(range(self.ndim))
    order[dim0], order[dim1] = order[dim1], order[dim0]
    return self.permute(order)
  @property
  def T(self) -> Self: return self.transpose()
  def squeeze(self, dim:int|Sequence[int]|None=None) -> Self:
    dims = range(self.ndim) if dim is None else [self._resolve_dim(d) for d in make_tuple(dim, 1)]
    return self.reshape(tuple(s for i, s in enumerate(self.shape) if i not in dims or s != 1))
  def unsqueeze(self, dim:int) -> Self:
    dim = self._resolve_dim(dim, extra=True)
    return self.reshape(self.shape[:dim] + (1,) + self.shape[dim:])
  def flatten(self, start_dim=0, end_dim=-1) -> Self:
    start_dim, end_dim = self._resolve_dim(start_dim), self._resolve_dim(end_dim)
    return self.reshape(self.shape[:start_dim] + (prod(self.shape[start_dim:end_dim+1]),) + self.shape[end_dim+1:])
  def unflatten(self, dim:int, sizes:tuple[int, ...]) -> Self:
    dim = self._resolve_dim(dim)
    return self.reshape(self.shape[:dim] + sizes + self.shape[dim+1:])
  def flip(self, axis, *args) -> Self:
    from tinybh.ir.ops import resolve
    axis_arg = tuple(self._resolve_dim(x) for x in argfix(axis, *args))
    if len(axis_arg) != len(dedup(axis_arg)): raise RuntimeError(f"dim can appear at most once, getting {axis_arg}")
    ret = self
    for ax in axis_arg:
      if resolve((n:=ret.shape[ax]) <= 1, False): continue
      x = ret.transpose(0, ax)
      bounds, crop = (None,) * (x.ndim-1), tuple((0, s) for s in x.shape[1:])
      tail = tuple(s if resolve(s > 0, False) else s+1 for s in x.shape[1:])
      m, tail_pad = n if resolve(n >= 2, False) else n+2, tuple((0, s) for s in tail)
      x = x._mop(Ops.PAD, ((0, m),)+tail_pad).reshape(m, 1, *tail)
      x = x._mop(Ops.PAD, ((0, m), (0, m-1))+tail_pad).reshape(m*(m-1), *tail)
      x = x._mop(Ops.PAD, ((m-1, m*m),)+tail_pad).reshape(m, m, *tail).transpose(0, 1).reshape(m*m, *tail)
      x = x._mop(Ops.SHRINK, ((m-1, m*(m-1)),)+tail_pad).reshape(m, m-1, *tail)
      x = x.shrink((None, (0, 1))+bounds).reshape(m, *tail)
      ret = x.shrink(((m-n, m),)+crop).transpose(0, ax)
    return ret
  def stack(self, *args:Self, dim:int=0) -> Self:
    tensors = argfix(self, *args)
    dim = tensors[0]._resolve_dim(dim, extra=True)
    assert all(t.shape == tensors[0].shape for t in tensors), f"all shapes must match for stack, got {[t.shape for t in tensors]}"
    ret = tensors[0]._mop(Ops.STACK, arg=tuple(t._uop for t in tensors[1:]))
    return ret.permute(tuple(range(1, dim+1)) + (0,) + tuple(range(dim+1, ret.ndim)))
  def split(self, sizes:int|Sequence[int], dim:int=0) -> tuple[Self, ...]:
    dim = self._resolve_dim(dim)
    sz = self.shape[dim]
    assert isinstance(sz, int)
    if isinstance(sizes, int): sizes = [min(sizes, sz - i) for i in range(0, sz, sizes)]
    out, off = [], 0
    for s in sizes:
      out.append(self.shrink(tuple((off, off+s) if i == dim else None for i in range(self.ndim))))
      off += s
    return tuple(out)
  def chunk(self, chunks:int, dim:int=0) -> tuple[Self, ...]:
    dim = self._resolve_dim(dim)
    sz = self.shape[dim]
    assert isinstance(sz, int)
    return self.split(ceildiv(sz, chunks), dim=dim)
  def repeat(self, repeats, *args) -> Self:
    reps = argfix(repeats, *args)
    base = (1,) * (len(reps) - self.ndim) + self.shape
    return self.reshape(tuple(x for s in base for x in (1, s))).expand(tuple(x for r, s in zip(reps, base) for x in (r, s))).reshape(tuple(r*s for r, s in zip(reps, base)))

  # **** creation ****
  def const_like(self, b:ConstType, dtype:DType|None=None) -> Self: return self._wrap_uop(self._uop.const_like(b, dtype))
  @classmethod
  def empty(cls, *shape, device:str|tuple[str, ...]|None=None, dtype:DTypeLike|None=None, axis:int|None=None) -> Self:
    from tinybh.ir.ops import UOp
    dt = to_dtype(dtype) if dtype is not None else dtypes.default_float
    if dt in dtypes.weaks: raise RuntimeError(f"cannot create storage for weak dtype {dt}")
    new_shape, dev = argfix(*shape), canonicalize_device(device)
    if axis is not None and isinstance(dev, tuple):
      axis = range(max(1, len(new_shape)))[axis]
      if new_shape:
        if new_shape[axis] % len(dev) != 0: raise RuntimeError(f"can't split {new_shape} on axis {axis} over {dev}")
        local = tuple(s//len(dev) if i == axis else s for i,s in enumerate(new_shape))
        return cls._wrap_uop(cls.empty(*local, device=dev, dtype=dt)._uop.unshard(axis))
    return cls._wrap_uop(UOp.alloc(new_shape, dt, device=dev, bind_on_realize=True))
  def empty_like(self, dtype:DTypeLike|None=None, device:str|tuple[str, ...]|None=None) -> Self:
    return self._wrap_uop(self._uop.empty_like(dtype, device))
  @classmethod
  def invalids(cls, *shape, device:str|tuple[str, ...]|None=None, dtype:DTypeLike|None=None) -> Self:
    return cls.full(argfix(*shape), Invalid, dtype=dtype, device=device)
  @classmethod
  def full(cls, shape:tuple[sint, ...], fill_value:ConstType|UOp, dtype:DTypeLike|None=None,
           device:str|tuple[str, ...]|None=None, buffer=True, axis:int|None=None) -> Self:
    from tinybh.ir.ops import UOp
    if axis is not None and (isinstance(fill_value, UOp) or not buffer): raise RuntimeError("axis requires scalar fill_value and buffer=True")
    new_shape = argfix(shape)
    dt = to_dtype(dtype) if dtype is not None else fill_value.dtype if isinstance(fill_value, UOp) else dtypes.from_py(fill_value)
    val = cls.const(fill_value, dt).expand(new_shape)
    if not buffer: return val
    ret = cls.empty(new_shape, device=device, dtype=val.commit_dtype() if dt in dtypes.weaks else dt, axis=axis) if axis is not None else \
          val.empty_like(None if dt in dtypes.weaks else dt, device)
    return cls._wrap_uop(ret._uop.after(ret._uop.store(val._uop)))
  def full_like(self, fill_value:ConstType, dtype:DTypeLike|None=None, device:str|tuple[str, ...]|None=None, buffer=True) -> Self:
    if isinstance(self.device, tuple) and buffer:
      if device is not None: raise RuntimeError("cannot specify `device` on `*_like` of a multi device tensor")
      return self.full(self.shape, fill_value, dtype=dtype or self.dtype, device=self.device, axis=self._uop.axis)
    return self.full(self.shape, fill_value, dtype=dtype or self.dtype, device=self.device if device is None else device, buffer=buffer)
  @classmethod
  def zeros(cls, *shape, **kwargs) -> Self: return cls.full(argfix(*shape), 0.0, **kwargs)
  def zeros_like(self, **kwargs) -> Self: return self.full_like(0, **kwargs)
  @classmethod
  def ones(cls, *shape, **kwargs) -> Self: return cls.full(argfix(*shape), 1.0, **kwargs)
  def ones_like(self, **kwargs) -> Self: return self.full_like(1, **kwargs)

  # **** elementwise & UOp ALU operators ****
  def ufix(self, x:Self|ConstType|UOp) -> Self:
    return x if isinstance(x, Mixin) and x._uop is not x else self.const(x)  # type: ignore[return-value]
  def _broadcasted(self, y:Self|ConstType|UOp, reverse:bool=False) -> tuple[Self, Self]:
    y = self.ufix(y)
    x = y.ufix(self)
    if reverse: x, y = y, x
    out_dtype = least_upper_dtype(x.dtype, y.dtype)
    return _promote(x, out_dtype), _promote(y, out_dtype)
  def _binop(self, op:Ops, x:Self|ConstType, reverse:bool) -> Self:
    lhs, rhs = self._broadcasted(x, reverse)
    return lhs.alu(op, rhs)
  def usum(self, *uops) -> Self: return functools.reduce(operator.add, argfix(*uops), self)
  def uprod(self, *uops) -> Self: return functools.reduce(operator.mul, argfix(*uops), self)
  def uand(self, *uops) -> Self: return functools.reduce(operator.and_, argfix(*uops), self)
  def detach(self) -> Self: return self.alu(Ops.DETACH)
  def logical_not(self) -> Self: return self.cast(dtypes.bool).eq(False)
  def contiguous(self) -> Self:
    from tinybh.ir.ops import StageOpts
    uop = self._uop
    if self.dtype in dtypes.weaks or uop.op is Ops.STAGE or self.device is None or uop.has_buffer_identity(): return self
    return self._wrap_uop(uop.stage(arg=StageOpts(self.device)))
  def neg(self) -> Self: return self.logical_not() if self.dtype == dtypes.bool else self * (-1)
  def add(self, x:Self|ConstType, reverse:bool=False) -> Self: return self._binop(Ops.ADD, x, reverse)
  def sub(self, x:Self|ConstType, reverse:bool=False) -> Self:
    a, b = self._broadcasted(x, reverse)
    return a.alu(Ops.ADD, -b)
  def mul(self, x:Self|ConstType, reverse:bool=False) -> Self: return self._binop(Ops.MUL, x, reverse)
  def bitwise_not(self) -> Self:
    if self.dtype == dtypes.bool: return self.logical_not()
    return (self ^ self.dtype.max) if dtypes.is_unsigned(self.dtype) else (self ^ -1)
  def bitwise_and(self, x:Self|ConstType, reverse:bool=False) -> Self: return self._binop(Ops.AND, x, reverse)
  def bitwise_or(self, x:Self|ConstType, reverse:bool=False) -> Self: return self._binop(Ops.OR, x, reverse)
  def bitwise_xor(self, x:Self|ConstType, reverse:bool=False) -> Self: return self._binop(Ops.XOR, x, reverse)
  def mod(self, x:Self|ConstType, reverse:bool=False) -> Self:
    a, b = self._broadcasted(x, reverse)
    if dtypes.is_int(a.dtype) and dtypes.is_int(b.dtype): return a.alu(Ops.MOD, b)
    return a - a.div(b, rounding_mode="floor") * b
  def fmod(self, x:Self|ConstType) -> Self:
    a, b = self._broadcasted(x)
    if dtypes.is_int(a.dtype) and dtypes.is_int(b.dtype): return a.alu(Ops.TRUNCMOD, b)
    return a - a.div(b, rounding_mode="trunc") * b
  def div(self, x:Self|ConstType|UOp, reverse:bool=False, rounding_mode:Literal["trunc", "floor"]|None=None) -> Self:
    a, b = self._broadcasted(x, reverse)
    if dtypes.is_int(a.dtype) and dtypes.is_int(b.dtype):
      if rounding_mode == "trunc": return a.alu(Ops.TRUNCDIV, b)
      if rounding_mode == "floor": return a.alu(Ops.DIV, b)
    if dtypes.is_int(a.dtype) or a.dtype == dtypes.bool: a = a.cast(dtypes.default_float)
    d = a.alu(Ops.MUL, b.reciprocal())
    if rounding_mode is None: return d
    if rounding_mode == "trunc": return d.trunc()
    if rounding_mode == "floor": return d.floor()
    raise RuntimeError(f"{rounding_mode=} is not supported")
  def lshift(self, x:Self|int, reverse:bool=False) -> Self: return self._binop(Ops.SHL, x, reverse)
  def rshift(self, x:Self|int, reverse:bool=False) -> Self: return self._binop(Ops.SHR, x, reverse)
  def eq(self, x:Self|ConstType) -> Self: return self._binop(Ops.CMPEQ, x, False)
  def ne(self, x:Self|ConstType) -> Self: return self.eq(x).logical_not()
  def maximum(self, x:Self|ConstType) -> Self: return self._binop(Ops.MAX, x, False)
  def minimum(self, x:Self|ConstType) -> Self:
    t, x = self._broadcasted(x)
    if dtypes.is_float(dt:=least_upper_dtype(t.dtype, x.dtype)): return -(-t).alu(Ops.MAX, -x)
    return (t ^ (k:=dt.const(dt.min+dt.max))).alu(Ops.MAX, x ^ k) ^ k
  def where(self, x:Self|ConstType|sint, y:Self|ConstType|sint) -> Self:
    x, y = self.ufix(x)._broadcasted(y)
    return x.ufix(self).alu(Ops.WHERE, x, y)
  def reciprocal(self) -> Self: return self.alu(Ops.RECIP)
  def trunc(self) -> Self: return self.alu(Ops.TRUNC)
  def sqrt(self) -> Self: return self.alu(Ops.SQRT)
  def rsqrt(self) -> Self: return self.sqrt().reciprocal()
  def sin(self) -> Self: return self.alu(Ops.SIN)
  def exp2(self) -> Self: return self.alu(Ops.EXP2)
  def log2(self) -> Self: return self.alu(Ops.LOG2)
  def exp(self) -> Self: return (self * (1/math.log(2))).exp2()
  def log(self) -> Self: return self.log2() * math.log(2)
  def abs(self) -> Self: return self.alu(Ops.MAX, -self) if not dtypes.is_unsigned(self.dtype) else self
  def floor(self) -> Self:
    b = self.trunc()
    return (self < b).where(b - 1, b)
  def ceil(self) -> Self:
    b = self.trunc()
    return (self > b).where(b + 1, b)
  def round(self) -> Self:
    b = self.cast(dtypes.int32).cast(self.dtype) if self.is_floating_point() else self
    return ((self - b).abs() < 0.5).where(b, (self >= 0).where(b + 1, b - 1))
  def isfinite(self) -> Self: return (self != float("inf")) & (self != float("-inf")) & (self.eq(self))
  def isinf(self) -> Self: return (self == float("inf")) | (self == float("-inf"))
  def isnan(self) -> Self: return self.ne(self)
  def sign(self) -> Self: return self.ne(0).where((self < 0).where(-1, 1), 0)
  def copysign(self, other:Self|ConstType) -> Self:
    a, b = self._broadcasted(other)
    return ((b < 0) | (b.reciprocal() < 0)).where(-(mag := a.abs()), mag)
  def pow(self, x:Self|ConstType, reverse:bool=False) -> Self:
    a, b = self._broadcasted(x, reverse)
    return (a.abs().log2() * b).exp2()

  def __neg__(self) -> Self: return self.neg()
  def __invert__(self) -> Self: return self.bitwise_not()
  def __add__(self, x:Self|ConstType) -> Self: return self.add(x)
  def __sub__(self, x:Self|ConstType) -> Self: return self.sub(x)
  def __mul__(self, x:Self|ConstType) -> Self: return self.mul(x)
  def __truediv__(self, x:Self|ConstType) -> Self: return self.div(x)
  def __floordiv__(self, x:Self|ConstType) -> Self: return self.div(x, rounding_mode="floor")
  def __mod__(self, x:Self|ConstType) -> Self: return self.mod(x)
  def __pow__(self, x:Self|ConstType) -> Self: return self.pow(x)
  def __and__(self, x:Self|ConstType) -> Self: return self.bitwise_and(x)
  def __or__(self, x:Self|ConstType) -> Self: return self.bitwise_or(x)
  def __xor__(self, x:Self|ConstType) -> Self: return self.bitwise_xor(x)
  def __lshift__(self, x:Self|int) -> Self: return self.lshift(x)
  def __rshift__(self, x:Self|int) -> Self: return self.rshift(x)
  def __radd__(self, x:Self|ConstType) -> Self: return self.add(x, True)
  def __rsub__(self, x:Self|ConstType) -> Self: return self.sub(x, True)
  def __rmul__(self, x:Self|ConstType) -> Self: return self.mul(x, True)
  def __rtruediv__(self, x:Self|ConstType) -> Self: return self.div(x, True)
  def __rfloordiv__(self, x:Self|ConstType) -> Self: return self.div(x, reverse=True, rounding_mode="floor")
  def __rmod__(self, x:Self|ConstType) -> Self: return self.mod(x, True)
  def __rpow__(self, x:Self|ConstType) -> Self: return self.pow(x, True)
  def __rand__(self, x:Self|ConstType) -> Self: return self.bitwise_and(x, True)
  def __ror__(self, x:Self|ConstType) -> Self: return self.bitwise_or(x, True)
  def __rxor__(self, x:Self|ConstType) -> Self: return self.bitwise_xor(x, True)
  def __rlshift__(self, x:Self|int) -> Self: return self.lshift(x, True)
  def __rrshift__(self, x:Self|int) -> Self: return self.rshift(x, True)
  def __lt__(self, x:Self|ConstType) -> Self: return self._binop(Ops.CMPLT, x, False)
  def __gt__(self, x:Self|ConstType) -> Self: return self._binop(Ops.CMPLT, x, True)
  def __ge__(self, x:Self|ConstType) -> Self: return (self < x).logical_not()
  def __le__(self, x:Self|ConstType) -> Self: return (self > x).logical_not()
  def __ne__(self, x:Self|ConstType) -> Self: return self.ne(x)  # type: ignore[override]

  # **** reductions (lightly copied from tinygrad) ****
  def _reduce(self, op:Ops, axis:int|Sequence[int]|None=None, keepdim:bool=False) -> Self:
    self = self.cast(self.commit_dtype())
    ax = tuple(self._resolve_dim(x) for x in (range(self.ndim) if axis is None else make_tuple(axis, 1)))
    if self.ndim == 0: ax = ()
    ret = self._rop(op, ax)
    return ret.reshape(tuple(1 if i in ax else s for i, s in enumerate(self.shape))) if keepdim else ret
  def sum(self, axis:int|Sequence[int]|None=None, keepdim:bool=False, dtype:DTypeLike|None=None) -> Self:
    ret = self.cast(sum_acc_dtype(self.commit_dtype()) if dtype is None else dtype)._reduce(Ops.ADD, axis, keepdim)
    return ret.cast(self.dtype) if dtype is None and self.dtype in (dtypes.float16, dtypes.bfloat16, *dtypes.fp8s) else ret
  def prod(self, axis:int|Sequence[int]|None=None, keepdim:bool=False, dtype:DTypeLike|None=None) -> Self:
    return self.cast(dtype if dtype is not None else self.dtype)._reduce(Ops.MUL, axis, keepdim)
  def max(self, axis:int|Sequence[int]|None=None, keepdim:bool=False) -> Self: return self._reduce(Ops.MAX, axis, keepdim)
  def min(self, axis:int|Sequence[int]|None=None, keepdim:bool=False) -> Self: return -((-self).max(axis, keepdim))
  def any(self, axis:int|Sequence[int]|None=None, keepdim:bool=False) -> Self: return self.bool().max(axis, keepdim)
  def all(self, axis:int|Sequence[int]|None=None, keepdim:bool=False) -> Self: return self.logical_not().any(axis, keepdim).logical_not()
  def mean(self, axis:int|Sequence[int]|None=None, keepdim:bool=False, dtype:DTypeLike|None=None) -> Self:
    ax = tuple(self._resolve_dim(x) for x in (range(self.ndim) if axis is None else make_tuple(axis, 1)))
    count = prod(self.shape[i] for i in ax)
    return self.sum(axis=axis, keepdim=keepdim, dtype=dtype).div(count)

  # **** linear algebra, indexing & ML ops (lightly copied from tinygrad) ****
  def dot(self, w:Self, dtype:DTypeLike|None=None) -> Self:
    x, dx, dw = self, self.ndim, w.ndim
    if not (dx > 0 and dw > 0): raise RuntimeError(f"both tensors need to be at least 1D, got {dx}D and {dw}D")
    axis_w = -min(dw, 2)
    if x.shape[-1] != w.shape[axis_w]: raise RuntimeError(f"cannot dot {x.shape} and {w.shape}")
    x = x.reshape(*x.shape[:-1], *[1]*min(dx-1, dw-1, 1), x.shape[-1])
    w = w.reshape(*w.shape[:-2], *[1]*min(dx-1, dw-1, 1), *w.shape[axis_w:]).transpose(-1, axis_w)
    out_dt = least_upper_dtype(x.dtype, w.dtype) if dtype is None else to_dtype(dtype)
    return (x * w).sum(-1, dtype=dtype).cast(out_dt)
  def matmul(self, x:Self, reverse:bool=False, dtype:DTypeLike|None=None) -> Self:
    return x.dot(self, dtype=dtype) if reverse else self.dot(x, dtype=dtype)
  def __matmul__(self, x:Self) -> Self: return self.matmul(x)
  def __rmatmul__(self, x:Self) -> Self: return self.matmul(x, reverse=True)
  def linear(self, weight:Self, bias:Self|None=None, dtype:DTypeLike|None=None) -> Self:
    x = self.mul(weight) if len(weight.shape) == 1 else self.dot(weight, dtype=dtype)
    return x.add(bias) if bias is not None else x

  def cat(self, *args:Self, dim:int=0) -> Self:
    tensors = (self, *argfix(*args))
    dim = self._resolve_dim(dim)
    assert all(t.ndim == self.ndim and all(t.shape[i] == self.shape[i] for i in range(self.ndim) if i != dim) for t in tensors), \
      f"cat shape mismatch {[t.shape for t in tensors]} on {dim=}"
    total = sum(t.shape[dim] for t in tensors)
    off, padded = 0, []
    for t in tensors:
      sz = t.shape[dim]
      padded.append(t.pad(tuple((off, total - off - sz) if i == dim else None for i in range(self.ndim))))
      off += sz
    return functools.reduce(operator.add, padded)

  def take(self, indices:Self, axis:int=0) -> Self:
    """Gather slices along `axis` via Ops.INDEX (clean semantic gather without one-hot reduction)."""
    axis = self._resolve_dim(axis)
    perm = (axis,) + tuple(i for i in range(self.ndim) if i != axis)
    indexed = self.permute(perm)._uop.index(indices._uop)
    ir = indices.ndim
    inv = tuple(range(ir, ir + axis)) + tuple(range(ir)) + tuple(range(ir + axis, indexed.ndim))
    return self._wrap_uop(indexed).permute(inv)

  def relu(self) -> Self: return (self > 0).where(self, 0)
  def sigmoid(self) -> Self: return (1 + (self * (-1 / math.log(2))).exp2()).reciprocal()
  def silu(self) -> Self: return self * self.sigmoid()
  def swish(self) -> Self: return self.silu()
  def tanh(self) -> Self: return 2.0 * (2.0 * self).sigmoid() - 1.0
  def gelu(self) -> Self: return 0.5 * self * (1 + (self * 0.7978845608 * (1 + 0.044715 * self * self)).tanh())
  def softplus(self, beta:float=1.0) -> Self: return (1.0 / beta) * (1.0 + (self * beta).exp()).log()
  def _softmax(self, axis:int=-1, dtype:DTypeLike|None=None) -> tuple[Self, Self, Self]:
    m = self - self.max(axis=axis, keepdim=True).detach()
    if dtype is not None: m = m.cast(dtype)
    e = m.exp()
    return m, e, e.sum(axis=axis, keepdim=True)
  def softmax(self, axis:int=-1, dtype:DTypeLike|None=None) -> Self:
    _, e, ss = self._softmax(axis, dtype)
    return e * ss.reciprocal()
  def log_softmax(self, axis:int=-1, dtype:DTypeLike|None=None) -> Self:
    m, _, ss = self._softmax(axis, dtype)
    return m - ss.log()
  def rmsnorm(self, weight:Self|None=None, eps:float=1e-6, axis:int=-1) -> Self:
    y = self * (self * self).mean(axis=axis, keepdim=True).add(eps).rsqrt()
    return y * weight if weight is not None else y
  def layernorm(self, axis:int=-1, eps:float=1e-5) -> Self:
    y = self - self.mean(axis=axis, keepdim=True)
    return y * (y * y).mean(axis=axis, keepdim=True).add(eps).rsqrt()

  # **** clean Lean spec primitives & precision contracts ****
  @classmethod
  def arange(cls, start:int, stop:int|None=None, step:int=1, dtype:DTypeLike=dtypes.int32) -> Self:
    if stop is None: start, stop = 0, start
    if step == 0: raise ValueError("arange step cannot be 0")
    n = max(0, (stop - start + (step - 1 if step > 0 else step + 1)) // step)
    return cls._wrap_uop(_spec_call(SpecIota(n, start, step), (n,), to_dtype(dtype)))

  def topk(self, k:int, dim:int=-1, largest:bool=True, ties:str="lowest_index") -> tuple[Self, Self]:
    dim = self._resolve_dim(dim)
    if k < 0 or (isinstance(self.shape[dim], int) and k > self.shape[dim]):
      raise ValueError(f"invalid topk {k=} for dim {dim} of shape {self.shape}")
    out_shape = self.shape[:dim] + (k,) + self.shape[dim+1:]
    vals = _spec_call(SpecTopK(k, dim, largest, ties, "values"), out_shape, self.commit_dtype(), self._uop)
    idxs = _spec_call(SpecTopK(k, dim, largest, ties, "indices"), out_shape, dtypes.int32, self._uop)
    return self._wrap_uop(vals), self._wrap_uop(idxs)

  def require(self, name:str, *, storage:DTypeLike|None=None, accumulate:DTypeLike|None=None,
              full_product:bool=False, max_abs_err:tuple[int, int]|None=None,
              max_rel_err:tuple[int, int]|None=None) -> Self:
    """Attach a logical precision/accuracy contract to this spec node. Transparent to exact math."""
    c = SpecContract(name, to_dtype(storage) if storage is not None else None,
                     to_dtype(accumulate) if accumulate is not None else None,
                     full_product, max_abs_err, max_rel_err)
    return self._wrap_uop(_spec_call(c, self.shape, self.commit_dtype(), self._uop))
