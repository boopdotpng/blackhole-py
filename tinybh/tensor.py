"""Slim buffer-backed Tensor wrapper for Blackhole kernels, TinyJit, and multi-device sharding."""
from __future__ import annotations
import functools, inspect, pathlib, sys, weakref
from dataclasses import dataclass, field, replace
from typing import Callable, ParamSpec, TypeVar, TYPE_CHECKING, cast
if TYPE_CHECKING: import numpy
from tinybh.dtype import AddrSpace, ConstType, DType, DTypeLike, PyConst, dtypes, least_upper_dtype, to_dtype, _from_np_dtype, _to_np_dtype
from tinybh.helpers import CAPTURING, Context, PROFILE, TracingKey, VALIDATE_WITH_CPU, VIZ, all_int, canonicalize_device, canonicalize_device_name
from tinybh.helpers import cpu_profile, disable_gc, getenv, is_disk_device, is_numpy_ndarray, prod
from tinybh.ir.ops import AxisType, ConstLike, GroupOp, KernelInfo, Ops, PatternMatcher, UOp, UPat, graph_rewrite, pm_drop_after, rewrite_group
from tinybh.mixin import Mixin
from tinybh.runtime.schedule import contiguous_mops_to_view, create_linear
from tinybh.runtime.compile import compile_linear, get_targets
from tinybh.runtime.device import Buffer
from tinybh.runtime.realize import capturing, link_linear, run_linear

# **** export: storage becomes EXTERN(slot), bound Variables lose their value, ALLOCs get canonical slots ****

@dataclass
class ExportCtx:
  externs: dict[UOp, UOp] = field(default_factory=dict)
  allocs: dict[UOp, UOp] = field(default_factory=dict)
  calls: dict[tuple[UOp, int], UOp] = field(default_factory=dict)

def to_extern(ctx:ExportCtx, x:UOp) -> UOp|None:
  if not (x.is_bound_var or (x.op is Ops.BUFFER and x.addrspace is AddrSpace.GLOBAL)): return None
  return ctx.externs.setdefault(x, x.as_extern(len(ctx.externs)))

def canonicalize_alloc(ctx:ExportCtx, b:UOp) -> UOp|None:
  if b.arg.slot >= 0 and b not in ctx.allocs: ctx.allocs[b] = b.replace(arg=replace(b.arg, slot=-1-len(ctx.allocs)))
  return ctx.allocs.get(b)

def export_call(ctx:ExportCtx, c:UOp) -> UOp:
  if (e:=ctx.calls.get(key:=(c.body, len(c.src)))) is not None: return c.replace(src=(e.body, *c.src[1:], *e.src[len(c.src):]))
  c = c.replace(src=(graph_rewrite(c.body, pm_export, ExportCtx(ctx.externs, calls=ctx.calls), bottom_up=True, name="export call body"),)+c.src[1:])
  kernel = isinstance(c.body.arg, KernelInfo)
  return ctx.calls.setdefault(key, c.lift_args([u for u in c.body.toposort() if u.op is Ops.EXTERN or (u.is_variable and u.arg.slot == -1) or
                                                (kernel and u.op is Ops.RANGE and u.axis_type is AxisType.DEVICE)]))

pm_export: PatternMatcher = PatternMatcher([
  (UPat((Ops.BUFFER, Ops.PARAM), name="x"), to_extern),
  (UPat(Ops.ALLOC, name="b"), canonicalize_alloc),
  (UPat(Ops.CALL, name="c"), export_call),
  (UPat((Ops.DETACH, Ops.CONTIGUOUS_BACKWARD), name="x"), lambda x: x.src[0]),
])

# *** all in-scope Tensors ***

all_tensors: dict[weakref.ref[Tensor], None] = {}
def _apply_map_to_tensors(applied_map:dict[UOp, UOp], name:str) -> None:
  with cpu_profile(TracingKey(name), "TINY"):
    in_scope: dict[UOp, bool] = dict.fromkeys(applied_map, True)
    def visitor(node:UOp) -> bool: return any(map(in_scope.get, node.src))
    scope_tensors: list[Tensor] = [t for tref in list(all_tensors) if (t:=tref()) is not None and t.uop.topovisit(visitor, in_scope)]
    new_sink = UOp.sink(*[t.uop for t in scope_tensors]).substitute(applied_map, name=f"substitute {name}", walk=True)
    for t, ns in zip(scope_tensors, new_sink.src): t.uop = ns

def _tensor_holds(u:UOp) -> bool: return any((t:=tref()) is not None and t.uop is u for tref in list(all_tensors))

def _fromnp(x:'numpy.ndarray') -> UOp:
  x = x.astype(x.dtype.newbyteorder("="), copy=False)
  ret = UOp.new_buffer("NPY", x.size, _from_np_dtype(x.dtype))
  ret.buffer.allocate(x)
  return ret.reshape(x.shape)

class Tensor(Mixin):
  __slots__ = "uop",

  def __init__(self, data:ConstType|bytes|list|tuple|UOp|'numpy.ndarray'|pathlib.Path|None,
               device:str|tuple|list|None=None, dtype:DTypeLike|None=None):
    if device is None and isinstance(data, UOp): device = data.device
    _dtype:DType|None = to_dtype(dtype) if dtype is not None else None
    if data is None: data = UOp.const(0.0, _dtype)
    elif isinstance(data, ConstType): data = UOp.const(data, _dtype)
    elif is_numpy_ndarray(data) and data.shape == (): data = UOp.const(data.item(), _dtype or _from_np_dtype(data.dtype))
    elif not isinstance(data, UOp):
      if _dtype in dtypes.weaks: raise RuntimeError(f"cannot create storage for weak dtype {_dtype}")
      if isinstance(data, bytes): data = UOp._frompy(data, _dtype or dtypes.uint8)
      elif isinstance(data, (list, tuple)): data = UOp._frompy(data, _dtype or dtypes.from_py(data))
      elif is_numpy_ndarray(data):
        data = _fromnp(data.astype(npdtype) if _dtype is not None and (npdtype:=_to_np_dtype(_dtype)) is not None else data)
    if not isinstance(data, UOp): raise RuntimeError(f"can't create Tensor from {data!r} with type {type(data)}")
    self.uop:UOp = data if data.device is None or data.device == (_device:=canonicalize_device(device)) else data.copy_to_device(_device)
    if _dtype is not None: self.uop = self.uop.cast(_dtype)
    all_tensors[weakref.ref(self, all_tensors.pop)] = None

  def _apply_uop(self, new_uop:UOp) -> Tensor:
    if new_uop is self.uop: return self
    ret = Tensor.__new__(Tensor)
    ret.uop = new_uop
    all_tensors[weakref.ref(ret, all_tensors.pop)] = None
    return ret

  def alu(self, op:Ops, *src:Tensor) -> Tensor: return self._apply_uop(self.uop.alu(op, *(t.uop for t in src)))
  def _mop(self, op:Ops, arg) -> Tensor: return self._apply_uop(self.uop._mop(op, arg))
  def _rop(self, op:Ops, axis:tuple[int, ...]) -> Tensor: return self._apply_uop(self.uop._rop(op, axis))
  @property
  def _uop(self) -> UOp: return self.uop
  @classmethod
  def _wrap_uop(cls, u:UOp) -> Tensor: return cls(u)
  @staticmethod
  def const(b:ConstLike, dtype:DType|None=None) -> Tensor: return Tensor(UOp.const(b, dtype))

  def __repr__(self): return f"<Tensor <UOp {self.uop.device} {self.uop.shape} {str(self.uop.dtype)[7:]}> on {self.device}>"
  def __hash__(self): return id(self)
  def __bool__(self): raise TypeError("__bool__ on Tensor is not defined")
  def __len__(self):
    if not self.shape: raise TypeError("len() of a 0-d tensor")
    return self.shape[0]
  def __eq__(self, x) -> Tensor: return self.eq(x)  # type: ignore[override]

  # **** kernels & scheduling ****

  def as_param(self, slot:int): return Tensor(self.uop.param_like(slot))
  def call(self, *lst:Tensor, fxn:Tensor|UOp) -> Tensor: return Tensor(fxn._uop.call_with_output(*[t.uop for t in (self,)+lst]))
  def custom_kernel(self, *lst:Tensor, fxn:Callable) -> list[Tensor]:
    return [Tensor(u) for u in UOp.custom_kernel(*[t.uop for t in (self,)+lst], fxn=fxn)]

  @rewrite_group(lambda *tensors,ret,**_: f"Export {len(tensors)} -> {len(ret[1])} externs")
  def export(self, *lst:Tensor) -> tuple[UOp, tuple[UOp, ...]]:
    sink = UOp.sink(*[t.uop for t in (self,)+lst])
    if VIZ: graph_rewrite(sink, PatternMatcher([]), name="View Tensor Graph")
    if any(u.dtype in dtypes.weaks and u.device is not None for u in sink.src):
      raise RuntimeError("cannot realize a weak dtype; cast to a concrete dtype first")
    bases = {x.base for x in sink.src}
    for x in list(bases):
      while x.op in {Ops.STAGE, Ops.DETACH, Ops.CONTIGUOUS_BACKWARD}: x = x.src[0].base
      if (b:=x.storage_base).op is Ops.ALLOC: bases.add(b)

    tensor_map:dict[UOp, UOp] = {}
    for x in sink.toposort():
      u = x.replace(src=tuple(tensor_map.get(s, s) for s in x.src))
      if x.op is Ops.ALLOC and (x.arg.bind_on_realize or x in bases): u = UOp.new_buffer(x.device, x.max_numel(), x.dtype)
      elif x in bases and u.needs_storage():
        src, contiguous = u, False
        while src.op in {Ops.STAGE, Ops.DETACH, Ops.CONTIGUOUS_BACKWARD}:
          contiguous |= src.op is Ops.STAGE
          src = src.src[0]
        if src.is_virtual or src.on_disk() or 0 in src.shape or src.has_buffer_identity(after_ok=True): u = src
        elif src.op is Ops.AFTER and (src.src[1].op is Ops.STORE or (not contiguous and src.storage_base.has_buffer_identity())): u = src
        elif contiguous and (view := contiguous_mops_to_view(None, u, src)) is not None: u = view
        else:
          buf = UOp.new_buffer(src.device, prod(src.max_shard_shape), src.dtype).reshape(src.max_shard_shape).shrink_to(src.shard_shape)
          if isinstance(src.device, tuple) and src.axis is not None: buf = buf.unshard(src.axis)
          u = buf.after(buf.store(src))
      if u is not x: tensor_map[x] = u

    sink = tensor_map.get(sink, sink)
    stores = UOp.sink(*(u for u in sink.toposort()
                        if u.op is Ops.AFTER and (u.src[0].unsharded_base.op is not Ops.ALLOC or u.src[1].op is Ops.STORE)))
    storage = graph_rewrite(stores, pm_drop_after, bottom_up=True, name="drop after")
    becomes_map = {u:s.shrink_to(u.shape) for u,s in zip(stores.src, storage.src)}
    assert not any(x in becomes_map for x in becomes_map.values())
    tensor_map = dict(zip(tensor_map, UOp.sink(*tensor_map.values()).substitute(becomes_map, walk=True).src))
    _apply_map_to_tensors(becomes_map | tensor_map, name="bufferize")
    fn = graph_rewrite(stores, pm_export, ctx=(ctx:=ExportCtx()), bottom_up=True, name="export")
    if len(names:=[v.expr for v in ctx.externs if v.is_bound_var]) != len(set(names)): raise RuntimeError(f"bind mismatch on a Variable in {names}")
    return fn, tuple(ctx.externs)

  def linear_with_externs(self, *lst:Tensor) -> tuple[UOp, tuple[UOp, ...]]:
    fn, externs = self.export(*lst)
    return create_linear(fn), externs
  def schedule_linear(self, *lst:Tensor) -> UOp: return self.linear_with_externs(*lst)[0]

  @staticmethod
  def compile(fn:UOp) -> UOp:
    get_targets(fn)
    with Context(ALLOW_DEVICE_USAGE=0): return compile_linear(fn, validate=VALIDATE_WITH_CPU, cache=True)
  @staticmethod
  def link(linear:UOp, externs:tuple[UOp, ...]) -> UOp: return link_linear(linear, list(externs))
  @staticmethod
  def run(linear:UOp, externs:tuple[UOp, ...], do_update_stats=True) -> None:
    run_linear(Tensor.link(linear, externs), input_uops=externs, update_stats=do_update_stats)

  @disable_gc()
  def realize(self, *lst:Tensor, do_update_stats=True) -> Tensor:
    to_realize = [x for x in (self,)+lst if x.uop.base.needs_storage()]
    if len(to_realize):
      fn, externs = Tensor.export(*to_realize)
      if capturing and CAPTURING: capturing[0].add_export(fn, externs)
      else: Tensor.run(Tensor.compile(fn), externs, do_update_stats=do_update_stats)
    return self

  def replace(self, x:Tensor) -> Tensor:
    assert self.shape == x.shape, f"replace shape mismatch {self.shape} != {x.shape}"
    self.uop = x.uop
    return self

  def assign(self, x:Tensor|PyConst|list|tuple) -> Tensor:
    if self.dtype in dtypes.weaks: raise RuntimeError("cannot assign into a weak tensor; it has no storage")
    if not isinstance(x, Tensor): x = Tensor(x, device=self.device, dtype=self.dtype)
    if self.uop is x.uop: return self
    x = x._broadcast_to(self.shape)
    if x.dtype in dtypes.weaks: x = x.cast(least_upper_dtype(self.dtype, x.dtype))
    if x.dtype != self.dtype: raise RuntimeError(f"assign dtype mismatch {self.dtype} != {x.dtype}")
    assigned_to = self.uop.storage_base
    views = [self.uop]
    while views[-1].op in GroupOp.Movement|{Ops.BITCAST, Ops.DETACH}: views.append(views[-1].src[0])
    if not assigned_to.has_buffer_identity() and not any(_tensor_holds(u) for u in views[1:]):
      self.uop = (x.uop.src[0] if x.uop.op is Ops.STAGE else x.uop).clone()
      return self
    ib = next((u for u in reversed(views) if u.has_buffer_identity() and (u is self.uop or _tensor_holds(u))), views[-1])
    if ib is not self.uop:
      target = ib if ib.has_buffer_identity(after_ok=True) else ib.clone()
      store = self.uop.substitute({ib: target}, walk=True).store(x.uop)
      for t in [t for tref in list(all_tensors) if (t:=tref()) is not None and t.uop.storage_base is assigned_to]:
        t.uop = t.uop.substitute({ib: target.after(store)}, walk=True)
    else: self.uop = self.uop.after(self.uop.store(x.uop))
    return self

  # **** host data & device movement / sharding ****

  def _buffer(self) -> Buffer:
    if capturing and not getenv("UNSAFE_ALLOW_JIT_BUFFER"):
      from tinybh.jit import JitError
      raise JitError("cannot access tensor data during JIT capture, the value will be baked in")
    x = self.contiguous()
    if (b:=self.uop.base).op is Ops.AFTER and b.src[-1].op is Ops.CALL and b.src[-1].has_unbound_outputs: x = self.clone()
    if self.uop.device is None or isinstance(self.device, tuple): x = x.clone("CPU")
    return cast(Buffer, x.realize().uop.buffer).ensure_allocated()

  def _data(self) -> memoryview: return self._buffer().as_memoryview()
  def data(self) -> memoryview:
    if self.dtype in dtypes.weaks: return self.cast(self.commit_dtype()).data()
    if 0 in self.shape: return memoryview(bytearray(0)).cast(self.dtype.fmt)  # type: ignore[arg-type,return-value]
    assert all_int(self.shape), f"no data if shape is symbolic, {self.shape=}"
    fmt = self.dtype.fmt
    assert fmt is not None and (fmt != "e" or sys.version_info >= (3, 12))
    return self._buffer().as_memoryview().cast(fmt, self.shape)  # type: ignore[arg-type,return-value]

  def numpy(self) -> 'numpy.ndarray':
    if self.dtype in dtypes.weaks: return self.cast(self.commit_dtype()).numpy()
    assert all_int(self.shape), f"no data if shape is symbolic, {self.shape=}"
    import numpy as np
    if self.dtype in {dtypes.bfloat16, *dtypes.fp8s}: return self.float().numpy()
    if 0 in self.shape: return np.empty(self.shape, dtype=_to_np_dtype(self.dtype))
    np_dtype = _to_np_dtype(self.dtype)
    assert np_dtype is not None, f"no np dtype for {self.dtype}"
    return np.frombuffer(self._data(), dtype=np_dtype).reshape(self.shape)

  def item(self) -> ConstType:
    assert self.numel() == 1, f"item() requires 1 element, got {self.shape}"
    return self.reshape(()).data()[()]

  def tolist(self):
    if self.dtype in (dtypes.half, dtypes.bfloat16, *dtypes.fp8s): return self.cast(dtypes.float32).tolist()
    return self.data().tolist()

  def clone(self, device:str|tuple[str, ...]|None=None) -> Tensor: return Tensor(self.uop.clone(device=device))

  def to(self, device:str|tuple[str, ...]|None, force:bool=False) -> Tensor:
    if self.uop.device is None and not force: return self
    if (device:=canonicalize_device(device)) == self.device: return self
    if isinstance(device, str) and is_disk_device(device):
      dst = self.uop.empty_like(device=device)
      return Tensor(dst.after(dst.store(self.uop.cast(dst.dtype))))
    return Tensor(self.uop.clone(device) if self.uop.on_creation_device() else self.uop.copy_to_device(device))

  def to_(self, device:str|tuple[str, ...]|None) -> Tensor: return self.replace(self.to(device))

  def shard(self, devices:tuple[str, ...], axis:int|None=None) -> Tensor:
    if self.uop.device is None: return self
    if not isinstance(self.device, str): raise RuntimeError("can't shard a multi-device tensor")
    if len(devices) == 1: return self.to(devices[0])
    devices = tuple(canonicalize_device_name(d) for d in devices)
    src = self.uop.clone(devices) if self.uop.on_creation_device() else self.uop
    return Tensor(src.shard(devices, None if axis is None else self._resolve_dim(axis)))

  def shard_(self, devices:tuple[str, ...], axis:int|None=None) -> Tensor: return self.replace(self.shard(devices, axis))

  def shard_like(self, y:Tensor) -> Tensor:
    if y.device is None: return self
    if isinstance(y.device, str): return self.to(y.device)
    return self if isinstance(self.device, tuple) and (y.device, y.uop.axis) == (self.device, y.uop.axis) else self.shard(y.device, y.uop.axis)

  @staticmethod
  def from_blob(ptr:int, shape:tuple[int, ...], **kwargs) -> Tensor:
    r = Tensor.empty(*shape, **kwargs)
    assert isinstance(r.device, str)
    cast(Buffer, r.realize().uop.buffer).allocate(external_ptr=ptr)
    return r

P = ParamSpec("P")
T = TypeVar("T")

def _profile_wrapper(fn:Callable[P, T]) -> Callable[P, T]:
  @functools.wraps(fn)
  def _wrapper(*args:P.args, **kwargs:P.kwargs) -> T:
    if not PROFILE: return fn(*args, **kwargs)
    with cpu_profile(TracingKey(fn.__name__), "USER"):
      return fn(*args, **kwargs)
  return _wrapper

for name, fn in inspect.getmembers(Tensor, inspect.isfunction):
  if name in ["__init__", "__repr__", "__hash__"]: continue
  wrapped = _profile_wrapper(fn)
  setattr(Tensor, name, staticmethod(wrapped) if isinstance(inspect.getattr_static(Tensor, name), staticmethod) else wrapped)
