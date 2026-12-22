from typing import TypeVar, Generic, Callable, Any, overload
import functools, weakref
from tinybh.tensor import Tensor, all_tensors, launch_batch
from tinybh.helpers import flatten, merge_dicts, dedup, DEBUG, Context, JIT, disable_gc, SCACHE, round_up
from tinybh.dtype import AddrSpace, dtypes
from tinybh.ir.ops import UOp, Variable, Ops
from tinybh.runtime.device import Device
from tinybh.runtime.realize import capturing, Executable, bind_storage, link_linear, run_linear
from tinybh.runtime.compile import compile_linear
from tinybh.runtime.schedule import create_linear
from tinybh.runtime.memory import memory_plan_rewrite, _collect_bufs
from tinybh.ir.movement import mop_cleanup
from dataclasses import dataclass, field

def get_parameters(obj) -> list[Tensor]:
  if isinstance(obj, Tensor): return [obj]
  if hasattr(obj, '_asdict'): return get_parameters(obj._asdict())
  if hasattr(obj, '__dict__'): return get_parameters(obj.__dict__)
  if isinstance(obj, (list, tuple)): return [t for x in obj for t in get_parameters(x)]
  if isinstance(obj, dict): return [t for v in obj.values() for t in get_parameters(v)]
  return []

def prune_exports(exports:list[tuple[UOp, dict[UOp, UOp]]], needed:set[UOp], var_vals:dict[str, int]) -> list[tuple[UOp, dict[UOp, UOp]]]:
  linears = [l.substitute({e: x.unbound() if x.is_variable else x for e,x in externs.items()}, walk=True) for l,externs in exports]
  linear = bind_storage(UOp(Ops.LINEAR, src=tuple(flatten(l.src for l in linears))))
  kept, onetime = [], []
  for si in linear.src:
    si_bufs = {b for src in si.src[1:] for b in _collect_bufs(src)}
    if not si_bufs.isdisjoint(needed):
      kept.append(si)
      needed |= si_bufs
    else: onetime.append(si)
  if DEBUG >= 1: print(f"pruned from {len(linear.src)} -> {len(kept)} kernels")
  run_linear(link_linear(compile_linear(linear.replace(src=tuple(onetime)))), var_vals)
  externs = {u.as_extern(i): u for i,u in enumerate(linear.replace(src=tuple(kept)).toposort()) if u.op is Ops.BUFFER or u.is_variable}
  return [(linear.replace(src=tuple(kept)).substitute({u: e for e,u in externs.items()}, walk=True), externs)]

class JitError(Exception): pass

def _check_no_non_tensor_return(ret):
  if ret is None or isinstance(ret, Tensor): return
  if isinstance(ret, (tuple, list, dict)):
    for item in (ret.values() if isinstance(ret, dict) else ret): _check_no_non_tensor_return(item)
    return
  raise JitError(f"JIT return contains non-Tensor value of type {type(ret).__name__}")

ReturnType = TypeVar('ReturnType')
@dataclass
class CapturedJit(Generic[ReturnType]):
  ret: Any  # includes the Tensors or any other returned object
  _linear: UOp
  _externs: tuple[UOp, ...]  # the storage the jit holds, linked after the inputs
  expected_names: list[int|str]
  expected_input_info: list[tuple[UOp, tuple[Variable, ...]]]  # (view, bound variables) per input
  var_vals: dict[str, int]  # the values of the Variables at capture, inputs are replaced every call
  _linked: Executable|None = None
  _l1_scratch_spec: tuple[tuple[str, int], ...] = ()
  _copies: dict[tuple[UOp, ...], tuple[Executable, dict[UOp, UOp]]] = field(default_factory=dict)  # aliased inputs -> (linked copies, staging)

  def __reduce__(self): return self.__class__, (self.ret, self._linear, self._externs, self.expected_names, self.expected_input_info, self.var_vals)

  @functools.cached_property
  def _jit_bufs(self) -> set[UOp]: return set(self._externs)

  @functools.cached_property
  def _symbolic_ret(self) -> list[tuple[Tensor, UOp, dict[Variable, int]]]:
    return [(t, *ub) for t in get_parameters(self.ret) if (ub:=t.uop.unbind_all())[1]]

  def _prepare_l1_scratch(self, base_slot:int) -> UOp:
    # Bind intra-JIT L1 scratch arenas as patched PARAM slots backed by each device's shared L1 scratch buffer.
    l1_allocs = [u for u in self._linear.toposort() if u.op is Ops.ALLOC and u.addrspace is AddrSpace.LOCAL and isinstance(u.device, str)]
    if not l1_allocs:
      self._l1_scratch_spec = ()
      return self._linear
    by_dev:dict[str, list[UOp]] = {}
    for u in l1_allocs: by_dev.setdefault(u.device, []).append(u)
    spec, rep = [], {}
    for di, (d, us) in enumerate(sorted(by_dev.items())):
      offs, off = {}, 0
      for u in us:
        offs[u] = off
        off += round_up(u.max_numel() * u.dtype.itemsize, 64)
      spec.append((d, off))
      p = UOp.param(base_slot + di, dtypes.int8, off, d, addrspace=AddrSpace.LOCAL)
      for u in us:
        nb = u.max_numel() * u.dtype.itemsize
        rep[u] = p if u.dtype is dtypes.int8 and offs[u] == 0 and nb == off else p[offs[u]:offs[u]+nb].bitcast(u.dtype)
    self._l1_scratch_spec = tuple(spec)
    return self._linear.substitute(rep, walk=True)

  def __call__(self, input_uops:list[UOp], var_vals:dict[str, int]) -> ReturnType:
    if self._linked is None:
      linear = self._prepare_l1_scratch(len(input_uops) + len(self._externs))
    scratch_devs = [Device[d] for d,_ in self._l1_scratch_spec]
    scratch_uops = tuple(Device[d].l1_scratch(sz) for d,sz in self._l1_scratch_spec)
    for dev in scratch_devs: dev._l1_scratch_pinned = True
    try:
      if self._linked is None: self._linked = link_linear(linear, [*input_uops, *self._externs, *scratch_uops])
      # aliased inputs
      if (aliased:=tuple(u for u in input_uops if u in self._jit_bufs)) not in self._copies:
        staging = {u: UOp.new_buffer(u.device, u.max_numel(), u.dtype, addrspace=u.addrspace) for u in aliased}
        self._copies[aliased] = (link_linear(compile_linear(UOp(Ops.LINEAR, src=tuple(s.store_call(u) for u,s in staging.items())))), staging)

      copies, staging = self._copies[aliased]
      if DEBUG >= 1 and len(self._linear.src) >= 10: print(f"jit execs {len(self._linear.src)} calls")
      run_linear(copies, jit=True)
      run_linear(self._linked, {**self.var_vals, **var_vals},
                 input_uops=tuple(staging.get(u, u) for u in input_uops) + self._externs + scratch_uops, jit=True)
      for t,u,vals in self._symbolic_ret: t.uop = u.substitute({v:v.bind(var_vals.get(v.expr, i)) for v,i in vals.items()}, walk=True)
      return self.ret
    finally:
      for dev in scratch_devs: dev._l1_scratch_pinned = False

  def free_intermediates(self): self._linked, self._l1_scratch_spec, self._copies = None, (), {}

def _prepare_jit_inputs(args, kwargs):
  input_tensors: list[tuple[int|str, Tensor]] = [(name,t) for name,t in list(enumerate(args))+sorted(kwargs.items()) if t.__class__ is Tensor]
  names, tensors = [name for name,_ in input_tensors], [t for _,t in input_tensors]
  # extract tensors from containers (shallow, not recursive to avoid grabbing model weights)
  for x in args + tuple(kwargs.values()):
    it = x if isinstance(x, (tuple,list)) else x.values() if isinstance(x, dict) else []
    tensors += [t for t in it if t.__class__ is Tensor and not any(t is y for y in tensors)]
  if any(t.uop.is_virtual for t in tensors): raise JitError("JIT inputs must be real buffers; use .clone()")
  if len(unrealized_tensors := [x for x in tensors if not x.uop.is_realized]): Tensor.realize(*unrealized_tensors)
  # every storage an input reaches is an input slot, the key is each input as a view of its slots
  input_buf_uops = [b for t in tensors for b in _collect_bufs(t.uop)]
  if len(set(input_buf_uops)) != len(input_buf_uops): raise JitError("duplicate inputs to JIT")
  views = UOp.sink(*(t.uop for t in tensors)).substitute({b:b.as_extern(i) for i,b in enumerate(input_buf_uops)}, extra_pm=mop_cleanup).src
  inputs = [u.unbind_all() for u in views]
  _var_vals = merge_dicts([x[1] for x in inputs] + [dict(v.unbind() for v in (args + tuple(kwargs.values())) if isinstance(v, UOp))])
  var_vals = {k.expr:v for k,v in _var_vals.items()}
  expected_input_info = [(x[0], tuple(sorted(x[1].keys(), key=lambda v: v.expr))) for x in inputs]
  return input_buf_uops, var_vals, names, expected_input_info

class _TinyJit(Generic[ReturnType]):
  def __init__(self, fxn:Callable[..., ReturnType]|None, captured:CapturedJit|None=None, prune=False):
    assert fxn or captured, "need either a function or a CapturedJit"
    self.fxn = fxn
    if isinstance(fxn, type(self.__call__)):
      method = weakref.WeakMethod(fxn)
      def invoke(*args, **kwargs):
        if (bound:=method()) is None: raise ReferenceError("TinyJit method owner was released")
        return bound(*args, **kwargs)
      self.fxn = invoke
    self.captured: CapturedJit|None = captured
    self.cnt: int = 2 if self.fxn is None else 0
    self.prune = prune

  def add_linear(self, linear:UOp, externs:dict[UOp,UOp]):
    self._exports.append((linear, externs))

  def add_export(self, fn:UOp, externs:tuple[UOp, ...]):
    with Context(NO_MEMORY_PLANNER=1): used = (linear:=create_linear(fn)).toposort()
    self._exports.append((linear, {x.as_extern(i): x for i,x in enumerate(externs) if x.is_variable or x.as_extern(i) in used}))

  def reset(self):
    assert self.fxn is not None, "can't reset without function"
    self.cnt = 0
    self.captured = None

  def __reduce__(self):
    assert self.captured is not None, "can't pickle an uncaptured JIT"
    return self.__class__, (None, self.captured)

  def __set_name__(self, owner, name): self.name = name
  def __get__(self, obj, objtype=None):
    if obj is None: return self
    bound = _TinyJit(self.fxn.__get__(obj, objtype), prune=self.prune)
    setattr(obj, self.name, bound)
    return bound

  def run_once(self, *args, **kwargs):
    assert self.fxn is not None
    with launch_batch(): ret = self.fxn(*args, **kwargs)
    if params:=get_parameters(ret): Tensor.realize(*params)
    return ret

  @disable_gc()
  def __call__(self, *args, **kwargs) -> ReturnType:
    input_buf_uops, var_vals, names, expected_input_info = _prepare_jit_inputs(args, kwargs)
    if not JIT or self.cnt == 0:
      # jit ignore
      assert self.fxn is not None
      ret = self.run_once(*args, **kwargs)
    elif self.cnt == 1:
      # jit capture
      assert self.fxn is not None
      if capturing: raise RuntimeError(f"having TinyJit inside another TinyJit is not supported {len(capturing)=} {capturing=}")
      self._exports: list[tuple[UOp, dict[UOp, UOp]]] = []
      capturing.append(self)
      try:
        ret = self.run_once(*args, **kwargs)
      finally: capturing.clear()
      if not len(self._exports): raise JitError("didn't JIT anything!")
      _check_no_non_tensor_return(ret)
      if DEBUG >= 1: print(f"JIT captured {len(self._exports)} exports with {len(input_buf_uops)} inputs")

      # the values of the Variables at capture, inputs are replaced every call
      capture_var_vals = merge_dicts([{x.expr: x.arg.val for x in externs.values() if x.is_bound_var} for _,externs in self._exports])
      exports, self._exports = self._exports, []
      if self.prune:
        input_vars = {x.unbound() for _,externs in exports for x in externs.values() if x.is_variable and x.expr in var_vals}
        exports = prune_exports(exports, set(input_buf_uops) | input_vars, capture_var_vals)
      storage = dedup(x for _,externs in exports for x in externs.values() if not x.is_variable and x not in input_buf_uops)
      # hold all buffers with real storage reachable from live Tensors (e.g. lazy .grad created during capture) and all buffers with
      # allocated storage in the captured linear (e.g. constants baked in by copies): the memory planner can't suballocate those
      live = {u for tref in list(all_tensors) if (t:=tref()) is not None for u in t.uop.toposort() if u.op is Ops.BUFFER}
      held = tuple(u for u in storage if u in live or u.buffer.is_allocated())
      table = {u: UOp.alloc((u.max_numel(),), u.dtype, device=u.device, addrspace=u.addrspace) for u in storage}
      table |= {u: UOp.param(i, u.dtype, u.max_numel(), u.device, addrspace=u.addrspace) for i,u in enumerate(input_buf_uops)}
      table |= {u: u.as_extern(len(input_buf_uops)+i) for i,u in enumerate(held)}
      linears = [l.substitute({e: x.unbound() if x.is_variable else table[x] for e,x in externs.items()}, walk=True) for l,externs in exports]
      linear = UOp(Ops.LINEAR, src=tuple(flatten(l.src for l in linears)))
      linear = compile_linear(memory_plan_rewrite(linear), cache=SCACHE >= 2)
      self.captured = CapturedJit(ret, linear, held, names, expected_input_info, capture_var_vals)
      ret = self.captured(input_buf_uops, var_vals)
    elif self.cnt >= 2:
      # jit exec
      assert self.captured is not None
      if self.captured.expected_names != names: raise JitError(f"args mismatch in JIT: {self.captured.expected_names=} != {names}")
      if self.captured.expected_input_info != expected_input_info:
        raise JitError(f"args mismatch in JIT: {self.captured.expected_input_info=} != {expected_input_info=}")
      ret = self.captured(input_buf_uops, var_vals)

    if JIT: self.cnt += 1
    return ret

# overload signatures support both @TinyJit and @TinyJit(prune=True) syntax
@overload
def TinyJit(fxn:Callable[..., ReturnType], *, prune:bool=False) -> _TinyJit[ReturnType]: ...
@overload
def TinyJit(fxn:None=None, *, prune:bool=False) -> Callable[[Callable[..., ReturnType]], _TinyJit[ReturnType]]: ...
def TinyJit(fxn=None, **kwargs): return (lambda f: _TinyJit(f, **kwargs)) if fxn is None else _TinyJit(fxn, **kwargs)
