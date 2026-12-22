"""Kernels as plain Python, traced to the UOps of tinybh.compiler. One line is one UOp, in the order written, and nothing else is emitted:

  buf[view] = value       a STORE of value to that view of buf. value is what you would give .store(): a view (DRAM read or write, unpack,
                          pack), 0, or an op (mvmul, share, pack, sfpu, dst_reduce, ...)
  dst[:] = a*b + 1.0      the same as dst[:] = sfpu(lambda a, b: a*b + 1.0, a, b), for arithmetic on tiles of Dst
  l1(value, ...)          an l1() of value's shape and dtype, then that STORE. dst(value, ...) too
  for i in loop(n):       a RANGE, and its END after the body. n may be a UOp. Python's own range() unrolls
  with when(cond):        the RANGE of 0 or 1 trips that compiler.when makes, and its END. Python's own `if` picks what is emitted
  core = cores(n)         launch on the first n cores. core is core_id(n)

A buffer named in a statement is what it holds there: its ALLOC or PARAM .after() the statement before. So the statements are one chain, and the
linearizer has no order left to choose. Which unit, thread, Dst slot, depth and format, what is shared and what is kept is written down or it is
the default of the function in tinybh.compiler. Being plain Python, a kernel can call functions that emit statements, and use any of its syntax.

  @kernel
  def scale(x, y, *, n, by):              # buffers, then what the kernel is specialized for
    core = cores(n)
    d = dst(l1(tiles(x, n, 1)[core]), at=0)
    d[:] = d * by
    tiles(y, n, 1)[core] = l1(d)

scale(x, y, n=4, by=2.0) on Tensors launches it and leaves the result in y. On UOps it is the kernel's SINK."""
from __future__ import annotations
import contextlib, functools, inspect, re
from typing import Any, Callable, Iterator
from tinybh import compiler as tt
from tinybh.compiler.lregs import SF
from tinybh.dtype import AddrSpace
from tinybh.ir.ops import GroupOp, Ops, UOp

class Trace:
  """The kernel being written: the last UOp of the chain, and each open or closed loop's RANGE with its place in it"""
  def __init__(self): self.last, self.ranges, self.open, self.count = None, dict[UOp, UOp](), list[UOp](), None
  def now(self, u:UOp) -> UOp:
    """u with its buffers and loops as they are at this statement"""
    if u.op is Ops.RANGE: return self.ranges.get(u, u)
    if u.op is Ops.ALLOC or u.op is Ops.PARAM and u.addrspace is AddrSpace.GLOBAL: return u if self.last is None else u.after(self.last)
    if u.op in (Ops.AFTER, Ops.NATIVE) or not u.src: return u
    return u.replace(src=tuple(map(self.now, u.src)))
  def store(self, out:UOp, val:Any):
    if isinstance(val, UOp) and (expr:=lanes(val, out)) is not None: val = expr
    self.last = self.now(out).store(self.now(val) if isinstance(val, UOp) else val)
  def begin(self, r:UOp) -> UOp:
    bound = self.now(r.src[0])
    self.last = self.ranges[r] = r.replace(src=(bound if self.last is None else bound.after(self.last),))
    self.open.append(r)
    return r
  def end(self, r:UOp):
    if self.open.pop() is not r or self.last is self.ranges[r]: raise SyntaxError("a loop() or when() with no statement in it")
    self.last = self.last.end(self.ranges[r])

_traces: list[Trace] = []
def _trace() -> Trace:
  if not _traces: raise RuntimeError("statements of a kernel belong in a function under @kernel")
  return _traces[-1]
def _setitem(self:UOp, idx, val): _trace().store(self if isinstance(idx, slice) and idx == slice(None) else self[idx], val)
UOp.__setitem__ = _setitem  # type: ignore[attr-defined]

# ***** statements *****

def loop(n:int|UOp) -> Iterator[UOp]:
  t = _trace()
  yield t.begin(r:=UOp.range(n, len(t.ranges)))
  t.end(r)
@contextlib.contextmanager
def when(cond:UOp) -> Iterator[None]:
  t = _trace()
  t.begin(r:=tt.when(cond, slot=len(t.ranges)))
  yield
  t.end(r)
def cores(n:int|UOp) -> UOp:
  if (t:=_trace()).count is not None: raise SyntaxError("cores() is given once")
  t.count = n
  return tt.core_id(n if isinstance(n, int) else int(n.vmax))
def _alloc(ring:Callable[..., UOp]) -> Callable[..., UOp]:
  @functools.wraps(ring)
  def alloc(*n, **kw) -> UOp:
    if not n or not isinstance(val:=n[0], UOp): return ring(*n, **kw)
    buf = ring(*val.shape[:-2], **{"rows": val.shape[-2], "dtype": val.dtype, **kw})
    buf[:] = val
    return buf
  return alloc
l1, dst = _alloc(tt.l1), _alloc(tt.dst)

# ***** arithmetic on tiles of Dst *****

def _is_tile(u:UOp) -> bool:
  while u.op in (Ops.AFTER, Ops.RESHAPE, Ops.SHRINK, Ops.INDEX, Ops.PERMUTE): u = u.src[0]
  return u.op is Ops.ALLOC and u.addrspace is AddrSpace.REG
def _is_alu(u:UOp) -> bool:
  return u.op in GroupOp.ALU or u.op in (Ops.CAST, Ops.BITCAST) or u.op is Ops.CALL and isinstance(u.body.arg.code, SF)
def lanes(val:UOp, out:UOp) -> UOp|None:
  """The sfpu() that val, arithmetic on tiles of Dst, is short for. Its operands are the tiles, and what doesn't depend on a lane: the RISC
  computes that, as it does an index. None: val is something else"""
  @functools.cache
  def per_lane(u:UOp) -> bool: return _is_tile(u) or _is_alu(u) and (u.op is Ops.CALL or any(map(per_lane, u.src)))
  if not _is_alu(val) or not per_lane(val): return None
  if out.addrspace is not AddrSpace.REG: raise TypeError("arithmetic is done in Dst: store it to a dst() of your choice, then pack that")
  xs = dict[UOp, UOp]()  # the operands, in the order they are read, and what stands for each in the expression
  @functools.cache
  def constant(u:UOp) -> bool:
    return u.op is Ops.CONST or u.op is Ops.EXPAND and constant(u.src[0]) or _is_alu(u) and u.op is not Ops.CALL and all(map(constant, u.src))
  @functools.cache
  def body(u:UOp) -> UOp:
    if u.op is Ops.EXPAND and constant(u): return body(u.src[0])  # a lane has no shape
    if u.op is Ops.CONST: return u
    if constant(u) or per_lane(u) and not _is_tile(u): return u.replace(src=tuple(s if s.op is Ops.NATIVE else body(s) for s in u.src))
    return xs.setdefault(u, UOp.param(len(xs), u.commit_dtype(), (), addrspace=AddrSpace.ALU))
  expr = body(val)
  return tt.sfpu(lambda *_: expr, *xs, like=out)

# ***** kernels *****

def _stored(sink:UOp) -> set[int]:
  """The params a kernel writes"""
  def base(u:UOp) -> UOp: return u if u.op in (Ops.PARAM, Ops.ALLOC) else base(u.src[0])
  return {b.arg.slot for u in sink.toposort() if u.op is Ops.STORE and (b:=base(u.src[0])).op is Ops.PARAM}

def kernel(fxn:Callable[..., None]) -> Callable[..., Any]:
  """fxn(*buffers and Variables, *, what it is specialized for) emits the kernel's statements. See the top of this file"""
  sig = inspect.signature(fxn)
  @functools.cache
  def build(*params:UOp, **cfg) -> UOp:
    _traces.append(t:=Trace())
    try: fxn(*params, **cfg)
    finally: _traces.pop()
    if t.open: raise SyntaxError(f"{fxn.__name__} left a loop() or when() before its end")
    if t.last is None or t.count is None: raise SyntaxError(f"{fxn.__name__} needs a statement and its cores()")
    name = re.sub(r"\W+", "_", "_".join([fxn.__name__, *(str(v) for v in cfg.values())])).strip("_")
    return tt.kernel(name, lambda *_: t.last, t.count)(*params)
  @functools.wraps(fxn)
  def call(*args, **cfg):
    from tinybh.tensor import Tensor
    bound = sig.bind(*args, **cfg)
    bound.apply_defaults()
    if not any(isinstance(a, Tensor) for a in args): return build(*args, **bound.kwargs)
    sinks = list[UOp]()
    new = tt.run_kernel(lambda *params: (sinks.append(build(*params, **bound.kwargs)), sinks[-1])[1], *args)
    for i,n in zip([i for i,a in enumerate(args) if isinstance(a, Tensor)], new):
      if i in _stored(sinks[0]): args[i].uop = n.uop
  return call
