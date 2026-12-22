"""Kernels as plain Python, traced to the UOps of tinybh.compiler. Every construct emits UOps directly, in the order written:

  @kernel(cores=n)        declare a kernel running on `n` cores (int, or callable of kwargs; omit for cores(n) inside)
  buf[view] = value       STORE value to that view of buf (DRAM <-> L1, L1 <-> Dst, ops, or fill Dst with a number).
                          Storing Dst -> DRAM or loading dst(DRAM) auto-stages through an L1 buffer (depth 2 in loops); write l1(...) explicitly for
                          custom depth, dtype, reuse, or multicast.
  buf[view] += value      FPU add to Dst (`d += mvmul(a, b)`, `elwmul`, `elwadd`), SFPU arithmetic on Dst, or pack-accumulate to L1.
                          `d -= value` and `d *= value` emit SFPU arithmetic on Dst.
  dst[:] = a*b + 1.0      SFPU arithmetic on tiles of Dst (including RISC bool conditions and float .where()).
  l1(value, ...)          allocate L1 of value's shape/dtype and STORE value to it.
  dst(value, ...)         allocate Dst (compiler auto-places slots and depth unless at=/depth= are given) and STORE value to it.
  reduce_sum / reduce_max reduce a Dst tile or multi-tile expression (e.g. `reduce_sum(x * q, rows=1)`) via SFPU + dst_reduce.
  for i in loop(n):       RANGE and END after the body (n may be a UOp; Python's range() unrolls).
  with when(cond):        IF RANGE of 0 or 1 trips and END after the body.
  core_id()               this core's index in [0, cores). `mcast_rows(view)` multicasts a DRAM read across each row of cores.
  scalar(buf, *idx)       load one int32/float32 from L1 (with optional flat/tuple index) for RISC indices or SFPU broadcast.

The trace retains statement order and loop boundaries in one LINEAR body.
All hardware abstractions (DRAM, L1, Dst, depths, units, multicasts, sends, raw_tensix, raw_rv32) stay explicit and overridable."""
from __future__ import annotations
import contextlib, functools, inspect, re
from dataclasses import replace
from typing import Any, Callable, Iterator
from tinybh import compiler as tt
from tinybh.compiler import (BRISC, MATH, NCRISC, PACK, UNPACK, Broadcast, addr, coord, core_y, dst_bcast, dst_bitcast, dst_reduce,
                             elwadd, elwmul, elwsub, exchange, gather, grid, mcast, mcast_all, mcast_col, mcast_row, mvmul, pack, raw_rv32, raw_tensix,
                             relu, send, sfpmacro, sfpu, share, tileize, tiles, transpose)
from tinybh.compiler.lregs import SF, at as lreg_at, fabs, lane
from tinybh.compiler.math import exp, exp2, gelu, log2, recip, rsqrt, sigmoid, silu, sqrt, tanh
from tinybh.dtype import AddrSpace, DType, dtypes
from tinybh.helpers import prod
from tinybh.ir.ops import AxisType, GroupOp, Ops, UOp

class Trace:
  """Ordered UOps. A statement may appear more than once, even when hash-consed."""
  def __init__(self):
    self.body, self.open, self.lines = list[UOp](), list[UOp](), list[str]()
    self.count, self.next_loop = None, 0
  def store(self, out:UOp, val:Any):
    if isinstance(val, UOp):
      if (expr:=lanes(val, out)) is not None: val = expr
      if out.addrspace is AddrSpace.REG: val = tt.faces(val)
      if out.addrspace is AddrSpace.GLOBAL and (val.addrspace is AddrSpace.REG or
          val.op is Ops.CALL and isinstance(val.body.arg.code, tt.PACKER)):
        val = l1(val, dtype=out.dtype, depth=self.depth)
    self.body.append(out.store(val))
    line, text = tt.written_at()
    self.lines.append(f"{line}: {text}")
  @property
  def depth(self): return 2 if any(r.axis_type is AxisType.LOOP for r in self.open) else 1
  def begin(self, r:UOp):
    self.next_loop += 1
    self.open.append(r)
    self.body.append(r)
  def end(self, r:UOp):
    if self.open.pop() is not r or self.body[-1] is r: raise SyntaxError("a loop() or when() with no statement in it")
    self.body.append(UOp(Ops.NOOP).end(r))

_traces: list[Trace] = []
def _trace() -> Trace:
  if not _traces: raise RuntimeError("statements of a kernel belong in a function under @kernel")
  return _traces[-1]
def _view(buf:UOp, idx) -> UOp: return buf if isinstance(idx, slice) and idx == slice(None) else buf[idx]
def _setitem(self:UOp, idx, val):
  # buf[idx] += x is buf[idx].__iadd__(x), whose STORE is made then, and this with the view that returns
  if (out:=_view(self, idx)) is not val: _trace().store(out, val)
def _iadd(self:UOp, val):
  """d += value, for a buffer. Anything else is added up as ever, and so is all that isn't in a kernel"""
  if not _traces or self.addrspace not in (AddrSpace.REG, AddrSpace.LOCAL) or _is_alu(self): return NotImplemented
  code = val.body.arg.code if isinstance(val, UOp) and val.op is Ops.CALL else None
  if self.addrspace is AddrSpace.LOCAL:
    if isinstance(code, tt.PACKER): val = tt.pack(val.src_without_body[0], **{k:getattr(code, k) for k in ("relu", "cols", "fill", "untileize")}, l1_acc=True)
    elif isinstance(val, UOp) and _is_tile(val): val = tt.pack(val, l1_acc=True)
    else: raise TypeError("only the packer adds to L1: buf += d, or pack(d, ...), of tiles in Dst")
  elif isinstance(code, (tt.MVMUL, tt.ELW)):
    val = tt.native(replace(code, acc=True) if isinstance(code, tt.ELW) else code, *val.src_without_body[:2], self, like=self)
  else: val = self + val
  _trace().store(self, val)
  return self
def _isub(self:UOp, val):
  if not _traces or self.addrspace is not AddrSpace.REG or _is_alu(self): return NotImplemented
  _trace().store(self, self - val)
  return self
def _imul(self:UOp, val):
  if not _traces or self.addrspace is not AddrSpace.REG or _is_alu(self): return NotImplemented
  _trace().store(self, self * val)
  return self
UOp.__setitem__, UOp.__iadd__, UOp.__isub__, UOp.__imul__ = _setitem, _iadd, _isub, _imul  # type: ignore[attr-defined]

# ***** statements & buffers *****

def loop(n:int|UOp) -> Iterator[UOp]:
  t = _trace()
  t.begin(r:=UOp.range(n.ssimplify() if isinstance(n, UOp) else n, t.next_loop))
  yield r
  t.end(r)
@contextlib.contextmanager
def when(cond:UOp) -> Iterator[None]:
  t = _trace()
  t.begin(r:=tt.when(cond, slot=t.next_loop))
  yield
  t.end(r)
def cores(n:int|UOp) -> UOp:
  if (t:=_trace()).count is not None: raise SyntaxError("cores() is given once")
  t.count = n
  return tt.core_id(n if isinstance(n, int) else int(n.vmax))
def core_id(n:int|None=None) -> UOp:
  """This core's index in [0, n). Inside @kernel, defaults to the kernel's core count."""
  if n is None and _traces and (c:=_traces[-1].count) is not None: n = c if isinstance(c, int) else int(c.vmax)
  return tt.core_id(n)
def core_x(n:int|None=None) -> UOp:
  """This core's column in [0, n). Inside @kernel with fixed cores, defaults to the launched column count."""
  if n is None and _traces and isinstance(c:=_traces[-1].count, int):
    from tinybh.hw.program import GRID_ROWS
    n = min(grid().cols, -(-c // GRID_ROWS))
  return tt.core_x(n)
def mcast_rows(x:int|UOp, n:int|None=None):
  """On an int: tt.mcast_rows(n) Group. On a DRAM UOp view: share(view, mcast_rows(cores))."""
  if isinstance(x, int): return tt.mcast_rows(x)
  if n is None:
    c = _trace().count
    if not isinstance(c, int): raise ValueError("mcast_rows(view) needs a fixed integer core count (pass n= or @kernel(cores=...))")
    n = c
  return tt.share(x, tt.mcast_rows(n))
def scalar(x:UOp, *idx) -> UOp:
  """Load one int32/float32 from L1 view x. Optional index: scalar(buf, i) flattens buf and indexes i; scalar(buf, r, c) indexes [r, c]."""
  if idx: x = x.reshape((-1,))[idx[0]] if len(idx) == 1 else x[idx]
  return tt.scalar(x)

def _alloc(ring:Callable[..., UOp], *, auto_dst:bool=False) -> Callable[..., UOp]:
  @functools.wraps(ring)
  def alloc(*n, **kw) -> UOp:
    if auto_dst:
      kw.setdefault("at", None)
      kw.setdefault("depth", None)
    if not n or not isinstance(val:=n[0], UOp): return ring(*n, **kw)
    if auto_dst and (val.addrspace is AddrSpace.GLOBAL or val.op is Ops.CALL and isinstance(val.body.arg.code, tt.SHARE)):
      val = l1(val, depth=_trace().depth)
    shape = val.shape
    if shape == () and auto_dst and (parsed:=_sfpu_expr(val)) is not None:
      shape = max((u.shape for u in parsed[1] if u.shape != ()), key=lambda s: prod(s[:-2]), default=())
    if shape == (): raise TypeError("an op without tiles to take its shape from: store it to an l1() or dst() of one")
    bits = {dtypes.bfp8: 8, dtypes.bfp4: 4}.get(val.dtype)
    buf = ring(*shape[:-2], **{"rows": shape[-2] if bits is None else shape[-2]*16//(1 + 2*bits), "dtype": val.dtype, **kw})
    buf[:] = val
    return buf
  return alloc
l1, dst = _alloc(tt.l1), _alloc(tt.dst, auto_dst=True)
def l1_tensor(*shape:int|tuple[int, ...], dtype:DType=dtypes.float32, device:str|None=None):
  """Allocate a persistent per-core L1-resident Tensor that lives across kernel launches."""
  from tinybh.tensor import Tensor
  return Tensor.l1(*shape, dtype=dtype, device=device)

# ***** arithmetic & reductions on tiles of Dst *****

def _is_tile(u:UOp) -> bool:
  while u.op in (Ops.AFTER, Ops.RESHAPE, Ops.SHRINK, Ops.INDEX, Ops.PERMUTE, Ops.EXPAND, Ops.BITCAST): u = u.src[0]
  return u.op is Ops.ALLOC and u.addrspace is AddrSpace.REG
def _is_alu(u:UOp) -> bool:
  return u.op in GroupOp.ALU or u.op in (Ops.CAST, Ops.BITCAST) or u.op is Ops.CALL and isinstance(u.body.arg.code, SF)
def _sfpu_expr(val:UOp) -> tuple[UOp, dict[UOp, UOp], Callable[[UOp], bool]]|None:
  @functools.cache
  def constant(u:UOp) -> bool:
    return u.op is Ops.CONST or u.op is Ops.EXPAND and constant(u.src[0]) or _is_alu(u) and u.op is not Ops.CALL and all(map(constant, u.src))
  @functools.cache
  def on_sfpu(u:UOp) -> bool:
    if _is_tile(u): return True
    if not _is_alu(u): return False
    if u.op is Ops.CALL: return True
    if any(map(on_sfpu, u.src)): return True
    # RISCs have no float instructions: any non-constant float ALU (e.g. (cond).where(scalar_f32, 0.0)) runs on SFPU.
    return dtypes.is_float(u.dtype) and not constant(u)
  if not _is_alu(val) or not on_sfpu(val): return None
  xs = dict[UOp, UOp]()
  @functools.cache
  def body(u:UOp) -> UOp:
    if u.op is Ops.EXPAND and (constant(u) or _is_tile(u)): return body(u.src[0])
    if u.op is Ops.CONST: return u
    if constant(u) or on_sfpu(u) and not _is_tile(u): return u.replace(src=tuple(s if s.op is Ops.NATIVE else body(s) for s in u.src))
    if u.op is Ops.CALL and not isinstance(u.body.arg.code, (tt.SCALAR, tt.ADDR)):
      raise TypeError(f"{type(u.body.arg.code).__name__} isn't arithmetic on lanes: store it to a dst() first")
    if u.dtype is dtypes.bool:
      k = u.cast(dtypes.int32)
      return xs.setdefault(k, UOp.param(len(xs), dtypes.int32, (), addrspace=AddrSpace.ALU)).ne(0)
    return xs.setdefault(u, UOp.param(len(xs), u.commit_dtype(), (), addrspace=AddrSpace.ALU))
  return body(val), xs, on_sfpu

def lanes(val:UOp, out:UOp) -> UOp|None:
  """The sfpu() that val, arithmetic on tiles of Dst, is short for. Its operands are the tiles, and what doesn't depend on a lane: the RISC
  computes that, as it does an index. None: val is something else"""
  if (parsed:=_sfpu_expr(val)) is not None:
    if out.addrspace is not AddrSpace.REG: raise TypeError("arithmetic is done in Dst: store it to a dst() of your choice, then pack that")
    expr, xs, _ = parsed
    return tt.sfpu(lambda *_: expr, *xs, like=out)
  # a number of the RISC's fills all of Dst that it's stored to
  if val.shape == () and out.addrspace is AddrSpace.REG and val.dtype in (dtypes.int32, dtypes.float32) and val.op is not Ops.CONST and \
     (val.op is not Ops.CALL or isinstance(val.body.arg.code, tt.SCALAR)): return tt.sfpu(lambda v: v, val, like=out)
  return None

def _reduce(x:UOp, op:Ops, *, axis:tuple[int, ...]=(1, 2), rows:int|None=None, thread:int=MATH) -> UOp:
  """Reduce a Dst tile or multi-tile expression (e.g. `reduce_sum(x * q, rows=1)`) across tiles (if >1 tile) and lanes."""
  nt, in_rows = int(prod(x.shape[:-2])) if len(x.shape) > 2 else 1, int(x.shape[-2])
  out_rows = in_rows if rows is None else rows
  like = UOp.alloc((out_rows * 16,), x.dtype, -1, AddrSpace.REG).reshape((1, out_rows, 16))
  if nt > 1:
    tmp = dst(1, rows=in_rows, dtype=x.dtype)
    if (parsed:=_sfpu_expr(x)) is not None:
      expr, xs, _ = parsed
      tiled = {p for u,p in xs.items() if _is_tile(u) and int(prod(u.shape[:-2])) == nt}
      at_t = lambda t: expr.substitute({p: lreg_at(p, t) for p in tiled}, walk=True)
      tmp[:] = tt.sfpu(lambda *_: functools.reduce(lambda a,b: a.alu(op, b), (at_t(t) for t in range(nt))), *xs, like=tmp, thread=thread)
    else:
      tmp[:] = tt.sfpu(lambda v: functools.reduce(lambda a,b: a.alu(op, b), (lreg_at(v, t) for t in range(nt))), x, like=tmp, thread=thread)
    x = tmp
  elif _is_alu(x): x = dst(x)
  return tt.dst_reduce(x, op, like=like, axis=axis, thread=thread)
def reduce_sum(x:UOp, *, axis:tuple[int, ...]=(1, 2), rows:int|None=None, thread:int=MATH) -> UOp:
  """Sum a Dst tile or multi-tile expression (e.g. `reduce_sum(x * y, rows=1)`), broadcast to every lane."""
  return _reduce(x, Ops.ADD, axis=axis, rows=rows, thread=thread)
def reduce_max(x:UOp, *, axis:tuple[int, ...]=(1, 2), rows:int|None=None, thread:int=MATH) -> UOp:
  """Max of a Dst tile or multi-tile expression, broadcast to every lane."""
  return _reduce(x, Ops.MAX, axis=axis, rows=rows, thread=thread)

# ***** common helpers (all emit plain UOps) *****

def select(i:UOp, pairs:tuple[tuple[int, int], ...]) -> UOp|int:
  """Piecewise lookup: the value of the last (start, val) with start <= i."""
  return functools.reduce(lambda x, r: (i >= r[0]).where(r[1], x), pairs[1:], pairs[0][1])
def gemv_add(d:UOp, W:UOp, x:UOp, *, depth:int=4, phases:int=0):
  """d += W @ x: stream W[o] through an L1 ring of `depth`, multiplying each inner tile `i` with x[o, i]."""
  n_o, n_i = int(W.shape[0]), int(W.shape[1])
  xr = x.reshape((n_o, n_i, *x.shape[-2:]))
  if n_o == 1:
    w = l1(W[0])
    for i in loop(n_i): d += mvmul(transpose(w[i]) if w.dtype in dtypes.bfps else w[i], xr[0, i], phases=phases)
  else:
    for o in loop(n_o):
      w = l1(W[o], depth=min(depth, n_o))
      for i in loop(n_i): d += mvmul(transpose(w[i]) if w.dtype in dtypes.bfps else w[i], xr[o, i], phases=phases)
def gemv(d:UOp, W:UOp, x:UOp, *, depth:int=4, phases:int=0):
  """d = W @ x: zero d, then stream W @ x into it."""
  d[:] = 0
  gemv_add(d, W, x, depth=depth, phases=phases)

# ***** kernels *****

def empty_like(x, *, shape=None, dtype=None):
  """A lazy DRAM result on x's device, preserving the tile layout by default."""
  from tinybh.tensor import Tensor, _launches
  shape = x.shape if shape is None else shape
  if _launches and isinstance(x.device, str) and all(isinstance(d, int) for d in shape):
    return Tensor(UOp.new_buffer(x.device, prod(shape), dtype or x.dtype).reshape(shape))
  return Tensor.empty(shape, dtype=dtype or x.dtype, device=x.device)

def l1_like(x, *, shape=None, dtype=None):
  return l1_tensor(x.shape if shape is None else shape, dtype=dtype or x.dtype, device=x.device)

def grid_jobs(n:int, *, blk:int=1, row_balanced:bool=False):
  """Distribute n blocks of blk elements. In row-balanced mode every
  worker in a multicast row gets the same number of jobs, without padding."""
  if n < 1 or blk < 1: raise ValueError("grid_jobs needs positive counts")
  from tinybh.hw.program import GRID_ROWS
  nc = _trace().count
  if nc is None:
    nc = min(grid().workers, n)
    if row_balanced:
      cols = next(k for k in range(max(1, nc // GRID_ROWS), 0, -1) if n % k == 0)
      nc = min(n, GRID_ROWS * cols)
    cores(nc)
  if not isinstance(nc, int): raise ValueError("grid_jobs requires a fixed core count")
  c, (base, more) = core_id(), divmod(n, nc)
  if row_balanced and nc > GRID_ROWS:
    cols, tail = divmod(nc, GRID_ROWS)
    if tail or n % cols: raise ValueError("row-balanced jobs require full columns and a job count divisible by the column count")
    # Prioritize bottom rows (y=9..0) where Blackhole NoC0 DRAM bandwidth is highest.
    c = (GRID_ROWS - 1 - core_y()) * cols + core_x()
  for i in loop((c < more).where(base + 1, base)):
    yield (c + i * nc) * blk

def _peers():
  from tinybh.hw.program import GRID_ROWS
  n = _trace().count
  if not isinstance(n, int) or n < 1: raise ValueError("collectives need a fixed core count")
  return n, core_id(), lambda i: coord(i // GRID_ROWS, i % GRID_ROWS)

def _tree(x:UOp, reduce:bool):
  n, c, at = _peers()
  if n == 1: return
  levels = (n-1).bit_length()
  for i in loop(levels):
    step = 1 << (i if reduce else levels-1-i)
    left = (c & (2*step-1)).eq(0) & (c+step < n)
    right = (c & (2*step-1)).eq(step)
    snd, recv, delta = (right, left, -step) if reduce else (left, right, step)
    incoming = l1(send(x, snd.where(at(c+delta), 0), recv.where(at(c-delta), 0)))
    with when(recv):
      count = int(prod(x.shape[:-2]))
      block = next(k for k in range(min(count, 8), 0, -1) if not count % k)
      a,b = (v.reshape(count//block, block, *x.shape[-2:]) for v in (x, incoming))
      for j in loop(count//block):
        d = dst(b[j])
        if reduce: d += dst(a[j])
        a[j] = d

def bcast(x:UOp):
  """Broadcast core zero's tiled L1 buffer in place."""
  _tree(x, False)

def all_reduce(x:UOp):
  """Sum tiled L1 buffers in place, including a partial final column."""
  _tree(x, True)
  bcast(x)

def bcast_all(x:UOp) -> UOp:
  """In-place hardware L1 multicast from worker 0 to all active workers of this launch (single FW_BCAST RECT_ALL)."""
  c = _trace().count
  if not isinstance(c, int): raise ValueError("bcast_all(buf) needs a fixed integer core count")
  x[:] = share(x, mcast_all(c, noc=1))
  return x

def all_gather(x:UOp) -> UOp:
  """Collect a tiled L1 value from every worker, indexed by source core (ring over NoC1, O(1) KERNEL_CTRL)."""
  n,c,at = _peers()
  out = l1(n, *x.shape[:-2], rows=x.shape[-2], dtype=x.dtype)
  count = int(prod(x.shape[:-2]))
  block = next(k for k in range(min(count, 8), 0, -1) if not count % k)
  src_v, dst_v = x.reshape(count//block, block, *x.shape[-2:]), out[c].reshape(count//block, block, *x.shape[-2:])
  for j in loop(count//block): dst_v[j] = dst(src_v[j])
  if n > 1:
    to, frm = at((c+1)%n), at((c+n-1)%n)
    for i in loop(n-1):
      idx = (c+n-i)%n
      out[idx] = send(out[idx], to, frm)
  return out

def _eval_cores(c, params:tuple[UOp, ...], cfg:dict[str, Any]):
  if not callable(c): return c
  csig = inspect.signature(c)
  has_pos = any(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD, p.VAR_POSITIONAL) for p in csig.parameters.values())
  return c(*params, **cfg) if has_pos else c(**cfg)

def kernel(fxn:Callable[..., None]|None=None, *, out:Callable|None=None, cores:int|UOp|Callable[..., int|UOp]|None=None) -> Callable[..., Any]:
  """@kernel or @kernel(cores=...): fxn(*buffers, numbers and Variables, *, what it is specialized for) emits the kernel's UOps."""
  if fxn is None: return lambda f: kernel(f, cores=cores, out=out)
  sig = inspect.signature(fxn)
  @functools.cache
  def build(*params:UOp, **cfg) -> UOp:
    _traces.append(t:=Trace())
    try:
      if cores is not None: t.count = _eval_cores(cores, params, cfg)
      with tt.numbered(): fxn(*params, **cfg)
    finally: _traces.pop()
    if t.open: raise SyntaxError(f"{fxn.__name__} left a loop() or when() before its end")
    if not t.body or t.count is None: raise SyntaxError(f"{fxn.__name__} needs a statement and its cores()")
    name = re.sub(r"\W+", "_", "_".join([fxn.__name__, *(str(v) for v in cfg.values())])).strip("_")
    return tt.kernel(name, lambda *_: UOp(Ops.LINEAR, src=tuple(t.body)), t.count, lines=t.lines)(*params)
  @functools.wraps(fxn)
  def call(*args, **cfg):
    from tinybh.tensor import Tensor
    result = None
    if out is not None and any(isinstance(a, Tensor) for a in args):
      # A caller may retain the same output storage across different JITs.
      result = cfg.pop("out", None)
      if result is None: result = out(*args, **cfg)
      outputs = result if isinstance(result, tuple) else (result,)
      if not outputs or not all(isinstance(t, Tensor) for t in outputs): raise TypeError("out= must return a Tensor or tuple of Tensors")
      args = (*args, *outputs)
    bound = sig.bind(*args, **cfg)
    bound.apply_defaults()
    if not any(isinstance(a, Tensor) for a in args): return build(*args, **bound.kwargs)
    args = [UOp.const(a) if isinstance(a, (int, float)) else a for a in args]
    written = tt.launch(functools.partial(build, **bound.kwargs), *args)
    if result is not None and any(all(o is not t for t in written) for o in outputs): raise ValueError("kernel did not write every declared output")
    return result
  return call

@kernel
def cast_tiles(x, y):
  """Convert tiled DRAM between FP32 and BF16 through Dst."""
  rows = next(r for r in (16, 8, 4, 2, 1) if x.numel() % (16*r) == 0)
  n = x.numel() // (16*rows)
  block = next(b for b in (4, 2, 1) if n % b == 0)
  a, b = (v.reshape(-1, block, rows, 16) for v in (x, y))
  for i in grid_jobs(n // block): b[i] = dst(a[i], dtype=dtypes.float32)

__all__ = [
  "UNPACK", "MATH", "PACK", "BRISC", "NCRISC", "Broadcast",
  "kernel", "empty_like", "l1_like", "grid_jobs", "all_reduce", "all_gather", "bcast", "bcast_all", "cores", "core_id", "core_x", "core_y", "coord", "grid",
  "l1", "l1_tensor", "dst", "tiles", "loop", "when", "scalar", "addr",
  "mcast", "mcast_row", "mcast_rows", "mcast_col", "mcast_all", "share", "send", "gather", "exchange",
  "mvmul", "elwadd", "elwsub", "elwmul", "transpose", "tileize", "pack",
  "sfpu", "sfpmacro", "dst_reduce", "dst_bcast", "dst_bitcast", "raw_tensix", "raw_rv32",
  "reduce_sum", "reduce_max", "select", "gemv", "gemv_add",
  "lane", "fabs", "relu", "exp", "exp2", "log2", "sqrt", "rsqrt", "recip", "sigmoid", "tanh", "silu", "gelu",
]
