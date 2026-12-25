"""Python tracing, scope lifetimes and specialization of a kernel signature."""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields, is_dataclass, replace
from functools import partial
import sys
from typing import Callable
from tinybh.dtype import AddrSpace, DType
from tinybh.helpers import TT_GRID, VIZ
from tinybh.hw.program import GRID_ROWS, Grid, L1_END
from tinybh.kernel.emit import assemble_tile_kernel, compile_tile_kernel
from tinybh.kernel.validity import same
from tinybh.kernel.ir import Copy, Kernel, Scope, lane_builder
from tinybh.kernel.sym import Const, Index, Sym, Var, sym
from tinybh.kernel.view import Buf, Signature, Spec, TILED

def origin():
  f = sys._getframe(1)
  while f and (f.f_globals.get("__name__", "").startswith("tinybh.kernel.") or f.f_code.co_filename == "<string>" or
               f.f_globals.get("__name__") == "contextlib"):
    f = f.f_back
  return f"{f.f_code.co_filename}:{f.f_lineno}" if f else ""

_current = ContextVar("kernel_trace", default=None)

def _trace():
  if (tr := _current.get()) is None: raise RuntimeError("hardware effects require @kernel")
  return tr

class _Trace:
  def __init__(self, cores, nargs):
    self.cores, self.nargs = cores, nargs
    self.body, self.bufs, self.outputs = [], [], []
    self.live, self.banks = {}, {}
    self.level, self.counter = 0, 0
    self.cse = {}
    self.mask = Const(True)
    self.aborted = self.probing = False

  def alloc(self, space, shape, dtype, d=1, at=None, layout=TILED, value_range=None, output=False, valid=None):
    if at is not None and (type(at) is not int or at < 0): raise ValueError("at must be a nonnegative integer")
    if d is not None and (type(d) is not int or not 1 <= d <= (2 if space == AddrSpace.REG else 8)):
      raise ValueError(f"invalid ring depth {d}")
    if output and self.level: raise ValueError("declare outputs at kernel scope")
    b = Buf(self.nargs + len(self.bufs) + 1, space, dtype, tuple(shape), slot=self.nargs + len(self.outputs) if output else -1,
            depth=d, at=at, origin=origin(), layout=layout, value_range=value_range, output=output, valid=valid)
    if output: self.outputs.append(b)
    self.bufs.append(b)
    return self.view(b)

  def view(self, b):
    self.live[b] = 0
    return b.view()

  def snapshot(self, v):
    if v.buf not in self.live: raise ValueError(f"block-local value {v.render()} used outside its scope")
    return replace(v,stamp=self.live[v.buf])

  def emit(self, op, where=None):
    for v in (*op.read_views, *op.write_views):
      if v.buf not in self.live: raise ValueError(f"block-local value {v.render()} used outside its scope")
    if isinstance(op,Copy) and (op.src.buf.valid or op.dst.buf.valid) and not same(op.src.valid,op.dst.valid):
      raise ValueError(f"copy requires matching logical extents at {origin()}")
    op = replace(op,origin=origin())
    cond = Const(True) if where is None else _predicate(where)
    self.body.append(op if cond == Const(True) else Scope((op,),cond=cond,origin=op.origin))
    for v in op.write_views: self.live[v.buf] += 1

  @contextmanager
  def block(self):
    outer, banks, live, cse = self.body, self.banks, self.live, self.cse
    self.body, self.banks, self.live, self.cse = [], banks.copy(), live.copy(), {}
    self.level += 1
    try: yield self.body
    except GeneratorExit:
      self.aborted = True
      raise
    finally:
      self.level -= 1
      live.update((b, self.live[b]) for b in live)
      self.body, self.banks, self.live, self.cse = outer, banks, live, cse

def _predicate(cond):
  if isinstance(cond,Index): cond = cond.expr
  if not isinstance(cond, Sym) or not cond.is_bool: raise TypeError("expected a symbolic predicate")
  if any(v.kind == "scalar" for v in cond.vars()): raise ValueError("L1-dependent control is unsynchronized")
  return cond

def loop(start, stop=None, step=1):
  if stop is None: start, stop = 0, start
  if type(step) is not int or step == 0: raise ValueError("loop step must be a nonzero constant integer")
  start, stop = sym(start), sym(stop)
  # verify_memory checks that any scalar trip count is a fixed, read-only L1 input word.
  delta = stop - start if step > 0 else start - stop
  count = (delta.max(0) + abs(step) - 1) // abs(step)
  if count.vmax >= 2**31: raise ValueError("loop trip count must fit a signed RV32 word")
  tr = _trace()
  loc = origin()
  v = Var(f"i{tr.counter}", 0, max(0, count.vmax - 1), "loop")
  tr.counter += 1
  # Replay once to test carried handles. A probe only needs the final
  # versions of its outer places, so nested loops validate on the real pass.
  mark, serial, first = len(tr.bufs), tr.counter, None
  if not tr.probing:
    tr.probing = True
    try:
      with tr.block() as first: yield Index(start + v * step)
    finally: tr.probing = False
    del tr.bufs[mark:]
    tr.counter = serial
  with tr.block() as body: yield Index(start + v * step)
  if not body or first is not None and list(map(type, first)) != list(map(type, body)):
    raise SyntaxError("empty or inconsistent loop body")
  tr.body.append(Scope(tuple(body), var=v, n=int(count) if count.is_const else count, locals=tuple(tr.bufs[mark:]), origin=loc))

@contextmanager
def on(cond):
  tr, cond, loc = _trace(), _predicate(cond), origin()
  outer, tr.mask = tr.mask, tr.mask & cond
  try:
    with tr.block() as body: yield
  finally: tr.mask = outer
  if body: tr.body.append(Scope(tuple(body),cond=cond,origin=loc))

@dataclass(frozen=True, slots=True)
class Span:
  start: int|Index
  length: int
  stop = property(lambda self: self.start+self.length)

def blocks(n, size):
  """One counted loop for complete blocks and at most one static tail."""
  if type(n) is not int or n < 0 or type(size) is not int or size < 1:
    raise ValueError("blocks expects a nonnegative extent and positive block size")
  whole, tail = divmod(n,size)
  if whole:
    for i in loop(whole): yield Span(i*size,size)
  if tail: yield Span(whole*size,tail)

def zip_tiles(*xs):
  if not xs or any(not x.tiles or x.tiles[0] != xs[0].tiles[0] for x in xs):
    raise ValueError("zip_tiles requires equal leading tile extents")
  for i in loop(xs[0].tiles[0]): yield tuple(x[i] for x in xs)

def grid():
  if not TT_GRID: return Grid()
  cols, banks = map(int, TT_GRID.value.split(","))
  if not (1 <= cols <= Grid.cols and 1 <= banks <= Grid.banks): raise ValueError(f"invalid TT_GRID={TT_GRID.value}")
  return Grid(cols, banks)

def _bind_outputs(ir, local, results):
  """Promote returned L1 allocations and keep the returned layout separate from storage."""
  from tinybh.kernel.verify import verify_memory
  masks = verify_memory(ir, ir.body, local) if local else {}
  replacements = {b:replace(b,result=results[b]) for b in ir.outputs}
  for i,b in enumerate(local):
    replacements[b] = replace(replacements[b],slot=len(ir.params)+i,at=None,depth=1,core_mask=masks[b],output=True)
  memo = {}
  def rewrite(x):
    if id(x) in memo: return memo[id(x)]
    if isinstance(x, Buf): return replacements.get(x, x)
    if isinstance(x, (tuple, list)): return type(x)(map(rewrite, x))
    if is_dataclass(x) and not isinstance(x, DType):
      memo[id(x)] = replace(x, **{f.name:rewrite(getattr(x, f.name)) for f in fields(x)})
      return memo[id(x)]
    return x
  return rewrite(replace(ir, params=ir.params + tuple(local)))

class KernelDef:
  def __init__(self, fxn:Callable, *, cores):
    self.fxn, self.cores = fxn, cores
    self.signature = Signature(fxn)
    self._ir_cache, self._cache = {}, {}

  def trace(self, *specs, **config) -> Kernel:
    from tinybh.kernel.dsl import TileView, _expression
    from tinybh.kernel.topology import core
    from tinybh.kernel.view import storage_shape
    specs = self.signature.bind(specs,config)
    key = (tuple(0 if type(x) is int else x for x in specs), tuple(sorted(config.items())))
    if key in self._ir_cache: return self._ir_cache[key]
    n = self.cores
    if isinstance(n, tuple):
      w, h = n
      if not (1 <= w <= grid().cols and 1 <= h <= GRID_ROWS): raise ValueError("invalid launch rectangle")
      n = (w-1)*GRID_ROWS + h
    else: w, h = (n+GRID_ROWS-1)//GRID_ROWS, min(n, GRID_ROWS)
    if type(n) is not int or not 1 <= n <= grid().workers: raise ValueError("invalid worker count")
    tr = _Trace(n, len(specs))
    tr.grid, tr.partial = (w, h), w > 1 and h < GRID_ROWS
    if tr.partial: tr.mask = Var("core_y",0,GRID_ROWS-1,"special") < h
    args, params = [], []
    loc = f"{self.fxn.__code__.co_filename}:{self.fxn.__code__.co_firstlineno}"
    for slot, spec in enumerate(specs):
      if isinstance(spec, Spec):
        b = Buf(slot+1, spec.space, spec.dtype, storage_shape(spec.shape,spec.dtype), spec.name or f"p{slot}", slot,
                origin=loc, mutable=spec.mutable, layout=spec.layout,
                value_range=spec.value_range, core_mask=spec.core_mask, valid=spec.valid)
        params.append(b)
        args.append(TileView(tr.view(b)))
      elif type(spec) is int:
        params.append(Var(f"s{slot}", -2**31, 2**31-1, "param", slot=slot))
        args.append(Index(params[-1]))
      else: raise TypeError(f"invalid argument specification {spec!r}")
    token, builder = _current.set(tr), lane_builder.set(_expression)
    try:
      result = self.fxn(*args, **config)
      if tr.level or tr.aborted: raise SyntaxError("cannot break or return from a traced loop")
      if w > 1 and h < GRID_ROWS: tr.body = [Scope(tuple(tr.body),cond=sym(core.y < h),origin=loc)]
    finally:
      lane_builder.reset(builder)
      _current.reset(token)
    returned = () if result is None else result if isinstance(result, tuple) else (result,)
    for x in returned:
      if not isinstance(x,TileView): raise TypeError("kernels return whole DRAM or L1 allocations")
      v = x._view
      if (v.buf not in tr.bufs or v.buf not in tr.live or v.buf.dst or v.dtype is not v.buf.dtype or
          not v.is_contiguous() or v.offset != Const(0) or v.checks or v.nbytes != v.buf.slot_bytes):
        raise ValueError("return whole, in-scope allocations")
      if (valid := v.valid) and valid.extent is None: raise ValueError("return a rectangular logical extent")
      if v.buf.l1 and (v.buf.at is not None or v.buf.depth not in (None,1)):
        raise ValueError("persistent L1 outputs cannot have a fixed scratch address or ring")
    outputs = tuple(x._view.buf for x in returned)
    local = tuple(b for b in outputs if b.l1)
    if len(set(outputs)) != len(outputs) or set(outputs) != set(tr.outputs).union(local):
      raise ValueError("return each DRAM output allocation exactly once")
    if not tr.body: raise SyntaxError("empty kernel")
    body = tuple(tr.body)
    ir = Kernel(self.fxn.__name__, tuple(params + tr.outputs), n, body, tuple(tr.bufs), outputs)
    results = {x._view.buf:x.spec for x in returned}
    if local or any(b.public_shape != r.shape or b.layout is not r.layout for b,r in results.items()):
      ir = _bind_outputs(ir,local,results)
    self._ir_cache[key] = ir
    return ir

  def build(self, *specs, l1_limit=L1_END, **config):
    ir = self.trace(*specs, **config)
    if not isinstance(l1_limit, int):
      l1_limit = tuple(l1_limit[:ir.cores])
      if len(l1_limit) == ir.cores and len(set(l1_limit)) == 1: l1_limit = l1_limit[0]
    key = (id(ir), l1_limit, bool(VIZ))
    if key not in self._cache: self._cache[key] = compile_tile_kernel(ir, l1_limit=l1_limit)
    return ir, self._cache[key]

  def compile(self, *specs, **config): return self.build(*specs, **config)[1]

  def explain(self, *specs, l1_limit=L1_END, **config):
    from tinybh.kernel.explain import explain
    return explain(self.trace(*specs,**config), l1_limit)

  def assemble(self, *specs, l1_limit=L1_END, **config):
    return assemble_tile_kernel(self.trace(*specs, **config), l1_limit=l1_limit)

  def __call__(self, *args, **config):
    from tinybh.tensor import Tensor
    from tinybh.queue import CommandGraph, _capture
    if (graph := _capture.get()) is not None: return graph(self, *args, **config)
    if not any(isinstance(x, Tensor) for x in args): return self.compile(*args, **config)
    graph = CommandGraph()
    result = graph(self, *args, **config)
    if not graph.is_offline: graph.compile(outputs=result).run(wait=True)
    return result

def kernel(*, cores): return partial(KernelDef, cores=cores)
