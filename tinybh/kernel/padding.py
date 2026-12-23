"""Track a face's inactive lanes. Only a proved identity may flow into a fold."""
from __future__ import annotations
from dataclasses import replace
from math import inf
from tinybh.dtype import dtypes
from tinybh.kernel.ir import (Copy, Elw, Fill, LBinary, LCast, LConst, LRef, LSf, LUnary, LWhere, Loop, Mov, Mvmul,
                              Pack, SRCA, SRCB, Sfpu, SfpMacro, Transpose, Unpack, When, ZeroDst, iter_stmts)
from tinybh.kernel.view import ROW_MAJOR, View

def _extent(v):
  if p := v.buf.pad: return p.rows,p.cols
  if v.dtype in dtypes.bfps: return 16,16
  return (v.shape[0] if v.layout is ROW_MAJOR and len(v.shape) == 4 else v.shape[-2]), 16

def _evaluate(expr, get, lane):
  """Conservative transfer on known pad constants. None denotes an unknown value."""
  def f(x): return _evaluate(x,get,lane)
  match expr:
    case LConst(x): return x
    case LRef(View() as v): return get(v)
    case LSf("lane"): return lane
    case LWhere(c,t,e):
      choice = f(c)
      if choice is not None: return f(t if choice else e)
    case LCast(x,_,False): return 0 if f(x) == 0 else None
    case LUnary(op,x):
      a = f(x)
      if op == "neg" and a is not None: return -a
      if op in ("exp","exp2") and a == 0: return 1.
      if op in ("trunc","stoch_round") and a == 0: return 0.
    case LBinary(op,x,y):
      a,b = f(x),f(y)
      if a is None or b is None: return None
      if op == "lt": return a < b
      if op == "eq": return a == b
      if op == "ne": return a != b
      if op == "max": return max(a,b)
      if op == "min": return min(a,b)
      if op == "add" and (a == 0 or b == 0): return a+b
      if op == "sub" and (a == 0 or b == 0): return a-b
      if op == "mul" and (a == 0 or b == 0): return a*b
  return None

def resolve_padding(nodes, outputs):
  """Propagate pad values through banks. Delay an implicit pack fill until its first consumer."""
  values, fills, banks = {}, {}, {}
  def known(v, default=0.):
    return fills.setdefault(v,default) if isinstance(v,Pack) else v
  def need(v, identity):
    if known(v,identity) != identity:
      raise ValueError(f"unsafe padding for reduction, mask with fill={identity} before folding")
  def read(v):
    return values.get(v.buf, v.buf.pad.fill if v.buf.is_param and v.buf.pad else None)
  def write(dst, v):
    b = dst.buf
    if not b.pad: return
    if b.is_param and not b.output and b.pad.fill is not None and known(v) != b.pad.fill: raise ValueError("write changes the parameter's padding")
    # A loop carry or a partial overwrite must satisfy the same invariant on
    # every visit. A later explicit pack can restore an unknown pad value.
    old = values.get(b,v)
    values[b] = v if old == v else None
  def same(dst, shape):
    if _extent(dst) != shape: raise ValueError(f"expected logical tile {shape} for {dst.render()}")
  def visit(s):
    if isinstance(s,Fill): write(s.dst,s.value)
    elif isinstance(s,ZeroDst): write(s.dst,0.)
    elif isinstance(s,Pack):
      if s.dst.buf.pad:
        same(s.dst,(min(s.rows,s.src.shape[-2]),s.cols))
        if s.l1_acc is not False: need(read(s.dst),0.)
        write(s.dst, s if s.fill is None else s.fill)
    elif isinstance(s,Copy):
      if s.dst.buf.pad:
        same(s.dst,_extent(s.src))
        if not s.src.buf.pad: raise ValueError("copy to a padded face requires matching tile axes")
        write(s.dst,read(s.src))
    elif isinstance(s,Unpack):
      shape, v = _extent(s.src), read(s.src)
      if s.dst is None: banks[1<<s.unit] = (shape[::-1] if s.transpose else shape),v
      elif s.dst.buf.pad or s.src.buf.pad:
        same(s.dst,shape)
        write(s.dst,v)
    elif isinstance(s,Transpose):
      shape,v = banks[SRCB]
      banks[SRCB] = shape[::-1],v
    elif isinstance(s,Mov):
      shape,v = banks[s.src] if isinstance(s.src,int) else (_extent(s.src),read(s.src))
      if isinstance(s.dst,int): banks[s.dst] = shape,v
      elif s.dst.buf.pad:
        same(s.dst,shape)
        write(s.dst,v)
    elif isinstance(s,(Elw,Mvmul)):
      ((ar,ac),a), ((br,bc),b) = banks[SRCA], banks[SRCB]
      if isinstance(s,Elw):
        if s.dst.buf.pad:
          same(s.dst,(ar,ac))
          if s.bcast or (br,bc) != (ar,ac): raise ValueError("padded elw requires matching tiles")
          write(s.dst,0. if known(a) == known(b) == 0 and (not s.acc or read(s.dst) == 0) else None)
      elif s.pool:
        if ar < 16: need(a,-inf)
        if ac < 16 or s.dst.buf.pad: same(s.dst,(1,ac))
        write(s.dst,None)
      else:
        if ar != bc: raise ValueError("GEMM logical K extents differ")
        if ar < 16: need(a,0.); need(b,0.)
        same(s.dst,(br,ac))
        write(s.dst,0. if (ac == 16 or known(a) == 0) and (br == s.dst.shape[-2] or known(b) == 0) and read(s.dst) == 0 else None)
    elif isinstance(s,SfpMacro): write(s.dst,None)
    elif isinstance(s,Sfpu):
      if s.reduce:
        x, = s.read_views
        if x.buf.pad and any(i in s.axis and m < n for i,m,n in zip((x.ndim-2,x.ndim-1),_extent(x),x.shape[-2:])):
          need(read(x), 0. if s.reduce == "add" else -inf)
        write(s.dst,None)
      elif p := s.dst.buf.pad:
        for x in s.read_views:
          if x.buf.pad: same(x,(p.rows,p.cols))
        def get(v): return known(read(v))
        lanes = (r*16+c for r in range(s.dst.shape[-2]) for c in range(16) if r >= p.rows or c >= p.cols)
        vals = {_evaluate(s.expr,get,i) for i in lanes}
        write(s.dst,vals.pop() if len(vals) == 1 else None)
  ops = iter_stmts(nodes)
  while True:
    before = values.copy()
    for s in ops: visit(s)
    if values == before: break
  def finish(body):
    for s in body:
      if isinstance(s,(Loop,When)): yield replace(s,body=list(finish(s.body)))
      elif isinstance(s,Pack) and s.fill is None: yield replace(s,fill=known(s))
      else: yield s
  return list(finish(nodes)), {b:replace(b.pad,fill=known(values.get(b))) for b in outputs if b.pad}
