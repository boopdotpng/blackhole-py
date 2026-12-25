"""Fuse SSA pointwise values, keeping real Dst boundaries when an LReg body cannot fit."""
from __future__ import annotations
from collections import defaultdict
from dataclasses import replace
from tinybh.arch import SFPU_LREGS
from tinybh.dtype import dtypes
from tinybh.hw import tensix as tt
from tinybh.kernel.ir import (LBinary, LConst, LParam, LSf, LRef, Scope, Sfpu, bind_lane, iter_lane, iter_stmts, lane_key, map_lane, node_stmts)
from tinybh.kernel.lregs import FMT, SFPUError, _word_lregs, compile_sfpu, interleave2, lreg, lregs_of, subst_lane
from tinybh.kernel.sym import Sym
from tinybh.kernel.view import View

def order_key(x):
  # SFPGT orders sign-magnitude words, including -0 < +0. Flip the
  # magnitude bits of negatives. This bijection is its own inverse and
  # maps INT_MIN to the lowest key, whereas SFPCAST maps it to -0.
  return x ^ ((x >> 31) & 0x7fffffff)

def _signed_order(u,_):
  if not isinstance(u,LBinary) or u.op not in ("min","max","lt") or u.a.dtype is not dtypes.i32: return u
  a,b = u.a,u.b
  if any(isinstance(x,LConst) and x.val >= 0 or isinstance(x,LSf) and x.op == "lane" for x in (a,b)): return u
  if u.op == "lt":
    # Opposite signs use the sign of a. Equal signs cannot overflow a-b.
    diff = a-b
    return (diff ^ ((a ^ b) & (a ^ diff))) < 0
  lhs,rhs = (order_key(x).bitcast(dtypes.f32) for x in (a,b))
  return order_key(LBinary(u.op,lhs,rhs,dtypes.f32).bitcast(dtypes.i32))

def prepare_lane(expr, args, pinned):
  """Reserve the same scalar argument registers during trial allocation and final emission."""
  expr = map_lane(expr,_signed_order)
  used = lregs_of(expr)
  avoid = frozenset(pinned-used)
  scalars = {i:a for i,a in enumerate(args) if isinstance(a,Sym)}
  free = sorted(set(range(SFPU_LREGS))-avoid-used,reverse=True)
  if len(scalars) > len(free): raise SFPUError(f"{len(scalars)} scalar arguments in {len(free)} open LRegs")
  regs = dict(zip(scalars,free))
  types = {u.slot:u.dtype for u in iter_lane(expr) if isinstance(u,LParam)}
  expr = subst_lane(expr,{i:lreg(r,types.get(i,dtypes.i32)) for i,r in regs.items()})
  fmts = [tt.SfpuFormat.INT32 if i in regs else FMT[a.dtype] for i,a in enumerate(args)]
  return expr,fmts,regs,avoid

def _trial(s, pinned, trials):
  expr,args = bind_lane(s.expr)
  ilv = all(not isinstance(v,View) or v.faces == s.dst.faces for v in args)
  # The bound DAG only refers to argument slots. Addresses and scalar values
  # cannot affect allocation. The set of pinned registers is fixed per thread.
  key = (s.thread,s.dst.dtype,ilv,tuple(a.dtype if isinstance(a,View) else None for a in args),lane_key(expr))
  if key in trials: return trials[key]
  expr,fmts,regs,avoid = prepare_lane(expr,args,pinned)
  addrs = [-1 if i in regs else 16*i for i in range(len(args))]
  sf = compile_sfpu(expr,addrs,fmts,[0],FMT[s.dst.dtype],avoid=avoid,prefer_interleave=ilv)
  paired = ilv and interleave2(sf,avoid=avoid|lregs_of(s.expr)) is not None
  # Count the extra cycles of dependent MADs when a larger body loses 2-way issue.
  cycles = len(sf.body)
  if not paired:
    cycles += sum(bool(a.lreg_late_writes & sum(1<<r for r in _word_lregs(b))) for a,b in zip(sf.body,sf.body[1:]))
  trials[key] = cycles,paired
  return trials[key]

def _same_view(x,y):
  return (x.buf is y.buf and x.shape == y.shape and x.offset == y.offset and
          x.strides == y.strides and x.dtype is y.dtype)

def fuse_sfpu(nodes, splits):
  """Only move a single-use definition within the same dynamic scope.

  Its original operands must still be available, including indirect L1 scalar
  loads. A slice of a virtual value has a different address map and stays put.
  """
  users, pinned, trials = defaultdict(list), defaultdict(set), {}
  for s in iter_stmts(nodes):
    for b in s.reads: users[b].append(s)
    if isinstance(s,Sfpu): pinned[s.thread].update(lregs_of(s.expr))

  def block(body):
    pos = {s:i for i,s in enumerate(body)}
    out = list(body)
    writes = [set(b for op in node_stmts(s) for b in op.writes) for s in body]
    for i,s in enumerate(out):
      if isinstance(s,Scope):
        out[i] = s.with_body(block(s.body))
        continue
      if not isinstance(s,Sfpu) or not s.virtual or s.reduce or s.args: continue
      b = s.dst.buf
      if not users[b]:
        out[i] = None
        continue
      if len(users[b]) != 1 or (j:=pos.get(users[b][0])) is None or j <= i: continue
      user = out[j]
      if not isinstance(user,Sfpu) or user.reduce or user.args: continue
      if b.dtype in (dtypes.bf16,dtypes.f16): continue  # A narrow store is an observable rounding.
      if any(v.buf is b and not _same_view(s.dst,v) for v in user.read_views): continue
      if any(w.intersection(s.reads) for w in writes[i+1:j]): continue
      if any(v.buf is user.dst.buf and not _same_view(v,user.dst) for v in s.read_views): continue
      def replace_ref(u,_):
        return s.expr if isinstance(u,LRef) and isinstance(u.ref,View) and u.ref.buf is b else u
      candidate = replace(user,expr=map_lane(user.expr,replace_ref))
      try:
        cost,pair = _trial(candidate,pinned[user.thread],trials)
        if not pair and cost > 8:
          c1,p1 = _trial(s,pinned[s.thread],trials)
          c2,p2 = _trial(user,pinned[user.thread],trials)
          if (p1 or p2) and c1+c2 < cost:
            splits.append(f"{s.origin} {b.tag} split across Dst temp to retain interleave2 ({c1+c2} vs {cost} cycles)")
            continue
      except SFPUError as err:
        splits.append(f"{s.origin} {b.tag} split across Dst temp ({str(err).split('. Nothing')[0]})")
        continue
      out[i],out[j] = None,candidate
    return tuple(s for s in out if s is not None)
  return block(nodes)
