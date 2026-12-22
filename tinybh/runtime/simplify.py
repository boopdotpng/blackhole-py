import itertools
from typing import Callable
from tinybh.ir.ops import UOp, PatternMatcher, UPat, Ops, GroupOp, graph_rewrite, _substitute, range_start, identity_element
from tinybh.ir.symbolic import symbolic
from tinybh.helpers import partition, dedup
from tinybh.dtype import dtypes

def flatten_range(r:UOp) -> UOp|None:
  off = range_start[r.op]
  rngs = r.src[off:]
  return r.replace(src=r.src[:off]+tuple(dedup(x for s in rngs for x in ((s,) if s.op is Ops.RANGE else s.ranges))))

pm_flatten_range = PatternMatcher([
  # real ranges only
  (UPat((Ops.REDUCE, Ops.END), name="r"), flatten_range),
])

# TODO: something in GroupOp
pure_ops = GroupOp.Elementwise|GroupOp.Irreducible|{Ops.INDEX, Ops.LOAD, Ops.STACK}

def mergeable_pairs(x:UOp) -> list[tuple[UOp, UOp]]:
  # an END or a REDUCE with effects runs its ranges as loops nested by axis id, so only neighbors merge
  if x.op is Ops.REDUCE and all(y.op in pure_ops|{Ops.REDUCE} for y in x.backward_slice): return list(itertools.permutations(x.ended_ranges, 2))
  return list(itertools.pairwise(sorted(x.ended_ranges, key=lambda r: r.arg))) if x.op in {Ops.END, Ops.REDUCE} else []

def merge_ranges(u:UOp) -> UOp|None:
  enders = {x:mergeable_pairs(x) for x in u.backward_slice if x.op in range_start}
  impure = [x for x in u.backward_slice if x.op not in pure_ops]
  for r0, r1 in dedup(p for pairs in enders.values() for p in pairs):
    if r0.axis_type is not r1.axis_type or r0 in r1.ranges or r1 in r0.ranges: continue
    # every op that ends r0 or r1 must merge them, and an op that isn't pure must run as often as before
    if any((r0, r1) not in pairs for x, pairs in enders.items() if {r0, r1} & set(x.ended_ranges)): continue
    if any((r0 in x.ranges) != (r1 in x.ranges) for x in impure): continue
    s1 = r1.src[0]
    n = r0.replace(src=((r0.src[0]*s1).simplify(),))
    sub = {r0:n//s1, r1:n%s1}
    ret = graph_rewrite(u, _substitute+symbolic+pm_flatten_range, ctx=sub, name=f"check_merge_{r0.axis_id}_{r1.axis_id}")
    if not any(v in ret.backward_slice for v in sub.values()): return ret
  return None

def mark_gated(ctx, u:UOp):
  # a STORE is the only effect with an index of its own
  if u.op is Ops.STORE and (idx:=u.src[0]).op is Ops.INDEX and len(idx.src) > 1 and idx.src[1].op is Ops.WHERE:
    cond = idx.src[1].get_valid()
    # get all ranges r with guards "r < c" for some const c
    guards = {r:c for v in cond.split_uop(Ops.AND) if v.op is Ops.CMPLT and (r:=v.src[0]).op is Ops.RANGE and (c:=v.src[1]).op is Ops.CONST}
  else: guards = {}
  # ensure that we choose max(c_i) for all i where r < c_i
  ctx |= {r:c.minimum(r.src[0]) for r,c in guards.items() if (r not in ctx or ctx[r].vmax < c.val)}
  # but an effect runs every iteration of a range its index doesn't gate
  ctx |= {r:r.src[0] for r in u.ranges if r not in guards}

def do_substitute(ctx:dict, x: UOp, sub_fxn:Callable[[UOp, UOp], UOp]) -> UOp|None:
  # Only the kernel root: rewriting a nested SINK would leave its enclosing END's binders unchanged.
  if x.arg is None: return None
  ret = x.substitute({k:sub_fxn(k,v) for k,v in ctx.items() if v is not None and k in x.backward_slice})
  return None if ret is x else ret.simplify()

pm_simplify_ranges = PatternMatcher([
  (UPat(Ops.SINK, name="u"), merge_ranges),
  # only an effect makes an iteration observable, a read is gated by what consumes it
  (UPat(GroupOp.Effect, name="u"), mark_gated),
  # reduce and stage ranges can't be shrunk
  (UPat((Ops.REDUCE, Ops.STAGE), name="x"), lambda ctx, x: ctx.update({r:r.src[0] for e in x.ended_ranges for r in e.ranges})),
  (UPat(Ops.SINK, name="x"), lambda ctx, x: do_substitute(ctx, x, lambda r,c: r.replace(src=(c,)))),
])



# **** reduce simplification ****

def no_range(u:UOp) -> bool: return not u.op_in_backward_slice_with_self(Ops.RANGE)

def reduce_unparented(red:UOp) -> UOp|None:
  assert all(x.op is Ops.RANGE for x in red.src[1:]), "some reduce srcs aren't ranges"
  reduce_parented, reduce_unparented = partition(red.src[1:], lambda x: x in red.src[0].ranges)
  if len(reduce_unparented) == 0: return None
  ret = red.replace(src=(red.src[0],)+tuple(reduce_parented)) if len(reduce_parented) else red.src[0]
  # the op applied n times, MAX and bool ADD/MUL (OR/AND) are idempotent. an empty range is the identity
  n, op = UOp.uprod(*[r.src[0] for r in reduce_unparented]), red.arg[0]
  if op is not Ops.MAX and red.dtype is not dtypes.bool: ret = ret*n if op is Ops.ADD else ret**n
  return (n > 0).where(ret, ret.const_like(identity_element(op, red.dtype)))

pm_reduce_unparented = PatternMatcher([
  # remove any ranges from a REDUCE that aren't referenced in the reduce source
  (UPat(Ops.REDUCE, name="red"), reduce_unparented),
])

pm_reduce_collapse = pm_reduce_unparented + PatternMatcher([
  # lift x+y out of reduce on lt
  (UPat(Ops.ADD, dtypes.sints+(dtypes.weakint,), [UPat.var("x"), UPat.var("y")]) < UPat.var("c"),
   lambda x,y,c: (x < (c-y)) if no_range(y) and no_range(c) else None),
  # lift x*y out of reduce
  (UPat(Ops.MUL, dtypes.sints+(dtypes.weakint,), [UPat.var("x"), UPat.var("y")]) < UPat.var("c"),
   lambda x,y,c: (x < ((c+y-1) // y)) if no_range(y) and no_range(c) and y.vmin > 0 else None),
  # sum over r in [0,N) of [lower<=r<upper]*val -> max(min(upper,N) - max(lower,0), 0) * val
  (UPat.any(
    (UPat(Ops.RANGE, name="r") < UPat.var("upper")).where(UPat.var("val"), 0),
    (UPat(Ops.RANGE, name="r") < UPat.var("lower")).where(0, UPat.var("val")),
    ((UPat.var("r")<UPat.var("lower")).logical_not()&(UPat(Ops.RANGE, name="r")<UPat.var("upper"))).where(UPat.var("val"), 0),
  ).reduce(UPat.var("r"), arg=Ops.ADD), lambda r,val,lower=None,upper=None:
    ((upper.minimum(r.src[0]) if upper is not None else r.src[0]) -
     (lower.maximum(0) if lower is not None else r.const_like(0))).maximum(0) * val if no_range(val) else None),
  ((UPat.var("x")+UPat.var("y")).reduce(arg=Ops.ADD, allow_any_len=True, name="r"),
   lambda x,y,r: x.reduce(*r.src[1:], arg=Ops.ADD) + y.reduce(*r.src[1:],arg=Ops.ADD)),
  # AND on WHERE
  ((UPat(Ops.PARAM, name="x") & UPat.var("y")).where(UPat.var("c"), 0).reduce(arg=Ops.ADD, allow_any_len=True, name="r"),
    lambda x,y,c,r: y.where(c, 0).reduce(*r.src[1:], arg=Ops.ADD)*x),
  # MUL casted bool
  ((UPat.var("x") * UPat.var("gate", dtype=dtypes.bool).cast()), lambda x,gate: gate.where(x, 0)),
])+symbolic


def reduce_collapse(red:UOp, u:UOp, pm:PatternMatcher=pm_reduce_collapse) -> UOp|None:
  for r in red.src[1:]:
    included = u.toposort(gate=lambda x: r in x.ranges)
    if any(x.op in GroupOp.Effect|{Ops.REDUCE} for x in included): return None
    replaces: dict[UOp, UOp] = {}
    for u in included:
      for s in u.src:
        if s in included or s in replaces or s.op in GroupOp.Defines|{Ops.CONST}: continue
        replaces[s] = UOp.variable(f'in{len(replaces)}', s.vmin, s.vmax, s.dtype)
    collapse_fxn = u.substitute(replaces).reduce(r, arg=Ops.ADD)
    sink = graph_rewrite(collapse_fxn, pm_flatten_range+pm, name="reduce_collapse")
    if not no_range(sink): return None
    u = sink.substitute({v:k for k,v in replaces.items()})
  return u


# remove REDUCE without loads (generic arange opt / indexing).
pm_reduce_simplify = pm_reduce_unparented + PatternMatcher([
  (UPat(Ops.REDUCE, src=(UPat.var("u"),), allow_any_len=True, arg=(Ops.ADD, 0), name="red"), reduce_collapse),
])
# remove REDUCE on load, comes from indexing a tensor with another tensor
