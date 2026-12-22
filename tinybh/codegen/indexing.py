import functools
from tinybh.uop.ops import Ops, UOp, graph_rewrite, sint, AxisType
from tinybh.uop.symbolic import symbolic, pm_simplify_valid, pm_drop_and_clauses
from tinybh.helpers import argsort

def _reshape_groups(in_shape:tuple[sint, ...], out_shape:tuple[sint, ...]) -> list[tuple[tuple[int, ...], tuple[int, ...]]]|None:
  """Split a reshape into runs of input and output dims with equal products. Identical dims (symbolic ones too) pair directly and
  size-1 dims are their own runs, so a symbolic dim is never linearized when the reshape only moves it. None if the shapes don't pair up."""
  def same(a:sint, b:sint) -> bool: return a is b if isinstance(a, UOp) or isinstance(b, UOp) else a == b
  groups:list[tuple[tuple[int, ...], tuple[int, ...]]] = []
  i = j = 0
  while i < len(in_shape) or j < len(out_shape):
    if i < len(in_shape) and same(in_shape[i], 1): groups.append(((i,), ())); i += 1; continue
    if j < len(out_shape) and same(out_shape[j], 1): groups.append(((), (j,))); j += 1; continue
    if i == len(in_shape) or j == len(out_shape): return None
    if same(in_shape[i], out_shape[j]): groups.append(((i,), (j,))); i += 1; j += 1; continue
    gi, gj, pi, pj = [i], [j], in_shape[i], out_shape[j]
    i, j = i+1, j+1
    while not same(pi, pj):
      if not (isinstance(pi, int) and isinstance(pj, int)): return None
      if pi < pj:
        if i == len(in_shape): return None
        gi.append(i); pi *= in_shape[i]; i += 1
      else:
        if j == len(out_shape): return None
        gj.append(j); pj *= out_shape[j]; j += 1
    groups.append((tuple(gi), tuple(gj)))
  return groups

@functools.cache
def _apply_reshape(in_shape:tuple[sint, ...], out_shape:tuple[sint, ...], urngs:UOp) -> UOp:
  if not all(isinstance(s, int) for s in in_shape+out_shape) and (groups:=_reshape_groups(in_shape, out_shape)) is not None:
    out:list[UOp] = [UOp.const(0)]*len(in_shape)
    for gi, gj in groups:
      if not gi: continue
      if len(gi) == len(gj) == 1: out[gi[0]] = urngs.src[gj[0]]; continue
      sub = _apply_reshape(tuple(in_shape[k] for k in gi), tuple(out_shape[k] for k in gj), UOp.sink(*(urngs.src[k] for k in gj)))
      for k, v in zip(gi, sub.src): out[k] = v
    return graph_rewrite(UOp.sink(*out), symbolic+pm_simplify_valid+pm_drop_and_clauses, name="reshape")
  acc:sint = 1
  axes_in:list[UOp] = []
  for sz,r in reversed(tuple(zip(out_shape, urngs.src))):
    axes_in.append(acc*r)
    acc *= sz
  combined_axes = UOp.const(0).usum(axes_in)
  axes_out:list[UOp] = []
  for sz in reversed(in_shape):
    axes_out.append(combined_axes % sz)
    combined_axes //= sz
  # this simplify is doing a lot of heavy lifting. this is the replacement for the reshape view merging code
  return graph_rewrite(UOp.sink(*reversed(axes_out)), symbolic+pm_simplify_valid+pm_drop_and_clauses, name="reshape")

# this is the definition of the movement ops
@functools.cache
def apply_movement_op(op:Ops, in_shape:tuple[sint, ...], arg:tuple, rngs:tuple[UOp, ...]) -> tuple[UOp, ...]:
  match op:
    case Ops.PERMUTE: return tuple(rngs[p] for p in argsort(arg))
    case Ops.EXPAND: return rngs[len(arg):]
    case Ops.PAD:
      # NOTE: the .where(r-s, i) is not inside the graph_rewrite so that `convert_index_to_where` wraps the pad with only the newly added valid
      return tuple(r if (sz == sh and off == 0) else (r-off).valid(graph_rewrite((r >= off) & (r < (sh+off)),
        symbolic+pm_simplify_valid, name="pad")) for r,sh,(off,sz) in zip(rngs, in_shape, arg))
    case Ops.RESHAPE:
      sink = UOp.sink(*rngs).simplify() # NOTE: this applies any commutative flips to the rngs early
      subs = {r:r.replace(arg=(AxisType.PLACEHOLDER, i)) for i,r in enumerate(sink.ranges)}
      return _apply_reshape(in_shape, arg, sink.substitute(subs)).substitute({v:k for k,v in subs.items()}).src
    case Ops.SHRINK: return tuple(a if off == 0 else a+off for a,(off,_) in zip(rngs, arg))
    case _: raise RuntimeError(f"{op} is not a MovementOp")
