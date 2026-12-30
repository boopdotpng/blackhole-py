"""Normalize a symbolic tinygrad DAG to Lean's coordinate language."""
from math import prod
from tinygrad import Ops, Tensor, UOp
from tinygrad.dtype import dtypes
from tinygrad.uop.ops import PatternMatcher, UPat, graph_rewrite, pm_resolve_params
from tinybh.verify.stage import _literal, _list


# Resolve only pure @function output stores to fresh allocations. Never discard an arbitrary AFTER.
def _inline(buf, call):
  if buf.base.op is not Ops.ALLOC or call.body.op is not Ops.SINK: return None
  outputs = {}
  for store in call.body.src:
    if store.op is not Ops.STORE: return None
    dst, value = store.src
    while dst.op is Ops.RESHAPE: dst = dst.src[0]
    if dst.op is not Ops.PARAM or dst.arg.slot < 0: return None
    target = call.src[1 + dst.arg.slot]
    if target.base.op is not Ops.ALLOC or target in outputs or value.shape != target.shape: return None
    outputs[target] = value
  if buf not in outputs: return None
  return graph_rewrite(outputs[buf], pm_resolve_params, call.src[1:], walk=True, name="bind reference arguments")


_pm_spec = PatternMatcher([
  (UPat(Ops.AFTER, src=(UPat.var("buf"), UPat(Ops.CALL, name="call"))), _inline),
  (UPat((Ops.DETACH, Ops.CONTIGUOUS_BACKWARD), name="x"), lambda x: x.src[0]),
])


def _tensor(root: UOp, inputs) -> str:
  lines, names = [], {}

  def go(n):
    if n in names: return names[n]
    op, src, shape = n.op, n.src, _list(n.shape)
    if op is Ops.PARAM and n.arg.slot >= 0:
      slot = n.arg.slot
      if slot >= len(inputs) or prod(n.shape) != prod(inputs[slot].shape): raise ValueError(f"unbound or mismatched reference input {slot}")
      term = f".param {slot} {shape}"
    elif op is Ops.CONST: term = f".constR {_literal(n.arg)} {shape}"
    elif op is Ops.CAST and dtypes.is_float(n.dtype) and dtypes.is_float(src[0].dtype): return go(src[0])
    elif op is Ops.ADD and len(n.shape) == 1 and dtypes.is_int(n.dtype) and n is Tensor.arange(n.shape[0], dtype=n.dtype).uop:
      term = ".arange"
    elif op is Ops.RESHAPE and src[0].shape == n.shape: return go(src[0])
    elif op is Ops.RESHAPE: term = f".reshape {go(src[0])} {_list(src[0].shape)} {shape}"
    elif op is Ops.EXPAND: term = f".expand {go(src[0])} {_list(src[0].shape)}"
    elif op is Ops.PERMUTE: term = f".permute {go(src[0])} {_list(n.marg.index(i) for i in range(len(n.marg)))}"
    elif op is Ops.PAD:
      term = f".pad {go(src[0])} {_list(a for a, _ in n.marg)} {_list(b for _, b in n.marg)} {_list(src[0].shape)} zero"
    elif op is Ops.SHRINK: term = f".shrink {go(src[0])} {_list(int(a) for a, _ in n.marg)}"
    elif op.name == "FLIP": term = f".flip {go(src[0])} {_list(str(bool(b)).lower() for b in n.marg)} {shape}"
    elif op is Ops.STACK:
      parts = [f"(.reshape {go(s)} {_list(s.shape)} {_list((1, *s.shape))})" for s in src]
      term = parts[0]
      for i, x in enumerate(parts[1:], 1): term = f"(.cat {term} {x} 0 {i})"
    elif op is Ops.WHERE:
      cond, t, f = src
      if cond.op not in (Ops.CMPLT, Ops.CMPEQ, Ops.CMPNE): raise NotImplementedError(f"condition {cond.op}")
      a, b = cond.src
      if cond.op is Ops.CMPNE: t, f = f, t
      if cond.op is Ops.CMPLT and ((a is f and b is t) or (a is t and b is f)):
        term = f".binary .{'max' if a is f else 'min'} {go(a)} {go(b)} {_list(a.shape)} {_list(b.shape)}"
      else:
        args = (a, b, t, f)
        term = f".whereVal{'Lt' if cond.op is Ops.CMPLT else 'Eq'} " + " ".join([*map(go, args), *(_list(x.shape) for x in args)])
    elif op is Ops.POW and src[1].op is Ops.CONST and src[1].arg in range(1, 9):
      term = base = go(src[0])
      for _ in range(int(src[1].arg) - 1): term = f"(.binary .mul {term} {base} {shape} {shape})"
    elif op in (Ops.EXP2, Ops.NEG, Ops.LOG2, Ops.SQRT, Ops.RECIP): term = f".unary .{op.name.lower()} {go(src[0])}"
    elif op in (Ops.ADD, Ops.SUB, Ops.MUL, Ops.FDIV, Ops.MAX):
      term = f".binary .{'div' if op is Ops.FDIV else op.name.lower()} {go(src[0])} {go(src[1])} {_list(src[0].shape)} {_list(src[1].shape)}"
    elif op is Ops.REDUCE and n.arg[0] in (Ops.ADD, Ops.MAX):
      term = go(src[0])
      for size in src[0].shape[:n.arg[1]]: term = f"(.reduce .{n.arg[0].name.lower()} {term} 0 {size} false)"
    else: raise NotImplementedError(f"unsupported reference op {op.name}")
    name = names[n] = f"t{len(lines)}"
    lines.append(f"  let {name} : RawTensor R := {term}")
    return name
  result = go(graph_rewrite(root, _pm_spec, name="prepare Lean spec"))
  return "\n".join([*lines, "  " + result])
