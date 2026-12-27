from __future__ import annotations
import itertools
from dataclasses import dataclass
from typing import Sequence
from tinygrad import Ops, PatternMatcher, Tensor, UOp, UPat, dtypes as tg_dtypes, function as function, graph_rewrite, nn as nn
from tinygrad.dtype import DType as TgDType
from tinygrad.indexing import apply_movement_op
from tinygrad.simplify import pm_flatten_range, pm_load_collapse, pm_reduce_simplify, pm_simplify_ranges
from tinygrad.uop.movement import mop_cleanup
from tinygrad.uop.ops import AxisType, GroupOp, SENTINEL, StageOpts
from tinygrad.uop.symbolic import symbolic

def _spec_dtype(dt) -> tg_dtypes.DType:
  if dt is None: return tg_dtypes.float32
  if dt == tg_dtypes.bool or getattr(dt, "name", None) == "bool": return tg_dtypes.bool
  if isinstance(dt, TgDType):
    return tg_dtypes.int32 if tg_dtypes.is_int(dt) else tg_dtypes.float32
  if getattr(dt, "name", "") in ("i8", "u8", "i16", "u16", "i32", "u32", "i64", "u64"):
    return tg_dtypes.int32
  return tg_dtypes.float32

def param(slot:int, shape:tuple[int, ...], dtype=None) -> Tensor:
  """Create a pure symbolic input Tensor backed by UOp.param (zero allocation, zero execution)."""
  return Tensor(UOp.param(slot, _spec_dtype(dtype), shape, device="NULL"))

def from_spec(buf, slot:int) -> Tensor:
  """Create a symbolic tinygrad.Tensor from a tinybh Buffer using its logical shape."""
  return param(slot, buf.shape, buf.dtype)

def _extract_params(params) -> list[tuple[str, Tensor]]:
  if params is None: return []
  if isinstance(params, dict): return [(str(k), v) for k, v in params.items() if isinstance(v, Tensor)]
  if isinstance(params, (list, tuple)): return [(f"p{i}", v) for i, v in enumerate(params) if isinstance(v, Tensor)]
  return list(nn.state.get_state_dict(params).items())

def bind_params(obj, *, start:int=0) -> dict[str, Tensor]:
  """Bind a model's parameter Tensors in-place to deterministic symbolic UOp.param slots (deduplicating tied weights)."""
  sd = nn.state.get_state_dict(obj)
  bound: dict[UOp, UOp] = {}
  slot = start
  for t in sd.values():
    if (p := bound.get(t.uop)) is None:
      p = bound[t.uop] = UOp.param(slot, _spec_dtype(t.dtype), t.shape, device="NULL")
      slot += 1
    t.uop = p
  return sd

# ---- Custom pre-split f(idx) -> val lowering passes (no kernel splitting, no Device/ALLOC/STORE) ----

def _new_ranges(shape:tuple, rid=itertools.count(1)) -> tuple[UOp, ...]:
  return tuple(UOp.range(sz, -next(rid), AxisType.WEAK) for sz in shape)

def _broadcast_ranges(x:UOp, s:UOp, rngs:tuple[UOp, ...]) -> tuple[UOp, ...]:
  if x.op not in GroupOp.Broadcastable: return rngs
  return tuple(UOp.const(0) if sz == 1 else r for sz, r in zip(s.shape, rngs[len(x.shape) - len(s.shape):]))

def _stack_select(rcmp:UOp, srcs:list[UOp]) -> UOp:
  if len(srcs) == 1: return srcs[0]
  half = 1 << ((len(srcs) - 1).bit_length() - 1)
  return (rcmp % (2 * half) < half).where(_stack_select(rcmp, srcs[:half]), _stack_select(rcmp, srcs[half:]))

def _gate_index(idxs:tuple[UOp, ...], ret:UOp) -> UOp:
  gates = [g for r in idxs if (g := r.get_valid()) is not UOp.const(True)]
  return UOp.uprod(*gates).where(ret, ret.dtype.const(0)) if gates else ret

def _convert_index_to_where(ind:UOp, x:UOp) -> UOp:
  if x.op is not Ops.PAD: return _gate_index(tuple(s.simplify() for s in ind.src[1:]), ind)
  return _gate_index(axes := apply_movement_op(x.op, x.src[0].shape, x.marg, ind.src[1:]), x.src[0].index(*axes))

pm_strip_meta = PatternMatcher([
  (UPat((Ops.DETACH, Ops.CONTIGUOUS_BACKWARD), src=(UPat.var("x"),)), lambda x: x),
  # Inline pure constant/temp buffer initializations like Tensor.ones(): AFTER(alloc, STORE(alloc, val)) -> val
  (UPat.var("dst").after(UPat.var("dst").store(UPat.var("val"))), lambda dst, val: val if dst.base.op is Ops.ALLOC else None),
])

pm_add_ranges = PatternMatcher([
  (UPat.var("x").reduce(name="r", allow_any_len=True),
   lambda r, x: x.reduce(*_new_ranges(x.shape[:r.arg[1]]), *r.src[1:], arg=r.arg)),
  (UPat.var("x").stage(name="st", allow_any_len=True),
   lambda st, x: x.index(*(r := _new_ranges(x.shape))).stage(*st.src[1:], *r, arg=st.arg).view_as(st.shape)),
])

pm_push_ranges = PatternMatcher([
  (UPat(Ops.STACK, name="x").index(name="ind", allow_any_len=True),
   lambda ind, x: _stack_select(ind.src[1], [s.index(*ind.src[2:]) for s in x.src])),
  (UPat(Ops.PAD, name="x").index(name="ind", allow_any_len=True), _convert_index_to_where),
  (UPat.var("x").index(name="j", allow_any_len=True).index(name="i", allow_any_len=True),
   lambda i, j, x: x.index(*j.src[1:], *i.src[1:])),
  (UPat(GroupOp.Elementwise, name="x").index(name="ind", allow_any_len=True),
   lambda ind, x: x.replace(src=tuple(s if s.op is Ops.CONST else s.index(*_broadcast_ranges(x, s, ind.src[1:])) for s in x.src))),
  (UPat.var("x").reduce(name="r", allow_any_len=True).index(name="ind", allow_any_len=True),
   lambda ind, r, x: x.index(*(rr := r.src[1:])[:r.arg[1]], *ind.src[1:]).reduce(*rr, arg=(r.arg[0], 0))),
  # 0-D scalar REDUCE (e.g., loss.sum() with no outer output axes)
  (UPat.var("x").reduce(name="r", allow_any_len=True),
   lambda r, x: x.index(*r.src[1:]).reduce(*r.src[1:], arg=(r.arg[0], 0)) if r.arg[1] > 0 and r.shape == () else None),
  (UPat(GroupOp.Movement, name="m", src=(UPat.var("x"),), allow_any_len=True).index(name="ind", allow_any_len=True),
   lambda ind, m, x: x.index(*apply_movement_op(m.op, x.shape, m.marg, ind.src[1:]))),
])

def _remove_invariant_axes(ind:UOp, st:UOp, x:UOp) -> UOp|None:
  varying = [r if r in x.ranges else UOp.const(0) for r in st.src[1:]]
  if varying == list(st.src[1:]): return None
  return x.stage(*varying, arg=st.arg).index(*[sr if sr.op is Ops.CONST else ir for ir, sr in zip(ind.src[1:], varying)])

pm_clean_indexed = PatternMatcher([
  (UPat.var("x").stage(name="st", allow_any_len=True).index(name="ind", allow_any_len=True), _remove_invariant_axes),
  (UPat(Ops.RESHAPE, src=(UPat(GroupOp.Defines, name="x"), UPat(Ops.STACK, src=()))), lambda x: x),
  # A named RV32 variable is already a scalar, even when broadcast across a tensor.
  (UPat(Ops.PARAM, name="x").index(), lambda x: x if x.arg.slot < 0 and x.arg.vmin_vmax is not None else None),
  (UPat.var("x").index(), lambda x: x.index(UOp.const(0)) if x.op in GroupOp.Defines else x),
])

def _shrink_gated_reduce(red:UOp, cond:UOp, body:UOp, zero:UOp) -> UOp|None:
  if red.arg[0] is not Ops.ADD or zero.arg != 0: return None
  clauses = cond.split_uop(Ops.AND)
  for i, r in enumerate(red.src[1:]):
    if r.op is not Ops.RANGE: continue
    bounds = [c.src[1] for c in clauses if c.op is Ops.CMPLT and c.src[0] is r and c.src[1].op is Ops.CONST]
    if not bounds: continue
    new_bound = min(b.val for b in bounds)
    if new_bound >= r.src[0].val: continue
    r_new = r.replace(src=(r.const_like(new_bound),))
    rem = [c for c in clauses if not (c.op is Ops.CMPLT and c.src[0] is r and c.src[1].op is Ops.CONST and c.src[1].val >= new_bound)]
    new_body = body.substitute({r: r_new})
    if rem: new_body = UOp.const(True).uand(*[c.substitute({r: r_new}) for c in rem]).where(new_body, zero)
    return graph_rewrite(new_body.reduce(*(red.src[1:1 + i] + (r_new,) + red.src[2 + i:]), arg=red.arg), symbolic)
  return None

pm_shrink_gated_reduce = PatternMatcher([
  (UPat(Ops.WHERE, src=(UPat.var("cond"), UPat.var("body"), UPat.cvar("zero"))).reduce(allow_any_len=True, name="red"),
   _shrink_gated_reduce),
])

def _outer_toposort(root:UOp) -> list[UOp]:
  # Toposort without entering Ops.CALL bodies (CALL arguments are still visited).
  order: list[UOp] = []
  seen: set[UOp] = set()
  stack: list[tuple[UOp, bool]] = [(root, False)]
  while stack:
    n, done = stack.pop()
    if done:
      order.append(n)
      continue
    if n in seen: continue
    seen.add(n)
    stack.append((n, True))
    children = n.src[1:] if n.op is Ops.CALL else n.src
    for s in reversed(children):
      if s not in seen: stack.append((s, False))
  return order

def _mark_shared_stages(sink:UOp) -> dict[UOp, UOp]:
  # Insert pure value STAGE nodes at multi-use intermediates (prevents exponential blowup without splitting kernels).
  uses: dict[UOp, UOp] = {sink: sink}
  stages: dict[UOp, UOp] = {}
  for x in reversed(_outer_toposort(sink)):
    if x.op is Ops.CALL:
      # Indexing stops at CALL. Give computed arguments their own coordinate domain
      # before simplifying reductions, even when the argument has only one use.
      for arg in x.src_without_body:
        if uses.setdefault(arg, x) is not x: uses[arg] = SENTINEL
        if arg.base.op not in GroupOp.Defines | {Ops.AFTER, Ops.CONST} and arg.ndim:
          stages[arg] = arg.stage(arg=StageOpts(device="NULL", removable=True))
      continue
    if (use := uses[x]) is SENTINEL and x.op in GroupOp.Elementwise | {Ops.REDUCE, Ops.SHRINK} and not x.is_virtual:
      stages.setdefault(x, x.stage(arg=StageOpts(device="NULL", removable=True)))
    if x in stages or x.op in GroupOp.Defines or (x.op in GroupOp.Movement | {Ops.REDUCE} and use is not SENTINEL): use = x
    for s in x.src:
      src_use = SENTINEL if x.op in GroupOp.Broadcastable | {Ops.EXPAND} and x.max_numel() >= 2 * s.max_numel() else use
      if uses.setdefault(s, src_use) is not src_use: uses[s] = SENTINEL
  return {k: v for k, v in stages.items() if k.ndim > 0}

pm_insert_stages = PatternMatcher([
  (UPat(GroupOp.All - {Ops.STAGE}, name="x"), lambda ctx, x: x.replace(src=tuple(ctx.get(s, s) for s in x.src))),
])

def canonicalize_ranges(u:UOp) -> UOp:
  """Only internal axes are alpha-renamable. LOOP ids identify ordered output coordinates."""
  rngs = [x for x in _outer_toposort(u) if x.op is Ops.RANGE and x.axis_type is AxisType.WEAK]
  return u.substitute({r: r.replace(arg=(AxisType.WEAK, i)) for i, r in enumerate(rngs)}, walk=True)

_call_key_cache: dict[bytes, bytes] = {}

def _unwrap_call_body(body:UOp) -> tuple[UOp, ...]:
  items = body.src if body.op is Ops.SINK else (body,)
  return tuple(graph_rewrite(x.src[1] if x.op is Ops.STORE else x, pm_strip_meta) for x in items)

def _call_body_key(call:UOp) -> bytes:
  bk = call.body.key
  if (hit := _call_key_cache.get(bk)) is None:
    hit = _call_key_cache[bk] = UOp.sink(*_unwrap_call_body(call.body)).key
  return hit

def _lower_expr_sink(sink:UOp, *, stage_shared:bool) -> UOp:
  cleaned = graph_rewrite(sink, pm_strip_meta + mop_cleanup)
  if stage_shared:
    stages = _mark_shared_stages(cleaned)
    if stages: cleaned = graph_rewrite(cleaned, pm_insert_stages, ctx=stages, bottom_up=True)
  def index_root(u:UOp) -> UOp:
    rngs = tuple(UOp.range(sz, i, AxisType.LOOP) for i, sz in enumerate(u.shape))
    return u.index(*rngs) if rngs else u
  exprs = UOp.sink(*[index_root(u) for u in cleaned.src])
  exprs = graph_rewrite(exprs, pm_add_ranges + PatternMatcher([(UPat.var("x").index(name="ind", allow_any_len=True), _convert_index_to_where)]), walk=True)
  exprs = graph_rewrite(exprs, pm_push_ranges, bottom_up=True)
  exprs = graph_rewrite(exprs, pm_clean_indexed + symbolic + pm_reduce_simplify + pm_flatten_range + pm_load_collapse)
  if not stage_shared:
    exprs = graph_rewrite(exprs, pm_simplify_ranges + symbolic, init_ctx=dict)
  exprs = graph_rewrite(exprs, pm_shrink_gated_reduce + symbolic)
  return exprs

def _match_uop(
  w:UOp,
  g:UOp,
  w_calls:dict[bytes, SpecGraph],
  g_calls:dict[bytes, SpecGraph],
  alloc_map:dict[UOp, UOp],
  rev_alloc_map:dict[UOp, UOp],
  rng_map:dict[UOp, UOp],
  rng_key:tuple[tuple[UOp, UOp], ...],
  call_cache:set[tuple[bytes, bytes]],
  memo:set[tuple[UOp, UOp, tuple[tuple[UOp, UOp], ...]]],
) -> bool:
  mkey = (w, g, rng_key)
  if mkey in memo: return True
  if w.op is not g.op or w.dtype != g.dtype or len(w.src) != len(g.src): return False
  op = w.op
  if op is Ops.ALLOC:
    if w.shape != g.shape or w.arg.bind_on_realize != g.arg.bind_on_realize: return False
    if (prev := alloc_map.get(w)) is not None: return prev is g
    if g in rev_alloc_map: return False
    alloc_map[w] = g
    rev_alloc_map[g] = w
    return True
  if op is Ops.RANGE:
    if w.axis_type is not g.axis_type or w.src[0] != g.src[0]: return False
    if w.axis_type is AxisType.LOOP: return w.arg == g.arg
    return rng_map.get(w) is g if w in rng_map else w.arg == g.arg
  if op is Ops.PARAM:
    return w.arg.slot == g.arg.slot and w.src == g.src
  if op is Ops.CALL:
    # Check call arguments (inputs + output ALLOCs) in exact positional order.
    if not all(_match_uop(ws, gs, w_calls, g_calls, alloc_map, rev_alloc_map, rng_map, rng_key, call_cache, memo)
               for ws, gs in zip(w.src[1:], g.src[1:])):
      return False
    wk, gk = _call_body_key(w), _call_body_key(g)
    if (wk, gk) not in call_cache:
      w_sub, g_sub = w_calls.get(wk), g_calls.get(gk)
      if w_sub is None or g_sub is None: return False
      try: _check_specs(w_sub, g_sub, call_cache)
      except ValueError: return False
      call_cache.add((wk, gk))
    memo.add(mkey)
    return True
  if op in (Ops.STAGE, Ops.REDUCE):
    if op is Ops.REDUCE and w.arg != g.arg: return False
    ext = {} if op is Ops.STAGE else dict(rng_map)
    for rw, rg in zip(w.src[1:], g.src[1:]):
      if rw.op is Ops.RANGE and rg.op is Ops.RANGE:
        if rw.axis_type is not rg.axis_type or rw.src[0] != rg.src[0]: return False
        ext[rw] = rg
      elif not _match_uop(rw, rg, w_calls, g_calls, alloc_map, rev_alloc_map, rng_map, rng_key, call_cache, memo):
        return False
    ext_key = tuple(ext.items())
    ok = _match_uop(w.src[0], g.src[0], w_calls, g_calls, alloc_map, rev_alloc_map, ext, ext_key, call_cache, memo)
    if ok: memo.add(mkey)
    return ok
  if w.arg != g.arg: return False
  ok = all(_match_uop(ws, gs, w_calls, g_calls, alloc_map, rev_alloc_map, rng_map, rng_key, call_cache, memo)
           for ws, gs in zip(w.src, g.src))
  if ok: memo.add(mkey)
  return ok

def _check_specs(want:SpecGraph, got:SpecGraph, call_cache:set[tuple[bytes, bytes]]) -> None:
  if not want.outputs or want.shapes != got.shapes:
    raise ValueError(f"expected output shapes {want.shapes}, got {got.shapes}")
  alloc_map: dict[UOp, UOp] = {}
  rev_alloc_map: dict[UOp, UOp] = {}
  memo: set[tuple[UOp, UOp, tuple[tuple[UOp, UOp], ...]]] = set()
  for i, (w, g) in enumerate(zip(want.outputs, got.outputs, strict=True)):
    if w.dtype != g.dtype:
      raise ValueError(f"output {i} expected {w.dtype}, got {g.dtype}")
    if _match_uop(w, g, want.calls, got.calls, alloc_map, rev_alloc_map, {}, (), call_cache, memo):
      continue
    # Local staging / range splitting can differ within a scope; inline only local STAGEs (never flatten Ops.CALLs).
    wi, gi = want.inline_output(i), got.inline_output(i)
    alloc_i, rev_i, memo_i = dict(alloc_map), dict(rev_alloc_map), set()
    if _match_uop(wi, gi, want.calls, got.calls, alloc_i, rev_i, {}, (), call_cache, memo_i):
      alloc_map, rev_alloc_map = alloc_i, rev_i
      continue
    if not any(n.op in (Ops.CALL, Ops.ALLOC) for n in (*wi.toposort(), *gi.toposort())):
      from tinybh.verify.egraph import prove_equal
      if prove_equal(wi, gi):
        continue
    raise ValueError(f"UNKNOWN at output {i} {want.shapes[i]}: indexed expressions do not match")

@dataclass(frozen=True)
class SpecGraph:
  outputs: tuple[UOp, ...]
  stages: tuple[UOp, ...]
  calls: dict[bytes, SpecGraph]
  shapes: tuple[tuple[int, ...], ...]
  param_names: tuple[str, ...] = ()

  def check(self, actual:SpecGraph|Tensor|tuple[Tensor, ...], *, params=None) -> None:
    """Verify structural equivalence across a whole model graph (deduplicating @function CALL proofs).
    A non-match raises ValueError('UNKNOWN ...'). Never probes or samples inputs.
    """
    if isinstance(actual, Tensor) or (isinstance(actual, tuple) and all(isinstance(t, Tensor) for t in actual)):
      actual = lower_spec(actual, params=params)
    if not isinstance(actual, SpecGraph):
      raise TypeError("expected symbolic outputs or a SpecGraph, cannot check a packed program")
    _check_specs(self, actual, set())

  def inline_output(self, idx:int=0) -> UOp:
    """Inline all local STAGEs inside output[idx] into a flat f(idx)->val UOp (without flattening Ops.CALLs)."""
    pm_inline = PatternMatcher([
      (UPat.var("x").stage(name="st", allow_any_len=True).index(name="ind", allow_any_len=True),
       lambda ind, st, x: _gate_index(ind.src[1:], x.substitute(dict(zip(st.src[1:], ind.src[1:]))))),
    ])
    u = graph_rewrite(self.outputs[idx], pm_inline + symbolic + pm_reduce_simplify + pm_load_collapse)
    u = graph_rewrite(u.sink(), pm_simplify_ranges + symbolic, init_ctx=dict).src[0]
    u = graph_rewrite(u, pm_shrink_gated_reduce + symbolic)
    return canonicalize_ranges(u)

def lower_inline(t:Tensor) -> UOp:
  """Lower one Tensor directly into a single flat canonical f(idx)->val UOp."""
  return canonicalize_ranges(_lower_expr_sink(UOp.sink(t.uop), stage_shared=False).src[0])

_body_spec_cache: dict[bytes, SpecGraph] = {}

def lower_spec(
  outputs:Tensor|tuple[Tensor, ...],
  *,
  params=None,
  _seen:dict[bytes, SpecGraph]|None=None,
) -> SpecGraph:
  """Lower a full model / training graph BEFORE kernel splitting into pure f(idx)->val functions.
  Deduplicates repeated @function Ops.CALL bodies so an N-layer model lowers its layer body only once.
  Pass `params=model` (or a state_dict / list of parameter Tensors) to bind model weights to canonical PARAM slots.
  """
  outs = (outputs,) if isinstance(outputs, Tensor) else tuple(outputs)
  seen = _body_spec_cache if _seen is None else _seen
  calls: dict[bytes, SpecGraph] = {}
  sink = graph_rewrite(UOp.sink(*[t.uop for t in outs]), pm_strip_meta)

  param_names: list[str] = []
  if params is not None:
    existing = [u.arg.slot for u in _outer_toposort(sink) if u.op is Ops.PARAM and u.arg.slot >= 0]
    next_slot = (max(existing) + 1) if existing else 0
    subs: dict[UOp, UOp] = {}
    for name, t in _extract_params(params):
      buf = t.uop.buf_uop
      if buf.op is Ops.ALLOC and buf not in subs:
        subs[buf] = UOp.param(next_slot, _spec_dtype(buf.dtype), buf.shape, device="NULL")
        param_names.append(name)
        next_slot += 1
    if subs:
      sink = sink.substitute(subs, walk=True)

  # Collect & lower every unique @function Ops.CALL body once (ignoring outer arguments!)
  for u in _outer_toposort(sink):
    if u.op is Ops.CALL:
      body_outs = _unwrap_call_body(u.body)
      key = UOp.sink(*body_outs).key
      if key not in seen:
        seen[key] = lower_spec(tuple(Tensor(b) for b in body_outs), _seen=seen)
      calls[key] = seen[key]
  lowered = _lower_expr_sink(sink, stage_shared=True)
  stages = tuple(x for x in _outer_toposort(lowered) if x.op is Ops.STAGE)
  return SpecGraph(lowered.src, stages, calls, tuple(t.shape for t in outs), tuple(param_names))

def lower_model(model, *inputs:Tensor, **kwargs) -> SpecGraph:
  """Trace a tinygrad-style `class Model` on symbolic inputs and lower its whole graph with canonical parameter slots."""
  return lower_spec(model(*inputs, **kwargs), params=model)
