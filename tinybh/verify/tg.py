"""Isolated bridge to the slim tinygrad/ frontend + custom pre-split f(idx)->val lowering passes.
Never imported by tinybh.runtime or smi.py."""
from __future__ import annotations
import itertools
from dataclasses import dataclass, replace
from tinygrad import Ops, PatternMatcher, Tensor, UOp, UPat, dtypes as tg_dtypes, function as function, graph_rewrite
from tinygrad.indexing import apply_movement_op
from tinygrad.simplify import pm_flatten_range, pm_load_collapse, pm_reduce_simplify, pm_simplify_ranges
from tinygrad.uop.movement import mop_cleanup
from tinygrad.uop.ops import AxisType, GroupOp, SENTINEL, StageOpts
from tinygrad.uop.symbolic import symbolic
from tinybh.dtype import DType, dtypes as bh_dtypes

_BH_TO_TG: dict[DType, object] = {
  bh_dtypes.bool: tg_dtypes.bool,
  bh_dtypes.i8: tg_dtypes.int8, bh_dtypes.u8: tg_dtypes.uint8,
  bh_dtypes.i16: tg_dtypes.int16, bh_dtypes.u16: tg_dtypes.uint16,
  bh_dtypes.i32: tg_dtypes.int32, bh_dtypes.u32: tg_dtypes.uint32,
  bh_dtypes.i64: tg_dtypes.int64, bh_dtypes.u64: tg_dtypes.uint64,
  bh_dtypes.f16: tg_dtypes.float16, bh_dtypes.bf16: tg_dtypes.bfloat16, bh_dtypes.tf32: tg_dtypes.tf32,
  bh_dtypes.f32: tg_dtypes.float32, bh_dtypes.f64: tg_dtypes.float64,
  bh_dtypes.fp8e4m3: tg_dtypes.fp8e4m3, bh_dtypes.fp8e5m2: tg_dtypes.fp8e5m2,
  bh_dtypes.bfp8: tg_dtypes.bfp8, bh_dtypes.bfp4: tg_dtypes.bfp4,
}

def to_tg_dtype(dt:DType): return _BH_TO_TG[dt]

def param(slot:int, shape:tuple[int, ...], dtype:DType=bh_dtypes.f32) -> Tensor:
  """Create a pure symbolic input Tensor backed by UOp.param (zero allocation, zero execution)."""
  return Tensor(UOp.param(slot, to_tg_dtype(dtype), shape, device="NULL"))

def from_spec(buf, slot:int) -> Tensor:
  """Create a symbolic tinygrad.Tensor from a tinybh Buffer using its logical shape."""
  return param(slot, buf.logical_shape, buf.dtype)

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
  (UPat.var("x").index(), lambda x: x.index(UOp.const(0)) if x.op in GroupOp.Defines else x),
])

pm_strip_float_casts = PatternMatcher([
  (UPat(Ops.CAST, name="c"), lambda c: c.src[0] if tg_dtypes.is_float(c.dtype) and tg_dtypes.is_float(c.src[0].dtype) else None),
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

def _mark_shared_stages(sink:UOp) -> dict[UOp, UOp]:
  """Insert pure value STAGE nodes at multi-use intermediates (prevents exponential blowup without splitting kernels)."""
  uses: dict[UOp, UOp] = {sink: sink}
  stages: dict[UOp, UOp] = {}
  for x in reversed(sink.toposort()):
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
  rngs = [x for x in u.toposort() if x.op is Ops.RANGE and x.axis_type is AxisType.WEAK]
  return u.substitute({r: r.replace(arg=(AxisType.WEAK, i)) for i, r in enumerate(rngs)}, walk=True)

def _structural_key(u:UOp) -> UOp:
  # @function allocates fresh slots on each trace. Only rename its local results,
  # preserving input slots, call arguments, body and alias relationships.
  slots = {}
  for node in u.toposort():
    if node.op is Ops.AFTER and len(node.src) == 2 and node.src[1].op is Ops.CALL:
      buf = node.src[0].base
      if buf.op is Ops.ALLOC and buf not in slots:
        slots[buf] = buf.replace(arg=replace(buf.arg, slot=-1-len(slots)))
  return canonicalize_ranges(u.substitute(slots, walk=True))

def _lower_expr_sink(sink:UOp, *, stage_shared:bool, strip_casts:bool) -> UOp:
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
  if strip_casts: exprs = graph_rewrite(exprs, pm_strip_float_casts + symbolic)
  return exprs

@dataclass(frozen=True)
class SpecGraph:
  """Pre-split mathematical specification: pure f(idx)->val outputs, shared STAGE DAG, and deduplicated @function CALL bodies."""
  outputs: tuple[UOp, ...]
  stages: tuple[UOp, ...]
  calls: dict[bytes, SpecGraph]
  shapes: tuple[tuple[int, ...], ...]

  def check(self, actual:SpecGraph|Tensor|tuple[Tensor, ...]) -> None:
    """Require an indexed structural match, for one kernel or a whole symbolic graph.
    A non-match is inconclusive. This does not validate precision or emitted instructions.
    """
    if isinstance(actual, Tensor) or isinstance(actual, tuple) and all(isinstance(t, Tensor) for t in actual):
      actual = lower_spec(actual)
    if not isinstance(actual, SpecGraph):
      raise TypeError("expected symbolic outputs or a lifted SpecGraph, cannot check a packed program")
    if not self.outputs or self.shapes != actual.shapes:
      raise ValueError(f"expected output shapes {self.shapes}, got {actual.shapes}")
    for i, (want, got) in enumerate(zip(self.outputs, actual.outputs, strict=True)):
      if want.dtype != got.dtype: raise ValueError(f"output {i} expected {want.dtype}, got {got.dtype}")
      if _structural_key(want) is _structural_key(got): continue
      # Local staging and range splitting can differ. Never flatten an entire call graph.
      if not self.calls and not actual.calls and self.inline_output(i) is actual.inline_output(i): continue
      raise ValueError(f"UNKNOWN at output {i} {self.shapes[i]}: indexed expressions do not match")

  def inline_output(self, idx:int=0, *, strip_casts:bool=False) -> UOp:
    """Inline all local STAGEs inside output[idx] into a single flat f(idx)->val UOp."""
    pm_inline = PatternMatcher([
      (UPat.var("x").stage(name="st", allow_any_len=True).index(name="ind", allow_any_len=True),
       lambda ind, st, x: _gate_index(ind.src[1:], x.substitute(dict(zip(st.src[1:], ind.src[1:]))))),
    ])
    u = graph_rewrite(self.outputs[idx], pm_inline + symbolic + pm_reduce_simplify + pm_load_collapse)
    u = graph_rewrite(u.sink(), pm_simplify_ranges + symbolic, init_ctx=dict).src[0]
    u = graph_rewrite(u, pm_shrink_gated_reduce + symbolic)
    if strip_casts: u = graph_rewrite(u, pm_strip_float_casts + symbolic)
    return canonicalize_ranges(u)

def lower_inline(t:Tensor, *, strip_casts:bool=False) -> UOp:
  """Lower one Tensor directly into a single flat canonical f(idx)->val UOp."""
  return canonicalize_ranges(_lower_expr_sink(UOp.sink(t.uop), stage_shared=False, strip_casts=strip_casts).src[0])

def _unwrap_call_body(body:UOp) -> tuple[UOp, ...]:
  items = body.src if body.op is Ops.SINK else (body,)
  return tuple(graph_rewrite(x.src[1] if x.op is Ops.STORE else x, pm_strip_meta) for x in items)

def lower_spec(outputs:Tensor|tuple[Tensor, ...], *, strip_casts:bool=False, _seen:dict[bytes, SpecGraph]|None=None) -> SpecGraph:
  """Lower a full model / training graph BEFORE kernel splitting into pure f(idx)->val functions.
  Deduplicates repeated @function Ops.CALL bodies so an N-layer model lowers its layer body only once."""
  outs = (outputs,) if isinstance(outputs, Tensor) else tuple(outputs)
  seen = {} if _seen is None else _seen
  calls: dict[bytes, SpecGraph] = {}
  sink = graph_rewrite(UOp.sink(*[t.uop for t in outs]), pm_strip_meta)
  # Collect & lower every unique @function Ops.CALL body once (ignoring outer arguments!)
  for u in sink.toposort():
    if u.op is Ops.CALL:
      body_outs = _unwrap_call_body(u.body)
      key = UOp.sink(*body_outs).key
      if key not in seen:
        seen[key] = lower_spec(tuple(Tensor(b) for b in body_outs), strip_casts=strip_casts, _seen=seen)
      calls[key] = seen[key]
  lowered = _lower_expr_sink(sink, stage_shared=True, strip_casts=strip_casts)
  stages = tuple(x for x in lowered.toposort() if x.op is Ops.STAGE)
  return SpecGraph(lowered.src, stages, calls, tuple(t.shape for t in outs))
