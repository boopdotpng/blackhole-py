"""Lift Stage 2 (`select`) Blackhole IR into pure indexed tinygrad UOps (`SpecGraph`)."""
from __future__ import annotations
import itertools, operator
from collections import defaultdict
from dataclasses import dataclass
from math import prod
from tinygrad import Ops, PatternMatcher, Tensor, UOp, UPat, dtypes as tg_dtypes, graph_rewrite
from tinygrad.simplify import pm_flatten_range, pm_load_collapse, pm_reduce_simplify, pm_simplify_ranges
from tinygrad.uop.ops import AxisType, StageOpts
from tinygrad.uop.symbolic import symbolic
from tinybh.compiler import sfpu as lr
from tinybh.compiler.ir import (
  Barrier, Gather, KernelProgram, MemRef, Multicast, Op, Pop, Port, ProgramIndex, Push, RemoteRead, Send, Store,
  Val, has_param, load_refs, node, opener_of, val,
)
from tinybh.compiler.lower import MatrixPlan, PackPlan, SfpuPlan, UnpackPlan, WidenPlan, ZeroAccPlan
from tinygrad.dtype import AddrSpace, DType, dtypes
from tinybh.runtime.buffer import ROW_MAJOR, Buffer, split_shape
from tinybh.runtime.grid import P150
from tinybh.verify.tg import SpecGraph, _spec_dtype, _stack_select, canonicalize_ranges, lower_inline, param, pm_push_ranges, pm_shrink_gated_reduce

_rid = itertools.count(1000)
pm_strip_float_casts = PatternMatcher([
  (UPat(Ops.CAST, name="c"), lambda c: c.src[0] if tg_dtypes.is_float(c.dtype) and tg_dtypes.is_float(c.src[0].dtype) else None),
])

def _ic(v: int) -> UOp: return UOp.const(int(v))
def _fc(v: float, dt=tg_dtypes.float32) -> UOp: return UOp.const(float(v), dt)
def _fresh_weak(bound: int | UOp) -> UOp: return UOp.range(bound if isinstance(bound, UOp) else int(bound), -next(_rid), AxisType.WEAK)
def _uop_simplify(u: UOp) -> UOp: return graph_rewrite(u, symbolic)

def _memo_fn(fn):
  cache: dict[tuple[UOp, UOp, UOp], UOp] = {}
  def wrapped(f: UOp, r: UOp, c: UOp) -> UOp:
    if (hit := cache.get(k := (f, r, c))) is None: hit = cache[k] = fn(f, r, c)
    return hit
  return wrapped

def _merge_reduce(u: UOp, kk: UOp | tuple[UOp, ...], rop: Ops) -> UOp:
  rngs = kk if isinstance(kk, tuple) else (kk,)
  return u.src[0].reduce(*rngs, *u.src[1:], arg=(rop, 0)) if u.op is Ops.REDUCE and u.arg == (rop, 0) else u.reduce(*rngs, arg=(rop, 0))

def _merge_contiguous_reduces(u: UOp) -> UOp | None:
  a, b = u.src
  if a.arg != (Ops.ADD, 0) or b.arg != (Ops.ADD, 0) or len(a.src) != len(b.src) or len(a.src) < 2: return None
  ar, br = a.src[1:], b.src[1:]
  if not all(r.op is Ops.RANGE and r.src[0].op is Ops.CONST for r in ar + br): return None
  if tuple(r.src[0].arg for r in ar[1:]) != tuple(r.src[0].arg for r in br[1:]): return None
  for (f1, r1, rest1, m1, f2, r2, rest2, m2) in ((a, ar[0], ar[1:], ar[0].src[0].arg, b, br[0], br[1:], br[0].src[0].arg),
                                                  (b, br[0], br[1:], br[0].src[0].arg, a, ar[0], ar[1:], ar[0].src[0].arg)):
    r_tot, shared = _fresh_weak(m1 + m2), tuple(_fresh_weak(r.src[0].arg) for r in rest1)
    b1 = _uop_simplify(f1.src[0].substitute({r1: r_tot, **dict(zip(rest1, shared))}))
    b2 = _uop_simplify(f2.src[0].substitute({r2: r_tot - _ic(m1), **dict(zip(rest2, shared))}))
    if canonicalize_ranges(b1) is canonicalize_ranges(b2): return b1.reduce(r_tot, *shared, arg=(Ops.ADD, 0))
  return None

def _fuse_reduce_ranges(u: UOp) -> UOp | None:
  rngs = u.src[1:]
  if len(rngs) < 2 or not all(r.op is Ops.RANGE and r.axis_type is AxisType.WEAK and r.src[0].op is Ops.CONST for r in rngs): return None
  dims = [r.src[0].arg for r in rngs]
  flat = _fresh_weak(prod(dims))
  subs = {r: (v % _ic(d) if i > 0 else v) for i, (r, d) in enumerate(zip(rngs, dims))
          for st in (prod(dims[i + 1:]),) for v in (flat // _ic(st) if st > 1 else flat,)}
  return _uop_simplify(u.src[0].substitute(subs)).reduce(flat, arg=u.arg)

_pm_canonicalize_reduces = PatternMatcher([
  (UPat(Ops.ADD, src=(UPat(Ops.REDUCE), UPat(Ops.REDUCE)), name="u"), _merge_contiguous_reduces),
  (UPat(Ops.REDUCE, name="u"), _fuse_reduce_ranges),
])

def _finalize_uop(u: UOp, *, strip_casts: bool = False) -> UOp:
  u = graph_rewrite(graph_rewrite(u, pm_push_ranges, bottom_up=True), symbolic + pm_reduce_simplify + pm_flatten_range + pm_load_collapse)
  u = graph_rewrite(graph_rewrite(u.sink(), pm_simplify_ranges + symbolic, init_ctx=dict).src[0], pm_shrink_gated_reduce + symbolic)
  u = graph_rewrite(u, _pm_canonicalize_reduces + symbolic)
  return canonicalize_ranges(graph_rewrite(u, pm_strip_float_casts + symbolic) if strip_casts else u)

@dataclass(frozen=True)
class LiftedKernel:
  name: str
  program: KernelProgram
  outputs: tuple[UOp, ...]
  shapes: tuple[tuple[int, ...], ...]
  dtypes: tuple[DType, ...]
  opaque: tuple[str, ...] = ()
  def spec_graph(self, *, strip_casts: bool = False) -> SpecGraph:
    return SpecGraph(tuple(_finalize_uop(u, strip_casts=strip_casts) for u in self.outputs), (), {}, self.shapes)

def _logical_shape(x: MemRef) -> tuple[int, ...]: return x.shape
def _face_grid(x: MemRef) -> tuple[int, ...]: return x.face_grid

def _face_to_logical(x: MemRef, face: UOp, r: UOp, c: UOp) -> tuple[UOp, ...]:
  coords = []
  for size in reversed(_face_grid(x)): coords.append(_uop_simplify(face % _ic(size))); face = _uop_simplify(face // _ic(size))
  tc, tr, *lead = coords
  return (*reversed(lead), _uop_simplify(tr * _ic(x.rows) + r), _uop_simplify(tc * _ic(16) + c))

def _logical_to_face(x: MemRef, loop_ranges: tuple[UOp, ...]) -> tuple[UOp, UOp, UOp]:
  *lead, row, col = loop_ranges
  face = _ic(0)
  for size, i in zip(_face_grid(x), (*lead, row // _ic(x.rows), col // _ic(16)), strict=True): face = face * _ic(size) + i
  return _uop_simplify(face), _uop_simplify(row % _ic(x.rows)), _uop_simplify(col % _ic(16))

def _make_input_fn(x: MemRef, slot: int, ext_fn=None):
  if ext_fn is not None: return ext_fn
  dt, buf = _spec_dtype(x.dtype), UOp.param(slot, _spec_dtype(x.dtype), _logical_shape(x), device="NULL")
  def fn(face: UOp, r: UOp, c: UOp) -> UOp:
    coords = _face_to_logical(x, face, r, c)
    if x.valid is None: return buf.index(*coords)
    *lead, row, col = coords
    gate = (row < _ic(x.valid[0])) & (col < _ic(x.valid[1]))
    return gate.where(buf.index(*lead, gate.where(row, _ic(0)), gate.where(col, _ic(0))), UOp.const(0, dt))
  return fn

def _val_key(v: Val): return (v.op, id(v.arg) if v.op == "load_l1" else v.arg, tuple(_val_key(s) for s in v.src))

_VAL_BIN = {
  "add": operator.add, "sub": operator.sub, "mul": operator.mul, "div": operator.floordiv, "rem": operator.mod,
  "slt": lambda a, b: (a < b).where(_ic(1), _ic(0)), "eq": lambda a, b: a.eq(b).where(_ic(1), _ic(0)),
  "ne": lambda a, b: a.ne(b).where(_ic(1), _ic(0)), "and": operator.and_, "or": operator.or_, "xor": operator.xor,
  "sll": operator.lshift, "sra": operator.rshift,
}
_LANE_BIN = {
  "add": operator.add, "sub": operator.sub, "mul": operator.mul, "max": lambda a, b: a.maximum(b), "min": lambda a, b: a.minimum(b),
  "lt": operator.lt, "eq": lambda a, b: a.eq(b), "ne": lambda a, b: a.ne(b), "and": operator.and_, "or": operator.or_,
  "xor": operator.xor, "shl": operator.lshift, "shr": operator.rshift,
}

def _lift_val(v: Val, venv: dict, load_fn=None) -> UOp:
  if (hit := venv.get(("val", _val_key(v)))) is not None: return hit
  if v.op == "load_l1":
    if load_fn is None: raise NotImplementedError(f"cannot lift L1 scalar load {v!r} outside IR evaluator")
    return load_fn(v.arg, _lift_val(v.src[0], venv, load_fn))
  if not v.src:
    if v.op == "const": return _ic(v.arg)
    if (v.op, v.arg) in venv: return venv[(v.op, v.arg)]
    if v.op == "param": return UOp.variable(v.arg[1], v.vmin, v.vmax)
    raise ValueError(f"unbound scalar {v!r}")
  s = [_lift_val(x, venv, load_fn) for x in v.src]
  if fn := _VAL_BIN.get(v.op): return _uop_simplify(fn(s[0], s[1]))
  if v.op == "select": return _uop_simplify((s[0].ne(_ic(0)) if s[0].dtype != tg_dtypes.bool else s[0]).where(s[1], s[2]))
  if v.op == "clamp": return _uop_simplify(s[0].maximum(s[1]).minimum(s[2]))
  raise ValueError(f"unsupported Val op {v.op!r}")

def _tensor_unary(name: str, u: UOp) -> UOp:
  base = name[:-5] if name.endswith("_fast") else name
  if base in ("round_bf16", "stoch_round"): return u
  if base == "neg": return -u
  if base == "not": return u.logical_not() if u.dtype == tg_dtypes.bool else ~u
  if base in ("exp2", "log2", "sqrt", "rsqrt", "trunc"): return getattr(u, base)()
  if base in ("exp", "sigmoid", "silu", "tanh", "gelu", "abs"): return getattr(Tensor(u), base)().uop
  if base == "recip": return Tensor(u).reciprocal().uop
  raise NotImplementedError(f"cannot lift LaneExpr unary {name!r}")

def _lift_lane(expr: lr.LaneExpr, arg_uops: list[UOp], r: UOp, c: UOp) -> UOp:
  memo: dict[int, UOp] = {}
  def go(u: lr.LaneExpr) -> UOp:
    if (hit := memo.get(id(u))) is not None: return hit
    match u:
      case lr.LConst(v, dt): res = UOp.const(v, _spec_dtype(dt))
      case lr.LParam(slot): res = arg_uops[slot]
      case lr.LUnary(op, x): res = _tensor_unary(op, go(x))
      case lr.LBinary(op, a, b) if op in _LANE_BIN: res = _LANE_BIN[op](go(a), go(b))
      case lr.LWhere(cond, t, f):
        uc = go(cond)
        res = (uc.ne(UOp.const(0, uc.dtype)) if uc.dtype != tg_dtypes.bool else uc).where(go(t), go(f))
      case lr.LCast(x, dt, bitcast): res = go(x).bitcast(_spec_dtype(dt)) if bitcast else go(x).cast(_spec_dtype(dt))
      case lr.LSf("lane_row", _): res = r.cast(tg_dtypes.int32)
      case lr.LSf("lane_col", _): res = c.cast(tg_dtypes.int32)
      case lr.LSf("abs", args): res = Tensor(go(args[0])).abs().uop
      case _: raise NotImplementedError(f"cannot lift LaneExpr node {u!r}")
    memo[id(u)] = res
    return res
  return go(expr)

def _split_regions(ops):
  index, branches = ProgramIndex(ops), {o.arg.opener: i for i, o in enumerate(ops) if o.kind == "ELSE"}
  def parse(i, stop):
    items = []
    while i < stop:
      o = ops[i]
      if o.kind in ("RANGE", "IF"):
        end = index.ends[o.id]
        if o.kind == "RANGE": items.append(("RANGE", o, parse(i + 1, end), ops[end]))
        else: mid = branches.get(o.id, end); items.append(("IF", o, parse(i + 1, mid), parse(mid + 1, end), ops[mid], ops[end]))
        i = end + 1
      else: items.append(("OP", o)); i += 1
    return items
  return parse(0, len(ops))

def _extract_recurrence(expr: UOp, sentinel: UOp, all_sentinels: tuple[UOp, ...] = ()):
  others_sent = tuple(s for s in all_sentinels if s is not sentinel)
  if others_sent and any(x is s for x in expr.toposort() for s in others_sent): return None
  has_sent = lambda u: any(x is sentinel for x in u.toposort())
  if not has_sent(expr): return ("overwrite", expr)
  if expr.op is Ops.WHERE:
    cond, t_br, f_br = expr.src
    if not has_sent(f_br) and (sub := _extract_recurrence(t_br, sentinel)) and sub[0] == "add" and sub[1] is f_br: return ("add_cond", (cond, f_br))
    if not has_sent(t_br) and (sub := _extract_recurrence(f_br, sentinel)) and sub[0] == "add" and sub[1] is t_br: return ("add_cond", (cond.logical_not(), t_br))
  terms: list[UOp] = []
  def collect_add(u: UOp):
    if u.op is Ops.ADD: collect_add(u.src[0]); collect_add(u.src[1])
    else: terms.append(u)
  collect_add(expr)
  if sum(t is sentinel for t in terms) == 1 and all(t is sentinel or not has_sent(t) for t in terms):
    if others := [t for t in terms if t is not sentinel]:
      delta = others[0]
      for t in others[1:]: delta = delta + t
      return ("add", delta)
  if expr.op is Ops.MAX:
    a, b = expr.src
    if a is sentinel and not has_sent(b): return ("max", b)
    if b is sentinel and not has_sent(a): return ("max", a)
  return None

def _const_val(u: UOp) -> int | bool | None:
  return v if isinstance(v := u.ssimplify(), int) else (v.arg if v.op is Ops.CONST and isinstance(v.arg, int) else None)

def _cond_is_k_gt_0(cond: UOp, kk: UOp, bound_u: UOp) -> bool | None:
  c0 = _const_val(cond.substitute({kk: _ic(0)}))
  if c0 is None: return None
  if bound_u.op is Ops.CONST and bound_u.arg <= 256:
    return (not c0) if all(_const_val(cond.substitute({kk: _ic(ki)})) for ki in range(1, bound_u.arg)) else None
  if c0: return False if not any(x is kk for x in cond.toposort()) else None
  return True if _const_val(cond.substitute({kk: _ic(1) + _fresh_weak(_uop_simplify(bound_u - _ic(1)))})) else None

def _apply_closed(form, init_val: UOp, kk: UOp, bound_u: UOp) -> UOp | None:
  kind, payload = form
  if kind == "add": return _uop_simplify(init_val + _merge_reduce(payload, kk, Ops.ADD))
  if kind == "add_cond":
    if (mode := _cond_is_k_gt_0(payload[0], kk, bound_u)) is None: return None
    red = _merge_reduce(payload[1], kk, Ops.ADD)
    return _uop_simplify(red if mode else init_val + red)
  if kind == "max": return _uop_simplify(init_val.maximum(_merge_reduce(payload, kk, Ops.MAX)))
  if kind == "overwrite": return _uop_simplify(payload.substitute({kk: _uop_simplify(bound_u - _ic(1))}))
  return None

@dataclass(frozen=True)
class _WriteRecord:
  op_id: int
  out: MemRef
  offset: Val
  faces: int
  loops: tuple[tuple[int, Val], ...]
  guards: tuple[tuple[Val, bool], ...]

def _is_affine_val(v: Val) -> bool:
  if not v.src: return v.op == "const" or (v.op == "special" and v.arg == "id") or v.op == "index"
  if v.op in ("add", "sub"): return _is_affine_val(v.src[0]) and _is_affine_val(v.src[1])
  return v.op == "mul" and ((v.src[0].op == "const" and _is_affine_val(v.src[1])) or (v.src[1].op == "const" and _is_affine_val(v.src[0])))

def _is_core_only_val(v: Val) -> bool: return v.op in ("const", "special") or (v.op != "load_l1" and bool(v.src) and all(_is_core_only_val(s) for s in v.src))
def _eval_core_only(v: Val, cid: int, rows: int) -> int: return v.evaluate({("special", "id"): cid, ("special", "x"): cid // rows, ("special", "y"): cid % rows})

def _core_venv(cid: UOp, rows: int, base: dict | None = None, extra: dict | None = None) -> dict:
  d = {} if base is None else dict(base)
  d[("special", "id")], d[("special", "x")], d[("special", "y")] = cid, _uop_simplify(cid // _ic(rows)), _uop_simplify(cid % _ic(rows))
  if extra: d.update(extra)
  return d

def _eval_affine(fit: tuple[int, tuple[int, ...]], uvars: tuple[UOp, ...]) -> UOp:
  acc = _ic(fit[0])
  for c, u in zip(fit[1], uvars):
    if c: acc = acc + (_ic(c) * u if c != 1 else u)
  return _uop_simplify(acc)

def _affine_stride(expr: UOp, k: UOp, msg: str) -> int:
  d = _uop_simplify(expr.substitute({k: _ic(1)}) - expr.substitute({k: _ic(0)}))
  if d.op is not Ops.CONST or d.arg <= 0: raise NotImplementedError(msg)
  return d.arg

def _invert_write(rec: _WriteRecord, full_out: MemRef, out_face: UOp, cores: int, grid, *, is_update: bool = False) -> tuple[dict, UOp, UOp] | None:
  if rec.out.row_pitch:
    rows = rec.out.tiles[0]
    row = node("index", (), rec.op_id, 0, rows - 1)
    strip = replace(rec, out=replace(rec.out, row_pitch=0), faces=rec.faces // rows, offset=rec.offset + row * rec.out.row_pitch, loops=(*rec.loops, (rec.op_id, val(rows))))
    if (inv := _invert_write(strip, full_out, out_face, cores, grid, is_update=is_update)) is None: return None
    return inv[0], _uop_simplify(inv[0]["index", rec.op_id] * _ic(strip.faces) + inv[1]), inv[2]
  off, lf_size = rec.offset, rec.faces
  if load_refs(off): raise NotImplementedError(f"cannot invert load_l1-dependent write offset for {full_out}")
  base_f, local_f = (_uop_simplify(out_face // _ic(lf_size)), _uop_simplify(out_face % _ic(lf_size))) if lf_size > 1 else (out_face, _ic(0))
  target_off = _uop_simplify(base_f * _ic(lf_size)) if lf_size > 1 else out_face
  def verify(venv): return (d := _uop_simplify(_lift_val(off, venv) - target_off)).op is Ops.CONST and d.arg == 0
  def with_grid(cid, lvs): return _core_venv(cid, grid.rows, extra={("index", lid): lv for lid, lv in lvs.items()})
  c0, step, n_c = 0, 1, cores
  if core_guards := [(g, w) for g, w in rec.guards if _is_core_only_val(g)]:
    vc = [cid for cid in range(cores) if all(bool(_eval_core_only(g, cid, grid.rows)) == w for g, w in core_guards)]
    if not vc: return with_grid(_ic(0), {}), _ic(0), UOp.const(False)
    if len(vc) == 1: c0, step, n_c = vc[0], 0, 1
    elif all(vc[i] == vc[0] + i * (st := vc[1] - vc[0]) for i in range(len(vc))): c0, step, n_c = vc[0], st, len(vc)
  if off.op == "const" and n_c == 1 and not rec.loops:
    return with_grid(_ic(c0), {}), _uop_simplify(out_face - _ic(off.arg)), (out_face >= _ic(off.arg)) & (out_face < _ic(off.arg + lf_size))
  if len(rec.loops) == 1 and full_out.faces % lf_size == 0 and (c0, step, n_c) == (0, 1, cores):
    (lid, bound), n_tot = rec.loops[0], full_out.faces // lf_size
    q, rem = divmod(n_tot, cores)
    if rem > 0 and _is_core_only_val(bound) and all(_eval_core_only(bound, cid, grid.rows) == q + (cid < rem) for cid in range(cores)):
      if q == 0: cid, iv, eval_c = base_f, _ic(0), lambda f: (f, 0)
      else:
        split, in_head = rem * (q + 1), base_f < _ic(rem * (q + 1))
        cid = _uop_simplify(in_head.where(base_f // _ic(q + 1), _ic(rem) + (base_f - _ic(split)) // _ic(q)))
        iv = _uop_simplify(in_head.where(base_f % _ic(q + 1), (base_f - _ic(split)) % _ic(q)))
        eval_c = lambda f: (f // (q + 1), f % (q + 1)) if f < split else (rem + (f - split) // q, (f - split) % q)
      venv = with_grid(cid, {lid: iv})
      if verify(venv) or (n_tot <= 4096 and all(off.evaluate({("special", "id"): (ci := eval_c(f))[0], ("special", "x"): ci[0] // grid.rows, ("special", "y"): ci[0] % grid.rows, ("index", lid): ci[1]}) == f * lf_size for f in range(n_tot))):
        venv[("val", _val_key(off))] = target_off
        return venv, local_f, UOp.const(True)
  if all(b.op == "const" for _, b in rec.loops):
    dims = ([((("_core_k",), n_c))] if n_c > 1 else []) + [(("index", lid), b.arg) for lid, b in rec.loops if b.arg > 1]
    def eval_at(vals: dict[tuple, int]) -> int:
      cid = c0 + step * vals.get(("_core_k",), 0)
      ev = {("special", "id"): cid, ("special", "x"): cid // grid.rows, ("special", "y"): cid % grid.rows, **{("index", lid): vals.get(("index", lid), 0) for lid, _ in rec.loops}}
      if is_update:
        def collect_p(v):
          if v.op == "param": ev[("param", v.arg)] = 0
          for s in v.src: collect_p(s)
        collect_p(off)
      return off.evaluate(ev)
    base = eval_at({})
    active = sorted([(k, b, s) for k, b in dims if b > 1 and (s := eval_at({k: 1}) - base) > 0], key=lambda t: -t[2])
    if len(active) != len(dims): return None
    exp_s, gap_window, radix_ok = lf_size, None, True
    for _, b, s in reversed(active):
      if s == exp_s: exp_s *= b
      elif gap_window is None and s > exp_s and s % lf_size == 0: gap_window, exp_s = (s, exp_s), s * b
      else: radix_ok = False; break
    if radix_ok:
      rel = _uop_simplify(out_face - _ic(base))
      solved = {k: _uop_simplify((((rel % _ic(gap_window[0])) if (gap_window and s < gap_window[0]) else rel) // _ic(s)) % _ic(b)) for k, b, s in active}
      cid_u = _uop_simplify(_ic(c0) + _ic(step) * solved[("_core_k",)]) if ("_core_k",) in solved else _ic(c0)
      venv = with_grid(cid_u, {lid: solved.get(("index", lid), _ic(0)) for lid, _ in rec.loops})
      if gap_window is not None:
        if _is_affine_val(off):
          return venv, _uop_simplify(rel % _ic(lf_size)), _uop_simplify((out_face >= _ic(base)) & (out_face < _ic(base + exp_s)) & ((rel % _ic(gap_window[0])) < _ic(gap_window[1])))
      elif is_update and has_param(off): return venv, local_f, _uop_simplify(_lift_val(off, venv).eq(target_off))
      elif _is_affine_val(off) or verify(venv):
        venv[("val", _val_key(off))] = target_off
        return venv, _uop_simplify(rel % _ic(lf_size)), (UOp.const(True) if base == 0 and exp_s == full_out.faces else (out_face >= _ic(base)) & (out_face < _ic(base + exp_s)))
  return None

def _build_channel_map(p: KernelProgram) -> dict:
  if not any(isinstance(o.arg, Pop) for o in p.ops): return {}
  events = [o for o in p.ops if isinstance(o.arg, Port)]
  needed = {o.id for o in events} | {opener_of(k) for o in events for k in o.scope}
  code: dict[tuple[int, ...], list[Op]] = defaultdict(list)
  for o in p.ops:
    if o.id in needed: code[o.scope].append(o)
  pushes, pops = defaultdict(list), defaultdict(list)
  def walk(cid: int, env: dict, scope: tuple[int, ...], iters: tuple):
    for o in code.get(scope, ()):
      a = o.arg
      if o.kind == "RANGE":
        for i in range(a.bound.evaluate(env)): env["index", o.id] = i; walk(cid, env, (*scope, o.id), (*iters, (o.id, i)))
      elif o.kind == "IF": walk(cid, env, (*scope, o.id if a.bound.evaluate(env) else ~o.id), iters)
      elif isinstance(a, Port):
        peer, ring = a.peer.evaluate(env), a.buffers(o)[0]
        (pushes[(ring.id, cid, peer)] if isinstance(a, Push) else pops[(ring.id, peer, cid)]).append((o, cid, iters))
  for cid in range(p.cores):
    walk(cid, {("special", "id"): cid, ("special", "x"): cid // p.grid.rows, ("special", "y"): cid % p.grid.rows}, (), ())
  by_pop = defaultdict(list)
  for link, pop_list in pops.items():
    if len(push_list := pushes.get(link, ())) != len(pop_list):
      raise NotImplementedError(f"channel link {link}: push/pop count mismatch ({len(push_list)} vs {len(pop_list)})")
    for (pop_op, dst_cid, pop_iters), (push_op, src_cid, push_iters) in zip(pop_list, push_list):
      by_pop[pop_op.id].append((dst_cid, tuple(v for _, v in pop_iters), push_op, src_cid, push_iters))
  return dict(by_pop)

def _fit_affine_int(samples: list[tuple[tuple[int, ...], int]], dim: int) -> tuple[int, tuple[int, ...]] | None:
  if not samples: return None
  if all(y == samples[0][1] for _, y in samples): return samples[0][1], (0,) * dim
  if dim == 0: return None
  by_x, origin, coeffs = dict(samples), samples[0][0], []
  for j in range(dim):
    pair = next(((x, y, x2, y2) for x, y in samples for x2, y2 in samples if x[j] != x2[j] and all(x[k] == x2[k] for k in range(dim) if k != j)), None)
    if pair is None: coeffs.append(0)
    else:
      dy, dx = pair[3] - pair[1], pair[2][j] - pair[0][j]
      if dy % dx: return None
      coeffs.append(dy // dx)
  c0 = samples[0][1] - sum(c * v for c, v in zip(coeffs, origin))
  return (c0, tuple(coeffs)) if all(y == c0 + sum(c * v for c, v in zip(coeffs, x)) for x, y in by_x.items()) else None

def _eval_ir(p: KernelProgram, tree, root_venv: dict, input_fns, opaque: list[str], *, capture_write: _WriteRecord | None = None,
             stop_at: int | None = None, stop_scope: tuple[int, ...] = (), stop_ref: MemRef | None = None, peer_cache=None, channel_map=None):
  env: dict[int, object] = {x.id: _make_input_fn(x, slot, input_fns[slot] if input_fns is not None else None) for slot, x in enumerate(p.inputs)}
  writes: dict[int, list[_WriteRecord]] = {x.id: [] for x in p.outputs}
  captured, stopping = [], [stop_at is not None]
  peer_cache, channel_map = ({} if peer_cache is None else peer_cache), (_build_channel_map(p) if channel_map is None else channel_map)
  mutable = {x.id: x for x in (*p.scratch, *p.inputs) if x.space == "L1"}

  def eval_ref_at(op: Op, ref: MemRef, target_venv: dict):
    tv = {k: v for k, v in target_venv.items() if k[0] != "val"}
    ck = (op.id, ref.id, _val_key(ref.offset), ref.pitch, ref.row_pitch, tuple(sorted(tv.items(), key=lambda kv: str(kv[0]))))
    if (hit := peer_cache.get(ck)) is not None: return hit
    _, _, cap = _eval_ir(p, tree, tv, input_fns, opaque, stop_at=op.id, stop_scope=op.scope, stop_ref=ref, peer_cache=peer_cache, channel_map=channel_map)
    if not cap: raise NotImplementedError(f"{op.origin}: cannot lift peer value")
    peer_cache[ck] = cap[-1]
    return cap[-1]

  def make_load_l1(cur_venv: dict, cur_env: dict):
    def _load_l1(ref: MemRef, idx_u: UOp) -> UOp:
      fn, epf = slice_fn(ref, cur_venv, cur_env), ref.rows * 16
      rem = _uop_simplify(idx_u % _ic(epf)) if ref.faces > 1 else idx_u
      return fn(_uop_simplify(idx_u // _ic(epf)) if ref.faces > 1 else _ic(0), _uop_simplify(rem // _ic(16)) if ref.rows > 1 else _ic(0), _uop_simplify(rem % _ic(16))).cast(tg_dtypes.weakint)
    return _load_l1

  def slice_fn(x: MemRef, cur_venv: dict, cur_env: dict):
    base_fn, off_u = cur_env[x.id], _lift_val(x.offset, cur_venv, make_load_l1(cur_venv, cur_env))
    if x.row_pitch:
      st = prod(x.tiles[1:])
      return lambda f, r, c, _fn=base_fn, _o=off_u, _st=st, _rp=x.row_pitch: _fn(_uop_simplify(_o + (f // _ic(_st)) * _ic(_rp) + (f % _ic(_st))), r, c)
    if off_u.op is Ops.CONST and off_u.arg == 0 and x.pitch == 1: return base_fn
    return lambda f, r, c, _fn=base_fn, _o=off_u, _p=x.pitch: _fn(_uop_simplify(_o + (f * _ic(_p) if _p != 1 else f)), r, c)

  def pack_storage(op, source, venv, values, loops, *, accumulate=None):
    dst, whole, previous = op.dst[0], mutable[op.dst[0].id], values.get(op.dst[0].id)
    load = make_load_l1(venv, values)
    offset = _lift_val(dst.offset, venv, load)
    add = _lift_val(accumulate, venv, load).ne(_ic(0)) if accumulate is not None else UOp.const(False)
    strides, folds = [], []
    for lid, bound in loops:
      k = venv["index", lid]
      if lid in whole.scope or ("index", lid) in root_venv: continue
      if bound.op != "const" or not bound.arg: raise NotImplementedError(f"{op.origin}: dynamic or empty scratch loop")
      if k not in offset.ranges: folds.append((k, _ic(bound.arg)))
      else:
        if not _is_affine_val(dst.offset): raise NotImplementedError(f"{op.origin}: non-affine scratch offset")
        strides.append((_affine_stride(offset, k, "invalid scratch stride"), k, bound.arg))
    span = dst.faces
    for stride, _, n in sorted(strides):
      if stride != span: raise NotImplementedError(f"{op.origin}: non-contiguous scratch write")
      span *= n
    base = _uop_simplify(offset.substitute({k: _ic(0) for _, k, _ in strides}))
    def read(f, r, c):
      rel = _uop_simplify(f - base)
      subs = {k: _uop_simplify((rel // _ic(stride)) % _ic(n)) for stride, k, n in strides}
      delta = _uop_simplify(source(_uop_simplify(rel % _ic(dst.faces)) if strides else rel, r, c).substitute(subs))
      cond = _uop_simplify(add.substitute(subs))
      for k, bound in reversed(folds):
        if (mode := _cond_is_k_gt_0(cond, k, bound)) is not None: delta, cond = _merge_reduce(delta, k, Ops.ADD), UOp.const(not mode)
        elif cond is UOp.const(False): delta = delta.substitute({k: bound - _ic(1)})
        elif bound.arg <= 64:
          acc = previous(f, r, c) if previous else None
          for i in range(bound.arg):
            step, v_i = _uop_simplify(cond.substitute({k: _ic(i)})), delta.substitute({k: _ic(i)})
            if step is UOp.const(False): acc = v_i
            elif acc is None: raise NotImplementedError("uninitialized L1 accumulation")
            else: acc = step.where(acc + v_i, v_i)
          delta, cond = acc, UOp.const(False)
        else: raise NotImplementedError("unsupported L1 accumulation predicate")
      covered = _uop_simplify((rel >= _ic(0)) & (rel < _ic(span)))
      if cond is UOp.const(False) and covered is UOp.const(True): return delta
      if previous is None: raise NotImplementedError(f"{op.origin}: uninitialized scratch read")
      prior = previous(f, r, c)
      return _uop_simplify(covered.where(cond.where(prior + delta, delta), prior))
    return _memo_fn(read)

  def store_l1_storage(op: Op, venv: dict, values: dict, loops: tuple):
    dst, whole, previous, epf = op.dst[0], mutable[op.dst[0].id], values.get(op.dst[0].id), op.dst[0].rows * 16
    load = make_load_l1(venv, values)
    val_u = _lift_val(op.arg.value, venv, load).cast(_spec_dtype(dst.dtype))
    w_expr = _uop_simplify(_lift_val(dst.offset, venv, load) * _ic(epf) + _lift_val(op.arg.index, venv, load))
    active = [(lid, bound, venv["index", lid]) for lid, bound in loops if lid not in whole.scope and ("index", lid) not in root_venv]
    if not active or not any(k in w_expr.ranges or k in val_u.ranges for _, _, k in active):
      def read_single(f, r, c, _w=w_expr, _v=val_u, _epf=epf, _prev=previous, _orig=op.origin):
        hit = _uop_simplify(_uop_simplify(f * _ic(_epf) + r * _ic(16) + c).eq(_w))
        if hit is UOp.const(True): return _v
        if _prev is None: raise NotImplementedError(f"{_orig}: uninitialized L1 word read")
        return _uop_simplify(hit.where(_v, _prev(f, r, c)))
      return _memo_fn(read_single)
    strides = []
    for _, bound, k in active:
      if bound.op != "const" or not bound.arg: raise NotImplementedError(f"{op.origin}: dynamic store_l1 loop")
      if k not in w_expr.ranges: raise NotImplementedError(f"{op.origin}: loop-invariant store_l1 overwrite")
      strides.append((_affine_stride(w_expr, k, f"{op.origin}: non-affine store_l1 index"), k, bound.arg))
    base = _uop_simplify(w_expr.substitute({k: _ic(0) for _, k, _ in strides}))
    strides.sort(key=lambda t: t[0])
    def read_loop(f, r, c, _base=base, _strides=tuple(strides), _v=val_u, _epf=epf, _prev=previous, _orig=op.origin):
      rel = _uop_simplify(f * _ic(_epf) + r * _ic(16) + c - _base)
      rem, subs, hit = rel, {}, (_ic(-1) < rel)
      for stride, k, n in reversed(_strides):
        q, rem = _uop_simplify(rem // _ic(stride)), _uop_simplify(rem % _ic(stride))
        hit, subs[k] = hit & (q < _ic(n)), q
      hit, v_at = _uop_simplify(hit & rem.eq(_ic(0))), _uop_simplify(_v.substitute(subs))
      if hit is UOp.const(True): return v_at
      if _prev is None: raise NotImplementedError(f"{_orig}: uninitialized L1 word read")
      return _uop_simplify(hit.where(v_at, _prev(f, r, c)))
    return _memo_fn(read_loop)

  def lift_channel_pop(op: Op, cur_venv: dict, cur_loops: tuple):
    if not (entries := channel_map.get(op.id)): raise NotImplementedError(f"{op.origin}: no matched channel pushes for pop")
    pop_lids = tuple(lid for lid, _ in cur_loops)
    pop_vars, cur_cid, a = tuple(cur_venv["index", lid] for lid in pop_lids), cur_venv[("special", "id")], op.arg
    by_dst: dict[int, list] = defaultdict(list)
    for item in entries: by_dst[item[0]].append(item)
    def build_for_dst(dst_entries: list):
      periods = list(dict.fromkeys([1, *(c for c in (len(a.sources), len(a.targets)) if pop_lids and c > 1)]))
      for P in periods:
        rem_fns, ok = [], True
        for rem in range(P):
          bucket = [e for e in dst_entries if (e[1][-1] % P == rem if P > 1 else True)]
          if not bucket or any(e[2] is not bucket[0][2] for e in bucket): ok = False; break
          push_op, push_lids = bucket[0][2], tuple(lid for lid, _ in bucket[0][4])
          if any(tuple(lid for lid, _ in e[4]) != push_lids for e in bucket): ok = False; break
          coords = [((*e[1][:-1], e[1][-1] // P) if P > 1 else e[1]) for e in bucket]
          src_fit = _fit_affine_int([(c, e[3]) for c, e in zip(coords, bucket)], len(pop_lids))
          push_fits = [_fit_affine_int([(c, e[4][pi][1]) for c, e in zip(coords, bucket)], len(pop_lids)) for pi in range(len(push_lids))]
          if src_fit is None or any(f is None for f in push_fits): ok = False; break
          uvars = (*pop_vars[:-1], _uop_simplify(pop_vars[-1] // _ic(P))) if P > 1 else pop_vars
          pv = _core_venv(_eval_affine(src_fit, uvars), p.grid.rows, cur_venv,
                          {("index", pl): _eval_affine(pf, uvars) for pl, pf in zip(push_lids, push_fits)})
          rem_fns.append((rem, push_op, pv))
        if ok:
          box: list = []
          def pop_periodic(f, r, c, _rfns=tuple(rem_fns), _P=P, _pv=pop_vars, _box=box):
            if not _box: _box.append([(rem, eval_ref_at(pop_p, pop_p.src[0], pv)) for rem, pop_p, pv in _rfns])
            return _box[0][0][1](f, r, c) if _P == 1 else _stack_select(_uop_simplify(_pv[-1] % _ic(_P)), [fn(f, r, c) for _, fn in _box[0]])
          return _memo_fn(pop_periodic)
      if len(dst_entries) <= 64:
        box_lut: list = []
        def pop_lut(f, r, c, _ents=tuple(dst_entries), _pvars=pop_vars, _cv=cur_venv, _box=box_lut):
          if not _box:
            _box.append([(pit, eval_ref_at(pop_p, pop_p.src[0], _core_venv(_ic(sc), p.grid.rows, _cv, {("index", pl): _ic(pvi) for pl, pvi in p_it})))
                         for _, pit, pop_p, sc, p_it in _ents])
          acc = _box[0][-1][1](f, r, c)
          for pit, fn in reversed(_box[0][:-1]):
            cond = UOp.const(True)
            for u, v in zip(_pvars, pit): cond = cond & u.eq(_ic(v))
            acc = _uop_simplify(cond).where(fn(f, r, c), acc)
          return _uop_simplify(acc)
        return _memo_fn(pop_lut)
      raise NotImplementedError(f"{op.origin}: non-affine static channel schedule ({len(dst_entries)} entries)")
    dst_fns = [(cid, build_for_dst(by_dst[cid])) for cid in sorted(by_dst)]
    if len(dst_fns) == 1: return dst_fns[0][1]
    def dispatch_dst(f, r, c, _dfns=tuple(dst_fns), _cid=cur_cid):
      acc = _dfns[-1][1](f, r, c)
      for cid, fn in reversed(_dfns[:-1]): acc = _cid.eq(_ic(cid)).where(fn(f, r, c), acc)
      return _uop_simplify(acc)
    return _memo_fn(dispatch_dst)

  def run(nodes, cur_venv: dict, cur_loops: tuple, cur_guards: tuple, cur_env: dict, yields=()):
    for item in nodes:
      if stopping[0] and captured: break
      tag = item[0]
      if tag == "OP":
        o: Op = item[1]
        if stopping[0] and o.id == stop_at: captured.append(slice_fn(stop_ref, cur_venv, cur_env)); stopping[0] = False; break
        if o.kind == "DMA" and isinstance(o.arg, str):
          if o.arg == "write":
            if capture_write is None and stop_at is None: writes[o.dst[0].id].append(_WriteRecord(o.id, o.dst[0], o.dst[0].offset, o.src[0].faces, cur_loops, cur_guards))
            elif capture_write is not None and o.id == capture_write.op_id: captured.append(slice_fn(o.src[0], cur_venv, cur_env))
          else:
            sfn = slice_fn(o.src[0], cur_venv, cur_env)
            cur_env[o.dst[0].id] = pack_storage(o, sfn, cur_venv, cur_env, cur_loops) if o.arg == "l1_copy" and o.dst[0].id in mutable else sfn
        elif o.kind == "COMM" and o.arg == "exchange": raise NotImplementedError("exchange needs inputs from both cards")
        elif isinstance(o.arg, (Barrier, Push)): pass
        elif isinstance(o.arg, Pop): cur_env[o.dst[0].id] = lift_channel_pop(o, cur_venv, cur_loops)
        elif isinstance(o.arg, Store): cur_env[o.dst[0].id] = store_l1_storage(o, cur_venv, cur_env, cur_loops)
        elif isinstance(o.arg, (RemoteRead, Multicast, Send)):
          if isinstance(o.arg, RemoteRead):
            if o.arg.peer_xy:
              load_l1 = make_load_l1(cur_venv, cur_env)
              rx, ry = (_lift_val(coord, cur_venv, load_l1) for coord in o.arg.peer_xy)
            else:
              phys = _lift_val(o.arg.peer, cur_venv, make_load_l1(cur_venv, cur_env))
              ry, px_raw = _uop_simplify((phys // _ic(64)) - _ic(2)), _uop_simplify(phys % _ic(64))
              rx = _uop_simplify((px_raw < _ic(8)).where(px_raw - _ic(1), px_raw - _ic(3)))
          else: rx, ry = (_lift_val(coord, cur_venv) for coord in (o.arg.from_xy if isinstance(o.arg, Send) else o.arg.root_xy))
          lv = {**cur_venv, ("special", "x"): rx, ("special", "y"): ry, ("special", "id"): _uop_simplify(rx * _ic(p.grid.rows) + ry)}
          cur_env[o.dst[0].id] = slice_fn(o.src[0], lv, cur_env) if o.dma else _memo_fn(lambda f, r, c, _o=o, _lv=lv: eval_ref_at(_o, _o.src[0], _lv)(f, r, c))
        elif isinstance(o.arg, Gather):
          g, (src,), (dst,) = o.arg, o.src, o.dst
          if not all(_is_core_only_val(v) for v in (*g.root_xy, g.at, g.pred)): raise NotImplementedError(f"{o.origin}: dynamic gather routing")
          by_root: dict[tuple[int, int], dict[int, int]] = defaultdict(dict)
          for cid in range(p.cores):
            if _eval_core_only(g.pred, cid, p.grid.rows):
              by_root[(_eval_core_only(g.root_xy[0], cid, p.grid.rows), _eval_core_only(g.root_xy[1], cid, p.grid.rows))][_eval_core_only(g.at, cid, p.grid.rows)] = cid
          if not by_root: raise NotImplementedError("gather has no participating workers")
          roots, cur_rx, cur_ry, sf = sorted(by_root), cur_venv[("special", "x")], cur_venv[("special", "y")], src.faces
          samples = [((tx, ty, sl), by_root[(tx, ty)][sl]) for tx, ty in roots for sl in range(g.count) if sl in by_root[(tx, ty)]]
          if len(samples) == len(roots) * g.count and (fit := _fit_affine_int(samples, 3)) is not None:
            box_g: list = []
            def gather_aff(f, r, c, _o=o, _src=src, _cv=cur_venv, _rx=cur_rx, _ry=cur_ry, _fit=fit, _cnt=g.count, _sf=sf, _box=box_g):
              if not _box:
                svar = _fresh_weak(_cnt)
                _box.append((svar, eval_ref_at(_o, _src, _core_venv(_eval_affine(_fit, (_rx, _ry, svar)), p.grid.rows, _cv))))
              svar, sfn_sym = _box[0]
              return _uop_simplify(sfn_sym(_uop_simplify(f % _ic(_sf)) if _sf > 1 else _ic(0), r, c).substitute({svar: _uop_simplify(f // _ic(_sf)) if _sf > 1 else f}))
            cur_env[dst.id] = _memo_fn(gather_aff)
          else:
            box_lut: list = []
            def gather_lut(f, r, c, _o=o, _src=src, _cv=cur_venv, _rx=cur_rx, _ry=cur_ry, _roots=roots, _br=by_root, _cnt=g.count, _sf=sf, _box=box_lut):
              if not _box:
                _box.append([(tx, ty, [eval_ref_at(_o, _src, _core_venv(_ic(cid), p.grid.rows, _cv))
                                       for cid in (_br[(tx, ty)][sl] for sl in range(_cnt))]) for tx, ty in _roots])
              sl, lf = (_uop_simplify(f // _ic(_sf)), _uop_simplify(f % _ic(_sf))) if _sf > 1 else (f, _ic(0))
              acc = _stack_select(sl, [fn(lf, r, c) for fn in _box[0][-1][2]])
              for tx, ty, sfns in reversed(_box[0][:-1]): acc = (_rx.eq(_ic(tx)) & _ry.eq(_ic(ty))).where(_stack_select(sl, [fn(lf, r, c) for fn in sfns]), acc)
              return _uop_simplify(acc)
            cur_env[dst.id] = _memo_fn(gather_lut)
        elif isinstance(o.arg, UnpackPlan) and not o.src:
          cur_env[o.dst[0].id] = (lambda f, r, c: _fc(1.0)) if o.arg.kind == "ones" else (lambda f, r, c: _fc(0.0))
        elif isinstance(o.arg, WidenPlan) and o.arg.bcast:
          sfn, bc, rw, sf = slice_fn(o.src[0], cur_venv, cur_env), o.arg.bcast, o.arg.row, o.src[0].faces
          cur_env[o.dst[0].id] = _memo_fn(lambda f, r, c, _fn=sfn, _bc=bc, _rw=rw, _sf=sf: _fn(
            _ic(0) if _sf == 1 else f, _ic(_rw) if _bc in (2, 3) else r, _ic(0) if _bc in (1, 3) else c))
        elif isinstance(o.arg, (UnpackPlan, WidenPlan)) or (isinstance(o.arg, SfpuPlan) and o.arg.kind == "copy"):
          sfn = slice_fn(o.src[0], cur_venv, cur_env)
          cur_env[o.dst[0].id] = (lambda f, r, c, _fn=sfn: _fn(f, c, r)) if o.arg.kind == "transpose" else sfn
        elif isinstance(o.arg, SfpuPlan) and o.arg.scalar is not None:
          scalar = _lift_val(o.arg.scalar, cur_venv, make_load_l1(cur_venv, cur_env)).cast(tg_dtypes.int32)
          cur_env[o.dst[0].id] = lambda f, r, c, _v=scalar: _v
        elif isinstance(o.arg, SfpuPlan) and o.arg.bcast is not None:
          sfn, rw, cl = slice_fn(o.src[0], cur_venv, cur_env), o.arg.bcast.row, o.arg.bcast.col
          cur_env[o.dst[0].id] = _memo_fn(lambda f, r, c, _fn=sfn, _rw=rw, _cl=cl: _fn(f, _ic(_rw) if _rw is not None else r, _ic(_cl) if _cl is not None else c))
        elif isinstance(o.arg, SfpuPlan) and o.arg.shuffle is not None:
          sh, sfn, zero = o.arg.shuffle, slice_fn(o.src[0], cur_venv, cur_env), UOp.const(0, _spec_dtype(o.dst[0].dtype))
          if sh.kind in ("swap_adjacent", "rotate_pairs"):
            neg = sh.kind == "rotate_pairs"
            cur_env[o.dst[0].id] = _memo_fn(lambda f, r, c, _s=sfn, _n=neg: _uop_simplify(((c % _ic(2)) < _ic(1)).where(-_s(f, r, (b := (c // _ic(2)) * _ic(2)) + _ic(1)) if _n else _s(f, r, (b := (c // _ic(2)) * _ic(2)) + _ic(1)), _s(f, r, b))))
          elif sh.kind in ("shift_cols", "shift_rows"):
            is_r, lim = sh.kind == "shift_rows", (o.src[0].rows if sh.kind == "shift_rows" else 16)
            def _shift(f, r, c, _s=sfn, _by=sh.by, _lim=lim, _ir=is_r, _z=zero):
              if _by == 0: return _s(f, r, c)
              if abs(_by) >= _lim: return _z
              x = r if _ir else c
              rd = (lambda nv: _s(f, nv, c)) if _ir else (lambda nv: _s(f, r, nv))
              if _by > 0: return _uop_simplify((oob := x < _ic(_by)).where(_z, rd(oob.where(_ic(0), x - _ic(_by)))))
              return _uop_simplify((ok := x < _ic(_lim + _by)).where(rd(ok.where(x - _ic(_by), _ic(_lim - 1))), _z))
            cur_env[o.dst[0].id] = _memo_fn(_shift)
          elif sh.kind == "sort_step":
            def _ss(f, r, c, _s=sfn, _d=sh.by, _sz=sh.size, _desc=sh.descending):
              is_lo, base = ((c // _ic(_d)) % _ic(2)) < _ic(1), (c // _ic(2 * _d)) * _ic(2 * _d) + (c % _ic(_d))
              le, he = _s(f, r, base), _s(f, r, base + _ic(_d))
              lo_v, hi_v = -((-le).maximum(-he)), le.maximum(he)
              if _sz < 16:
                rev = ((c // _ic(_sz)) % _ic(2)).eq(_ic(1))
                return _uop_simplify((is_lo.eq(rev) if _desc else is_lo.ne(rev)).where(lo_v, hi_v))
              return _uop_simplify(is_lo.where(hi_v, lo_v) if _desc else is_lo.where(lo_v, hi_v))
            cur_env[o.dst[0].id] = _memo_fn(_ss)
          elif capture_write is None: opaque.append(f"{o.origin}: unsupported SHUFFLE {sh.kind}")
        elif isinstance(o.arg, SfpuPlan) and o.arg.kind == "stack":
          srcs, fe = [slice_fn(x, cur_venv, cur_env) for x in o.src], o.src[0].faces
          cur_env[o.dst[0].id] = lambda f, r, c, _ss=srcs, _fe=fe: _stack_select(_uop_simplify(f // _ic(_fe)) if _fe > 1 else f, [fn(_uop_simplify(f % _ic(_fe)) if _fe > 1 else _ic(0), r, c) for fn in _ss])
        elif isinstance(o.arg, MatrixPlan):
          pk, bc = o.arg.kind, o.arg.bcast
          fns = [slice_fn(x, cur_venv, cur_env) for x in o.src]
          def _bcast_srcb(fn, sf, _bc=bc):
            if not _bc: return fn
            return lambda f, r, c, _fn=fn, _b=_bc, _sf=sf: _fn(_ic(0) if _sf == 1 else f, _ic(0) if _b in (2, 3) else r, _ic(0) if _b in (1, 3) else c)
          if pk == "mma":
            af = o.src[2].faces
            def mma_fn(f, r, c, _acc=fns[0], _b=fns[1], _a=fns[2], _af=af):
              kk = _fresh_weak(16)
              return _uop_simplify(_acc(f, r, c) + (_b(_uop_simplify(f // _ic(_af)) if _af > 1 else f, r, kk) * _a(_uop_simplify(f % _ic(_af)) if _af > 1 else _ic(0), kk, c)).reduce(kk, arg=(Ops.ADD, 0)))
            cur_env[o.dst[0].id] = mma_fn
          elif pk == "add": cur_env[o.dst[0].id] = lambda f, r, c, _b=_bcast_srcb(fns[0], o.src[0].faces), _a=fns[1]: _b(f, r, c) + _a(f, r, c)
          elif pk == "sub": cur_env[o.dst[0].id] = lambda f, r, c, _a=fns[0], _b=_bcast_srcb(fns[1], o.src[1].faces): _a(f, r, c) - _b(f, r, c)
          elif pk == "mul": cur_env[o.dst[0].id] = lambda f, r, c, _acc=fns[0], _b=_bcast_srcb(fns[1], o.src[1].faces), _a=fns[2]: _uop_simplify(_acc(f, r, c) + _b(f, r, c) * _a(f, r, c))
          elif pk == "gmpool": cur_env[o.dst[0].id] = _memo_fn(lambda f, r, c, _a=fns[2]: _merge_reduce(_a(f, (kr := _fresh_weak(16)), c), kr, Ops.MAX))
          elif pk == "sum_rows": cur_env[o.dst[0].id] = _memo_fn(lambda f, r, c, _a=fns[2]: _merge_reduce(_a(f, (kr := _fresh_weak(16)), c), kr, Ops.ADD))
          elif capture_write is None: opaque.append(f"{o.origin}: unsupported FPU kind {pk}")
        elif isinstance(o.arg, ZeroAccPlan): cur_env[o.dst[0].id] = lambda f, r, c: _fc(0.0)
        elif isinstance(o.arg, SfpuPlan) and o.arg.exprs:
          sfns = [(x, slice_fn(x, cur_venv, cur_env)) for x in o.src]
          for dst, expr in zip(o.dst, o.arg.exprs):
            cur_env[dst.id] = _memo_fn(lambda f, r, c, _sfns=sfns, _expr=expr, _df=dst.faces: _lift_lane(_expr, [fn(_ic(0) if (x.faces == 1 and _df > 1) else f, r, c) for x, fn in _sfns], r, c))
        elif isinstance(o.arg, SfpuPlan) and o.arg.reduce is not None:
          (src,), (dst,), kind = o.src, o.dst, o.arg.reduce.kind
          sfn, rop = slice_fn(src, cur_venv, cur_env), (Ops.MAX if "max" in kind else Ops.ADD)
          if kind in ("row_sum", "row_max"): cur_env[dst.id] = _memo_fn(lambda f, r, c, _s=sfn, _rop=rop: _merge_reduce(_s(f, r, (kc := _fresh_weak(16))), kc, _rop))
          elif kind in ("col_sum", "col_max"): cur_env[dst.id] = _memo_fn(lambda f, r, c, _s=sfn, _rop=rop, _sr=src.rows: _merge_reduce(_s(f, (kr := _fresh_weak(_sr)), c), kr, _rop))
          elif kind in ("sum_all", "max_all"):
            cached: list[UOp] = []
            def all_once(f, r, c, _s=sfn, _rop=rop, _sf=src.faces, _v=src.valid, _id=_fc(float("-inf")) if rop is Ops.MAX else _fc(0.0), _c=cached):
              if not _c:
                kf, kc = _fresh_weak(_sf), _fresh_weak(16)
                v = _s(kf, _ic(0), kc)
                _c.append(_merge_reduce(((kf * _ic(16) + kc) < _ic(_v[1])).where(v, _id) if _v is not None else v, (kf, kc), _rop))
              return _c[0]
            cur_env[dst.id] = all_once
          elif capture_write is None: opaque.append(f"{o.origin}: unsupported REDUCE {kind}")
        elif isinstance(o.arg, PackPlan):
          sfn = slice_fn(o.src[0], cur_venv, cur_env)
          if o.arg.mask is not None:
            mh, mw = o.arg.mask
            nr, nc = o.dst[0].face_grid[-2:]
            fill_u = UOp.const(0, _spec_dtype(o.dst[0].dtype)) if o.dst[0].dtype in (dtypes.i32, dtypes.u32) else _fc(o.arg.fill)
            def _masked(f, r, c, _s=sfn, _mh=mh, _mw=mw, _nr=nr, _nc=nc, _rows=o.src[0].rows, _fill=fill_u):
              fr = _ic(0) if _nr == 1 else _uop_simplify((f // _ic(_nc)) % _ic(_nr))
              fc = _ic(0) if _nc == 1 else _uop_simplify(f % _ic(_nc))
              keep = ((fr * _ic(_rows) + r) < _ic(_mh)) & ((fc * _ic(16) + c) < _ic(_mw))
              return _uop_simplify(keep.where(_s(f, r, c), _fill))
            sfn = _masked
          if o.arg.relu is True: sfn = lambda f, r, c, _s=sfn: _fc(0.0).maximum(_s(f, r, c))
          elif o.arg.relu: sfn = lambda f, r, c, _s=sfn, _t=float(o.arg.relu): Tensor(_s(f, r, c)).clip(0.0, _t).uop
          cur_env[o.dst[0].id] = pack_storage(o, sfn, cur_venv, cur_env, cur_loops, accumulate=o.arg.accumulate) if o.dst[0].id in mutable else sfn
        elif o.kind != "SYNC": raise NotImplementedError(f"{o.origin}: unhandled op {o.kind}")

      elif tag == "RANGE":
        _, rop, body, end_op = item
        r = rop.arg
        if r.test is not None or r.scalars: raise NotImplementedError(f"{rop.origin}: RV32 scalar recurrences are not lifted")
        if stopping[0] and rop.id in stop_scope:
          if rop.src: opaque.append(f"{rop.origin}: collective inside loop-carried fold not yet lifted"); break
          run(body, cur_venv, cur_loops + ((r.opener, r.bound),), cur_guards, dict(cur_env)); break
        if rop.src:
          bound_u, init_fns, snap_env, snap_venv = _lift_val(r.bound, cur_venv, make_load_l1(cur_venv, cur_env)), [slice_fn(x, cur_venv, cur_env) for x in rop.src], dict(cur_env), dict(cur_venv)
          def run_once(k_uop: UOp, arg_fns: list, _body=body, _rop=rop, _r=r, _se=snap_env, _sv=snap_venv, _cl=cur_loops, _cg=cur_guards, _yields=end_op.src):
            return run(_body, {**_sv, ("index", _r.opener): k_uop}, _cl + ((_r.opener, _r.bound),), _cg, {**_se, **{a.id: fn for a, fn in zip(_rop.dst, arg_fns)}}, _yields)
          if bound_u.op is Ops.CONST and bound_u.arg in (0, 1):
            for out_ref, fn in zip(end_op.dst, init_fns if bound_u.arg == 0 else [fn for _, fn in run_once(_ic(0), init_fns)]): cur_env[out_ref.id] = fn
            continue
          k_probe, pf, pr, pc = _fresh_weak(bound_u), _fresh_weak(1000000), _fresh_weak(16), _fresh_weak(16)
          sentinels, reads = tuple(UOp.param(-next(_rid), _spec_dtype(x.dtype), device="NULL") for x in rop.dst), set()
          y_probe = run_once(k_probe, [lambda f, r0, c0, _s=s: (reads.add((f, r0, c0)), _s)[1] for s in sentinels])
          closed = [init_fn for (_, yfn), init_fn, sent in zip(y_probe, init_fns, sentinels)
                    if (fm := _extract_recurrence(_uop_simplify(yfn(pf, pr, pc)), sent, sentinels)) is not None and not (fm[0] == "add_cond" and _cond_is_k_gt_0(fm[1][0], k_probe, bound_u) is None)]
          if len(closed) == len(init_fns) and reads <= {(pf, pr, pc)}:
            for idx, (out_ref, init_fn) in enumerate(zip(end_op.dst, closed)):
              def make_closed(_idx=idx, _init=init_fn, _b=bound_u, _run=run_once, s_all=sentinels):
                def fn(f, rr, cc):
                  kk = _fresh_weak(_b)
                  if (fm := _extract_recurrence(_uop_simplify(_run(kk, [lambda ff, r0, c0, _s=s: _s for s in s_all])[_idx][1](f, rr, cc)), s_all[_idx], s_all)) is None:
                    raise NotImplementedError("nonuniform loop recurrence")
                  if (res := _apply_closed(fm, _init(f, rr, cc), kk, _b)) is None: raise NotImplementedError("unsupported loop predicate")
                  return res
                return fn
              cur_env[out_ref.id] = _memo_fn(make_closed())
          elif (steps := bound_u.arg if bound_u.op is Ops.CONST else r.bound.vmax) <= 64:
            state_fns = list(init_fns)
            for step_i in range(steps):
              updated = [fn for _, fn in run_once(_ic(step_i), state_fns)]
              if bound_u.op is not Ops.CONST and step_i >= r.bound.vmin:
                pred = _ic(step_i) < bound_u
                updated = [_memo_fn(lambda f, r0, c0, _a=a, _b=b, _p=pred: _p.where(_a(f, r0, c0), _b(f, r0, c0))) for a, b in zip(updated, state_fns)]
              state_fns = updated
            for out_ref, fn in zip(end_op.dst, state_fns): cur_env[out_ref.id] = fn
          else:
            if capture_write is None: opaque.append(f"{rop.origin}: non-associative fold with dynamic/large bound {r.bound}")
            for out_ref in end_op.dst: cur_env[out_ref.id] = lambda f, r, c: _fc(0.0)
        else:
          sv, se = dict(cur_venv), dict(cur_env)
          sv.setdefault(("index", r.opener), _fresh_weak(_lift_val(r.bound, cur_venv, make_load_l1(cur_venv, cur_env))))
          run(body, sv, cur_loops + ((r.opener, r.bound),), cur_guards, se)
          for key in mutable:
            if key in se: cur_env[key] = se[key]

      elif tag == "IF":
        _, iop, then_b, else_b, else_op, end_op = item
        if stopping[0] and (iop.id in stop_scope or ~iop.id in stop_scope):
          run(then_b if iop.id in stop_scope else else_b, cur_venv, cur_loops, cur_guards + ((iop.arg.bound, iop.id in stop_scope),), dict(cur_env)); break
        pred_u = _lift_val(iop.arg.bound, cur_venv, make_load_l1(cur_venv, cur_env))
        pcond = _uop_simplify(pred_u.ne(_ic(0)) if pred_u.dtype != tg_dtypes.bool else pred_u)
        then_env, else_env = dict(cur_env), dict(cur_env)
        yt = () if pcond is UOp.const(False) else run(then_b, cur_venv, cur_loops, cur_guards + ((iop.arg.bound, True),), then_env, else_op.src)
        ye = () if pcond is UOp.const(True) else run(else_b, cur_venv, cur_loops, cur_guards + ((iop.arg.bound, False),), else_env, end_op.src)
        join = lambda tfn, efn, pred=pcond: tfn if pred is UOp.const(True) else (efn if pred is UOp.const(False) else _memo_fn(lambda f, r, c: pred.where(tfn(f, r, c), efn(f, r, c))))
        if pcond is UOp.const(True):
          for out_ref, (_, tfn) in zip(end_op.dst, yt, strict=True): cur_env[out_ref.id] = tfn
        elif pcond is UOp.const(False):
          for out_ref, (_, efn) in zip(end_op.dst, ye, strict=True): cur_env[out_ref.id] = efn
        else:
          for out_ref, (_, tfn), (_, efn) in zip(end_op.dst, yt, ye, strict=True): cur_env[out_ref.id] = join(tfn, efn)
        for key in mutable:
          if then_env.get(key) is else_env.get(key): continue
          if key not in then_env or key not in else_env:
            if pcond is UOp.const(True) and key in then_env: cur_env[key] = then_env[key]
            elif pcond is UOp.const(False) and key in else_env: cur_env[key] = else_env[key]
            else: cur_env[key] = lambda f, r, c, _o=iop.origin: (_ for _ in ()).throw(NotImplementedError(f"{_o}: conditional scratch initialization"))
          else: cur_env[key] = join(then_env[key], else_env[key])
    return tuple((x, slice_fn(x, cur_venv, cur_env)) for x in yields)

  run(tree, root_venv, (), (), env)
  stopping[0] = False
  return env, writes, captured

def _make_assumed_input_fn(x: MemRef, slot: int, view_fn):
  lshape = _logical_shape(x)
  t = view_fn(param(slot, lshape, x.dtype))
  if t.shape != lshape: raise ValueError(f"assume[{slot}] returned shape {t.shape}, expected {lshape}")
  u, dt = lower_inline(t), _spec_dtype(x.dtype)
  loop_ranges = {n.arg[1]: n for n in u.toposort() if n.op is Ops.RANGE and n.axis_type is AxisType.LOOP}
  def fn(face: UOp, r: UOp, c: UOp) -> UOp:
    coords = _face_to_logical(x, face, r, c)
    if x.valid is None: return _uop_simplify(u.substitute({loop_ranges[i]: coords[i] for i in range(len(coords)) if i in loop_ranges}))
    *lead, row, col = coords
    gate = (row < _ic(x.valid[0])) & (col < _ic(x.valid[1]))
    safe = (*lead, gate.where(row, _ic(0)), gate.where(col, _ic(0)))
    return gate.where(_uop_simplify(u.substitute({loop_ranges[i]: safe[i] for i in range(len(safe)) if i in loop_ranges})), UOp.const(0, dt))
  return fn

def _lift_kernel(p: KernelProgram, input_fns: tuple | None = None) -> LiftedKernel:
  opaque, written = [], set()
  for op in p.ops:
    if op.kind == "DMA" and op.arg == "write": written.add(op.dst[0].id)
    elif op.dma and op.src[0].id in written: raise NotImplementedError(f"{op.origin}: read following an in-kernel DRAM update")
  tree = _split_regions(p.ops)
  dummy = {("special", "id"): _fresh_weak(p.cores), ("special", "x"): _fresh_weak(p.grid.cols), ("special", "y"): _fresh_weak(p.grid.rows)}
  base_env, write_map, _ = _eval_ir(p, tree, dummy, input_fns, opaque)
  update_map, out_uops, out_shapes, out_dtypes = dict(p.updates), [], [], []
  for out_idx, out in enumerate(p.outputs):
    lshape = _logical_shape(out)
    out_shapes.append(lshape)
    out_dtypes.append(out.dtype)
    loop_ranges = tuple(UOp.range(sz, i, AxisType.LOOP) for i, sz in enumerate(lshape))
    out_face, out_r, out_c = _logical_to_face(out, loop_ranges)
    if out.space == "L1":
      out_uops.append(_uop_simplify(base_env[out.id](out_face, out_r, out_c)))
      continue
    base_in, recs = update_map.get(out_idx), write_map[out.id]
    if not recs:
      if base_in is not None: out_uops.append(_uop_simplify(base_env[p.inputs[base_in].id](out_face, out_r, out_c)))
      else:
        opaque.append(f"output {out} has no writes")
        out_uops.append(_fc(0.0))
      continue
    pieces = []
    for rec in recs:
      if (inv := _invert_write(rec, out, out_face, p.cores, p.grid, is_update=base_in is not None)) is None:
        opaque.append(f"could not invert output write offset {rec.offset} for {out}")
        continue
      solved_venv, local_f, cond = inv
      if cond is UOp.const(False): continue
      for g_val, want_true in rec.guards:
        gu = _lift_val(g_val, solved_venv)
        gc = gu.ne(_ic(0)) if gu.dtype != tg_dtypes.bool else gu
        cond = _uop_simplify(cond & (gc if want_true else gc.logical_not()))
      _, _, cap = _eval_ir(p, tree, solved_venv, input_fns, opaque, capture_write=rec)
      if not cap:
        opaque.append(f"failed to capture write source for {out}")
        continue
      pieces.append((cond, cap[-1](local_f, out_r, out_c)))
    if base_in is not None: acc = base_env[p.inputs[base_in].id](out_face, out_r, out_c)
    else:
      covered = UOp.const(False)
      for cond, _ in pieces: covered = _uop_simplify(covered | cond)
      if covered is not UOp.const(True):
        cov_rngs = [r for r in loop_ranges if r in covered.ranges]
        tot = prod(r.src[0].arg for r in cov_rngs) if all(r.src[0].op is Ops.CONST for r in cov_rngs) else 999999
        if not (tot <= 4096 and all(_const_val(covered.substitute(dict(zip(cov_rngs, [_ic(v) for v in vals])))) is True
                                    for vals in itertools.product(*(range(r.src[0].arg) for r in cov_rngs)))):
          opaque.append(f"cannot prove every face of output {out} is written")
      acc = _fc(0.0, _spec_dtype(out.dtype))
    for cond, val_u in pieces: acc = cond.where(val_u, acc)
    out_uops.append(_uop_simplify(acc))
  if any(r.axis_type is AxisType.WEAK for u in out_uops for r in u.ranges): opaque.append("unresolved worker or loop coordinate in output")
  return LiftedKernel(p.name, p, tuple(out_uops), tuple(out_shapes), tuple(out_dtypes), tuple(opaque))

def lift_kernel(p, *args, input_fns: tuple | None = None, **kwargs) -> LiftedKernel:
  from tinybh.compiler.lower import select
  p = p if isinstance(p, KernelProgram) else p.lower(*args, to="trace", **kwargs)
  if p.stage != "select": p = select(p) if p.stage == "trace" else (select(p.trace) if p.trace is not None else p)
  try: return _lift_kernel(p, input_fns)
  except NotImplementedError as exc:
    return LiftedKernel(p.name, p, tuple(_fc(0.0) for _ in p.outputs), tuple(map(_logical_shape, p.outputs)),
                        tuple(x.dtype for x in p.outputs), (str(exc),))

@dataclass(frozen=True)
class TraceResult:
  kernels: tuple[LiftedKernel, ...]
  math: SpecGraph
  opaque: tuple[str, ...]

def _output_to_face_fn(lk: LiftedKernel, idx: int):
  out_ref, out_uop, lshape = lk.program.outputs[idx], lk.outputs[idx], lk.shapes[idx]
  fresh = tuple(_fresh_weak(sz) for sz in lshape)
  stage_uop = out_uop.substitute(dict(zip((UOp.range(sz, i, AxisType.LOOP) for i, sz in enumerate(lshape)), fresh))).stage(*fresh, arg=StageOpts(device="NULL", removable=True))
  return _memo_fn(lambda face, r, c: stage_uop.index(*_face_to_logical(out_ref, face, r, c)))

def _kernels():
  from tinybh.compiler.dsl import BuiltKernel, Kernel
  return Kernel, BuiltKernel

def _ref_for(b: Buffer, slot: int) -> MemRef:
  tiles, rows, block = split_shape(b.shape) if b.face is None else (b.tiles, b.face[0], b.block)
  return MemRef(-slot - 1, "L1" if b.space is AddrSpace.LOCAL else "DRAM", tiles, b.dtype, rows,
                block=block, valid=b.valid, row_major=b.layout is ROW_MAJOR)

def _mem_key(x):
  if isinstance(x, Buffer): return ("B", id(x)) if x.mem is None else ("M", id(x.mem.card), x.mem.space, id(x.mem.root), x.mem.addr, x.mem.nbytes)
  return ("M", id(x.card), x.space, id(x.root), x.addr, x.nbytes)

def lift_queue(q, *, assume: dict[int, object] | None = None) -> TraceResult:
  execs = [op for op in q.ops if op.kind == "exec"]
  if not execs: raise ValueError("Queue has no kernel launches to lift")
  kernels, buf_exprs, ext_keys = [], {}, []
  def bind_ext(key, ref: MemRef):
    if key in buf_exprs: return
    slot = len(ext_keys)
    ext_keys.append(key)
    buf_exprs[key] = _make_assumed_input_fn(ref, slot, assume[slot]) if (assume and slot in assume) else _make_input_fn(ref, slot)
  for b in getattr(q, "_inputs", ()):
    if isinstance(b, Buffer): bind_ext(_mem_key(b), _ref_for(b, len(ext_keys)))
  out_refs = {}
  for op in execs:
    p0 = op.payload[0]
    if isinstance(p0, KernelProgram):
      p, ins, outs = op.payload
    else:
      p = q._kernels.get(p0.pid)
      if p is None: raise ValueError(f"cannot lift raw program {op.name!r}")
      ins, outs = op.reads, op.writes
    for x, ref in zip(ins, p.inputs, strict=True): bind_ext(_mem_key(x), ref)
    lk = lift_kernel(p, input_fns=tuple(buf_exprs[_mem_key(x)] for x in ins))
    kernels.append(lk)
    for idx, (x, ref) in enumerate(zip(outs, p.outputs, strict=True)):
      k = _mem_key(x)
      buf_exprs[k] = _output_to_face_fn(lk, idx)
      out_refs[k] = ref
  res = getattr(q, "_result", None)
  res_items = (res if isinstance(res, tuple) else (res,)) if res is not None else execs[-1].writes
  final_uops, final_shapes = [], []
  for b in res_items:
    k = _mem_key(b)
    if k not in buf_exprs: raise TypeError(f"Queue returned non-kernel buffer {b!r}")
    ref = _ref_for(b, 0) if isinstance(b, Buffer) else out_refs[k]
    final_shapes.append(ref.shape)
    f, r, c = _logical_to_face(ref, tuple(UOp.range(sz, i, AxisType.LOOP) for i, sz in enumerate(ref.shape)))
    final_uops.append(graph_rewrite(graph_rewrite(buf_exprs[k](f, r, c), pm_push_ranges, bottom_up=True), pm_strip_float_casts + symbolic))
  stages = tuple(dict.fromkeys(x for u in final_uops for x in u.toposort() if x.op is Ops.STAGE))
  return TraceResult(tuple(kernels), SpecGraph(tuple(final_uops), stages, {}, tuple(final_shapes)), tuple(o for lk in kernels for o in lk.opaque))

def trace(fn, *args, grid=P150, to="select", assume: dict[int, object] | None = None, **kwargs) -> TraceResult:
  from tinybh.runtime.graph import CompiledQueue, Queue, jit
  if isinstance(fn, _kernels()):
    p = fn.lower(*args, grid=grid, to=to, **kwargs)
    in_fns = tuple(_make_assumed_input_fn(x, s, assume[s]) if s in assume else _make_input_fn(x, s) for s, x in enumerate(p.inputs)) if assume else None
    lk = lift_kernel(p, input_fns=in_fns)
    return TraceResult((lk,), lk.spec_graph(strip_casts=True), lk.opaque)
  if isinstance(fn, (Queue, CompiledQueue)): return lift_queue(fn, assume=assume)
  if isinstance(fn, jit) and not args and not kwargs and fn.queue is not None: return lift_queue(fn.queue, assume=assume)
  return lift_queue(Queue.capture(fn, *args, grid=grid, stage=to, **kwargs), assume=assume)
