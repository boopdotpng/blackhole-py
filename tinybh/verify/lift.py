"""Lift Stage 2 (`select`) Blackhole IR into pure indexed tinygrad UOps (`SpecGraph`) + precision report.

Zero hardware execution, zero NumPy, zero coupling to `tinybh.runtime` execution paths.
Every Stage 2 op is lifted symbolically in O(1) over K-loops and multi-core grids.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from math import prod

from tinygrad import Ops, PatternMatcher, Tensor, UOp, UPat, dtypes as tg_dtypes, graph_rewrite
from tinygrad.simplify import pm_flatten_range, pm_load_collapse, pm_reduce_simplify, pm_simplify_ranges
from tinygrad.uop.ops import AxisType, StageOpts
from tinygrad.uop.symbolic import symbolic

from tinybh.autogen import cfg
from tinybh.compiler import lregs as lr
from tinybh.compiler.select import InstPlan, fmt
from tinybh.compiler.uop import KernelProgram, MemRef, Op, Val, has_param
from tinybh.dtype import AddrSpace, DType, dtypes as bh_dtypes
from tinybh.runtime.buffer import ROW_MAJOR, Buffer
from tinybh.runtime.grid import P150
from tinybh.verify.tg import (
  SpecGraph,
  _stack_select,
  canonicalize_ranges,
  pm_push_ranges,
  pm_shrink_gated_reduce,
  pm_strip_float_casts,
  to_tg_dtype,
)

_rid = itertools.count(1000)


def _ic(v: int) -> UOp:
  return UOp.const(int(v))


def _fc(v: float, dt=tg_dtypes.float32) -> UOp:
  return UOp.const(float(v), dt)


def _fresh_weak(bound: int | UOp) -> UOp:
  return UOp.range(bound if isinstance(bound, UOp) else int(bound), -next(_rid), AxisType.WEAK)


def _memo_fn(fn):
  cache: dict[tuple[UOp, UOp, UOp], UOp] = {}
  def wrapped(f: UOp, r: UOp, c: UOp) -> UOp:
    key = (f, r, c)
    if (hit := cache.get(key)) is None:
      hit = cache[key] = fn(f, r, c)
    return hit
  return wrapped


def _uop_simplify(u: UOp) -> UOp:
  return graph_rewrite(u, symbolic)


def _merge_reduce(u: UOp, kk: UOp | tuple[UOp, ...], rop: Ops) -> UOp:
  rngs = kk if isinstance(kk, tuple) else (kk,)
  if u.op is Ops.REDUCE and u.arg == (rop, 0):
    return u.src[0].reduce(*rngs, *u.src[1:], arg=(rop, 0))
  return u.reduce(*rngs, arg=(rop, 0))


def _merge_contiguous_reduces(u: UOp) -> UOp | None:
  """Merge `REDUCE(f(r1, *rest), r1: N1, *rest) + REDUCE(f(N1 + r2, *rest), r2: N2, *rest)`."""
  a, b = u.src
  if a.arg == (Ops.ADD, 0) and b.arg == (Ops.ADD, 0) and len(a.src) == len(b.src) >= 2:
    ar, br = a.src[1:], b.src[1:]
    if all(r.op is Ops.RANGE and r.src[0].op is Ops.CONST for r in ar + br):
      if tuple(r.src[0].arg for r in ar[1:]) == tuple(r.src[0].arg for r in br[1:]):
        n1, n2 = ar[0].src[0].arg, br[0].src[0].arg
        for (first, r1, rest1, m1, second, r2, rest2, m2) in (
          (a, ar[0], ar[1:], n1, b, br[0], br[1:], n2),
          (b, br[0], br[1:], n2, a, ar[0], ar[1:], n1),
        ):
          r_tot = _fresh_weak(m1 + m2)
          shared = tuple(_fresh_weak(r.src[0].arg) for r in rest1)
          b1 = _uop_simplify(first.src[0].substitute({r1: r_tot, **dict(zip(rest1, shared))}))
          b2 = _uop_simplify(second.src[0].substitute({r2: r_tot - _ic(m1), **dict(zip(rest2, shared))}))
          if canonicalize_ranges(b1) is canonicalize_ranges(b2):
            return b1.reduce(r_tot, *shared, arg=(Ops.ADD, 0))
  return None


def _fuse_reduce_ranges(u: UOp) -> UOp | None:
  """Canonicalize multi-axis constant-bound REDUCE(body, r0(n0), r1(n1), ...) into one flat WEAK range."""
  if len(u.src) >= 3:
    rngs = u.src[1:]
    if all(r.op is Ops.RANGE and r.axis_type is AxisType.WEAK and r.src[0].op is Ops.CONST for r in rngs):
      dims = [r.src[0].arg for r in rngs]
      flat = _fresh_weak(prod(dims))
      subs = {}
      for i, (r, d) in enumerate(zip(rngs, dims)):
        st = prod(dims[i + 1 :])
        v = flat // _ic(st) if st > 1 else flat
        if i > 0:
          v = v % _ic(d)
        subs[r] = v
      body = _uop_simplify(u.src[0].substitute(subs))
      return body.reduce(flat, arg=u.arg)
  return None


_pm_canonicalize_reduces = PatternMatcher([
  (UPat(Ops.ADD, src=(UPat(Ops.REDUCE), UPat(Ops.REDUCE)), name="u"), _merge_contiguous_reduces),
  (UPat(Ops.REDUCE, name="u"), _fuse_reduce_ranges),
])


def _finalize_uop(u: UOp, *, strip_casts: bool = False) -> UOp:
  u = graph_rewrite(u, pm_push_ranges, bottom_up=True)
  u = graph_rewrite(u, symbolic + pm_reduce_simplify + pm_flatten_range + pm_load_collapse)
  u = graph_rewrite(u.sink(), pm_simplify_ranges + symbolic, init_ctx=dict).src[0]
  u = graph_rewrite(u, pm_shrink_gated_reduce + symbolic)
  u = graph_rewrite(u, _pm_canonicalize_reduces + symbolic)
  if strip_casts:
    u = graph_rewrite(u, pm_strip_float_casts + symbolic)
  return canonicalize_ranges(u)


@dataclass(frozen=True)
class PrecisionNote:
  """One deviation (or notable format transition) from best-case Blackhole precision."""

  kind: str  # "tf32_trunc" | "fidelity" | "approx" | "narrow_pack"
  op_id: int
  origin: str
  message: str
  fidelity: int | None = None
  best_fidelity: int | None = None
  approx: str | None = None
  severity: str = "warn"  # "warn" | "info"


@dataclass(frozen=True)
class LiftedKernel:
  """Stage 2 symbolic lift of one compiled @kernel."""

  name: str
  program: KernelProgram
  outputs: tuple[UOp, ...]
  shapes: tuple[tuple[int, ...], ...]
  dtypes: tuple[DType, ...]
  precision: tuple[PrecisionNote, ...]
  opaque: tuple[str, ...] = ()

  def spec_graph(self, *, strip_casts: bool = False) -> SpecGraph:
    return SpecGraph(tuple(_finalize_uop(u, strip_casts=strip_casts) for u in self.outputs), (), {}, self.shapes)


# ---- Best-case Blackhole precision audit (Stage 2) ----

def audit_precision(p: KernelProgram) -> tuple[PrecisionNote, ...]:
  notes: list[PrecisionNote] = []
  out_ids = {x.id for x in p.outputs}
  dram_write_dtypes: dict[int, set[DType]] = {}
  for o in p.ops:
    if o.kind == "COPY" and o.arg == "write":
      dram_write_dtypes.setdefault(o.src[0].id, set()).add(o.dst[0].dtype)
  for o in p.ops:
    if not isinstance(o.arg, InstPlan):
      continue
    plan = o.arg
    if o.kind == "MOVE" and plan.source is bh_dtypes.f32 and plan.target is bh_dtypes.tf32:
      notes.append(
        PrecisionNote("tf32_trunc", o.id, o.origin, f"f32 -> tf32 truncation unpacking {o.src[0]} into {o.dst[0].space}")
      )
    elif o.kind == "FPU" and plan.kind == "mma":
      b, a = o.src[-2:]
      best, _ = cfg.fidelity_plan(fmt(a.dtype), fmt(b.dtype), exact=False)
      if plan.fidelity is not None and plan.fidelity < best:
        notes.append(
          PrecisionNote(
            "fidelity",
            o.id,
            o.origin,
            f"matmul fidelity={plan.fidelity} < best-case {best} for ({b.dtype.name}, {a.dtype.name})",
            fidelity=plan.fidelity,
            best_fidelity=best,
          )
        )
    elif o.kind == "MAP" and plan.approx:
      for name in plan.approx:
        notes.append(PrecisionNote("approx", o.id, o.origin, f"approximate SFPU op {name!r}", approx=name))
    elif o.kind == "PACK" and plan.source is bh_dtypes.f32 and plan.target is not bh_dtypes.f32:
      dst_id = o.dst[0].id
      is_output_cast = dst_id in out_ids or (dram_write_dtypes.get(dst_id) == {plan.target} and len(o.src) == 1)
      notes.append(
        PrecisionNote(
          "narrow_pack",
          o.id,
          o.origin,
          f"pack narrows f32 -> {plan.target.name}",
          severity="info" if is_output_cast else "warn",
        )
      )
  return tuple(notes)


# ---- Logical <-> Tiled Face coordinate conversions ----

def _logical_shape(x: MemRef) -> tuple[int, ...]:
  if x.row_major:
    return (x.rows, 16 * x.faces)
  if x.valid is not None:
    return (*x.shape[:-2], *x.valid)
  if len(x.shape) >= 2:
    return (*x.shape[:-2], x.shape[-2] * x.rows, x.shape[-1] * 16)
  return (*(x.shape or (1,)), x.rows, 16)


def _decode_face(face: UOp, shape: tuple[int, ...]) -> tuple[UOp, ...]:
  coords = []
  for i, dim in enumerate(shape):
    st = prod(shape[i + 1 :])
    c = face // _ic(st) if st > 1 else face
    if i > 0:
      c = c % _ic(dim)
    coords.append(_uop_simplify(c))
  return tuple(coords)


def _make_input_fn(x: MemRef, slot: int, ext_fn=None):
  if ext_fn is not None:
    return ext_fn
  lshape = _logical_shape(x)
  tg_dt = to_tg_dtype(x.dtype)
  p_uop = UOp.param(slot, tg_dt, lshape, device="NULL")

  def fn(face: UOp, r: UOp, c: UOp) -> UOp:
    if x.row_major:
      val = p_uop.index(r, _uop_simplify(face * _ic(16) + c))
    elif len(x.shape) >= 2:
      tc = _decode_face(face, x.shape)
      row_i = _uop_simplify(tc[-2] * _ic(x.rows) + r)
      col_i = _uop_simplify(tc[-1] * _ic(16) + c)
      if x.valid is not None:
        gate = (row_i < _ic(x.valid[0])) & (col_i < _ic(x.valid[1]))
        val = gate.where(p_uop.index(*tc[:-2], gate.where(row_i, _ic(0)), gate.where(col_i, _ic(0))), UOp.const(0, tg_dt))
      else:
        val = p_uop.index(*tc[:-2], row_i, col_i)
    else:
      val = p_uop.index(face, r, c)
    return val.cast(tg_dtypes.float32) if tg_dtypes.is_float(tg_dt) and tg_dt != tg_dtypes.float32 else val

  return fn


def _logical_to_face(x: MemRef, loop_ranges: tuple[UOp, ...]) -> tuple[UOp, UOp, UOp]:
  if x.row_major:
    r, col = loop_ranges
    return _uop_simplify(col // _ic(16)), r, _uop_simplify(col % _ic(16))
  if len(x.shape) >= 2:
    *lead, row_i, col_i = loop_ranges
    tr, r = _uop_simplify(row_i // _ic(x.rows)), _uop_simplify(row_i % _ic(x.rows))
    tc, c = _uop_simplify(col_i // _ic(16)), _uop_simplify(col_i % _ic(16))
    tcoords = (*lead, tr, tc)
    face = _ic(0)
    for i, dim in enumerate(x.shape):
      st = prod(x.shape[i + 1 :])
      face = face + (tcoords[i] * _ic(st) if st > 1 else tcoords[i])
    return _uop_simplify(face), r, c
  return loop_ranges


# ---- Val -> UOp lifting ----

def _val_key(v: Val):
  return (v.op, id(v.arg) if v.op == "load_l1" else v.arg, tuple(_val_key(s) for s in v.src))


def _lift_val(v: Val, venv: dict, load_fn=None) -> UOp:
  if (hit := venv.get(("val", _val_key(v)))) is not None:
    return hit
  if v.op == "load_l1":
    if load_fn is None:
      raise ValueError(f"cannot lift L1 scalar load {v!r} outside IR evaluator")
    idx_u = _lift_val(v.src[0], venv, load_fn)
    return load_fn(v.arg, idx_u)
  if not v.src:
    if v.op == "const":
      return _ic(v.arg)
    if (v.op, v.arg) in venv:
      return venv[(v.op, v.arg)]
    if v.op == "param":
      return UOp.variable(v.arg[1], v.vmin, v.vmax)
    raise ValueError(f"unbound scalar {v!r}")
  s = [_lift_val(x, venv, load_fn) for x in v.src]
  op = v.op
  if op == "add": return _uop_simplify(s[0] + s[1])
  if op == "sub": return _uop_simplify(s[0] - s[1])
  if op == "mul": return _uop_simplify(s[0] * s[1])
  if op == "div": return _uop_simplify(s[0] // s[1])
  if op == "rem": return _uop_simplify(s[0] % s[1])
  if op == "slt": return _uop_simplify((s[0] < s[1]).cast(tg_dtypes.weakint))
  if op == "eq": return _uop_simplify(s[0].eq(s[1]).cast(tg_dtypes.weakint))
  if op == "ne": return _uop_simplify(s[0].ne(s[1]).cast(tg_dtypes.weakint))
  if op == "and": return _uop_simplify(s[0] & s[1])
  if op == "or": return _uop_simplify(s[0] | s[1])
  if op == "xor": return _uop_simplify(s[0] ^ s[1])
  if op == "sll": return _uop_simplify(s[0] << s[1])
  if op == "sra": return _uop_simplify(s[0] >> s[1])
  if op == "select":
    cond = s[0].ne(_ic(0)) if s[0].dtype != tg_dtypes.bool else s[0]
    return _uop_simplify(cond.where(s[1], s[2]))
  if op == "clamp": return _uop_simplify(s[0].maximum(s[1]).minimum(s[2]))
  raise ValueError(f"unsupported Val op {op!r}")


# ---- LaneExpr -> UOp lifting ----

def _tensor_unary(name: str, u: UOp) -> UOp:
  # Strip `_fast` suffix: mathematical semantics are the exact function (approx is tracked by audit_precision).
  base = name[:-5] if name.endswith("_fast") else name
  t = Tensor(u)
  if base == "exp": return t.exp().uop
  if base == "exp2": return u.exp2()
  if base == "log2": return u.log2()
  if base == "recip": return t.reciprocal().uop
  if base == "sqrt": return u.sqrt()
  if base == "rsqrt": return t.rsqrt().uop
  if base == "sigmoid": return t.sigmoid().uop
  if base == "silu": return t.silu().uop
  if base == "tanh": return t.tanh().uop
  if base == "gelu": return t.gelu().uop
  if base == "neg": return -u
  if base == "abs": return u.abs() if hasattr(u, "abs") else t.abs().uop
  if base == "not": return u.logical_not() if u.dtype == tg_dtypes.bool else ~u
  if base == "trunc": return u.trunc()
  if base in ("round_bf16", "stoch_round"): return u
  raise NotImplementedError(f"cannot lift LaneExpr unary {name!r}")


def _lift_lane(expr: lr.LaneExpr, arg_uops: list[UOp], r: UOp, c: UOp) -> UOp:
  memo: dict[int, UOp] = {}

  def go(u: lr.LaneExpr) -> UOp:
    if (hit := memo.get(id(u))) is not None:
      return hit
    match u:
      case lr.LConst(val, dt):
        res = UOp.const(val, to_tg_dtype(dt))
      case lr.LParam(slot):
        res = arg_uops[slot]
      case lr.LUnary(op, x):
        res = _tensor_unary(op, go(x))
      case lr.LBinary(op, a, b):
        ua, ub = go(a), go(b)
        if op == "add": res = ua + ub
        elif op == "sub": res = ua - ub
        elif op == "mul": res = ua * ub
        elif op == "max": res = ua.maximum(ub)
        elif op == "min": res = ua.minimum(ub)
        elif op == "lt": res = ua < ub
        elif op == "eq": res = ua.eq(ub)
        elif op == "ne": res = ua.ne(ub)
        elif op == "and": res = ua & ub
        elif op == "or": res = ua | ub
        elif op == "xor": res = ua ^ ub
        elif op == "shl": res = ua << ub
        elif op == "shr": res = ua >> ub
        else: raise NotImplementedError(f"cannot lift LaneExpr binary {op!r}")
      case lr.LWhere(cond, t, f):
        uc = go(cond)
        if uc.dtype != tg_dtypes.bool:
          uc = uc.ne(UOp.const(0, uc.dtype))
        res = uc.where(go(t), go(f))
      case lr.LCast(x, dt, bitcast):
        ux, tgt = go(x), to_tg_dtype(dt)
        res = ux.bitcast(tgt) if bitcast else ux.cast(tgt)
      case lr.LSf(op, args):
        if op == "lane": res = _uop_simplify((r % _ic(4)) * _ic(16) + c)
        elif op == "abs": res = Tensor(go(args[0])).abs().uop
        else: raise NotImplementedError(f"cannot lift LaneExpr special {op!r}")
      case _:
        raise NotImplementedError(f"cannot lift LaneExpr node {type(u).__name__}")
    memo[id(u)] = res
    return res

  return go(expr)


# ---- Structured region parsing ----

def _split_regions(ops: tuple[Op, ...] | list[Op]):
  items = []
  i, n = 0, len(ops)
  while i < n:
    o = ops[i]
    if o.kind in ("RANGE", "IF"):
      depth, j, else_idx = 0, i + 1, None
      while j < n:
        if ops[j].kind in ("RANGE", "IF"): depth += 1
        elif ops[j].kind == "ELSE" and depth == 0: else_idx = j
        elif ops[j].kind == "END":
          if depth == 0: break
          depth -= 1
        j += 1
      if o.kind == "RANGE":
        items.append(("RANGE", o, _split_regions(ops[i + 1 : j]), ops[j]))
      elif else_idx is None:
        items.append(("IF", o, _split_regions(ops[i + 1 : j]), [], ops[j]))
      else:
        items.append(("IF", o, _split_regions(ops[i + 1 : else_idx]), _split_regions(ops[else_idx + 1 : j]), ops[j]))
      i = j + 1
    else:
      items.append(("OP", o))
      i += 1
  return items


# ---- Additive / Max recurrence closed-form detection ----

def _extract_recurrence(expr: UOp, sentinel: UOp, all_sentinels: tuple[UOp, ...] = ()):
  """Recognize `sentinel + delta`, `(cond).where(sentinel + delta, delta)`, or `max(sentinel, delta)`.
  Rejects immediately if any OTHER carried sentinel leaks into `expr` (coupled cross-slot fold)."""
  others_sent = tuple(s for s in all_sentinels if s is not sentinel)
  nodes = expr.toposort()
  if others_sent and any(x is s for x in nodes for s in others_sent):
    return None

  def has_sent(u: UOp) -> bool:
    return any(x is sentinel for x in u.toposort())

  if not has_sent(expr):
    return ("overwrite", expr)
  if expr.op is Ops.WHERE:
    cond, t_br, f_br = expr.src
    if not has_sent(f_br):
      sub = _extract_recurrence(t_br, sentinel)
      if sub is not None and sub[0] == "add" and sub[1] is f_br:
        return ("add_cond", (cond, f_br))
    if not has_sent(t_br):
      sub = _extract_recurrence(f_br, sentinel)
      if sub is not None and sub[0] == "add" and sub[1] is t_br:
        return ("add_cond", (cond.logical_not(), t_br))
  terms = []
  def collect_add(u: UOp):
    if u.op is Ops.ADD:
      collect_add(u.src[0]); collect_add(u.src[1])
    else:
      terms.append(u)
  collect_add(expr)
  if sum(1 for t in terms if t is sentinel) == 1 and all(t is sentinel or not has_sent(t) for t in terms):
    others = [t for t in terms if t is not sentinel]
    if not others:
      return None
    delta = others[0]
    for t in others[1:]:
      delta = delta + t
    return ("add", delta)
  if expr.op is Ops.MAX:
    a, b = expr.src
    if a is sentinel and not has_sent(b): return ("max", b)
    if b is sentinel and not has_sent(a): return ("max", a)
  return None


def _eval_const_int(u: UOp) -> int | bool | None:
  if u.op is Ops.CONST:
    return u.arg
  if u.op is Ops.CAST:
    v = _eval_const_int(u.src[0])
    return None if v is None else (bool(v) if u.dtype == tg_dtypes.bool else int(v))
  if len(u.src) == 2:
    a, b = _eval_const_int(u.src[0]), _eval_const_int(u.src[1])
    if a is None or b is None:
      return None
    if u.op is Ops.CMPLT: return a < b
    if u.op is Ops.CMPEQ: return a == b
    if u.op is Ops.CMPNE: return a != b
    if u.op is Ops.AND: return (a and b) if isinstance(a, bool) and isinstance(b, bool) else (int(a) & int(b))
    if u.op is Ops.OR: return (a or b) if isinstance(a, bool) and isinstance(b, bool) else (int(a) | int(b))
    if u.op is Ops.XOR: return (a ^ b) if isinstance(a, bool) and isinstance(b, bool) else (int(a) ^ int(b))
    if u.op is Ops.ADD: return a + b
    if u.op is Ops.SUB: return a - b
    if u.op is Ops.MUL: return a * b
    if u.op is Ops.MOD: return a % b
    if u.op is Ops.DIV: return a // b
  return None


def _cond_is_k_gt_0(cond: UOp, kk: UOp, bound_u: UOp) -> bool | None:
  """Check if `cond` is strictly `(k > 0)`: False at k=0 and True for every k in 1..bound-1.
  Returns True if strictly k>0, False if always True (all k>=0), or None if unsupported (must unroll/reject)."""
  c0 = _eval_const_int(_uop_simplify(cond.substitute({kk: _ic(0)})))
  if c0 is None:
    return None
  if c0:
    if bound_u.op is Ops.CONST and bound_u.arg <= 256:
      for ki in range(1, bound_u.arg):
        if not _eval_const_int(_uop_simplify(cond.substitute({kk: _ic(ki)}))):
          return None
      return False
    return False if not any(x is kk for x in cond.toposort()) else None
  if bound_u.op is Ops.CONST and bound_u.arg <= 256:
    for ki in range(1, bound_u.arg):
      if not _eval_const_int(_uop_simplify(cond.substitute({kk: _ic(ki)}))):
        return None
    return True
  k_pos = _ic(1) + _fresh_weak(_uop_simplify(bound_u - _ic(1)))
  c_pos = _eval_const_int(_uop_simplify(cond.substitute({kk: k_pos})))
  return True if c_pos else None


def _apply_closed(form, init_val: UOp, kk: UOp, bound_u: UOp) -> UOp | None:
  kind, payload = form
  if kind == "add":
    return _uop_simplify(init_val + _merge_reduce(payload, kk, Ops.ADD))
  if kind == "add_cond":
    cond, delta = payload
    mode = _cond_is_k_gt_0(cond, kk, bound_u)
    if mode is True:
      return _uop_simplify(_merge_reduce(delta, kk, Ops.ADD))
    if mode is False:
      return _uop_simplify(init_val + _merge_reduce(delta, kk, Ops.ADD))
    return None
  if kind == "max":
    return _uop_simplify(init_val.maximum(_merge_reduce(payload, kk, Ops.MAX)))
  if kind == "overwrite":
    return _uop_simplify(payload.substitute({kk: _uop_simplify(bound_u - _ic(1))}))
  return None


# ---- Write-offset inversion for multi-core & looped outputs ----

@dataclass(frozen=True)
class _WriteRecord:
  op_id: int
  out: MemRef
  offset: Val
  faces: int
  loops: tuple[tuple[int, Val], ...]
  guards: tuple[tuple[Val, bool], ...]  # (pred, want_true)


def _is_affine_val(v: Val) -> bool:
  if not v.src:
    return v.op == "const" or (v.op == "special" and v.arg == "id") or v.op == "index"
  if v.op in ("add", "sub"):
    return _is_affine_val(v.src[0]) and _is_affine_val(v.src[1])
  if v.op == "mul":
    return (v.src[0].op == "const" and _is_affine_val(v.src[1])) or (v.src[1].op == "const" and _is_affine_val(v.src[0]))
  return False


def _is_core_only_val(v: Val) -> bool:
  return v.op in ("const", "special") or (bool(v.src) and all(_is_core_only_val(s) for s in v.src))


def _eval_core_only(v: Val, cid: int, rows: int) -> int:
  return v.evaluate({("special", "id"): cid, ("special", "x"): cid // rows, ("special", "y"): cid % rows})


def _invert_write(rec: _WriteRecord, full_out: MemRef, out_face: UOp, cores: int, grid, *, is_update: bool = False) -> tuple[dict, UOp, UOp] | None:
  off, lf_size = rec.offset, rec.faces
  base_f = _uop_simplify(out_face // _ic(lf_size)) if lf_size > 1 else out_face
  local_f = _uop_simplify(out_face % _ic(lf_size)) if lf_size > 1 else _ic(0)
  target_off = _uop_simplify(base_f * _ic(lf_size)) if lf_size > 1 else out_face

  def verify(venv: dict) -> bool:
    got = _lift_val(off, venv)
    diff = _uop_simplify(got - target_off)
    return diff.op is Ops.CONST and diff.arg == 0

  def with_grid(cid: UOp, loop_vals: dict[int, UOp]) -> dict:
    venv = {
      ("special", "id"): cid,
      ("special", "x"): _uop_simplify(cid // _ic(grid.rows)),
      ("special", "y"): _uop_simplify(cid % _ic(grid.rows)),
    }
    for lid, lv in loop_vals.items():
      venv[("index", lid)] = lv
    return venv

  core_guards = [(g, w) for g, w in rec.guards if _is_core_only_val(g)]
  c0, step, n_c = 0, 1, cores
  if core_guards:
    valid_cids = [cid for cid in range(cores) if all(bool(_eval_core_only(g, cid, grid.rows)) == w for g, w in core_guards)]
    if not valid_cids:
      return with_grid(_ic(0), {}), _ic(0), UOp.const(False)
    if len(valid_cids) == 1:
      c0, step, n_c = valid_cids[0], 0, 1
    else:
      st = valid_cids[1] - valid_cids[0]
      if all(valid_cids[i] == valid_cids[0] + i * st for i in range(len(valid_cids))):
        c0, step, n_c = valid_cids[0], st, len(valid_cids)

  if off.op == "const" and n_c == 1 and not rec.loops:
    lo, hi = off.arg, off.arg + lf_size
    return with_grid(_ic(c0), {}), _uop_simplify(out_face - _ic(lo)), (out_face >= _ic(lo)) & (out_face < _ic(hi))

  if len(rec.loops) == 1 and full_out.faces % lf_size == 0 and c0 == 0 and step == 1 and n_c == cores:
    lid, _ = rec.loops[0]
    n_tot = full_out.faces // lf_size
    q, rem = divmod(n_tot, cores)
    if rem > 0:
      if q == 0:
        cid, iv = base_f, _ic(0)
        eval_c = lambda f: (f, 0)
      else:
        split = rem * (q + 1)
        in_head = base_f < _ic(split)
        cid = _uop_simplify(in_head.where(base_f // _ic(q + 1), _ic(rem) + (base_f - _ic(split)) // _ic(q)))
        iv = _uop_simplify(in_head.where(base_f % _ic(q + 1), (base_f - _ic(split)) % _ic(q)))
        eval_c = lambda f: (f // (q + 1), f % (q + 1)) if f < split else (rem + (f - split) // q, (f - split) % q)
      venv = with_grid(cid, {lid: iv})
      if verify(venv) or (
        n_tot <= 4096 and all(
          off.evaluate({
            ("special", "id"): (ci := eval_c(f))[0],
            ("special", "x"): ci[0] // grid.rows,
            ("special", "y"): ci[0] % grid.rows,
            ("index", lid): ci[1],
          }) == f * lf_size
          for f in range(n_tot)
        )
      ):
        venv[("val", _val_key(off))] = target_off
        return venv, local_f, UOp.const(True)

  if all(b.op == "const" for _, b in rec.loops):
    dims: list[tuple[tuple, int]] = []
    if n_c > 1:
      dims.append((("_core_k",), n_c))
    for lid, b in rec.loops:
      if b.arg > 1:
        dims.append((("index", lid), b.arg))

    def eval_at(vals: dict[tuple, int]) -> int:
      cid = c0 + step * vals.get(("_core_k",), 0)
      ev = {("special", "id"): cid, ("special", "x"): cid // grid.rows, ("special", "y"): cid % grid.rows}
      for lid, _ in rec.loops:
        ev[("index", lid)] = vals.get(("index", lid), 0)
      if is_update:
        def _collect_params(v):
          if v.op == "param": ev[("param", v.arg)] = 0
          for s in v.src: _collect_params(s)
        _collect_params(off)
      return off.evaluate(ev)

    base = eval_at({})
    active = sorted(
      [(k, b, s) for k, b in dims if b > 1 and (s := eval_at({k: 1}) - base) > 0],
      key=lambda t: -t[2],
    )
    exp_s = lf_size
    radix_ok = True
    for _, b, s in reversed(active):
      if s != exp_s:
        radix_ok = False
        break
      exp_s *= b
    if radix_ok and exp_s == prod(b for _, b, _ in active) * lf_size:
      rel = _uop_simplify(out_face - _ic(base)) if not is_update else out_face
      solved = {k: _uop_simplify((rel // _ic(s)) % _ic(b)) for k, b, s in active}
      cid_u = _uop_simplify(_ic(c0) + _ic(step) * solved[("_core_k",)]) if ("_core_k",) in solved else _ic(c0)
      venv = with_grid(cid_u, {lid: solved.get(("index", lid), _ic(0)) for lid, _ in rec.loops})
      if is_update and has_param(off):
        got = _lift_val(off, venv)
        return venv, local_f, _uop_simplify(got.eq(target_off))
      if _is_affine_val(off) or verify(venv):
        venv[("val", _val_key(off))] = target_off
        cond = UOp.const(True) if base == 0 and exp_s == full_out.faces else (out_face >= _ic(base)) & (out_face < _ic(base + exp_s))
        return venv, local_f, cond
  return None


# ---- Unified Stage 2 symbolic evaluator ----

def _eval_ir(
  p: KernelProgram,
  tree,
  root_venv: dict,
  input_fns,
  opaque: list[str],
  *,
  capture_write: _WriteRecord | None = None,
  stop_at: int | None = None,
  stop_scope: tuple[int, ...] = (),
  stop_ref: MemRef | None = None,
  peer_cache: dict | None = None,
):
  env: dict[int, object] = {
    x.id: _make_input_fn(x, slot, input_fns[slot] if input_fns is not None else None)
    for slot, x in enumerate(p.inputs)
  }
  writes: dict[int, list[_WriteRecord]] = {x.id: [] for x in p.outputs}
  captured: list = []
  stopping = [stop_at is not None]
  if peer_cache is None:
    peer_cache = {}

  def eval_ref_at(op: Op, ref: MemRef, target_venv: dict):
    tv = {k: v for k, v in target_venv.items() if k[0] != "val"}
    ck = (op.id, ref.id, _val_key(ref.offset), ref.pitch, ref.row_pitch, tuple(sorted(tv.items(), key=lambda kv: str(kv[0]))))
    if (hit := peer_cache.get(ck)) is not None:
      return hit
    _, _, cap = _eval_ir(
      p, tree, tv, input_fns, opaque, stop_at=op.id, stop_scope=op.scope, stop_ref=ref, peer_cache=peer_cache
    )
    fn = cap[-1] if cap else (lambda f, r, c: _fc(0.0))
    peer_cache[ck] = fn
    return fn

  def make_load_l1(cur_venv: dict, cur_env: dict):
    def _load_l1(ref: MemRef, idx_u: UOp) -> UOp:
      fn = slice_fn(ref, cur_venv, cur_env)
      epf = ref.rows * 16
      f_i = _uop_simplify(idx_u // _ic(epf)) if ref.faces > 1 else _ic(0)
      rem = _uop_simplify(idx_u % _ic(epf)) if ref.faces > 1 else idx_u
      r_i = _uop_simplify(rem // _ic(16)) if ref.rows > 1 else _ic(0)
      c_i = _uop_simplify(rem % _ic(16))
      return fn(f_i, r_i, c_i).cast(tg_dtypes.weakint)
    return _load_l1

  def slice_fn(x: MemRef, cur_venv: dict, cur_env: dict):
    base_fn = cur_env[x.id]
    off_u = _lift_val(x.offset, cur_venv, make_load_l1(cur_venv, cur_env))
    if x.row_pitch:
      strip = prod(x.shape[1:])
      return lambda f, r, c, _fn=base_fn, _o=off_u, _st=strip, _rp=x.row_pitch: _fn(
        _uop_simplify(_o + (f // _ic(_st)) * _ic(_rp) + (f % _ic(_st))), r, c
      )
    if off_u.op is Ops.CONST and off_u.arg == 0 and x.pitch == 1:
      return base_fn
    return lambda f, r, c, _fn=base_fn, _o=off_u, _p=x.pitch: _fn(_uop_simplify(_o + (f * _ic(_p) if _p != 1 else f)), r, c)

  def try_sliced_fold(body, rop, end_op, bound_u, init_fns, cur_venv, cur_env, cur_loops, cur_guards) -> bool:
    inner_loops, cur = [], body
    while cur:
      ranges = [it for it in cur if it[0] == "RANGE" and not it[1].src]
      if len(ranges) != 1:
        break
      _, r_in, r_body, _ = ranges[0]
      inner_loops.append((r_in, [it for it in cur if it is not ranges[0]]))
      cur = r_body
    yields = [it[1] for it in cur if it[0] == "OP" and it[1].kind == "YIELD"]
    if not inner_loops or len(yields) != 1 or len(yields[0].src) != 1 or len(rop.dst) != 1:
      return False
    y_ref, out_ref = yields[0].src[0], end_op.dst[0]
    if y_ref.faces >= out_ref.faces or y_ref.offset.op == "const":
      return False
    if any(r_in.arg.bound.op != "const" for r_in, _ in inner_loops):
      return False
    l_dims = [(r_in.arg.opener, r_in.arg.bound.arg) for r_in, _ in inner_loops]
    ev = lambda vals: y_ref.offset.evaluate({("index", lid): vals.get(lid, 0) for lid, _ in l_dims})
    base = ev({})
    active = sorted([(lid, b, s) for lid, b in l_dims if (s := ev({lid: 1}) - base) > 0], key=lambda t: -t[2])
    exp_s = y_ref.faces
    for _, b, s in reversed(active):
      if s != exp_s:
        return False
      exp_s *= b
    if base != 0 or exp_s != out_ref.faces:
      return False

    if capture_write is None:
      for it in cur:
        if it[0] == "OP" and it[1].kind == "COPY" and it[1].arg == "write":
          (src,), (wout,) = it[1].src, it[1].dst
          full_loops = cur_loops + ((rop.arg.opener, rop.arg.bound),) + tuple((r_in.arg.opener, r_in.arg.bound) for r_in, _ in inner_loops)
          writes[wout.id].append(_WriteRecord(it[1].id, wout, wout.offset, src.faces, full_loops, cur_guards))

    init_fn, y_faces = init_fns[0], y_ref.faces

    def eval_inner(k_uop: UOp, prev_fn, f: UOp, r: UOp, c: UOp) -> UOp:
      sv = {**cur_venv, ("index", rop.arg.opener): k_uop}
      for lid, b, s in active:
        sv[("index", lid)] = _uop_simplify((f // _ic(s)) % _ic(b))
      lf = _uop_simplify(f % _ic(y_faces)) if y_faces > 1 else _ic(0)
      se = dict(cur_env)
      se[rop.dst[0].id] = prev_fn
      for _, prefix in inner_loops:
        run(prefix, sv, cur_loops, cur_guards, se)
      y = run(cur, sv, cur_loops, cur_guards, se)
      return y[0][1](lf, r, c)

    if bound_u.op is Ops.CONST and bound_u.arg == 1:
      if capture_write is not None and all(("index", lid) in cur_venv for lid, _ in l_dims):
        sv = {**cur_venv, ("index", rop.arg.opener): _ic(0)}
        se = dict(cur_env)
        se[rop.dst[0].id] = init_fn
        for _, prefix in inner_loops:
          run(prefix, sv, cur_loops, cur_guards, se)
        run(cur, sv, cur_loops, cur_guards, se)
      cur_env[out_ref.id] = lambda f, r, c: eval_inner(_ic(0), init_fn, f, r, c)
      return True
    sent = UOp.variable("__sent_l1", 0, 1).cast(tg_dtypes.float32)
    k_p = _fresh_weak(bound_u)
    sample = _uop_simplify(eval_inner(k_p, lambda ff, rr, cc: sent, _fresh_weak(out_ref.faces), _fresh_weak(16), _fresh_weak(16)))
    fm_p = _extract_recurrence(sample, sent, (sent,))
    if fm_p is None or (fm_p[0] == "add_cond" and _cond_is_k_gt_0(fm_p[1][0], k_p, bound_u) is None):
      return False

    def closed_l1(f: UOp, r: UOp, c: UOp) -> UOp:
      kk = _fresh_weak(bound_u)
      s_u = UOp.variable("__sent_l1", 0, 1).cast(tg_dtypes.float32)
      fm = _extract_recurrence(_uop_simplify(eval_inner(kk, lambda ff, rr, cc: s_u, f, r, c)), s_u, (s_u,))
      assert fm is not None
      res = _apply_closed(fm, init_fn(f, r, c), kk, bound_u)
      assert res is not None
      return res

    cur_env[out_ref.id] = _memo_fn(closed_l1)
    return True

  def run(nodes, cur_venv: dict, cur_loops: tuple, cur_guards: tuple, cur_env: dict):
    yielded = None
    for item in nodes:
      if stopping[0] and captured:
        break
      tag = item[0]
      if tag == "OP":
        o: Op = item[1]
        if stopping[0] and o.id == stop_at:
          captured.append(slice_fn(stop_ref, cur_venv, cur_env))
          stopping[0] = False
          break
        if o.kind == "INIT":
          dt = to_tg_dtype(o.dst[0].dtype)
          cur_env[o.dst[0].id] = lambda f, r, c, _dt=dt: UOp.const(0, tg_dtypes.float32 if tg_dtypes.is_float(_dt) else _dt)
        elif o.kind == "COPY":
          if o.arg == "write":
            (src,), (wout,) = o.src, o.dst
            if capture_write is None and stop_at is None:
              writes[wout.id].append(_WriteRecord(o.id, wout, wout.offset, src.faces, cur_loops, cur_guards))
            elif capture_write is not None and o.id == capture_write.op_id:
              captured.append(slice_fn(src, cur_venv, cur_env))
          else:
            (src,), (dst,) = o.src, o.dst
            cur_env[dst.id] = slice_fn(src, cur_venv, cur_env)
        elif o.kind == "BCAST_L1":
          g = o.arg
          (src,), (dst,) = o.src, o.dst
          rx = _uop_simplify(_lift_val(g.root_xy[0], cur_venv))
          ry = _uop_simplify(_lift_val(g.root_xy[1], cur_venv))
          rid = _uop_simplify(rx * _ic(p.grid.rows) + ry)
          lv = {**cur_venv, ("special", "x"): rx, ("special", "y"): ry, ("special", "id"): rid}
          box: list = []
          def bcast_fn(f, r, c, _o=o, _src=src, _lv=lv, _box=box):
            if not _box:
              _box.append(eval_ref_at(_o, _src, _lv))
            return _box[0](f, r, c)
          cur_env[dst.id] = _memo_fn(bcast_fn)
        elif o.kind == "SEND":
          s = o.arg
          (src,), (dst,) = o.src, o.dst
          fx = _uop_simplify(_lift_val(s.from_xy[0], cur_venv))
          fy = _uop_simplify(_lift_val(s.from_xy[1], cur_venv))
          fid = _uop_simplify(fx * _ic(p.grid.rows) + fy)
          sv = {**cur_venv, ("special", "x"): fx, ("special", "y"): fy, ("special", "id"): fid}
          box_s: list = []
          def send_fn(f, r, c, _o=o, _src=src, _sv=sv, _box=box_s):
            if not _box:
              _box.append(eval_ref_at(_o, _src, _sv))
            return _box[0](f, r, c)
          cur_env[dst.id] = _memo_fn(send_fn)
        elif o.kind == "GATHER":
          g = o.arg
          (src,), (dst,) = o.src, o.dst
          cur_rx, cur_ry = cur_venv[("special", "x")], cur_venv[("special", "y")]
          if all(_is_core_only_val(v) for v in (*g.root_xy, g.at, g.pred)):
            by_root: dict[tuple[int, int], dict[int, int]] = {}
            for cid in range(p.cores):
              if _eval_core_only(g.pred, cid, p.grid.rows):
                tx = _eval_core_only(g.root_xy[0], cid, p.grid.rows)
                ty = _eval_core_only(g.root_xy[1], cid, p.grid.rows)
                sl = _eval_core_only(g.at, cid, p.grid.rows)
                by_root.setdefault((tx, ty), {})[sl] = cid
            roots = sorted(by_root)
            r0 = roots[0]
            s0 = by_root[r0][0]
            cs = (by_root[r0][1] - s0) if g.count > 1 else 0
            cx = next(((by_root[(tx, r0[1])][0] - s0) // (tx - r0[0]) for tx, ty in roots if ty == r0[1] and tx != r0[0]), 0)
            cy = next(((by_root[(r0[0], ty)][0] - s0) // (ty - r0[1]) for tx, ty in roots if tx == r0[0] and ty != r0[1]), 0)
            c0 = s0 - cx * r0[0] - cy * r0[1]
            affine_ok = all(
              by_root[(tx, ty)].get(sl) == c0 + cx * tx + cy * ty + cs * sl
              for tx, ty in roots for sl in range(g.count)
            )
            sf = src.faces
            if affine_ok:
              box_g: list = []
              def gather_affine(f, r, c, _o=o, _src=src, _cv=cur_venv, _rx=cur_rx, _ry=cur_ry, _c0=c0, _cx=cx, _cy=cy, _cs=cs, _cnt=g.count, _sf=sf, _box=box_g):
                if not _box:
                  svar = _fresh_weak(_cnt)
                  scid = _uop_simplify(_ic(_c0) + _ic(_cx) * _rx + _ic(_cy) * _ry + _ic(_cs) * svar)
                  sx, sy = _uop_simplify(scid // _ic(p.grid.rows)), _uop_simplify(scid % _ic(p.grid.rows))
                  sv = {**_cv, ("special", "id"): scid, ("special", "x"): sx, ("special", "y"): sy}
                  _box.append((svar, eval_ref_at(_o, _src, sv)))
                svar, sfn_sym = _box[0]
                sl = _uop_simplify(f // _ic(_sf)) if _sf > 1 else f
                lf = _uop_simplify(f % _ic(_sf)) if _sf > 1 else _ic(0)
                return _uop_simplify(sfn_sym(lf, r, c).substitute({svar: sl}))
              cur_env[dst.id] = _memo_fn(gather_affine)
            else:
              box_lut: list = []
              def gather_lut(f, r, c, _o=o, _src=src, _cv=cur_venv, _rx=cur_rx, _ry=cur_ry, _roots=roots, _br=by_root, _cnt=g.count, _sf=sf, _box=box_lut):
                if not _box:
                  _box.append([
                    (tx, ty, [
                      eval_ref_at(_o, _src, {**_cv, ("special", "id"): _ic(cid), ("special", "x"): _ic(cid // p.grid.rows), ("special", "y"): _ic(cid % p.grid.rows)})
                      for cid in (_br[(tx, ty)][sl] for sl in range(_cnt))
                    ])
                    for tx, ty in _roots
                  ])
                rfns = _box[0]
                sl = _uop_simplify(f // _ic(_sf)) if _sf > 1 else f
                lf = _uop_simplify(f % _ic(_sf)) if _sf > 1 else _ic(0)
                acc = _stack_select(sl, [fn(lf, r, c) for fn in rfns[-1][2]])
                for tx, ty, sfns in reversed(rfns[:-1]):
                  cond = _rx.eq(_ic(tx)) & _ry.eq(_ic(ty))
                  acc = cond.where(_stack_select(sl, [fn(lf, r, c) for fn in sfns]), acc)
                return _uop_simplify(acc)
              cur_env[dst.id] = _memo_fn(gather_lut)
          elif capture_write is None and stop_at is None:
            opaque.append(f"{o.origin}: dynamic GATHER routing not yet lifted")
        elif o.kind == "MOVE":
          (src,), (dst,) = o.src, o.dst
          sfn = slice_fn(src, cur_venv, cur_env)
          cur_env[dst.id] = (lambda f, r, c, _fn=sfn: _fn(f, c, r)) if isinstance(o.arg, InstPlan) and o.arg.kind == "transpose" else sfn
        elif o.kind == "BCAST":
          (src,), (dst,) = o.src, o.dst
          sfn = slice_fn(src, cur_venv, cur_env)
          if isinstance(o.arg, InstPlan):
            parts = dict(tok.split("=") for tok in o.arg.kind.split()[1:])
            row = None if parts["row"] == "None" else int(parts["row"])
            col = None if parts["col"] == "None" else int(parts["col"])
          else:
            row, col = o.arg
          cur_env[dst.id] = _memo_fn(lambda f, r, c, _fn=sfn, _rw=row, _cl=col: _fn(f, _ic(_rw) if _rw is not None else r, _ic(_cl) if _cl is not None else c))
        elif o.kind == "STACK":
          srcs, f_each = [slice_fn(x, cur_venv, cur_env) for x in o.src], o.src[0].faces
          cur_env[o.dst[0].id] = lambda f, r, c, _ss=srcs, _fe=f_each: _stack_select(
            _uop_simplify(f // _ic(_fe)) if _fe > 1 else f,
            [fn(_uop_simplify(f % _ic(_fe)) if _fe > 1 else _ic(0), r, c) for fn in _ss],
          )
        elif o.kind == "FPU":
          plan: InstPlan = o.arg
          (dst,) = o.dst
          if plan.kind == "mma":
            acc, b, a = o.src
            acc_fn, b_fn, a_fn, af = slice_fn(acc, cur_venv, cur_env), slice_fn(b, cur_venv, cur_env), slice_fn(a, cur_venv, cur_env), a.faces
            def mma_fn(f, r, c, _acc=acc_fn, _b=b_fn, _a=a_fn, _af=af):
              kk = _fresh_weak(16)
              bf = _uop_simplify(f // _ic(_af)) if _af > 1 else f
              af_i = _uop_simplify(f % _ic(_af)) if _af > 1 else _ic(0)
              return _uop_simplify(_acc(f, r, c) + (_b(bf, r, kk) * _a(af_i, kk, c)).reduce(kk, arg=(Ops.ADD, 0)))
            cur_env[dst.id] = mma_fn
          elif plan.kind == "add":
            b, a = o.src
            b_fn, a_fn = slice_fn(b, cur_venv, cur_env), slice_fn(a, cur_venv, cur_env)
            cur_env[dst.id] = lambda f, r, c, _b=b_fn, _a=a_fn: _b(f, r, c) + _a(f, r, c)
          elif capture_write is None:
            opaque.append(f"{o.origin}: unsupported FPU kind {plan.kind}")
        elif o.kind == "MAP":
          plan: InstPlan = o.arg
          (dst,) = o.dst
          if plan.kind == "zeroacc":
            cur_env[dst.id] = lambda f, r, c: _fc(0.0)
          elif plan.expr is not None:
            sfns, expr, dfaces = [(x, slice_fn(x, cur_venv, cur_env)) for x in o.src], plan.expr, dst.faces
            cur_env[dst.id] = _memo_fn(lambda f, r, c, _sfns=sfns, _expr=expr, _df=dfaces: _lift_lane(
              _expr, [fn(_ic(0) if (x.faces == 1 and _df > 1) else f, r, c) for x, fn in _sfns], r, c
            ))
          elif capture_write is None:
            opaque.append(f"{o.origin}: MAP without LaneExpr ({plan.kind})")
        elif o.kind == "REDUCE":
          plan: InstPlan = o.arg
          (src,), (dst,) = o.src, o.dst
          sfn, kind = slice_fn(src, cur_venv, cur_env), plan.kind
          rop = Ops.MAX if "max" in kind else Ops.ADD
          if kind in ("row_sum", "row_max"):
            cur_env[dst.id] = _memo_fn(lambda f, r, c, _s=sfn, _rop=rop: _merge_reduce(_s(f, r, (kc := _fresh_weak(16))), kc, _rop))
          elif kind in ("col_sum", "col_max"):
            cur_env[dst.id] = _memo_fn(lambda f, r, c, _s=sfn, _rop=rop, _sr=src.rows: _merge_reduce(_s(f, (kr := _fresh_weak(_sr)), c), kr, _rop))
          elif kind in ("sum_all", "max_all"):
            id_val = _fc(float("-inf")) if rop is Ops.MAX else _fc(0.0)
            def all_fn(f, r, c, _s=sfn, _rop=rop, _sf=src.faces, _v=src.valid, _id=id_val):
              kf, kc = _fresh_weak(_sf), _fresh_weak(16)
              val = _s(kf, _ic(0), kc)
              if _v is not None:
                val = ((kf * _ic(16) + kc) < _ic(_v[1])).where(val, _id)
              return _merge_reduce(val, (kf, kc), _rop)
            cached: list[UOp] = []
            def all_once(f, r, c, _a=all_fn, _c=cached):
              if not _c:
                _c.append(_a(_ic(0), _ic(0), _ic(0)))
              return _c[0]
            cur_env[dst.id] = all_once
          elif capture_write is None:
            opaque.append(f"{o.origin}: unsupported REDUCE {kind}")
        elif o.kind == "PACK":
          plan: InstPlan = o.arg
          src, (dst,) = o.src[0], o.dst
          sfn = slice_fn(src, cur_venv, cur_env)
          if plan.relu:
            prev_sfn = sfn
            sfn = lambda f, r, c, _s=prev_sfn: _fc(0.0).maximum(_s(f, r, c))
          dst_off = _lift_val(dst.offset, cur_venv)
          loc = (lambda f, _d=dst_off: _uop_simplify(f - _d)) if not (dst_off.op is Ops.CONST and dst_off.arg == 0) else (lambda f: f)
          if len(o.src) == 2:
            pfn = slice_fn(o.src[1], cur_venv, cur_env)
            acc_pred = _lift_val(plan.accumulate, cur_venv) if plan.accumulate is not None else _ic(1)
            cond = acc_pred.ne(_ic(0)) if acc_pred.dtype != tg_dtypes.bool else acc_pred
            cur_env[dst.id] = lambda f, r, c, _c=cond, _p=pfn, _s=sfn, _l=loc: _uop_simplify(
              _c.where(_p((fl := _l(f)), r, c) + (sv := _s(fl, r, c)), sv)
            )
          else:
            if dst.dtype in (bh_dtypes.i32, bh_dtypes.u32):
              tg_dt = to_tg_dtype(dst.dtype)
              cur_env[dst.id] = lambda f, r, c, _s=sfn, _l=loc, _dt=tg_dt: _s(_l(f), r, c).cast(_dt)
            else:
              cur_env[dst.id] = lambda f, r, c, _s=sfn, _l=loc: _s(_l(f), r, c)
        elif o.kind == "YIELD":
          yielded = tuple((x, slice_fn(x, cur_venv, cur_env)) for x in o.src)
        elif o.kind in ("SYNC", "SIGNAL", "WAIT"):
          pass
        elif capture_write is None:
          opaque.append(f"{o.origin}: unhandled op {o.kind}")

      elif tag == "RANGE":
        _, rop, body, end_op = item
        r = rop.arg
        if stopping[0] and rop.id in stop_scope:
          if rop.src:
            opaque.append(f"{rop.origin}: collective inside loop-carried fold not yet lifted")
            break
          run(body, cur_venv, cur_loops + ((r.opener, r.bound),), cur_guards, dict(cur_env))
          break
        if rop.src:
          bound_u = _lift_val(r.bound, cur_venv)
          init_fns = [slice_fn(x, cur_venv, cur_env) for x in rop.src]

          snap_env, snap_venv = dict(cur_env), dict(cur_venv)
          def run_once(k_uop: UOp, arg_fns: list, _body=body, _rop=rop, _r=r, _se=snap_env, _sv=snap_venv, _cl=cur_loops, _cg=cur_guards):
            sv = {**_sv, ("index", _r.opener): k_uop}
            se = dict(_se)
            for a, fn in zip(_rop.dst, arg_fns):
              se[a.id] = fn
            return run(_body, sv, _cl + ((_r.opener, _r.bound),), _cg, se)

          if bound_u.op is Ops.CONST and bound_u.arg == 0:
            for out_ref, fn in zip(end_op.dst, init_fns):
              cur_env[out_ref.id] = fn
            continue
          if try_sliced_fold(body, rop, end_op, bound_u, init_fns, cur_venv, cur_env, cur_loops, cur_guards):
            continue
          if bound_u.op is Ops.CONST and bound_u.arg == 1:
            for out_ref, (_, fn) in zip(end_op.dst, run_once(_ic(0), init_fns)):
              cur_env[out_ref.id] = fn
            continue

          k_probe = _fresh_weak(bound_u)
          pf, pr, pc = _fresh_weak(1000000), _fresh_weak(16), _fresh_weak(16)
          sentinels = tuple(UOp.variable(f"__sent_{idx}", 0, 1).cast(tg_dtypes.float32) for idx in range(len(rop.dst)))
          y_probe = run_once(k_probe, [lambda f, rr, cc, _s=s: _s for s in sentinels])
          closed = []
          for (_, yfn), init_fn, sent in zip(y_probe, init_fns, sentinels):
            form = _extract_recurrence(_uop_simplify(yfn(pf, pr, pc)), sent, sentinels)
            if form is None or (form[0] == "add_cond" and _cond_is_k_gt_0(form[1][0], k_probe, bound_u) is None):
              closed = None
              break
            closed.append(init_fn)
          if closed is not None:
            for idx, (out_ref, init_fn) in enumerate(zip(end_op.dst, closed)):
              def make_closed(_idx=idx, _init=init_fn, _b=bound_u, _run=run_once, _n=len(rop.dst)):
                def fn(f, rr, cc):
                  kk = _fresh_weak(_b)
                  s_all = tuple(UOp.variable(f"__sent_{j}", 0, 1).cast(tg_dtypes.float32) for j in range(_n))
                  y = _run(kk, [lambda ff, r0, c0, _s=s: _s for s in s_all])
                  fm = _extract_recurrence(_uop_simplify(y[_idx][1](f, rr, cc)), s_all[_idx], s_all)
                  assert fm is not None
                  res = _apply_closed(fm, _init(f, rr, cc), kk, _b)
                  assert res is not None
                  return res
                return fn
              cur_env[out_ref.id] = _memo_fn(make_closed())
          elif bound_u.op is Ops.CONST and bound_u.arg <= 64:
            state_fns = list(init_fns)
            for step_i in range(bound_u.arg):
              state_fns = [fn for _, fn in run_once(_ic(step_i), state_fns)]
            for out_ref, fn in zip(end_op.dst, state_fns):
              cur_env[out_ref.id] = fn
          else:
            if capture_write is None:
              opaque.append(f"{rop.origin}: non-associative fold with dynamic/large bound {r.bound}")
            for out_ref in end_op.dst:
              cur_env[out_ref.id] = lambda f, r, c: _fc(0.0)
        else:
          if capture_write is not None and ("index", r.opener) in cur_venv:
            run(body, cur_venv, cur_loops + ((r.opener, r.bound),), cur_guards, dict(cur_env))
          else:
            sv = {**cur_venv, ("index", r.opener): _fresh_weak(_lift_val(r.bound, cur_venv, make_load_l1(cur_venv, cur_env)))}
            run(body, sv, cur_loops + ((r.opener, r.bound),), cur_guards, dict(cur_env))

      elif tag == "IF":
        _, iop, then_b, else_b, end_op = item
        if stopping[0] and (iop.id in stop_scope or ~iop.id in stop_scope):
          branch = then_b if iop.id in stop_scope else else_b
          run(branch, cur_venv, cur_loops, cur_guards + ((iop.arg.bound, iop.id in stop_scope),), dict(cur_env))
          break
        pred_u = _lift_val(iop.arg.bound, cur_venv, make_load_l1(cur_venv, cur_env))
        pcond = pred_u.ne(_ic(0)) if pred_u.dtype != tg_dtypes.bool else pred_u
        if end_op.dst:
          yt = run(then_b, cur_venv, cur_loops, cur_guards + ((iop.arg.bound, True),), dict(cur_env))
          ye = run(else_b, cur_venv, cur_loops, cur_guards + ((iop.arg.bound, False),), dict(cur_env))
          for out_ref, (_, tfn), (_, efn) in zip(end_op.dst, yt, ye):
            cur_env[out_ref.id] = _memo_fn(lambda f, r, c, _p=pcond, _t=tfn, _e=efn: _p.where(_t(f, r, c), _e(f, r, c)))
        else:
          run(then_b, cur_venv, cur_loops, cur_guards + ((iop.arg.bound, True),), dict(cur_env))
          if else_b:
            run(else_b, cur_venv, cur_loops, cur_guards + ((iop.arg.bound, False),), dict(cur_env))
    return yielded

  run(tree, root_venv, (), (), env)
  stopping[0] = False
  return env, writes, captured


def lift_kernel(p: KernelProgram, input_fns: tuple | None = None) -> LiftedKernel:
  """Lift a Stage 2 (`select`) KernelProgram to symbolic output UOps + precision report."""
  if p.stage == "trace":
    p = p.lower("select")
  precision = audit_precision(p)
  opaque: list[str] = []
  tree = _split_regions(p.ops)
  dummy_venv = {
    ("special", "id"): _fresh_weak(p.cores),
    ("special", "x"): _fresh_weak(p.grid.cols),
    ("special", "y"): _fresh_weak(p.grid.rows),
  }
  base_env, write_map, _ = _eval_ir(p, tree, dummy_venv, input_fns, opaque)

  update_map = dict(p.updates)
  out_uops, out_shapes, out_dtypes = [], [], []
  for out_idx, out in enumerate(p.outputs):
    lshape = _logical_shape(out)
    out_shapes.append(lshape)
    out_dtypes.append(out.dtype)
    loop_ranges = tuple(UOp.range(sz, i, AxisType.LOOP) for i, sz in enumerate(lshape))
    out_face, out_r, out_c = _logical_to_face(out, loop_ranges)

    if out.space == "L1":
      out_uops.append(_uop_simplify(base_env[out.id](out_face, out_r, out_c)))
      continue

    base_in_idx = update_map.get(out_idx)
    recs = write_map[out.id]
    if not recs:
      if base_in_idx is not None:
        out_uops.append(_uop_simplify(base_env[p.inputs[base_in_idx].id](out_face, out_r, out_c)))
        continue
      opaque.append(f"output {out} has no writes")
      out_uops.append(_fc(0.0))
      continue

    pieces: list[tuple[UOp, UOp]] = []
    for rec in recs:
      inv = _invert_write(rec, out, out_face, p.cores, p.grid, is_update=base_in_idx is not None)
      if inv is None:
        opaque.append(f"could not invert output write offset {rec.offset} for {out}")
        continue
      solved_venv, local_f, cond = inv
      for g_val, want_true in rec.guards:
        gu = _lift_val(g_val, solved_venv)
        gc = gu.ne(_ic(0)) if gu.dtype != tg_dtypes.bool else gu
        if not want_true:
          gc = gc.logical_not()
        cond = _uop_simplify(cond & gc)
      _, _, captured = _eval_ir(p, tree, solved_venv, input_fns, opaque, capture_write=rec)
      if not captured:
        opaque.append(f"failed to capture write source for {out}")
        continue
      pieces.append((cond, captured[-1](local_f, out_r, out_c)))

    if not pieces:
      out_uops.append(_uop_simplify(base_env[p.inputs[base_in_idx].id](out_face, out_r, out_c)) if base_in_idx is not None else _fc(0.0))
    elif len(pieces) == 1 and pieces[0][0].op is Ops.CONST and pieces[0][0].arg is True:
      out_uops.append(_uop_simplify(pieces[0][1]))
    else:
      if base_in_idx is not None:
        acc = base_env[p.inputs[base_in_idx].id](out_face, out_r, out_c)
        for cond, val_u in reversed(pieces):
          acc = cond.where(val_u, acc)
      else:
        acc = pieces[-1][1]
        for cond, val_u in reversed(pieces[:-1]):
          acc = cond.where(val_u, acc)
      out_uops.append(_uop_simplify(acc))

  return LiftedKernel(p.name, p, tuple(out_uops), tuple(out_shapes), tuple(out_dtypes), precision, tuple(opaque))


# ---- Multi-kernel offline tracing (`trace()`) ----

@dataclass(frozen=True)
class TraceResult:
  """Result of offline `trace(fn, *args, grid=P150)` across 1 or many @kernels."""

  kernels: tuple[LiftedKernel, ...]
  math: SpecGraph
  precision: tuple[PrecisionNote, ...]
  opaque: tuple[str, ...]

  def summary(self) -> str:
    lines = [f"TraceResult: {len(self.kernels)} kernel(s), outputs={self.math.shapes}"]
    for lk in self.kernels:
      lines.append(f"  {lk.name}: cores={lk.program.cores}, outputs={lk.shapes}, notes={len(lk.precision)}")
    for n in self.precision:
      lines.append(f"  [{n.severity}] {n.kind} ({n.origin}): {n.message}")
    for o in self.opaque:
      lines.append(f"  [OPAQUE] {o}")
    return "\n".join(lines)


def _output_to_face_fn(lk: LiftedKernel, idx: int):
  out_ref, out_uop, lshape = lk.program.outputs[idx], lk.outputs[idx], lk.shapes[idx]
  loop_ranges = tuple(UOp.range(sz, i, AxisType.LOOP) for i, sz in enumerate(lshape))
  # Wrap each kernel output as a pure Ops.STAGE boundary: inline_output flattens it for exact EQUAL,
  # while probe=True memoizes each kernel's output once in O(sum kernel sizes) instead of O(product)!
  fresh = tuple(_fresh_weak(sz) for sz in lshape)
  stage_uop = out_uop.substitute(dict(zip(loop_ranges, fresh))).stage(*fresh, arg=StageOpts(device="NULL", removable=True))

  def fn(face: UOp, r: UOp, c: UOp) -> UOp:
    if out_ref.row_major:
      coords = (r, _uop_simplify(face * _ic(16) + c))
    elif len(out_ref.shape) >= 2:
      tc = _decode_face(face, out_ref.shape)
      coords = (*tc[:-2], _uop_simplify(tc[-2] * _ic(out_ref.rows) + r), _uop_simplify(tc[-1] * _ic(16) + c))
    else:
      coords = (face, r, c)
    return stage_uop.index(*coords)

  return _memo_fn(fn)


def _symbolic_buf_for(x: MemRef) -> Buffer:
  if x.row_major:
    return Buffer((x.rows, 16 * x.faces), x.dtype, layout=ROW_MAJOR, space=AddrSpace.LOCAL)
  return Buffer(
    x.shape or (1,),
    x.dtype,
    face=x.rows,
    valid=x.valid,
    space=AddrSpace.LOCAL if x.space == "L1" else AddrSpace.GLOBAL,
  )


def trace(fn, *args, grid=P150, to="select", **kwargs) -> TraceResult:
  """Trace a standalone @kernel, @jit function, or multi-kernel Python function offline into a SpecGraph + precision report."""
  from tinybh.compiler.dsl import Kernel, _trace_hook

  if isinstance(fn, Kernel):
    p = fn.lower(*args, grid=grid, to=to, **kwargs)
    lk = lift_kernel(p)
    return TraceResult((lk,), lk.spec_graph(strip_casts=True), lk.precision, lk.opaque)

  fn = getattr(fn, "__wrapped__", fn)
  kernels: list[LiftedKernel] = []
  buf_exprs: dict[int, object] = {}

  def _ref_for(b: Buffer, slot: int) -> MemRef:
    return MemRef(
      -slot - 1,
      "L1" if b.space is AddrSpace.LOCAL else "DRAM",
      b.shape,
      b.dtype,
      16 if b.face is None else b.face[0],
      valid=b.valid,
      row_major=b.layout is ROW_MAJOR,
    )

  slot = 0
  for a in args:
    if isinstance(a, Buffer):
      buf_exprs[id(a)] = _make_input_fn(_ref_for(a, slot), slot)
      slot += 1

  def _on_call(kernel_obj: Kernel, cargs, ckwargs):
    p = kernel_obj.lower(*cargs, grid=grid, to=to, **ckwargs)
    bound = kernel_obj.sig.bind(*cargs, **ckwargs)
    bound.apply_defaults()
    ins = [s for s in bound.arguments.values() if isinstance(s, Buffer)]
    input_fns = tuple(buf_exprs.get(id(b)) for b in ins)
    lk = lift_kernel(p, input_fns=input_fns)
    kernels.append(lk)
    out_bufs = []
    for idx, x in enumerate(p.outputs):
      b = _symbolic_buf_for(x)
      buf_exprs[id(b)] = _output_to_face_fn(lk, idx)
      out_bufs.append(b)
    return out_bufs[0] if len(out_bufs) == 1 else tuple(out_bufs)

  token = _trace_hook.set(_on_call)
  try:
    res = fn(*args, **kwargs)
  finally:
    _trace_hook.reset(token)

  out_bufs = res if isinstance(res, tuple) else (res,)
  if not kernels:
    raise ValueError("trace() observed no @kernel launches")

  final_uops, final_shapes = [], []
  for b in out_bufs:
    if not isinstance(b, Buffer) or id(b) not in buf_exprs:
      raise TypeError(f"traced function returned non-kernel buffer {b!r}")
    lshape = b.logical_shape
    final_shapes.append(lshape)
    loop_ranges = tuple(UOp.range(sz, i, AxisType.LOOP) for i, sz in enumerate(lshape))
    f, r, c = _logical_to_face(_ref_for(b, 0), loop_ranges)
    # Keep kernel-output STAGE boundaries intact for O(N) staged probing; inline_output flattens them for EQUAL!
    u = graph_rewrite(buf_exprs[id(b)](f, r, c), pm_push_ranges, bottom_up=True)
    u = graph_rewrite(u, pm_strip_float_casts + symbolic)
    final_uops.append(u)

  stages = tuple(dict.fromkeys(x for u in final_uops for x in u.toposort() if x.op is Ops.STAGE))
  spec = SpecGraph(tuple(final_uops), stages, {}, tuple(final_shapes))
  return TraceResult(
    tuple(kernels),
    spec,
    tuple(n for lk in kernels for n in lk.precision),
    tuple(o for lk in kernels for o in lk.opaque),
  )
