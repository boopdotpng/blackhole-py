"""Lift Stage 2 (`select`) Blackhole IR into pure indexed tinygrad UOps (`SpecGraph`) + precision report.

Associative K-loops and tiled outputs are lifted symbolically without hardware execution.
"""

from __future__ import annotations

import itertools
from collections import Counter
from dataclasses import dataclass, replace
from math import prod

from tinygrad import Ops, PatternMatcher, Tensor, UOp, UPat, dtypes as tg_dtypes, graph_rewrite
from tinygrad.simplify import pm_flatten_range, pm_load_collapse, pm_reduce_simplify, pm_simplify_ranges
from tinygrad.uop.ops import AxisType, StageOpts
from tinygrad.uop.symbolic import symbolic

from tinybh.compiler import sfpu as lr
from tinybh.compiler.lower import MatrixPlan, PackPlan, SfpuPlan, UnpackPlan, WidenPlan, ZeroAccPlan
from tinybh.compiler.ir import (
  Barrier, Gather, KernelProgram, MemRef, Multicast, Op, Pop, Port, ProgramIndex, Push, RemoteRead, Send, Shuffle, Store,
  Val, has_param, load_refs, node, opener_of, val,
)
from tinybh.precision import GraphReport, KernelReport, analyze_kernel
from tinybh.dtype import AddrSpace, DType, dtypes as bh_dtypes
from tinybh.runtime.buffer import ROW_MAJOR, Buffer
from tinybh.runtime.grid import P150
from tinybh.verify.tg import (
  SpecGraph,
  _stack_select,
  canonicalize_ranges,
  lower_inline,
  param,
  pm_push_ranges,
  pm_shrink_gated_reduce,
  _spec_dtype,
)

_rid = itertools.count(1000)

pm_strip_float_casts = PatternMatcher([
  (UPat(Ops.CAST, name="c"), lambda c: c.src[0] if tg_dtypes.is_float(c.dtype) and tg_dtypes.is_float(c.src[0].dtype) else None),
])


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
class LiftedKernel:
  """Stage 2 symbolic lift of one compiled @kernel."""

  name: str
  program: KernelProgram
  outputs: tuple[UOp, ...]
  shapes: tuple[tuple[int, ...], ...]
  dtypes: tuple[DType, ...]
  precision: KernelReport
  opaque: tuple[str, ...] = ()

  def spec_graph(self, *, strip_casts: bool = False) -> SpecGraph:
    return SpecGraph(tuple(_finalize_uop(u, strip_casts=strip_casts) for u in self.outputs), (), {}, self.shapes)


# ---- Logical <-> Tiled Face coordinate conversions ----

def _logical_shape(x: MemRef) -> tuple[int, ...]:
  return (x.rows, 16 * x.faces) if x.row_major else x.shape


def _face_grid(x: MemRef) -> tuple[int, ...]:
  # Block dimensions are logical elements. Storage omits unit face axes.
  if x.row_major: return (1, x.faces)
  if x.valid is not None: return x.tiles
  *prefix, h, w = x.shape
  return (*prefix, h // x.rows, w // 16)


def _face_to_logical(x: MemRef, face: UOp, r: UOp, c: UOp) -> tuple[UOp, ...]:
  coords = []
  for size in reversed(_face_grid(x)):
    coords.append(_uop_simplify(face % _ic(size)))
    face = _uop_simplify(face // _ic(size))
  tc, tr, *lead = coords
  return (*reversed(lead), _uop_simplify(tr * _ic(x.rows) + r), _uop_simplify(tc * _ic(16) + c))


def _make_input_fn(x: MemRef, slot: int, ext_fn=None):
  if ext_fn is not None: return ext_fn
  dt = _spec_dtype(x.dtype)
  buf = UOp.param(slot, dt, _logical_shape(x), device="NULL")

  def fn(face: UOp, r: UOp, c: UOp) -> UOp:
    coords = _face_to_logical(x, face, r, c)
    if x.valid is None: return buf.index(*coords)
    *lead, row, col = coords
    gate = (row < _ic(x.valid[0])) & (col < _ic(x.valid[1]))
    return gate.where(buf.index(*lead, gate.where(row, _ic(0)), gate.where(col, _ic(0))), UOp.const(0, dt))

  return fn


def _logical_to_face(x: MemRef, loop_ranges: tuple[UOp, ...]) -> tuple[UOp, UOp, UOp]:
  *lead, row, col = loop_ranges
  face = _ic(0)
  for size, i in zip(_face_grid(x), (*lead, row // _ic(x.rows), col // _ic(16)), strict=True):
    face = face * _ic(size) + i
  return _uop_simplify(face), _uop_simplify(row % _ic(x.rows)), _uop_simplify(col % _ic(16))


# ---- Val -> UOp lifting ----

def _val_key(v: Val):
  return (v.op, id(v.arg) if v.op == "load_l1" else v.arg, tuple(_val_key(s) for s in v.src))


def _lift_val(v: Val, venv: dict, load_fn=None) -> UOp:
  if (hit := venv.get(("val", _val_key(v)))) is not None:
    return hit
  if v.op == "load_l1":
    if load_fn is None:
      raise NotImplementedError(f"cannot lift L1 scalar load {v!r} outside IR evaluator")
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
  # Strip `_fast` suffix: mathematical semantics are the exact function (approx is tracked by tinybh.precision).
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
        res = UOp.const(val, _spec_dtype(dt))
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
        ux, tgt = go(x), _spec_dtype(dt)
        res = ux.bitcast(tgt) if bitcast else ux.cast(tgt)
      case lr.LSf(op, args):
        if op == "lane": res = _uop_simplify((r % _ic(4)) * _ic(16) + c)
        elif op == "lane_row": res = r.cast(tg_dtypes.int32)
        elif op == "lane_col": res = c.cast(tg_dtypes.int32)
        elif op == "abs": res = Tensor(go(args[0])).abs().uop
        else: raise NotImplementedError(f"cannot lift LaneExpr special {op!r}")
      case _:
        raise NotImplementedError(f"cannot lift LaneExpr node {type(u).__name__}")
    memo[id(u)] = res
    return res

  return go(expr)


# ---- Structured region parsing ----

def _split_regions(ops: tuple[Op, ...] | list[Op]):
  index = ProgramIndex(ops)
  branches = {o.arg.opener: i for i, o in enumerate(ops) if o.kind == "ELSE"}

  def parse(i, stop):
    items = []
    while i < stop:
      o = ops[i]
      if o.kind in ("RANGE", "IF"):
        end = index.ends[o.id]
        if o.kind == "RANGE":
          items.append(("RANGE", o, parse(i + 1, end), ops[end]))
        else:
          mid = branches.get(o.id, end)
          items.append(("IF", o, parse(i + 1, mid), parse(mid + 1, end), ops[mid], ops[end]))
        i = end + 1
      else:
        items.append(("OP", o))
        i += 1
    return items

  return parse(0, len(ops))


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
      collect_add(u.src[0])
      collect_add(u.src[1])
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
  return v.op in ("const", "special") or (v.op != "load_l1" and bool(v.src) and all(_is_core_only_val(s) for s in v.src))


def _eval_core_only(v: Val, cid: int, rows: int) -> int:
  return v.evaluate({("special", "id"): cid, ("special", "x"): cid // rows, ("special", "y"): cid % rows})


def _invert_write(rec: _WriteRecord, full_out: MemRef, out_face: UOp, cores: int, grid, *, is_update: bool = False) -> tuple[dict, UOp, UOp] | None:
  if rec.out.row_pitch:
    # A pitched write is an implicit loop over contiguous rows of the source.
    rows = rec.out.tiles[0]
    row = node("index", (), rec.op_id, 0, rows - 1)
    strip = replace(rec, out=replace(rec.out, row_pitch=0), faces=rec.faces // rows,
                    offset=rec.offset + row * rec.out.row_pitch, loops=(*rec.loops, (rec.op_id, val(rows))))
    inv = _invert_write(strip, full_out, out_face, cores, grid, is_update=is_update)
    if inv is None: return None
    env, face, cond = inv
    return env, _uop_simplify(env["index", rec.op_id] * _ic(strip.faces) + face), cond
  off, lf_size = rec.offset, rec.faces
  # A scatter can hit the same face repeatedly. Its inverse depends on the loaded data.
  if load_refs(off):
    raise NotImplementedError(f"cannot invert load_l1-dependent write offset for {full_out}")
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
    lid, bound = rec.loops[0]
    n_tot = full_out.faces // lf_size
    q, rem = divmod(n_tot, cores)
    if rem > 0 and _is_core_only_val(bound) and all(
      _eval_core_only(bound, cid, grid.rows) == q + (cid < rem) for cid in range(cores)
    ):
      if q == 0:
        cid, iv = base_f, _ic(0)
        def eval_c(f): return f, 0
      else:
        split = rem * (q + 1)
        in_head = base_f < _ic(split)
        cid = _uop_simplify(in_head.where(base_f // _ic(q + 1), _ic(rem) + (base_f - _ic(split)) // _ic(q)))
        iv = _uop_simplify(in_head.where(base_f % _ic(q + 1), (base_f - _ic(split)) % _ic(q)))
        def eval_c(f): return (f // (q + 1), f % (q + 1)) if f < split else (rem + (f - split) // q, (f - split) % q)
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
    if len(active) != len(dims): return None
    exp_s = lf_size
    gap_window: tuple[int, int] | None = None  # (outer_stride, inner_span)
    radix_ok = True
    for _, b, s in reversed(active):
      if s == exp_s:
        exp_s *= b
      elif gap_window is None and s > exp_s and s % lf_size == 0:
        gap_window = (s, exp_s)
        exp_s = s * b
      else:
        radix_ok = False
        break
    if radix_ok:
      rel = _uop_simplify(out_face - _ic(base))
      solved = {
        k: _uop_simplify((((rel % _ic(gap_window[0])) if (gap_window and s < gap_window[0]) else rel) // _ic(s)) % _ic(b))
        for k, b, s in active
      }
      cid_u = _uop_simplify(_ic(c0) + _ic(step) * solved[("_core_k",)]) if ("_core_k",) in solved else _ic(c0)
      venv = with_grid(cid_u, {lid: solved.get(("index", lid), _ic(0)) for lid, _ in rec.loops})
      if gap_window is not None:
        g_stride, g_span = gap_window
        in_window = (rel % _ic(g_stride)) < _ic(g_span)
        range_ok = (out_face >= _ic(base)) & (out_face < _ic(base + exp_s))
        if _is_affine_val(off):
          return venv, _uop_simplify(rel % _ic(lf_size)), _uop_simplify(range_ok & in_window)
      elif is_update and has_param(off):
        got = _lift_val(off, venv)
        return venv, local_f, _uop_simplify(got.eq(target_off))
      elif _is_affine_val(off) or verify(venv):
        venv[("val", _val_key(off))] = target_off
        cond = UOp.const(True) if base == 0 and exp_s == full_out.faces else (out_face >= _ic(base)) & (out_face < _ic(base + exp_s))
        return venv, _uop_simplify(rel % _ic(lf_size)), cond
  return None


# ---- Unified Stage 2 symbolic evaluator ----

def _build_channel_map(p: KernelProgram) -> dict[int, list[tuple[int, tuple[int, ...], Op, int, tuple[tuple[int, int], ...]]]]:
  """Pair every static channel Pop event with its matching Push event (same FIFO order as lower._check_channels)."""
  if not any(isinstance(o.arg, Pop) for o in p.ops):
    return {}
  from collections import defaultdict
  events = [o for o in p.ops if isinstance(o.arg, Port)]
  needed = {o.id for o in events} | {opener_of(k) for o in events for k in o.scope}
  code: dict[tuple[int, ...], list[Op]] = defaultdict(list)
  for o in p.ops:
    if o.id in needed:
      code[o.scope].append(o)

  pushes: dict[tuple[int, int, int], list[tuple[Op, int, tuple[tuple[int, int], ...]]]] = defaultdict(list)
  pops: dict[tuple[int, int, int], list[tuple[Op, int, tuple[tuple[int, int], ...]]]] = defaultdict(list)

  def walk(cid: int, env: dict, scope: tuple[int, ...], iters: tuple[tuple[int, int], ...]):
    for o in code.get(scope, ()):
      a = o.arg
      if o.kind == "RANGE":
        for i in range(a.bound.evaluate(env)):
          env["index", o.id] = i
          walk(cid, env, (*scope, o.id), (*iters, (o.id, i)))
      elif o.kind == "IF":
        walk(cid, env, (*scope, o.id if a.bound.evaluate(env) else ~o.id), iters)
      elif isinstance(a, Port):
        peer = a.peer.evaluate(env)
        ring = a.buffers(o)[0]
        if isinstance(a, Push):
          pushes[(ring.id, cid, peer)].append((o, cid, iters))
        else:
          pops[(ring.id, peer, cid)].append((o, cid, iters))

  for cid in range(p.cores):
    cx, cy = divmod(cid, p.grid.rows)
    walk(cid, {("special", "id"): cid, ("special", "x"): cx, ("special", "y"): cy}, (), ())

  by_pop: dict[int, list[tuple[int, tuple[int, ...], Op, int, tuple[tuple[int, int], ...]]]] = defaultdict(list)
  for link, pop_list in pops.items():
    push_list = pushes.get(link, ())
    if len(push_list) != len(pop_list):
      raise NotImplementedError(f"channel link {link}: push/pop count mismatch ({len(push_list)} vs {len(pop_list)})")
    for (pop_op, dst_cid, pop_iters), (push_op, src_cid, push_iters) in zip(pop_list, push_list):
      by_pop[pop_op.id].append((dst_cid, tuple(v for _, v in pop_iters), push_op, src_cid, push_iters))
  return dict(by_pop)


def _fit_affine_int(samples: list[tuple[tuple[int, ...], int]], dim: int) -> tuple[int, tuple[int, ...]] | None:
  """Fit y = c0 + sum_j cj * x_j over integer coordinate tuples, returning (c0, (c1, ...)) if exact for all samples."""
  if not samples:
    return None
  # Check constant first.
  y0 = samples[0][1]
  if all(y == y0 for _, y in samples):
    return y0, (0,) * dim
  if dim == 0:
    return None
  by_x = dict(samples)
  origin = samples[0][0]
  # Estimate per-axis slopes from pairs that differ only in axis j.
  coeffs = []
  for j in range(dim):
    slope = None
    for x, y in samples:
      for x2, y2 in samples:
        if x[j] != x2[j] and all(x[k] == x2[k] for k in range(dim) if k != j):
          dy, dx = y2 - y, x2[j] - x[j]
          if dy % dx != 0:
            return None
          slope = dy // dx
          break
      if slope is not None:
        break
    coeffs.append(0 if slope is None else slope)
  c0 = samples[0][1] - sum(c * v for c, v in zip(coeffs, origin))
  if all(y == c0 + sum(c * v for c, v in zip(coeffs, x)) for x, y in by_x.items()):
    return c0, tuple(coeffs)
  return None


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
  channel_map: dict | None = None,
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
  if channel_map is None:
    channel_map = _build_channel_map(p)

  def eval_ref_at(op: Op, ref: MemRef, target_venv: dict):
    tv = {k: v for k, v in target_venv.items() if k[0] != "val"}
    ck = (op.id, ref.id, _val_key(ref.offset), ref.pitch, ref.row_pitch, tuple(sorted(tv.items(), key=lambda kv: str(kv[0]))))
    if (hit := peer_cache.get(ck)) is not None:
      return hit
    _, _, cap = _eval_ir(
      p, tree, tv, input_fns, opaque, stop_at=op.id, stop_scope=op.scope, stop_ref=ref,
      peer_cache=peer_cache, channel_map=channel_map,
    )
    if not cap: raise NotImplementedError(f"{op.origin}: cannot lift peer value")
    fn = cap[-1]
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
      strip = prod(x.tiles[1:])
      return lambda f, r, c, _fn=base_fn, _o=off_u, _st=strip, _rp=x.row_pitch: _fn(
        _uop_simplify(_o + (f // _ic(_st)) * _ic(_rp) + (f % _ic(_st))), r, c
      )
    if off_u.op is Ops.CONST and off_u.arg == 0 and x.pitch == 1:
      return base_fn
    return lambda f, r, c, _fn=base_fn, _o=off_u, _p=x.pitch: _fn(_uop_simplify(_o + (f * _ic(_p) if _p != 1 else f)), r, c)

  mutable = {x.id: x for x in (*p.scratch, *p.inputs) if x.space == "L1"}

  def pack_storage(op, source, venv, values, loops, *, accumulate=None):
    """Invert the face strides of a scratch write. An axis absent from the offset
    revisits the same faces, so Pack_L1_Acc folds that axis instead of indexing it.
    """
    dst = op.dst[0]
    whole = mutable[dst.id]
    previous = values.get(dst.id)
    pred = accumulate
    load = make_load_l1(venv, values)
    offset = _lift_val(dst.offset, venv, load)
    add = _lift_val(pred, venv, load).ne(_ic(0)) if pred is not None else UOp.const(False)
    strides, folds = [], []
    for lid, bound in loops:
      k = venv["index", lid]
      if lid in whole.scope or ("index", lid) in root_venv: continue
      if bound.op != "const" or not bound.arg:
        raise NotImplementedError(f"{op.origin}: dynamic or empty scratch loop")
      if k not in offset.ranges:
        folds.append((k, _ic(bound.arg)))
      else:
        if not _is_affine_val(dst.offset):
          raise NotImplementedError(f"{op.origin}: non-affine scratch offset")
        delta = _uop_simplify(offset.substitute({k: _ic(1)}) - offset.substitute({k: _ic(0)}))
        if delta.op is not Ops.CONST or delta.arg <= 0: raise NotImplementedError("invalid scratch stride")
        strides.append((delta.arg, k, bound.arg))
    span = dst.faces
    for stride, _, n in sorted(strides):
      if stride != span: raise NotImplementedError(f"{op.origin}: non-contiguous scratch write")
      span *= n
    base = _uop_simplify(offset.substitute({k: _ic(0) for _, k, _ in strides}))

    def read(f, r, c):
      rel = _uop_simplify(f - base)
      subs = {k: _uop_simplify((rel // _ic(stride)) % _ic(n)) for stride, k, n in strides}
      local = _uop_simplify(rel % _ic(dst.faces)) if strides else rel
      delta = _uop_simplify(source(local, r, c).substitute(subs))
      cond = _uop_simplify(add.substitute(subs))
      for k, bound in reversed(folds):
        mode = _cond_is_k_gt_0(cond, k, bound)
        if mode is not None:
          delta = _merge_reduce(delta, k, Ops.ADD)
          cond = UOp.const(not mode)
        elif cond is UOp.const(False):
          delta = delta.substitute({k: bound - _ic(1)})
        elif bound.arg <= 64:
          acc = previous(f, r, c) if previous else None
          for i in range(bound.arg):
            step = _uop_simplify(cond.substitute({k: _ic(i)}))
            val = delta.substitute({k: _ic(i)})
            if step is UOp.const(False): acc = val
            elif acc is None: raise NotImplementedError("uninitialized L1 accumulation")
            else: acc = step.where(acc + val, val)
          delta, cond = acc, UOp.const(False)
        else:
          raise NotImplementedError("unsupported L1 accumulation predicate")
      covered = _uop_simplify((rel >= _ic(0)) & (rel < _ic(span)))
      if cond is UOp.const(False) and covered is UOp.const(True): return delta
      if previous is None: raise NotImplementedError(f"{op.origin}: uninitialized scratch read")
      prior = previous(f, r, c)
      return _uop_simplify(covered.where(cond.where(prior + delta, delta), prior))

    return _memo_fn(read)

  def store_l1_storage(op: Op, venv: dict, values: dict, loops: tuple):
    """Lift pointwise `store_l1(dst, index, value)` (straight-line or affine counted loop)."""
    dst = op.dst[0]
    whole = mutable[dst.id]
    previous = values.get(dst.id)
    load = make_load_l1(venv, values)
    idx_u = _lift_val(op.arg.index, venv, load)
    val_u = _lift_val(op.arg.value, venv, load).cast(_spec_dtype(dst.dtype))
    off_u = _lift_val(dst.offset, venv, load)
    epf = dst.rows * 16
    active_loops = [(lid, bound, venv["index", lid]) for lid, bound in loops if lid not in whole.scope and ("index", lid) not in root_venv]
    w_expr = _uop_simplify(off_u * _ic(epf) + idx_u)

    if not active_loops or not any(k in w_expr.ranges or k in val_u.ranges for _, _, k in active_loops):
      def read_single(f, r, c, _w=w_expr, _v=val_u, _epf=epf, _prev=previous, _orig=op.origin):
        flat = _uop_simplify(f * _ic(_epf) + r * _ic(16) + c)
        hit = _uop_simplify(flat.eq(_w))
        if hit is UOp.const(True): return _v
        if _prev is None: raise NotImplementedError(f"{_orig}: uninitialized L1 word read")
        return _uop_simplify(hit.where(_v, _prev(f, r, c)))
      return _memo_fn(read_single)

    # Invert affine counted loops writing distinct words: w = base + sum_j stride_j * k_j.
    strides = []
    for lid, bound, k in active_loops:
      if bound.op != "const" or not bound.arg:
        raise NotImplementedError(f"{op.origin}: dynamic store_l1 loop")
      if k not in w_expr.ranges:
        raise NotImplementedError(f"{op.origin}: loop-invariant store_l1 overwrite")
      d = _uop_simplify(w_expr.substitute({k: _ic(1)}) - w_expr.substitute({k: _ic(0)}))
      if d.op is not Ops.CONST or d.arg <= 0:
        raise NotImplementedError(f"{op.origin}: non-affine store_l1 index")
      strides.append((d.arg, k, bound.arg))
    base = _uop_simplify(w_expr.substitute({k: _ic(0) for _, k, _ in strides}))
    strides.sort(key=lambda t: t[0])
    # Single-loop or mixed-radix inversion (generalizes stride >= 1).
    def read_loop(f, r, c, _base=base, _strides=tuple(strides), _v=val_u, _epf=epf, _prev=previous, _orig=op.origin):
      flat = _uop_simplify(f * _ic(_epf) + r * _ic(16) + c)
      rel = _uop_simplify(flat - _base)
      rem = rel
      subs = {}
      hit = (_ic(-1) < rel)
      for stride, k, n in reversed(_strides):
        q = _uop_simplify(rem // _ic(stride))
        rem = _uop_simplify(rem % _ic(stride))
        hit = hit & (q < _ic(n))
        subs[k] = q
      hit = _uop_simplify(hit & rem.eq(_ic(0)))
      v_at = _uop_simplify(_v.substitute(subs))
      if hit is UOp.const(True): return v_at
      if _prev is None: raise NotImplementedError(f"{_orig}: uninitialized L1 word read")
      return _uop_simplify(hit.where(v_at, _prev(f, r, c)))
    return _memo_fn(read_loop)

  def lift_channel_pop(op: Op, cur_venv: dict, cur_loops: tuple):
    """Lift static FIFO Pop by matching each (dst_cid, pop_iters) to its Push producer."""
    entries = channel_map.get(op.id)
    if not entries:
      raise NotImplementedError(f"{op.origin}: no matched channel pushes for pop")
    pop_lids = tuple(lid for lid, _ in cur_loops)
    pop_vars = tuple(cur_venv["index", lid] for lid in pop_lids)
    cur_cid = cur_venv[("special", "id")]
    a: Pop = op.arg

    by_dst: dict[int, list] = {}
    for item in entries:
      by_dst.setdefault(item[0], []).append(item)

    def build_for_dst(dst_entries: list):
      # Try periodic-affine fit on the innermost pop loop (period 1, len(sources), len(targets)).
      periods = [1]
      if pop_lids:
        for cand in (len(a.sources), len(a.targets)):
          if cand > 1 and cand not in periods:
            periods.append(cand)
      for P in periods:
        rem_fns = []
        ok = True
        for rem in range(P):
          bucket = [e for e in dst_entries if (e[1][-1] % P == rem if P > 1 else True)]
          if not bucket:
            ok = False
            break
          push_op = bucket[0][2]
          if any(e[2] is not push_op for e in bucket):
            ok = False
            break
          push_lids = tuple(lid for lid, _ in bucket[0][4])
          if any(tuple(lid for lid, _ in e[4]) != push_lids for e in bucket):
            ok = False
            break
          coords = [((*e[1][:-1], e[1][-1] // P) if P > 1 else e[1]) for e in bucket]
          dim = len(pop_lids)
          src_fit = _fit_affine_int([(c, e[3]) for c, e in zip(coords, bucket)], dim)
          if src_fit is None:
            ok = False
            break
          push_fits = []
          for pi in range(len(push_lids)):
            fit = _fit_affine_int([(c, e[4][pi][1]) for c, e in zip(coords, bucket)], dim)
            if fit is None:
              ok = False
              break
            push_fits.append(fit)
          if not ok:
            break

          def eval_affine(fit, uvars):
            c0, cs = fit
            acc = _ic(c0)
            for c, u in zip(cs, uvars):
              if c != 0:
                acc = acc + (_ic(c) * u if c != 1 else u)
            return _uop_simplify(acc)

          uvars = ((*pop_vars[:-1], _uop_simplify(pop_vars[-1] // _ic(P))) if P > 1 else pop_vars)
          scid = eval_affine(src_fit, uvars)
          sx, sy = _uop_simplify(scid // _ic(p.grid.rows)), _uop_simplify(scid % _ic(p.grid.rows))
          pv = {**cur_venv, ("special", "id"): scid, ("special", "x"): sx, ("special", "y"): sy}
          for plid, pfit in zip(push_lids, push_fits):
            pv[("index", plid)] = eval_affine(pfit, uvars)
          rem_fns.append((rem, push_op, pv))
        if ok:
          box: list = []
          def pop_periodic(f, r, c, _rfns=tuple(rem_fns), _P=P, _pv=pop_vars, _box=box):
            if not _box:
              _box.append([(rem, eval_ref_at(pop_p, pop_p.src[0], pv)) for rem, pop_p, pv in _rfns])
            fns = _box[0]
            if _P == 1:
              return fns[0][1](f, r, c)
            sel = _uop_simplify(_pv[-1] % _ic(_P))
            return _stack_select(sel, [fn(f, r, c) for _, fn in fns])
          return _memo_fn(pop_periodic)

      # Small-schedule LUT fallback.
      if len(dst_entries) <= 64:
        box_lut: list = []
        def pop_lut(f, r, c, _ents=tuple(dst_entries), _pvars=pop_vars, _cv=cur_venv, _box=box_lut):
          if not _box:
            built = []
            for _, piters, push_op, scid, push_iters in _ents:
              pv = {**_cv, ("special", "id"): _ic(scid), ("special", "x"): _ic(scid // p.grid.rows),
                    ("special", "y"): _ic(scid % p.grid.rows), **{("index", pl): _ic(pv_i) for pl, pv_i in push_iters}}
              built.append((piters, eval_ref_at(push_op, push_op.src[0], pv)))
            _box.append(built)
          rows_lut = _box[0]
          acc = rows_lut[-1][1](f, r, c)
          for piters, fn in reversed(rows_lut[:-1]):
            cond = UOp.const(True)
            for u, v in zip(_pvars, piters):
              cond = cond & u.eq(_ic(v))
            acc = _uop_simplify(cond).where(fn(f, r, c), acc)
          return _uop_simplify(acc)
        return _memo_fn(pop_lut)

      raise NotImplementedError(f"{op.origin}: non-affine static channel schedule ({len(dst_entries)} entries)")

    dst_cids = sorted(by_dst)
    dst_fns = [(cid, build_for_dst(by_dst[cid])) for cid in dst_cids]
    if len(dst_fns) == 1:
      return dst_fns[0][1]
    def dispatch_dst(f, r, c, _dfns=tuple(dst_fns), _cid=cur_cid):
      acc = _dfns[-1][1](f, r, c)
      for cid, fn in reversed(_dfns[:-1]):
        acc = _cid.eq(_ic(cid)).where(fn(f, r, c), acc)
      return _uop_simplify(acc)
    return _memo_fn(dispatch_dst)

  def run(nodes, cur_venv: dict, cur_loops: tuple, cur_guards: tuple, cur_env: dict, yields=()):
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
        if o.kind == "COPY" and isinstance(o.arg, str):
          if o.arg == "exchange":
            raise NotImplementedError("exchange needs inputs from both cards")
          if o.arg == "write":
            (src,), (wout,) = o.src, o.dst
            if capture_write is None and stop_at is None:
              writes[wout.id].append(_WriteRecord(o.id, wout, wout.offset, src.faces, cur_loops, cur_guards))
            elif capture_write is not None and o.id == capture_write.op_id:
              captured.append(slice_fn(src, cur_venv, cur_env))
          else:
            (src,), (dst,) = o.src, o.dst
            sfn = slice_fn(src, cur_venv, cur_env)
            if o.arg == "l1_copy" and dst.id in mutable:
              sfn = pack_storage(o, sfn, cur_venv, cur_env, cur_loops, accumulate=None)
            cur_env[dst.id] = sfn
        elif isinstance(o.arg, Barrier):
          pass
        elif isinstance(o.arg, Push):
          pass
        elif isinstance(o.arg, Pop):
          cur_env[o.dst[0].id] = lift_channel_pop(o, cur_venv, cur_loops)
        elif isinstance(o.arg, Store):
          cur_env[o.dst[0].id] = store_l1_storage(o, cur_venv, cur_env, cur_loops)
        elif isinstance(o.arg, RemoteRead):
          phys = _lift_val(o.arg.peer, cur_venv, make_load_l1(cur_venv, cur_env))
          ry = _uop_simplify((phys // _ic(64)) - _ic(2))
          px_raw = _uop_simplify(phys % _ic(64))
          rx = _uop_simplify((px_raw < _ic(8)).where(px_raw - _ic(1), px_raw - _ic(3)))
          rid = _uop_simplify(rx * _ic(p.grid.rows) + ry)
          lv = {**cur_venv, ("special", "x"): rx, ("special", "y"): ry, ("special", "id"): rid}
          def routed_rr(f, r, c, _o=o, _lv=lv):
            return eval_ref_at(_o, _o.src[0], _lv)(f, r, c)
          cur_env[o.dst[0].id] = _memo_fn(routed_rr)
        elif isinstance(o.arg, (Multicast, Send)):
          route = o.arg
          xy = route.from_xy if isinstance(route, Send) else route.root_xy
          rx, ry = (_lift_val(coord, cur_venv) for coord in xy)
          rid = _uop_simplify(rx * _ic(p.grid.rows) + ry)
          lv = {**cur_venv, ("special", "x"): rx, ("special", "y"): ry, ("special", "id"): rid}
          if o.dma:
            cur_env[o.dst[0].id] = slice_fn(o.src[0], lv, cur_env)
          else:
            def routed(f, r, c, _o=o, _lv=lv):
              return eval_ref_at(_o, _o.src[0], _lv)(f, r, c)
            cur_env[o.dst[0].id] = _memo_fn(routed)
        elif isinstance(o.arg, Gather):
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
            if not by_root: raise NotImplementedError("gather has no participating workers")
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
              def gather_affine(f, r, c, _o=o, _src=src, _cv=cur_venv, _rx=cur_rx, _ry=cur_ry,
                                _c0=c0, _cx=cx, _cy=cy, _cs=cs, _cnt=g.count, _sf=sf, _box=box_g):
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
              def gather_lut(f, r, c, _o=o, _src=src, _cv=cur_venv, _rx=cur_rx, _ry=cur_ry,
                             _roots=roots, _br=by_root, _cnt=g.count, _sf=sf, _box=box_lut):
                if not _box:
                  _box.append([
                    (tx, ty, [
                      eval_ref_at(_o, _src, {**_cv, ("special", "id"): _ic(cid), ("special", "x"): _ic(cid // p.grid.rows),
                                              ("special", "y"): _ic(cid % p.grid.rows)})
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
          else:
            raise NotImplementedError(f"{o.origin}: dynamic gather routing")
        elif isinstance(o.arg, (UnpackPlan, WidenPlan)) or isinstance(o.arg, SfpuPlan) and o.arg.kind == "copy":
          (src,), (dst,) = o.src, o.dst
          sfn = slice_fn(src, cur_venv, cur_env)
          cur_env[dst.id] = (lambda f, r, c, _fn=sfn: _fn(f, c, r)) if o.arg.kind == "transpose" else sfn
        elif isinstance(o.arg, SfpuPlan) and o.arg.scalar is not None:
          scalar = _lift_val(o.arg.scalar, cur_venv, make_load_l1(cur_venv, cur_env)).cast(tg_dtypes.int32)
          cur_env[o.dst[0].id] = lambda f, r, c, _v=scalar: _v
        elif isinstance(o.arg, SfpuPlan) and o.arg.kind.startswith("broadcast "):
          (src,), (dst,) = o.src, o.dst
          sfn = slice_fn(src, cur_venv, cur_env)
          parts = dict(tok.split("=") for tok in o.arg.kind.split()[1:])
          row = None if parts["row"] == "None" else int(parts["row"])
          col = None if parts["col"] == "None" else int(parts["col"])
          def broadcast(f, r, c, _fn=sfn, _rw=row, _cl=col):
            return _fn(f, _ic(_rw) if _rw is not None else r, _ic(_cl) if _cl is not None else c)
          cur_env[dst.id] = _memo_fn(broadcast)
        elif isinstance(o.arg, SfpuPlan) and o.arg.shuffle is not None:
          sh = o.arg.shuffle
          (src,), (dst,) = o.src, o.dst
          sfn = slice_fn(src, cur_venv, cur_env)
          zero = UOp.const(0, _spec_dtype(dst.dtype))
          if sh.kind == "swap_adjacent":
            def _swap(f, r, c, _s=sfn):
              even = (c % _ic(2)) < _ic(1)
              base = (c // _ic(2)) * _ic(2)
              return _uop_simplify(even.where(_s(f, r, base + _ic(1)), _s(f, r, base)))
            cur_env[dst.id] = _memo_fn(_swap)
          elif sh.kind == "rotate_pairs":
            def _rot(f, r, c, _s=sfn):
              even = (c % _ic(2)) < _ic(1)
              base = (c // _ic(2)) * _ic(2)
              return _uop_simplify(even.where(-_s(f, r, base + _ic(1)), _s(f, r, base)))
            cur_env[dst.id] = _memo_fn(_rot)
          elif sh.kind == "shift_cols":
            def _sc(f, r, c, _s=sfn, _by=sh.by, _z=zero):
              if _by == 0: return _s(f, r, c)
              if _by >= 16 or _by <= -16: return _z
              if _by > 0:
                oob = c < _ic(_by)
                return _uop_simplify(oob.where(_z, _s(f, r, oob.where(_ic(0), c - _ic(_by)))))
              ok = c < _ic(16 + _by)
              return _uop_simplify(ok.where(_s(f, r, ok.where(c - _ic(_by), _ic(15))), _z))
            cur_env[dst.id] = _memo_fn(_sc)
          elif sh.kind == "shift_rows":
            def _sr(f, r, c, _s=sfn, _by=sh.by, _rows=src.rows, _z=zero):
              if _by == 0: return _s(f, r, c)
              if _by >= _rows or _by <= -_rows: return _z
              if _by > 0:
                oob = r < _ic(_by)
                return _uop_simplify(oob.where(_z, _s(f, oob.where(_ic(0), r - _ic(_by)), c)))
              ok = r < _ic(_rows + _by)
              return _uop_simplify(ok.where(_s(f, ok.where(r - _ic(_by), _ic(_rows - 1)), c), _z))
            cur_env[dst.id] = _memo_fn(_sr)
          elif sh.kind == "sort_step":
            def _ss(f, r, c, _s=sfn, _d=sh.by, _sz=sh.size, _desc=sh.descending):
              is_lo = ((c // _ic(_d)) % _ic(2)) < _ic(1)
              base = (c // _ic(2 * _d)) * _ic(2 * _d) + (c % _ic(_d))
              lo_elem, hi_elem = _s(f, r, base), _s(f, r, base + _ic(_d))
              lo_v, hi_v = -((-lo_elem).maximum(-hi_elem)), lo_elem.maximum(hi_elem)
              if _sz < 16:
                rev = ((c // _ic(_sz)) % _ic(2)).eq(_ic(1))
                want_lo = is_lo.eq(rev) if _desc else is_lo.ne(rev)
                return _uop_simplify(want_lo.where(lo_v, hi_v))
              return _uop_simplify(is_lo.where(hi_v, lo_v) if _desc else is_lo.where(lo_v, hi_v))
            cur_env[dst.id] = _memo_fn(_ss)
          elif capture_write is None:
            opaque.append(f"{o.origin}: unsupported SHUFFLE {sh.kind}")
        elif isinstance(o.arg, SfpuPlan) and o.arg.kind == "stack":
          srcs, f_each = [slice_fn(x, cur_venv, cur_env) for x in o.src], o.src[0].faces
          cur_env[o.dst[0].id] = lambda f, r, c, _ss=srcs, _fe=f_each: _stack_select(
            _uop_simplify(f // _ic(_fe)) if _fe > 1 else f,
            [fn(_uop_simplify(f % _ic(_fe)) if _fe > 1 else _ic(0), r, c) for fn in _ss],
          )
        elif isinstance(o.arg, MatrixPlan):
          plan = o.arg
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
          elif plan.kind == "sub":
            a, b = o.src
            a_fn, b_fn = slice_fn(a, cur_venv, cur_env), slice_fn(b, cur_venv, cur_env)
            cur_env[dst.id] = lambda f, r, c, _a=a_fn, _b=b_fn: _a(f, r, c) - _b(f, r, c)
          elif plan.kind == "mul":
            acc, b, a = o.src
            acc_fn, b_fn, a_fn = slice_fn(acc, cur_venv, cur_env), slice_fn(b, cur_venv, cur_env), slice_fn(a, cur_venv, cur_env)
            cur_env[dst.id] = lambda f, r, c, _acc=acc_fn, _b=b_fn, _a=a_fn: _uop_simplify(_acc(f, r, c) + _b(f, r, c) * _a(f, r, c))
          elif capture_write is None:
            opaque.append(f"{o.origin}: unsupported FPU kind {plan.kind}")
        elif isinstance(o.arg, ZeroAccPlan) or isinstance(o.arg, SfpuPlan) and o.arg.exprs:
          plan = o.arg
          if isinstance(plan, ZeroAccPlan):
            (dst,) = o.dst
            cur_env[dst.id] = lambda f, r, c: _fc(0.0)
          else:
            sfns = [(x, slice_fn(x, cur_venv, cur_env)) for x in o.src]
            for dst, expr in zip(o.dst, plan.exprs):
              cur_env[dst.id] = _memo_fn(lambda f, r, c, _sfns=sfns, _expr=expr, _df=dst.faces: _lift_lane(
                _expr, [fn(_ic(0) if (x.faces == 1 and _df > 1) else f, r, c) for x, fn in _sfns], r, c
              ))
        elif isinstance(o.arg, SfpuPlan):
          plan = o.arg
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
        elif isinstance(o.arg, PackPlan):
          src, dst = o.src[0], o.dst[0]
          sfn = slice_fn(src, cur_venv, cur_env)
          if o.arg.relu:
            def sfn(f, r, c, _s=sfn): return _fc(0.0).maximum(_s(f, r, c))
          if dst.id in mutable:
            sfn = pack_storage(o, sfn, cur_venv, cur_env, cur_loops, accumulate=o.arg.accumulate)
          cur_env[dst.id] = sfn
        elif o.kind != "SYNC":
          raise NotImplementedError(f"{o.origin}: unhandled op {o.kind}")

      elif tag == "RANGE":
        _, rop, body, end_op = item
        r = rop.arg
        if r.test is not None or r.scalars: raise NotImplementedError(f"{rop.origin}: RV32 scalar recurrences are not lifted")
        if stopping[0] and rop.id in stop_scope:
          if rop.src:
            opaque.append(f"{rop.origin}: collective inside loop-carried fold not yet lifted")
            break
          run(body, cur_venv, cur_loops + ((r.opener, r.bound),), cur_guards, dict(cur_env))
          break
        if rop.src:
          bound_u = _lift_val(r.bound, cur_venv, make_load_l1(cur_venv, cur_env))
          init_fns = [slice_fn(x, cur_venv, cur_env) for x in rop.src]

          snap_env, snap_venv = dict(cur_env), dict(cur_venv)
          def run_once(k_uop: UOp, arg_fns: list, _body=body, _rop=rop, _r=r, _se=snap_env, _sv=snap_venv,
                       _cl=cur_loops, _cg=cur_guards, _yields=end_op.src):
            sv = {**_sv, ("index", _r.opener): k_uop}
            se = dict(_se)
            for a, fn in zip(_rop.dst, arg_fns):
              se[a.id] = fn
            return run(_body, sv, _cl + ((_r.opener, _r.bound),), _cg, se, _yields)

          if bound_u.op is Ops.CONST and bound_u.arg == 0:
            for out_ref, fn in zip(end_op.dst, init_fns):
              cur_env[out_ref.id] = fn
            continue
          if bound_u.op is Ops.CONST and bound_u.arg == 1:
            for out_ref, (_, fn) in zip(end_op.dst, run_once(_ic(0), init_fns)):
              cur_env[out_ref.id] = fn
            continue

          k_probe = _fresh_weak(bound_u)
          pf, pr, pc = _fresh_weak(1000000), _fresh_weak(16), _fresh_weak(16)
          sentinels = tuple(UOp.param(-next(_rid), _spec_dtype(x.dtype), device="NULL") for x in rop.dst)
          # A scalar sentinel alone would incorrectly recognize e.g. a row broadcast
          # of the preceding accumulator as a pointwise recurrence.
          reads = set()
          def sentinel_fn(s):
            def read(f, r, c):
              reads.add((f, r, c))
              return s
            return read
          y_probe = run_once(k_probe, [sentinel_fn(s) for s in sentinels])
          closed = []
          for (_, yfn), init_fn, sent in zip(y_probe, init_fns, sentinels):
            form = _extract_recurrence(_uop_simplify(yfn(pf, pr, pc)), sent, sentinels)
            if form is None or (form[0] == "add_cond" and _cond_is_k_gt_0(form[1][0], k_probe, bound_u) is None):
              closed = None
              break
            closed.append(init_fn)
          if closed is not None and reads <= {(pf, pr, pc)}:
            for idx, (out_ref, init_fn) in enumerate(zip(end_op.dst, closed)):
              def make_closed(_idx=idx, _init=init_fn, _b=bound_u, _run=run_once, s_all=sentinels):
                def fn(f, rr, cc):
                  kk = _fresh_weak(_b)
                  y = _run(kk, [lambda ff, r0, c0, _s=s: _s for s in s_all])
                  fm = _extract_recurrence(_uop_simplify(y[_idx][1](f, rr, cc)), s_all[_idx], s_all)
                  if fm is None: raise NotImplementedError("nonuniform loop recurrence")
                  res = _apply_closed(fm, _init(f, rr, cc), kk, _b)
                  if res is None: raise NotImplementedError("unsupported loop predicate")
                  return res
                return fn
              cur_env[out_ref.id] = _memo_fn(make_closed())
          elif (steps := bound_u.arg if bound_u.op is Ops.CONST else r.bound.vmax) <= 64:
            # Triangular loops now carry their true trip count in RANGE.
            # Preserve the previous bounded probe by masking only here.
            state_fns = list(init_fns)
            for step_i in range(steps):
              updated = [fn for _, fn in run_once(_ic(step_i), state_fns)]
              if bound_u.op is not Ops.CONST and step_i >= r.bound.vmin:
                def keep(a, b, pred=_ic(step_i) < bound_u):
                  return _memo_fn(lambda f, r, c: pred.where(a(f, r, c), b(f, r, c)))
                updated = list(map(keep, updated, state_fns))
              state_fns = updated
            for out_ref, fn in zip(end_op.dst, state_fns):
              cur_env[out_ref.id] = fn
          else:
            if capture_write is None:
              opaque.append(f"{rop.origin}: non-associative fold with dynamic/large bound {r.bound}")
            for out_ref in end_op.dst:
              cur_env[out_ref.id] = lambda f, r, c: _fc(0.0)
        else:
          sv = dict(cur_venv)
          if ("index", r.opener) not in sv:
            sv[("index", r.opener)] = _fresh_weak(_lift_val(r.bound, cur_venv, make_load_l1(cur_venv, cur_env)))
          se = dict(cur_env)
          run(body, sv, cur_loops + ((r.opener, r.bound),), cur_guards, se)
          for key in mutable:
            if key in se: cur_env[key] = se[key]

      elif tag == "IF":
        _, iop, then_b, else_b, else_op, end_op = item
        if stopping[0] and (iop.id in stop_scope or ~iop.id in stop_scope):
          branch = then_b if iop.id in stop_scope else else_b
          run(branch, cur_venv, cur_loops, cur_guards + ((iop.arg.bound, iop.id in stop_scope),), dict(cur_env))
          break
        pred_u = _lift_val(iop.arg.bound, cur_venv, make_load_l1(cur_venv, cur_env))
        pcond = _uop_simplify(pred_u.ne(_ic(0)) if pred_u.dtype != tg_dtypes.bool else pred_u)
        then_env, else_env = dict(cur_env), dict(cur_env)
        yt = () if pcond is UOp.const(False) else run(then_b, cur_venv, cur_loops, cur_guards + ((iop.arg.bound, True),), then_env, else_op.src)
        ye = () if pcond is UOp.const(True) else run(else_b, cur_venv, cur_loops, cur_guards + ((iop.arg.bound, False),), else_env, end_op.src)
        def join(tfn, efn, pred=pcond):
          if pred is UOp.const(True): return tfn
          if pred is UOp.const(False): return efn
          return _memo_fn(lambda f, r, c: pred.where(tfn(f, r, c), efn(f, r, c)))
        if pcond is UOp.const(True):
          for out_ref, (_, tfn) in zip(end_op.dst, yt, strict=True): cur_env[out_ref.id] = tfn
        elif pcond is UOp.const(False):
          for out_ref, (_, efn) in zip(end_op.dst, ye, strict=True): cur_env[out_ref.id] = efn
        else:
          for out_ref, (_, tfn), (_, efn) in zip(end_op.dst, yt, ye, strict=True):
            cur_env[out_ref.id] = join(tfn, efn)
        for key in mutable:
          if then_env.get(key) is else_env.get(key): continue
          if key not in then_env or key not in else_env:
            if pcond is UOp.const(True) and key in then_env:
              cur_env[key] = then_env[key]
              continue
            if pcond is UOp.const(False) and key in else_env:
              cur_env[key] = else_env[key]
              continue
            # Defer failure until this scratch is actually read on an unresolved branch (e.g. root-only mcast init).
            def _cond_uninit(f, r, c, _orig=iop.origin):
              raise NotImplementedError(f"{_orig}: conditional scratch initialization")
            cur_env[key] = _cond_uninit
            continue
          cur_env[key] = join(then_env[key], else_env[key])
    return tuple((x, slice_fn(x, cur_venv, cur_env)) for x in yields)

  run(tree, root_venv, (), (), env)
  stopping[0] = False
  return env, writes, captured


def _make_assumed_input_fn(x: MemRef, slot: int, view_fn):
  """Build an input face reader backed by a symbolic host-layout Tensor transform (e.g. col-broadcast)."""
  lshape = _logical_shape(x)
  t = view_fn(param(slot, lshape, x.dtype))
  if t.shape != lshape:
    raise ValueError(f"assume[{slot}] returned shape {t.shape}, expected {lshape}")
  u = lower_inline(t)
  loop_ranges = {n.arg[1]: n for n in u.toposort() if n.op is Ops.RANGE and n.axis_type is AxisType.LOOP}
  dt = _spec_dtype(x.dtype)

  def fn(face: UOp, r: UOp, c: UOp) -> UOp:
    coords = _face_to_logical(x, face, r, c)
    if x.valid is None:
      return _uop_simplify(u.substitute({loop_ranges[i]: coords[i] for i in range(len(coords)) if i in loop_ranges}))
    *lead, row, col = coords
    gate = (row < _ic(x.valid[0])) & (col < _ic(x.valid[1]))
    safe = (*lead, gate.where(row, _ic(0)), gate.where(col, _ic(0)))
    return gate.where(_uop_simplify(u.substitute({loop_ranges[i]: safe[i] for i in range(len(safe)) if i in loop_ranges})), UOp.const(0, dt))

  return fn


def _lift_kernel(p: KernelProgram, input_fns: tuple | None = None) -> LiftedKernel:
  """Lift a Stage 2 (`select`) KernelProgram to symbolic output UOps + precision report."""
  precision = analyze_kernel(p)
  opaque: list[str] = []
  written = set()
  for op in p.ops:
    if op.kind == "COPY" and op.arg == "write":
      written.add(op.dst[0].id)
    elif op.dma and op.src[0].id in written:
      raise NotImplementedError(f"{op.origin}: read following an in-kernel DRAM update")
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
      if cond is UOp.const(False): continue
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

    if base_in_idx is not None:
      acc = base_env[p.inputs[base_in_idx].id](out_face, out_r, out_c)
    else:
      covered = UOp.const(False)
      for cond, _ in pieces: covered = _uop_simplify(covered | cond)
      if covered is not UOp.const(True):
        # Verify finite face coverage when strided writes partition out_face (e.g. out[h, 0] + out[h, 1:]).
        all_cov = False
        cov_rngs = [r for r in loop_ranges if r in covered.ranges]
        tot = prod(r.src[0].arg for r in cov_rngs) if all(r.src[0].op is Ops.CONST for r in cov_rngs) else 999999
        if tot <= 4096:
          all_cov = all(
            _eval_const_int(_uop_simplify(covered.substitute(dict(zip(cov_rngs, [_ic(v) for v in vals]))))) is True
            for vals in itertools.product(*(range(r.src[0].arg) for r in cov_rngs))
          )
        if not all_cov:
          opaque.append(f"cannot prove every face of output {out} is written")
      acc = _fc(0.0, _spec_dtype(out.dtype))
    for cond, val_u in pieces:
      acc = cond.where(val_u, acc)
    out_uops.append(_uop_simplify(acc))

  if any(r.axis_type is AxisType.WEAK for u in out_uops for r in u.ranges):
    opaque.append("unresolved worker or loop coordinate in output")
  return LiftedKernel(p.name, p, tuple(out_uops), tuple(out_shapes), tuple(out_dtypes), precision, tuple(opaque))


def lift_kernel(p, *args, input_fns: tuple | None = None, **kwargs) -> LiftedKernel:
  """Lift selected math of a KernelProgram, or of a kernel lowered with the given inputs and scalars.

  Unsupported semantics remain opaque even with probing.
  """
  p = _program(p, args, kwargs)
  if p.stage == "trace": p = p.lower("select")
  if p.stage != "select": raise ValueError("lift_kernel requires a trace or select program")
  try:
    return _lift_kernel(p, input_fns)
  except NotImplementedError as exc:
    return LiftedKernel(p.name, p, tuple(_fc(0.0) for _ in p.outputs), tuple(map(_logical_shape, p.outputs)),
                        tuple(x.dtype for x in p.outputs), analyze_kernel(p), (str(exc),))


# ---- Multi-kernel offline tracing (`trace()`) ----

def _graph_report(kernels: list[LiftedKernel] | tuple[LiftedKernel, ...]) -> GraphReport:
  counts = Counter(lk.name for lk in kernels)
  return GraphReport(tuple(lk.precision for lk in kernels), dict(counts), len(kernels), (), tuple(1 for _ in kernels))


@dataclass(frozen=True)
class TraceResult:
  """Result of offline `trace(fn, *args, grid=P150)` across 1 or many @kernels."""

  kernels: tuple[LiftedKernel, ...]
  math: SpecGraph
  precision: GraphReport
  opaque: tuple[str, ...]

  def summary(self) -> str:
    lines = [f"TraceResult: {len(self.kernels)} kernel(s), outputs={self.math.shapes}"]
    for lk in self.kernels:
      lines.append(f"  {lk.name}: cores={lk.program.cores}, outputs={lk.shapes}, bits_off={lk.precision.bits_off:.2f}")
    lines.append(f"  {self.precision.summary()}")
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
    return stage_uop.index(*_face_to_logical(out_ref, face, r, c))

  return _memo_fn(fn)


def _kernels():
  from tinybh.compiler.authored import BuiltKernel, Kernel
  return Kernel, BuiltKernel


def _program(p, args, kwargs) -> KernelProgram:
  return p if isinstance(p, KernelProgram) else p.lower(*args, to="trace", **kwargs)


def trace(fn, *args, grid=P150, to="select", assume: dict[int, object] | None = None, **kwargs) -> TraceResult:
  """Trace a kernel, @jit function, or multi-kernel Python function offline into a SpecGraph + precision report."""
  from tinybh.compiler.authored import _trace_hook

  if isinstance(fn, _kernels()):
    p = fn.lower(*args, grid=grid, to=to, **kwargs)
    in_fns = None
    if assume:
      in_fns = tuple(_make_assumed_input_fn(x, s, assume[s]) if s in assume else _make_input_fn(x, s)
                     for s, x in enumerate(p.inputs))
    lk = lift_kernel(p, input_fns=in_fns)
    return TraceResult((lk,), lk.spec_graph(strip_casts=True), _graph_report((lk,)), lk.opaque)

  fn = getattr(fn, "__wrapped__", fn)
  kernels: list[LiftedKernel] = []
  buf_exprs = {}
  producers = {}
  intermediate = {}

  def _ref_for(b: Buffer, slot: int) -> MemRef:
    return MemRef(
      -slot - 1,
      "L1" if b.space is AddrSpace.LOCAL else "DRAM",
      b.tiles if b.face else (b.shape[-1] // 16,),
      b.dtype,
      b.shape[-2] if b.face is None else b.face[0],
      block=b.block,
      valid=b.valid,
      row_major=b.layout is ROW_MAJOR,
    )

  slot = 0
  for a in (*args, *kwargs.values()):
    if isinstance(a, Buffer):
      ref = _ref_for(a, slot)
      buf_exprs[a] = _make_assumed_input_fn(ref, slot, assume[slot]) if (assume and slot in assume) else _make_input_fn(ref, slot)
      slot += 1

  def _on_call(kernel_obj, cargs, ckwargs):
    p = kernel_obj.lower(*cargs, grid=grid, to=to, **ckwargs)
    ins = [a for a in cargs if a is not None]
    for b in ins:
      if b in producers:
        ki, idx = producers[b]
        intermediate.setdefault(ki, set()).add(idx)
      elif b not in buf_exprs:
        raise ValueError("pass every external kernel buffer as an argument to trace()")
    lk = lift_kernel(p, input_fns=tuple(buf_exprs[b] for b in ins))
    kernels.append(lk)
    updates = dict(p.updates)
    out_bufs = []
    for idx, x in enumerate(p.outputs):
      b = ins[updates[idx]] if idx in updates else x.buffer()
      buf_exprs[b] = _output_to_face_fn(lk, idx)
      producers[b] = (len(kernels) - 1, idx)
      out_bufs.append(b)
    return p.result(out_bufs)

  token = _trace_hook.set(_on_call)
  try:
    res = fn(*args, **kwargs)
  finally:
    _trace_hook.reset(token)

  out_bufs = res if isinstance(res, tuple) else (res,)
  if not kernels:
    raise ValueError("trace() observed no @kernel launches")

  for ki, indices in intermediate.items():
    kernels[ki] = replace(kernels[ki], precision=analyze_kernel(kernels[ki].program, intermediate_outputs=frozenset(indices)))
  final_uops, final_shapes = [], []
  for b in out_bufs:
    if not isinstance(b, Buffer) or b not in buf_exprs:
      raise TypeError(f"traced function returned non-kernel buffer {b!r}")
    lshape = b.shape
    final_shapes.append(lshape)
    loop_ranges = tuple(UOp.range(sz, i, AxisType.LOOP) for i, sz in enumerate(lshape))
    f, r, c = _logical_to_face(_ref_for(b, 0), loop_ranges)
    u = graph_rewrite(buf_exprs[b](f, r, c), pm_push_ranges, bottom_up=True)
    u = graph_rewrite(u, pm_strip_float_casts + symbolic)
    final_uops.append(u)

  stages = tuple(dict.fromkeys(x for u in final_uops for x in u.toposort() if x.op is Ops.STAGE))
  spec = SpecGraph(tuple(final_uops), stages, {}, tuple(final_shapes))
  return TraceResult(
    tuple(kernels),
    spec,
    _graph_report(kernels),
    tuple(o for lk in kernels for o in lk.opaque),
  )
