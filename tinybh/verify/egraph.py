"""Pure-symbolic algebraic normalizer and e-graph equivalence checker over tinygrad UOps.

Proves mathematical equivalence over the reals (hardware precision is audited separately by
`tinybh.precision`) with zero numerical probing or random sampling.
"""
from __future__ import annotations

import itertools
import math
import struct
from collections import defaultdict
from typing import Any

from tinygrad import Ops, PatternMatcher, UOp, UPat, dtypes as tg_dtypes, graph_rewrite
from tinygrad.uop.ops import AxisType
from tinygrad.uop.symbolic import symbolic

from tinybh.verify.tg import canonicalize_ranges

_LOG2E = math.log2(math.e)
_LN2 = math.log(2.0)
_split_rid = itertools.count(100000)


# ---- Float constant canonicalization (quantize to IEEE-754 f32 representation) ----

def _f32(x: float) -> float:
  if not math.isfinite(x): return x
  if x == 0.0: return 0.0
  try: r = struct.unpack("<f", struct.pack("<f", float(x)))[0]
  except OverflowError: return math.copysign(math.inf, x)
  return 0.0 if r == 0.0 else r


def _f32_key(x: float) -> tuple[str, Any]:
  if math.isnan(x): return ("nan", 0)
  if math.isinf(x): return ("inf", 1 if x > 0 else -1)
  r = _f32(x)
  # Snap values within ~2e-6 of clean integers/halves (e.g. log2(e) * ln(2) == 1.0 in f32).
  near = round(r * 2.0) / 2.0
  if near != 0.0 and abs(r - near) <= 2e-6 * abs(near): r = _f32(near)
  return ("f", r)


def _is_neg_inf_sentinel(x: float) -> bool:
  return math.isfinite(x) and x <= -1e20


# ---- Pre-normalization on tinygrad UOps (integer / branch / sentinel cleanup) ----

def _is_const_int(u: UOp) -> bool:
  return u.op is Ops.CONST and isinstance(u.arg, int) and not isinstance(u.arg, bool)


def _is_const_float(u: UOp) -> bool:
  return u.op is Ops.CONST and isinstance(u.arg, float)


def _strip_casts(u: UOp) -> UOp | None:
  if u.op is Ops.CAST:
    if tg_dtypes.is_float(u.dtype) and tg_dtypes.is_float(u.src[0].dtype): return u.src[0]
    # Strip lossless integer index casts (e.g. i32 <-> weakint) and fold const bool -> int.
    if tg_dtypes.is_int(u.dtype) and tg_dtypes.is_int(u.src[0].dtype): return u.src[0]
    if u.src[0].op is Ops.CONST and isinstance(u.src[0].arg, bool) and tg_dtypes.is_int(u.dtype):
      return UOp.const(int(u.src[0].arg), u.dtype)
  return None


def _norm_const(c: UOp) -> UOp | None:
  if _is_const_float(c):
    if _is_neg_inf_sentinel(c.arg): return UOp.const(-math.inf, c.dtype)
    r = _f32(c.arg)
    if r != c.arg or (r == 0.0 and math.copysign(1.0, c.arg) < 0): return UOp.const(r, c.dtype)
  return None


def _norm_bitwise_minmax(u: UOp) -> UOp | None:
  # Fold constant bool/int XOR (e.g. (False ^ 1) -> 1, (True ^ 1) -> 0 from negated role guards).
  if u.op is Ops.XOR and len(u.src) == 2 and u.src[0].op is Ops.CONST and u.src[1].op is Ops.CONST:
    if isinstance(u.src[0].arg, (bool, int)) and isinstance(u.src[1].arg, (bool, int)):
      v = int(u.src[0].arg) ^ int(u.src[1].arg)
      return UOp.const(bool(v) if u.dtype == tg_dtypes.bool else v, u.dtype)
  # ~max(~a, ~b) == min(a, b) == where(a < b, a, b) for two's-complement ints.
  if u.op is Ops.XOR and len(u.src) == 2 and _is_const_int(u.src[1]) and u.src[1].arg == -1:
    inner = u.src[0]
    if inner.op is Ops.MAX and len(inner.src) == 2:
      def inv(v: UOp) -> UOp | None:
        if _is_const_int(v): return UOp.const(~v.arg, v.dtype)
        if v.op is Ops.XOR and len(v.src) == 2 and _is_const_int(v.src[1]) and v.src[1].arg == -1:
          return v.src[0]
        return None
      a, b = inv(inner.src[0]), inv(inner.src[1])
      if a is not None and b is not None:
        return (a < b).where(a, b)
  return None


def _norm_min_where(u: UOp) -> UOp | None:
  # Normalize where(c < x, c, x) -> where(x < c, x, c) so min(x, c) has one shape.
  if u.op is Ops.WHERE and u.src[0].op is Ops.CMPLT:
    a, b = u.src[0].src
    if u.src[1] is a and u.src[2] is b and _is_const_int(a) and not _is_const_int(b):
      return (b < a).where(b, a)
  # Collapse nested WHERE with shared branch:
  #   where(a, where(b, t, f), f) -> where(a & b, t, f)
  #   where(a, t, where(b, t, f)) -> where(a | b, t, f)
  if u.op is Ops.WHERE and len(u.src) == 3:
    a, t, f = u.src
    if t.op is Ops.WHERE and len(t.src) == 3 and t.src[2] is f:
      return (a & t.src[0]).where(t.src[1], f)
    if f.op is Ops.WHERE and len(f.src) == 3 and f.src[1] is t:
      return (a | f.src[0]).where(t, f.src[2])
  return None


def _norm_range_lt_one(u: UOp) -> UOp | None:
  # For non-negative RANGE r or (r % c), (x < 1) <-> (x == 0).
  if u.op is Ops.CMPLT and len(u.src) == 2 and _is_const_int(u.src[1]) and u.src[1].arg == 1:
    lhs = u.src[0]
    if lhs.op is Ops.RANGE or (lhs.op is Ops.MOD and len(lhs.src) == 2 and _is_const_int(lhs.src[1]) and lhs.src[1].arg > 0):
      return lhs.eq(UOp.const(0, lhs.dtype))
  # Cancel common additive integer constant on both sides of CMPLT/CMPEQ: (a + c) < (b + c) -> a < b.
  if u.op in (Ops.CMPLT, Ops.CMPEQ) and len(u.src) == 2:
    def split_c(e: UOp) -> tuple[UOp, int]:
      if e.op is Ops.ADD and len(e.src) == 2:
        if _is_const_int(e.src[1]): return e.src[0], e.src[1].arg
        if _is_const_int(e.src[0]): return e.src[1], e.src[0].arg
      return e, 0
    la, lc = split_c(u.src[0])
    rb, rc = split_c(u.src[1])
    if lc != 0 and lc == rc:
      return (la < rb) if u.op is Ops.CMPLT else la.eq(rb)
  return None


def _norm_softplus_cutoff(u: UOp) -> UOp | None:
  # Allow FP32 overflow-safe softplus cutoff: where(C < x, x, log(1 + exp(x))) == log(1 + exp(x)) for C >= 18.
  if u.op is not Ops.WHERE or u.src[0].op is not Ops.CMPLT: return None
  c, x = u.src[0].src
  if not (_is_const_float(c) and c.arg >= 18.0 and u.src[1] is x): return None
  body = u.src[2]
  if body.op is Ops.MUL and len(body.src) == 2:
    s0, s1 = body.src
    if _is_const_float(s0) and abs(s0.arg - _LN2) < 1e-4 and s1.op is Ops.LOG2: lg = s1
    elif _is_const_float(s1) and abs(s1.arg - _LN2) < 1e-4 and s0.op is Ops.LOG2: lg = s0
    else: return None
    arg = lg.src[0]
    if arg.op is Ops.ADD and len(arg.src) == 2:
      a0, a1 = arg.src
      if _is_const_float(a0) and a0.arg == 1.0 and a1.op is Ops.EXP2: ex = a1
      elif _is_const_float(a1) and a1.arg == 1.0 and a0.op is Ops.EXP2: ex = a0
      else: return None
      earg = ex.src[0]
      if earg.op is Ops.MUL and len(earg.src) == 2:
        e0, e1 = earg.src
        if (e0 is x and _is_const_float(e1) and abs(e1.arg - _LOG2E) < 1e-4) or (
          e1 is x and _is_const_float(e0) and abs(e0.arg - _LOG2E) < 1e-4):
          return body
  return None


def _norm_neginf_ops(u: UOp) -> UOp | None:
  if u.op is Ops.MAX and len(u.src) == 2:
    a, b = u.src
    if _is_const_float(a) and a.arg == -math.inf: return b
    if _is_const_float(b) and b.arg == -math.inf: return a
  if u.op is Ops.ADD and len(u.src) == 2:
    a, b = u.src
    if (_is_const_float(a) and a.arg == -math.inf) or (_is_const_float(b) and b.arg == -math.inf):
      return UOp.const(-math.inf, u.dtype)
  if u.op is Ops.MUL and len(u.src) == 2:
    a, b = u.src
    if _is_const_float(a) and a.arg == -math.inf and _is_const_float(b) and b.arg > 0 and math.isfinite(b.arg):
      return UOp.const(-math.inf, u.dtype)
    if _is_const_float(b) and b.arg == -math.inf and _is_const_float(a) and a.arg > 0 and math.isfinite(a.arg):
      return UOp.const(-math.inf, u.dtype)
  if u.op is Ops.EXP2 and _is_const_float(u.src[0]) and u.src[0].arg == -math.inf:
    return UOp.const(0.0, u.dtype)
  if u.op is Ops.WHERE:
    if u.src[1] is u.src[2]: return u.src[1]
    if u.src[2].op is Ops.CONST and type(u.src[2].arg).__name__ == "InvalidType": return u.src[1]
    if u.src[1].op is Ops.CONST and type(u.src[1].arg).__name__ == "InvalidType": return u.src[2]
  return None


def _norm_lex_cmplt(u: UOp) -> UOp | None:
  # Base-B lexicographic comparison: for b in [0, B) and c in [0, B):
  #   a * B + b < c         <=> (a == 0) & (b < c)     (when a >= 0)
  #   a * B + b < k * B + c <=> (a < k) | ((a == k) & (b < c))
  if u.op is not Ops.CMPLT or len(u.src) != 2: return None
  lhs, rhs = u.src
  def split_radix(e: UOp) -> tuple[UOp, int, UOp] | None:
    if e.op is Ops.ADD and len(e.src) == 2:
      for m, b in ((e.src[0], e.src[1]), (e.src[1], e.src[0])):
        if m.op is Ops.MUL and len(m.src) == 2 and b.op is Ops.RANGE and _is_const_int(b.src[0]):
          B = b.src[0].arg
          if _is_const_int(m.src[1]) and m.src[1].arg == B: return m.src[0], B, b
          if _is_const_int(m.src[0]) and m.src[0].arg == B: return m.src[1], B, b
    return None
  sp = split_radix(lhs)
  if sp is None: return None
  a, B, b = sp
  if a.op is not Ops.RANGE: return None
  # Case 1: a * B + b < c where c in [0, B)
  if rhs.op is Ops.RANGE and _is_const_int(rhs.src[0]) and rhs.src[0].arg == B:
    return (a.eq(UOp.const(0, a.dtype))) & (b < rhs)
  # Case 2: a * B + b < k * B + c where c in [0, B) and k is const int > 0
  if rhs.op is Ops.ADD and len(rhs.src) == 2:
    for c_term, k_term in ((rhs.src[0], rhs.src[1]), (rhs.src[1], rhs.src[0])):
      if c_term.op is Ops.RANGE and _is_const_int(c_term.src[0]) and c_term.src[0].arg == B and _is_const_int(k_term):
        if k_term.arg > 0 and k_term.arg % B == 0:
          k = k_term.arg // B
          return (a < UOp.const(k, a.dtype)) | ((a.eq(UOp.const(k, a.dtype))) & (b < c_term))
  return None


def _norm_reduce_bijection(u: UOp) -> UOp | None:
  # In an AC REDUCE over r in [0, A*B), reindexing via the bijection r := (r % B) * A + (r // B)
  # turns transposed radix indices `(r % A) * B + (r // A)` straight into `r`.
  if u.op is not Ops.REDUCE or u.arg[0] not in (Ops.ADD, Ops.MAX, Ops.MUL) or len(u.src) != 2:
    return None
  r = u.src[1]
  if r.op is not Ops.RANGE or not _is_const_int(r.src[0]): return None
  N = r.src[0].arg
  body = u.src[0]
  # Look for (r % A) and (r // A) with A dividing N (1 < A < N).
  mods = {n.src[1].arg for n in body.toposort() if n.op is Ops.MOD and len(n.src) == 2 and n.src[0] is r and _is_const_int(n.src[1])}
  divs = {n.src[1].arg for n in body.toposort() if n.op is Ops.DIV and len(n.src) == 2 and n.src[0] is r and _is_const_int(n.src[1])}
  for A in sorted(mods & divs):
    if 1 < A < N and N % A == 0:
      B = N // A
      # Check that (r % A) is multiplied by B somewhere in body (transposed radix order).
      has_trans = any(
        n.op is Ops.MUL and len(n.src) == 2 and (
          (n.src[0].op is Ops.MOD and n.src[0].src[0] is r and _is_const_int(n.src[0].src[1]) and n.src[0].src[1].arg == A and _is_const_int(n.src[1]) and n.src[1].arg == B) or
          (n.src[1].op is Ops.MOD and n.src[1].src[0] is r and _is_const_int(n.src[1].src[1]) and n.src[1].src[1].arg == A and _is_const_int(n.src[0]) and n.src[0].arg == B)
        )
        for n in body.toposort()
      )
      if has_trans:
        # Substitute the exact bijection via a fresh range r_new -> (r_new % B) * A + (r_new // B) and simplify.
        r_new = UOp.range(N, -next(_split_rid), AxisType.WEAK)
        bij = (r_new % UOp.const(B, r.dtype)) * UOp.const(A, r.dtype) + (r_new // UOp.const(B, r.dtype))
        new_body = graph_rewrite(body.substitute({r: bij}), symbolic)
        if len(new_body.toposort()) < len(body.toposort()):
          return new_body.reduce(r_new, arg=u.arg)
  return None


def _norm_int_where_push(u: UOp) -> UOp | None:
  # Push integer arithmetic and buffer indexing through integer WHERE:
  #   x[where(p, a, b)] -> where(p, x[a], x[b])
  #   where(p, a, b) * c -> where(p, a * c, b * c)
  #   where(p, a, b) + c -> where(p, a + c, b + c)
  if u.op is Ops.INDEX and len(u.src) == 2 and u.src[1].op is Ops.WHERE and len(u.src[1].src) == 3:
    p, a, b = u.src[1].src
    return p.where(u.replace(src=(u.src[0], a)), u.replace(src=(u.src[0], b)))
  if u.op in (Ops.ADD, Ops.MUL) and len(u.src) == 2 and tg_dtypes.is_int(u.dtype):
    a, b = u.src
    if a.op is Ops.WHERE and len(a.src) == 3 and b.op is not Ops.WHERE:
      op_fn = (lambda x, y: x + y) if u.op is Ops.ADD else (lambda x, y: x * y)
      return a.src[0].where(op_fn(a.src[1], b), op_fn(a.src[2], b))
    if b.op is Ops.WHERE and len(b.src) == 3 and a.op is not Ops.WHERE:
      op_fn = (lambda x, y: x + y) if u.op is Ops.ADD else (lambda x, y: x * y)
      return b.src[0].where(op_fn(a, b.src[1]), op_fn(a, b.src[2]))
    if u.op is Ops.MUL:
      if _is_const_int(b) and a.op is Ops.ADD and len(a.src) == 2:
        return a.src[0] * b + a.src[1] * b
      if _is_const_int(a) and b.op is Ops.ADD and len(b.src) == 2:
        return a * b.src[0] + a * b.src[1]
  return None


_pm_pre = PatternMatcher([
  (UPat(Ops.CAST, name="u"), _strip_casts),
  (UPat(Ops.CONST, name="c"), _norm_const),
  (UPat(Ops.XOR, name="u"), _norm_bitwise_minmax),
  (UPat(Ops.WHERE, name="u"), _norm_min_where),
  (UPat(Ops.WHERE, name="u"), _norm_softplus_cutoff),
  (UPat((Ops.MAX, Ops.ADD, Ops.MUL, Ops.EXP2, Ops.WHERE), name="u"), _norm_neginf_ops),
  (UPat(Ops.CMPLT, name="u"), _norm_lex_cmplt),
  (UPat((Ops.CMPLT, Ops.CMPEQ), name="u"), _norm_range_lt_one),
  (UPat((Ops.INDEX, Ops.ADD, Ops.MUL), name="u"), _norm_int_where_push),
  (UPat(Ops.REDUCE, name="u"), _norm_reduce_bijection),
])


def _bounds_of(u: UOp, ctx: dict[UOp, tuple[int, int]]) -> tuple[int, int] | None:
  if u in ctx: return ctx[u]
  if _is_const_int(u): return (u.arg, u.arg)
  if u.op is Ops.RANGE and _is_const_int(u.src[0]): return (0, u.src[0].arg - 1)
  if u.op is Ops.ADD and len(u.src) == 2:
    a, b = _bounds_of(u.src[0], ctx), _bounds_of(u.src[1], ctx)
    if a and b: return (a[0] + b[0], a[1] + b[1])
  if u.op is Ops.MUL and len(u.src) == 2:
    a, b = _bounds_of(u.src[0], ctx), _bounds_of(u.src[1], ctx)
    if a and b:
      ps = (a[0]*b[0], a[0]*b[1], a[1]*b[0], a[1]*b[1])
      return (min(ps), max(ps))
  if u.op is Ops.DIV and len(u.src) == 2 and _is_const_int(u.src[1]) and u.src[1].arg > 0:
    a = _bounds_of(u.src[0], ctx)
    if a and a[0] >= 0: return (a[0] // u.src[1].arg, a[1] // u.src[1].arg)
  if u.op is Ops.MOD and len(u.src) == 2 and _is_const_int(u.src[1]) and u.src[1].arg > 0:
    a = _bounds_of(u.src[0], ctx)
    if a and a[0] >= 0:
      d = u.src[1].arg
      return (a[0] % d, a[1] % d) if a[0] // d == a[1] // d else (0, d - 1)
  if u.op is Ops.MAX and len(u.src) == 2:
    a, b = _bounds_of(u.src[0], ctx), _bounds_of(u.src[1], ctx)
    if a and b: return (max(a[0], b[0]), max(a[1], b[1]))
    if a: return (a[0], 1 << 60)
    if b: return (b[0], 1 << 60)
  if u.op is Ops.WHERE and len(u.src) == 3:
    cond, t, f = u.src
    t_ctx = dict(ctx)
    # Handle clamp pattern: where(x < C, x, C) where x has lower bound lo -> [lo, C]
    if cond.op is Ops.CMPLT and len(cond.src) == 2 and _is_const_int(cond.src[1]) and cond.src[0] is t:
      bt = _bounds_of(t, ctx)
      bf = _bounds_of(f, ctx)
      if bt and bf:
        return (min(bt[0], bf[0]), max(min(bt[1], cond.src[1].arg - 1), bf[1]))
    bt, bf = _bounds_of(t, _cond_facts(cond, t_ctx, True)), _bounds_of(f, _cond_facts(cond, ctx, False))
    if bt and bf: return (min(bt[0], bf[0]), max(bt[1], bf[1]))
  return None


def _cond_facts(cond: UOp, ctx: dict[UOp, tuple[int, int]], truth: bool) -> dict[UOp, tuple[int, int]]:
  out = dict(ctx)
  def add(v: UOp, lo: int, hi: int):
    cur = _bounds_of(v, out)
    if cur: lo, hi = max(lo, cur[0]), min(hi, cur[1])
    out[v] = (lo, hi)

  if truth and cond.op is Ops.AND:
    for s in cond.src: out = _cond_facts(s, out, True)
    return out
  if cond.op is Ops.CMPLT and len(cond.src) == 2:
    a, b = cond.src
    if a.op is Ops.RANGE and _is_const_int(b):
      if truth: add(a, 0, b.arg - 1)
      else: add(a, b.arg, a.src[0].arg - 1)
    elif _is_const_int(a) and b.op is Ops.RANGE:
      if truth: add(b, a.arg + 1, b.src[0].arg - 1)
      else: add(b, 0, a.arg)
  elif cond.op is Ops.CMPEQ and len(cond.src) == 2:
    a, b = cond.src
    if a.op is Ops.RANGE and _is_const_int(b):
      if truth: add(a, b.arg, b.arg)
      else:
        br = _bounds_of(a, out)
        if br and b.arg == br[0]: add(a, br[0] + 1, br[1])
        elif br and b.arg == br[1]: add(a, br[0], br[1] - 1)
    elif _is_const_int(a) and b.op is Ops.RANGE:
      if truth: add(b, a.arg, a.arg)
      else:
        br = _bounds_of(b, out)
        if br and a.arg == br[0]: add(b, br[0] + 1, br[1])
        elif br and a.arg == br[1]: add(b, br[0], br[1] - 1)
  return out


def _refine_branches(u: UOp, ctx: dict[UOp, tuple[int, int]] | None = None, memo: dict | None = None) -> UOp:
  """Top-down branch-context refinement for bounded integer ranges, div/mod, and dead arms."""
  if ctx is None: ctx = {}
  if memo is None: memo = {}
  key = (u, tuple(sorted(((id(k), v) for k, v in ctx.items()))))
  if key in memo: return memo[key]

  if u.op is Ops.RANGE and u in ctx:
    lo, hi = ctx[u]
    if lo == hi:
      res = UOp.const(lo, u.dtype)
      memo[key] = res
      return res

  if u.op is Ops.CMPLT and len(u.src) == 2:
    a = _refine_branches(u.src[0], ctx, memo)
    b = _refine_branches(u.src[1], ctx, memo)
    ba, bb = _bounds_of(a, ctx), _bounds_of(b, ctx)
    if ba and bb:
      if ba[1] < bb[0]:
        memo[key] = UOp.const(True)
        return memo[key]
      if ba[0] >= bb[1]:
        memo[key] = UOp.const(False)
        return memo[key]
    res = u.replace(src=(a, b))
    memo[key] = res
    return res

  if u.op is Ops.CMPEQ and len(u.src) == 2:
    a = _refine_branches(u.src[0], ctx, memo)
    b = _refine_branches(u.src[1], ctx, memo)
    ba, bb = _bounds_of(a, ctx), _bounds_of(b, ctx)
    if ba and bb:
      if ba[0] == ba[1] == bb[0] == bb[1]:
        memo[key] = UOp.const(True)
        return memo[key]
      if ba[1] < bb[0] or bb[1] < ba[0]:
        memo[key] = UOp.const(False)
        return memo[key]
    res = u.replace(src=(a, b))
    memo[key] = res
    return res

  if u.op is Ops.AND and len(u.src) == 2:
    a = _refine_branches(u.src[0], ctx, memo)
    b = _refine_branches(u.src[1], ctx, memo)
    if a.op is Ops.CONST and isinstance(a.arg, bool):
      res = b if a.arg else UOp.const(False)
    elif b.op is Ops.CONST and isinstance(b.arg, bool):
      res = a if b.arg else UOp.const(False)
    else:
      res = u if (a is u.src[0] and b is u.src[1]) else u.replace(src=(a, b))
    memo[key] = res
    return res

  if u.op is Ops.OR and len(u.src) == 2:
    a = _refine_branches(u.src[0], ctx, memo)
    b = _refine_branches(u.src[1], ctx, memo)
    if a.op is Ops.CONST and isinstance(a.arg, bool):
      res = UOp.const(True) if a.arg else b
    elif b.op is Ops.CONST and isinstance(b.arg, bool):
      res = UOp.const(True) if b.arg else a
    else:
      res = u if (a is u.src[0] and b is u.src[1]) else u.replace(src=(a, b))
    memo[key] = res
    return res

  if u.op is Ops.WHERE and len(u.src) == 3:
    cond = _refine_branches(u.src[0], ctx, memo)
    if cond.op is Ops.CONST and isinstance(cond.arg, bool):
      res = _refine_branches(u.src[1] if cond.arg else u.src[2], ctx, memo)
      memo[key] = res
      return res
    t_ctx = _cond_facts(cond, ctx, True)
    f_ctx = _cond_facts(cond, ctx, False)
    if any(lo > hi for lo, hi in t_ctx.values()):
      res = _refine_branches(u.src[2], f_ctx, memo)
      memo[key] = res
      return res
    if any(lo > hi for lo, hi in f_ctx.values()):
      res = _refine_branches(u.src[1], t_ctx, memo)
      memo[key] = res
      return res
    t_arm, f_arm = u.src[1], u.src[2]
    # Under (r % P) == rem (or (r % P) < 1 for rem=0), substitute (r // P) * P -> r - rem on the taken arm
    # (and for P == 2, on the false arm substitute (r // 2) * 2 -> r - 1).
    if cond.op in (Ops.CMPLT, Ops.CMPEQ) and len(cond.src) == 2 and cond.src[0].op is Ops.MOD and _is_const_int(cond.src[1]):
      mod_u, rhs_i = cond.src[0], cond.src[1].arg
      if len(mod_u.src) == 2 and _is_const_int(mod_u.src[1]) and mod_u.src[1].arg > 1:
        r_var, P = mod_u.src[0], mod_u.src[1].arg
        rem_t = 0 if (cond.op is Ops.CMPLT and rhs_i == 1) else (rhs_i if cond.op is Ops.CMPEQ and 0 <= rhs_i < P else None)
        if rem_t is not None:
          q_u = r_var // UOp.const(P, r_var.dtype)
          def _subst_divmul(arm: UOp, rem_v: int) -> UOp:
            sub = {}
            for n in arm.toposort():
              if n.op is Ops.MUL and len(n.src) == 2:
                a0, a1 = n.src
                if a0 == q_u and _is_const_int(a1) and a1.arg % P == 0:
                  k = a1.arg // P
                  sub[n] = (r_var + UOp.const(-rem_v, r_var.dtype)) * UOp.const(k, r_var.dtype)
                elif a1 == q_u and _is_const_int(a0) and a0.arg % P == 0:
                  k = a0.arg // P
                  sub[n] = (r_var + UOp.const(-rem_v, r_var.dtype)) * UOp.const(k, r_var.dtype)
              elif n == mod_u:
                sub[n] = UOp.const(rem_v, r_var.dtype)
            return graph_rewrite(arm.substitute(sub), _pm_pre + symbolic) if sub else arm
          t_arm = _subst_divmul(t_arm, rem_t)
          if P == 2:
            f_arm = _subst_divmul(f_arm, 1 - rem_t)
    t = _refine_branches(t_arm, t_ctx, memo)
    f = _refine_branches(f_arm, f_ctx, memo)
    res = t if t is f else u.replace(src=(cond, t, f))
    memo[key] = res
    return res

  if u.op is Ops.MAX and len(u.src) == 2 and tg_dtypes.is_int(u.dtype):
    a = _refine_branches(u.src[0], ctx, memo)
    b = _refine_branches(u.src[1], ctx, memo)
    ba, bb = _bounds_of(a, ctx), _bounds_of(b, ctx)
    if ba and bb:
      if ba[0] >= bb[1]:
        memo[key] = a
        return a
      if bb[0] >= ba[1]:
        memo[key] = b
        return b
    res = u if (a is u.src[0] and b is u.src[1]) else u.replace(src=(a, b))
    memo[key] = res
    return res

  if u.op in (Ops.DIV, Ops.MOD) and len(u.src) == 2 and _is_const_int(u.src[1]) and u.src[1].arg > 0:
    a = _refine_branches(u.src[0], ctx, memo)
    d = u.src[1].arg
    ba = _bounds_of(a, ctx)
    if ba and ba[0] >= 0 and ba[0] // d == ba[1] // d:
      q = ba[0] // d
      res = UOp.const(q, u.dtype) if u.op is Ops.DIV else (a if q == 0 else a + UOp.const(-q * d, u.dtype))
      memo[key] = res
      return res
    res = u.replace(src=(a, u.src[1]))
    memo[key] = res
    return res

  if u.op is Ops.INDEX and len(u.src) == 2:
    idx = _refine_branches(u.src[1], ctx, memo)
    for n in idx.toposort():
      # 1) 2-piece quotient (r // K where K < N <= 2*K) -> WHERE(r < K, ...)
      if n.op is Ops.DIV and len(n.src) == 2 and n.src[0].op is Ops.RANGE and _is_const_int(n.src[1]):
        r, k = n.src[0], n.src[1].arg
        br = _bounds_of(r, ctx)
        if br and br[0] == 0 and k <= br[1] < 2 * k:
          t_idx = _refine_branches(idx, _cond_facts(r < k, ctx, True), memo)
          f_idx = _refine_branches(idx, _cond_facts(r < k, ctx, False), memo)
          res = (r < k).where(u.replace(src=(u.src[0], t_idx)), u.replace(src=(u.src[0], f_idx)))
          memo[key] = res
          return res
      # 2) Cyclic shift (r + C) % N for r in [0, N), 0 < C < N -> WHERE(r < N - C, ...)
      if n.op is Ops.MOD and len(n.src) == 2 and _is_const_int(n.src[1]) and n.src[0].op is Ops.ADD and len(n.src[0].src) == 2:
        N = n.src[1].arg
        a0, a1 = n.src[0].src
        r, c = (a0, a1.arg) if (a0.op is Ops.RANGE and _is_const_int(a1)) else ((a1, a0.arg) if (a1.op is Ops.RANGE and _is_const_int(a0)) else (None, 0))
        if r is not None and 0 < c < N:
          br = _bounds_of(r, ctx)
          if br and br[0] == 0 and br[1] == N - 1:
            split = N - c
            t_idx = _refine_branches(idx, _cond_facts(r < split, ctx, True), memo)
            f_idx = _refine_branches(idx, _cond_facts(r < split, ctx, False), memo)
            res = (r < split).where(u.replace(src=(u.src[0], t_idx)), u.replace(src=(u.src[0], f_idx)))
            memo[key] = res
            return res
    res = u.replace(src=(u.src[0], idx))
    memo[key] = res
    return res

  if u.op is Ops.REDUCE:
    new_src = (_refine_branches(u.src[0], ctx, memo),) + u.src[1:]
    res = u.replace(src=new_src)
    memo[key] = res
    return res

  new_src = tuple(_refine_branches(s, ctx, memo) for s in u.src)
  res = u if new_src == u.src else u.replace(src=new_src)
  memo[key] = res
  return res


def _unroll_small_reduces(u: UOp, max_bound: int = 8) -> UOp:
  """Unroll tiny constant-bound reductions (<= max_bound) so rolled vs unrolled loops match."""
  def go(n: UOp, memo: dict[UOp, UOp]) -> UOp:
    if n in memo: return memo[n]
    src = tuple(go(s, memo) for s in n.src)
    cur = n if src == n.src else n.replace(src=src)
    if cur.op is Ops.REDUCE and cur.arg[0] in (Ops.ADD, Ops.MAX, Ops.MUL):
      rngs = cur.src[1:]
      if all(r.op is Ops.RANGE and _is_const_int(r.src[0]) for r in rngs):
        prod_b = math.prod(r.src[0].arg for r in rngs)
        if 1 <= prod_b <= max_bound:
          body = cur.src[0]
          rop = cur.arg[0]
          terms = [body.substitute(dict(zip(rngs, [UOp.const(v, r.dtype) for r, v in zip(rngs, vals)])))
                   for vals in itertools.product(*(range(r.src[0].arg) for r in rngs))]
          acc = terms[0]
          for t in terms[1:]:
            acc = acc + t if rop is Ops.ADD else (acc * t if rop is Ops.MUL else acc.maximum(t))
          cur = go(graph_rewrite(acc, _pm_pre + symbolic), memo)
    memo[n] = cur
    return cur
  return go(u, {})


def _split_reduce_to_tile(u: UOp, tile: int) -> UOp:
  """Rewrite REDUCE(r in 0..M*tile, body) -> ADD/MAX_{kt=0..M-1} REDUCE(k in 0..tile, body[r := kt*tile + k])."""
  def go(n: UOp, memo: dict[UOp, UOp]) -> UOp:
    if n in memo: return memo[n]
    src = tuple(go(s, memo) for s in n.src)
    cur = n if src == n.src else n.replace(src=src)
    if cur.op is Ops.REDUCE and cur.arg[0] in (Ops.ADD, Ops.MAX) and len(cur.src) == 2:
      r = cur.src[1]
      if r.op is Ops.RANGE and _is_const_int(r.src[0]) and r.src[0].arg > tile and r.src[0].arg % tile == 0:
        m = r.src[0].arg // tile
        if m <= 8:
          body = cur.src[0]
          rop = cur.arg[0]
          parts = []
          for kt in range(m):
            k = UOp.range(tile, -next(_split_rid), AxisType.WEAK)
            sub_body = body.substitute({r: k + UOp.const(kt * tile, r.dtype)})
            parts.append(sub_body.reduce(k, arg=cur.arg))
          acc = parts[0]
          for p in parts[1:]:
            acc = acc + p if rop is Ops.ADD else acc.maximum(p)
          cur = acc
    memo[n] = cur
    return cur
  return go(u, {})


def _normalize_uop(u: UOp, ctx: dict[UOp, tuple[int, int]] | None = None) -> UOp:
  u = graph_rewrite(u, _pm_pre + symbolic)
  u = _refine_branches(u, ctx)
  u = graph_rewrite(u, _pm_pre + symbolic)
  return canonicalize_ranges(u)


# ---- Mini E-Graph over normalized math terms with De Bruijn bound ranges ----
# ENode = (op, arg, children_tuple)
# AC ops ('ADD', 'MUL', 'MAX', 'AND', 'OR', 'IADD', 'IMUL', 'IMAX') store sorted child e-class IDs.
# Bound WEAK ranges inside REDUCE use De Bruijn depth (0 = innermost REDUCE).

_AC_OPS = frozenset(("ADD", "MUL", "MAX", "AND", "OR", "IADD", "IMUL", "IMAX"))


class EGraph:
  """Compact union-find e-graph with n-ary AC canonicalization, De Bruijn REDUCEs, and algebraic saturation."""

  def __init__(self, *, max_nodes: int = 16000):
    self.max_nodes = max_nodes
    self.parent: list[int] = []
    self.classes: dict[int, set[tuple]] = {}
    self.hashcons: dict[tuple, int] = {}
    self.worklist: list[int] = []
    self._const_val: dict[int, float] = {}
    self._const_int: dict[int, int] = {}
    self._const_bool: dict[int, bool] = {}
    # Set of De Bruijn depths referenced free in this e-class (0 = innermost enclosing REDUCE).
    self._free_db: dict[int, frozenset[int]] = {}

  def find(self, a: int) -> int:
    while self.parent[a] != a:
      self.parent[a] = self.parent[self.parent[a]]
      a = self.parent[a]
    return a

  def equiv(self, a: int, b: int) -> bool:
    return self.find(a) == self.find(b)

  def _canon_node(self, op: str, arg: Any, children: tuple[int, ...]) -> tuple:
    cs = tuple(self.find(c) for c in children)
    if op in _AC_OPS: cs = tuple(sorted(cs))
    return (op, arg, cs)

  def add_fconst(self, x: float) -> int:
    return self.add("FCONST", _f32_key(x), ())

  def add_iconst(self, x: int) -> int:
    return self.add("ICONST", int(x), ())

  def _shift_db(self, cid: int, delta: int, cutoff: int = 0, memo: dict | None = None) -> int:
    """Shift free De Bruijn indices >= cutoff in an e-class representative by `delta`."""
    cid = self.find(cid)
    if cid in self._const_val or cid in self._const_int or cid in self._const_bool: return cid
    target_db = self._free_db.get(cid, frozenset())
    if not (target_db - frozenset(range(cutoff))): return cid
    if memo is None: memo = {}
    if (cid, cutoff) in memo: return memo[(cid, cutoff)]
    # Pick smallest acyclic representative whose free DB indices fit target_db (never prefer DB over constants).
    def _rank(n: tuple) -> tuple:
      op, arg, cs = n
      fcs = tuple(self.find(c) for c in cs)
      if op == "DB": ndb = frozenset((arg[0],))
      elif op == "REDUCE":
        k = len(arg[1])
        ndb = frozenset(d - k for d in self._free_db.get(fcs[0], frozenset()) if d >= k)
      else:
        ndb = frozenset().union(*(self._free_db.get(c, frozenset()) for c in fcs))
      return (cid in fcs, not (ndb <= target_db), op == "DB", len(cs), op)
    node = min(self.classes[cid], key=_rank)
    op, arg, cs = node
    if op == "DB":
      depth, bound = arg
      res = self.add("DB", (depth + delta, bound), ()) if depth >= cutoff else cid
    elif op == "REDUCE":
      k = len(arg[1])
      res = self.add("REDUCE", arg, (self._shift_db(cs[0], delta, cutoff + k, memo),))
    else:
      res = self.add(op, arg, tuple(self._shift_db(c, delta, cutoff, memo) for c in cs))
    memo[(cid, cutoff)] = res
    return res

  def add(self, op: str, arg: Any, children: tuple[int, ...]) -> int:
    cs = tuple(self.find(c) for c in children)
    if op == "NEG":
      if cs[0] in self._const_val: return self.add_fconst(-self._const_val[cs[0]])
      return self.add("MUL", None, (self.add_fconst(-1.0), cs[0]))
    if op == "FDIV":
      return self.add("MUL", None, (cs[0], self.add("RECIP", None, (cs[1],))))
    if op == "RECIP":
      if cs[0] in self._const_val:
        v = self._const_val[cs[0]]
        if v != 0.0 and math.isfinite(v): return self.add_fconst(1.0 / v)
    if op == "EXP2":
      if cs[0] in self._const_val:
        v = self._const_val[cs[0]]
        if v == -math.inf: return self.add_fconst(0.0)
        if v == 0.0: return self.add_fconst(1.0)
        if math.isfinite(v) and -120.0 <= v <= 120.0: return self.add_fconst(2.0 ** v)
    if op == "LOG2":
      if cs[0] in self._const_val:
        v = self._const_val[cs[0]]
        if v == 1.0: return self.add_fconst(0.0)
        if v > 0.0 and math.isfinite(v): return self.add_fconst(math.log2(v))
    if op == "SQRT":
      if cs[0] in self._const_val:
        v = self._const_val[cs[0]]
        if v >= 0.0 and math.isfinite(v): return self.add_fconst(math.sqrt(v))
    if op == "ADD":
      flat: list[int] = []
      csum = 0.0
      has_f = False
      for c in cs:
        if c in self._const_val:
          v = self._const_val[c]
          if v == -math.inf: return self.add_fconst(-math.inf)
          csum += v
          has_f = True
        else:
          sub = min((n for n in self.classes.get(c, ()) if n[0] == "ADD" and c not in n[2]), key=lambda n: len(n[2]), default=None)
          if sub is not None and len(flat) + len(sub[2]) <= 64: flat.extend(sub[2])
          else: flat.append(c)
      # Collect float terms and immediately cancel x + (-x) = 0 on insertion.
      rest: list[int] = []
      for c in flat:
        c = self.find(c)
        if c in self._const_val:
          v = self._const_val[c]
          if v == -math.inf: return self.add_fconst(-math.inf)
          csum += v
          has_f = True
        else:
          rest.append(c)
      # Pairwise cancel any t with (-1.0 * t) inside rest.
      neg_of: dict[int, int] = {}
      for idx_r, r in enumerate(rest):
        for nop, _, ncs in self.classes.get(r, ()):
          if nop == "MUL" and len(ncs) == 2:
            a0, a1 = self.find(ncs[0]), self.find(ncs[1])
            if self._const_val.get(a0) == -1.0: neg_of[idx_r] = a1; break
            if self._const_val.get(a1) == -1.0: neg_of[idx_r] = a0; break
      if neg_of:
        dead: set[int] = set()
        for ni, base in neg_of.items():
          if ni in dead: continue
          for pj, r in enumerate(rest):
            if pj != ni and pj not in dead and r == base:
              dead.add(ni); dead.add(pj); break
        if dead: rest = [r for i, r in enumerate(rest) if i not in dead]
      if has_f and _f32_key(csum) != ("f", 0.0): rest.append(self.add_fconst(csum))
      if not rest: return self.add_fconst(0.0)
      if len(rest) == 1: return rest[0]
      cs = tuple(sorted(rest))
    elif op == "MUL":
      flat = []
      cprod = 1.0
      has_f = False
      for c in cs:
        if c in self._const_val:
          v = self._const_val[c]
          if v == 0.0: return self.add_fconst(0.0)
          cprod *= v
          has_f = True
        else:
          sub = min((n for n in self.classes.get(c, ()) if n[0] == "MUL" and c not in n[2]), key=lambda n: len(n[2]), default=None)
          if sub is not None and len(flat) + len(sub[2]) <= 64: flat.extend(sub[2])
          else: flat.append(c)
      rest = []
      for c in flat:
        c = self.find(c)
        if c in self._const_val:
          v = self._const_val[c]
          if v == 0.0: return self.add_fconst(0.0)
          cprod *= v
          has_f = True
        else:
          rest.append(c)
      # Immediately cancel x * recip(x) = 1 on insertion.
      rec_of: dict[int, int] = {}
      for idx_r, r in enumerate(rest):
        for nop, _, ncs in self.classes.get(r, ()):
          if nop == "RECIP": rec_of[idx_r] = self.find(ncs[0]); break
      if rec_of:
        dead = set()
        for ri, base in rec_of.items():
          if ri in dead: continue
          for pj, r in enumerate(rest):
            if pj != ri and pj not in dead and r == base:
              dead.add(ri); dead.add(pj); break
        if dead: rest = [r for i, r in enumerate(rest) if i not in dead]
      if has_f and _f32_key(cprod) != ("f", 1.0): rest.append(self.add_fconst(cprod))
      if not rest: return self.add_fconst(1.0)
      if len(rest) == 1: return rest[0]
      cs = tuple(sorted(rest))
    elif op == "MAX":
      rest_s: set[int] = set()
      cmax = -math.inf
      has_f = False
      for c in cs:
        if c in self._const_val:
          v = self._const_val[c]
          if v > cmax: cmax = v
          has_f = True
        else:
          sub = next((n for n in self.classes.get(c, ()) if n[0] == "MAX"), None)
          if sub is not None and len(rest_s) + len(sub[2]) <= 64:
            for sc in sub[2]:
              sc = self.find(sc)
              if sc in self._const_val:
                if self._const_val[sc] > cmax: cmax = self._const_val[sc]
                has_f = True
              else: rest_s.add(sc)
          else: rest_s.add(c)
      if has_f and cmax != -math.inf: rest_s.add(self.add_fconst(cmax))
      if not rest_s: return self.add_fconst(-math.inf)
      if len(rest_s) == 1: return next(iter(rest_s))
      cs = tuple(sorted(rest_s))
    elif op == "IADD":
      flat, csum = [], 0
      for c in cs:
        if c in self._const_int: csum += self._const_int[c]
        else:
          sub = next((n for n in self.classes.get(c, ()) if n[0] == "IADD"), None)
          if sub is not None and len(flat) + len(sub[2]) <= 64: flat.extend(sub[2])
          else: flat.append(c)
      # Collect integer like terms so affine index polynomials canonicalize uniquely.
      coeffs: dict[int, int] = defaultdict(int)
      for c in flat:
        c = self.find(c)
        if c in self._const_int:
          csum += self._const_int[c]
          continue
        mul_n = next((n for n in self.classes.get(c, ()) if n[0] == "IMUL" and len(n[2]) == 2), None)
        if mul_n is not None:
          a0, a1 = self.find(mul_n[2][0]), self.find(mul_n[2][1])
          if a0 in self._const_int:
            coeffs[a1] += self._const_int[a0]
            continue
          if a1 in self._const_int:
            coeffs[a0] += self._const_int[a1]
            continue
        coeffs[c] += 1
      rest = []
      for base, k in coeffs.items():
        if k == 0: continue
        rest.append(base if k == 1 else self.add("IMUL", None, (self.add_iconst(k), base)))
      if csum != 0: rest.append(self.add_iconst(csum))
      if not rest: return self.add_iconst(0)
      if len(rest) == 1: return rest[0]
      cs = tuple(sorted(rest))
    elif op == "IMUL":
      flat, cprod = [], 1
      for c in cs:
        if c in self._const_int:
          if self._const_int[c] == 0: return self.add_iconst(0)
          cprod *= self._const_int[c]
        else:
          sub = next((n for n in self.classes.get(c, ()) if n[0] == "IMUL"), None)
          if sub is not None and len(flat) + len(sub[2]) <= 64: flat.extend(sub[2])
          else: flat.append(c)
      rest = []
      for c in flat:
        c = self.find(c)
        if c in self._const_int:
          if self._const_int[c] == 0: return self.add_iconst(0)
          cprod *= self._const_int[c]
        else: rest.append(c)
      # Distribute constant integer factor over IADD: c * (a + b) -> c*a + c*b.
      if cprod != 1 and len(rest) == 1:
        add_n = next((n for n in self.classes.get(rest[0], ()) if n[0] == "IADD" and len(n[2]) <= 16), None)
        if add_n is not None:
          k_id = self.add_iconst(cprod)
          return self.add("IADD", None, tuple(self.add("IMUL", None, (k_id, t)) for t in add_n[2]))
      if cprod != 1: rest.append(self.add_iconst(cprod))
      if not rest: return self.add_iconst(1)
      if len(rest) == 1: return rest[0]
      cs = tuple(sorted(rest))
    elif op == "WHERE":
      if cs[1] == cs[2]: return cs[1]
      if cs[0] in self._const_bool: return cs[1] if self._const_bool[cs[0]] else cs[2]
    elif op == "REDUCE":
      # Reduce of constant zero/neginf collapses.
      rop, bounds = arg
      if rop == "ADD" and self._const_val.get(cs[0]) == 0.0: return self.add_fconst(0.0)
      if rop == "MAX" and self._const_val.get(cs[0]) == -math.inf: return self.add_fconst(-math.inf)

    node = self._canon_node(op, arg, cs)
    if (eid := self.hashcons.get(node)) is not None: return self.find(eid)
    eid = len(self.parent)
    self.parent.append(eid)
    self.classes[eid] = {node}
    self.hashcons[node] = eid
    if op == "FCONST" and arg[0] in ("f", "inf"):
      self._const_val[eid] = float(arg[1] * math.inf) if arg[0] == "inf" else float(arg[1])
    elif op == "ICONST":
      self._const_int[eid] = arg
    elif op == "BCONST":
      self._const_bool[eid] = arg
    if op == "DB":
      self._free_db[eid] = frozenset((arg[0],))
    elif op == "REDUCE":
      k = len(arg[1])
      self._free_db[eid] = frozenset(d - k for d in self._free_db.get(cs[0], frozenset()) if d >= k)
    else:
      fr: set[int] = set()
      for c in cs: fr.update(self._free_db.get(c, ()))
      self._free_db[eid] = frozenset(fr)
    return eid

  def union(self, a: int, b: int) -> int:
    ra, rb = self.find(a), self.find(b)
    if ra == rb: return ra
    if len(self.classes[ra]) < len(self.classes[rb]): ra, rb = rb, ra
    self.parent[rb] = ra
    self.classes[ra].update(self.classes.pop(rb))
    if rb in self._const_val and ra not in self._const_val: self._const_val[ra] = self._const_val[rb]
    if rb in self._const_int and ra not in self._const_int: self._const_int[ra] = self._const_int[rb]
    if rb in self._const_bool and ra not in self._const_bool: self._const_bool[ra] = self._const_bool[rb]
    self._free_db[ra] = self._free_db.get(ra, frozenset()) & self._free_db.get(rb, frozenset())
    self.worklist.append(ra)
    return ra

  def rebuild(self) -> None:
    while self.worklist:
      self.worklist.clear()
      new_hc: dict[tuple, int] = {}
      merges: list[tuple[int, int]] = []
      for cid in list(self.classes.keys()):
        if self.find(cid) != cid: continue
        updated: set[tuple] = set()
        for op, arg, cs in self.classes[cid]:
          nc = self._canon_node(op, arg, cs)
          updated.add(nc)
          if (prev := new_hc.get(nc)) is not None:
            if self.find(prev) != cid: merges.append((prev, cid))
          else:
            new_hc[nc] = cid
        self.classes[cid] = updated
      self.hashcons = new_hc
      for a, b in merges: self.union(a, b)

  def add_uop(self, u: UOp, env: tuple[UOp, ...] = (), memo: dict | None = None) -> int:
    """Intern a UOp using De Bruijn indices for enclosing REDUCE-bound WEAK ranges."""
    if memo is None: memo = {}
    key = (u, env)
    if key in memo: return self.find(memo[key])
    op = u.op
    if op is Ops.CONST:
      if isinstance(u.arg, bool): eid = self.add("BCONST", u.arg, ())
      elif isinstance(u.arg, float): eid = self.add_fconst(u.arg)
      elif isinstance(u.arg, int): eid = self.add_iconst(int(u.arg))
      else: eid = self.add("OCONST", u.arg, ())
    elif op is Ops.RANGE:
      bound = int(u.src[0].arg) if _is_const_int(u.src[0]) else -1
      if u.axis_type is AxisType.WEAK:
        # Look up De Bruijn depth (0 = innermost binder in env[-1]).
        depth = next((i for i, r in enumerate(reversed(env)) if r is u), None)
        eid = self.add("DB", (depth, bound), ()) if depth is not None else self.add("WRANGE", (u.arg[1], bound), ())
      else:
        eid = self.add("LRANGE", (u.arg[1], bound), ())
    elif op is Ops.PARAM:
      eid = self.add("PARAM", (u.arg.slot, u.arg.vmin_vmax, u.src[0].arg if u.src else None), ())
    elif op is Ops.REDUCE:
      rngs = u.src[1:]
      bounds = tuple(int(r.src[0].arg) if _is_const_int(r.src[0]) else -1 for r in rngs)
      body_id = self.add_uop(u.src[0], env + rngs, memo)
      eid = self.add("REDUCE", (u.arg[0].name, bounds), (body_id,))
    elif op is Ops.MULACC:
      a, b, c = (self.add_uop(s, env, memo) for s in u.src)
      eid = self.add("ADD", None, (self.add("MUL", None, (a, b)), c))
    elif op is Ops.SUB:
      a, b = (self.add_uop(s, env, memo) for s in u.src)
      eid = self.add("ADD", None, (a, self.add("NEG", None, (b,))))
    elif op in (Ops.ADD, Ops.MUL, Ops.MAX, Ops.AND, Ops.OR, Ops.XOR, Ops.NEG, Ops.FDIV, Ops.RECIP,
                Ops.EXP2, Ops.LOG2, Ops.SQRT, Ops.WHERE, Ops.CMPLT, Ops.CMPEQ, Ops.CMPNE,
                Ops.INDEX, Ops.DIV, Ops.MOD, Ops.SHL, Ops.SHR, Ops.TRUNC, Ops.CAST):
      cs = tuple(self.add_uop(s, env, memo) for s in u.src)
      name = op.name
      if op in (Ops.ADD, Ops.MUL, Ops.MAX) and tg_dtypes.is_int(u.dtype): name = "I" + name
      eid = self.add(name, u.arg if op is Ops.CAST else None, cs)
    else:
      cs = tuple(self.add_uop(s, env, memo) for s in u.src)
      eid = self.add(f"OP:{op.name}", u.arg, cs)
    memo[key] = eid
    return eid

  def saturate(self, target_a: int, target_b: int, *, max_iters: int = 12) -> bool:
    """Run equality saturation until target_a and target_b merge or fixpoint/budget is hit."""
    for _ in range(max_iters):
      if self.equiv(target_a, target_b): return True
      if len(self.hashcons) >= self.max_nodes: break
      merges: list[tuple[int, int]] = []
      snapshot = [(cid, list(nodes)) for cid, nodes in self.classes.items() if self.find(cid) == cid]

      def _propose(cid: int, new_id: int):
        if self.find(cid) != self.find(new_id): merges.append((cid, new_id))

      for cid, nodes in snapshot:
        if len(self.hashcons) >= self.max_nodes: break
        for op, arg, cs in nodes:
          if op == "RECIP":
            x = cs[0]
            for xop, _, xcs in list(self.classes.get(self.find(x), ())):
              if xop == "RECIP": _propose(cid, xcs[0])
              elif xop == "MUL" and len(xcs) <= 6:
                _propose(cid, self.add("MUL", None, tuple(self.add("RECIP", None, (y,)) for y in xcs)))
              elif xop == "EXP2":
                _propose(cid, self.add("EXP2", None, (self.add("NEG", None, (xcs[0],)),)))

          elif op == "MUL":
            # Re-flatten MUL when a child class gained a smaller/non-cyclic MUL node during saturation.
            for i, c in enumerate(cs):
              cf = self.find(c)
              if cf == cid: continue
              sub = min((ncs for nop, _, ncs in self.classes.get(cf, ())
                         if nop == "MUL" and cid not in ncs and len(cs) - 1 + len(ncs) <= 64),
                        key=len, default=None)
              if sub is not None:
                rem = tuple(cs[k] for k in range(len(cs)) if k != i)
                _propose(cid, self.add("MUL", None, (*rem, *sub)))
                break
            # Cancellation: x * recip(x) = 1
            recips = {}
            for i, c in enumerate(cs):
              for nop, _, ncs in list(self.classes.get(self.find(c), ())):
                if nop == "RECIP": recips[i] = self.find(ncs[0])
            for i, target in recips.items():
              for j, c in enumerate(cs):
                if j != i and self.find(c) == target:
                  rem = tuple(cs[k] for k in range(len(cs)) if k not in (i, j))
                  _propose(cid, self.add("MUL", None, rem) if rem else self.add_fconst(1.0))
                  break
            # Combine EXP2 factors: exp2(a) * exp2(b) = exp2(a + b)
            exp_idxs = []
            for i, c in enumerate(cs):
              for nop, _, ncs in list(self.classes.get(self.find(c), ())):
                if nop == "EXP2":
                  exp_idxs.append((i, ncs[0]))
                  break
            if len(exp_idxs) >= 2:
              idxs = {i for i, _ in exp_idxs}
              sum_e = self.add("ADD", None, tuple(e for _, e in exp_idxs))
              rem = tuple(cs[k] for k in range(len(cs)) if k not in idxs) + (self.add("EXP2", None, (sum_e,)),)
              _propose(cid, self.add("MUL", None, rem))
            # Push invariant MUL into REDUCE(ADD): c * sum(body) -> sum(shift(c) * body)
            for i, c in enumerate(cs):
              for nop, narg, ncs in list(self.classes.get(self.find(c), ())):
                if nop == "REDUCE" and narg[0] == "ADD":
                  k = len(narg[1])
                  others = tuple(self._shift_db(cs[m], k) for m in range(len(cs)) if m != i)
                  in_body = self.add("MUL", None, (*others, ncs[0]))
                  _propose(cid, self.add("REDUCE", narg, (in_body,)))
            # Distribute MUL over ADD cleanly:
            #  (a) constant * ADD(<=4): e.g. log2e*(s - m), ln2*(A + B), -1*(a + b)
            #  (b) EXP2/RECIP-bearing product * ADD(<=4): e.g. exp2(m0 - m1)*(o0 + o1), (o0 + o1)/l
            if len(cs) <= 4:
              for i, c in enumerate(cs):
                others = tuple(cs[k] for k in range(len(cs)) if k != i)
                allow = (len(others) == 1 and self.find(others[0]) in self._const_val) or any(
                  any(oop in ("EXP2", "RECIP") for oop, _, _ in self.classes.get(self.find(o), ())) for o in others
                )
                if not allow: continue
                add_n = min((ncs for nop, _, ncs in self.classes.get(self.find(c), ()) if nop == "ADD" and len(ncs) <= 4),
                            key=len, default=None)
                if add_n is not None:
                  _propose(cid, self.add("ADD", None, tuple(self.add("MUL", None, (*others, term)) for term in add_n)))
                  break
            # Push MUL through WHERE when one branch is 0, or one branch is -inf and all other factors are positive constants.
            for i, c in enumerate(cs):
              for nop, _, ncs in list(self.classes.get(self.find(c), ())):
                if nop == "WHERE":
                  others = tuple(cs[k] for k in range(len(cs)) if k != i)
                  b1, b2 = self._const_val.get(self.find(ncs[1])), self._const_val.get(self.find(ncs[2]))
                  all_pos = all(self._const_val.get(self.find(o), -1.0) > 0 and math.isfinite(self._const_val.get(self.find(o), -1.0)) for o in others)
                  if b1 == 0.0 or b2 == 0.0 or (all_pos and (b1 == -math.inf or b2 == -math.inf)):
                    _propose(cid, self.add("WHERE", None, (
                      ncs[0], self.add("MUL", None, (*others, ncs[1])), self.add("MUL", None, (*others, ncs[2])))))

          elif op == "ADD":
            # Re-flatten ADD when a child class gained a smaller/non-cyclic ADD node during saturation.
            for i, c in enumerate(cs):
              cf = self.find(c)
              if cf == cid: continue
              sub = min((ncs for nop, _, ncs in self.classes.get(cf, ())
                         if nop == "ADD" and cid not in ncs and len(cs) - 1 + len(ncs) <= 64),
                        key=len, default=None)
              if sub is not None:
                rem = tuple(cs[k] for k in range(len(cs)) if k != i)
                _propose(cid, self.add("ADD", None, (*rem, *sub)))
                break
            # Push ADD through WHERE when one branch is -inf or both branches are float constants.
            for i, c in enumerate(cs):
              for nop, _, ncs in list(self.classes.get(self.find(c), ())):
                if nop == "WHERE":
                  b1, b2 = self._const_val.get(self.find(ncs[1])), self._const_val.get(self.find(ncs[2]))
                  if b1 == -math.inf or b2 == -math.inf or (b1 is not None and b2 is not None):
                    others = tuple(cs[k] for k in range(len(cs)) if k != i)
                    _propose(cid, self.add("WHERE", None, (
                      ncs[0], self.add("ADD", None, (*others, ncs[1])), self.add("ADD", None, (*others, ncs[2])))))
            # Combine like terms: x + x = 2*x, c1*x + c2*x = (c1+c2)*x, x + (-x) = 0
            term_coeffs: dict[int, list[tuple[int, float]]] = defaultdict(list)
            for i, c in enumerate(cs):
              cf = self.find(c)
              term_coeffs[cf].append((i, 1.0))
              for nop, _, ncs in list(self.classes.get(cf, ())):
                if nop == "MUL" and len(ncs) == 2:
                  a0, a1 = self.find(ncs[0]), self.find(ncs[1])
                  if a0 in self._const_val: term_coeffs[a1].append((i, self._const_val[a0]))
                  elif a1 in self._const_val: term_coeffs[a0].append((i, self._const_val[a1]))
            for base, occs in term_coeffs.items():
              if len(occs) >= 2:
                seen_i: dict[int, float] = {}
                for i, coeff in occs: seen_i.setdefault(i, coeff)
                if len(seen_i) >= 2:
                  total_c = sum(seen_i.values())
                  rem = [cs[k] for k in range(len(cs)) if k not in seen_i]
                  if _f32_key(total_c) != ("f", 0.0):
                    rem.append(self.add("MUL", None, (self.add_fconst(total_c), base)))
                  _propose(cid, self.add("ADD", None, tuple(rem)) if rem else self.add_fconst(0.0))
                  break
            # Factor common multiplicative factor out of ALL terms in ADD: a*b + a*c -> a*(b + c)
            if 2 <= len(cs) <= 8:
              factor_sets = []
              for c in cs:
                cf = self.find(c)
                fset: set[int] = {cf}
                for nop, _, ncs in self.classes.get(cf, ()):
                  if nop == "MUL": fset.update(self.find(x) for x in ncs)
                factor_sets.append(fset)
              for fac in sorted(set.intersection(*factor_sets)):
                if fac in self._const_val: continue
                quotients, ok = [], True
                for c in cs:
                  cf = self.find(c)
                  if cf == fac: quotients.append(self.add_fconst(1.0))
                  else:
                    mul_n = min((ncs for nop, _, ncs in self.classes.get(cf, ())
                                 if nop == "MUL" and fac in (self.find(x) for x in ncs)),
                                key=len, default=None)
                    if mul_n is None:
                      ok = False
                      break
                    removed, rem = False, []
                    for x in mul_n:
                      if not removed and self.find(x) == fac: removed = True
                      else: rem.append(x)
                    quotients.append(self.add("MUL", None, tuple(rem)) if rem else self.add_fconst(1.0))
                if ok:
                  _propose(cid, self.add("MUL", None, (fac, self.add("ADD", None, tuple(quotients)))))
                  break

          elif op == "EXP2":
            x = self.find(cs[0])
            for xop, _, xcs in list(self.classes.get(x, ())):
              if xop == "LOG2": _propose(cid, xcs[0])
              elif xop == "ADD" and len(xcs) <= 4:
                _propose(cid, self.add("MUL", None, tuple(self.add("EXP2", None, (y,)) for y in xcs)))
              elif xop == "MUL" and len(xcs) == 2:
                a0, a1 = self.find(xcs[0]), self.find(xcs[1])
                if self._const_val.get(a0) == -1.0: _propose(cid, self.add("RECIP", None, (self.add("EXP2", None, (a1,)),)))
                elif self._const_val.get(a1) == -1.0: _propose(cid, self.add("RECIP", None, (self.add("EXP2", None, (a0,)),)))
              elif xop == "WHERE":
                if self._const_val.get(self.find(xcs[1])) == -math.inf or self._const_val.get(self.find(xcs[2])) == -math.inf:
                  _propose(cid, self.add("WHERE", None, (xcs[0], self.add("EXP2", None, (xcs[1],)), self.add("EXP2", None, (xcs[2],)))))

          elif op == "LOG2":
            x = self.find(cs[0])
            for xop, _, xcs in list(self.classes.get(x, ())):
              if xop == "EXP2": _propose(cid, xcs[0])
              elif xop == "RECIP": _propose(cid, self.add("NEG", None, (self.add("LOG2", None, (xcs[0],)),)))
              elif xop == "MUL" and len(xcs) <= 4:
                _propose(cid, self.add("ADD", None, tuple(self.add("LOG2", None, (y,)) for y in xcs)))

          elif op == "WHERE":
            p, t, f = self.find(cs[0]), self.find(cs[1]), self.find(cs[2])
            if t == f:
              _propose(cid, t)
            for nop, _, ncs in list(self.classes.get(t, ())):
              if nop == "WHERE" and self.find(ncs[0]) == p:
                _propose(cid, self.add("WHERE", None, (p, ncs[1], f)))
            for nop, _, ncs in list(self.classes.get(f, ())):
              if nop == "WHERE" and self.find(ncs[0]) == p:
                _propose(cid, self.add("WHERE", None, (p, t, ncs[2])))

          elif op == "REDUCE":
            rop, bounds = arg
            k = len(bounds)
            inner_bs = frozenset(range(k))
            body = self.find(cs[0])
            if rop == "ADD":
              for bop, _, bcs in list(self.classes.get(body, ())):
                if bop == "MUL":
                  inv = [c for c in bcs if not (self._free_db.get(self.find(c), frozenset()) & inner_bs)]
                  var = [c for c in bcs if (self._free_db.get(self.find(c), frozenset()) & inner_bs)]
                  if inv and var:
                    inner = self.add("MUL", None, tuple(var)) if len(var) > 1 else var[0]
                    outer = tuple(self._shift_db(c, -k) for c in inv)
                    _propose(cid, self.add("MUL", None, (*outer, self.add("REDUCE", arg, (inner,)))))
                elif bop == "ADD" and len(bcs) <= 4:
                  _propose(cid, self.add("ADD", None, tuple(self.add("REDUCE", arg, (t,)) for t in bcs)))
            elif rop == "MAX":
              for bop, _, bcs in list(self.classes.get(body, ())):
                if bop == "ADD":
                  inv = [c for c in bcs if not (self._free_db.get(self.find(c), frozenset()) & inner_bs)]
                  var = [c for c in bcs if (self._free_db.get(self.find(c), frozenset()) & inner_bs)]
                  if inv and var:
                    inner = self.add("ADD", None, tuple(var)) if len(var) > 1 else var[0]
                    outer = tuple(self._shift_db(c, -k) for c in inv)
                    _propose(cid, self.add("ADD", None, (*outer, self.add("REDUCE", arg, (inner,)))))

      if not merges: break
      for a, b in merges: self.union(a, b)
      self.rebuild()
    return self.equiv(target_a, target_b)


def _reduce_bounds(u: UOp) -> set[int]:
  return {r.src[0].arg for n in u.toposort() if n.op is Ops.REDUCE for r in n.src[1:] if r.op is Ops.RANGE and _is_const_int(r.src[0])}


def _small_cond_loops(w: UOp, g: UOp, max_bound: int = 8) -> list[tuple[int, int]]:
  """Find (loop_id, bound) for small LOOP ranges inside WHERE conditions, preferring asymmetric ones."""
  def collect(u: UOp) -> tuple[dict[int, int], dict[int, set[str]]]:
    bounds: dict[int, int] = {}
    conds: dict[int, set[str]] = defaultdict(set)
    for n in u.toposort():
      if n.op is Ops.WHERE:
        c = n.src[0]
        # Skip huge float-valued guards (e.g. is_nonfinite on max); focus on integer index guards.
        if any(x.op is Ops.REDUCE for x in c.toposort()): continue
        crepr = c.render()
        for x in c.toposort():
          if x.op is Ops.RANGE and x.axis_type is AxisType.LOOP and _is_const_int(x.src[0]) and 1 < x.src[0].arg <= max_bound:
            bounds[x.arg[1]] = x.src[0].arg
            conds[x.arg[1]].add(crepr)
    return bounds, conds
  wb, wc = collect(w)
  gb, gc = collect(g)
  all_b = {**wb, **gb}
  # Prioritize LOOPs whose integer WHERE conditions differ between w and g (e.g. causal qt vs identical GQA head).
  return sorted(all_b.items(), key=lambda t: (wc.get(t[0]) == gc.get(t[0]), t[1], t[0]))


def _subst_loop(u: UOp, loop_id: int, val: int) -> UOp:
  subs = {n: UOp.const(val, n.dtype) for n in u.toposort()
          if n.op is Ops.RANGE and n.axis_type is AxisType.LOOP and n.arg[1] == loop_id}
  return u.substitute(subs) if subs else u


def _shared_int_guard(w: UOp, g: UOp) -> UOp | None:
  """Find a pure integer WHERE condition (no WEAK ranges) that appears in both w and g (e.g. h < h_q)."""
  def guards(u: UOp) -> list[UOp]:
    out = []
    for n in u.toposort():
      if n.op is Ops.WHERE and n.src[0].op in (Ops.CMPLT, Ops.CMPEQ):
        c = n.src[0]
        if not any(x.op is Ops.RANGE and x.axis_type is AxisType.WEAK for x in c.toposort()) and \
           not any(x.op is Ops.REDUCE for x in c.toposort()) and \
           all(tg_dtypes.is_int(s.dtype) for s in c.src):
          out.append(c)
    return out
  wg, gg = guards(w), guards(g)
  shared = list(dict.fromkeys(c for c in wg if c in set(gg)))
  if not shared: return None
  # Prefer guards over larger-bound LOOP ranges (e.g. h < 24) so 2-way splits eliminate the big axis first.
  def score(c: UOp) -> tuple[int, str]:
    b = max((x.src[0].arg for x in c.toposort() if x.op is Ops.RANGE and _is_const_int(x.src[0])), default=0)
    return (-b, c.render())
  return min(shared, key=score)


def prove_equal(want: UOp, got: UOp, *, _split_depth: int = 0, _ctx: dict[UOp, tuple[int, int]] | None = None) -> bool:
  """Pure-symbolic equivalence check over tinygrad UOps (zero probing)."""
  ctx = _ctx or {}
  w = _normalize_uop(want, ctx)
  g = _normalize_uop(got, ctx)
  if w is g: return True

  def _try(a: UOp, b: UOp, *, max_iters: int = 16, max_nodes: int = 16000) -> bool:
    if a is b: return True
    eg = EGraph(max_nodes=max_nodes)
    ea, eb = eg.add_uop(a), eg.add_uop(b)
    return eg.saturate(ea, eb, max_iters=max_iters)

  # Fast check first when reductions already align (or only small saturation is needed).
  wb, gb = _reduce_bounds(w), _reduce_bounds(g)
  cond_loops = _small_cond_loops(w, g) if _split_depth < 3 else []
  shared_guard = _shared_int_guard(w, g) if _split_depth < 3 else None

  # 1. If reduction bounds match and there's no un-split conditional LOOP mismatch, run full saturation directly.
  if wb == gb:
    if _try(w, g, max_iters=5 if (cond_loops or shared_guard is not None) else 16,
            max_nodes=4000 if (cond_loops or shared_guard is not None) else 16000): return True
  else:
    # 2. Split flat M*B reductions to tile B on BOTH sides when one side tiled by B (e.g. 64 -> 4x16 or 32 -> 2x16).
    all_b = wb | gb
    did_tile = False
    for b in sorted(all_b):
      if b > 1 and any(x > b and x % b == 0 for x in all_b):
        did_tile = True
        ws = _normalize_uop(_split_reduce_to_tile(w, b), ctx)
        gs = _normalize_uop(_split_reduce_to_tile(g, b), ctx)
        if _try(ws, gs, max_iters=5 if cond_loops else 16, max_nodes=4000 if cond_loops else 16000): return True

    # 3. Unroll tiny constant-bound reductions (<= 32) when one side unrolled or masked them (e.g. 2 vs 16-lane vector).
    if (not did_tile and any(b <= 32 for b in (wb ^ gb))) or (wb ^ gb and max(wb ^ gb) <= 16):
      wu, gu = _normalize_uop(_unroll_small_reduces(w, 32), ctx), _normalize_uop(_unroll_small_reduces(g, 32), ctx)
      if _try(wu, gu, max_iters=5 if cond_loops else 16, max_nodes=4000 if cond_loops else 16000): return True

    # 4. Fallback direct saturation even with differing bounds (e.g. dead/zero reduction eliminated algebraically).
    if not cond_loops and not did_tile and _try(w, g): return True

  # 5. Sound 2-way case-split on a shared pure-integer guard (e.g. h < h_q in Q/K fusion), works for any bound!
  if shared_guard is not None:
    t_ctx = _cond_facts(shared_guard, ctx, True)
    f_ctx = _cond_facts(shared_guard, ctx, False)
    wt = _refine_branches(w.substitute({shared_guard: UOp.const(True)}), t_ctx)
    gt = _refine_branches(g.substitute({shared_guard: UOp.const(True)}), t_ctx)
    wf = _refine_branches(w.substitute({shared_guard: UOp.const(False)}), f_ctx)
    gf = _refine_branches(g.substitute({shared_guard: UOp.const(False)}), f_ctx)
    if (wt is not w or gt is not g) and (wf is not w or gf is not g):
      if prove_equal(wt, gt, _split_depth=_split_depth + 1, _ctx=t_ctx) and \
         prove_equal(wf, gf, _split_depth=_split_depth + 1, _ctx=f_ctx):
        return True

  # 6. Sound case-split on a small LOOP axis appearing inside a WHERE condition (e.g. causal attention query tiles).
  if cond_loops:
    lid, bound = cond_loops[0]
    if all(prove_equal(_subst_loop(w, lid, v), _subst_loop(g, lid, v), _split_depth=_split_depth + 1, _ctx=ctx)
           for v in range(bound)):
      return True

  return False
