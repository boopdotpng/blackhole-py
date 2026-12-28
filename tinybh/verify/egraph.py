"""Pure-symbolic algebraic normalizer and e-graph equivalence checker over tinygrad UOps."""
from __future__ import annotations
import itertools, math, struct
from collections import defaultdict
from typing import Any
from tinygrad import Ops, PatternMatcher, UOp, UPat, dtypes as tg_dtypes, graph_rewrite
from tinygrad.uop.ops import AxisType
from tinygrad.uop.symbolic import symbolic
from tinybh.verify.tg import canonicalize_ranges

_LOG2E, _LN2 = math.log2(math.e), math.log(2.0)
_split_rid = itertools.count(100000)
_AC_OPS = frozenset(("ADD", "MUL", "MAX", "AND", "OR", "IADD", "IMUL", "IMAX"))

def _f32(x: float) -> float:
  if not math.isfinite(x) or x == 0.0: return 0.0 if x == 0.0 else x
  try: r = struct.unpack("<f", struct.pack("<f", float(x)))[0]
  except OverflowError: return math.copysign(math.inf, x)
  return 0.0 if r == 0.0 else r

def _f32_key(x: float) -> tuple[str, Any]:
  if math.isnan(x): return ("nan", 0)
  if math.isinf(x): return ("inf", 1 if x > 0 else -1)
  r = _f32(x)
  near = round(r * 2.0) / 2.0
  if near != 0.0 and abs(r - near) <= 2e-6 * abs(near): r = _f32(near)
  return ("f", r)

def _is_ci(u: UOp) -> bool: return u.op is Ops.CONST and isinstance(u.arg, int) and not isinstance(u.arg, bool)
def _is_cf(u: UOp) -> bool: return u.op is Ops.CONST and isinstance(u.arg, float)

def _strip_casts(u: UOp) -> UOp | None:
  if tg_dtypes.is_float(u.dtype) and tg_dtypes.is_float(u.src[0].dtype): return u.src[0]
  if tg_dtypes.is_int(u.dtype) and tg_dtypes.is_int(u.src[0].dtype): return u.src[0]
  if u.src[0].op is Ops.CONST and isinstance(u.src[0].arg, bool) and tg_dtypes.is_int(u.dtype): return UOp.const(int(u.src[0].arg), u.dtype)
  return None

def _norm_const(c: UOp) -> UOp | None:
  if not _is_cf(c): return None
  if math.isfinite(c.arg) and c.arg <= -1e20: return UOp.const(-math.inf, c.dtype)
  r = _f32(c.arg)
  return UOp.const(r, c.dtype) if r != c.arg or (r == 0.0 and math.copysign(1.0, c.arg) < 0) else None

def _norm_xor(u: UOp) -> UOp | None:
  if len(u.src) != 2: return None
  if u.src[0].op is Ops.CONST and u.src[1].op is Ops.CONST and isinstance(u.src[0].arg, (bool, int)) and isinstance(u.src[1].arg, (bool, int)):
    v = int(u.src[0].arg) ^ int(u.src[1].arg)
    return UOp.const(bool(v) if u.dtype == tg_dtypes.bool else v, u.dtype)
  if _is_ci(u.src[1]) and u.src[1].arg == -1 and u.src[0].op is Ops.MAX and len(u.src[0].src) == 2:
    inv = lambda v: UOp.const(~v.arg, v.dtype) if _is_ci(v) else (v.src[0] if v.op is Ops.XOR and len(v.src) == 2 and _is_ci(v.src[1]) and v.src[1].arg == -1 else None)
    a, b = inv(u.src[0].src[0]), inv(u.src[0].src[1])
    if a is not None and b is not None: return (a < b).where(a, b)
  return None

def _norm_where(u: UOp) -> UOp | None:
  a, t, f = u.src
  if t is f: return t
  if f.op is Ops.CONST and type(f.arg).__name__ == "InvalidType": return t
  if t.op is Ops.CONST and type(t.arg).__name__ == "InvalidType": return f
  if a.op is Ops.CMPLT and t is a.src[0] and f is a.src[1] and _is_ci(t) and not _is_ci(f): return (f < t).where(f, t)
  if t.op is Ops.WHERE and t.src[2] is f: return (a & t.src[0]).where(t.src[1], f)
  if f.op is Ops.WHERE and f.src[1] is t: return (a | f.src[0]).where(t, f.src[2])
  # Overflow-safe softplus cutoff: where(C < x, x, ln2*log2(1 + exp2(log2e*x))) -> body for C >= 18.
  if a.op is Ops.CMPLT and _is_cf(a.src[0]) and a.src[0].arg >= 18.0 and t is a.src[1] and f.op is Ops.MUL and len(f.src) == 2:
    x = a.src[1]
    for c0, lg in (f.src, f.src[::-1]):
      if _is_cf(c0) and abs(c0.arg - _LN2) < 1e-4 and lg.op is Ops.LOG2 and lg.src[0].op is Ops.ADD and len(lg.src[0].src) == 2:
        for a0, ex in (lg.src[0].src, lg.src[0].src[::-1]):
          if _is_cf(a0) and a0.arg == 1.0 and ex.op is Ops.EXP2 and ex.src[0].op is Ops.MUL and len(ex.src[0].src) == 2:
            if any(e0 is x and _is_cf(e1) and abs(e1.arg - _LOG2E) < 1e-4 for e0, e1 in (ex.src[0].src, ex.src[0].src[::-1])): return f
  return None

def _norm_cmp(u: UOp) -> UOp | None:
  if len(u.src) != 2: return None
  lhs, rhs = u.src
  if u.op is Ops.CMPLT and _is_ci(rhs) and rhs.arg == 1:
    if lhs.op is Ops.RANGE or (lhs.op is Ops.MOD and len(lhs.src) == 2 and _is_ci(lhs.src[1]) and lhs.src[1].arg > 0):
      return lhs.eq(UOp.const(0, lhs.dtype))
  if u.op is Ops.CMPLT and lhs.op is Ops.ADD and len(lhs.src) == 2:
    for m, b in (lhs.src, lhs.src[::-1]):
      if m.op is Ops.MUL and len(m.src) == 2 and b.op is Ops.RANGE and _is_ci(b.src[0]):
        B = b.src[0].arg
        a = m.src[0] if _is_ci(m.src[1]) and m.src[1].arg == B else (m.src[1] if _is_ci(m.src[0]) and m.src[0].arg == B else None)
        if a is not None and a.op is Ops.RANGE:
          if rhs.op is Ops.RANGE and _is_ci(rhs.src[0]) and rhs.src[0].arg == B: return a.eq(UOp.const(0, a.dtype)) & (b < rhs)
          if rhs.op is Ops.ADD and len(rhs.src) == 2:
            for c_t, k_t in (rhs.src, rhs.src[::-1]):
              if c_t.op is Ops.RANGE and _is_ci(c_t.src[0]) and c_t.src[0].arg == B and _is_ci(k_t) and k_t.arg > 0 and k_t.arg % B == 0:
                k = UOp.const(k_t.arg // B, a.dtype)
                return (a < k) | (a.eq(k) & (b < c_t))
  def split_c(e: UOp):
    if e.op is Ops.ADD and len(e.src) == 2:
      if _is_ci(e.src[1]): return e.src[0], e.src[1].arg
      if _is_ci(e.src[0]): return e.src[1], e.src[0].arg
    return e, 0
  (la, lc), (rb, rc) = split_c(lhs), split_c(rhs)
  return ((la < rb) if u.op is Ops.CMPLT else la.eq(rb)) if lc and lc == rc else None

def _norm_neginf(u: UOp) -> UOp | None:
  if u.op is Ops.EXP2 and _is_cf(u.src[0]) and u.src[0].arg == -math.inf: return UOp.const(0.0, u.dtype)
  if len(u.src) != 2: return None
  a, b = u.src
  if u.op is Ops.MAX: return b if _is_cf(a) and a.arg == -math.inf else (a if _is_cf(b) and b.arg == -math.inf else None)
  if u.op is Ops.ADD and ((_is_cf(a) and a.arg == -math.inf) or (_is_cf(b) and b.arg == -math.inf)): return UOp.const(-math.inf, u.dtype)
  if u.op is Ops.MUL and any(_is_cf(x) and x.arg == -math.inf and _is_cf(y) and y.arg > 0 and math.isfinite(y.arg) for x, y in ((a, b), (b, a))):
    return UOp.const(-math.inf, u.dtype)
  return None

def _norm_reduce_bijection(u: UOp) -> UOp | None:
  if u.arg[0] not in (Ops.ADD, Ops.MAX, Ops.MUL) or len(u.src) != 2: return None
  body, r = u.src
  if r.op is not Ops.RANGE or not _is_ci(r.src[0]): return None
  N, nodes = r.src[0].arg, body.toposort()
  mods = {n.src[1].arg for n in nodes if n.op is Ops.MOD and len(n.src) == 2 and n.src[0] is r and _is_ci(n.src[1])}
  divs = {n.src[1].arg for n in nodes if n.op is Ops.DIV and len(n.src) == 2 and n.src[0] is r and _is_ci(n.src[1])}
  for A in sorted(mods & divs):
    if 1 < A < N and N % A == 0:
      B = N // A
      if any(n.op is Ops.MUL and len(n.src) == 2 and any(x.op is Ops.MOD and x.src[0] is r and _is_ci(x.src[1]) and x.src[1].arg == A and _is_ci(y) and y.arg == B for x, y in (n.src, n.src[::-1])) for n in nodes):
        r_new = UOp.range(N, -next(_split_rid), AxisType.WEAK)
        new_body = graph_rewrite(body.substitute({r: (r_new % UOp.const(B, r.dtype)) * UOp.const(A, r.dtype) + (r_new // UOp.const(B, r.dtype))}), symbolic)
        if len(new_body.toposort()) < len(nodes): return new_body.reduce(r_new, arg=u.arg)
  return None

def _norm_int_push(u: UOp) -> UOp | None:
  if u.op is Ops.INDEX and len(u.src) == 2 and u.src[1].op is Ops.WHERE:
    p, a, b = u.src[1].src
    return p.where(u.replace(src=(u.src[0], a)), u.replace(src=(u.src[0], b)))
  if u.op in (Ops.ADD, Ops.MUL) and len(u.src) == 2 and tg_dtypes.is_int(u.dtype):
    a, b = u.src
    op_fn = (lambda x, y: x + y) if u.op is Ops.ADD else (lambda x, y: x * y)
    if a.op is Ops.WHERE and b.op is not Ops.WHERE: return a.src[0].where(op_fn(a.src[1], b), op_fn(a.src[2], b))
    if b.op is Ops.WHERE and a.op is not Ops.WHERE: return b.src[0].where(op_fn(a, b.src[1]), op_fn(a, b.src[2]))
    if u.op is Ops.MUL:
      if _is_ci(b) and a.op is Ops.ADD and len(a.src) == 2: return a.src[0] * b + a.src[1] * b
      if _is_ci(a) and b.op is Ops.ADD and len(b.src) == 2: return a * b.src[0] + a * b.src[1]
  return None

_pm_pre = PatternMatcher([
  (UPat(Ops.CAST, name="u"), _strip_casts), (UPat(Ops.CONST, name="c"), _norm_const),
  (UPat(Ops.XOR, name="u"), _norm_xor), (UPat(Ops.WHERE, name="u"), _norm_where),
  (UPat((Ops.MAX, Ops.ADD, Ops.MUL, Ops.EXP2), name="u"), _norm_neginf),
  (UPat((Ops.CMPLT, Ops.CMPEQ), name="u"), _norm_cmp),
  (UPat((Ops.INDEX, Ops.ADD, Ops.MUL), name="u"), _norm_int_push),
  (UPat(Ops.REDUCE, name="u"), _norm_reduce_bijection),
])

def _bounds_of(u: UOp, ctx: dict[UOp, tuple[int, int]]) -> tuple[int, int] | None:
  if u in ctx: return ctx[u]
  if _is_ci(u): return (u.arg, u.arg)
  if u.op is Ops.RANGE and _is_ci(u.src[0]): return (0, u.src[0].arg - 1)
  if u.op in (Ops.ADD, Ops.MUL, Ops.MAX) and len(u.src) == 2:
    a, b = _bounds_of(u.src[0], ctx), _bounds_of(u.src[1], ctx)
    if u.op is Ops.ADD and a and b: return (a[0] + b[0], a[1] + b[1])
    if u.op is Ops.MUL and a and b:
      ps = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
      return (min(ps), max(ps))
    if u.op is Ops.MAX: return (max(a[0], b[0]), max(a[1], b[1])) if a and b else ((a[0], 1 << 60) if a else ((b[0], 1 << 60) if b else None))
  if u.op in (Ops.DIV, Ops.MOD) and len(u.src) == 2 and _is_ci(u.src[1]) and u.src[1].arg > 0:
    a, d = _bounds_of(u.src[0], ctx), u.src[1].arg
    if a and a[0] >= 0:
      return (a[0] // d, a[1] // d) if u.op is Ops.DIV else ((a[0] % d, a[1] % d) if a[0] // d == a[1] // d else (0, d - 1))
  if u.op is Ops.WHERE and len(u.src) == 3:
    cond, t, f = u.src
    if cond.op is Ops.CMPLT and _is_ci(cond.src[1]) and cond.src[0] is t and (bt := _bounds_of(t, ctx)) and (bf := _bounds_of(f, ctx)):
      return (min(bt[0], bf[0]), max(min(bt[1], cond.src[1].arg - 1), bf[1]))
    bt, bf = _bounds_of(t, _cond_facts(cond, ctx, True)), _bounds_of(f, _cond_facts(cond, ctx, False))
    if bt and bf: return (min(bt[0], bf[0]), max(bt[1], bf[1]))
  return None

def _cond_facts(cond: UOp, ctx: dict[UOp, tuple[int, int]], truth: bool) -> dict[UOp, tuple[int, int]]:
  out = dict(ctx)
  def add(v: UOp, lo: int, hi: int):
    if cur := _bounds_of(v, out): lo, hi = max(lo, cur[0]), min(hi, cur[1])
    out[v] = (lo, hi)
  if truth and cond.op is Ops.AND:
    for s in cond.src: out = _cond_facts(s, out, True)
  elif cond.op is Ops.CMPLT and len(cond.src) == 2:
    a, b = cond.src
    if a.op is Ops.RANGE and _is_ci(b): add(a, *(0, b.arg - 1) if truth else (b.arg, a.src[0].arg - 1))
    elif _is_ci(a) and b.op is Ops.RANGE: add(b, *(a.arg + 1, b.src[0].arg - 1) if truth else (0, a.arg))
  elif cond.op is Ops.CMPEQ and len(cond.src) == 2:
    for r, c in (cond.src, cond.src[::-1]):
      if r.op is Ops.RANGE and _is_ci(c):
        if truth: add(r, c.arg, c.arg)
        elif (br := _bounds_of(r, out)) and c.arg in br: add(r, br[0] + (c.arg == br[0]), br[1] - (c.arg == br[1]))
  return out

def _refine_branches(u: UOp, ctx: dict[UOp, tuple[int, int]] | None = None, memo: dict | None = None) -> UOp:
  ctx, memo = ({} if ctx is None else ctx), ({} if memo is None else memo)
  key = (u, tuple(sorted((id(k), v) for k, v in ctx.items())))
  if key in memo: return memo[key]
  res: UOp | None = None
  if u.op is Ops.RANGE and u in ctx and ctx[u][0] == ctx[u][1]: res = UOp.const(ctx[u][0], u.dtype)
  elif u.op in (Ops.CMPLT, Ops.CMPEQ) and len(u.src) == 2:
    a, b = _refine_branches(u.src[0], ctx, memo), _refine_branches(u.src[1], ctx, memo)
    ba, bb = _bounds_of(a, ctx), _bounds_of(b, ctx)
    if ba and bb:
      if u.op is Ops.CMPLT and (ba[1] < bb[0] or ba[0] >= bb[1]): res = UOp.const(ba[1] < bb[0])
      elif u.op is Ops.CMPEQ and (ba[0] == ba[1] == bb[0] == bb[1] or ba[1] < bb[0] or bb[1] < ba[0]): res = UOp.const(ba[0] == ba[1] == bb[0] == bb[1])
    if res is None: res = u.replace(src=(a, b))
  elif u.op in (Ops.AND, Ops.OR) and len(u.src) == 2:
    a, b = _refine_branches(u.src[0], ctx, memo), _refine_branches(u.src[1], ctx, memo)
    is_and = u.op is Ops.AND
    if a.op is Ops.CONST and isinstance(a.arg, bool): res = (b if a.arg else UOp.const(False)) if is_and else (UOp.const(True) if a.arg else b)
    elif b.op is Ops.CONST and isinstance(b.arg, bool): res = (a if b.arg else UOp.const(False)) if is_and else (UOp.const(True) if b.arg else a)
    else: res = u if (a is u.src[0] and b is u.src[1]) else u.replace(src=(a, b))
  elif u.op is Ops.WHERE and len(u.src) == 3:
    cond = _refine_branches(u.src[0], ctx, memo)
    if cond.op is Ops.CONST and isinstance(cond.arg, bool): res = _refine_branches(u.src[1] if cond.arg else u.src[2], ctx, memo)
    else:
      t_ctx, f_ctx = _cond_facts(cond, ctx, True), _cond_facts(cond, ctx, False)
      if any(lo > hi for lo, hi in t_ctx.values()): res = _refine_branches(u.src[2], f_ctx, memo)
      elif any(lo > hi for lo, hi in f_ctx.values()): res = _refine_branches(u.src[1], t_ctx, memo)
      else:
        t_arm, f_arm = u.src[1], u.src[2]
        if cond.op in (Ops.CMPLT, Ops.CMPEQ) and cond.src[0].op is Ops.MOD and _is_ci(cond.src[1]):
          mod_u, rhs_i = cond.src[0], cond.src[1].arg
          if len(mod_u.src) == 2 and _is_ci(mod_u.src[1]) and mod_u.src[1].arg > 1:
            r_var, P = mod_u.src[0], mod_u.src[1].arg
            rem_t = 0 if (cond.op is Ops.CMPLT and rhs_i == 1) else (rhs_i if cond.op is Ops.CMPEQ and 0 <= rhs_i < P else None)
            if rem_t is not None:
              q_u = r_var // UOp.const(P, r_var.dtype)
              def subst_dm(arm: UOp, rem_v: int) -> UOp:
                sub = {}
                for n in arm.toposort():
                  if n == mod_u: sub[n] = UOp.const(rem_v, r_var.dtype)
                  elif n.op is Ops.MUL and len(n.src) == 2:
                    for x, y in (n.src, n.src[::-1]):
                      if x == q_u and _is_ci(y) and y.arg % P == 0:
                        sub[n] = (r_var + UOp.const(-rem_v, r_var.dtype)) * UOp.const(y.arg // P, r_var.dtype)
                return graph_rewrite(arm.substitute(sub), _pm_pre + symbolic) if sub else arm
              t_arm = subst_dm(t_arm, rem_t)
              if P == 2: f_arm = subst_dm(f_arm, 1 - rem_t)
        t, f = _refine_branches(t_arm, t_ctx, memo), _refine_branches(f_arm, f_ctx, memo)
        res = t if t is f else u.replace(src=(cond, t, f))
  elif u.op is Ops.MAX and len(u.src) == 2 and tg_dtypes.is_int(u.dtype):
    a, b = _refine_branches(u.src[0], ctx, memo), _refine_branches(u.src[1], ctx, memo)
    ba, bb = _bounds_of(a, ctx), _bounds_of(b, ctx)
    res = a if (ba and bb and ba[0] >= bb[1]) else (b if (ba and bb and bb[0] >= ba[1]) else (u if a is u.src[0] and b is u.src[1] else u.replace(src=(a, b))))
  elif u.op in (Ops.DIV, Ops.MOD) and len(u.src) == 2 and _is_ci(u.src[1]) and u.src[1].arg > 0:
    a, d = _refine_branches(u.src[0], ctx, memo), u.src[1].arg
    ba = _bounds_of(a, ctx)
    if ba and ba[0] >= 0 and ba[0] // d == ba[1] // d:
      q = ba[0] // d
      res = UOp.const(q, u.dtype) if u.op is Ops.DIV else (a if q == 0 else a + UOp.const(-q * d, u.dtype))
    else: res = u.replace(src=(a, u.src[1]))
  elif u.op is Ops.INDEX and len(u.src) == 2:
    idx = _refine_branches(u.src[1], ctx, memo)
    for n in idx.toposort():
      split_cond = None
      if n.op is Ops.DIV and len(n.src) == 2 and n.src[0].op is Ops.RANGE and _is_ci(n.src[1]):
        r, k, br = n.src[0], n.src[1].arg, _bounds_of(n.src[0], ctx)
        if br and br[0] == 0 and k <= br[1] < 2 * k: split_cond = r < k
      elif n.op is Ops.MOD and len(n.src) == 2 and _is_ci(n.src[1]) and n.src[0].op is Ops.ADD and len(n.src[0].src) == 2:
        N, (a0, a1) = n.src[1].arg, n.src[0].src
        r, c = (a0, a1.arg) if (a0.op is Ops.RANGE and _is_ci(a1)) else ((a1, a0.arg) if (a1.op is Ops.RANGE and _is_ci(a0)) else (None, 0))
        if r is not None and 0 < c < N and (br := _bounds_of(r, ctx)) and br == (0, N - 1): split_cond = r < (N - c)
      if split_cond is not None:
        res = split_cond.where(u.replace(src=(u.src[0], _refine_branches(idx, _cond_facts(split_cond, ctx, True), memo))),
                               u.replace(src=(u.src[0], _refine_branches(idx, _cond_facts(split_cond, ctx, False), memo))))
        break
    if res is None: res = u.replace(src=(u.src[0], idx))
  elif u.op is Ops.REDUCE: res = u.replace(src=(_refine_branches(u.src[0], ctx, memo),) + u.src[1:])
  else:
    ns = tuple(_refine_branches(s, ctx, memo) for s in u.src)
    res = u if ns == u.src else u.replace(src=ns)
  memo[key] = res
  return res

def _rewrite_reduces(u: UOp, fn) -> UOp:
  memo: dict[UOp, UOp] = {}
  def go(n: UOp) -> UOp:
    if n in memo: return memo[n]
    src = tuple(go(s) for s in n.src)
    cur = n if src == n.src else n.replace(src=src)
    if cur.op is Ops.REDUCE and (rep := fn(cur, go)) is not None: cur = rep
    memo[n] = cur
    return cur
  return go(u)

def _unroll_small_reduces(u: UOp, max_bound: int = 8) -> UOp:
  def fn(cur: UOp, go):
    if cur.arg[0] not in (Ops.ADD, Ops.MAX, Ops.MUL): return None
    rngs = cur.src[1:]
    if not all(r.op is Ops.RANGE and _is_ci(r.src[0]) for r in rngs) or not (1 <= math.prod(r.src[0].arg for r in rngs) <= max_bound): return None
    body, rop = cur.src[0], cur.arg[0]
    terms = [body.substitute(dict(zip(rngs, [UOp.const(v, r.dtype) for r, v in zip(rngs, vals)]))) for vals in itertools.product(*(range(r.src[0].arg) for r in rngs))]
    acc = terms[0]
    for t in terms[1:]: acc = acc + t if rop is Ops.ADD else (acc * t if rop is Ops.MUL else acc.maximum(t))
    return go(graph_rewrite(acc, _pm_pre + symbolic))
  return _rewrite_reduces(u, fn)

def _split_reduce_to_tile(u: UOp, tile: int) -> UOp:
  def fn(cur: UOp, _go):
    if cur.arg[0] not in (Ops.ADD, Ops.MAX) or len(cur.src) != 2: return None
    r = cur.src[1]
    if r.op is not Ops.RANGE or not _is_ci(r.src[0]) or r.src[0].arg <= tile or r.src[0].arg % tile or r.src[0].arg // tile > 8: return None
    parts = [cur.src[0].substitute({r: (k := UOp.range(tile, -next(_split_rid), AxisType.WEAK)) + UOp.const(kt * tile, r.dtype)}).reduce(k, arg=cur.arg)
             for kt in range(r.src[0].arg // tile)]
    acc = parts[0]
    for p in parts[1:]: acc = acc + p if cur.arg[0] is Ops.ADD else acc.maximum(p)
    return acc
  return _rewrite_reduces(u, fn)

def _normalize_uop(u: UOp, ctx: dict[UOp, tuple[int, int]] | None = None) -> UOp:
  return canonicalize_ranges(graph_rewrite(_refine_branches(graph_rewrite(u, _pm_pre + symbolic), ctx), _pm_pre + symbolic))

class EGraph:
  def __init__(self, *, max_nodes: int = 16000):
    self.max_nodes, self.parent, self.classes, self.hashcons, self.worklist = max_nodes, [], {}, {}, []
    self._const_val: dict[int, float] = {}
    self._const_int: dict[int, int] = {}
    self._const_bool: dict[int, bool] = {}
    self._free_db: dict[int, frozenset[int]] = {}

  def find(self, a: int) -> int:
    while self.parent[a] != a: self.parent[a] = a = self.parent[self.parent[a]]
    return a
  def equiv(self, a: int, b: int) -> bool: return self.find(a) == self.find(b)
  def _canon_node(self, op: str, arg: Any, children: tuple[int, ...]) -> tuple:
    cs = tuple(self.find(c) for c in children)
    return (op, arg, tuple(sorted(cs)) if op in _AC_OPS else cs)
  def add_fconst(self, x: float) -> int: return self.add("FCONST", _f32_key(x), ())
  def add_iconst(self, x: int) -> int: return self.add("ICONST", int(x), ())

  def _shift_db(self, cid: int, delta: int, cutoff: int = 0, memo: dict | None = None) -> int:
    cid = self.find(cid)
    if cid in self._const_val or cid in self._const_int or cid in self._const_bool: return cid
    target_db = self._free_db.get(cid, frozenset())
    if not (target_db - frozenset(range(cutoff))): return cid
    memo = {} if memo is None else memo
    if (cid, cutoff) in memo: return memo[(cid, cutoff)]
    def rank(n: tuple) -> tuple:
      op, arg, cs = n
      fcs = tuple(self.find(c) for c in cs)
      ndb = frozenset((arg[0],)) if op == "DB" else (frozenset(d - len(arg[1]) for d in self._free_db.get(fcs[0], frozenset()) if d >= len(arg[1])) if op == "REDUCE" else frozenset().union(*(self._free_db.get(c, frozenset()) for c in fcs)))
      return (cid in fcs, not (ndb <= target_db), op == "DB", len(cs), op)
    op, arg, cs = min(self.classes[cid], key=rank)
    if op == "DB": res = self.add("DB", (arg[0] + delta, arg[1]), ()) if arg[0] >= cutoff else cid
    elif op == "REDUCE": res = self.add("REDUCE", arg, (self._shift_db(cs[0], delta, cutoff + len(arg[1]), memo),))
    else: res = self.add(op, arg, tuple(self._shift_db(c, delta, cutoff, memo) for c in cs))
    memo[(cid, cutoff)] = res
    return res

  def _cancel_pairs(self, rest: list[int], inv_map: dict[int, int]) -> list[int]:
    if not inv_map: return rest
    dead: set[int] = set()
    for i, base in inv_map.items():
      if i in dead: continue
      if (j := next((k for k, r in enumerate(rest) if k != i and k not in dead and r == base), None)) is not None:
        dead.add(i); dead.add(j)
    return [r for i, r in enumerate(rest) if i not in dead] if dead else rest

  def _flat_ac(self, op: str, cs: tuple[int, ...], consts: dict) -> list[int]:
    flat: list[int] = []
    for c in cs:
      if c not in consts and (sub := min((n for n in self.classes.get(c, ()) if n[0] == op and c not in n[2]), key=lambda n: len(n[2]), default=None)) is not None and len(flat) + len(sub[2]) <= 64:
        flat.extend(self.find(x) for x in sub[2])
      else: flat.append(c)
    return flat

  def add(self, op: str, arg: Any, children: tuple[int, ...]) -> int:
    cs = tuple(self.find(c) for c in children)
    if op == "NEG": return self.add_fconst(-self._const_val[cs[0]]) if cs[0] in self._const_val else self.add("MUL", None, (self.add_fconst(-1.0), cs[0]))
    if op == "FDIV": return self.add("MUL", None, (cs[0], self.add("RECIP", None, (cs[1],))))
    if op in ("RECIP", "EXP2", "LOG2", "SQRT") and cs[0] in self._const_val:
      v = self._const_val[cs[0]]
      if op == "RECIP" and v != 0.0 and math.isfinite(v): return self.add_fconst(1.0 / v)
      if op == "EXP2" and (v == -math.inf or (math.isfinite(v) and -120.0 <= v <= 120.0)): return self.add_fconst(0.0 if v == -math.inf else 2.0 ** v)
      if op == "LOG2" and v > 0.0 and math.isfinite(v): return self.add_fconst(math.log2(v))
      if op == "SQRT" and v >= 0.0 and math.isfinite(v): return self.add_fconst(math.sqrt(v))
    if op in ("ADD", "MUL"):
      is_add = op == "ADD"
      acc, has_f, rest = (0.0 if is_add else 1.0), False, []
      for c in self._flat_ac(op, cs, self._const_val):
        if c in self._const_val:
          v = self._const_val[c]
          if (is_add and v == -math.inf) or (not is_add and v == 0.0): return self.add_fconst(v)
          acc, has_f = (acc + v if is_add else acc * v), True
        else: rest.append(c)
      inv: dict[int, int] = {}
      for i, r in enumerate(rest):
        for nop, _, ncs in self.classes.get(r, ()):
          if is_add and nop == "MUL" and len(ncs) == 2:
            a0, a1 = self.find(ncs[0]), self.find(ncs[1])
            if self._const_val.get(a0) == -1.0: inv[i] = a1; break
            if self._const_val.get(a1) == -1.0: inv[i] = a0; break
          elif not is_add and nop == "RECIP": inv[i] = self.find(ncs[0]); break
      rest = self._cancel_pairs(rest, inv)
      ident = 0.0 if is_add else 1.0
      if has_f and _f32_key(acc) != ("f", ident): rest.append(self.add_fconst(acc))
      if not rest: return self.add_fconst(ident)
      if len(rest) == 1: return rest[0]
      cs = tuple(sorted(rest))
    elif op == "MAX":
      rest_s, cmax, has_f = set(), -math.inf, False
      for c in self._flat_ac("MAX", cs, self._const_val):
        if c in self._const_val: cmax, has_f = max(cmax, self._const_val[c]), True
        else: rest_s.add(c)
      if has_f and cmax != -math.inf: rest_s.add(self.add_fconst(cmax))
      if not rest_s: return self.add_fconst(-math.inf)
      if len(rest_s) == 1: return next(iter(rest_s))
      cs = tuple(sorted(rest_s))
    elif op == "IADD":
      csum, coeffs = 0, defaultdict(int)
      for c in self._flat_ac("IADD", cs, self._const_int):
        if c in self._const_int: csum += self._const_int[c]; continue
        mul_n = next((n for n in self.classes.get(c, ()) if n[0] == "IMUL" and len(n[2]) == 2), None)
        if mul_n and self.find(mul_n[2][0]) in self._const_int: coeffs[self.find(mul_n[2][1])] += self._const_int[self.find(mul_n[2][0])]
        elif mul_n and self.find(mul_n[2][1]) in self._const_int: coeffs[self.find(mul_n[2][0])] += self._const_int[self.find(mul_n[2][1])]
        else: coeffs[c] += 1
      rest = [b if k == 1 else self.add("IMUL", None, (self.add_iconst(k), b)) for b, k in coeffs.items() if k]
      if csum: rest.append(self.add_iconst(csum))
      if not rest: return self.add_iconst(0)
      if len(rest) == 1: return rest[0]
      cs = tuple(sorted(rest))
    elif op == "IMUL":
      cprod, rest = 1, []
      for c in self._flat_ac("IMUL", cs, self._const_int):
        if c in self._const_int:
          if self._const_int[c] == 0: return self.add_iconst(0)
          cprod *= self._const_int[c]
        else: rest.append(c)
      if cprod != 1 and len(rest) == 1 and (add_n := next((n for n in self.classes.get(rest[0], ()) if n[0] == "IADD" and len(n[2]) <= 16), None)):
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
      if arg[0] == "ADD" and self._const_val.get(cs[0]) == 0.0: return self.add_fconst(0.0)
      if arg[0] == "MAX" and self._const_val.get(cs[0]) == -math.inf: return self.add_fconst(-math.inf)

    node = self._canon_node(op, arg, cs)
    if (eid := self.hashcons.get(node)) is not None: return self.find(eid)
    eid = len(self.parent)
    self.parent.append(eid); self.classes[eid] = {node}; self.hashcons[node] = eid
    if op == "FCONST" and arg[0] in ("f", "inf"): self._const_val[eid] = float(arg[1] * math.inf) if arg[0] == "inf" else float(arg[1])
    elif op == "ICONST": self._const_int[eid] = arg
    elif op == "BCONST": self._const_bool[eid] = arg
    self._free_db[eid] = (frozenset((arg[0],)) if op == "DB" else
                          frozenset(d - len(arg[1]) for d in self._free_db.get(cs[0], frozenset()) if d >= len(arg[1])) if op == "REDUCE" else
                          frozenset().union(*(self._free_db.get(c, frozenset()) for c in cs)))
    return eid

  def union(self, a: int, b: int) -> int:
    ra, rb = self.find(a), self.find(b)
    if ra == rb: return ra
    if len(self.classes[ra]) < len(self.classes[rb]): ra, rb = rb, ra
    self.parent[rb] = ra; self.classes[ra].update(self.classes.pop(rb))
    for d in (self._const_val, self._const_int, self._const_bool):
      if rb in d and ra not in d: d[ra] = d[rb]
    self._free_db[ra] = self._free_db.get(ra, frozenset()) & self._free_db.get(rb, frozenset())
    self.worklist.append(ra)
    return ra

  def rebuild(self) -> None:
    while self.worklist:
      self.worklist.clear()
      new_hc, merges = {}, []
      for cid in list(self.classes):
        if self.find(cid) != cid: continue
        updated = set()
        for op, arg, cs in self.classes[cid]:
          nc = self._canon_node(op, arg, cs)
          updated.add(nc)
          if (prev := new_hc.get(nc)) is not None:
            if self.find(prev) != cid: merges.append((prev, cid))
          else: new_hc[nc] = cid
        self.classes[cid] = updated
      self.hashcons = new_hc
      for a, b in merges: self.union(a, b)

  def add_uop(self, u: UOp, env: tuple[UOp, ...] = (), memo: dict | None = None) -> int:
    memo = {} if memo is None else memo
    if (key := (u, env)) in memo: return self.find(memo[key])
    op = u.op
    if op is Ops.CONST:
      eid = self.add("BCONST", u.arg, ()) if isinstance(u.arg, bool) else self.add_fconst(u.arg) if isinstance(u.arg, float) else self.add_iconst(int(u.arg)) if isinstance(u.arg, int) else self.add("OCONST", u.arg, ())
    elif op is Ops.RANGE:
      b = int(u.src[0].arg) if _is_ci(u.src[0]) else -1
      depth = next((i for i, r in enumerate(reversed(env)) if r is u), None) if u.axis_type is AxisType.WEAK else None
      eid = self.add("DB", (depth, b), ()) if depth is not None else self.add("WRANGE" if u.axis_type is AxisType.WEAK else "LRANGE", (u.arg[1], b), ())
    elif op is Ops.PARAM: eid = self.add("PARAM", (u.arg.slot, u.arg.vmin_vmax, u.src[0].arg if u.src else None), ())
    elif op is Ops.REDUCE:
      rngs = u.src[1:]
      eid = self.add("REDUCE", (u.arg[0].name, tuple(int(r.src[0].arg) if _is_ci(r.src[0]) else -1 for r in rngs)), (self.add_uop(u.src[0], env + rngs, memo),))
    elif op is Ops.MULACC:
      a, b, c = (self.add_uop(s, env, memo) for s in u.src)
      eid = self.add("ADD", None, (self.add("MUL", None, (a, b)), c))
    elif op is Ops.SUB:
      a, b = (self.add_uop(s, env, memo) for s in u.src)
      eid = self.add("ADD", None, (a, self.add("NEG", None, (b,))))
    else:
      cs = tuple(self.add_uop(s, env, memo) for s in u.src)
      known = op in (Ops.ADD, Ops.MUL, Ops.MAX, Ops.AND, Ops.OR, Ops.XOR, Ops.NEG, Ops.FDIV, Ops.RECIP, Ops.EXP2, Ops.LOG2, Ops.SQRT,
                     Ops.WHERE, Ops.CMPLT, Ops.CMPEQ, Ops.CMPNE, Ops.INDEX, Ops.DIV, Ops.MOD, Ops.SHL, Ops.SHR, Ops.TRUNC, Ops.CAST)
      name = ("I" + op.name) if op in (Ops.ADD, Ops.MUL, Ops.MAX) and tg_dtypes.is_int(u.dtype) else (op.name if known else f"OP:{op.name}")
      eid = self.add(name, u.arg if (not known or op is Ops.CAST) else None, cs)
    memo[key] = eid
    return eid

  def saturate(self, target_a: int, target_b: int, *, max_iters: int = 12) -> bool:
    for _ in range(max_iters):
      if self.equiv(target_a, target_b): return True
      if len(self.hashcons) >= self.max_nodes: break
      merges: list[tuple[int, int]] = []
      def propose(cid: int, new_id: int):
        if self.find(cid) != self.find(new_id): merges.append((cid, new_id))
      for cid, nodes in [(c, list(ns)) for c, ns in self.classes.items() if self.find(c) == c]:
        if len(self.hashcons) >= self.max_nodes: break
        for op, arg, cs in nodes:
          if op == "RECIP":
            for xop, _, xcs in list(self.classes.get(self.find(cs[0]), ())):
              if xop == "RECIP": propose(cid, xcs[0])
              elif xop == "MUL" and len(xcs) <= 6: propose(cid, self.add("MUL", None, tuple(self.add("RECIP", None, (y,)) for y in xcs)))
              elif xop == "EXP2": propose(cid, self.add("EXP2", None, (self.add("NEG", None, (xcs[0],)),)))
          elif op in ("MUL", "ADD"):
            for i, c in enumerate(cs):
              cf = self.find(c)
              if cf != cid and (sub := min((ncs for nop, _, ncs in self.classes.get(cf, ()) if nop == op and cid not in ncs and len(cs) - 1 + len(ncs) <= 64), key=len, default=None)) is not None:
                propose(cid, self.add(op, None, (*(cs[k] for k in range(len(cs)) if k != i), *sub))); break
            if op == "MUL":
              recips = {i: self.find(ncs[0]) for i, c in enumerate(cs) for nop, _, ncs in list(self.classes.get(self.find(c), ())) if nop == "RECIP"}
              for i, tgt in recips.items():
                if (j := next((k for k, c in enumerate(cs) if k != i and self.find(c) == tgt), None)) is not None:
                  rem = tuple(cs[k] for k in range(len(cs)) if k not in (i, j))
                  propose(cid, self.add("MUL", None, rem) if rem else self.add_fconst(1.0))
              exp_idxs = [(i, ncs[0]) for i, c in enumerate(cs) for nop, _, ncs in list(self.classes.get(self.find(c), ())) if nop == "EXP2"]
              if len(exp_idxs) >= 2:
                idxs = {i for i, _ in exp_idxs}
                propose(cid, self.add("MUL", None, (*(cs[k] for k in range(len(cs)) if k not in idxs), self.add("EXP2", None, (self.add("ADD", None, tuple(e for _, e in exp_idxs)),)))))
              for i, c in enumerate(cs):
                others = tuple(cs[k] for k in range(len(cs)) if k != i)
                for nop, narg, ncs in list(self.classes.get(self.find(c), ())):
                  if nop == "REDUCE" and narg[0] == "ADD":
                    propose(cid, self.add("REDUCE", narg, (self.add("MUL", None, (*(self._shift_db(o, len(narg[1])) for o in others), ncs[0])),)))
                  elif nop == "WHERE":
                    b1, b2 = self._const_val.get(self.find(ncs[1])), self._const_val.get(self.find(ncs[2]))
                    pos = all(self._const_val.get(self.find(o), -1.0) > 0 and math.isfinite(self._const_val.get(self.find(o), -1.0)) for o in others)
                    if b1 == 0.0 or b2 == 0.0 or (pos and (b1 == -math.inf or b2 == -math.inf)):
                      propose(cid, self.add("WHERE", None, (ncs[0], self.add("MUL", None, (*others, ncs[1])), self.add("MUL", None, (*others, ncs[2])))))
                if len(cs) <= 4 and ((len(others) == 1 and self.find(others[0]) in self._const_val) or any(oop in ("EXP2", "RECIP") for o in others for oop, _, _ in self.classes.get(self.find(o), ()))):
                  if (add_n := min((ncs for nop, _, ncs in self.classes.get(self.find(c), ()) if nop == "ADD" and len(ncs) <= 4), key=len, default=None)) is not None:
                    propose(cid, self.add("ADD", None, tuple(self.add("MUL", None, (*others, t)) for t in add_n))); break
            else:
              for i, c in enumerate(cs):
                others = tuple(cs[k] for k in range(len(cs)) if k != i)
                for nop, _, ncs in list(self.classes.get(self.find(c), ())):
                  if nop == "WHERE":
                    b1, b2 = self._const_val.get(self.find(ncs[1])), self._const_val.get(self.find(ncs[2]))
                    if b1 == -math.inf or b2 == -math.inf or (b1 is not None and b2 is not None):
                      propose(cid, self.add("WHERE", None, (ncs[0], self.add("ADD", None, (*others, ncs[1])), self.add("ADD", None, (*others, ncs[2])))))
              tc: dict[int, dict[int, float]] = defaultdict(dict)
              for i, c in enumerate(cs):
                cf = self.find(c); tc[cf].setdefault(i, 1.0)
                for nop, _, ncs in list(self.classes.get(cf, ())):
                  if nop == "MUL" and len(ncs) == 2:
                    a0, a1 = self.find(ncs[0]), self.find(ncs[1])
                    if a0 in self._const_val: tc[a1].setdefault(i, self._const_val[a0])
                    elif a1 in self._const_val: tc[a0].setdefault(i, self._const_val[a1])
              for base, seen_i in tc.items():
                if len(seen_i) >= 2:
                  rem = [cs[k] for k in range(len(cs)) if k not in seen_i]
                  if _f32_key(tot := sum(seen_i.values())) != ("f", 0.0): rem.append(self.add("MUL", None, (self.add_fconst(tot), base)))
                  propose(cid, self.add("ADD", None, tuple(rem)) if rem else self.add_fconst(0.0)); break
              if 2 <= len(cs) <= 8:
                fsets = [{self.find(c), *(self.find(x) for nop, _, ncs in self.classes.get(self.find(c), ()) if nop == "MUL" for x in ncs)} for c in cs]
                for fac in sorted(set.intersection(*fsets)):
                  if fac in self._const_val: continue
                  quots, ok = [], True
                  for c in cs:
                    if (cf := self.find(c)) == fac: quots.append(self.add_fconst(1.0))
                    elif (mn := min((ncs for nop, _, ncs in self.classes.get(cf, ()) if nop == "MUL" and fac in (self.find(x) for x in ncs)), key=len, default=None)) is not None:
                      removed, rem = False, []
                      for x in mn:
                        if not removed and self.find(x) == fac: removed = True
                        else: rem.append(x)
                      quots.append(self.add("MUL", None, tuple(rem)) if rem else self.add_fconst(1.0))
                    else: ok = False; break
                  if ok: propose(cid, self.add("MUL", None, (fac, self.add("ADD", None, tuple(quots))))); break
          elif op == "EXP2":
            for xop, _, xcs in list(self.classes.get(self.find(cs[0]), ())):
              if xop == "LOG2": propose(cid, xcs[0])
              elif xop == "ADD" and len(xcs) <= 4: propose(cid, self.add("MUL", None, tuple(self.add("EXP2", None, (y,)) for y in xcs)))
              elif xop == "MUL" and len(xcs) == 2:
                a0, a1 = self.find(xcs[0]), self.find(xcs[1])
                if self._const_val.get(a0) == -1.0: propose(cid, self.add("RECIP", None, (self.add("EXP2", None, (a1,)),)))
                elif self._const_val.get(a1) == -1.0: propose(cid, self.add("RECIP", None, (self.add("EXP2", None, (a0,)),)))
              elif xop == "WHERE" and (self._const_val.get(self.find(xcs[1])) == -math.inf or self._const_val.get(self.find(xcs[2])) == -math.inf):
                propose(cid, self.add("WHERE", None, (xcs[0], self.add("EXP2", None, (xcs[1],)), self.add("EXP2", None, (xcs[2],)))))
          elif op == "LOG2":
            for xop, _, xcs in list(self.classes.get(self.find(cs[0]), ())):
              if xop == "EXP2": propose(cid, xcs[0])
              elif xop == "RECIP": propose(cid, self.add("NEG", None, (self.add("LOG2", None, (xcs[0],)),)))
              elif xop == "MUL" and len(xcs) <= 4: propose(cid, self.add("ADD", None, tuple(self.add("LOG2", None, (y,)) for y in xcs)))
          elif op == "WHERE":
            p, t, f = self.find(cs[0]), self.find(cs[1]), self.find(cs[2])
            if t == f: propose(cid, t)
            for nop, _, ncs in list(self.classes.get(t, ())):
              if nop == "WHERE" and self.find(ncs[0]) == p: propose(cid, self.add("WHERE", None, (p, ncs[1], f)))
            for nop, _, ncs in list(self.classes.get(f, ())):
              if nop == "WHERE" and self.find(ncs[0]) == p: propose(cid, self.add("WHERE", None, (p, t, ncs[2])))
          elif op == "REDUCE" and arg[0] in ("ADD", "MAX"):
            rop, k, inner_bs = arg[0], len(arg[1]), frozenset(range(len(arg[1])))
            hoist_op = "MUL" if rop == "ADD" else "ADD"
            for bop, _, bcs in list(self.classes.get(self.find(cs[0]), ())):
              if bop == hoist_op:
                inv = [c for c in bcs if not (self._free_db.get(self.find(c), frozenset()) & inner_bs)]
                var = [c for c in bcs if (self._free_db.get(self.find(c), frozenset()) & inner_bs)]
                if inv and var:
                  inner = self.add(hoist_op, None, tuple(var)) if len(var) > 1 else var[0]
                  propose(cid, self.add(hoist_op, None, (*(self._shift_db(c, -k) for c in inv), self.add("REDUCE", arg, (inner,)))))
              elif rop == "ADD" and bop == "ADD" and len(bcs) <= 4:
                propose(cid, self.add("ADD", None, tuple(self.add("REDUCE", arg, (t,)) for t in bcs)))
      if not merges: break
      for a, b in merges: self.union(a, b)
      self.rebuild()
    return self.equiv(target_a, target_b)

def _reduce_bounds(u: UOp) -> set[int]:
  return {r.src[0].arg for n in u.toposort() if n.op is Ops.REDUCE for r in n.src[1:] if r.op is Ops.RANGE and _is_ci(r.src[0])}

def _small_cond_loops(w: UOp, g: UOp, max_bound: int = 8) -> list[tuple[int, int]]:
  def collect(u: UOp):
    bs, cs = {}, defaultdict(set)
    for n in u.toposort():
      if n.op is Ops.WHERE and not any(x.op is Ops.REDUCE for x in n.src[0].toposort()):
        cr = n.src[0].render()
        for x in n.src[0].toposort():
          if x.op is Ops.RANGE and x.axis_type is AxisType.LOOP and _is_ci(x.src[0]) and 1 < x.src[0].arg <= max_bound:
            bs[x.arg[1]] = x.src[0].arg; cs[x.arg[1]].add(cr)
    return bs, cs
  (wb, wc), (gb, gc) = collect(w), collect(g)
  return sorted({**wb, **gb}.items(), key=lambda t: (wc.get(t[0]) == gc.get(t[0]), t[1], t[0]))

def _subst_loop(u: UOp, loop_id: int, val: int) -> UOp:
  subs = {n: UOp.const(val, n.dtype) for n in u.toposort() if n.op is Ops.RANGE and n.axis_type is AxisType.LOOP and n.arg[1] == loop_id}
  return u.substitute(subs) if subs else u

def _shared_int_guard(w: UOp, g: UOp) -> UOp | None:
  def guards(u: UOp):
    return [n.src[0] for n in u.toposort() if n.op is Ops.WHERE and n.src[0].op in (Ops.CMPLT, Ops.CMPEQ) and all(tg_dtypes.is_int(s.dtype) for s in n.src[0].src)
            and not any(x.op is Ops.REDUCE or (x.op is Ops.RANGE and x.axis_type is AxisType.WEAK) for x in n.src[0].toposort())]
  shared = list(dict.fromkeys(c for c in guards(w) if c in set(guards(g))))
  if not shared: return None
  return min(shared, key=lambda c: (-max((x.src[0].arg for x in c.toposort() if x.op is Ops.RANGE and _is_ci(x.src[0])), default=0), c.render()))

def prove_equal(want: UOp, got: UOp, *, _split_depth: int = 0, _ctx: dict[UOp, tuple[int, int]] | None = None) -> bool:
  ctx = _ctx or {}
  w, g = _normalize_uop(want, ctx), _normalize_uop(got, ctx)
  if w is g: return True
  def try_eg(a: UOp, b: UOp, *, max_iters: int = 16, max_nodes: int = 16000) -> bool:
    if a is b: return True
    eg = EGraph(max_nodes=max_nodes)
    return eg.saturate(eg.add_uop(a), eg.add_uop(b), max_iters=max_iters)
  wb, gb = _reduce_bounds(w), _reduce_bounds(g)
  cond_loops = _small_cond_loops(w, g) if _split_depth < 3 else []
  shared_guard = _shared_int_guard(w, g) if _split_depth < 3 else None
  fast_kw = dict(max_iters=5, max_nodes=4000) if (cond_loops or shared_guard is not None) else {}
  if wb == gb:
    if try_eg(w, g, **fast_kw): return True
  else:
    all_b, did_tile = wb | gb, False
    for b in sorted(all_b):
      if b > 1 and any(x > b and x % b == 0 for x in all_b):
        did_tile = True
        if try_eg(_normalize_uop(_split_reduce_to_tile(w, b), ctx), _normalize_uop(_split_reduce_to_tile(g, b), ctx), **(dict(max_iters=5, max_nodes=4000) if cond_loops else {})):
          return True
    if (not did_tile and any(b <= 32 for b in (wb ^ gb))) or (wb ^ gb and max(wb ^ gb) <= 16):
      if try_eg(_normalize_uop(_unroll_small_reduces(w, 32), ctx), _normalize_uop(_unroll_small_reduces(g, 32), ctx), **(dict(max_iters=5, max_nodes=4000) if cond_loops else {})):
        return True
    if not cond_loops and not did_tile and try_eg(w, g): return True
  if shared_guard is not None:
    t_ctx, f_ctx = _cond_facts(shared_guard, ctx, True), _cond_facts(shared_guard, ctx, False)
    wt, gt = _refine_branches(w.substitute({shared_guard: UOp.const(True)}), t_ctx), _refine_branches(g.substitute({shared_guard: UOp.const(True)}), t_ctx)
    wf, gf = _refine_branches(w.substitute({shared_guard: UOp.const(False)}), f_ctx), _refine_branches(g.substitute({shared_guard: UOp.const(False)}), f_ctx)
    if (wt is not w or gt is not g) and (wf is not w or gf is not g):
      if prove_equal(wt, gt, _split_depth=_split_depth + 1, _ctx=t_ctx) and prove_equal(wf, gf, _split_depth=_split_depth + 1, _ctx=f_ctx):
        return True
  if cond_loops:
    lid, bound = cond_loops[0]
    if all(prove_equal(_subst_loop(w, lid, v), _subst_loop(g, lid, v), _split_depth=_split_depth + 1, _ctx=ctx) for v in range(bound)):
      return True
  return False
