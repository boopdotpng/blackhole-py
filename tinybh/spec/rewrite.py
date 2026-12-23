"""Algebraic graph rewrite normalizer and equivalence checker for Tensor UOps.

Applies proven-sound rewrites to canonicalize movement ops, transparent casts,
split-K tiled reductions, disjoint shard unions, and commutative/associative
trees. Exact structural equivalence is checked in O(1) via hash-consed pointer
equality (`a_norm is b_norm`), with optional FP64 randomized differential checks.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from tinybh.spec.uop import UOp, const, eval_np

@dataclass(frozen=True, slots=True)
class RewriteStep:
  rule: str
  before: UOp
  after: UOp

@dataclass(frozen=True, slots=True)
class EquivResult:
  exact: bool
  a_norm: UOp
  b_norm: UOp
  max_diff: float | None = None
  trace: tuple[RewriteStep, ...] = ()

def _is_const(u: UOp, val: float) -> bool:
  while u.op in ("EXPAND", "RESHAPE", "PERMUTE"): u = u.src[0]
  return u.op == "CONST" and u.arg == val

def _flatten_assoc(u: UOp, op: str) -> list[UOp]:
  return _flatten_assoc(u.src[0], op) + _flatten_assoc(u.src[1], op) if u.op == op else [u]

def _rebuild_assoc(op: str, terms: list[UOp], shape: tuple[int, ...], dtype: str) -> UOp:
  # Canonical right-folded balanced/sorted binary tree by interned id for commutativity
  ordered = sorted(terms, key=id)
  acc = ordered[0]
  for t in ordered[1:]:
    acc = UOp.make(op, None, (acc, t), shape, dtype)
  return acc

def _extract_k_slice(u: UOp):
  """Recognize EXPAND([RESHAPE](SHRINK(src, bounds))) slicing axis 0 of a K-tiled tensor."""
  cur = u
  if cur.op != "EXPAND": return None
  cur = cur.src[0]
  r_shape = cur.shape
  while cur.op == "RESHAPE": cur = cur.src[0]
  if cur.op != "SHRINK": return None
  bounds = cur.arg
  src = cur.src[0]
  if len(bounds) >= 3 and bounds[0][1] - bounds[0][0] == 1 and all(lo == 0 and hi == d for d, (lo, hi) in zip(src.shape[1:], bounds[1:])):
    return bounds[0][0], src, r_shape
  return None

def _try_merge_split_k(terms: list[UOp]) -> UOp | None:
  """Merge sum_{k=0..T-1} REDUCE_ADD(A[k] * B[k]) -> single matmul over full K."""
  if len(terms) < 2: return None
  parsed = []
  for t in terms:
    if t.op != "REDUCE_ADD" or t.src[0].op != "MUL": return None
    a, b = t.src[0].src
    ua, ub = _extract_k_slice(a), _extract_k_slice(b)
    if ua is None or ub is None or ua[0] != ub[0]: return None
    # Distinguish LHS (..., M, 1, Kb) vs RHS (..., 1, N, Kb)
    if ua[2][-2] == 1 and ub[2][-3] == 1: parsed.append((ua[0], ua[1], ub[1]))
    elif ub[2][-2] == 1 and ua[2][-3] == 1: parsed.append((ua[0], ub[1], ua[1]))
    else: return None
  a0, b0 = parsed[0][1], parsed[0][2]
  if all(p[1] is a0 and p[2] is b0 for p in parsed) and sorted(p[0] for p in parsed) == list(range(a0.shape[0])):
    T, M, Kb = a0.shape[-3:]
    N = b0.shape[-2]
    batch = a0.shape[:-3]
    perm = (*range(len(batch)), len(batch) + 1, len(batch), len(batch) + 2)
    full_a = a0.permute(*perm).reshape(*batch, M, T * Kb)
    full_b = b0.permute(*perm).reshape(*batch, N, T * Kb)
    return full_a @ full_b.T
  return None

def _try_merge_disjoint_pads(terms: list[UOp]) -> UOp | None:
  """Merge sum of zero-padded disjoint contiguous slices covering a full axis -> single tensor."""
  if len(terms) < 2 or not all(t.op == "PAD" and t.arg[1] == 0.0 for t in terms): return None
  # Check all pad along the same axis `ax` over SHRINKs of the same source tensor
  srcs = [t.src[0] for t in terms]
  if not all(s.op == "SHRINK" for s in srcs): return None
  root = srcs[0].src[0]
  if not all(s.src[0] is root for s in srcs) or terms[0].shape != root.shape: return None
  for ax in range(root.ndim):
    intervals = []
    ok = True
    for t, s in zip(terms, srcs):
      pads = t.arg[0]
      bounds = s.arg
      for i in range(root.ndim):
        if i == ax:
          if pads[i][0] != bounds[i][0] or root.shape[i] - pads[i][1] != bounds[i][1]: ok = False; break
        else:
          if pads[i] != (0, 0) or bounds[i] != (0, root.shape[i]): ok = False; break
      if not ok: break
      intervals.append(bounds[ax])
    if ok:
      intervals.sort()
      if intervals[0][0] == 0 and intervals[-1][1] == root.shape[ax] and all(intervals[i][1] == intervals[i + 1][0] for i in range(len(intervals) - 1)):
        return root
  return None

def normalize(root: UOp, *, strip_casts: bool = True, trace: list[RewriteStep] | None = None) -> UOp:
  memo: dict[UOp, UOp] = {}

  def go(u: UOp) -> UOp:
    if (res := memo.get(u)) is not None: return res
    src = tuple(go(s) for s in u.src)
    cur = UOp.make(u.op, u.arg, src, u.shape, u.dtype)
    rule, nxt = _step(cur)
    if nxt is not cur:
      if trace is not None: trace.append(RewriteStep(rule, cur, nxt))
      nxt = go(nxt)
    memo[u] = nxt
    return nxt

  def _step(u: UOp) -> tuple[str, UOp]:
    # 1. Strip transparent wrappers (CONTRACT, and CAST when checking algebraic equivalence)
    if u.op == "CONTRACT": return "strip_contract", u.src[0]
    if strip_casts and u.op == "CAST": return "strip_cast", u.src[0]

    # 2. Movement-op identities & fusion
    if u.op == "RESHAPE":
      s = u.src[0]
      if s.shape == u.shape: return "reshape_id", s
      if s.op == "RESHAPE": return "reshape_fuse", s.src[0].reshape(u.shape)
    if u.op == "PERMUTE":
      s = u.src[0]
      if u.arg == tuple(range(u.ndim)): return "permute_id", s
      if s.op == "PERMUTE":
        p1, p2 = s.arg, u.arg
        return "permute_fuse", s.src[0].permute(*(p1[i] for i in p2))
    if u.op == "EXPAND":
      s = u.src[0]
      if s.shape == u.shape: return "expand_id", s
      if s.op == "EXPAND": return "expand_fuse", s.src[0].expand(*u.shape)
    if u.op == "SHRINK":
      s = u.src[0]
      if s.op == "SHRINK":
        b1, b2 = s.arg, u.arg
        return "shrink_fuse", s.src[0].shrink(tuple((o1 + o2, o1 + h2) for (o1, _), (o2, h2) in zip(b1, b2)))

    # 3. Algebraic identities & ReLU canonicalization (`where(0 < x, x, 0) -> max(x, 0)`)
    if u.op == "WHERE":
      c, a, b = u.src
      if c.op == "CMPLT" and _is_const(c.src[0], 0.0) and c.src[1] is a and _is_const(b, 0.0):
        return "relu_canon", a.maximum(const(0.0, a.shape, a.dtype))
    if u.op == "ADD":
      a, b = u.src
      if _is_const(a, 0.0): return "add_zero_l", b
      if _is_const(b, 0.0): return "add_zero_r", a
      terms = _flatten_assoc(u, "ADD")
      if (merged := _try_merge_split_k(terms)) is not None: return "merge_split_k", merged
      if (merged := _try_merge_disjoint_pads(terms)) is not None: return "merge_disjoint_pads", merged
      if len(terms) > 2:
        rebuilt = _rebuild_assoc("ADD", terms, u.shape, u.dtype)
        return ("add_assoc_canon", rebuilt) if rebuilt is not u else ("", u)
    if u.op == "MUL":
      a, b = u.src
      if _is_const(a, 1.0): return "mul_one_l", b
      if _is_const(b, 1.0): return "mul_one_r", a
      if _is_const(a, 0.0) or _is_const(b, 0.0): return "mul_zero", const(0.0, u.shape, u.dtype)

    # 4. Commutative canonical ordering
    if u.op in ("ADD", "MUL", "MAX", "MIN", "CMPEQ", "CMPNE"):
      a, b = u.src
      if id(a) > id(b): return "comm_order", UOp.make(u.op, u.arg, (b, a), u.shape, u.dtype)

    return "", u

  return go(root)

def _collect_params(u: UOp) -> dict[str, tuple[tuple[int, ...], str]]:
  seen, out = set(), {}
  def walk(x: UOp):
    if x in seen: return
    seen.add(x)
    if x.op == "PARAM": out[str(x.arg)] = (x.shape, x.dtype)
    for s in x.src: walk(s)
  walk(u)
  return out

def equivalent(a: UOp, b: UOp, *, strip_casts: bool = True, numeric_samples: int = 0, seed: int = 0,
               record_trace: bool = False) -> EquivResult:
  tr: list[RewriteStep] | None = [] if record_trace else None
  an, bn = normalize(a, strip_casts=strip_casts, trace=tr), normalize(b, strip_casts=strip_casts, trace=tr)
  steps = tuple(tr) if tr is not None else ()
  if an is bn: return EquivResult(True, an, bn, 0.0 if numeric_samples else None, steps)
  max_diff = None
  if numeric_samples > 0 and an.shape == bn.shape:
    rng = np.random.default_rng(seed)
    params = {**_collect_params(an), **_collect_params(bn)}
    max_diff = 0.0
    for _ in range(numeric_samples):
      env = {k: (rng.integers(0, 4, shp) if dt == "i32" else rng.normal(0.0, 0.5, shp)) for k, (shp, dt) in params.items()}
      diff = float(np.max(np.abs(eval_np(an, env) - eval_np(bn, env))))
      max_diff = max(max_diff, diff)
  return EquivResult(False, an, bn, max_diff, steps)
