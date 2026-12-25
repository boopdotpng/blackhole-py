"""Soundness & property-based fuzzer for sym.py, noc.py, sync.py, validity.py, and verify.py.

Deterministic, seeded, offline-only unittest suite covering:
  1. sym.py: 6,000+ random Sym DAGs vs unsimplified reference AST (eval equivalence,
     interval soundness vmin <= val <= vmax, is_bool, substitute, _exact_div,
     _linear_coeff, eval_core_mask, core_mask_upper).
  2. noc.py: 900+ random affine/nested/periodic expressions vs firmware Odometer
     (`fw/src/loops.cpp`) across every iteration.
  3. sync.py: 600+ random View pairs vs brute-force byte-set disjointness for `_apart`.
  4. validity.py: 500+ random make/project/reduce/normalize sequences vs explicit
     boolean active-lane grids.
  5. verify.py: 450+ random multi-core kernels testing `_output_coverage`, `_alike`,
     and `verify_memory` soundness.
  6. Regression `@unittest.expectedFailure` tests for every confirmed compiler bug
     (BUG-01 through BUG-05).
"""
from __future__ import annotations
from dataclasses import dataclass
from itertools import product
from math import prod
from pathlib import Path
import random
import sys
import unittest
import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path: sys.path.insert(0, _REPO_ROOT)

from tinybh.arch import FACE_ROWS
from tinybh.dtype import AddrSpace, dtypes
from tinybh.hw.program import GRID_ROWS, worker_x, worker_y
from tinybh.kernel.ir import Copy, Gather, Group, Kernel, Pack, Scope, Send, Unpack
from tinybh.kernel.noc import stream_steps
from tinybh.kernel.place import CompileError
from tinybh.kernel.sym import (
  Bin, Const, OPS, Sym, Var, Where, _exact_div, _linear_coeff, core_mask_upper,
  eval_core_mask, is_core_only, sym,
)
from tinybh.kernel.sync import _apart
from tinybh.kernel.validity import Validity, same as valid_same
from tinybh.kernel.verify import _alike, _output_coverage, verify_memory
from tinybh.kernel.view import Buf, ROW_MAJOR, View

# **** Unsimplified reference AST for Sym ****

@dataclass(frozen=True, slots=True)
class _RConst:
  val: int | bool
  is_bool: bool
  def eval(self, env): return self.val

@dataclass(frozen=True, slots=True)
class _RVar:
  var: Var
  is_bool: bool = False
  def eval(self, env): return int(env[self.var])

@dataclass(frozen=True, slots=True)
class _RUnary:
  op: str
  x: object
  is_bool: bool
  def eval(self, env):
    v = self.x.eval(env)
    if self.op == "neg": return -int(v)
    if self.op == "inv": return (not bool(v)) if self.is_bool else (~int(v))
    raise ValueError(self.op)

@dataclass(frozen=True, slots=True)
class _RBin:
  op: str
  a: object
  b: object
  is_bool: bool
  def eval(self, env):
    av, bv = self.a.eval(env), self.b.eval(env)
    cast = bool if self.is_bool and self.op in ("&", "|", "^") else int
    return OPS[self.op](cast(av), cast(bv))

@dataclass(frozen=True, slots=True)
class _RWhere:
  c: object
  t: object
  f: object
  is_bool: bool
  def eval(self, env): return self.t.eval(env) if self.c.eval(env) else self.f.eval(env)


def _sample_envs(vs: list[Var], rng: random.Random, max_samples: int = 64) -> list[dict[Var, int]]:
  """Exhaustive if small Cartesian product, otherwise corners + interesting + random points."""
  if not vs: return [{}]
  total = 1
  for v in vs:
    total *= (v.hi - v.lo + 1)
    if total > max_samples: break
  if total <= max_samples:
    return [dict(zip(vs, vals)) for vals in product(*(range(v.lo, v.hi + 1) for v in vs))]
  interesting: list[list[int]] = []
  for v in vs:
    pts = {v.lo, v.hi, (v.lo + v.hi) // 2}
    for k in (0, 1, -1, 2, -2, v.lo + 1, v.hi - 1):
      if v.lo <= k <= v.hi: pts.add(k)
    interesting.append(sorted(pts))
  envs = [dict(zip(vs, comb)) for comb in product(*([v.lo, v.hi] for v in vs))]
  while len(envs) < max_samples:
    if rng.random() < 0.5:
      envs.append({v: rng.choice(pts) for v, pts in zip(vs, interesting)})
    else:
      envs.append({v: rng.randint(v.lo, v.hi) for v in vs})
  return envs


def _random_vars(rng: random.Random, n: int, *, include_huge: bool = True) -> list[Var]:
  bound_choices = [
    (0, 0), (0, 1), (0, 3), (0, 7), (0, 15), (0, 16), (0, 31), (1, 8), (2, 13),
    (-1, 1), (-4, 4), (-7, 3), (-8, -1), (-16, -5), (-3, 0),
    (0, 63), (5, 5), (-5, -5), (-1000, 1000), (1, 100),
  ]
  if include_huge:
    bound_choices += [(0, 2**31 - 1), (-2**31, 2**31 - 1), (-2**31, -2**30), (2**30, 2**31 - 1)]
  vs = []
  for i in range(n):
    if rng.random() < 0.7:
      lo, hi = rng.choice(bound_choices)
    else:
      a, b = rng.randint(-64, 64), rng.randint(-64, 64)
      lo, hi = (a, b) if a <= b else (b, a)
    vs.append(Var(f"v{i}", lo, hi, "loop"))
  return vs


_CONST_POOL_SMALL = [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, 7, 8, -8, 15, 16, -16, 31, 32, 64, 127, 255, 256]
_CONST_POOL_ALL = _CONST_POOL_SMALL + [2**31 - 1, -2**31]


def _apply_cmp(op: str, a: Sym, ra, b: Sym, rb) -> tuple[Sym, object]:
  if op == "<": return a < b, _RBin("<", ra, rb, True)
  if op == ">": return a > b, _RBin("<", rb, ra, True)
  if op == "<=": return a <= b, _RUnary("inv", _RBin("<", rb, ra, True), True)
  if op == ">=": return a >= b, _RUnary("inv", _RBin("<", ra, rb, True), True)
  if op == "==": return a.eq(b), _RBin("==", ra, rb, True)
  return a.ne(b), _RBin("!=", ra, rb, True)


def _gen_expr(vs: list[Var], rng: random.Random, depth: int, want_bool: bool = False,
              *, avoid_bug01: bool = False) -> tuple[Sym, object]:
  consts = _CONST_POOL_SMALL if avoid_bug01 else _CONST_POOL_ALL
  if depth <= 0 or (depth <= 1 and rng.random() < 0.35):
    if want_bool:
      if rng.random() < 0.25:
        b = rng.choice([True, False])
        return Const(b), _RConst(b, True)
      a, ra = _gen_expr(vs, rng, 0, False, avoid_bug01=avoid_bug01)
      b, rb = _gen_expr(vs, rng, 0, False, avoid_bug01=avoid_bug01)
      return _apply_cmp(rng.choice(["<", ">", "<=", ">=", "==", "!="]), a, ra, b, rb)
    if rng.random() < 0.65 and vs:
      v = rng.choice(vs)
      return v, _RVar(v)
    c = rng.choice(consts)
    return Const(c), _RConst(c, False)

  if want_bool:
    kind = rng.choice(["cmp", "cmp", "logic", "not", "where"])
    if kind == "cmp":
      a, ra = _gen_expr(vs, rng, depth - 1, False, avoid_bug01=avoid_bug01)
      b, rb = _gen_expr(vs, rng, depth - 1, False, avoid_bug01=avoid_bug01)
      return _apply_cmp(rng.choice(["<", ">", "<=", ">=", "==", "!="]), a, ra, b, rb)
    if kind == "not":
      a, ra = _gen_expr(vs, rng, depth - 1, True, avoid_bug01=avoid_bug01)
      return ~a, _RUnary("inv", ra, True)
    if kind == "logic":
      a, ra = _gen_expr(vs, rng, depth - 1, True, avoid_bug01=avoid_bug01)
      b, rb = _gen_expr(vs, rng, depth - 1, True, avoid_bug01=avoid_bug01)
      op = rng.choice(["&", "|", "^", "==", "!="])
      if op == "&": return a & b, _RBin("&", ra, rb, True)
      if op == "|": return a | b, _RBin("|", ra, rb, True)
      if op == "^": return a ^ b, _RBin("^", ra, rb, True)
      if op == "==": return a.eq(b), _RBin("==", ra, rb, True)
      return a.ne(b), _RBin("!=", ra, rb, True)
    c, rc = _gen_expr(vs, rng, depth - 1, True, avoid_bug01=avoid_bug01)
    t, rt = _gen_expr(vs, rng, depth - 1, True, avoid_bug01=avoid_bug01)
    f, rf = _gen_expr(vs, rng, depth - 1, True, avoid_bug01=avoid_bug01)
    return c.where(t, f), _RWhere(rc, rt, rf, True)

  kind = rng.choice([
    "+", "-", "*", "//", "%", "&", "|", "^", "<<", ">>",
    "min", "max", "where", "clamp", "neg", "inv",
  ])
  if kind == "neg":
    a, ra = _gen_expr(vs, rng, depth - 1, False, avoid_bug01=avoid_bug01)
    return -a, _RUnary("neg", ra, False)
  if kind == "inv":
    a, ra = _gen_expr(vs, rng, depth - 1, False, avoid_bug01=avoid_bug01)
    return ~a, _RUnary("inv", ra, False)
  if kind == "clamp":
    a, ra = _gen_expr(vs, rng, depth - 1, False, avoid_bug01=avoid_bug01)
    lo = rng.choice([-32, -8, -1, 0, 1, 4, 16])
    hi = lo + rng.choice([0, 1, 3, 7, 15, 64])
    return a.clamp(lo, hi), _RBin("min", _RBin("max", ra, _RConst(lo, False), False), _RConst(hi, False), False)
  if kind == "where":
    c, rc = _gen_expr(vs, rng, depth - 1, True, avoid_bug01=avoid_bug01)
    t, rt = _gen_expr(vs, rng, depth - 1, False, avoid_bug01=avoid_bug01)
    f, rf = _gen_expr(vs, rng, depth - 1, False, avoid_bug01=avoid_bug01)
    return c.where(t, f), _RWhere(rc, rt, rf, False)
  if kind in ("//", "%"):
    a, ra = _gen_expr(vs, rng, depth - 1, False, avoid_bug01=avoid_bug01)
    if rng.random() < 0.75:
      d = rng.choice([1, 2, 3, 4, 5, 7, 8, 16, 32, -1, -2, -3, -4, -8])
      b, rb = Const(d), _RConst(d, False)
    else:
      b, rb = _gen_expr(vs, rng, depth - 1, False, avoid_bug01=avoid_bug01)
      if b.vmin <= 0 <= b.vmax:
        d = rng.choice([2, 3, 4, 8, -2, -4])
        b, rb = Const(d), _RConst(d, False)
    return (a // b, _RBin("//", ra, rb, False)) if kind == "//" else (a % b, _RBin("%", ra, rb, False))
  if kind in ("<<", ">>"):
    a, ra = _gen_expr(vs, rng, depth - 1, False, avoid_bug01=avoid_bug01)
    if avoid_bug01 or rng.random() < 0.7:
      sh = rng.choice([0, 1, 2, 3, 4, 5, 7] if avoid_bug01 else [0, 1, 2, 3, 4, 5, 7, 15, 16, 31])
      b, rb = Const(sh), _RConst(sh, False)
    else:
      raw_b, raw_rb = _gen_expr(vs, rng, max(0, depth - 2), False, avoid_bug01=avoid_bug01)
      hi_s = rng.choice([1, 3, 7, 15, 31])
      b = raw_b.clamp(0, hi_s)
      rb = _RBin("min", _RBin("max", raw_rb, _RConst(0, False), False), _RConst(hi_s, False), False)
    return (a << b, _RBin("<<", ra, rb, False)) if kind == "<<" else (a >> b, _RBin(">>", ra, rb, False))

  a, ra = _gen_expr(vs, rng, depth - 1, False, avoid_bug01=avoid_bug01)
  b, rb = _gen_expr(vs, rng, depth - 1, False, avoid_bug01=avoid_bug01)
  if kind == "+": return a + b, _RBin("+", ra, rb, False)
  if kind == "-": return a - b, _RBin("-", ra, rb, False)
  if kind == "*": return a * b, _RBin("*", ra, rb, False)
  if kind == "&": return a & b, _RBin("&", ra, rb, False)
  if kind == "|": return a | b, _RBin("|", ra, rb, False)
  if kind == "^": return a ^ b, _RBin("^", ra, rb, False)
  if kind == "min": return a.min(b), _RBin("min", ra, rb, False)
  return a.max(b), _RBin("max", ra, rb, False)


# **** Firmware Odometer Simulator (`fw/src/loops.cpp:Odometer`) ****

def _sim_odometer(rem: int, dims: list[tuple[int, int]], phase: int, total: int) -> list[int]:
  ndims = len(dims)
  if ndims == 1:
    off, step, out = rem, dims[0][1], []
    for _ in range(total):
      out.append(off)
      off += step
    return out
  dim = [d for d, _ in dims]
  idx, delta = [0] * ndims, [0] * ndims
  p, rewind = phase, 0
  for d in range(ndims):
    if dim[d] <= 0: raise ZeroDivisionError(f"odometer dim[{d}]={dim[d]} <= 0")
    idx[d] = p % dim[d]
    p //= dim[d]
    step = dims[d][1]
    delta[d] = step - rewind
    rewind = dim[d] * step
  remaining, off, out = dim[0] - idx[0], rem, []
  for _ in range(total):
    out.append(off)
    off += delta[0]
    remaining -= 1
    if remaining == 0:
      remaining = dim[0]
      for d in range(1, ndims):
        off += delta[d]
        idx[d] += 1
        if idx[d] < dim[d]: break
        idx[d] = 0
  return out


def _view_bytes(v: View, env: dict[Var, int]) -> set[int]:
  off = int(v.offset.eval(env))
  esz = v.dtype.itemsize
  shape = [int(d) for d in v.shape]
  strides = [int(s) for s in v.strides]
  out = set()
  for coords in product(*(range(d) for d in shape)):
    base = (off + sum(i * s for i, s in zip(coords, strides))) * esz
    for b in range(esz): out.add(base + b)
  return out


def _validity_mask(val: Validity | None, shape: tuple[int, ...]) -> np.ndarray:
  h, w = shape[-2:]
  n_faces = int(prod(shape[:-2])) if len(shape) > 2 else 1
  if val is None: return np.ones(shape, dtype=np.bool_)
  mask = np.zeros((n_faces, h, w), dtype=np.bool_)
  for k in range(n_faces):
    r, c = val.at(k)
    mask[k, :max(0, int(r)), :max(0, int(c))] = True
  return mask.reshape(shape)


# **** Fuzz Test Suites ****

class TestSymSoundnessFuzz(unittest.TestCase):
  def test_random_expr_eval_equivalence_6000(self):
    """6,000 random Sym trees (including ±2^31 bounds): verify exact algebraic equivalence & substitute."""
    rng = random.Random(20260401)
    for trial in range(6000):
      vs = _random_vars(rng, rng.randint(2, 4), include_huge=True)
      expr, ref = _gen_expr(vs, rng, rng.randint(1, 4), rng.random() < 0.25, avoid_bug01=False)
      envs = _sample_envs(vs, rng, max_samples=32)
      self.assertLessEqual(expr.vmin, expr.vmax, f"empty bounds {expr.bounds} for {expr}")
      for env in envs:
        got, want = expr.eval(env), ref.eval(env)
        self.assertEqual(got, want, f"[trial {trial}] eval mismatch for {expr} at {env}")
        if expr.is_bool:
          self.assertIsInstance(got, bool, f"[trial {trial}] is_bool=True but got {got!r}")
          self.assertTrue(0 <= expr.vmin <= expr.vmax <= 1)
      if trial % 6 == 0 and vs:
        pick = rng.choice(vs)
        sub_val = rng.randint(pick.lo, pick.hi)
        sub_expr = expr.substitute({pick: sub_val})
        for env in envs[:6]:
          env2 = {**env, pick: sub_val}
          self.assertEqual(sub_expr.eval(env2), expr.eval(env2),
                           f"[trial {trial}] substitute mismatch for {expr}")

  def test_random_expr_interval_soundness_6000(self):
    """6,000 random Sym trees (excluding known BUG-01 dynamic shifts/huge-bitwise): verify vmin <= val <= vmax."""
    rng = random.Random(20260411)
    for trial in range(6000):
      vs = _random_vars(rng, rng.randint(2, 4), include_huge=False)
      expr, ref = _gen_expr(vs, rng, rng.randint(1, 4), rng.random() < 0.25, avoid_bug01=True)
      envs = _sample_envs(vs, rng, max_samples=32)
      self.assertLessEqual(expr.vmin, expr.vmax)
      for env in envs:
        got = expr.eval(env)
        self.assertEqual(got, ref.eval(env))
        iv = int(got)
        # Outside BUG-01 (>32-bit values falling through _bin_bounds fallback), bounds must hold strictly
        if -(1 << 30) < iv < (1 << 30):
          self.assertTrue(expr.vmin <= iv <= expr.vmax,
                          f"[trial {trial}] interval unsound: {expr} bounds={expr.bounds}, eval={iv} at {env}")

  def test_exact_div_and_linear_coeff_fuzz(self):
    rng = random.Random(20260402)
    for _ in range(1000):
      vs = _random_vars(rng, 3)
      expr, _ = _gen_expr(vs, rng, rng.randint(1, 3), False)
      envs = _sample_envs(vs, rng, max_samples=32)
      for d in (1, 2, 3, 4, 8, -2, -4):
        q = _exact_div(expr, d)
        if q is not None:
          for env in envs:
            self.assertEqual(q.eval(env) * d, expr.eval(env))
      for v in vs:
        lc = _linear_coeff(expr, v)
        if lc is not None:
          coeff, base = lc
          self.assertNotIn(v, base.vars())
          for env in envs:
            self.assertEqual(coeff * env[v] + base.eval(env), expr.eval(env))

  def test_core_mask_soundness_fuzz(self):
    rng = random.Random(20260403)
    for _ in range(500):
      cores = rng.choice([1, 2, 4, 10, 14, 24, 32])
      cid = Var("core_id", 0, cores - 1, "special")
      cx = Var("core_x", 0, (cores - 1) // GRID_ROWS, "special")
      cy = Var("core_y", 0, min(cores - 1, GRID_ROWS - 1), "special")
      dyn = Var("k", rng.randint(-4, 0), rng.randint(1, 8), "loop")
      pool = [cid, cx, cy] + ([dyn] if rng.random() < 0.6 else [])
      cond, _ = _gen_expr(pool, rng, rng.randint(1, 3), want_bool=True)

      em = eval_core_mask(cond, cores, GRID_ROWS)
      um = core_mask_upper(cond, cores, GRID_ROWS)
      if is_core_only(cond):
        self.assertIsNotNone(em)
        self.assertEqual(em, um)
        actual = sum(1 << c for c in range(cores)
                     if cond.eval({"core_id": c, "core_x": c // GRID_ROWS, "core_y": c % GRID_ROWS}))
        self.assertEqual(em, actual)
      else:
        self.assertIsNone(em)
        for c in range(cores):
          for kv in range(dyn.lo, dyn.hi + 1):
            if cond.eval({"core_id": c, "core_x": c // GRID_ROWS, "core_y": c % GRID_ROWS, dyn: kv}):
              self.assertTrue((um >> c) & 1, f"core_mask_upper missed core {c} (k={kv}) for {cond}")
              break


class TestNocOdometerFuzz(unittest.TestCase):
  def test_stream_steps_affine_and_periodic_900(self):
    """Fuzz 900 affine, nested-loop, and periodic expressions against firmware Odometer."""
    rng = random.Random(20260404)

    # 1. Nested affine loops (300 trials)
    for trial in range(300):
      depth = rng.randint(1, 4)
      loops, counts = [], []
      outer_v = Var("outer", rng.randint(0, 5), rng.randint(5, 12), "loop")
      for d in range(depth):
        n_concrete = rng.randint(1, 6)
        lv = Var(f"i{d}", 0, n_concrete - 1, "loop")
        if rng.random() < 0.25:
          n_var = Var(f"N{d}", 1, n_concrete, "param")
          loops.append(Scope.loop(lv, n_var))
          counts.append((n_var, rng.randint(1, n_concrete)))
        else:
          loops.append(Scope.loop(lv, n_concrete))
          counts.append((None, n_concrete))
      offset: Sym = outer_v * rng.choice([0, 16, 64, 256]) + rng.choice([0, 16, 32, 128])
      for l in loops:
        offset = offset + l.var * rng.choice([-256, -64, -16, 0, 16, 32, 64, 128, 256, 512])
      if depth >= 2 and rng.random() < 0.4:
        st = rng.choice([16, 64, -32])
        offset = loops[-2].var * (counts[-1][1] * st) + loops[-1].var * st + outer_v * 16

      res = stream_steps(offset, tuple(loops))
      if res is None: continue
      rem, dims, phase = res
      env = {outer_v: rng.randint(outer_v.lo, outer_v.hi)}
      concrete_ns = []
      for nv, nc in counts:
        if nv is not None: env[nv] = nc
        concrete_ns.append(nc)
      odom = _sim_odometer(int(rem.eval(env)), [(int(d.eval(env)), int(st)) for d, st in dims],
                           int(phase.eval(env)), int(prod(concrete_ns)))
      truth = [int(offset.eval({**env, **{l.var: ix for l, ix in zip(loops, idxs)}}))
               for idxs in product(*(range(nc) for nc in concrete_ns))]
      self.assertEqual(odom, truth, f"[affine {trial}] offset={offset}")

    # 2. Periodic single-loop expressions (600 trials)
    for trial in range(600):
      n = rng.randint(2, 48)
      v = Var("i", 0, n - 1, "loop")
      l = Scope.loop(v, n)
      b0 = Var("base", rng.choice([0, 0, -4, 1, 3]), rng.choice([4, 12, 24]), "param")
      if b0.lo > b0.hi: b0 = Var("base", 0, 12, "param")

      offset: Sym = Const(rng.choice([0, 16, 64, 1024]))
      for _ in range(rng.randint(1, 4)):
        kind = rng.choice(["div", "mod", "divmod", "linear", "nested_div"])
        scale = rng.choice([-256, -64, -16, 16, 32, 64, 128, 256, 512])
        d1, d2 = rng.choice([2, 3, 4, 6, 8, 12]), rng.choice([2, 3, 4])
        if rng.random() < 0.4: sh = b0 + rng.choice([0, 1, 2, -1, 3, d1])
        elif rng.random() < 0.5: sh = Const(rng.choice([0, 1, 2, 3, 5, 7, -1, -2]))
        else: sh = Const(0)
        x = v + sh
        if kind == "div": term = (x // d1) * scale
        elif kind == "mod": term = (x % d1) * scale
        elif kind == "divmod": term = ((x // d1) % d2) * scale
        elif kind == "nested_div": term = ((x // d1) // d2) * scale
        else: term = v * scale
        offset = offset + term

      res = stream_steps(offset, (l,))
      if res is None: continue
      rem, dims, phase = res
      for bv in sorted({b0.lo, b0.hi, (b0.lo + b0.hi) // 2, rng.randint(b0.lo, b0.hi)}):
        env = {b0: bv}
        odom = _sim_odometer(int(rem.eval(env)), [(int(d.eval(env)), int(st)) for d, st in dims],
                             int(phase.eval(env)), n)
        truth = [int(offset.eval({b0: bv, v: it})) for it in range(n)]
        self.assertEqual(odom, truth, f"[periodic {trial}] offset={offset} base={bv}")


class TestSyncApartFuzz(unittest.TestCase):
  def test_apart_soundness_aligned_strides_600(self):
    """Fuzz 600 View pairs (16-aligned strides; see BUG-02 for non-16 strides): `_apart` => disjoint bytes."""
    rng = random.Random(20260405)
    for trial in range(600):
      dt = rng.choice([dtypes.f32, dtypes.bf16, dtypes.i32, dtypes.u8])
      buf_dram = Buf(1, AddrSpace.GLOBAL, dt, (16, 16, 16), "d", slot=0)
      buf_l1 = Buf(2, AddrSpace.LOCAL, dt, (16, 16, 16), "l")
      target_dram = rng.random() < 0.5
      buf = buf_dram if target_dram else buf_l1
      other_buf = buf_l1 if target_dram else buf_dram

      use_loop = rng.random() < 0.65
      n_outer = rng.randint(1, 6)
      v_outer = Var("i", 0, n_outer - 1, "loop")
      use_inner = use_loop and rng.random() < 0.4
      n_inner = rng.randint(2, 4)
      v_inner = Var("j", 0, n_inner - 1, "loop")

      def make_view():
        kind = rng.choice(["contig16", "contig_small", "strided2d", "col_interleaved"])
        if kind == "contig16": shape, strides = (rng.choice([1, 2]), 16), (16, 1)
        elif kind == "contig_small": shape, strides = (rng.choice([1, 2, 4, 8]),), (1,)
        elif kind == "strided2d": shape, strides = (rng.choice([2, 4]), rng.choice([16, 32])), (rng.choice([16, 32, 48, 64]), 1)
        else: shape, strides = (rng.choice([2, 4]), 16), (rng.choice([32, 48, 64]), 1)
        off: Sym = Const(rng.choice([0, 4, 8, 16, 32, 48, 64]))
        if use_loop:
          coeff = rng.choice([-64, -32, -16, 0, 8, 16, 32, 64, 128])
          off = off + ((v_outer % rng.choice([2, 3])) if rng.random() < 0.2 else v_outer) * coeff
        if use_inner:
          off = off + v_inner * rng.choice([-16, 0, 8, 16, 32, 64])
        if off.vmin < 0: off = off + (-off.vmin)
        return View(buf, shape, off, strides, dt)

      v1, v2 = make_view(), make_view()
      o1 = View(other_buf, (int(v1.numel),), Const(0), (1,), dt)
      o2 = View(other_buf, (int(v2.numel),), Const(0), (1,), dt)
      c1, c2 = (Copy(o1, v1), Copy(o2, v2)) if target_dram else (Copy(v1, o1), Copy(v2, o2))
      loop_sc = (Scope.loop(v_outer, n_outer, (Scope.loop(v_inner, n_inner, (c1, c2)),) if use_inner else (c1, c2))
                 if use_loop else None)

      if not _apart(c1, c2, loop_sc, buf if target_dram else None): continue
      if loop_sc is None:
        self.assertFalse(_view_bytes(v1, {}) & _view_bytes(v2, {}), f"[apart {trial}] overlap: {v1} vs {v2}")
      else:
        inner_r = range(n_inner) if use_inner else (0,)
        for i1 in range(n_outer):
          for i2 in range(i1 + 1, n_outer):
            for j1 in inner_r:
              e1 = {v_outer: i1, v_inner: j1} if use_inner else {v_outer: i1}
              b1 = _view_bytes(v1, e1)
              for j2 in inner_r:
                e2 = {v_outer: i2, v_inner: j2} if use_inner else {v_outer: i2}
                self.assertFalse(b1 & _view_bytes(v2, e2), f"[apart {trial}] overlap: {v1}@{e1} vs {v2}@{e2}")


class TestValidityFuzz(unittest.TestCase):
  def test_validity_make_project_reduce_normalize_500(self):
    """Fuzz 500 random Validity make/project/reduce/normalize pipelines vs explicit boolean grids."""
    rng = random.Random(20260406)
    for trial in range(500):
      mode = rng.choice(["row1d", "tile2d", "tile_batch", "strip_vert", "short_face"])
      if mode == "row1d":
        n = rng.randint(1, 6)
        shape, extent = (n, 1, 16), rng.randint((n - 1) * 16 + 1, n * 16)
      elif mode == "tile2d":
        nr, nc = rng.randint(1, 4), rng.randint(1, 4)
        shape = (nr, nc, 16, 16)
        extent = (rng.randint((nr - 1) * 16 + 1, nr * 16), rng.randint((nc - 1) * 16 + 1, nc * 16))
      elif mode == "tile_batch":
        b, nr, nc = rng.randint(1, 3), rng.randint(1, 3), rng.randint(1, 3)
        shape = (b, nr, nc, 16, 16)
        extent = (rng.randint((nr - 1) * 16 + 1, nr * 16), rng.randint((nc - 1) * 16 + 1, nc * 16))
      elif mode == "strip_vert":
        nr = rng.randint(2, 4)
        shape = (nr, 16, 16)
        extent = (rng.randint((nr - 1) * 16 + 1, nr * 16), rng.randint(1, 16))
      else:
        h, nr, nc = rng.choice([2, 4, 8]), rng.randint(1, 3), rng.randint(1, 3)
        shape = (nr, nc, h, 16)
        extent = (rng.randint((nr - 1) * h + 1, nr * h), rng.randint((nc - 1) * 16 + 1, nc * 16))

      val = Validity.make(shape, extent)
      buf = Buf(1, AddrSpace.GLOBAL, dtypes.f32, shape, "x", valid=val)
      v = buf.view()

      gt = np.zeros(shape, dtype=np.bool_)
      if mode == "row1d":
        gt.reshape(-1)[:extent] = True
      elif mode == "strip_vert":
        nr, h, _ = shape
        er, ec = extent
        for r in range(nr): gt[r, :min(h, max(0, er - r * h)), :ec] = True
      else:
        er, ec = extent
        h, w = shape[-2:]
        for r in range(shape[-4]):
          for c in range(shape[-3]):
            gt[..., r, c, :min(h, max(0, er - r * h)), :min(w, max(0, ec - c * w))] = True

      np.testing.assert_array_equal(_validity_mask(val, shape), gt)
      np.testing.assert_array_equal(_validity_mask(val.normalize(shape), shape), gt)

      for _ in range(3):
        idx_list = []
        for d in v.shape[:-2]:
          choice = rng.choice(["all", "slice", "step", "int"])
          if choice == "all" or d == 1: idx_list.append(slice(None))
          elif choice == "int": idx_list.append(rng.randint(0, d - 1))
          elif choice == "slice":
            a = rng.randint(0, d - 1)
            idx_list.append(slice(a, rng.randint(a + 1, d)))
          else:
            a = rng.randint(0, d - 1)
            idx_list.append(slice(a, d, rng.choice([1, 2])))
        h = v.shape[-2]
        if h > 1 and rng.random() < 0.35:
          row_h = rng.choice([r for r in FACE_ROWS if r < h])
          r0 = rng.randint(0, h - row_h)
          idx_list.append(slice(r0, r0 + row_h))
        else:
          idx_list.append(slice(None))
        idx_list.append(slice(None))
        idx = tuple(idx_list)

        gt_sub = gt[idx]
        has_empty_face_rows = (idx[-2] != slice(None)) and not np.all(gt_sub.reshape(-1, gt_sub.shape[-2], 16).any(axis=(1, 2)))
        try:
          v_sub = v[idx]
          val_sub = v_sub.valid
        except ValueError:
          self.assertTrue(has_empty_face_rows, f"[trial {trial}] unexpected ValueError on {idx}")
          continue
        self.assertFalse(has_empty_face_rows, f"[trial {trial}] empty row face not rejected on {idx}")
        np.testing.assert_array_equal(_validity_mask(val_sub, v_sub.shape), gt_sub)

        sub_rank = len(v_sub.shape) - 2
        avail_axes = list(range(sub_rank)) + [sub_rank, sub_rank + 1]
        axes = set(rng.sample(avail_axes, rng.randint(1, len(avail_axes))))
        dims = tuple(n for i, n in enumerate(v_sub.shape[:-2]) if i not in axes)
        out_shape = (*dims, 1 if sub_rank in axes else v_sub.shape[-2], 16)
        if val_sub is not None:
          red_val = val_sub.reduce(v_sub.shape, axes, out_shape)
          gt_red = np.any(gt_sub, axis=tuple(sorted(axes)), keepdims=True)
          squeeze = tuple(a for a in sorted(axes) if a < sub_rank)
          if squeeze: gt_red = np.squeeze(gt_red, axis=squeeze)
          if (sub_rank + 1) in axes: gt_red = np.broadcast_to(gt_red, (*gt_red.shape[:-1], 16))
          np.testing.assert_array_equal(_validity_mask(red_val, out_shape), gt_red)


class TestVerifySoundnessFuzz(unittest.TestCase):
  def test_output_coverage_fuzz_250(self):
    """Fuzz 250 multi-core DRAM output write patterns: exact partitions pass, overlap/incomplete fail."""
    rng = random.Random(20260407)
    for trial in range(250):
      cores = rng.choice([1, 2, 3, 4, 6, 8, 12])
      n_tiles = rng.randint(1, 24)
      dt = rng.choice([dtypes.f32, dtypes.bf16])
      out_buf = Buf(1, AddrSpace.GLOBAL, dt, (n_tiles, 16, 16), "out", slot=0, output=True)
      l1_buf = Buf(2, AddrSpace.LOCAL, dt, (16, 16), "s")
      cid = Var("core_id", 0, cores - 1, "special")

      mode = rng.choice([
        "exact_shard", "exact_reverse", "exact_split_guards",
        "overlap_dup", "missing_one", "overlap_uniform_unguarded",
        "exact_2d_strided", "incomplete_strided",
      ])
      nodes, counts = [], np.zeros(n_tiles, dtype=np.int64)

      if mode == "exact_shard":
        q, r = divmod(n_tiles, cores)
        base, cnt = cid * q + cid.min(r), (cid < r).where(q + 1, q)
        i = Var("i", 0, max(0, cnt.vmax - 1), "loop")
        nodes = [Scope.loop(i, cnt, (Copy(out_buf.view()[base + i], l1_buf.view()),))]
        counts[:] = 1
      elif mode == "exact_reverse":
        q, r = divmod(n_tiles, cores)
        base, cnt = cid * q + cid.min(r), (cid < r).where(q + 1, q)
        i = Var("i", 0, max(0, cnt.vmax - 1), "loop")
        nodes = [Scope.loop(i, cnt, (Copy(out_buf.view()[base + (cnt - 1 - i)], l1_buf.view()),))]
        counts[:] = 1
      elif mode == "exact_split_guards":
        cut = rng.randint(0, n_tiles)
        if cut > 0:
          i0 = Var("i0", 0, cut - 1, "loop")
          nodes.append(Scope.guard(cid.eq(0), (Scope.loop(i0, cut, (Copy(out_buf.view()[i0], l1_buf.view()),)),)))
          counts[:cut] += 1
        if cut < n_tiles:
          i1 = Var("i1", 0, n_tiles - cut - 1, "loop")
          nodes.append(Scope.guard(cid.eq(min(1, cores - 1)), (Scope.loop(i1, n_tiles - cut, (Copy(out_buf.view()[cut + i1], l1_buf.view()),)),)))
          counts[cut:] += 1
      elif mode == "overlap_dup":
        i, dup = Var("i", 0, n_tiles - 1, "loop"), rng.randint(0, n_tiles - 1)
        nodes = [Scope.guard(cid.eq(0), (Scope.loop(i, n_tiles, (Copy(out_buf.view()[i], l1_buf.view()),)), Copy(out_buf.view()[dup], l1_buf.view())))]
        counts[:] = 1; counts[dup] += 1
      elif mode == "missing_one":
        i, skip = Var("i", 0, n_tiles - 1, "loop"), rng.randint(0, n_tiles - 1)
        nodes = [Scope.guard(cid.eq(0), (Scope.loop(i, n_tiles, (Scope.guard(i.ne(skip), (Copy(out_buf.view()[i], l1_buf.view()),)),)),))]
        counts[:] = 1; counts[skip] = 0
      elif mode == "overlap_uniform_unguarded":
        waves = (n_tiles + cores - 1) // cores
        w = Var("w", 0, waves - 1, "loop")
        nodes = [Scope.loop(w, waves, (Copy(out_buf.view()[(cid + w * cores).min(n_tiles - 1)], l1_buf.view()),))]
        for c in range(cores):
          for wv in range(waves): counts[min(c + wv * cores, n_tiles - 1)] += 1
      elif mode == "exact_2d_strided":
        out_buf = Buf(1, AddrSpace.GLOBAL, dt, (4, 4, 16), "out", slot=0, output=True)
        l1_half = Buf(2, AddrSpace.LOCAL, dt, (2, 4, 16), "s")
        nodes = [Scope.guard(cid.eq(0), (Copy(out_buf.view()[0::2], l1_half.view()), Copy(out_buf.view()[1::2], l1_half.view())))]
        counts = np.ones(1, dtype=np.int64)
      else:
        out_buf = Buf(1, AddrSpace.GLOBAL, dt, (4, 4, 16), "out", slot=0, output=True)
        l1_half = Buf(2, AddrSpace.LOCAL, dt, (2, 4, 16), "s")
        nodes = [Scope.guard(cid.eq(0), (Copy(out_buf.view()[0::2], l1_half.view()),))]
        counts = np.zeros(1, dtype=np.int64)

      k = Kernel(f"cov_{trial}", (out_buf,), cores, tuple(nodes), (out_buf, l1_buf), (out_buf,))
      should_pass = bool(np.all(counts == 1))
      try:
        _output_coverage(k, k.body)
        passed = True
      except CompileError:
        passed = False
      self.assertEqual(passed, should_pass, f"[cov {trial}] mode={mode} cores={cores} n_tiles={n_tiles}")

  def test_alike_and_verify_memory_soundness_200(self):
    """Fuzz 200 multi-core OOB & uninit L1 patterns: `_alike` must never merge a buggy core with a clean one."""
    rng = random.Random(20260408)
    for trial in range(200):
      cores = rng.choice([2, 3, 4, 8, 12, 16, 20])
      cid = Var("core_id", 0, cores - 1, "special")
      cx = Var("core_x", 0, (cores - 1) // GRID_ROWS, "special")
      cy = Var("core_y", 0, min(cores - 1, GRID_ROWS - 1), "special")
      n_dram = rng.randint(4, 16)
      in_buf = Buf(1, AddrSpace.GLOBAL, dtypes.f32, (n_dram, 16, 16), "inp", slot=0)
      l1_buf = Buf(2, AddrSpace.LOCAL, dtypes.f32, (2, 16, 16), "s")

      kind = rng.choice([
        "single_core_oob_dram", "loop_core_oob_dram", "single_core_uninit_l1",
        "core_dep_l1_acc", "core_dep_guard_oob", "single_core_oob_via_where",
        "clean_multicore",
      ])
      bad_core = rng.randint(0, cores - 1)
      should_pass = False

      if kind == "single_core_oob_dram":
        v = View(in_buf, (16, 16), cid.eq(bad_core).where(n_dram, 0) * 256, (16, 1), dtypes.f32)
        body = (Copy(l1_buf.view()[0], v),)
      elif kind == "loop_core_oob_dram":
        cnt = cid.eq(bad_core).where(n_dram + 1, max(1, n_dram - 1))
        i = Var("i", 0, n_dram, "loop")
        body = (Scope.loop(i, cnt, (Copy(l1_buf.view()[0], View(in_buf, (16, 16), i * 256, (16, 1), dtypes.f32)),)),)
      elif kind == "single_core_uninit_l1":
        dst_dram = Buf(3, AddrSpace.GLOBAL, dtypes.f32, (cores, 16, 16), "out", slot=1, mutable=True)
        body = (
          Scope.guard(cid.ne(bad_core), (Copy(l1_buf.view()[0], in_buf.view()[0]),)),
          Copy(dst_dram.view()[cid], l1_buf.view()[0]),
        )
        k = Kernel(f"vm_{trial}", (in_buf, dst_dram), cores, body, (in_buf, dst_dram, l1_buf), ())
        with self.assertRaises(CompileError): verify_memory(k, k.body)
        continue
      elif kind == "core_dep_l1_acc":
        d_buf = Buf(3, AddrSpace.REG, dtypes.f32, (16, 16), "d")
        body = (
          Copy(l1_buf.view()[1], in_buf.view()[0]),
          Unpack(0, l1_buf.view()[1], d_buf.view()),
          Pack(l1_buf.view()[0], d_buf.view(), l1_acc=cid.eq(bad_core)),
        )
      elif kind == "core_dep_guard_oob":
        bx, by = divmod(bad_core, GRID_ROWS)
        v = View(in_buf, (16, 16), Const(n_dram * 256), (16, 1), dtypes.f32)
        body = (Scope.guard(cx.eq(bx) & cy.eq(by), (Copy(l1_buf.view()[0], v),)),)
      elif kind == "single_core_oob_via_where":
        i = Var("i", 0, 1, "loop")
        v = View(in_buf, (16, 16), (i + cid.eq(bad_core).where(n_dram - 1, 0)) * 256, (16, 1), dtypes.f32)
        body = (Scope.loop(i, 2, (Copy(l1_buf.view()[0], v),)),)
      else:
        should_pass = True
        v = View(in_buf, (16, 16), (cid % n_dram) * 256, (16, 1), dtypes.f32)
        body = (Copy(l1_buf.view()[0], v),)

      k = Kernel(f"vm_{trial}", (in_buf,), cores, body, (in_buf, l1_buf), ())
      if should_pass:
        verify_memory(k, k.body)
      else:
        with self.assertRaises(CompileError, msg=f"[vm {trial}] {kind} bad_core={bad_core} accepted!"):
          verify_memory(k, k.body)


# **** Confirmed Compiler Bug Regressions (all fixed & enforced) ****

class TestConfirmedSoundnessBugs(unittest.TestCase):
  def test_bug01_sym_shift_interval_unsoundness(self):
    """BUG-01: sym.py:_bin_bounds must bound non-const shifts accurately."""
    s = Var("s", 0, 31, "param")
    e = Const(1) << s
    val = e.eval({s: 31})
    self.assertTrue(e.vmin <= val <= e.vmax, f"interval unsound: {e.bounds} misses {val}")

  def test_bug01_verify_memory_oob_exploit_via_shift_bounds(self):
    """BUG-01 (exploit): verify_memory must reject OOB DRAM read at 234M > 33.5M."""
    s = Var("s", 0, 31, "param")
    off = ((Const(7) << s) // 64).max(0)  # actual at s=31 is 234,881,024
    dram = Buf(1, AddrSpace.GLOBAL, dtypes.u8, (33_554_432 + 256,), "big", slot=0)
    l1 = Buf(2, AddrSpace.LOCAL, dtypes.u8, (256,), "l")
    v = View(dram, (256,), off, (1,), dtypes.u8)
    k = Kernel("oob_exploit", (dram, s), 1, (Copy(l1.view(), v),), (dram, l1), ())
    with self.assertRaises(CompileError):
      verify_memory(k, k.body)

  def test_bug02_sync_apart_non16_stride_race(self):
    """BUG-02: sync.py:_apart must return False for overlapping views with non-16 outer strides."""
    l1 = Buf(1, AddrSpace.LOCAL, dtypes.u8, (6, 24), "l1", layout=ROW_MAJOR)
    dram = Buf(2, AddrSpace.GLOBAL, dtypes.u8, (2, 16), "d", slot=0, layout=ROW_MAJOR)
    v1 = l1.view()[2:5:2, :16]   # bytes [48..63], [96..111]
    v2 = l1.view()[1:3, 8:24]    # bytes [32..47], [56..71] -> overlaps [56..63]!
    self.assertFalse(_apart(Copy(v1, dram.view()), Copy(v2, dram.view()), None))

  def test_bug03_sym_int_identity_preserves_is_bool_corrupting_invert(self):
    """BUG-03: sym.py integer identity rules must clear is_bool so bitwise ~ works."""
    v = Var("v", 0, 1)
    b = v < 1
    for expr in (b & 1, b & -1, b | 0, b + 0, b * 1, b // 1, b % 2, b << 0, b.min(b), b.where(Const(True), Const(1))):
      self.assertFalse(expr.is_bool, f"{expr!r} kept is_bool=True")
      self.assertEqual((~expr).eval({v: 0}), -2)

  def test_bug04_sym_rebuild_sum_unflattened_recombination(self):
    """BUG-04: sym.py:_rebuild_sum must flatten ((x+1)%4)*2 + ((x+1)//4)*8 -> 2*x + 2."""
    x = Var("x", 0, 15, "loop")
    e = ((x + 1) % 4) * 2 + ((x + 1) // 4) * 8
    self.assertEqual(_linear_coeff(e, x), (2, Const(2)))
    self.assertEqual((e - 2 * x).bounds, (2, 2))

  def test_bug05_validity_same_false_negative_above_64_faces(self):
    """BUG-05: validity.py:same must recognize equivalent validities with >=65 faces."""
    v1 = Validity.make((65, 1, 16), 64 * 16 + 5)
    i = v1.index
    v2 = Validity(i, Const(1), (i < 64).where(16, 5))
    self.assertTrue(valid_same(v1, v2))
    self.assertEqual(v2.normalize((65, 1, 16)).extent, (64 * 16 + 5,))


if __name__ == "__main__":
  unittest.main()
