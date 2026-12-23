"""Integer and boolean expressions for RV32 control flow and addresses."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Iterator
from functools import lru_cache

def sym(x:int|bool|Sym) -> Sym:
  if isinstance(x, Index): return x.expr
  if isinstance(x, Sym): return x
  if isinstance(x, int): return Const(x)
  raise TypeError(f"expected int, bool, or Sym, got {type(x).__name__}")

class Sym:
  """Base class for immutable integer/boolean symbolic expressions."""
  __slots__ = ()
  @property
  def bounds(self) -> tuple[int, int]: raise NotImplementedError
  @property
  def vmin(self) -> int: return self.bounds[0]
  @property
  def vmax(self) -> int: return self.bounds[1]
  @property
  def is_bool(self) -> bool: return False
  @property
  def is_const(self) -> bool: return isinstance(self, Const)
  def __bool__(self) -> bool:
    lo, hi = self.bounds
    if lo == hi: return bool(lo)
    raise ValueError(f"cannot determine truth value of symbolic expression {self.render()} (bounds [{lo}, {hi}])")
  def __int__(self) -> int:
    lo, hi = self.bounds
    if lo == hi: return int(lo)
    raise ValueError(f"cannot convert symbolic expression {self.render()} to int (bounds [{lo}, {hi}])")
  def __index__(self) -> int: return int(self)

  # Arithmetic & bitwise
  def __add__(self, o) -> Sym: return affine_add(self, sym(o))
  def __radd__(self, o) -> Sym: return affine_add(sym(o), self)
  def __sub__(self, o) -> Sym: return affine_add(self, affine_mul(sym(o), -1))
  def __rsub__(self, o) -> Sym: return affine_add(sym(o), affine_mul(self, -1))
  def __neg__(self) -> Sym: return affine_mul(self, -1)
  def __mul__(self, o) -> Sym: return affine_mul(self, sym(o))
  def __rmul__(self, o) -> Sym: return affine_mul(sym(o), self)
  def __floordiv__(self, o) -> Sym: return _divmod("//", self, sym(o))
  def __rfloordiv__(self, o) -> Sym: return _divmod("//", sym(o), self)
  def __mod__(self, o) -> Sym: return _divmod("%", self, sym(o))
  def __rmod__(self, o) -> Sym: return _divmod("%", sym(o), self)
  def __and__(self, o) -> Sym: return _bin("&", self, sym(o))
  def __rand__(self, o) -> Sym: return _bin("&", sym(o), self)
  def __or__(self, o) -> Sym: return _bin("|", self, sym(o))
  def __ror__(self, o) -> Sym: return _bin("|", sym(o), self)
  def __xor__(self, o) -> Sym: return _bin("^", self, sym(o))
  def __rxor__(self, o) -> Sym: return _bin("^", sym(o), self)
  def __lshift__(self, o) -> Sym: return _bin("<<", self, sym(o))
  def __rlshift__(self, o) -> Sym: return _bin("<<", sym(o), self)
  def __rshift__(self, o) -> Sym: return _bin(">>", self, sym(o))
  def __rrshift__(self, o) -> Sym: return _bin(">>", sym(o), self)
  def __invert__(self) -> Sym:
    if isinstance(self, Bin) and self.op == "==": return _cmp("!=", self.a, self.b)
    if isinstance(self, Bin) and self.op == "!=": return _cmp("==", self.a, self.b)
    return _bin("==", self, Const(False)) if self.is_bool else _bin("^", self, Const(-1))

  # Comparisons & conditionals (return Sym, never Python bool; use `is` for object identity)
  def __lt__(self, o) -> Sym: return _cmp("<", self, sym(o))
  def __gt__(self, o) -> Sym: return _cmp("<", sym(o), self)
  def __le__(self, o) -> Sym: return ~_cmp("<", sym(o), self)
  def __ge__(self, o) -> Sym: return ~_cmp("<", self, sym(o))
  def eq(self, o) -> Sym: return _cmp("==", self, sym(o))
  def ne(self, o) -> Sym: return _cmp("!=", self, sym(o))
  def min(self, o) -> Sym: return _bin("min", self, sym(o))
  def max(self, o) -> Sym: return _bin("max", self, sym(o))
  def clamp(self, lo:int, hi:int) -> Sym:
    if lo > hi: raise ValueError("invalid clamp interval")
    return self.max(lo).min(hi)
  def where(self, t, f):
    if not self.is_bool: raise TypeError("where requires a symbolic predicate")
    if hasattr(t, "_as_lane") or hasattr(f, "_as_lane") or isinstance(t, float) or isinstance(f, float):
      from tinybh.kernel.ir import where
      return where(Index(self),t,f)
    return _where(self, sym(t), sym(f))

  def vars(self) -> frozenset[Var]: raise NotImplementedError
  def substitute(self, env:dict[Var, Sym|int]) -> Sym: raise NotImplementedError
  def eval(self, env:dict[str|Var, int]) -> int|bool: raise NotImplementedError
  def render(self) -> str: raise NotImplementedError
  def __str__(self) -> str: return self.render()

@dataclass(frozen=True, slots=True)
class Const(Sym):
  val: int|bool
  @property
  def is_bool(self) -> bool: return isinstance(self.val, bool)
  @property
  def bounds(self) -> tuple[int, int]:
    v = int(self.val)
    return (v, v)
  def vars(self) -> frozenset[Var]: return frozenset()
  def substitute(self, env:dict[Var, Sym|int]) -> Sym: return self
  def eval(self, env:dict[str|Var, int]) -> int|bool: return self.val
  def render(self) -> str: return "true" if self.val is True else "false" if self.val is False else str(self.val)

@dataclass(frozen=True, slots=True)
class Var(Sym):
  """Symbolic variable: loop index ('loop'), hardware special ('special'), kernarg ('param'), or L1 scalar ('scalar')."""
  name: str
  lo: int
  hi: int
  kind: str = "var"
  slot: int = -1
  ref: Any = None
  @property
  def is_bool(self) -> bool: return False
  @property
  def bounds(self) -> tuple[int, int]: return (self.lo, self.hi)
  def vars(self) -> frozenset[Var]: return frozenset((self,))
  def substitute(self, env:dict[Var, Sym|int]) -> Sym: return sym(env[self]) if self in env else self
  def eval(self, env:dict[str|Var, int]) -> int:
    if self in env: return int(env[self])
    if self.name in env: return int(env[self.name])
    raise KeyError(f"unbound Sym Var {self.name!r}")
  def render(self) -> str: return self.name

@dataclass(frozen=True, slots=True)
class Bin(Sym):
  op: str
  a: Sym
  b: Sym
  _bounds: tuple[int, int]
  @property
  def is_bool(self) -> bool:
    return self.op in ("<", "==", "!=") or (self.op in ("&", "|", "^") and self.a.is_bool and self.b.is_bool)
  @property
  def bounds(self) -> tuple[int, int]: return self._bounds
  def vars(self) -> frozenset[Var]: return self.a.vars() | self.b.vars()
  def substitute(self, env:dict[Var, Sym|int]) -> Sym:
    na, nb = self.a.substitute(env), self.b.substitute(env)
    if na is self.a and nb is self.b: return self
    if self.op == "+": return affine_add(na, nb)
    if self.op == "-": return affine_add(na, affine_mul(nb, -1))
    if self.op == "*": return affine_mul(na, nb)
    if self.op in ("//", "%"): return _divmod(self.op, na, nb)
    if self.op in ("<", "==", "!="): return _cmp(self.op, na, nb)
    return _bin(self.op, na, nb)
  def eval(self, env:dict[str|Var, int]) -> int|bool:
    return _eval_bin(self.op, self.a.eval(env), self.b.eval(env), self.is_bool)
  def render(self) -> str:
    if self.op in ("min", "max"): return f"{self.op}({self.a.render()}, {self.b.render()})"
    if self.op == "==" and isinstance(self.b, Const) and self.b.is_bool and self.b.val is False and self.a.is_bool: return f"!({self.a.render()})"
    return f"({self.a.render()} {self.op} {self.b.render()})"

@dataclass(frozen=True, slots=True)
class Where(Sym):
  cond: Sym
  t: Sym
  f: Sym
  _bounds: tuple[int, int]
  @property
  def is_bool(self) -> bool: return self.t.is_bool and self.f.is_bool
  @property
  def bounds(self) -> tuple[int, int]: return self._bounds
  def vars(self) -> frozenset[Var]: return self.cond.vars() | self.t.vars() | self.f.vars()
  def substitute(self, env:dict[Var, Sym|int]) -> Sym:
    nc, nt, nf = self.cond.substitute(env), self.t.substitute(env), self.f.substitute(env)
    return self if (nc is self.cond and nt is self.t and nf is self.f) else _where(nc, nt, nf)
  def eval(self, env:dict[str|Var, int]) -> int|bool: return self.t.eval(env) if self.cond.eval(env) else self.f.eval(env)
  def render(self) -> str: return f"({self.t.render()} if {self.cond.render()} else {self.f.render()})"

# **** Eager smart constructors & algebraic simplification ****

def _eval_bin(op:str, a:int|bool, b:int|bool, is_bool:bool=False) -> int|bool:
  match op:
    case "+": return int(a) + int(b)
    case "-": return int(a) - int(b)
    case "*": return int(a) * int(b)
    case "//": return int(a) // int(b)
    case "%": return int(a) % int(b)
    case "&": return bool(a and b) if is_bool else int(a) & int(b)
    case "|": return bool(a or b) if is_bool else int(a) | int(b)
    case "^": return bool(a) != bool(b) if is_bool else int(a) ^ int(b)
    case "<<": return int(a) << int(b)
    case ">>": return int(a) >> int(b)
    case "<": return int(a) < int(b)
    case "==": return int(a) == int(b)
    case "!=": return int(a) != int(b)
    case "min": return min(int(a), int(b))
    case "max": return max(int(a), int(b))
  raise ValueError(f"unknown op {op!r}")

def _bin_bounds(op:str, a:Sym, b:Sym) -> tuple[int, int]:
  a0, a1 = a.bounds
  b0, b1 = b.bounds
  match op:
    case "+": return (a0 + b0, a1 + b1)
    case "-": return (a0 - b1, a1 - b0)
    case "*":
      ps = (a0 * b0, a0 * b1, a1 * b0, a1 * b1)
      return (min(ps), max(ps))
    case "//":
      if a0 > a1: return (0, 0)
      if b0 * b1 > 0:
        qs = (a0//b0, a0//b1, a1//b0, a1//b1)
        return (min(qs), max(qs))
    case "%":
      if a0 > a1: return (0, 0)
      if b0 == b1 > 0: return (a0 % b0, a1 % b0) if a0 // b0 == a1 // b0 else (0, b0 - 1)
      if b0 > 0: return (0, b1 - 1)
    case "<<" if b0 == b1 >= 0: return (a0 << b0, a1 << b0)
    case ">>" if b0 == b1 >= 0: return (a0 >> b0, a1 >> b0)
    case "&":
      if a.is_bool and b.is_bool: return (int(bool(a0 and b0)), int(bool(a1 and b1)))
      if b0 == b1 >= 0: return (0, b1 if a0 < 0 else min(a1, b1 & ((1 << max(a1, 0).bit_length()) - 1)))
    case "|":
      if a.is_bool and b.is_bool: return (int(bool(a0 or b0)), int(bool(a1 or b1)))
      if a0 >= 0 and b0 >= 0: return (0, (1 << max(a1, b1, 0).bit_length()) - 1)
    case "^":
      if a.is_bool and b.is_bool: return (0, 1)
      if b0 == b1 == -1: return (~a1, ~a0)
      if a0 >= 0 and b0 >= 0: return (0, (1 << max(a1, b1, 0).bit_length()) - 1)
    case "<": return (int(a1 < b0), int(a0 < b1))
    case "==": return (int(a0 == a1 == b0 == b1), int(not (a1 < b0 or b1 < a0)))
    case "!=": return (int(a1 < b0 or b1 < a0), int(not (a0 == a1 == b0 == b1)))
    case "min": return (min(a0, b0), min(a1, b1))
    case "max": return (max(a0, b0), max(a1, b1))
  return (-(1 << 31), (1 << 31) - 1)

def _split_add(x:Sym) -> Iterator[Sym]:
  if isinstance(x, Bin) and x.op == "+":
    yield from _split_add(x.a); yield from _split_add(x.b)
  else: yield x

def _term_coeff(t:Sym) -> tuple[Sym, int]:
  if isinstance(t, Bin) and t.op == "*" and isinstance(t.b, Const): return (t.a, int(t.b.val))
  if isinstance(t, Bin) and t.op == "*" and isinstance(t.a, Const): return (t.b, int(t.a.val))
  return (t, 1)

def _rebuild_sum(const:int, terms:dict[Sym, int]) -> Sym:
  # Recombine (x % d) * k + (x // d) * (k * d) -> x * k
  items = [(t, k) for t, k in terms.items() if k]
  for i, (m, k) in enumerate(items):
    if isinstance(m, Bin) and m.op == "%" and isinstance(m.b, Const) and int(m.b.val) > 0:
      d = int(m.b.val)
      for j, (q, qk) in enumerate(items):
        if i != j and qk == k * d and isinstance(q, Bin) and q.op == "//" and q.a == m.a and q.b == m.b:
          nt = {t: c for idx, (t, c) in enumerate(items) if idx not in (i, j)}
          bt, bk = _term_coeff(m.a)
          nt[bt] = nt.get(bt, 0) + k * bk
          return _rebuild_sum(const, nt)
  parts: list[Sym] = []
  for t, k in sorted(items, key=lambda kv: kv[0].render()):
    parts.append(t if k == 1 else Bin("*", t, Const(k), _bin_bounds("*", t, Const(k))))
  if const or not parts: parts.append(Const(const))
  acc = parts[0]
  for p in parts[1:]:
    lo, hi = _bin_bounds("+", acc, p)
    acc = Const(lo) if lo == hi else Bin("+", acc, p, (lo, hi))
  return acc

def affine_add(a:Sym, b:Sym) -> Sym:
  if isinstance(a, Const) and isinstance(b, Const): return Const(int(a.val) + int(b.val))
  if a == Const(0): return b
  if b == Const(0): return a
  const = 0
  terms: dict[Sym, int] = {}
  for s in (*_split_add(a), *_split_add(b)):
    if isinstance(s, Const): const += int(s.val)
    else:
      t, k = _term_coeff(s)
      terms[t] = terms.get(t, 0) + k
  return _rebuild_sum(const, terms)

def affine_mul(a:Sym, b:Sym|int) -> Sym:
  b = sym(b)
  if isinstance(a, Const) and isinstance(b, Const): return Const(int(a.val) * int(b.val))
  if isinstance(a, Const): a, b = b, a
  if isinstance(b, Const):
    c = int(b.val)
    if c == 0: return Const(0)
    if c == 1: return a
    if isinstance(a, Bin) and a.op == "+":
      return affine_add(affine_mul(a.a, c), affine_mul(a.b, c))
    if isinstance(a, Bin) and a.op == "*" and isinstance(a.b, Const):
      return affine_mul(a.a, int(a.b.val) * c)
    lo, hi = _bin_bounds("*", a, b)
    return Const(lo) if lo == hi else Bin("*", a, b, (lo, hi))
  lo, hi = _bin_bounds("*", a, b)
  return Const(lo) if lo == hi else Bin("*", a, b, (lo, hi))

def _divmod(op:str, a:Sym, b:Sym) -> Sym:
  if b.vmin <= 0 <= b.vmax: raise ZeroDivisionError(f"cannot rule out {op} by zero in {a.render()}")
  if isinstance(b, Const):
    d = int(b.val)
    if isinstance(a, Const): return Const(int(a.val)//d if op == "//" else int(a.val)%d)
    if d == 1: return a if op == "//" else Const(0)
    if d == -1 and op == "//": return -a
    if d > 0:
      if 0 <= a.vmin and a.vmax < d: return Const(0) if op == "//" else a
      # ((x // c) + k) // d -> (x + k*c) // (c*d)
      if op == "//":
        const = 0
        inner = a
        if isinstance(a, Bin) and a.op == "+" and isinstance(a.b, Const): inner, const = a.a, int(a.b.val)
        if isinstance(inner, Bin) and inner.op == "//" and isinstance(inner.b, Const) and int(inner.b.val) > 0:
          c = int(inner.b.val)
          return _divmod("//", affine_add(inner.a, Const(const * c)), Const(c * d))
      # Split exact multiples of d out of an additive sum
      const, q_terms, r_terms = 0, {}, {}
      split = False
      for s in _split_add(a):
        if isinstance(s, Const):
          v = int(s.val)
          if v // d != 0: split = True
          const += v
        else:
          t, k = _term_coeff(s)
          q, r = divmod(k, d)
          if q: split = True; q_terms[t] = q_terms.get(t, 0) + q
          if r: r_terms[t] = r_terms.get(t, 0) + r
      if split:
        rem = _rebuild_sum(const % d, r_terms)
        if op == "%": return _divmod("%", rem, b)
        return affine_add(_rebuild_sum(const // d, q_terms), _divmod("//", rem, b))
      # (x % (k*d)) // d -> (x // d) % k; (x % (k*d)) % d -> x % d
      if isinstance(a, Bin) and a.op == "%" and isinstance(a.b, Const) and int(a.b.val) > 0 and int(a.b.val) % d == 0:
        k = int(a.b.val) // d
        return _divmod("%", _divmod("//", a.a, b), Const(k)) if op == "//" else _divmod("%", a.a, b)
  if a == b: return Const(1) if op == "//" else Const(0)
  return _bin(op, a, b)

def _cmp(op:str, a:Sym, b:Sym) -> Sym:
  if isinstance(a, Const) and isinstance(b, Const): return Const(bool(_eval_bin(op, a.val, b.val, True)))
  if op == "==" and a == b: return Const(True)
  if op in ("<", "!=") and a == b: return Const(False)
  if op == "==" and a.is_bool and isinstance(b, Const) and b.is_bool and b.val is True: return a
  if op == "!=" and a.is_bool and isinstance(b, Const) and b.is_bool and b.val is False: return a
  if op == "!=" and a.is_bool and isinstance(b, Const) and b.is_bool and b.val is True: return ~a
  if op == "==" and isinstance(b, Const) and b.is_bool and b.val is False and isinstance(a, Bin) and a.op == "==" and isinstance(a.b, Const) and a.b.val is False and a.a.is_bool:
    return a.a  # !!x -> x
  lo, hi = _bin_bounds(op, a, b)
  if lo == hi: return Const(bool(lo))
  return Bin(op, a, b, (lo, hi))

def _bin(op:str, a:Sym, b:Sym) -> Sym:
  if op in ("<<",">>"):
    if not 0 <= b.vmin <= b.vmax < 32: raise ValueError("RV32 shifts require a count in 0..31")
    if b == Const(0): return a
  is_bool = op in ("<", "==", "!=") or (op in ("&", "|", "^") and a.is_bool and b.is_bool)
  if isinstance(a, Const) and isinstance(b, Const): return Const(_eval_bin(op, a.val, b.val, is_bool))
  if op in ("&", "|", "min", "max") and a == b: return a
  if op == "^" and a == b: return Const(False if is_bool else 0)
  if op == "&":
    if (isinstance(b, Const) and int(b.val) == 0) or (isinstance(a, Const) and int(a.val) == 0): return Const(False if is_bool else 0)
    if isinstance(b, Const) and (int(b.val) == -1 or 0 <= a.vmin <= a.vmax <= b.val and b.val & (b.val + 1) == 0): return a
    if is_bool and isinstance(a, Const) and a.val: return b
  if op == "|":
    if is_bool and (isinstance(a, Const) and a.val or isinstance(b, Const) and b.val): return Const(True)
    if (isinstance(b, Const) and int(b.val) == 0): return a
    if (isinstance(a, Const) and int(a.val) == 0): return b

  if op == "min":
    if a.vmax <= b.vmin: return a
    if b.vmax <= a.vmin: return b
  if op == "max":
    if a.vmin >= b.vmax: return a
    if b.vmin >= a.vmax: return b
  lo, hi = _bin_bounds(op, a, b)
  if lo == hi: return Const(bool(lo) if is_bool else lo)
  return Bin(op, a, b, (lo, hi))

def _where(c:Sym, t:Sym, f:Sym) -> Sym:
  if isinstance(c, Const): return t if c.val else f
  if isinstance(t, Where) and t.cond == c: t = t.t
  if isinstance(f, Where) and f.cond == c: f = f.f
  if t == f: return t
  if t.is_bool and isinstance(t, Const) and t.val is True and f.is_bool and isinstance(f, Const) and f.val is False: return c
  if t.is_bool and isinstance(t, Const) and t.val is False and f.is_bool and isinstance(f, Const) and f.val is True: return ~c
  # (~c).where(t, f) -> c.where(f, t)
  if isinstance(c, Bin) and c.op == "==" and c.b.is_bool and isinstance(c.b, Const) and c.b.val is False and c.a.is_bool: return Where(c.a, f, t, (min(t.vmin, f.vmin), max(t.vmax, f.vmax)))
  lo, hi = min(t.vmin, f.vmin), max(t.vmax, f.vmax)
  return Const(bool(lo) if (t.is_bool and f.is_bool) else lo) if lo == hi else Where(c, t, f, (lo, hi))

def sided(cond:Sym) -> tuple[Sym, bool]:
  """Strip outer boolean negations, returning (base_cond, polarity)."""
  side = True
  while isinstance(cond, Bin) and cond.op in ("==", "!=") and cond.a.is_bool and isinstance(cond.b, Const):
    cond, side = cond.a, side is (bool(cond.b.val) is (cond.op == "=="))
  return cond, side

_CORE_VARS = frozenset(("core_id", "core_x", "core_y"))

def is_core_only(s:Sym) -> bool:
  """True iff `s` depends solely on static core coordinates (core_id, core_x, core_y)."""
  return all(v.kind == "special" and v.name in _CORE_VARS for v in s.vars())

@lru_cache(maxsize=512)
def eval_core_mask(cond:Sym, cores:int, grid_rows:int=10) -> int|None:
  """Exact bitmask of cores in 0..cores-1 satisfying `cond`, or None if `cond` depends on non-core vars."""
  if not is_core_only(cond): return None
  mask = 0
  for cid in range(cores):
    cx, cy = divmod(cid, grid_rows)
    if cond.eval({"core_id": cid, "core_x": cx, "core_y": cy}): mask |= 1 << cid
  return mask

def core_mask_upper(cond:Sym, cores:int, grid_rows:int=10) -> int:
  """Upper-bound bitmask of cores that can satisfy `cond` (exact for core-only, intersects `&` core conjuncts)."""
  if (m := eval_core_mask(cond, cores, grid_rows)) is not None: return m
  if isinstance(cond, Bin) and cond.op == "&":
    return core_mask_upper(cond.a, cores, grid_rows) & core_mask_upper(cond.b, cores, grid_rows)
  return (1 << cores) - 1

def fmt_core_mask(mask:int, cores:int, grid_rows:int=10) -> str:
  all_m = (1 << cores) - 1
  if (mask & all_m) == all_m: return f"all {cores}c"
  ids = [i for i in range(cores) if (mask >> i) & 1]
  if not ids: return "0c"
  if len(ids) == 1: cx, cy = divmod(ids[0], grid_rows); return f"core({cx},{cy})"
  cxs = {i // grid_rows for i in ids}
  cys = {i % grid_rows for i in ids}
  if len(cxs) == 1 and len(ids) == sum(1 for i in range(cores) if i // grid_rows == next(iter(cxs))):
    return f"cx=={next(iter(cxs))} ({len(ids)}c)"
  if len(cys) == 1 and len(ids) == sum(1 for i in range(cores) if i % grid_rows == next(iter(cys))):
    return f"cy=={next(iter(cys))} ({len(ids)}c)"
  return f"{len(ids)}/{cores}c"

@dataclass(frozen=True, slots=True, eq=False)
class Index:
  """A kernel coordinate. Only this boundary overloads equality. Sym stays a structural key."""
  expr: Sym
  __hash__ = None

  def __bool__(self): raise TypeError("a runtime index has no Python truth value. Use on(), where() or loop()")
  def __neg__(self): return Index(-self.expr)
  def __invert__(self): return Index(~self.expr)
  def clamp(self, lo, hi): return Index(self.expr.clamp(lo,hi))
  def _bin(self, fn, other):
    if not isinstance(other,(int,Index,Sym)): return NotImplemented
    return Index(fn(self.expr,sym(other)))
  def __eq__(self,x): return self._bin(Sym.eq,x)
  def __ne__(self,x): return self._bin(Sym.ne,x)
  def __lt__(self,x): return self._bin(Sym.__lt__,x)
  def __le__(self,x): return self._bin(Sym.__le__,x)
  def __gt__(self,x): return self._bin(Sym.__gt__,x)
  def __ge__(self,x): return self._bin(Sym.__ge__,x)
  def __add__(self,x): return self._bin(Sym.__add__,x)
  def __radd__(self,x): return self._bin(Sym.__radd__,x)
  def __sub__(self,x): return self._bin(Sym.__sub__,x)
  def __rsub__(self,x): return self._bin(Sym.__rsub__,x)
  def __mul__(self,x): return self._bin(Sym.__mul__,x)
  def __rmul__(self,x): return self._bin(Sym.__rmul__,x)
  def __floordiv__(self,x): return self._bin(Sym.__floordiv__,x)
  def __rfloordiv__(self,x): return self._bin(Sym.__rfloordiv__,x)
  def __mod__(self,x): return self._bin(Sym.__mod__,x)
  def __rmod__(self,x): return self._bin(Sym.__rmod__,x)
  def __and__(self,x): return self._bin(Sym.__and__,x)
  def __rand__(self,x): return self._bin(Sym.__rand__,x)
  def __or__(self,x): return self._bin(Sym.__or__,x)
  def __ror__(self,x): return self._bin(Sym.__ror__,x)
  def __xor__(self,x): return self._bin(Sym.__xor__,x)
  def __rxor__(self,x): return self._bin(Sym.__rxor__,x)
  def __lshift__(self,x): return self._bin(Sym.__lshift__,x)
  def __rshift__(self,x): return self._bin(Sym.__rshift__,x)
  def __rlshift__(self,x): return self._bin(Sym.__rlshift__,x)
  def __rrshift__(self,x): return self._bin(Sym.__rrshift__,x)
