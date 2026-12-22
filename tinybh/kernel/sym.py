"""Symbolic integer & boolean index expressions with eager affine/divmod folding and interval bounds.

Replaces tinygrad's UOp + symbolic.py + divandmod.py + _min_max for Blackhole kernel index math,
loop bounds, stride extraction, and when() predicates — with zero UOp or PatternMatcher overhead."""
from __future__ import annotations
import functools, math
from dataclasses import dataclass
from typing import Any, Iterator
from tinybh.helpers import cdiv, cmod, floordiv, floormod

_SYM_OPS = {"+": "+", "-": "-", "*": "*", "//": "//", "%": "%", "cdiv": "cdiv", "cmod": "cmod",
            "&": "&", "|": "|", "^": "^", "<<": "<<", ">>": ">>", "<": "<", "==": "==", "!=": "!=",
            "min": "min", "max": "max"}

def sym(x:int|bool|Sym) -> Sym:
  if isinstance(x, Sym): return x
  if isinstance(x, bool): return Const(x)
  if isinstance(x, int): return Const(x)
  raise TypeError(f"expected int, bool, or Sym, got {type(x).__name__}")

def _as_int(x:int|bool|Sym) -> int|None:
  return int(x.val) if isinstance(x, Const) else int(x) if isinstance(x, (int, bool)) else None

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
  def cdiv(self, o) -> Sym: return _bin("cdiv", self, sym(o))
  def cmod(self, o) -> Sym: return _bin("cmod", self, sym(o))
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
  def __invert__(self) -> Sym: return _bin("==", self, Const(False)) if self.is_bool else _bin("^", self, Const(-1))

  # Comparisons & conditionals (return Sym, never Python bool; use `is` for object identity)
  def __lt__(self, o) -> Sym: return _cmp("<", self, sym(o))
  def __gt__(self, o) -> Sym: return _cmp("<", sym(o), self)
  def __le__(self, o) -> Sym: return ~_cmp("<", sym(o), self)
  def __ge__(self, o) -> Sym: return ~_cmp("<", self, sym(o))
  def eq(self, o) -> Sym: return _cmp("==", self, sym(o))
  def ne(self, o) -> Sym: return _cmp("!=", self, sym(o))
  def min(self, o) -> Sym: return _bin("min", self, sym(o))
  def max(self, o) -> Sym: return _bin("max", self, sym(o))
  def where(self, t, f) -> Sym: return _where(self, sym(t), sym(f))

  def affine(self) -> tuple[int, dict[Var, int]]|None:
    """Return (const, {var: stride}) if this expression is an exact affine combination of Vars, else None."""
    return None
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
  def affine(self) -> tuple[int, dict[Var, int]]: return (int(self.val), {})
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
  def affine(self) -> tuple[int, dict[Var, int]]: return (0, {self: 1})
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
  def affine(self) -> tuple[int, dict[Var, int]]|None:
    if self.op in ("+", "-"):
      aa, ba = self.a.affine(), self.b.affine()
      if aa is None or ba is None: return None
      s = 1 if self.op == "+" else -1
      d = dict(aa[1])
      for k, v in ba[1].items():
        nv = d.get(k, 0) + s * v
        if nv: d[k] = nv
        else: d.pop(k, None)
      return (aa[0] + s * ba[0], d)
    if self.op == "*":
      if isinstance(self.b, Const) and (aa := self.a.affine()) is not None:
        c = int(self.b.val)
        return (aa[0] * c, {k: v * c for k, v in aa[1].items()} if c else {})
      if isinstance(self.a, Const) and (ba := self.b.affine()) is not None:
        c = int(self.a.val)
        return (ba[0] * c, {k: v * c for k, v in ba[1].items()} if c else {})
    return None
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
    if self.op in ("min", "max", "cdiv", "cmod"): return f"{self.op}({self.a.render()}, {self.b.render()})"
    if self.op == "==" and self.b.is_bool and self.b.val is False and self.a.is_bool: return f"!({self.a.render()})"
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
    case "//": return floordiv(int(a), int(b))
    case "%": return floormod(int(a), int(b))
    case "cdiv": return cdiv(int(a), int(b))
    case "cmod": return cmod(int(a), int(b))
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
        qs = (floordiv(a0, b0), floordiv(a0, b1), floordiv(a1, b0), floordiv(a1, b1))
        return (min(qs), max(qs))
    case "%":
      if a0 > a1: return (0, 0)
      if b0 == b1 > 0: return (a0 % b0, a1 % b0) if a0 // b0 == a1 // b0 else (0, b0 - 1)
      if b0 > 0: return (0, b1 - 1)
    case "cdiv":
      if b0 * b1 > 0:
        qs = (cdiv(a0, b0), cdiv(a0, b1), cdiv(a1, b0), cdiv(a1, b1))
        return (min(qs), max(qs))
    case "cmod":
      if b0 == b1 > 0:
        lo = 0 if a0 > 0 else a0 if 0 >= a0 > -b0 else -(b0 - 1)
        hi = 0 if a1 < 0 else a1 if 0 <= a1 < b0 else b0 - 1
        return (lo, hi)
      if b0 > 0: return (0, b1 - 1) if a0 >= 0 else (-(b1 - 1), b1 - 1)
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
  if isinstance(b, Const):
    d = int(b.val)
    if d == 0: raise ZeroDivisionError(f"{op} by zero in {a.render()}")
    if isinstance(a, Const): return Const(floordiv(int(a.val), d) if op == "//" else floormod(int(a.val), d))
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
  if op == "==" and a.is_bool and b.is_bool and b.val is True: return a
  if op == "!=" and a.is_bool and b.is_bool and b.val is False: return a
  if op == "!=" and a.is_bool and b.is_bool and b.val is True: return ~a
  if op == "==" and b.is_bool and b.val is False and isinstance(a, Bin) and a.op == "==" and a.b.is_bool and a.b.val is False and a.a.is_bool:
    return a.a  # !!x -> x
  lo, hi = _bin_bounds(op, a, b)
  if lo == hi: return Const(bool(lo))
  return Bin(op, a, b, (lo, hi))

def _bin(op:str, a:Sym, b:Sym) -> Sym:
  is_bool = op in ("<", "==", "!=") or (op in ("&", "|", "^") and a.is_bool and b.is_bool)
  if isinstance(a, Const) and isinstance(b, Const): return Const(_eval_bin(op, a.val, b.val, is_bool))
  if op in ("&", "|", "min", "max") and a == b: return a
  if op == "^" and a == b: return Const(False if is_bool else 0)
  if op == "&":
    if (isinstance(b, Const) and int(b.val) == 0) or (isinstance(a, Const) and int(a.val) == 0): return Const(False if is_bool else 0)
    if b.is_bool and isinstance(b, Const) and b.val is True: return a
    if a.is_bool and isinstance(a, Const) and a.val is True: return b
  if op == "|":
    if b.is_bool and isinstance(b, Const) and b.val is True: return Const(True)
    if a.is_bool and isinstance(a, Const) and a.val is True: return Const(True)
    if (isinstance(b, Const) and int(b.val) == 0): return a
    if (isinstance(a, Const) and int(a.val) == 0): return b
  if op in ("<<", ">>") and b == Const(0): return a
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
