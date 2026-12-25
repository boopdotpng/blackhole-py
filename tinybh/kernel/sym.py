"""Integer and boolean expressions for RV32 control flow and addresses."""
from __future__ import annotations
import operator
from dataclasses import dataclass
from typing import Any, Iterator
from functools import lru_cache, reduce

def sym(x:int|bool|Sym) -> Sym:
  if isinstance(x, Index): return x.expr
  if isinstance(x, Sym): return x
  if isinstance(x, int): return Const(x)
  raise TypeError(f"expected int, bool, or Sym, got {type(x).__name__}")

def _pair(op):
  return (lambda self,x: _binary(op,self,sym(x))), (lambda self,x: _binary(op,sym(x),self))

class Sym:
  """Base class for immutable integer/boolean symbolic expressions."""
  __slots__ = ()
  _bounds: tuple[int,int]
  bounds = property(lambda self: self._bounds)
  vmin = property(lambda self: self.bounds[0])
  vmax = property(lambda self: self.bounds[1])
  is_bool = property(lambda self: False)
  is_const = property(lambda self: isinstance(self, Const))
  def __int__(self) -> int:
    lo,hi = self.bounds
    if lo != hi: raise ValueError(f"expected a constant, got {self} (bounds [{lo}, {hi}])")
    return int(lo)
  __index__ = __int__
  def __bool__(self): return bool(int(self))

  __add__, __radd__ = _pair("+")
  __sub__, __rsub__ = _pair("-")
  __mul__, __rmul__ = _pair("*")
  __floordiv__, __rfloordiv__ = _pair("//")
  __mod__, __rmod__ = _pair("%")
  __and__, __rand__ = _pair("&")
  __or__, __ror__ = _pair("|")
  __xor__, __rxor__ = _pair("^")
  __lshift__, __rlshift__ = _pair("<<")
  __rshift__, __rrshift__ = _pair(">>")
  def __neg__(self): return affine_mul(self,-1)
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
  is_bool = property(lambda self: isinstance(self.val, bool))
  bounds = property(lambda self: (int(self.val),)*2)
  def vars(self) -> frozenset[Var]: return frozenset()
  def substitute(self, env:dict[Var, Sym|int]) -> Sym: return self
  def eval(self, env:dict[str|Var, int]) -> int|bool: return self.val
  def render(self) -> str: return str(self.val).lower()

@dataclass(frozen=True, slots=True)
class Var(Sym):
  """Symbolic variable: loop index ('loop'), hardware special ('special'), kernarg ('param'), or L1 scalar ('scalar')."""
  name: str
  lo: int
  hi: int
  kind: str = "var"
  slot: int = -1
  ref: Any = None
  bounds = property(lambda self: (self.lo, self.hi))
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
  def vars(self) -> frozenset[Var]: return self.a.vars() | self.b.vars()
  def substitute(self, env:dict[Var, Sym|int]) -> Sym:
    na, nb = self.a.substitute(env), self.b.substitute(env)
    if na is self.a and nb is self.b: return self
    return _binary(self.op, na, nb)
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
  is_bool = property(lambda self: self.t.is_bool and self.f.is_bool)
  def vars(self) -> frozenset[Var]: return self.cond.vars() | self.t.vars() | self.f.vars()
  def substitute(self, env:dict[Var, Sym|int]) -> Sym:
    nc, nt, nf = self.cond.substitute(env), self.t.substitute(env), self.f.substitute(env)
    return self if (nc is self.cond and nt is self.t and nf is self.f) else _where(nc, nt, nf)
  def eval(self, env:dict[str|Var, int]) -> int|bool: return self.t.eval(env) if self.cond.eval(env) else self.f.eval(env)
  def render(self) -> str: return f"({self.t.render()} if {self.cond.render()} else {self.f.render()})"

# **** Eager smart constructors & algebraic simplification ****

def _binary(op, a, b):
  if op == "+": return affine_add(a,b)
  if op == "-": return affine_add(a,-b)
  if op == "*": return affine_mul(a,b)
  if op in ("//","%"): return _divmod(op,a,b)
  if op in ("<","==","!="): return _cmp(op,a,b)
  return _bin(op,a,b)

OPS = {"+":operator.add, "-":operator.sub, "*":operator.mul, "//":operator.floordiv, "%":operator.mod,
       "<":operator.lt, "==":operator.eq, "!=":operator.ne, "&":operator.and_, "|":operator.or_, "^":operator.xor,
       "<<":operator.lshift, ">>":operator.rshift, "min":min, "max":max}

def _eval_bin(op, a, b, is_bool=False):
  if op not in OPS: raise ValueError(f"unknown op {op!r}")
  cast = bool if is_bool and op in ("&","|","^") else int
  return OPS[op](cast(a),cast(b))

def _as_int(x:Sym) -> Sym:
  if not x.is_bool: return x
  return Const(int(x.val)) if isinstance(x, Const) else Bin("+", x, Const(0), x.bounds)

def _bin_bounds(op:str, a:Sym, b:Sym) -> tuple[int, int]:
  a0, a1 = a.bounds
  b0, b1 = b.bounds
  match op:
    case "+" | "min" | "max": return OPS[op](a0,b0), OPS[op](a1,b1)
    case "-": return a0-b1, a1-b0
    case "//" if a0 > a1: return 0,0
    case "*" | "//" if op == "*" or b0*b1 > 0:
      ends = [OPS[op](x,y) for x in (a0,a1) for y in (b0,b1)]
      return min(ends),max(ends)
    case "%":
      if a0 > a1: return (0, 0)
      if b0 == b1 > 0: return (a0 % b0, a1 % b0) if a0 // b0 == a1 // b0 else (0, b0 - 1)
      if b0 > 0: return (0, b1 - 1)
      if b1 < 0: return (0, 0) if b0 == b1 == -1 else (b0 + 1, 0)
    case "<<" | ">>" if b0 >= 0:
      ends = [OPS[op](x, y) for x in (a0, a1) for y in (b0, b1)]
      return min(ends), max(ends)
    case "&":
      if a.is_bool and b.is_bool: return (int(bool(a0 and b0)), int(bool(a1 and b1)))
      if b0 == b1 >= 0: return (0, b1 if a0 < 0 else min(a1, b1 & ((1 << max(a1, 0).bit_length()) - 1)))
      w = max(abs(a0), abs(a1), abs(b0), abs(b1), 1).bit_length()
      return (-(1 << w), (1 << w) - 1)
    case "|":
      if a.is_bool and b.is_bool: return (int(bool(a0 or b0)), int(bool(a1 or b1)))
      if a0 >= 0 and b0 >= 0: return (0, (1 << max(a1, b1, 0).bit_length()) - 1)
      w = max(abs(a0), abs(a1), abs(b0), abs(b1), 1).bit_length()
      return (-(1 << w), (1 << w) - 1)
    case "^":
      if a.is_bool and b.is_bool: return (0, 1)
      if b0 == b1 == -1: return (~a1, ~a0)
      if a0 >= 0 and b0 >= 0: return (0, (1 << max(a1, b1, 0).bit_length()) - 1)
      w = max(abs(a0), abs(a1), abs(b0), abs(b1), 1).bit_length()
      return (-(1 << w), (1 << w) - 1)
    case "<": return (int(a1 < b0), int(a0 < b1))
    case "==": return (int(a0 == a1 == b0 == b1), int(not (a1 < b0 or b1 < a0)))
    case "!=": return (int(a1 < b0 or b1 < a0), int(not (a0 == a1 == b0 == b1)))
  w = max(abs(a0), abs(a1), abs(b0), abs(b1), 1).bit_length()
  return (-(1 << w), (1 << w) - 1)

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
  terms = {t:k for t,k in terms.items() if k}
  quotients = {(t.a,t.b):t for t in terms if isinstance(t,Bin) and t.op == "//"}
  for m,k in terms.items():
    if not (isinstance(m,Bin) and m.op == "%" and isinstance(m.b,Const) and m.b.val>0): continue
    q = quotients.get((m.a,m.b))
    if q is None or terms[q] != k*m.b.val: continue
    rest = {t:c for t,c in terms.items() if t not in (m,q)}
    mc, mterms = _terms(m.a)
    for mt, mk in mterms.items(): rest[mt] = rest.get(mt,0) + k*mk
    return _rebuild_sum(const + k*mc, rest)
  parts = [t if k == 1 else Bin("*",t,Const(k),_bin_bounds("*",t,Const(k))) for t,k in sorted(terms.items(),key=lambda kv:str(kv[0]))]
  if const or not parts: parts.append(Const(const))
  res = reduce(lambda a,b:_bin("+",a,b),parts)
  return _as_int(res)

def affine_add(a:Sym, b:Sym) -> Sym:
  if isinstance(a, Const) and isinstance(b, Const): return Const(int(a.val) + int(b.val))
  if a == Const(0): return _as_int(b)
  if b == Const(0): return _as_int(a)
  return _rebuild_sum(*_terms(a,b))

def _terms(*exprs):
  const, terms = 0, {}
  for x in exprs:
    for s in _split_add(x):
      if isinstance(s,Const): const += int(s.val)
      else:
        t,k = _term_coeff(s)
        terms[t] = terms.get(t,0) + k
  return const, terms

def _exact_div(s:Sym, d:int) -> Sym|None:
  if d == 1: return s
  const, terms = _terms(s)
  if const % d or any(k % d for k in terms.values()): return None
  return sum((t*(k//d) for t,k in terms.items() if k),Const(const//d))

def _linear_coeff(s:Sym, v:Var) -> tuple[int, Sym]|None:
  const, terms = _terms(s)
  coeff = terms.pop(v,0)
  if any(v in t.vars() for t in terms): return None
  return coeff, sum((t*k for t,k in terms.items()),Const(0)) + const

def affine_mul(a:Sym, b:Sym|int) -> Sym:
  b = sym(b)
  if isinstance(a, Const) and isinstance(b, Const): return Const(int(a.val) * int(b.val))
  if isinstance(a, Const): a, b = b, a
  if isinstance(b, Const):
    c = int(b.val)
    if c == 0: return Const(0)
    if c == 1: return _as_int(a)
    if isinstance(a, Bin) and a.op == "+":
      return affine_add(affine_mul(a.a, c), affine_mul(a.b, c))
    if isinstance(a, Bin) and a.op == "*" and isinstance(a.b, Const):
      return affine_mul(a.a, int(a.b.val) * c)
  lo, hi = _bin_bounds("*", a, b)
  return Const(lo) if lo == hi else Bin("*", a, b, (lo, hi))

def _divmod(op:str, a:Sym, b:Sym) -> Sym:
  if b.vmin <= 0 <= b.vmax: raise ZeroDivisionError(f"cannot rule out {op} by zero in {a.render()}")
  if isinstance(b, Const):
    d = int(b.val)
    if isinstance(a, Const): return Const(int(a.val)//d if op == "//" else int(a.val)%d)
    if d == 1: return _as_int(a) if op == "//" else Const(0)
    if d == -1 and op == "//": return -a
    if d > 0:
      if 0 <= a.vmin and a.vmax < d: return Const(0) if op == "//" else _as_int(a)
      # ((x // c) + k) // d -> (x + k*c) // (c*d)
      if op == "//":
        const = 0
        inner = a
        if isinstance(a, Bin) and a.op == "+" and isinstance(a.b, Const): inner, const = a.a, int(a.b.val)
        if isinstance(inner, Bin) and inner.op == "//" and isinstance(inner.b, Const) and int(inner.b.val) > 0:
          c = int(inner.b.val)
          return _divmod("//", affine_add(inner.a, Const(const * c)), Const(c * d))
      # Split exact multiples of d out of an additive sum
      const, terms = _terms(a)
      if const//d or any(k//d for k in terms.values()):
        rem = _rebuild_sum(const%d, {t:k%d for t,k in terms.items()})
        if op == "%": return rem % d
        return _rebuild_sum(const//d, {t:k//d for t,k in terms.items()}) + rem//d
      # (x % (k*d)) // d -> (x // d) % k; (x % (k*d)) % d -> x % d
      if isinstance(a, Bin) and a.op == "%" and isinstance(a.b, Const) and int(a.b.val) > 0 and int(a.b.val) % d == 0:
        k = int(a.b.val) // d
        return _divmod("%", _divmod("//", a.a, b), Const(k)) if op == "//" else _divmod("%", a.a, b)
  if a == b: return Const(1) if op == "//" else Const(0)
  return _bin(op, a, b)

def _cmp(op:str, a:Sym, b:Sym) -> Sym:
  if a == b: return Const(op == "==")
  if op in ("==","!=") and a.is_bool and isinstance(b,Const) and b.is_bool:
    if b.val == (op == "=="): return a
    if op == "!=": return ~a
    if isinstance(a,Bin) and a.op == "==" and isinstance(a.b,Const) and a.b.val is False and a.a.is_bool: return a.a
  return _bin(op,a,b)

def _bin(op:str, a:Sym, b:Sym) -> Sym:
  if op in ("<<",">>"):
    if not 0 <= b.vmin <= b.vmax < 32: raise ValueError("RV32 shifts require a count in 0..31")
    if b == Const(0): return _as_int(a)
  is_bool = op in ("<", "==", "!=") or (op in ("&", "|", "^") and a.is_bool and b.is_bool)
  if isinstance(a, Const) and isinstance(b, Const): return Const(_eval_bin(op, a.val, b.val, is_bool))
  if op in ("&", "|", "min", "max") and a == b: return a if is_bool else _as_int(a)
  if op == "^" and a == b: return Const(False if is_bool else 0)
  if op == "&":
    if (isinstance(b, Const) and int(b.val) == 0) or (isinstance(a, Const) and int(a.val) == 0): return Const(False if is_bool else 0)
    if isinstance(b, Const) and (int(b.val) == -1 or 0 <= a.vmin <= a.vmax <= b.val and b.val & (b.val + 1) == 0):
      return a if is_bool else _as_int(a)
    if is_bool and isinstance(a, Const) and a.val: return b
  if op == "|":
    if is_bool and (isinstance(a, Const) and a.val or isinstance(b, Const) and b.val): return Const(True)
    if (isinstance(b, Const) and int(b.val) == 0): return a if is_bool else _as_int(a)
    if (isinstance(a, Const) and int(a.val) == 0): return b if is_bool else _as_int(b)

  if op == "min":
    if a.vmax <= b.vmin: return _as_int(a)
    if b.vmax <= a.vmin: return _as_int(b)
  if op == "max":
    if a.vmin >= b.vmax: return _as_int(a)
    if b.vmin >= a.vmax: return _as_int(b)
  lo, hi = _bin_bounds(op, a, b)
  if lo == hi: return Const(bool(lo) if is_bool else lo)
  return Bin(op, a, b, (lo, hi))

def _where(c:Sym, t:Sym, f:Sym) -> Sym:
  keep_bool = t.is_bool and f.is_bool
  if isinstance(c, Const):
    chosen = t if c.val else f
    return chosen if keep_bool else _as_int(chosen)
  if isinstance(t, Where) and t.cond == c: t = t.t
  if isinstance(f, Where) and f.cond == c: f = f.f
  if t == f: return t if keep_bool else _as_int(t)
  if isinstance(t,Const) and isinstance(f,Const) and keep_bool: return c if t.val else ~c
  # (~c).where(t, f) -> c.where(f, t)
  if isinstance(c,Bin) and c.op == "==" and isinstance(c.b,Const) and c.b.val is False and c.a.is_bool: c,t,f = c.a,f,t
  lo, hi = min(t.vmin, f.vmin), max(t.vmax, f.vmax)
  return Const(bool(lo) if keep_bool else lo) if lo == hi else Where(c, t, f, (lo, hi))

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
  ids = [i for i in range(cores) if mask >> i & 1]
  n = len(ids)
  if n == cores: return f"all {cores}c"
  if not n: return "0c"
  x,y = divmod(ids[0],grid_rows)
  if n == 1: return f"core({x},{y})"
  if ids == list(range(x*grid_rows,min(cores,(x+1)*grid_rows))): return f"cx=={x} ({n}c)"
  if ids == list(range(y,cores,grid_rows)): return f"cy=={y} ({n}c)"
  return f"{n}/{cores}c"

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
  def _ops(*ops): return tuple(lambda self,x,fn=fn: self._bin(fn,x) for fn in ops)
  __eq__, __ne__ = _ops(Sym.eq,Sym.ne)
  __lt__, __le__, __gt__, __ge__ = _ops(Sym.__lt__,Sym.__le__,Sym.__gt__,Sym.__ge__)
  __add__, __radd__ = _ops(Sym.__add__,Sym.__radd__)
  __sub__, __rsub__ = _ops(Sym.__sub__,Sym.__rsub__)
  __mul__, __rmul__ = _ops(Sym.__mul__,Sym.__rmul__)
  __floordiv__, __rfloordiv__ = _ops(Sym.__floordiv__,Sym.__rfloordiv__)
  __mod__, __rmod__ = _ops(Sym.__mod__,Sym.__rmod__)
  __and__, __rand__ = _ops(Sym.__and__,Sym.__rand__)
  __or__, __ror__ = _ops(Sym.__or__,Sym.__ror__)
  __xor__, __rxor__ = _ops(Sym.__xor__,Sym.__rxor__)
  __lshift__, __rlshift__ = _ops(Sym.__lshift__,Sym.__rlshift__)
  __rshift__, __rrshift__ = _ops(Sym.__rshift__,Sym.__rrshift__)
