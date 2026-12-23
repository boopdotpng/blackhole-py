"""Minimal closed Tensor-UOp frontend and FP64 reference evaluator.

Mirrors `lean/Blackhole/Spec/Tensor.lean` 1:1 (Sources, 5 Movement Ops, Index,
Reduce, Elementwise ALU, Cast, TopK, and transparent PrecisionContract markers).
Every high-level tensor operation (`@`, `.silu()`, `.softmax()`, `.rmsnorm()`)
decomposes into this closed, hash-consed DAG.
"""
from __future__ import annotations
from dataclasses import dataclass
from math import log2 as _log2, prod
import numpy as np

LN2 = 0.6931471805599453
LOG2E = 1.4426950408889634

@dataclass(frozen=True, slots=True)
class PrecisionContract:
  storage: str | None = None
  accumulate: str | None = None
  full_product: bool = False
  max_abs_err: float | None = None
  max_rel_err: float | None = None

_INTERN: dict[tuple, UOp] = {}

def broadcast_shape(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
  n = max(len(a), len(b))
  aa = (1,) * (n - len(a)) + a
  bb = (1,) * (n - len(b)) + b
  out = []
  for x, y in zip(aa, bb):
    if x != y and x != 1 and y != 1: raise ValueError(f"cannot broadcast {a} and {b}")
    out.append(max(x, y))
  return tuple(out)

def _align(a: UOp, b: UOp) -> tuple[UOp, UOp]:
  shp = broadcast_shape(a.shape, b.shape)
  def fit(u: UOp) -> UOp:
    if len(u.shape) < len(shp): u = u.reshape((1,) * (len(shp) - len(u.shape)) + u.shape)
    return u.expand(*shp) if u.shape != shp else u
  return fit(a), fit(b)

def _wrap(x: UOp | int | float | bool, like: UOp) -> UOp:
  if isinstance(x, UOp): return x
  if isinstance(x, bool): return const(x, (), "bool")
  if isinstance(x, int): return const(x, (), "i32" if like.dtype == "i32" else like.dtype)
  if isinstance(x, float): return const(x, (), "f32" if like.dtype == "i32" else like.dtype)
  raise TypeError(f"unsupported operand {type(x).__name__}")

@dataclass(frozen=True, eq=False, slots=True)
class UOp:
  op: str
  arg: object
  src: tuple[UOp, ...]
  shape: tuple[int, ...]
  dtype: str = "f32"

  @staticmethod
  def make(op: str, arg, src: tuple[UOp, ...], shape: tuple[int, ...], dtype: str = "f32") -> UOp:
    key = (op, arg, src, shape, dtype)
    if (u := _INTERN.get(key)) is None:
      u = _INTERN[key] = UOp(op, arg, src, shape, dtype)
    return u

  @property
  def ndim(self) -> int: return len(self.shape)
  @property
  def numel(self) -> int: return int(prod(self.shape))

  # ---- 5 Tinygrad Movement Ops ----
  def reshape(self, *shape: int) -> UOp:
    tgt = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
    if tgt.count(-1) > 1: raise ValueError(f"multiple -1 in reshape {tgt}")
    if -1 in tgt:
      known = int(prod(d for d in tgt if d != -1))
      if self.numel % known: raise ValueError(f"cannot reshape {self.shape} to {tgt}")
      tgt = tuple(self.numel // known if d == -1 else d for d in tgt)
    if int(prod(tgt)) != self.numel: raise ValueError(f"reshape {self.shape} -> {tgt} changes numel")
    return self if tgt == self.shape else UOp.make("RESHAPE", tgt, (self,), tgt, self.dtype)

  def permute(self, *order: int) -> UOp:
    ord_t = tuple(order[0]) if len(order) == 1 and isinstance(order[0], (tuple, list)) else order
    if sorted(ord_t) != list(range(self.ndim)): raise ValueError(f"invalid permute {ord_t} for {self.shape}")
    if ord_t == tuple(range(self.ndim)): return self
    return UOp.make("PERMUTE", ord_t, (self,), tuple(self.shape[i] for i in ord_t), self.dtype)

  def expand(self, *shape: int) -> UOp:
    tgt = tuple(shape[0]) if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
    if len(tgt) != self.ndim or any(s != t and s != 1 for s, t in zip(self.shape, tgt)):
      raise ValueError(f"cannot expand {self.shape} to {tgt}")
    return self if tgt == self.shape else UOp.make("EXPAND", tgt, (self,), tgt, self.dtype)

  def shrink(self, bounds: tuple[tuple[int, int], ...]) -> UOp:
    if len(bounds) != self.ndim: raise ValueError(f"shrink rank mismatch {bounds} vs {self.shape}")
    out = []
    for d, (lo, hi) in zip(self.shape, bounds):
      if not (0 <= lo <= hi <= d): raise ValueError(f"shrink ({lo}, {hi}) out of bounds for dim {d}")
      out.append(hi - lo)
    if all(lo == 0 and hi == d for d, (lo, hi) in zip(self.shape, bounds)): return self
    return UOp.make("SHRINK", tuple(bounds), (self,), tuple(out), self.dtype)

  def pad(self, pads: tuple[tuple[int, int], ...], value: float = 0.0) -> UOp:
    if len(pads) != self.ndim: raise ValueError(f"pad rank mismatch {pads} vs {self.shape}")
    if any(b < 0 or a < 0 for b, a in pads): raise ValueError(f"negative pad {pads}")
    if all(b == 0 and a == 0 for b, a in pads): return self
    out = tuple(d + b + a for d, (b, a) in zip(self.shape, pads))
    return UOp.make("PAD", (tuple(pads), float(value)), (self,), out, self.dtype)

  def __getitem__(self, idx) -> UOp:
    idxs = idx if isinstance(idx, tuple) else (idx,)
    if any(x is Ellipsis for x in idxs):
      pos = idxs.index(Ellipsis)
      idxs = idxs[:pos] + (slice(None),) * (self.ndim - len(idxs) + 1) + idxs[pos + 1:]
    idxs = idxs + (slice(None),) * (self.ndim - len(idxs))
    bounds, squeeze, gather = [], [], None
    for ax, (d, ix) in enumerate(zip(self.shape, idxs)):
      if isinstance(ix, slice):
        if ix.step not in (None, 1): raise ValueError("only unit-step slices supported in Spec UOp")
        lo = 0 if ix.start is None else (d + ix.start if ix.start < 0 else ix.start)
        hi = d if ix.stop is None else (d + ix.stop if ix.stop < 0 else ix.stop)
        bounds.append((lo, hi))
      elif isinstance(ix, int):
        k = d + ix if ix < 0 else ix
        bounds.append((k, k + 1))
        squeeze.append(ax)
      elif isinstance(ix, UOp):
        if gather is not None: raise ValueError("at most one UOp index per __getitem__")
        bounds.append((0, d))
        gather = (ax, ix)
      else: raise TypeError(f"unsupported index {ix!r}")
    u = self.shrink(tuple(bounds))
    if squeeze:
      u = u.reshape(tuple(d for i, d in enumerate(u.shape) if i not in squeeze))
    if gather is not None:
      ax, g_idx = gather
      ax -= sum(1 for s in squeeze if s < ax)
      u = u.index(ax, g_idx)
    return u

  def index(self, axis: int, idx: UOp) -> UOp:
    ax = axis % self.ndim
    out = self.shape[:ax] + idx.shape + self.shape[ax + 1:]
    return UOp.make("INDEX", ax, (self, idx), out, self.dtype)

  @property
  def T(self) -> UOp:
    if self.ndim < 2: return self
    return self.permute(*range(self.ndim - 2), self.ndim - 1, self.ndim - 2)

  # ---- Closed Unary / Binary / Cast / Reduce / TopK / Contract ----
  def _unary(self, op: str, dtype: str | None = None) -> UOp:
    return UOp.make(op, None, (self,), self.shape, dtype or self.dtype)
  def _bin(self, op: str, o, *, flip: bool = False, dtype: str | None = None) -> UOp:
    a, b = _align(self, _wrap(o, self))
    if flip: a, b = b, a
    return UOp.make(op, None, (a, b), a.shape, dtype or a.dtype)

  def __neg__(self) -> UOp: return self._unary("NEG")
  def recip(self) -> UOp: return self._unary("RECIP")
  def trunc(self) -> UOp: return self._unary("TRUNC")
  def exp2(self) -> UOp: return self._unary("EXP2")
  def log2(self) -> UOp: return self._unary("LOG2")
  def sin(self) -> UOp: return self._unary("SIN")
  def sqrt(self) -> UOp: return self._unary("SQRT")

  def __add__(self, o) -> UOp: return self._bin("ADD", o)
  def __radd__(self, o) -> UOp: return self._bin("ADD", o, flip=True)
  def __sub__(self, o) -> UOp: return self._bin("SUB", o)
  def __rsub__(self, o) -> UOp: return self._bin("SUB", o, flip=True)
  def __mul__(self, o) -> UOp: return self._bin("MUL", o)
  def __rmul__(self, o) -> UOp: return self._bin("MUL", o, flip=True)
  def __truediv__(self, o) -> UOp:
    if isinstance(o, (int, float)): return self * (1.0 / o)
    return self * _wrap(o, self).recip()
  def __rtruediv__(self, o) -> UOp: return _wrap(o, self) * self.recip()
  def __floordiv__(self, o) -> UOp: return self._bin("IDIV", o)
  def __mod__(self, o) -> UOp: return self._bin("MOD", o)
  def __lt__(self, o) -> UOp: return self._bin("CMPLT", o, dtype="bool")
  def __gt__(self, o) -> UOp: return self._bin("CMPLT", o, flip=True, dtype="bool")
  def eq(self, o) -> UOp: return self._bin("CMPEQ", o, dtype="bool")
  def ne(self, o) -> UOp: return self._bin("CMPNE", o, dtype="bool")
  def maximum(self, o) -> UOp: return self._bin("MAX", o)
  def minimum(self, o) -> UOp: return self._bin("MIN", o)
  def cast(self, dtype: str) -> UOp:
    return self if dtype == self.dtype else UOp.make("CAST", dtype, (self,), self.shape, dtype)
  def contract(self, name: str, req: PrecisionContract) -> UOp:
    return UOp.make("CONTRACT", (name, req), (self,), self.shape, self.dtype)

  def _reduce(self, op: str, axis: int | tuple[int, ...] | None, keepdim: bool) -> UOp:
    axes = tuple(range(self.ndim)) if axis is None else ((axis % self.ndim,) if isinstance(axis, int) else tuple(sorted({a % self.ndim for a in axis})))
    u = self
    for ax in reversed(axes):
      out = tuple(d for i, d in enumerate(u.shape) if i != ax)
      u = UOp.make(op, ax, (u,), out, u.dtype)
    if keepdim:
      kept = tuple(1 if i in axes else d for i, d in enumerate(self.shape))
      u = u.reshape(kept)
    return u

  def sum(self, axis: int | tuple[int, ...] | None = None, keepdim: bool = False) -> UOp:
    return self._reduce("REDUCE_ADD", axis, keepdim)
  def max(self, axis: int | tuple[int, ...] | None = None, keepdim: bool = False) -> UOp:
    return self._reduce("REDUCE_MAX", axis, keepdim)
  def prod(self, axis: int | tuple[int, ...] | None = None, keepdim: bool = False) -> UOp:
    return self._reduce("REDUCE_MUL", axis, keepdim)

  # ---- Composed high-level ML ops (all decompose cleanly to the closed UOp set) ----
  def exp(self) -> UOp: return (self * LOG2E).exp2()
  def log(self) -> UOp: return self.log2() * LN2
  def rsqrt(self) -> UOp: return self.sqrt().recip()
  def relu(self) -> UOp: return where(const(0.0, (), self.dtype) < self, self, 0.0)
  def sigmoid(self) -> UOp: return (1.0 + (-self).exp()).recip()
  def silu(self) -> UOp: return self * self.sigmoid()
  def tanh(self) -> UOp: return 2.0 * (2.0 * self).sigmoid() - 1.0
  def mean(self, axis: int | tuple[int, ...] | None = None, keepdim: bool = False) -> UOp:
    axes = tuple(range(self.ndim)) if axis is None else ((axis % self.ndim,) if isinstance(axis, int) else tuple(a % self.ndim for a in axis))
    n = int(prod(self.shape[a] for a in axes))
    return self.sum(axis, keepdim=keepdim) / n
  def softmax(self, axis: int = -1) -> UOp:
    e = (self - self.max(axis, keepdim=True)).exp()
    return e / e.sum(axis, keepdim=True)
  def rmsnorm(self, gamma: UOp, eps: float = 1e-5) -> UOp:
    return self * ((self * self).mean(-1, keepdim=True) + eps).rsqrt() * gamma

  def __matmul__(self, other: UOp) -> UOp:
    if self.ndim < 2 or other.ndim < 2: raise ValueError(f"matmul requires rank >= 2, got {self.shape} @ {other.shape}")
    if self.shape[-1] != other.shape[-2]: raise ValueError(f"matmul dim mismatch {self.shape} @ {other.shape}")
    batch = broadcast_shape(self.shape[:-2], other.shape[:-2])
    M, K, N = self.shape[-2], self.shape[-1], other.shape[-1]
    a = self.reshape((1,) * (len(batch) - (self.ndim - 2)) + self.shape[:-2] + (M, 1, K)).expand(*batch, M, N, K)
    b = other.T.reshape((1,) * (len(batch) - (other.ndim - 2)) + other.shape[:-2] + (1, N, K)).expand(*batch, M, N, K)
    return (a * b).sum(-1)

  # ---- Pretty-print & Lean 4 `Blackhole.Spec.Expr` export ----
  def render(self, indent: int = 0) -> str:
    pad = "  " * indent
    head = f"{pad}{self.op}({self.arg!r}) : {self.dtype}{list(self.shape)}" if self.arg is not None else f"{pad}{self.op} : {self.dtype}{list(self.shape)}"
    return "\n".join([head, *(s.render(indent + 1) for s in self.src)])

  def to_lean(self, slots: dict[str, int] | None = None) -> str:
    """Serialize to `Blackhole.Spec.Expr` (matching `lean/Blackhole/Spec/Tensor.lean`)."""
    slots = {} if slots is None else slots
    sh = "[" + ", ".join(map(str, self.shape)) + "]"
    dt_map = {"bool": ".bool", "i32": ".int32", "u16": ".uint16", "bf16": ".bf16", "f16": ".fp16",
              "f32": ".fp32", "bfp4": ".bfp4", "bfp8": ".bfp8", "fp8e4m3": ".fp8e4m3", "fp8e5m2": ".fp8e5m2"}
    match self.op:
      case "PARAM":
        slot = slots.setdefault(str(self.arg), len(slots))
        return f"(.param {slot} {sh} {dt_map.get(self.dtype, '.fp32')})"
      case "CONST":
        v = self.arg
        if isinstance(v, (int, bool)): return f"(.constInt {int(v)} {sh})"
        num, den = float(v).as_integer_ratio()
        return f"(.constRat {num} {den} {sh})"
      case "IOTA":
        n, start, step = self.arg
        return f"(.iota {n} {start} {step})"
      case "RESHAPE": return f"(.reshape {self.src[0].to_lean(slots)} {sh})"
      case "PERMUTE": return f"(.permute {self.src[0].to_lean(slots)} [{', '.join(map(str, self.arg))}])"
      case "EXPAND": return f"(.expand {sh} {self.src[0].to_lean(slots)})"
      case "SHRINK":
        bs = ", ".join(f"({lo}, {hi - lo})" for lo, hi in self.arg)
        return f"(.shrink {self.src[0].to_lean(slots)} [{bs}])"
      case "PAD":
        pads, _ = self.arg
        bs = ", ".join(f"({b}, {d + b + a})" for d, (b, a) in zip(self.src[0].shape, pads))
        return f"(.pad {self.src[0].to_lean(slots)} [{bs}])"
      case "INDEX": return f"(.index {self.src[0].to_lean(slots)} {self.arg} {self.src[1].to_lean(slots)})"
      case "REDUCE_ADD" | "REDUCE_MAX" | "REDUCE_MUL":
        rop = {"REDUCE_ADD": ".add", "REDUCE_MAX": ".max", "REDUCE_MUL": ".mul"}[self.op]
        ax = self.arg
        src = self.src[0]
        if ax != 0:
          perm = (ax, *(i for i in range(src.ndim) if i != ax))
          src = src.permute(*perm)
        return f"(.reduce {rop} 1 {src.to_lean(slots)})"
      case "NEG" | "RECIP" | "TRUNC" | "EXP2" | "LOG2" | "SIN" | "SQRT":
        return f"(.unary .{self.op.lower()} {self.src[0].to_lean(slots)})"
      case "ADD" | "SUB" | "MUL" | "DIV" | "IDIV" | "MOD" | "MAX" | "CMPLT" | "CMPEQ" | "CMPNE":
        return f"(.binary .{self.op.lower()} {self.src[0].to_lean(slots)} {self.src[1].to_lean(slots)})"
      case "WHERE":
        return f"(.where_ {self.src[0].to_lean(slots)} {self.src[1].to_lean(slots)} {self.src[2].to_lean(slots)})"
      case "CAST":
        return f"(.cast {dt_map.get(self.dtype, '.fp32')} {self.src[0].to_lean(slots)})"
      case _: raise NotImplementedError(f"Lean export not implemented for {self.op}")

def param(name: str, shape: tuple[int, ...], dtype: str = "f32") -> UOp:
  return UOp.make("PARAM", name, (), tuple(shape), dtype)

def const(value: int | float | bool, shape: tuple[int, ...] = (), dtype: str = "f32") -> UOp:
  val = bool(value) if dtype == "bool" else (int(value) if dtype == "i32" else float(value))
  u = UOp.make("CONST", val, (), (), dtype)
  return u.reshape((1,) * len(shape)).expand(*shape) if shape else u

def iota(n: int, start: int = 0, step: int = 1, dtype: str = "i32") -> UOp:
  return UOp.make("IOTA", (n, start, step), (), (n,), dtype)

def where(cond: UOp, a: UOp | float | int, b: UOp | float | int) -> UOp:
  hint = a if isinstance(a, UOp) else (b if isinstance(b, UOp) else const(0.0))
  ta, tb = _align(_wrap(a, hint), _wrap(b, hint))
  c, ta = _align(cond, ta)
  c, tb = _align(c, tb)
  return UOp.make("WHERE", None, (c, ta, tb), ta.shape, ta.dtype)

def maximum(a: UOp, b: UOp | float | int) -> UOp: return a.maximum(b)
def minimum(a: UOp, b: UOp | float | int) -> UOp: return a.minimum(b)

# ---- Exact FP64 NumPy reference evaluator (fast 1 ms falsifier) ----

def eval_np(root: UOp, env: dict[str, np.ndarray]) -> np.ndarray:
  memo: dict[UOp, np.ndarray] = {}
  def go(u: UOp) -> np.ndarray:
    if (v := memo.get(u)) is not None: return v
    match u.op:
      case "PARAM": out = np.asarray(env[str(u.arg)], dtype=np.int64 if u.dtype == "i32" else np.float64).reshape(u.shape)
      case "CONST": out = np.asarray(u.arg, dtype=np.bool_ if u.dtype == "bool" else (np.int64 if u.dtype == "i32" else np.float64))
      case "IOTA":
        n, start, step = u.arg
        out = np.arange(n, dtype=np.int64) * step + start
      case "RESHAPE": out = go(u.src[0]).reshape(u.shape)
      case "PERMUTE": out = np.transpose(go(u.src[0]), u.arg)
      case "EXPAND": out = np.broadcast_to(go(u.src[0]), u.shape)
      case "SHRINK": out = go(u.src[0])[tuple(slice(lo, hi) for lo, hi in u.arg)]
      case "PAD":
        pads, val = u.arg
        out = np.pad(go(u.src[0]), pads, mode="constant", constant_values=val)
      case "INDEX": out = np.take(go(u.src[0]), go(u.src[1]).astype(np.int64), axis=u.arg)
      case "REDUCE_ADD": out = np.sum(go(u.src[0]), axis=u.arg)
      case "REDUCE_MAX": out = np.max(go(u.src[0]), axis=u.arg)
      case "REDUCE_MUL": out = np.prod(go(u.src[0]), axis=u.arg)
      case "NEG": out = -go(u.src[0])
      case "RECIP": out = 1.0 / go(u.src[0])
      case "TRUNC": out = np.trunc(go(u.src[0]))
      case "EXP2": out = np.exp2(go(u.src[0]))
      case "LOG2": out = np.log2(go(u.src[0]))
      case "SIN": out = np.sin(go(u.src[0]))
      case "SQRT": out = np.sqrt(go(u.src[0]))
      case "ADD": out = go(u.src[0]) + go(u.src[1])
      case "SUB": out = go(u.src[0]) - go(u.src[1])
      case "MUL": out = go(u.src[0]) * go(u.src[1])
      case "DIV": out = go(u.src[0]) / go(u.src[1])
      case "IDIV": out = go(u.src[0]) // go(u.src[1])
      case "MOD": out = go(u.src[0]) % go(u.src[1])
      case "MAX": out = np.maximum(go(u.src[0]), go(u.src[1]))
      case "MIN": out = np.minimum(go(u.src[0]), go(u.src[1]))
      case "CMPLT": out = go(u.src[0]) < go(u.src[1])
      case "CMPEQ": out = go(u.src[0]) == go(u.src[1])
      case "CMPNE": out = go(u.src[0]) != go(u.src[1])
      case "WHERE": out = np.where(go(u.src[0]).astype(np.bool_), go(u.src[1]), go(u.src[2]))
      case "CAST": out = go(u.src[0]).astype(np.bool_ if u.dtype == "bool" else (np.int64 if u.dtype == "i32" else np.float64))
      case "CONTRACT": out = go(u.src[0])
      case _: raise NotImplementedError(f"eval_np unsupported op {u.op}")
    memo[u] = out
    return out
  return go(root)
