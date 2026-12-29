"""Phase 3b: Proof-producing Lean 4 functional equivalence verifier (`check_equiv_lean`).

ZERO trust in Python lifting or tinygrad simplification:
  - Side A: dumps the RAW, un-rewritten tinygrad Tensor DAG straight to Lean `RawTensor`.
  - Side B: dumps the RAW Stage-4 (`streams`) `KernelProgram` straight to Lean `ForwardWrites` / `MultiWrites`.
  - Python only emits untrusted proof hints (write-bijection witness from `ShardHint`/closed-form/table,
    `Gather` sender inverse witness, `LoopHint("online_softmax")` matcher, tiling lemma steps);
    Lean 4 independently verifies EVERY step with zero `sorryAx`.
"""
from __future__ import annotations
import inspect, math, os, shutil, struct, subprocess, tempfile
from collections import defaultdict
from fractions import Fraction
from math import prod
from pathlib import Path
from typing import Any

from tinygrad import Ops, Tensor, UOp
from tinygrad.dtype import dtypes as tg_dtypes
from tinybh.compiler import sfpu as lr
from tinybh.compiler.ir import (
  Barrier, Gather, KernelProgram, LoopHint, MemRef, Multicast, Op, ProgramIndex, RemoteRead, Send, ShardHint, Val,
)
from tinybh.compiler.lower import MatrixPlan, PackPlan, SfpuPlan, UnpackPlan, WidenPlan, ZeroAccPlan
from tinybh.runtime.buffer import Buffer
from tinybh.runtime.grid import P150
from tinybh.verify.tg import param as tg_param

_LEAN_DIR = Path(__file__).resolve().parents[2] / "lean"
_LAKE_OLEAN_DIR = _LEAN_DIR / ".lake" / "build" / "lib" / "lean"
_EQUIV_OLEAN_DIR = _LEAN_DIR / ".equiv_olean"
_LOG2E = math.log2(math.e)
_LN2 = math.log(2.0)
_ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})


def _lean_bin() -> str:
  """Locate the `lean` executable (`LEAN_BIN` -> `PATH` -> `~/.elan/bin/lean`)."""
  if env := os.environ.get("LEAN_BIN"): return env
  if found := shutil.which("lean"): return found
  elan = Path.home() / ".elan" / "bin" / "lean"
  if elan.is_file(): return str(elan)
  return "lean"


def _olean_search_dir() -> Path:
  """Locate precompiled `Blackhole.Equiv.olean` (prefers standard `lake build` output)."""
  if (_LAKE_OLEAN_DIR / "Blackhole" / "Equiv.olean").is_file():
    return _LAKE_OLEAN_DIR
  if (_EQUIV_OLEAN_DIR / "Blackhole" / "Equiv.olean").is_file():
    return _EQUIV_OLEAN_DIR
  raise FileNotFoundError(
    f"Precompiled Blackhole.Equiv.olean not found in {_LAKE_OLEAN_DIR} or {_EQUIV_OLEAN_DIR}; "
    f"run `lake build` in {_LEAN_DIR}"
  )


def lean_available() -> bool:
  """Return True iff `lean` binary and precompiled `Blackhole.Equiv.olean` are both available."""
  b = _lean_bin()
  if not (Path(b).is_file() or shutil.which(b)): return False
  try:
    _olean_search_dir()
    return True
  except FileNotFoundError:
    return False


# **** 1. Rational & Constant Formatting for Lean `BHField` ****

def _lean_float(v: float) -> str:
  if math.isinf(v) and v < 0: return "negInf"
  if v == 0.0: return "zero"
  if v == 1.0: return "one"
  if v == -1.0: return "(neg one)"
  if abs(v - _LOG2E) <= 1e-6: return "log2e"
  if abs(v + _LOG2E) <= 1e-6: return "(neg log2e)"
  if abs(v - _LN2) <= 1e-6: return "ln2"
  if abs(v + _LN2) <= 1e-6: return "(neg ln2)"
  v32 = struct.unpack("<f", struct.pack("<f", float(v)))[0]
  fr = Fraction(v32).limit_denominator(10**9)
  num = f"({fr.numerator})" if fr.numerator < 0 else str(fr.numerator)
  return f"(ofRat {num} {fr.denominator})"

def _lean_nat_list(xs) -> str:
  return "[" + ", ".join(str(int(x)) for x in xs) + "]"

def _lean_layout(m: MemRef) -> str:
  valid = "none" if m.valid is None else f"(some ({int(m.valid[0])}, {int(m.valid[1])}))"
  return f"({{ faceGrid := {_lean_nat_list(m.face_grid)}, rows := {int(m.rows)}, valid := {valid} }} : TileLayout)"


# **** 2. Side A: Raw Tinygrad `UOp` -> Lean `RawTensor R` (ZERO tinygrad rewrites!) ****

_TG_UNARY = {
  Ops.NEG: "neg", Ops.EXP2: "exp2", Ops.LOG2: "log2", Ops.SQRT: "sqrt", Ops.RECIP: "recip",
}
_TG_BINARY = {
  Ops.ADD: "add", Ops.SUB: "sub", Ops.MUL: "mul", Ops.FDIV: "div", Ops.MAX: "max",
}

def _strip_bcast_view(u: UOp) -> UOp:
  while u.op in (Ops.EXPAND, Ops.RESHAPE) and u.src[0].op is Ops.CONST:
    u = u.src[0]
  return u

def _same_uop(a: UOp, b: UOp) -> bool:
  if a is b: return True
  a0, b0 = _strip_bcast_view(a), _strip_bcast_view(b)
  if a0 is b0: return True
  if a0.op is Ops.CONST and b0.op is Ops.CONST:
    return float(a0.arg) == float(b0.arg)
  if a.op is Ops.EXPAND and _same_uop(a.src[0], b): return True
  if b.op is Ops.EXPAND and _same_uop(a, b.src[0]): return True
  return False

def _emit_uop_cond(u: UOp) -> str:
  op = u.op
  if op in (Ops.DETACH, Ops.CONTIGUOUS_BACKWARD, Ops.EXPAND, Ops.RESHAPE, Ops.CAST):
    return _emit_uop_cond(u.src[0])
  if op is Ops.CMPLT: return f"({_emit_uop_nat(u.src[0])} < {_emit_uop_nat(u.src[1])})"
  if op is Ops.CMPEQ: return f"({_emit_uop_nat(u.src[0])} = {_emit_uop_nat(u.src[1])})"
  if op is Ops.CMPNE: return f"({_emit_uop_nat(u.src[0])} ≠ {_emit_uop_nat(u.src[1])})"
  if op is Ops.AND: return f"({_emit_uop_cond(u.src[0])} ∧ {_emit_uop_cond(u.src[1])})"
  if op is Ops.OR: return f"({_emit_uop_cond(u.src[0])} ∨ {_emit_uop_cond(u.src[1])})"
  if op is Ops.XOR and _strip_bcast_view(u.src[1]).op is Ops.CONST and bool(_strip_bcast_view(u.src[1]).arg):
    return f"(¬ {_emit_uop_cond(u.src[0])})"
  raise NotImplementedError(f"unsupported symbolic UOp condition {u!r}")


def _emit_uop_nat(u: UOp | int) -> str:
  """Emit a Lean `Nat` expression from a constant int or symbolic tinygrad `UOp.variable` index."""
  if isinstance(u, int): return str(u)
  op = u.op
  if op in (Ops.DETACH, Ops.CONTIGUOUS_BACKWARD, Ops.EXPAND, Ops.RESHAPE, Ops.CAST):
    return _emit_uop_nat(u.src[0])
  if op is Ops.CONST: return str(int(u.arg))
  if op is Ops.PARAM and u.arg.slot < 0: return str(u.arg.name)
  if op is Ops.ADD:
    if u.src[1].op is Ops.CONST and int(u.src[1].arg) < 0:
      return f"({_emit_uop_nat(u.src[0])} - {-int(u.src[1].arg)})"
    if u.src[0].op is Ops.CONST and int(u.src[0].arg) < 0:
      return f"({_emit_uop_nat(u.src[1])} - {-int(u.src[0].arg)})"
    return f"({_emit_uop_nat(u.src[0])} + {_emit_uop_nat(u.src[1])})"
  if op is Ops.SUB: return f"({_emit_uop_nat(u.src[0])} - {_emit_uop_nat(u.src[1])})"
  if op is Ops.MUL: return f"({_emit_uop_nat(u.src[0])} * {_emit_uop_nat(u.src[1])})"
  if op in (Ops.DIV, Ops.TRUNCDIV): return f"({_emit_uop_nat(u.src[0])} / {_emit_uop_nat(u.src[1])})"
  if op in (Ops.MOD, Ops.TRUNCMOD): return f"({_emit_uop_nat(u.src[0])} % {_emit_uop_nat(u.src[1])})"
  if op is Ops.WHERE:
    return f"(if {_emit_uop_cond(u.src[0])} then {_emit_uop_nat(u.src[1])} else {_emit_uop_nat(u.src[2])})"
  if op is Ops.AND:
    a, b = u.src
    if b.op is Ops.CONST and int(b.arg) >= 1 and (int(b.arg) & (int(b.arg) + 1)) == 0:
      return f"({_emit_uop_nat(a)} % {int(b.arg) + 1})"
    if a.op is Ops.CONST and int(a.arg) >= 1 and (int(a.arg) & (int(a.arg) + 1)) == 0:
      return f"({_emit_uop_nat(b)} % {int(a.arg) + 1})"
  raise NotImplementedError(f"unsupported symbolic UOp index {u!r}")


def _try_emit_uop_scalar_int(u: UOp) -> str | None:
  """Emit a Lean `Int` expression from a pure scalar symbolic `UOp` (over `UOp.variable` and constants)."""
  op = u.op
  if op in (Ops.DETACH, Ops.CONTIGUOUS_BACKWARD, Ops.EXPAND, Ops.RESHAPE, Ops.CAST):
    return _try_emit_uop_scalar_int(u.src[0])
  if op is Ops.CONST: return f"({int(u.arg)} : Int)"
  if op is Ops.PARAM and u.arg.slot < 0: return f"(Int.ofNat {u.arg.name})"
  if op in (Ops.ADD, Ops.SUB, Ops.MUL):
    a, b = _try_emit_uop_scalar_int(u.src[0]), _try_emit_uop_scalar_int(u.src[1])
    if a is None or b is None: return None
    sym = {Ops.ADD: "+", Ops.SUB: "-", Ops.MUL: "*"}[op]
    return f"({a} {sym} {b})"
  if op in (Ops.DIV, Ops.TRUNCDIV, Ops.MOD, Ops.TRUNCMOD, Ops.AND):
    try: return f"(Int.ofNat {_emit_uop_nat(u)})"
    except NotImplementedError: return None
  return None


def _try_linear_coord_fn(u: UOp) -> str | None:
  """Recognize pure constant integer coordinate tensors (e.g. `Tensor.arange(N)` reshaped/expanded
  for causal or sliding-window masks) or symbolic `UOp.variable` scalar expressions as Lean `List Nat → Int`."""
  if not tg_dtypes.is_int(u.dtype): return None
  # Symbolic scalar variable expression (e.g. `pos`, `pos % 4`, `pos // 16`, `tok`, broadcast into a mask)
  params = [n for n in u.toposort() if n.op is Ops.PARAM]
  if any(n.arg.slot >= 0 for n in params): return None
  if params:
    se = _try_emit_uop_scalar_int(u)
    return None if se is None else f"(fun _ => {se})"
  if not u.shape:
    se = _try_emit_uop_scalar_int(u)
    return None if se is None else f"(fun _ => {se})"
  # Tiny concrete evaluator for constant-int movement/reduce UOps (no device needed)
  import numpy as np
  memo: dict[UOp, np.ndarray] = {}
  def ev(n: UOp) -> np.ndarray | None:
    if n in memo: return memo[n]
    op = n.op
    if op in (Ops.DETACH, Ops.CONTIGUOUS_BACKWARD): res = ev(n.src[0])
    elif op is Ops.CAST:
      x = ev(n.src[0]); res = None if x is None else x.astype(np.int64)
    elif op is Ops.CONST: res = np.full(n.shape, int(n.arg), dtype=np.int64)
    elif op is Ops.RESHAPE:
      x = ev(n.src[0]); res = None if x is None else x.reshape(n.shape)
    elif op is Ops.EXPAND:
      x = ev(n.src[0]); res = None if x is None else np.broadcast_to(x, n.shape)
    elif op is Ops.PERMUTE:
      x = ev(n.src[0]); res = None if x is None else np.transpose(x, n.marg)
    elif op is Ops.PAD:
      x = ev(n.src[0])
      if x is None: res = None
      else:
        pw = [(int(p[0]), int(od) - int(p[0]) - int(sd)) for p, sd, od in zip(n.marg, n.src[0].shape, n.shape)]
        res = np.pad(x, pw, mode="constant", constant_values=0)
    elif op is Ops.SHRINK:
      x = ev(n.src[0]); res = None if x is None else x[tuple(slice(s, e) for s, e in n.marg)]
    elif op is Ops.ADD:
      a, b = ev(n.src[0]), ev(n.src[1]); res = None if (a is None or b is None) else (a + b)
    elif op is Ops.SUB:
      a, b = ev(n.src[0]), ev(n.src[1]); res = None if (a is None or b is None) else (a - b)
    elif op is Ops.MUL:
      a, b = ev(n.src[0]), ev(n.src[1]); res = None if (a is None or b is None) else (a * b)
    elif op is Ops.NEG:
      x = ev(n.src[0]); res = None if x is None else (-x)
    elif op is Ops.REDUCE and n.arg[0] is Ops.ADD:
      x = ev(n.src[0]); res = None if x is None else x.sum(axis=tuple(range(n.arg[1])), dtype=np.int64)
    else: return None
    if res is not None: memo[n] = res
    return res
  arr = ev(u)
  if arr is None: return None
  # Fit exact affine function `c0*w0 + c1*w1 + ... + bias` over all indices in `u.shape`
  shape = tuple(int(d) for d in u.shape)
  base = int(arr[(0,) * len(shape)])
  weights = []
  for ax, dim in enumerate(shape):
    if dim <= 1: weights.append(0)
    else:
      idx = [0] * len(shape); idx[ax] = 1
      weights.append(int(arr[tuple(idx)]) - base)
  # Verify exact match at EVERY element
  grid = np.indices(shape, dtype=np.int64)
  pred = np.full(shape, base, dtype=np.int64)
  for ax, w in enumerate(weights):
    if w: pred = pred + w * grid[ax]
  if not np.array_equal(arr, pred): return None
  terms = []
  for ax, w in enumerate(weights):
    if w == 0: continue
    c_e = f"(cs.getD {ax} 0 : Int)"
    if w == 1: terms.append(c_e)
    elif w == -1: terms.append(f"(-{c_e})")
    else: terms.append(f"({w} * {c_e})")
  if base != 0 or not terms:
    terms.append(f"({base} : Int)" if base < 0 else f"({base} : Int)")
  return f"(fun cs => {' + '.join(terms)})"


def emit_raw_tensor(u: UOp) -> tuple[list[str], str]:
  """Serialize a raw tinygrad `UOp` into Lean `let`-bindings and a root `RawTensor R` expression.
  Zero `tg.py` / `symbolic.py` / `simplify.py` rewrites are run."""
  lets: list[str] = []
  names: dict[UOp, str] = {}

  def go(n: UOp) -> str:
    if n in names: return names[n]
    op = n.op
    if op in (Ops.DETACH, Ops.CONTIGUOUS_BACKWARD):
      res = go(n.src[0])
      names[n] = res
      return res
    if op is Ops.CAST:
      if tg_dtypes.is_float(n.dtype) and tg_dtypes.is_float(n.src[0].dtype):
        res = go(n.src[0])
        names[n] = res
        return res
      raise NotImplementedError(f"unsupported non-float CAST {n.src[0].dtype} -> {n.dtype}")
    if op is Ops.PARAM:
      expr = f"RawTensor.param {int(n.arg.slot)} {_lean_nat_list(n.shape)}"
    elif op is Ops.CONST:
      val = float(n.arg)
      expr = f"RawTensor.constR {_lean_float(val)} {_lean_nat_list(n.shape)}"
    elif op is Ops.RESHAPE:
      x = go(n.src[0])
      expr = f"RawTensor.reshape {x} {_lean_nat_list(n.src[0].shape)} {_lean_nat_list(n.shape)}"
    elif op is Ops.PERMUTE:
      x = go(n.src[0])
      order = tuple(n.marg)
      inv = [0] * len(order)
      for out_ax, in_ax in enumerate(order): inv[in_ax] = out_ax
      expr = f"RawTensor.permute {x} {_lean_nat_list(inv)}"
    elif op is Ops.EXPAND:
      x = go(n.src[0])
      expr = f"RawTensor.expand {x} {_lean_nat_list(n.src[0].shape)}"
    elif op is Ops.PAD:
      x = go(n.src[0])
      lo = [p[0] for p in n.marg]
      hi = [p[1] for p in n.marg]
      expr = f"RawTensor.pad {x} {_lean_nat_list(lo)} {_lean_nat_list(hi)} {_lean_nat_list(n.src[0].shape)} zero"
    elif op is Ops.SHRINK:
      x = go(n.src[0])
      starts = "[" + ", ".join(_emit_uop_nat(s[0]) for s in n.marg) + "]"
      expr = f"RawTensor.shrink {x} {starts}"
    elif op is Ops.STACK:
      pieces = [f"(RawTensor.reshape {go(s)} {_lean_nat_list(s.shape)} {_lean_nat_list((1, *s.shape))})" for s in n.src]
      cur = pieces[0]
      for idx, pc in enumerate(pieces[1:], 1):
        cur = f"(RawTensor.cat {cur} {pc} 0 {idx})"
      expr = cur
    elif op.name == "FLIP":
      x = go(n.src[0])
      axes = "[" + ", ".join("true" if b else "false" for b in n.marg) + "]"
      expr = f"RawTensor.flip {x} {axes} {_lean_nat_list(n.src[0].shape)}"
    elif op is Ops.WHERE:
      cond, t, f = n.src
      def _emit_where(c: UOp, t_s: str, f_s: str, t_sh, f_sh) -> str:
        while c.op in (Ops.EXPAND, Ops.RESHAPE, Ops.DETACH, Ops.CAST):
          c = c.src[0]
        if c.op in (Ops.AND, Ops.MUL):
          inner = _emit_where(c.src[1], t_s, f_s, t_sh, f_sh)
          return _emit_where(c.src[0], f"({inner})", f_s, n.shape, f_sh)
        if c.op is Ops.OR:
          inner = _emit_where(c.src[1], t_s, f_s, t_sh, f_sh)
          return _emit_where(c.src[0], t_s, f"({inner})", t_sh, n.shape)
        if c.op is Ops.XOR and _strip_bcast_view(c.src[1]).op is Ops.CONST and bool(_strip_bcast_view(c.src[1]).arg):
          return _emit_where(c.src[0], f_s, t_s, f_sh, t_sh)
        if c.op is Ops.CMPNE:
          a, b = c.src
          if (fa := _try_linear_coord_fn(a)) is not None and (fb := _try_linear_coord_fn(b)) is not None:
            t_e = f"(RawTensor.expand {t_s} {_lean_nat_list(t_sh)})" if t_sh != n.shape else t_s
            f_e = f"(RawTensor.expand {f_s} {_lean_nat_list(f_sh)})" if f_sh != n.shape else f_s
            return f"RawTensor.whereEq {fa} {fb} {f_e} {t_e}"
          if tg_dtypes.is_float(a.dtype) and tg_dtypes.is_float(b.dtype):
            return (f"RawTensor.whereValEq {go(a)} {go(b)} {f_s} {t_s} "
                    f"{_lean_nat_list(a.shape)} {_lean_nat_list(b.shape)} {_lean_nat_list(f_sh)} {_lean_nat_list(t_sh)}")
        if c.op is Ops.CMPLT:
          a, b = c.src
          if (fa := _try_linear_coord_fn(a)) is not None and (fb := _try_linear_coord_fn(b)) is not None:
            t_e = f"(RawTensor.expand {t_s} {_lean_nat_list(t_sh)})" if t_sh != n.shape else t_s
            f_e = f"(RawTensor.expand {f_s} {_lean_nat_list(f_sh)})" if f_sh != n.shape else f_s
            return f"RawTensor.whereLt {fa} {fb} {t_e} {f_e}"
          if tg_dtypes.is_float(a.dtype) and tg_dtypes.is_float(b.dtype):
            return (f"RawTensor.whereValLt {go(a)} {go(b)} {t_s} {f_s} "
                    f"{_lean_nat_list(a.shape)} {_lean_nat_list(b.shape)} {_lean_nat_list(t_sh)} {_lean_nat_list(f_sh)}")
          raise NotImplementedError("unsupported WHERE(CMPLT) pattern in RawTensor")
        if c.op is Ops.CMPEQ:
          a, b = c.src
          if (fa := _try_linear_coord_fn(a)) is not None and (fb := _try_linear_coord_fn(b)) is not None:
            t_e = f"(RawTensor.expand {t_s} {_lean_nat_list(t_sh)})" if t_sh != n.shape else t_s
            f_e = f"(RawTensor.expand {f_s} {_lean_nat_list(f_sh)})" if f_sh != n.shape else f_s
            return f"RawTensor.whereEq {fa} {fb} {t_e} {f_e}"
          if tg_dtypes.is_float(a.dtype) and tg_dtypes.is_float(b.dtype):
            return (f"RawTensor.whereValEq {go(a)} {go(b)} {t_s} {f_s} "
                    f"{_lean_nat_list(a.shape)} {_lean_nat_list(b.shape)} {_lean_nat_list(t_sh)} {_lean_nat_list(f_sh)}")
          raise NotImplementedError("unsupported WHERE(CMPEQ) pattern in RawTensor")
        raise NotImplementedError(f"unsupported WHERE condition {c.op.name}")
      if cond.op is Ops.CMPLT:
        a, b = cond.src
        if _same_uop(a, f) and _same_uop(b, t):
          expr = f"RawTensor.binary .max {go(a)} {go(b)} {_lean_nat_list(a.shape)} {_lean_nat_list(b.shape)}"
        elif _same_uop(a, t) and _same_uop(b, f):
          expr = f"RawTensor.binary .min {go(a)} {go(b)} {_lean_nat_list(a.shape)} {_lean_nat_list(b.shape)}"
        elif _strip_bcast_view(b).op is Ops.CONST and float(_strip_bcast_view(b).arg) == 0.0 and t.op is Ops.NEG and _same_uop(t.src[0], a) and _same_uop(f, a):
          expr = f"RawTensor.unary .abs {go(a)}"
        else:
          expr = _emit_where(cond, go(t), go(f), t.shape, f.shape)
      else:
        expr = _emit_where(cond, go(t), go(f), t.shape, f.shape)
    elif op is Ops.POW:
      exp_u = _strip_bcast_view(n.src[1])
      if exp_u.op is Ops.CONST and float(exp_u.arg) == int(exp_u.arg) and 1 <= int(exp_u.arg) <= 8:
        k = int(exp_u.arg)
        base = go(n.src[0])
        sh = _lean_nat_list(n.src[0].shape)
        cur = base
        for _ in range(k - 1):
          cur = f"(RawTensor.binary .mul {cur} {base} {sh} {sh})"
        expr = cur
      else:
        raise NotImplementedError(f"unsupported POW exponent {exp_u!r}")
    elif op in _TG_UNARY:
      x = go(n.src[0])
      expr = f"RawTensor.unary .{_TG_UNARY[op]} {x}"
    elif op in _TG_BINARY:
      a, b = go(n.src[0]), go(n.src[1])
      expr = f"RawTensor.binary .{_TG_BINARY[op]} {a} {b} {_lean_nat_list(n.src[0].shape)} {_lean_nat_list(n.src[1].shape)}"
    elif op is Ops.REDUCE:
      rop_uop, n_axes = n.arg
      rop = "add" if rop_uop is Ops.ADD else ("max" if rop_uop is Ops.MAX else None)
      if rop is None: raise NotImplementedError(f"unsupported REDUCE op {rop_uop}")
      cur = go(n.src[0])
      src_shape = n.src[0].shape
      for ax in range(n_axes):
        cur = f"(RawTensor.reduce .{rop} {cur} 0 {int(src_shape[ax])} false)"
      expr = cur
    else:
      raise NotImplementedError(f"unsupported raw tinygrad UOp {op.name}")
    nm = f"t{len(lets)}"
    lets.append(f"  let {nm} : RawTensor R := {expr}")
    names[n] = nm
    return nm

  root = go(u)
  return lets, root


# **** 3. Side B: Raw Stage-4 `KernelProgram` -> Lean `ForwardWrites` / `MultiWrites` ****

def _emit_nat_val(v: Val, grid_rows: int, loop_vars: dict[int, str], cid_var: str = "cid") -> str:
  """Emit a pure Lean `Nat` expression for a non-negative `Val` index expression."""
  if v.op == "const":
    if v.arg < 0: raise ValueError(f"negative Nat index const {v.arg}")
    return str(int(v.arg))
  if v.op == "special":
    if v.arg == "id": return cid_var
    if v.arg == "x": return f"({cid_var} / {grid_rows})"
    if v.arg == "y": return f"({cid_var} % {grid_rows})"
  if v.op == "index":
    return loop_vars[v.arg]
  if v.op == "param":
    return f"p_{int(v.arg[0])}"
  if v.op == "sll" and v.src[1].op == "const":
    return f"({_emit_nat_val(v.src[0], grid_rows, loop_vars, cid_var)} * {1 << int(v.src[1].arg)})"
  if v.op == "sra" and v.src[1].op == "const":
    return f"({_emit_nat_val(v.src[0], grid_rows, loop_vars, cid_var)} / {1 << int(v.src[1].arg)})"
  if v.op == "add": return f"({_emit_nat_val(v.src[0], grid_rows, loop_vars, cid_var)} + {_emit_nat_val(v.src[1], grid_rows, loop_vars, cid_var)})"
  if v.op == "sub": return f"({_emit_nat_val(v.src[0], grid_rows, loop_vars, cid_var)} - {_emit_nat_val(v.src[1], grid_rows, loop_vars, cid_var)})"
  if v.op == "mul": return f"({_emit_nat_val(v.src[0], grid_rows, loop_vars, cid_var)} * {_emit_nat_val(v.src[1], grid_rows, loop_vars, cid_var)})"
  if v.op == "div": return f"({_emit_nat_val(v.src[0], grid_rows, loop_vars, cid_var)} / {_emit_nat_val(v.src[1], grid_rows, loop_vars, cid_var)})"
  if v.op == "rem": return f"({_emit_nat_val(v.src[0], grid_rows, loop_vars, cid_var)} % {_emit_nat_val(v.src[1], grid_rows, loop_vars, cid_var)})"
  if v.op == "slt": return f"(if {_emit_nat_val(v.src[0], grid_rows, loop_vars, cid_var)} < {_emit_nat_val(v.src[1], grid_rows, loop_vars, cid_var)} then 1 else 0)"
  if v.op == "eq": return f"(if {_emit_nat_val(v.src[0], grid_rows, loop_vars, cid_var)} = {_emit_nat_val(v.src[1], grid_rows, loop_vars, cid_var)} then 1 else 0)"
  if v.op == "ne": return f"(if {_emit_nat_val(v.src[0], grid_rows, loop_vars, cid_var)} ≠ {_emit_nat_val(v.src[1], grid_rows, loop_vars, cid_var)} then 1 else 0)"
  if v.op == "and":
    if v.src[1].op == "const" and int(v.src[1].arg) >= 1 and (int(v.src[1].arg) & (int(v.src[1].arg) + 1)) == 0:
      return f"({_emit_nat_val(v.src[0], grid_rows, loop_vars, cid_var)} % {int(v.src[1].arg) + 1})"
    if v.src[0].op == "const" and int(v.src[0].arg) >= 1 and (int(v.src[0].arg) & (int(v.src[0].arg) + 1)) == 0:
      return f"({_emit_nat_val(v.src[1], grid_rows, loop_vars, cid_var)} % {int(v.src[0].arg) + 1})"
    return f"(if ({_emit_cond_prop(v.src[0], grid_rows, loop_vars, cid_var)} ∧ {_emit_cond_prop(v.src[1], grid_rows, loop_vars, cid_var)}) then 1 else 0)"
  if v.op == "or":
    return f"(if ({_emit_cond_prop(v.src[0], grid_rows, loop_vars, cid_var)} ∨ {_emit_cond_prop(v.src[1], grid_rows, loop_vars, cid_var)}) then 1 else 0)"
  if v.op == "xor" and v.src[1].op == "const" and v.src[1].arg == 1:
    return f"(if {_emit_cond_prop(v.src[0], grid_rows, loop_vars, cid_var, neg=True)} then 1 else 0)"
  if v.op == "clamp":
    xv = _emit_nat_val(v.src[0], grid_rows, loop_vars, cid_var)
    lv = _emit_nat_val(v.src[1], grid_rows, loop_vars, cid_var)
    hv = _emit_nat_val(v.src[2], grid_rows, loop_vars, cid_var)
    return f"(Nat.max {lv} (Nat.min {hv} {xv}))"
  if v.op == "select":
    t_s = _emit_nat_val(v.src[1], grid_rows, loop_vars, cid_var)
    f_s = _emit_nat_val(v.src[2], grid_rows, loop_vars, cid_var)
    c_p = _emit_cond_prop(v.src[0], grid_rows, loop_vars, cid_var)
    return f"(if {c_p} then {t_s} else {f_s})"
  raise NotImplementedError(f"unsupported Val op {v.op!r} in Lean Nat emitter")


def _emit_int_val(v: Val, grid_rows: int, loop_vars: dict[int, str], cid_var: str = "cid") -> str:
  """Emit a signed Lean `Int` expression for `bh.splat(...)` (preserves negative results like `pos - block * 16`)."""
  if v.op == "const": return f"({int(v.arg)} : Int)"
  if v.op == "add": return f"({_emit_int_val(v.src[0], grid_rows, loop_vars, cid_var)} + {_emit_int_val(v.src[1], grid_rows, loop_vars, cid_var)})"
  if v.op == "sub": return f"({_emit_int_val(v.src[0], grid_rows, loop_vars, cid_var)} - {_emit_int_val(v.src[1], grid_rows, loop_vars, cid_var)})"
  if v.op == "mul": return f"({_emit_int_val(v.src[0], grid_rows, loop_vars, cid_var)} * {_emit_int_val(v.src[1], grid_rows, loop_vars, cid_var)})"
  return f"(Int.ofNat {_emit_nat_val(v, grid_rows, loop_vars, cid_var)})"


def _val_uses_param(v: Val) -> bool:
  if v.op == "param": return True
  return any(_val_uses_param(s) for s in v.src)


def _val_uses_core_or_loop(v: Val) -> bool:
  if v.op in ("special", "index"): return True
  return any(_val_uses_core_or_loop(s) for s in v.src)


def _subst_val_zero_core_loop(v: Val) -> Val:
  """Substitute all core (`special`) and loop (`index`) variables with 0 and constant-fold trivial zero arithmetic."""
  if v.op in ("special", "index"): return Val("const", (), 0, 0, 0)
  if not v.src: return v
  srcs = tuple(_subst_val_zero_core_loop(s) for s in v.src)
  if all(s.op == "const" for s in srcs):
    return Val("const", (), int(Val(v.op, srcs, v.arg, v.vmin, v.vmax).evaluate({})), 0, 0)
  if v.op == "add":
    if srcs[0].op == "const" and srcs[0].arg == 0: return srcs[1]
    if srcs[1].op == "const" and srcs[1].arg == 0: return srcs[0]
  if v.op == "mul":
    if (srcs[0].op == "const" and srcs[0].arg == 0) or (srcs[1].op == "const" and srcs[1].arg == 0):
      return Val("const", (), 0, 0, 0)
  if v.op in ("div", "rem") and srcs[0].op == "const" and srcs[0].arg == 0:
    return Val("const", (), 0, 0, 0)
  return Val(v.op, srcs, v.arg, v.vmin, v.vmax)


def _emit_cond_prop(v: Val, grid_rows: int, loop_vars: dict[int, str], cid_var: str = "cid", *, neg: bool = False) -> str:
  """Emit a clean decidable Lean `Prop` for `v != 0` (or `v == 0` when `neg=True`)."""
  if v.op == "slt":
    a = _emit_nat_val(v.src[0], grid_rows, loop_vars, cid_var)
    b = _emit_nat_val(v.src[1], grid_rows, loop_vars, cid_var)
    return f"({b} ≤ {a})" if neg else f"({a} < {b})"
  if v.op == "eq":
    a = _emit_nat_val(v.src[0], grid_rows, loop_vars, cid_var)
    b = _emit_nat_val(v.src[1], grid_rows, loop_vars, cid_var)
    return f"({a} ≠ {b})" if neg else f"({a} = {b})"
  if v.op == "ne":
    a = _emit_nat_val(v.src[0], grid_rows, loop_vars, cid_var)
    b = _emit_nat_val(v.src[1], grid_rows, loop_vars, cid_var)
    return f"({a} = {b})" if neg else f"({a} ≠ {b})"
  if v.op == "xor" and v.src[1].op == "const" and v.src[1].arg == 1:
    return _emit_cond_prop(v.src[0], grid_rows, loop_vars, cid_var, neg=not neg)
  if v.op == "and":
    a = _emit_cond_prop(v.src[0], grid_rows, loop_vars, cid_var, neg=neg)
    b = _emit_cond_prop(v.src[1], grid_rows, loop_vars, cid_var, neg=neg)
    return f"({a} ∨ {b})" if neg else f"({a} ∧ {b})"
  if v.op == "or":
    a = _emit_cond_prop(v.src[0], grid_rows, loop_vars, cid_var, neg=neg)
    b = _emit_cond_prop(v.src[1], grid_rows, loop_vars, cid_var, neg=neg)
    return f"({a} ∧ {b})" if neg else f"({a} ∨ {b})"
  e = _emit_nat_val(v, grid_rows, loop_vars, cid_var)
  return f"({e} = 0)" if neg else f"({e} ≠ 0)"


def _eval_val_py(v: Val, cid: int, grid_rows: int, loop_vals: dict[int, int], param_vals: dict[tuple[int, str], int] | None = None) -> int:
  """Evaluate a core/loop-index `Val` in Python for untrusted witness construction."""
  env = {("special", "id"): cid, ("special", "x"): cid // grid_rows, ("special", "y"): cid % grid_rows}
  for op_id, lv in loop_vals.items(): env[("index", op_id)] = lv
  if param_vals:
    for pk, pv in param_vals.items(): env[("param", pk)] = pv
  return int(v.evaluate(env))


_LANE_UNARY = {
  "neg": "neg", "exp2": "exp2", "log2": "log2", "exp": "exp",
  "sqrt": "sqrt", "rsqrt": "rsqrt", "recip": "recip",
  "silu": "silu", "gelu": "gelu", "sigmoid": "sigmoid", "tanh": "tanh", "abs": "abs",
}
_LANE_BINARY = {
  "add": "add", "sub": "sub", "mul": "mul", "max": "max", "min": "min",
}

def _emit_lane_int_expr(expr: lr.LaneExpr, r_var: str, c_var: str, scalar_args: list[str | None] | None = None) -> str | None:
  match expr:
    case lr.LConst(v, dt) if tg_dtypes.is_int(dt): return f"({int(v)} : Int)"
    case lr.LParam(slot) if scalar_args and slot < len(scalar_args) and scalar_args[slot] is not None:
      return scalar_args[slot]
    case lr.LSf("lane_row", _): return f"(Int.ofNat {r_var})"
    case lr.LSf("lane_col", _): return f"(Int.ofNat {c_var})"
    case lr.LBinary(op, a, b) if op in ("add", "sub", "mul"):
      ea = _emit_lane_int_expr(a, r_var, c_var, scalar_args)
      eb = _emit_lane_int_expr(b, r_var, c_var, scalar_args)
      if ea is None or eb is None: return None
      sym = {"add": "+", "sub": "-", "mul": "*"}[op]
      return f"({ea} {sym} {eb})"
    case _: return None

def _emit_lane_cond(cond: lr.LaneExpr, arg_exprs: list[str], r_var: str, c_var: str,
                    scalar_args: list[str | None] | None = None,
                    cond_args: list[str | None] | None = None) -> str:
  match cond:
    case lr.LParam(slot) if cond_args and slot < len(cond_args) and cond_args[slot] is not None:
      return cond_args[slot]
    case lr.LUnary("not", x): return f"(!{_emit_lane_cond(x, arg_exprs, r_var, c_var, scalar_args, cond_args)})"
    case lr.LBinary("and", a, b): return f"({_emit_lane_cond(a, arg_exprs, r_var, c_var, scalar_args, cond_args)} && {_emit_lane_cond(b, arg_exprs, r_var, c_var, scalar_args, cond_args)})"
    case lr.LBinary("or", a, b): return f"({_emit_lane_cond(a, arg_exprs, r_var, c_var, scalar_args, cond_args)} || {_emit_lane_cond(b, arg_exprs, r_var, c_var, scalar_args, cond_args)})"
    case lr.LBinary("ne", lr.LParam(slot), lr.LConst(0, _)) | lr.LBinary("ne", lr.LConst(0, _), lr.LParam(slot)) if cond_args and slot < len(cond_args) and cond_args[slot] is not None:
      return cond_args[slot]
    case lr.LBinary("eq", lr.LParam(slot), lr.LConst(0, _)) | lr.LBinary("eq", lr.LConst(0, _), lr.LParam(slot)) if cond_args and slot < len(cond_args) and cond_args[slot] is not None:
      return f"(!{cond_args[slot]})"
    case lr.LBinary(op, a, b) if op in ("lt", "eq", "ne"):
      ia = _emit_lane_int_expr(a, r_var, c_var, scalar_args)
      ib = _emit_lane_int_expr(b, r_var, c_var, scalar_args)
      if ia is not None and ib is not None:
        sym = {"lt": "<", "eq": "=", "ne": "≠"}[op]
        return f"(decide ({ia} {sym} {ib}))"
      fa = _emit_lane_expr(a, arg_exprs, r_var, c_var, scalar_args, cond_args)
      fb = _emit_lane_expr(b, arg_exprs, r_var, c_var, scalar_args, cond_args)
      if op == "lt": return f"(BHField.lt {fa} {fb})"
      if op == "eq": return f"(BHField.eq {fa} {fb})"
      return f"(!(BHField.eq {fa} {fb}))"
    case _:
      raise NotImplementedError(f"unsupported LaneExpr condition {cond!r}")

def _emit_lane_expr(expr: lr.LaneExpr, arg_exprs: list[str], r_var: str, c_var: str,
                    scalar_args: list[str | None] | None = None,
                    cond_args: list[str | None] | None = None) -> str:
  match expr:
    case lr.LConst(v, _): return _lean_float(float(v))
    case lr.LParam(slot): return arg_exprs[slot]
    case lr.LUnary(op, x):
      base = op[:-5] if op.endswith("_fast") else op
      if base in ("round_bf16", "stoch_round"): return _emit_lane_expr(x, arg_exprs, r_var, c_var, scalar_args, cond_args)
      if base == "log": return f"(mul (log2 {_emit_lane_expr(x, arg_exprs, r_var, c_var, scalar_args, cond_args)}) ln2)"
      if base in _LANE_UNARY: return f"({_LANE_UNARY[base]} {_emit_lane_expr(x, arg_exprs, r_var, c_var, scalar_args, cond_args)})"
      raise NotImplementedError(f"unsupported LaneExpr unary {op!r}")
    case lr.LBinary(op, a, b) if op in _LANE_BINARY:
      return f"({_LANE_BINARY[op]} {_emit_lane_expr(a, arg_exprs, r_var, c_var, scalar_args, cond_args)} {_emit_lane_expr(b, arg_exprs, r_var, c_var, scalar_args, cond_args)})"
    case lr.LWhere(cond, t, f):
      c_s = _emit_lane_cond(cond, arg_exprs, r_var, c_var, scalar_args, cond_args)
      return f"(if {c_s} then {_emit_lane_expr(t, arg_exprs, r_var, c_var, scalar_args, cond_args)} else {_emit_lane_expr(f, arg_exprs, r_var, c_var, scalar_args, cond_args)})"
    case lr.LCast(x, dt, False) if tg_dtypes.is_float(dt):
      return _emit_lane_expr(x, arg_exprs, r_var, c_var, scalar_args, cond_args)
    case lr.LSf("abs", args):
      return f"(abs {_emit_lane_expr(args[0], arg_exprs, r_var, c_var, scalar_args, cond_args)})"
    case lr.LSf("lane_row", _): return f"(ofRat (Int.ofNat {r_var}) 1)"
    case lr.LSf("lane_col", _): return f"(ofRat (Int.ofNat {c_var}) 1)"
    case _:
      raise NotImplementedError(f"unsupported LaneExpr node {expr!r}")

def _split_regions(ops: tuple[Op, ...]):
  idx = ProgramIndex(ops)
  branches = {o.arg.opener: i for i, o in enumerate(ops) if o.kind == "ELSE"}
  def parse(i, stop):
    items = []
    while i < stop:
      o = ops[i]
      if o.kind in ("RANGE", "IF"):
        end = idx.ends[o.id]
        if o.kind == "RANGE": items.append(("RANGE", o, parse(i + 1, end), ops[end]))
        else:
          mid = branches.get(o.id, end)
          items.append(("IF", o, parse(i + 1, mid), parse(mid + 1, end), ops[mid], ops[end]))
        i = end + 1
      else:
        items.append(("OP", o))
        i += 1
    return items
  return parse(0, len(ops))

def _tuple_proj(base: str, idx: int, total: int) -> str:
  if total == 1: return base
  cur = base
  for _ in range(idx): cur = f"({cur}).2"
  return cur if idx == total - 1 else f"({cur}).1"

def _emit_nat_lookup(var: str, vals: list[int], default: int = 0) -> str:
  if not vals: return str(default)
  if len(set(vals)) == 1: return str(vals[0])
  if vals == list(range(len(vals))): return var
  if len(vals) >= 2:
    step = vals[1] - vals[0]
    if step >= 0 and all(vals[i] == vals[0] + step * i for i in range(len(vals))):
      if step == 1: return f"({var} + {vals[0]})"
      return f"({var} * {step} + {vals[0]})" if vals[0] else f"({var} * {step})"
  res = str(default)
  for i in range(len(vals) - 1, -1, -1):
    res = f"(if {var} = {i} then {vals[i]} else {res})"
  return res


def _param_sig(params: tuple[tuple[str, int, int], ...]) -> dict[str, str]:
  """Format Lean parameter binders, range hypotheses, and argument lists for `KernelProgram.params`."""
  if not params:
    return {"binders": "", "hyps": "", "args": "", "hyp_args": "", "arrows": ""}
  binders = " " + " ".join(f"(p_{i} : Nat)" for i in range(len(params)))
  hyp_parts = []
  hyp_arg_parts = []
  arrow_parts = []
  for i, (_, lo, hi) in enumerate(params):
    hyp_parts.append(f"(hp_{i} : p_{i} < {int(hi) + 1})")
    hyp_arg_parts.append(f"hp_{i}")
    arrow_parts.append(f"(p_{i} < {int(hi) + 1}) →")
    if lo > 0:
      hyp_parts.append(f"(hp_{i}_lo : {int(lo)} ≤ p_{i})")
      hyp_arg_parts.append(f"hp_{i}_lo")
      arrow_parts.append(f"({int(lo)} ≤ p_{i}) →")
  args = " " + " ".join(f"p_{i}" for i in range(len(params)))
  return {
    "binders": binders,
    "hyps": " " + " ".join(hyp_parts),
    "args": args,
    "hyp_args": " " + " ".join(hyp_arg_parts),
    "arrows": " ".join(arrow_parts),
  }


def _solve_output_writes(p: KernelProgram, out_idx: int, out_ref: MemRef, stmts: list[dict[str, Any]], *, prefix: str,
                         hints_by_opener: dict[int, Any], two_card: bool = False) -> dict[str, Any]:
  """Build either the fast `ForwardWrites`, general `MultiWrites`, or in-place `PartialWrites`
  (supporting nested loops, multiple writes, `IF` guards, runtime `g.param`, row-subface updates,
  L1 outputs, and 2-card `exchange`) + Lean bijection proof."""
  grid_rows = p.grid.rows
  cores = int(p.cores)
  psig = _param_sig(p.params)
  env_param = ("(env : TwoCardEnv R) (card : Bool)" if two_card else "(env : Nat → List Nat → R)") + psig["binders"]
  updates_map = dict(p.updates)
  in_slot = updates_map.get(out_idx)

  # Handle 1-row subface writes into a 16-row tiled buffer (e.g. `kv_cache_append` writing 1 row of a 16x16 face!)
  row_subface = (out_ref.rows == 16 and all(int(st["dst"].rows) == 1 for st in stmts))
  if row_subface:
    fg = list(out_ref.face_grid)
    fg[-2] = int(fg[-2]) * 16
    valid_s = "none" if out_ref.valid is None else f"(some ({int(out_ref.valid[0])}, {int(out_ref.valid[1])}))"
    out_layout_str = f"({{ faceGrid := {_lean_nat_list(fg)}, rows := 1, valid := {valid_s} }} : TileLayout)"
    total_faces = int(out_ref.faces) * 16
  else:
    out_layout_str = _lean_layout(out_ref)
    total_faces = int(out_ref.faces)

  geom_uses_param = any(
    _val_uses_param(st["dst"].offset) or any(_val_uses_param(gv) for gv, _ in st["guards"])
    for st in stmts
  )

  # Fast path: single unguarded DRAM full-coverage write with <= 1 loop and no param-dependent geometry
  if (len(stmts) == 1 and not stmts[0]["guards"] and len(stmts[0]["loops"]) <= 1
      and not two_card and out_ref.space == "DRAM" and not geom_uses_param and not row_subface):
    st = stmts[0]
    loops = st["loops"]
    dst_ref: MemRef = st["dst"]
    local_faces = int(st["local_faces"])
    writes_name = f"{prefix}Writes"
    if not loops and cores * local_faces == total_faces:
      trips_expr = "fun _ => 1"
      off_expr = _emit_nat_val(dst_ref.offset, grid_rows, {}, "cid")
      val_body = f"fun cid _ lf r c => ({st['val_expr']}) lf r c"
      if cores == 1 and dst_ref.offset.op == "const" and dst_ref.offset.arg == 0 and local_faces == total_faces:
        wit_code = "{ invCid := fun _ => 0, invI := fun _ => 0, invLf := fun f => f }"
      elif dst_ref.offset.op == "special" and dst_ref.offset.arg == "id" and local_faces == 1 and cores == total_faces:
        wit_code = "{ invCid := fun f => f, invI := fun _ => 0, invLf := fun _ => 0 }"
      else:
        wit_code = f"{{ invCid := fun f => f / {local_faces}, invI := fun _ => 0, invLf := fun f => f % {local_faces} }}"
      wit_proof = f"""  constructor
  · intro f hf; refine ⟨?_, ?_, ?_, ?_⟩ <;> (simp [{writes_name}, {prefix}Witness, TileLayout.totalFaces] at hf ⊢; try omega)
  · intro cid i lf hc hi hlf; refine ⟨?_, ?_, ?_, ?_⟩ <;> (simp [{writes_name}, {prefix}Witness, TileLayout.totalFaces] at hc hi hlf ⊢; try omega)"""
      return {
        "kind": "forward", "prefix": prefix, "out_layout": out_layout_str, "out_shape": out_ref.shape,
        "cores": cores, "local_faces": local_faces, "trips_expr": trips_expr, "off_expr": f"fun cid _ => {off_expr}",
        "val_body": val_body, "wit_code": wit_code, "wit_proof": wit_proof, "outer_loop_var": None,
        "env_param": env_param, "two_card": two_card, "needs_case_split": False, "total_faces": total_faces,
        "wit_has_params": False, "psig": psig, "in_slot": in_slot,
      }
    if loops:
      rop, lv_name = loops[0]
      hint = hints_by_opener.get(rop.id)
      if isinstance(hint, ShardHint) and prod(hint.dims) == total_faces and local_faces == 1:
        bound_expr = _emit_nat_val(rop.arg.bound, grid_rows, {}, "cid")
        off_expr = _emit_nat_val(dst_ref.offset, grid_rows, {rop.arg.opener: lv_name}, "cid")
        val_body = f"fun cid {lv_name} lf r c => ({st['val_expr']}) lf r c"
        wit_code = f"{{ invCid := shardInvCid {total_faces} {cores}, invI := shardInvI {total_faces} {cores}, invLf := fun _ => 0 }}"
        wit_proof = f"""  apply shard_bijection_valid
  · simp [{writes_name}]
  · rfl
  · intro cid; simp [{writes_name}, shardTrips, TileLayout.totalFaces]; try omega
  · intro cid i; simp [{writes_name}, shardStart, TileLayout.totalFaces]; try omega"""
        return {
          "kind": "forward", "prefix": prefix, "out_layout": out_layout_str, "out_shape": out_ref.shape,
          "cores": cores, "local_faces": local_faces, "trips_expr": f"fun cid => {bound_expr}",
          "off_expr": f"fun cid {lv_name} => {off_expr}", "val_body": val_body, "wit_code": wit_code,
          "wit_proof": wit_proof, "outer_loop_var": lv_name,
          "env_param": env_param, "two_card": two_card, "needs_case_split": False, "total_faces": total_faces,
          "wit_has_params": False, "psig": psig, "in_slot": in_slot,
        }

  # General path: flat `MultiWrites` / `PartialWrites`
  stmt_trips: list[str] = []
  stmt_active: list[str] = []
  stmt_lfaces: list[int] = []
  stmt_woff: list[str] = []
  stmt_wval: list[str] = []
  flat_bounds_list: list[list[int]] = []
  stmt_strides_list: list[list[int]] = []
  stmt_lvar_maps: list[dict[int, str]] = []

  for s_idx, st in enumerate(stmts):
    loops = st["loops"]
    guards = st["guards"]
    dst_ref = st["dst"]
    local_faces = int(st["local_faces"])
    loop_bounds: list[int] = []
    for rop, _ in loops:
      if rop.arg.bound.op != "const":
        raise NotImplementedError("nested/guarded write loop with non-constant bound in lean_equiv")
      loop_bounds.append(int(rop.arg.bound.arg))
    flat_bounds_list.append(loop_bounds)
    total_trips = prod(loop_bounds) if loop_bounds else 1

    strides: list[int] = []
    acc = 1
    for b in reversed(loop_bounds):
      strides.append(acc)
      acc *= b
    strides.reverse()
    stmt_strides_list.append(strides)

    lvar_lets: list[str] = []
    lvar_map: dict[int, str] = {}
    for (rop, lv_name), b, stride in zip(loops, loop_bounds, strides):
      expr_lv = f"((flat_i / {stride}) % {b})" if stride > 1 else f"(flat_i % {b})"
      lvar_lets.append(f"let {lv_name} := {expr_lv}")
      lvar_map[rop.arg.opener] = lv_name
    stmt_lvar_maps.append(lvar_map)

    let_prefix = ("; ".join(lvar_lets) + "; ") if lvar_lets else ""
    off_s = _emit_nat_val(dst_ref.offset, grid_rows, lvar_map, "cid")
    if guards:
      guard_props = [_emit_cond_prop(gv, grid_rows, lvar_map, "cid", neg=gneg) for gv, gneg in guards]
      active_s = f"decide ({' ∧ '.join(guard_props)})"
    else:
      active_s = "true"

    stmt_trips.append(f"{total_trips}")
    stmt_active.append(f"{let_prefix}{active_s}")
    stmt_lfaces.append(local_faces)
    stmt_woff.append(f"{let_prefix}{off_s}")
    stmt_wval.append(f"{let_prefix}({st['val_expr']}) lf r c")

  def _dispatch_s(exprs: list[str], default: str) -> str:
    if len(exprs) == 1: return exprs[0]
    arms = " ".join(f"| {i} => {e}" for i, e in enumerate(exprs))
    return f"(match s with {arms} | _ => {default})"

  trips_fn = f"fun s _ => {_dispatch_s(stmt_trips, '0')}"
  active_fn = f"fun s cid flat_i => {_dispatch_s(stmt_active, 'false')}"
  lfaces_fn = f"fun s => {_emit_nat_lookup('s', stmt_lfaces, 0)}"
  woff_fn = f"fun s cid flat_i => {_dispatch_s(stmt_woff, '0')}"
  wval_fn = f"fun s cid flat_i lf r c => {_dispatch_s(stmt_wval, '(zero : R)')}"
  writes_name = f"{prefix}Writes"

  # Case A: Param-guarded full coverage (e.g. `embed_token`: `tok < half_vocab` vs `tok >= half_vocab`)
  if (geom_uses_param and len(stmts) == 2
      and all(not _val_uses_param(st["dst"].offset) for st in stmts)
      and all(len(st["guards"]) == 1 and not _val_uses_core_or_loop(st["guards"][0][0]) for st in stmts)):
    g0_v, g0_neg = stmts[0]["guards"][0]
    g0_prop = _emit_cond_prop(g0_v, grid_rows, {}, "0", neg=g0_neg)
    L0 = int(stmts[0]["local_faces"])
    T0 = prod(flat_bounds_list[0]) if flat_bounds_list[0] else 1
    if (L0 == int(stmts[1]["local_faces"]) and T0 == (prod(flat_bounds_list[1]) if flat_bounds_list[1] else 1)
        and cores * T0 * L0 == total_faces):
      # Verify stmt 0 (ignoring guard) covers `[0, total_faces)` with closed form
      t0: dict[int, tuple[int, int, int]] = {}
      for cid in range(cores):
        for flat_i in range(T0):
          lvals = {rop.arg.opener: (flat_i // stride) % b for (rop, _), b, stride in zip(stmts[0]["loops"], flat_bounds_list[0], stmt_strides_list[0])}
          base_f = _eval_val_py(stmts[0]["dst"].offset, cid, grid_rows, lvals)
          for lf in range(L0): t0[base_f + lf] = (cid, flat_i, lf)
      if len(t0) == total_faces and all((((f // L0) // T0, (f // L0) % T0, f % L0) == t0[f]) for f in range(total_faces)):
        wit_code = (
          f"{{ invStmt := fun _ => if {g0_prop} then 0 else 1"
          f", invCid := fun f => (f / {L0}) / {T0}"
          f", invI := fun f => (f / {L0}) % {T0}"
          f", invLf := fun f => f % {L0} }}"
        )
        wit_proof = f"""  constructor
  · intro f hf
    by_cases hg : {g0_prop}
    · simp [{writes_name}, {prefix}Witness, TileLayout.totalFaces, hg] at hf ⊢
      repeat apply And.intro
      all_goals (first | trivial | rfl | bh_nat)
    · simp [{writes_name}, {prefix}Witness, TileLayout.totalFaces, hg] at hf ⊢
      repeat apply And.intro
      all_goals (first | trivial | rfl | bh_nat)
  · intro s cid i lf hs hc hi ha hlf
    match s with
    | 0 =>
      simp [{writes_name}, {prefix}Witness, TileLayout.totalFaces] at hs hc hi ha hlf ⊢
      try simp [ha]
      repeat apply And.intro
      all_goals (first | trivial | rfl | bh_nat)
    | 1 =>
      simp [{writes_name}, {prefix}Witness, TileLayout.totalFaces] at hs hc hi ha hlf ⊢
      have hng : ¬ {g0_prop} := by omega
      try simp [hng]
      repeat apply And.intro
      all_goals (first | trivial | rfl | bh_nat)
    | _ + 2 => simp [{writes_name}] at hs; omega"""
        return {
          "kind": "multi", "prefix": prefix, "out_layout": out_layout_str, "out_shape": out_ref.shape,
          "cores": cores, "num_stmts": 2,
          "trips_fn": trips_fn, "active_fn": active_fn, "lfaces_fn": lfaces_fn, "woff_fn": woff_fn, "wval_fn": wval_fn,
          "wit_code": wit_code, "wit_proof": wit_proof, "outer_loop_var": None,
          "env_param": env_param, "two_card": two_card, "needs_case_split": False, "total_faces": total_faces,
          "wit_has_params": True, "psig": psig, "in_slot": in_slot,
        }

  # Case B: Single unguarded parametric partial in-place write (`kv_cache_append`, `moe_add`, `moe_add_tp2`, `attn_ar_residual`)
  if geom_uses_param and len(stmts) == 1 and not stmts[0]["guards"] and in_slot is not None:
    st = stmts[0]
    L = int(st["local_faces"])
    T = prod(flat_bounds_list[0]) if flat_bounds_list[0] else 1
    base0_val = _subst_val_zero_core_loop(st["dst"].offset)
    # Discover inner stride `S` by comparing `(cid=0, i=0)` vs `(cid=1 or i=1)` at sample params = lower bounds
    sample_p0 = {(i, nm): lo for i, (nm, lo, hi) in enumerate(p.params)}
    lvals0 = {rop.arg.opener: 0 for rop, _ in st["loops"]}
    f00 = _eval_val_py(st["dst"].offset, 0, grid_rows, lvals0, sample_p0)
    if T > 1:
      lvals1 = {rop.arg.opener: (1 // stride) % b for (rop, _), b, stride in zip(st["loops"], flat_bounds_list[0], stmt_strides_list[0])}
      S = (_eval_val_py(st["dst"].offset, 0, grid_rows, lvals1, sample_p0) - f00) // L
    elif cores > 1:
      S = (_eval_val_py(st["dst"].offset, 1, grid_rows, lvals0, sample_p0) - f00) // (T * L)
    else:
      S = 1
    B = cores * T * L * S
    if S >= 1 and B > 0 and total_faces % B == 0:
      # Extract clean `outer` and `inner` expressions from `base0_val`
      def _split_outer_inner(bv: Val, Bv: int, Sv: int) -> tuple[str, str]:
        if Sv == 1 and bv.op == "mul" and bv.src[1].op == "const" and int(bv.src[1].arg) == Bv:
          return _emit_nat_val(bv.src[0], grid_rows, {}, "0"), "0"
        if Sv == 1 and bv.op == "mul" and bv.src[0].op == "const" and int(bv.src[0].arg) == Bv:
          return _emit_nat_val(bv.src[1], grid_rows, {}, "0"), "0"
        if bv.op == "add":
          a, b = bv.src
          if a.op == "mul" and a.src[1].op == "const" and int(a.src[1].arg) == Bv:
            return _emit_nat_val(a.src[0], grid_rows, {}, "0"), _emit_nat_val(b, grid_rows, {}, "0")
          if b.op == "mul" and b.src[1].op == "const" and int(b.src[1].arg) == Bv:
            return _emit_nat_val(b.src[0], grid_rows, {}, "0"), _emit_nat_val(a, grid_rows, {}, "0")
        b_s = _emit_nat_val(bv, grid_rows, {}, "0")
        return f"({b_s} / {Bv})", ("0" if Sv == 1 else f"({b_s} % {Sv})")

      outer_s, inner_s = _split_outer_inner(base0_val, B, S)
      # Verify formula on sample parameter points in Python
      ok_py = True
      for sample_k in range(min(3, max((hi - lo + 1 for _, lo, hi in p.params), default=1))):
        sp = {(i, nm): min(lo + sample_k, hi) for i, (nm, lo, hi) in enumerate(p.params)}
        b0 = _eval_val_py(base0_val, 0, grid_rows, {}, sp)
        o_v, in_v = b0 // B, (0 if S == 1 else b0 % S)
        for cid in range(cores):
          for flat_i in range(T):
            lvals = {rop.arg.opener: (flat_i // stride) % b for (rop, _), b, stride in zip(st["loops"], flat_bounds_list[0], stmt_strides_list[0])}
            off_v = _eval_val_py(st["dst"].offset, cid, grid_rows, lvals, sp)
            if off_v != o_v * B + (cid * T + flat_i) * L * S + in_v:
              ok_py = False
              break
          if not ok_py: break
        if not ok_py: break
      if ok_py:
        hit_s = f"decide (f / {B} = {outer_s})" if S == 1 else f"decide (f / {B} = {outer_s} ∧ f % {S} = {inner_s})"
        rem_b = f"(f % {B})"
        div_s = rem_b if S == 1 else f"({rem_b} / {S})"
        inv_cid = "0" if cores == 1 else (div_s if T * L == 1 else f"({div_s} / {T * L})")
        inv_i = "0" if T == 1 else (f"({div_s} % {T})" if L == 1 else f"(({div_s} / {L}) % {T})")
        inv_lf = "0" if L == 1 else f"({div_s} % {L})"
        wit_code = (
          f"{{ hit := fun f => {hit_s}"
          f", invStmt := fun _ => 0"
          f", invCid := fun f => {inv_cid}"
          f", invI := fun f => {inv_i}"
          f", invLf := fun f => {inv_lf} }}"
        )
        wit_proof = f"""  constructor
  · intro f hf hhit
    simp [{writes_name}, {prefix}Witness, TileLayout.totalFaces] at hf hhit ⊢
    repeat apply And.intro
    all_goals (first | trivial | rfl | bh_nat)
  · intro s cid i lf hs hc hi ha hlf
    simp [{writes_name}, {prefix}Witness, TileLayout.totalFaces] at hs hc hi ha hlf ⊢
    repeat apply And.intro
    all_goals (first | trivial | rfl | bh_nat)"""
        return {
          "kind": "partial", "prefix": prefix, "out_layout": out_layout_str, "out_shape": out_ref.shape,
          "cores": cores, "num_stmts": 1,
          "trips_fn": trips_fn, "active_fn": active_fn, "lfaces_fn": lfaces_fn, "woff_fn": woff_fn, "wval_fn": wval_fn,
          "wit_code": wit_code, "wit_proof": wit_proof, "outer_loop_var": None,
          "env_param": env_param, "two_card": two_card, "needs_case_split": False, "total_faces": total_faces,
          "wit_has_params": True, "psig": psig, "in_slot": in_slot,
        }

  if geom_uses_param:
    raise NotImplementedError(f"unsupported param-dependent write pattern for output {out_ref}")

  # Concretely evaluate parameter-free write table in Python to build the untrusted inverse witness
  table: dict[int, tuple[int, int, int, int]] = {}  # f -> (s_idx, cid, flat_i, lf)
  for s_idx, st in enumerate(stmts):
    loops = st["loops"]
    guards = st["guards"]
    dst_ref = st["dst"]
    local_faces = int(st["local_faces"])
    loop_bounds = flat_bounds_list[s_idx]
    strides = stmt_strides_list[s_idx]
    total_trips = prod(loop_bounds) if loop_bounds else 1
    for cid in range(cores):
      for flat_i in range(total_trips):
        lvals = {rop.arg.opener: (flat_i // stride) % b for (rop, _), b, stride in zip(loops, loop_bounds, strides)}
        act = True
        for gv, gneg in guards:
          v_eval = _eval_val_py(gv, cid, grid_rows, lvals)
          if (v_eval != 0) if gneg else (v_eval == 0):
            act = False
            break
        if not act: continue
        base_f = _eval_val_py(dst_ref.offset, cid, grid_rows, lvals)
        for lf in range(local_faces):
          f = base_f + lf
          if not (0 <= f < total_faces):
            raise ValueError(f"write face {f} out of bounds [0, {total_faces}) for output {out_ref}")
          if f in table:
            raise ValueError(f"overlapping writes to output face {f} for output {out_ref}")
          table[f] = (s_idx, cid, flat_i, lf)

  # Case C: Parameter-free partial in-place update (e.g. Inkling `copy_rows`!)
  if len(table) < total_faces and in_slot is not None:
    written = sorted(table.keys())
    hit_lo, hit_hi = written[0], written[-1] + 1
    if written == list(range(hit_lo, hit_hi)):
      hit_s = f"decide ({hit_lo} ≤ f ∧ f < {hit_hi})"
    else:
      hit_s = "(" + " || ".join(f"(f == {wf})" for wf in written) + ")"
    # Try clean contiguous multi-statement closed form on `[hit_lo, hit_hi)`
    K = len(stmts)
    wit_code = None
    needs_case_split = False
    if written == list(range(hit_lo, hit_hi)) and (hit_hi - hit_lo) % K == 0:
      B = (hit_hi - hit_lo) // K
      L0 = int(stmts[0]["local_faces"])
      T0 = prod(flat_bounds_list[0]) if flat_bounds_list[0] else 1
      if (all(int(st["local_faces"]) == L0 for st in stmts)
          and all((prod(fb) if fb else 1) == T0 for fb in flat_bounds_list)
          and all(((f - hit_lo) // B, (((f - hit_lo) % B) // L0) // T0, (((f - hit_lo) % B) // L0) % T0, ((f - hit_lo) % B) % L0) == table[f] for f in written)):
        sh_f = "f" if hit_lo == 0 else f"(f - {hit_lo})"
        wit_code = (
          f"{{ hit := fun f => {hit_s}"
          f", invStmt := fun f => {sh_f} / {B}"
          f", invCid := fun f => (({sh_f} % {B}) / {L0}) / {T0}"
          f", invI := fun f => (({sh_f} % {B}) / {L0}) % {T0}"
          f", invLf := fun f => ({sh_f} % {B}) % {L0} }}"
        )
    if wit_code is None:
      needs_case_split = True
      s_vals = [table[f][0] if f in table else 0 for f in range(total_faces)]
      c_vals = [table[f][1] if f in table else 0 for f in range(total_faces)]
      i_vals = [table[f][2] if f in table else 0 for f in range(total_faces)]
      l_vals = [table[f][3] if f in table else 0 for f in range(total_faces)]
      wit_code = (
        f"{{ hit := fun f => {hit_s}"
        f", invStmt := fun f => {_emit_nat_lookup('f', s_vals)}"
        f", invCid := fun f => {_emit_nat_lookup('f', c_vals)}"
        f", invI := fun f => {_emit_nat_lookup('f', i_vals)}"
        f", invLf := fun f => {_emit_nat_lookup('f', l_vals)} }}"
      )
    wit_proof = f"""  apply validPartialBijection_of_decidable
  · dsimp only [{writes_name}, {prefix}Witness, TileLayout.totalFaces]; rfl
  · dsimp only [{writes_name}, {prefix}Witness, TileLayout.totalFaces]; rfl"""
    return {
      "kind": "partial", "prefix": prefix, "out_layout": out_layout_str, "out_shape": out_ref.shape,
      "cores": cores, "num_stmts": len(stmts),
      "trips_fn": trips_fn, "active_fn": active_fn, "lfaces_fn": lfaces_fn, "woff_fn": woff_fn, "wval_fn": wval_fn,
      "wit_code": wit_code, "wit_proof": wit_proof, "outer_loop_var": None,
      "env_param": env_param, "two_card": two_card, "needs_case_split": needs_case_split, "total_faces": total_faces,
      "wit_has_params": False, "psig": psig, "in_slot": in_slot,
    }

  if len(table) != total_faces:
    missing = [f for f in range(total_faces) if f not in table][:4]
    raise ValueError(f"incomplete output coverage for {out_ref}: missing faces {missing} ({len(table)}/{total_faces})")

  # Try closed-form witness (fast O(1) proofs without splitting `f`), else finite lookup table
  wit_code = None
  needs_case_split = False
  if len(stmts) == 1:
    L = int(stmts[0]["local_faces"])
    T = prod(flat_bounds_list[0]) if flat_bounds_list[0] else 1
    candidates = [
      (f"fun _ => 0", f"fun f => (f / {L}) / {T}", f"fun f => (f / {L}) % {T}", f"fun f => f % {L}",
       lambda f, L=L, T=T: (0, (f // L) // T, (f // L) % T, f % L)),
      (f"fun _ => 0", f"fun f => (f / {L}) % {cores}", f"fun f => (f / {L}) / {cores}", f"fun f => f % {L}",
       lambda f, L=L, C=cores: (0, (f // L) % C, (f // L) // C, f % L)),
    ]
    c0 = table[0][1]
    if total_faces > L * T:
      c_step = table[L * T][1] - c0
      if c_step > 0:
        c_expr = f"fun f => ((f / {L}) / {T}) * {c_step} + {c0}" if c0 else f"fun f => ((f / {L}) / {T}) * {c_step}"
        candidates.append((
          "fun _ => 0", c_expr, f"fun f => (f / {L}) % {T}", f"fun f => f % {L}",
          lambda f, L=L, T=T, cs=c_step, c0=c0: (0, ((f // L) // T) * cs + c0, (f // L) % T, f % L),
        ))
    for c_s, c_c, c_i, c_l, py_fn in candidates:
      if all(py_fn(f) == table[f] for f in range(total_faces)):
        wit_code = f"{{ invStmt := {c_s}, invCid := {c_c}, invI := {c_i}, invLf := {c_l} }}"
        break

  if wit_code is None and len(stmts) >= 2:
    K = len(stmts)
    if total_faces % K == 0:
      B = total_faces // K
      L0 = int(stmts[0]["local_faces"])
      T0 = prod(flat_bounds_list[0]) if flat_bounds_list[0] else 1
      if (all(int(st["local_faces"]) == L0 for st in stmts)
          and all((prod(fb) if fb else 1) == T0 for fb in flat_bounds_list)
          and all((f // B, ((f % B) // L0) // T0, ((f % B) // L0) % T0, (f % B) % L0) == table[f] for f in range(total_faces))):
        wit_code = (
          f"{{ invStmt := fun f => f / {B}"
          f", invCid := fun f => ((f % {B}) / {L0}) / {T0}"
          f", invI := fun f => ((f % {B}) / {L0}) % {T0}"
          f", invLf := fun f => (f % {B}) % {L0} }}"
        )
    if wit_code is None and len(stmts) == 2:
      s0_faces = sorted(f for f, v in table.items() if v[0] == 0)
      s1_faces = sorted(f for f, v in table.items() if v[0] == 1)
      if s0_faces == list(range(len(s0_faces))) and s1_faces == list(range(len(s0_faces), total_faces)):
        sp = len(s0_faces)
        L0, L1 = int(stmts[0]["local_faces"]), int(stmts[1]["local_faces"])
        T0 = prod(flat_bounds_list[0]) if flat_bounds_list[0] else 1
        T1 = prod(flat_bounds_list[1]) if flat_bounds_list[1] else 1
        if (all((0, (f // L0) // T0, (f // L0) % T0, f % L0) == table[f] for f in s0_faces)
            and all((1, ((f - sp) // L1) // T1, ((f - sp) // L1) % T1, (f - sp) % L1) == table[f] for f in s1_faces)):
          wit_code = (
            f"{{ invStmt := fun f => if f < {sp} then 0 else 1"
            f", invCid := fun f => if f < {sp} then (f / {L0}) / {T0} else ((f - {sp}) / {L1}) / {T1}"
            f", invI := fun f => if f < {sp} then (f / {L0}) % {T0} else ((f - {sp}) / {L1}) % {T1}"
            f", invLf := fun f => if f < {sp} then f % {L0} else (f - {sp}) % {L1} }}"
          )

  if wit_code is None:
    needs_case_split = True
    s_vals = [table[f][0] for f in range(total_faces)]
    c_vals = [table[f][1] for f in range(total_faces)]
    i_vals = [table[f][2] for f in range(total_faces)]
    l_vals = [table[f][3] for f in range(total_faces)]
    wit_code = (
      f"{{ invStmt := fun f => {_emit_nat_lookup('f', s_vals)}"
      f", invCid := fun f => {_emit_nat_lookup('f', c_vals)}"
      f", invI := fun f => {_emit_nat_lookup('f', i_vals)}"
      f", invLf := fun f => {_emit_nat_lookup('f', l_vals)} }}"
    )

  wit_proof = f"""  apply validMultiBijection_of_decidable
  · dsimp only [{writes_name}, {prefix}Witness, TileLayout.totalFaces]; rfl
  · dsimp only [{writes_name}, {prefix}Witness, TileLayout.totalFaces]; rfl"""

  return {
    "kind": "multi", "prefix": prefix, "out_layout": out_layout_str, "out_shape": out_ref.shape,
    "cores": cores, "num_stmts": len(stmts),
    "trips_fn": trips_fn, "active_fn": active_fn, "lfaces_fn": lfaces_fn, "woff_fn": woff_fn, "wval_fn": wval_fn,
    "wit_code": wit_code, "wit_proof": wit_proof, "outer_loop_var": None,
    "env_param": env_param, "two_card": two_card, "needs_case_split": needs_case_split, "total_faces": total_faces,
    "wit_has_params": False, "psig": psig, "in_slot": in_slot,
  }


def _emit_stage4_kernel(p: KernelProgram, *, prefix: str = "kernel", two_card: bool = False) -> dict[str, Any]:
  """Translate a Stage-4 (`streams`) `KernelProgram` into Lean `ForwardWrites` / `MultiWrites`
  definitions for ALL outputs (DRAM or L1, single or multi-output, nested loops, IF/ELSE, collectives,
  and 2-card `exchange`), plus untrusted proof witnesses — all checked by Lean."""
  if p.streams is None:
    p = (p.trace or p).lower("streams")

  tree = _split_regions(p.ops)
  grid_rows = p.grid.rows
  cores = int(p.cores)
  hints_by_opener = {h.opener: h for h in p.hints}
  out_ids = {o.id for o in p.outputs}
  scratch_by_id = {s.id: s for s in p.scratch}
  input_env = "env card" if two_card else "env"

  def make_val_env(card_expr: str) -> dict[int, str]:
    e_str = f"(env {card_expr})" if two_card else "env"
    return {
      inp.id: f"(readTiledInput {e_str} {slot} {_lean_layout(inp)} {_lean_nat_list(inp.shape)})"
      for slot, inp in enumerate(p.inputs)
    }

  online_sm_hints: list[dict[str, Any]] = []
  gather_defs: list[str] = []
  gather_emitted: set[int] = set()
  writes_by_out: dict[int, list[dict[str, Any]]] = defaultdict(list)

  def slice_expr(m: MemRef, env_map: dict[int, str], lvars: dict[int, str], cid_v: str) -> str:
    base = env_map[m.id]
    if m.row_pitch:
      off = _emit_nat_val(m.offset, grid_rows, lvars, cid_v)
      row_faces = int(m.faces) // int(m.tiles[0])
      return f"(sliceTile2D {base} {off} {row_faces} {int(m.row_pitch)})"
    if m.offset.op == "const" and m.offset.arg == 0 and m.pitch == 1:
      return base
    off = _emit_nat_val(m.offset, grid_rows, lvars, cid_v)
    return f"(sliceTile {base} {off} {int(m.pitch)})"

  def _emit_gather_helper(o: Op) -> str:
    g: Gather = o.arg
    fn_name = f"{prefix}GatherInv_{o.id}"
    if o.id in gather_emitted:
      return fn_name
    gather_emitted.add(o.id)
    # Build untrusted inverse witness (rx, ry, sl) -> sender_cid
    by_root: dict[int, dict[int, int]] = defaultdict(dict)
    for sc in range(cores):
      if _eval_val_py(g.pred, sc, grid_rows, {}) != 0:
        rx = _eval_val_py(g.root_xy[0], sc, grid_rows, {})
        ry = _eval_val_py(g.root_xy[1], sc, grid_rows, {})
        sl = _eval_val_py(g.at, sc, grid_rows, {})
        by_root[rx * grid_rows + ry][sl] = sc
    # Emit Lean lookup `fn_name (rcid sl : Nat) : Nat` + verified theorem!
    body = "0"
    for rcid, sl_map in reversed(sorted(by_root.items())):
      sl_vals = [sl_map.get(s, 0) for s in range(g.count)]
      sl_expr = _emit_nat_lookup("sl", sl_vals)
      body = f"(if rcid = {rcid} then {sl_expr} else {body})"
    rx_e = _emit_nat_val(g.root_xy[0], grid_rows, {}, "sc")
    ry_e = _emit_nat_val(g.root_xy[1], grid_rows, {}, "sc")
    at_e = _emit_nat_val(g.at, grid_rows, {}, "sc")
    pred_e = _emit_cond_prop(g.pred, grid_rows, {}, "sc")
    roots_list = _lean_nat_list(sorted(by_root.keys()))
    gather_defs.append(f"""def {fn_name} (rcid sl : Nat) : Nat := {body}

theorem {fn_name}_valid :
    ({roots_list}).all (fun rcid =>
      (List.range {int(g.count)}).all (fun sl =>
        let sc := {fn_name} rcid sl
        decide (sc < {cores} ∧ {pred_e} ∧ {rx_e} * {grid_rows} + {ry_e} = rcid ∧ {at_e} = sl))) = true := by
  decide
""")
    return fn_name

  def walk(nodes, env_map: dict[int, str], lvars: dict[int, str], cid_v: str, card_v: str,
           active_loops: list[tuple[Op, str]], active_guards: list[tuple[Val, bool]],
           *, record_writes: bool = True, stop_at: int | None = None, stop_ref: MemRef | None = None,
           scalar_env: dict[int, str] | None = None, cond_env: dict[int, str] | None = None):
    cur = dict(env_map)
    sc_env = dict(scalar_env or {})
    cd_env = dict(cond_env or {})
    for item in nodes:
      tag = item[0]
      if tag == "OP":
        o: Op = item[1]
        if stop_at is not None and o.id == stop_at:
          assert stop_ref is not None
          return slice_expr(stop_ref, cur, lvars, cid_v), True
        if o.kind == "SYNC" or isinstance(o.arg, Barrier):
          continue
        if o.kind == "DMA" and isinstance(o.arg, str):
          if o.arg == "write":
            src_fn = slice_expr(o.src[0], cur, lvars, cid_v)
            if record_writes:
              writes_by_out[o.dst[0].id].append({
                "op": o, "dst": o.dst[0], "local_faces": o.src[0].faces,
                "loops": list(active_loops), "guards": list(active_guards), "val_expr": src_fn,
              })
          else:
            sfn = slice_expr(o.src[0], cur, lvars, cid_v)
            dst = o.dst[0]
            if o.arg == "l1_copy" and dst.id in out_ids and record_writes:
              writes_by_out[dst.id].append({
                "op": o, "dst": dst, "local_faces": o.src[0].faces,
                "loops": list(active_loops), "guards": list(active_guards), "val_expr": sfn,
              })
            cur[dst.id] = _merge_scratch_write(cur, dst, sfn, lvars, cid_v, active_guards)
        elif o.kind == "COMM" and o.arg == "exchange":
          if not two_card:
            raise NotImplementedError("exchange requires check_2card_equiv_lean (two_card=True)")
          peer_card = f"(swapCard {card_v})"
          peer_val, found = walk(tree, make_val_env(peer_card), lvars, cid_v, peer_card,
                                 [], [], record_writes=False, stop_at=o.id, stop_ref=o.src[0])
          if not found:
            raise NotImplementedError(f"could not resolve exchange peer value for op #{o.id}")
          cur[o.dst[0].id] = peer_val
        elif isinstance(o.arg, (Multicast, Send, RemoteRead)):
          if isinstance(o.arg, RemoteRead):
            if not o.arg.peer_xy:
              raise NotImplementedError("RemoteRead missing peer_xy")
            coords = o.arg.peer_xy
          else:
            coords = o.arg.from_xy if isinstance(o.arg, Send) else o.arg.root_xy
          rx = _emit_nat_val(coords[0], grid_rows, lvars, cid_v)
          ry = _emit_nat_val(coords[1], grid_rows, lvars, cid_v)
          peer_cid = f"({rx} * {grid_rows} + {ry})"
          if o.dma:
            cur[o.dst[0].id] = slice_expr(o.src[0], cur, lvars, peer_cid)
          else:
            peer_val, found = walk(tree, make_val_env(card_v), lvars, peer_cid, card_v,
                                   [], [], record_writes=False, stop_at=o.id, stop_ref=o.src[0])
            if not found:
              raise NotImplementedError(f"could not resolve peer value for op #{o.id}")
            cur[o.dst[0].id] = peer_val
        elif isinstance(o.arg, Gather):
          fn_name = _emit_gather_helper(o)
          sc_var = f"sc_{o.id}"
          peer_val, found = walk(tree, make_val_env(card_v), lvars, sc_var, card_v,
                                 [], [], record_writes=False, stop_at=o.id, stop_ref=o.src[0])
          if not found:
            raise NotImplementedError(f"could not resolve gather sender value for op #{o.id}")
          cur[o.dst[0].id] = f"(commGather (fun {sc_var} => {peer_val}) ({fn_name} {cid_v}) {int(o.src[0].faces)})"
        elif isinstance(o.arg, UnpackPlan):
          if not o.src:
            c = "one" if o.arg.kind == "ones" else "zero"
            cur[o.dst[0].id] = f"(fun _ _ _ => ({c} : R))"
          else:
            sfn = slice_expr(o.src[0], cur, lvars, cid_v)
            cur[o.dst[0].id] = f"(unpackTranspose {sfn})" if o.arg.kind == "transpose" else sfn
            if o.arg.kind != "transpose":
              if o.src[0].id in sc_env: sc_env[o.dst[0].id] = sc_env[o.src[0].id]
              if o.src[0].id in cd_env: cd_env[o.dst[0].id] = cd_env[o.src[0].id]
        elif isinstance(o.arg, WidenPlan):
          sfn = slice_expr(o.src[0], cur, lvars, cid_v)
          if o.arg.bcast:
            row_opt = f"(some {int(o.arg.row)})" if o.arg.bcast in (2, 3) else "none"
            col_opt = "(some 0)" if o.arg.bcast in (1, 3) else "none"
            sfn = f"(sfpuBcast {sfn} {row_opt} {col_opt})"
          cur[o.dst[0].id] = f"(unpackTranspose {sfn})" if o.arg.kind == "transpose" else sfn
          if not o.arg.bcast and o.arg.kind != "transpose":
            if o.src[0].id in sc_env: sc_env[o.dst[0].id] = sc_env[o.src[0].id]
            if o.src[0].id in cd_env: cd_env[o.dst[0].id] = cd_env[o.src[0].id]
        elif isinstance(o.arg, ZeroAccPlan):
          cur[o.dst[0].id] = "(fun _ _ _ => (zero : R))"
        elif isinstance(o.arg, MatrixPlan):
          pk, bc = o.arg.kind, int(o.arg.bcast)
          fns = [slice_expr(x, cur, lvars, cid_v) for x in o.src]
          def _bc(fn_s: str, ref: MemRef) -> str:
            return fn_s if bc == 0 else f"(fpuBcastSrc {fn_s} {int(ref.faces)} {bc})"
          if pk == "mma":
            cur[o.dst[0].id] = f"(fpuMma {fns[0]} {fns[1]} {fns[2]} {int(o.src[2].faces)})"
          elif pk == "add":
            cur[o.dst[0].id] = f"(fpuAdd {_bc(fns[0], o.src[0])} {fns[1]})"
          elif pk == "sub":
            cur[o.dst[0].id] = f"(fpuSub {fns[0]} {_bc(fns[1], o.src[1])})"
          elif pk == "mul":
            cur[o.dst[0].id] = f"(fpuMulAcc {fns[0]} {_bc(fns[1], o.src[1])} {fns[2]})"
          elif pk == "gmpool":
            cur[o.dst[0].id] = f"(sfpuColReduce .max 16 {fns[2]})"
          elif pk == "sum_rows":
            cur[o.dst[0].id] = f"(sfpuColReduce .add 16 {fns[2]})"
          else:
            raise NotImplementedError(f"unsupported FPU kind {pk!r}")
        elif isinstance(o.arg, SfpuPlan):
          if o.arg.scalar is not None:
            iv = _emit_int_val(o.arg.scalar, grid_rows, lvars, cid_v)
            sc_env[o.dst[0].id] = iv
            cur[o.dst[0].id] = f"(fun _ _ _ => ofRat {iv} 1)"
          elif o.arg.kind == "copy":
            cur[o.dst[0].id] = slice_expr(o.src[0], cur, lvars, cid_v)
            if o.src[0].id in sc_env: sc_env[o.dst[0].id] = sc_env[o.src[0].id]
            if o.src[0].id in cd_env: cd_env[o.dst[0].id] = cd_env[o.src[0].id]
          elif o.arg.kind == "zero":
            for dst in o.dst: cur[dst.id] = "(fun _ _ _ => (zero : R))"
          elif o.arg.kind == "stack":
            srcs_s = "[" + ", ".join(slice_expr(x, cur, lvars, cid_v) for x in o.src) + "]"
            cur[o.dst[0].id] = f"(sfpuStack {srcs_s} {int(o.src[0].faces)})"
          elif o.arg.bcast is not None:
            sfn = slice_expr(o.src[0], cur, lvars, cid_v)
            ro = "none" if o.arg.bcast.row is None else f"(some {int(o.arg.bcast.row)})"
            co = "none" if o.arg.bcast.col is None else f"(some {int(o.arg.bcast.col)})"
            cur[o.dst[0].id] = f"(sfpuBcast {sfn} {ro} {co})"
            if o.src[0].id in sc_env: sc_env[o.dst[0].id] = sc_env[o.src[0].id]
          elif o.arg.shuffle is not None:
            sh = o.arg.shuffle
            sfn = slice_expr(o.src[0], cur, lvars, cid_v)
            if sh.kind == "swap_adjacent": cur[o.dst[0].id] = f"(sfpuSwapAdjacent {sfn})"
            elif sh.kind == "rotate_pairs": cur[o.dst[0].id] = f"(sfpuRotatePairs {sfn})"
            elif sh.kind == "shift_rows":
              by_s = f"({int(sh.by)})" if sh.by < 0 else str(int(sh.by))
              cur[o.dst[0].id] = f"(sfpuShiftRows {by_s} {int(o.src[0].rows)} {sfn})"
            elif sh.kind == "shift_cols":
              by_s = f"({int(sh.by)})" if sh.by < 0 else str(int(sh.by))
              cur[o.dst[0].id] = f"(sfpuShiftCols {by_s} {sfn})"
            elif sh.kind == "sort_step":
              desc_s = "true" if sh.descending else "false"
              cur[o.dst[0].id] = f"(sfpuSortStep {int(sh.by)} {int(sh.size)} {desc_s} {sfn})"
            else:
              raise NotImplementedError(f"unsupported SFPU shuffle {sh.kind!r}")
          elif o.arg.reduce is not None:
            sfn = slice_expr(o.src[0], cur, lvars, cid_v)
            rk = o.arg.reduce.kind
            rop = ".max" if "max" in rk else ".add"
            if rk in ("row_sum", "row_max"):
              cur[o.dst[0].id] = f"(sfpuRowReduce {rop} {sfn})"
            elif rk in ("col_sum", "col_max"):
              cur[o.dst[0].id] = f"(sfpuColReduce {rop} {int(o.src[0].rows)} {sfn})"
            elif rk in ("sum_all", "max_all"):
              vw = "none" if o.src[0].valid is None else f"(some {int(o.src[0].valid[1])})"
              cur[o.dst[0].id] = f"(sfpuAllReduce {rop} {int(o.src[0].faces)} {vw} {sfn})"
            else:
              raise NotImplementedError(f"unsupported SFPU reduce {rk!r}")
          elif o.arg.exprs:
            sfns = [(x, slice_expr(x, cur, lvars, cid_v)) for x in o.src]
            scalar_args = [sc_env.get(x.id) for x in o.src]
            cond_args = [cd_env.get(x.id) for x in o.src]
            for dst, lexpr in zip(o.dst, o.arg.exprs):
              arg_calls = [f"({fn} {'0' if (x.faces == 1 and dst.faces > 1) else 'f_l'} r_l c_l)" for x, fn in sfns]
              if lexpr.dtype == tg_dtypes.bool:
                cond_s = _emit_lane_cond(lexpr, arg_calls, "r_l", "c_l", scalar_args, cond_args)
                cd_env[dst.id] = cond_s
                cur[dst.id] = f"(fun f_l r_l c_l => if {cond_s} then (one : R) else (zero : R))"
              else:
                body_s = _emit_lane_expr(lexpr, arg_calls, "r_l", "c_l", scalar_args, cond_args)
                cur[dst.id] = f"(fun f_l r_l c_l => {body_s})"
          else:
            raise NotImplementedError(f"unsupported SfpuPlan {o.arg!r}")
        elif isinstance(o.arg, PackPlan):
          sfn = slice_expr(o.src[0], cur, lvars, cid_v)
          if o.arg.mask is not None:
            mh, mw = o.arg.mask
            nr, nc = o.dst[0].face_grid[-2:]
            sfn = f"(packMask {sfn} {int(nr)} {int(nc)} {int(o.src[0].rows)} {int(mh)} {int(mw)} {_lean_float(o.arg.fill)})"
          if o.arg.relu is True:
            sfn = f"(packRelu {sfn})"
          elif o.arg.relu:
            sfn = f"(packReluThresh {sfn} {_lean_float(float(o.arg.relu))})"
          dst = o.dst[0]
          acc_v = o.arg.accumulate
          if acc_v is not None and not (acc_v.op == "const" and acc_v.arg == 0):
            prev = cur.get(dst.id, "(fun _ _ _ => (zero : R))")
            prev_slice = slice_expr(dst, {dst.id: prev}, lvars, cid_v)
            if acc_v.op == "const" and acc_v.arg != 0:
              sfn = f"(fun f_a r_a c_a => add (({prev_slice}) f_a r_a c_a) (({sfn}) f_a r_a c_a))"
            else:
              cond_acc = _emit_cond_prop(acc_v, grid_rows, lvars, cid_v, neg=False)
              sfn = f"(fun f_a r_a c_a => if decide {cond_acc} then add (({prev_slice}) f_a r_a c_a) (({sfn}) f_a r_a c_a) else ({sfn}) f_a r_a c_a)"
          if dst.id in out_ids and record_writes:
            writes_by_out[dst.id].append({
              "op": o, "dst": dst, "local_faces": o.src[0].faces,
              "loops": list(active_loops), "guards": list(active_guards), "val_expr": sfn,
            })
          cur[dst.id] = _merge_scratch_write(cur, dst, sfn, lvars, cid_v, active_guards)
          if o.arg.mask is None and not o.arg.relu and (acc_v is None or (acc_v.op == "const" and acc_v.arg == 0)):
            if o.src[0].id in sc_env: sc_env[dst.id] = sc_env[o.src[0].id]
            if o.src[0].id in cd_env: cd_env[dst.id] = cd_env[o.src[0].id]
        else:
          raise NotImplementedError(f"unsupported op {o.kind} ({o.arg!r})")
      elif tag == "RANGE":
        _, rop, body, end_op = item
        r = rop.arg
        if r.test is not None or r.scalars:
          raise NotImplementedError("while_loop / RV32 scalar recurrences need explicit invariant")
        lv_name = f"i_{rop.id}"
        if rop.src:
          n_carries = len(rop.src)
          bound_expr = _emit_nat_val(r.bound, grid_rows, lvars, cid_v)
          init_exprs = [slice_expr(s, cur, lvars, cid_v) for s in rop.src]
          inner_env = dict(cur)
          inner_lvars = {**lvars, r.opener: lv_name}
          if n_carries == 1:
            acc_var = f"acc_{rop.id}"
            inner_env[rop.dst[0].id] = acc_var
            after_env, found = walk(body, inner_env, inner_lvars, cid_v, card_v, active_loops + [(rop, lv_name)], active_guards,
                                    record_writes=record_writes, stop_at=stop_at, stop_ref=stop_ref, scalar_env=sc_env, cond_env=cd_env)
            if found: return after_env, True
            next_expr = slice_expr(end_op.src[0], after_env, inner_lvars, cid_v)
            cur[end_op.dst[0].id] = f"(loopFold {init_exprs[0]} (fun {lv_name} {acc_var} => {next_expr}) {bound_expr})"
          else:
            st_var = f"st_{rop.id}"
            for ci, dst_ref in enumerate(rop.dst):
              inner_env[dst_ref.id] = _tuple_proj(st_var, ci, n_carries)
            after_env, found = walk(body, inner_env, inner_lvars, cid_v, card_v, active_loops + [(rop, lv_name)], active_guards,
                                    record_writes=record_writes, stop_at=stop_at, stop_ref=stop_ref, scalar_env=sc_env, cond_env=cd_env)
            if found: return after_env, True
            next_exprs = [slice_expr(s, after_env, inner_lvars, cid_v) for s in end_op.src]
            init_tup = "(" + ", ".join(init_exprs) + ")"
            next_tup = "(" + ", ".join(next_exprs) + ")"
            st_ty = " × ".join(["TileFn R"] * n_carries)
            fold_expr = f"(loopFold {init_tup} (fun {lv_name} ({st_var} : {st_ty}) => {next_tup}) {bound_expr})"
            for ci, dst_ref in enumerate(end_op.dst):
              cur[dst_ref.id] = _tuple_proj(fold_expr, ci, n_carries)
            lhint = hints_by_opener.get(rop.id)
            if isinstance(lhint, LoopHint) and lhint.kind == "online_softmax" and n_carries == 3 and record_writes:
              sc_expr = v_expr = None
              for bitem in body:
                if bitem[0] != "OP": continue
                bo: Op = bitem[1]
                if isinstance(bo.arg, SfpuPlan) and bo.arg.reduce is not None and bo.arg.reduce.kind == "row_max":
                  sc_expr = slice_expr(bo.src[0], after_env, inner_lvars, cid_v)
                elif isinstance(bo.arg, MatrixPlan) and bo.arg.kind == "mma":
                  v_expr = slice_expr(bo.src[2], after_env, inner_lvars, cid_v)
              if sc_expr is not None and v_expr is not None:
                online_sm_hints.append({
                  "fold_expr": fold_expr, "lv_name": lv_name, "bound_expr": bound_expr,
                  "sc_expr": sc_expr, "v_expr": v_expr,
                })
        else:
          inner_lvars = {**lvars, r.opener: lv_name}
          # Detect Pack_L1_Acc scratch accumulation inside a non-carry loop and close via `loopFold` (works for any bound!)
          acc_sids = [
            bo.dst[0].id for bitem in body if bitem[0] == "OP"
            for bo in (bitem[1],)
            if isinstance(bo.arg, PackPlan) and bo.arg.accumulate is not None
            and not (bo.arg.accumulate.op == "const" and bo.arg.accumulate.arg == 0)
            and bo.dst[0].id in scratch_by_id
          ]
          if len(set(acc_sids)) == 1 and stop_at is None:
            sid = acc_sids[0]
            bound_expr = _emit_nat_val(r.bound, grid_rows, lvars, cid_v)
            acc_var = f"l1acc_{rop.id}"
            init_acc = cur.get(sid, "(fun _ _ _ => (zero : R))")
            inner_env = {**cur, sid: acc_var}
            after_env, found = walk(body, inner_env, inner_lvars, cid_v, card_v, active_loops + [(rop, lv_name)], active_guards,
                                    record_writes=record_writes, stop_at=stop_at, stop_ref=stop_ref, scalar_env=sc_env, cond_env=cd_env)
            if found: return after_env, True
            cur[sid] = f"(loopFold {init_acc} (fun {lv_name} {acc_var} => {after_env[sid]}) {bound_expr})"
          else:
            # Check for clean contiguous scratch-fill loop `for lv in range(N): scratch[lv * L ..] = val(lv)`
            # Avoids N-way nested `if` unrolling (O(1) Lean term size for CONV4, GDN normalize, Inkling _prepare!)
            after_env, found = walk(body, cur, inner_lvars, cid_v, card_v, active_loops + [(rop, lv_name)], active_guards,
                                    record_writes=record_writes, stop_at=stop_at, stop_ref=stop_ref, scalar_env=sc_env, cond_env=cd_env)
            if found: return after_env, True
            folded_sids: set[int] = set()
            if r.bound.op == "const":
              n_unroll = int(r.bound.arg)
              # Direct single-statement scratch fill covering the entire scratch buffer `[0, root.faces)`
              for bitem in body:
                if bitem[0] != "OP": continue
                bo: Op = bitem[1]
                if not ((bo.kind == "DMA" and bo.arg == "l1_copy") or isinstance(bo.arg, PackPlan)): continue
                bdst = bo.dst[0]
                if bdst.id not in scratch_by_id or bdst.id in folded_sids: continue
                root = scratch_by_id[bdst.id]
                lf_b = int(bdst.faces)
                if lf_b * n_unroll == int(root.faces):
                  # Verify offset == lv * lf_b for every iteration 0..n_unroll-1
                  if all(_eval_val_py(bdst.offset, 0, grid_rows, {r.opener: k}) == k * lf_b for k in range(n_unroll)):
                    if isinstance(bo.arg, PackPlan):
                      raw_v = slice_expr(bo.src[0], after_env, inner_lvars, cid_v)
                    else:
                      raw_v = slice_expr(bo.src[0], after_env, inner_lvars, cid_v)
                    lv_e = "f_sf" if lf_b == 1 else f"(f_sf / {lf_b})"
                    sub_e = "0" if lf_b == 1 else f"(f_sf % {lf_b})"
                    cur[bdst.id] = f"(fun f_sf r_sf c_sf => let {lv_name} := {lv_e}; ({raw_v}) {sub_e} r_sf c_sf)"
                    folded_sids.add(bdst.id)
              # Propagate any remaining constant-bounded scratch slice writes cleanly out of non-carry loops
              cur_u = dict(cur)
              rem_sids = [sid for sid in scratch_by_id if sid not in folded_sids and sid in after_env and after_env[sid] != cur.get(sid)]
              if rem_sids:
                for iter_k in range(n_unroll):
                  k_lvars = {**lvars, r.opener: str(iter_k)}
                  cur_u, found_u = walk(body, cur_u, k_lvars, cid_v, card_v, active_loops, active_guards,
                                        record_writes=False, stop_at=stop_at, stop_ref=stop_ref)
                  if found_u: return cur_u, True
                for sid in rem_sids:
                  if sid in cur_u and cur_u[sid] != cur.get(sid):
                    cur[sid] = cur_u[sid]
      elif tag == "IF":
        _, iop, t_body, e_body, else_op, end_op = item
        pred_v = iop.arg.bound
        cond_prop = _emit_cond_prop(pred_v, grid_rows, lvars, cid_v, neg=False)
        t_env, t_found = walk(t_body, cur, lvars, cid_v, card_v, active_loops, active_guards + [(pred_v, False)],
                              record_writes=record_writes, stop_at=stop_at, stop_ref=stop_ref, scalar_env=sc_env, cond_env=cd_env)
        if t_found: return t_env, True
        e_env, e_found = walk(e_body, cur, lvars, cid_v, card_v, active_loops, active_guards + [(pred_v, True)],
                              record_writes=record_writes, stop_at=stop_at, stop_ref=stop_ref, scalar_env=sc_env, cond_env=cd_env)
        if e_found: return e_env, True
        # Join value-level IF/ELSE outputs (`end_op.dst`)
        if end_op.dst:
          t_srcs = else_op.src if else_op.kind == "ELSE" else end_op.src
          e_srcs = end_op.src
          for ts, es, jd in zip(t_srcs, e_srcs, end_op.dst):
            tfn = slice_expr(ts, t_env, lvars, cid_v)
            efn = slice_expr(es, e_env, lvars, cid_v)
            cur[jd.id] = f"(fun f_i r_i c_i => if decide {cond_prop} then ({tfn}) f_i r_i c_i else ({efn}) f_i r_i c_i)"
        # Join scratch L1 buffers mutated in either arm
        for sid in scratch_by_id:
          t_val = t_env.get(sid)
          e_val = e_env.get(sid)
          if t_val != cur.get(sid) or e_val != cur.get(sid):
            tv = t_val or "(fun _ _ _ => (zero : R))"
            ev = e_val or "(fun _ _ _ => (zero : R))"
            cur[sid] = f"(fun f_i r_i c_i => if decide {cond_prop} then ({tv}) f_i r_i c_i else ({ev}) f_i r_i c_i)"
    return cur, False

  def _merge_scratch_write(cur: dict[int, str], dst: MemRef, sfn: str, lvars: dict[int, str],
                           cid_v: str, active_guards: list[tuple[Val, bool]]) -> str:
    if dst.id not in scratch_by_id:
      return sfn
    root = scratch_by_id[dst.id]
    if dst.offset.op == "const" and dst.offset.arg == 0 and dst.faces == root.faces:
      return sfn
    off_s = _emit_nat_val(dst.offset, grid_rows, lvars, cid_v)
    prev = cur.get(dst.id, "(fun _ _ _ => (zero : R))")
    nf = int(dst.faces)
    cond_s = f"(f_s = {off_s})" if nf == 1 else f"({off_s} ≤ f_s ∧ f_s < {off_s} + {nf})"
    sub_s = "0" if nf == 1 else f"(f_s - {off_s})"
    return (
      f"(fun f_s r_s c_s => if decide {cond_s} "
      f"then ({sfn}) {sub_s} r_s c_s else ({prev}) f_s r_s c_s)"
    )

  final_env, _ = walk(tree, make_val_env("card"), {}, "cid", "card", [], [])

  # Build per-output write specs (supporting DRAM outputs, L1 outputs, multi-output!)
  out_infos: list[dict[str, Any]] = []
  for out_idx, out_ref in enumerate(p.outputs):
    out_prefix = prefix if len(p.outputs) == 1 else f"{prefix}_o{out_idx}"
    stmts = writes_by_out.get(out_ref.id, [])
    if not stmts and out_ref.space == "L1" and out_ref.id in final_env:
      # Direct L1 output (returned value without separate write op)
      if cores == 1:
        stmts = [{
          "op": None, "dst": out_ref, "local_faces": out_ref.faces,
          "loops": [], "guards": [], "val_expr": final_env[out_ref.id],
        }]
      else:
        # Multi-core L1 return (all workers hold the same logical L1 result — check worker 0's L1)
        stmts = [{
          "op": None, "dst": out_ref, "local_faces": out_ref.faces,
          "loops": [], "guards": [(Val("eq", (Val("special", (), "id", 0, cores - 1), Val("const", (), 0, 0, 0)), None, 0, 1), False)],
          "val_expr": final_env[out_ref.id],
        }]
    if not stmts:
      raise ValueError(f"kernel produced no writes for output {out_ref}")
    info = _solve_output_writes(p, out_idx, out_ref, stmts, prefix=out_prefix, hints_by_opener=hints_by_opener, two_card=two_card)
    out_infos.append(info)

  has_mma = any(isinstance(o.arg, MatrixPlan) and o.arg.kind == "mma" for o in p.ops)
  k_tiles = next((o.arg.bound.arg for o in p.ops if o.kind == "RANGE" and len(o.src) == 1 and o.arg.bound.op == "const"), None)
  return {
    "prefix": prefix,
    "outputs": out_infos,
    "gather_defs": gather_defs,
    "has_mma": has_mma,
    "k_tiles": k_tiles,
    "online_sm_hints": online_sm_hints,
    "two_card": two_card,
    "psig": _param_sig(p.params),
  }


def _emit_output_defs(oinfo: dict[str, Any]) -> str:
  px = oinfo["prefix"]
  ep = oinfo["env_param"]
  psig = oinfo["psig"]
  ep_args = ("env card" if oinfo["two_card"] else "env") + psig["args"]
  wit_binders = psig["binders"] if oinfo["wit_has_params"] else ""
  wit_app = f"({px}Witness{psig['args']})" if oinfo["wit_has_params"] else f"{px}Witness"
  valid_hyps = psig["hyps"] if oinfo["wit_has_params"] else ""
  if oinfo["kind"] == "forward":
    return f"""def {px}Writes {ep} : ForwardWrites R :=
  {{ outLayout  := {oinfo['out_layout']}
  , cores      := {oinfo['cores']}
  , trips      := {oinfo['trips_expr']}
  , localFaces := {oinfo['local_faces']}
  , writeOff   := {oinfo['off_expr']}
  , writeVal   := {oinfo['val_body']} }}

def {px}Witness{wit_binders} : WriteWitness :=
  {oinfo['wit_code']}

theorem {px}Witness_valid {ep}{valid_hyps} :
    ValidWriteBijection ({px}Writes {ep_args}) {wit_app} := by
{oinfo['wit_proof']}
"""
  if oinfo["kind"] == "partial":
    return f"""def {px}Writes {ep} : MultiWrites R :=
  {{ outLayout  := {oinfo['out_layout']}
  , cores      := {oinfo['cores']}
  , numStmts   := {oinfo['num_stmts']}
  , trips      := {oinfo['trips_fn']}
  , active     := {oinfo['active_fn']}
  , localFaces := {oinfo['lfaces_fn']}
  , writeOff   := {oinfo['woff_fn']}
  , writeVal   := {oinfo['wval_fn']} }}

def {px}Witness{wit_binders} : PartialWitness :=
  {oinfo['wit_code']}

theorem {px}Witness_valid {ep}{valid_hyps} :
    ValidPartialBijection ({px}Writes {ep_args}) {wit_app} := by
{oinfo['wit_proof']}
"""
  return f"""def {px}Writes {ep} : MultiWrites R :=
  {{ outLayout  := {oinfo['out_layout']}
  , cores      := {oinfo['cores']}
  , numStmts   := {oinfo['num_stmts']}
  , trips      := {oinfo['trips_fn']}
  , active     := {oinfo['active_fn']}
  , localFaces := {oinfo['lfaces_fn']}
  , writeOff   := {oinfo['woff_fn']}
  , writeVal   := {oinfo['wval_fn']} }}

def {px}Witness{wit_binders} : MultiWitness :=
  {oinfo['wit_code']}

theorem {px}Witness_valid {ep}{valid_hyps} :
    ValidMultiBijection ({px}Writes {ep_args}) {wit_app} := by
{oinfo['wit_proof']}
"""


def _emit_kernel_defs(kinfo: dict[str, Any]) -> str:
  parts = list(kinfo["gather_defs"])
  for oinfo in kinfo["outputs"]:
    parts.append(_emit_output_defs(oinfo))
  return "\n".join(parts)


# **** 4. Lean Proof File Generators (Single/Multi-Output Kernel, Queue, N-Layer, 2-Card) ****

_CORE_SIMP_NAMES = """        evalTensor, evalForwardOut, evalMultiOut, evalPartialOut, evalUnary, evalBinary, evalLaneMath, evalMathVal,
        readTiledInput, logicalToFace, faceToLogical, flatIndex, unflatIndex, bcastCoords,
        listSet, listInsert, inPadBounds, List.getD,
        sliceTile, sliceTile2D, unpackTranspose, fpuMma, fpuAdd, fpuSub, fpuMulAcc, fpuBcastSrc,
        sfpuRowReduce, sfpuColReduce, sfpuAllReduce, sfpuBcast,
        sfpuSwapAdjacent, sfpuRotatePairs, sfpuShiftRows, sfpuShiftCols, sfpuSortStep, sfpuStack, listGetIte,
        commGather, packMask, packRelu, packReluThresh, swapCard,
        TileLayout.totalFaces, shardStart, shardInvCid, shardInvI,
        loopFold_prod2, loopFold_prod2_fpuMma, loopFold_prod2_add, loopFold_fpuMma_zero, loopFold_fpuMma_fn, loopFold_fpuMma, loopFold_add_zero, loopFold_add_fn, loopFold_add, loopFold_max, loopFold_l1_acc, loopFold_l1_acc_ne,
        sumN_one, maxN_one,
        silu, gelu, sigmoid, exp, BHField.sub, BHField.div, rsqrt, relu, BHField.abs, BHField.min,
        zero_add, add_zero, one_mul, mul_one, zero_mul, mul_zero, ofRat_zero, ofRat_one, if_same, mul_neg, neg_mul,
        Nat.mod_one, Nat.div_one"""

def _eval_out_call(oinfo: dict[str, Any], env_args: str, coords: str) -> str:
  px = oinfo["prefix"]
  psig = oinfo["psig"]
  w_args = env_args + psig["args"]
  wit_app = f"({px}Witness{psig['args']})" if oinfo["wit_has_params"] else f"{px}Witness"
  v_args = w_args + (psig["hyp_args"] if oinfo["wit_has_params"] else "")
  if oinfo["kind"] == "partial":
    fb_env = f"({env_args})" if " " in env_args else env_args
    fb = f"(readTiledInput {fb_env} {int(oinfo['in_slot'])} {oinfo['out_layout']} {_lean_nat_list(oinfo['out_shape'])})"
    return f"evalPartialOut ({px}Writes {w_args}) {wit_app} ({px}Witness_valid {v_args}) {fb} {coords}"
  fn = "evalForwardOut" if oinfo["kind"] == "forward" else "evalMultiOut"
  return f"{fn} ({px}Writes {w_args}) {wit_app} ({px}Witness_valid {v_args}) {coords}"

def _build_output_proof_body(kinfo: dict[str, Any], oinfo: dict[str, Any], ref_name: str,
                             coords_list: str, extra_unfolds: list[str] | None = None) -> str:
  px = oinfo["prefix"]
  g_names = [f"{kinfo['prefix']}GatherInv_{line.split('GatherInv_')[1].split()[0]}"
             for line in kinfo["gather_defs"] if "GatherInv_" in line]
  extra = ", ".join([f"{px}Writes", f"{px}Witness", ref_name] + g_names + (extra_unfolds or []))
  lines: list[str] = []
  if kinfo["online_sm_hints"] and oinfo["kind"] == "forward":
    sm = kinfo["online_sm_hints"][0]
    lv = sm["lv_name"]
    lines += [
      f"  dsimp only [{extra}, evalForwardOut, logicalToFace, flatIndex, TileLayout.totalFaces]",
      "  have h_sm_match : ∀ (cid_v lv_v : Nat),",
      f"      {sm['fold_expr'].replace('cid', 'cid_v').replace(oinfo['outer_loop_var'] or '__none__', 'lv_v')} =",
      f"      loopFold ((fun _ _ _ => (negInf : R)), (fun _ _ _ => (zero : R)), (fun _ _ _ => (zero : R)))",
      f"        (onlineSoftmaxStepTile (fun {lv} => {sm['sc_expr'].replace('cid', 'cid_v').replace(oinfo['outer_loop_var'] or '__none__', 'lv_v')})",
      f"                               (fun {lv} => {sm['v_expr'].replace('cid', 'cid_v').replace(oinfo['outer_loop_var'] or '__none__', 'lv_v')})) {sm['bound_expr']} := by",
      "    intro cid_v lv_v",
      "    apply loopFold_congr",
      "    · rfl",
      "    · intro k st _",
      "      first | rfl | (dsimp only [onlineSoftmaxStepTile, sfpuRowReduce, fpuMma]; try (refine Prod.ext ?_ (Prod.ext ?_ ?_) <;> (funext f_l r_l c_l; simp only [Nat.not_lt_of_le (Nat.le_refl 1), ↓reduceIte, exp, BHField.sub, mul_neg, neg_mul]; try bh_close)))",
      "  simp only [h_sm_match]",
      "  try rw [loopFold_onlineSoftmaxBlock]",
      "  try (rw [mul_comm (recip _)]; rw [loopFold_onlineSoftmaxBlock])",
    ]
  if oinfo["needs_case_split"] and oinfo["total_faces"] <= 64:
    # Split on the finite face index `f_idx < N` so `match f_idx with` lookup witnesses reduce cleanly
    N = oinfo["total_faces"]
    disj = " ∨ ".join(f"f_idx = {i}" for i in range(N))
    rfls = " | ".join(["rfl"] * N)
    lines += [
      f"  dsimp only [evalMultiOut, {px}Writes, {px}Witness]",
      f"  generalize hf_eq : (logicalToFace {oinfo['out_layout']} {coords_list}).1 = f_idx",
      f"  have hf_lt : f_idx < {N} := by rw [← hf_eq]; simp [logicalToFace, flatIndex]; bh_nat",
      f"  have hf_cases : {disj} := by omega",
      f"  rcases hf_cases with {rfls}",
    ]
    lines += [
      "  all_goals",
      "    simp [logicalToFace, flatIndex] at hf_eq",
      f"    try simp (discharger := decide) only [evalTensor, {ref_name}, bcastCoords, listSet, listInsert, flatIndex_unflatIndex]",
      f"    simp [{extra},",
      _CORE_SIMP_NAMES + "]",
      "    try simp only [loopFold_add_zero, loopFold_add, loopFold_max]",
      "    bh_close",
    ]
    return "\n".join(lines)

  lines += [
    f"  try simp (discharger := decide) only [evalTensor, {ref_name}, bcastCoords, listSet, listInsert, flatIndex_unflatIndex]",
    f"  simp [{extra},",
    _CORE_SIMP_NAMES + "]",
  ]
  if kinfo["has_mma"] and kinfo["k_tiles"] is not None and kinfo["k_tiles"] > 1:
    k_tiles = int(kinfo["k_tiles"])
    lines.append(f"  have htile : ∀ f : Nat → R, sumN {k_tiles * 16} f = sumN {k_tiles} (fun i => sumN 16 (fun j => f (i * 16 + j))) := fun f => sumN_tile {k_tiles} 16 f")
    lines.append("  try simp only [htile]")
  lines += [
    "  try simp only [loopFold_prod2, loopFold_prod2_fpuMma, loopFold_prod2_add, loopFold_fpuMma_zero, loopFold_fpuMma_fn, loopFold_fpuMma, loopFold_add_zero, loopFold_add_fn, loopFold_add, loopFold_max, loopFold_l1_acc, loopFold_l1_acc_ne]",
    "  try simp (discharger := omega) only [nat_mul_add_div_eq, nat_mul_add_mod_eq, nat_mul_add_mod_dvd, Nat.div_eq_of_lt, Nat.mod_eq_of_lt, Nat.div_div_eq_div_mul, Nat.add_zero, Nat.zero_add, Nat.mul_one, Nat.one_mul, Nat.mul_zero, Nat.zero_mul]",
    "  try simp (discharger := omega) only [Int.ofNat_inj, decide_eq_true_eq, sumN_ite_eq, sumN_ite_eq_symm, sumN_const_mul_inv]",
    "  bh_close",
  ]
  return "\n".join(lines)


def build_equiv_lean_source(p: KernelProgram, ref_uops: UOp | tuple[UOp, ...]) -> str:
  """Generate the complete self-contained `.lean` equivalence obligation for `(p, ref_uops)`."""
  kinfo = _emit_stage4_kernel(p, prefix="kernel")
  psig = kinfo["psig"]
  refs = ref_uops if isinstance(ref_uops, tuple) else (ref_uops,)
  if len(refs) != len(kinfo["outputs"]):
    raise ValueError(f"output count mismatch: kernel has {len(kinfo['outputs'])}, ref has {len(refs)}")

  spec_blocks: list[str] = []
  theorems: list[str] = []
  thm_names: list[str] = []
  for idx, (oinfo, ruop) in enumerate(zip(kinfo["outputs"], refs)):
    rname = "refSpec" if len(refs) == 1 else f"refSpec_{idx}"
    rapp = f"({rname}{psig['args']})" if psig["args"] else rname
    tname = "kernel_equiv" if len(refs) == 1 else f"kernel_equiv_{idx}"
    spec_lets, spec_root = emit_raw_tensor(ruop)
    spec_blocks.append(f"def {rname}{psig['binders']} : RawTensor R :=\n" + "\n".join(spec_lets) + f"\n  {spec_root}\n")
    out_shape = oinfo["out_shape"]
    coord_vars = [f"c{i}" for i in range(len(out_shape))]
    coord_binders = " ".join(f"({v} : Nat)" for v in coord_vars)
    bound_hyps = " ".join(f"(h{i} : {v} < {int(sz)})" for i, (v, sz) in enumerate(zip(coord_vars, out_shape)))
    coords_list = "[" + ", ".join(coord_vars) + "]"
    lhs = _eval_out_call(oinfo, "env", coords_list)
    proof_block = _build_output_proof_body(kinfo, oinfo, rname, coords_list)
    theorems.append(f"""theorem {tname} (env : Nat → List Nat → R){psig['binders']}
    {coord_binders}{psig['hyps']}
    {bound_hyps} :
    {lhs} =
    evalTensor env {rapp} {coords_list} := by
{proof_block}
""")
    thm_names.append(tname)

  if len(refs) > 1:
    sig_parts = []
    proof_parts = []
    for idx, (oinfo, tname) in enumerate(zip(kinfo["outputs"], thm_names)):
      rname = f"refSpec_{idx}"
      rapp = f"({rname}{psig['args']})" if psig["args"] else rname
      out_shape = oinfo["out_shape"]
      cv = [f"c{i}" for i in range(len(out_shape))]
      cb = " ".join(f"({v} : Nat)" for v in cv)
      bh = " ".join(f"({v} < {int(sz)}) →" for v, sz in zip(cv, out_shape))
      cl = "[" + ", ".join(cv) + "]"
      lhs = _eval_out_call(oinfo, "env", cl)
      sig_parts.append(f"(∀ (env : Nat → List Nat → R){psig['binders']} {cb}{psig['hyps']}, {bh} {lhs} = evalTensor env {rapp} {cl})")
      proof_parts.append(
        f"fun env{psig['args']} {' '.join(cv)}{psig['hyp_args']} {' '.join(f'h{i}' for i in range(len(cv)))} => "
        f"{tname} env{psig['args']} {' '.join(cv)}{psig['hyp_args']} {' '.join(f'h{i}' for i in range(len(cv)))}"
      )
    theorems.append(f"theorem kernel_equiv :\n    {' ∧ '.join(sig_parts)} :=\n  ⟨{', '.join(proof_parts)}⟩\n")

  return f"""import Blackhole.Equiv
open Blackhole.Equiv BHField
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false

section VerifyObligation
variable {{R : Type}} [BHField R]

{_emit_kernel_defs(kinfo)}
{chr(10).join(spec_blocks)}
{chr(10).join(theorems)}
end VerifyObligation

#print axioms kernel_equiv
"""


def build_2card_equiv_lean_source(p: KernelProgram, ref_uops: tuple[tuple[UOp, ...], tuple[UOp, ...]]) -> str:
  """Generate a Lean 4 proof for a 2-card kernel (single or multi-output, with optional `g.param`s)
  using `.exchange()` against `(refs_card0, refs_card1)`."""
  kinfo = _emit_stage4_kernel(p, prefix="kernel", two_card=True)
  psig = kinfo["psig"]
  n_in = len(p.inputs)
  refs0, refs1 = ref_uops
  if len(refs0) != len(kinfo["outputs"]) or len(refs1) != len(kinfo["outputs"]):
    raise ValueError(f"2-card output count mismatch: kernel has {len(kinfo['outputs'])}, refs have {len(refs0)}/{len(refs1)}")

  spec_blocks: list[str] = []
  theorems: list[str] = []
  sig_parts: list[str] = []
  proof_parts: list[str] = []

  for idx, (oinfo, u0, u1) in enumerate(zip(kinfo["outputs"], refs0, refs1)):
    sfx = "" if len(kinfo["outputs"]) == 1 else f"_{idx}"
    r0_name, r1_name = f"refSpec0{sfx}", f"refSpec1{sfx}"
    r0_app = f"({r0_name}{psig['args']})" if psig["args"] else r0_name
    r1_app = f"({r1_name}{psig['args']})" if psig["args"] else r1_name
    s0_lets, s0_root = emit_raw_tensor(u0)
    s1_lets, s1_root = emit_raw_tensor(u1)
    spec_blocks.append(f"def {r0_name}{psig['binders']} : RawTensor R :=\n" + "\n".join(s0_lets) + f"\n  {s0_root}\n")
    spec_blocks.append(f"def {r1_name}{psig['binders']} : RawTensor R :=\n" + "\n".join(s1_lets) + f"\n  {s1_root}\n")
    out_shape = oinfo["out_shape"]
    cv = [f"c{i}" for i in range(len(out_shape))]
    cb = " ".join(f"({v} : Nat)" for v in cv)
    bh_bind = " ".join(f"(h{i} : {v} < {int(sz)})" for i, (v, sz) in enumerate(zip(cv, out_shape)))
    bh_arr = " ".join(f"({v} < {int(sz)}) →" for v, sz in zip(cv, out_shape))
    cl = "[" + ", ".join(cv) + "]"
    lhs0 = _eval_out_call(oinfo, "env false", cl)
    lhs1 = _eval_out_call(oinfo, "env true", cl)
    proof0 = _build_output_proof_body(kinfo, oinfo, r0_name, cl, extra_unfolds=["flatEnv"])
    proof1 = _build_output_proof_body(kinfo, oinfo, r1_name, cl, extra_unfolds=["flatEnv"])
    t0, t1 = f"card0_equiv{sfx}", f"card1_equiv{sfx}"
    theorems.append(f"""theorem {t0} (env : TwoCardEnv R){psig['binders']} {cb}{psig['hyps']} {bh_bind} :
    {lhs0} = evalTensor (flatEnv env) {r0_app} {cl} := by
{proof0}

theorem {t1} (env : TwoCardEnv R){psig['binders']} {cb}{psig['hyps']} {bh_bind} :
    {lhs1} = evalTensor (flatEnv env) {r1_app} {cl} := by
{proof1}
""")
    sig_parts.append(f"(∀ (env : TwoCardEnv R){psig['binders']} {cb}{psig['hyps']}, {bh_arr} {lhs0} = evalTensor (flatEnv env) {r0_app} {cl})")
    sig_parts.append(f"(∀ (env : TwoCardEnv R){psig['binders']} {cb}{psig['hyps']}, {bh_arr} {lhs1} = evalTensor (flatEnv env) {r1_app} {cl})")
    proof_parts.append(f"fun env{psig['args']} {' '.join(cv)}{psig['hyp_args']} {' '.join(f'h{i}' for i in range(len(cv)))} => {t0} env{psig['args']} {' '.join(cv)}{psig['hyp_args']} {' '.join(f'h{i}' for i in range(len(cv)))}")
    proof_parts.append(f"fun env{psig['args']} {' '.join(cv)}{psig['hyp_args']} {' '.join(f'h{i}' for i in range(len(cv)))} => {t1} env{psig['args']} {' '.join(cv)}{psig['hyp_args']} {' '.join(f'h{i}' for i in range(len(cv)))}")

  theorems.append(f"theorem kernel_2card_equiv :\n    {' ∧ '.join(sig_parts)} :=\n  ⟨{', '.join(proof_parts)}⟩\n")

  return f"""import Blackhole.Equiv
open Blackhole.Equiv BHField
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false

section Verify2CardObligation
variable {{R : Type}} [BHField R]

def flatEnv (env : TwoCardEnv R) (slot : Nat) (coords : List Nat) : R :=
  if slot < {n_in} then env false slot coords else env true (slot - {n_in}) coords

{_emit_kernel_defs(kinfo)}
{chr(10).join(spec_blocks)}
{chr(10).join(theorems)}
end Verify2CardObligation

#print axioms kernel_2card_equiv
"""


def _mem_key(x):
  if isinstance(x, Buffer): return ("B", id(x)) if x.mem is None else ("M", id(x.mem.card), x.mem.space, id(x.mem.root), x.mem.addr, x.mem.nbytes)
  return ("M", id(x.card), x.space, id(x.root), x.addr, x.nbytes)


def _extract_queue_steps(q) -> tuple[list[Any], list[dict[str, Any]], int, tuple[int, ...]]:
  """Extract ordered `exec` kernel steps and logical buffer wiring from a `Queue` or `CompiledQueue`.
  X280 `cpu_call` / `timestamp` ops are skipped (treated as trusted host/X280 boundaries)."""
  ext_map: dict[Any, int] = {}
  ext_refs: list[Any] = []
  prod_map: dict[Any, tuple[int, tuple[int, ...]]] = {}
  steps: list[dict[str, Any]] = []

  def ensure_ext(buf_or_mem, fallback_ref):
    k = _mem_key(buf_or_mem)
    if k not in ext_map:
      ext_map[k] = len(ext_refs)
      ext_refs.append(buf_or_mem if isinstance(buf_or_mem, Buffer) else fallback_ref)
    return ext_map[k]

  for b in getattr(q, "_inputs", ()):
    if isinstance(b, Buffer):
      ensure_ext(b, b)

  for op in q.ops:
    if op.kind in ("cpu_call", "timestamp", "signal", "wait"): continue
    if op.kind != "exec":
      raise NotImplementedError(f"check_queue_equiv_lean only supports `exec` Queue ops, got {op.kind!r}")
    p0 = op.payload[0]
    p = p0 if isinstance(p0, KernelProgram) else q._kernels.get(p0.pid)
    if p is None:
      raise ValueError(f"Queue op {op.name!r} has no retained KernelProgram")
    if p.streams is None:
      p = (p.trace or p).lower("streams")
    ins = op.buf_reads or (op.payload[1] if isinstance(p0, KernelProgram) else op.reads)
    outs = op.buf_writes or (op.payload[2] if isinstance(p0, KernelProgram) else op.writes)
    if len(outs) != 1:
      raise NotImplementedError("check_queue_equiv_lean currently supports single-output kernels")
    in_wiring = []
    for x, ref in zip(ins, p.inputs):
      k = _mem_key(x)
      if k in prod_map:
        in_wiring.append(("kern", prod_map[k][0], prod_map[k][1]))
      else:
        slot = ensure_ext(x, ref)
        in_wiring.append(("ext", slot, ref.shape))
    step_idx = len(steps)
    out_shape = tuple(p.outputs[0].shape)
    steps.append({"prog": p, "in_wiring": in_wiring, "out_shape": out_shape})
    prod_map[_mem_key(outs[0])] = (step_idx, out_shape)

  if not steps:
    raise ValueError("Queue contains no `exec` ops")
  return ext_refs, steps, len(steps) - 1, steps[-1]["out_shape"]


def build_queue_equiv_lean_source(q, ref_uop: UOp) -> str:
  """Generate a complete self-contained `.lean` compositional proof for an entire multi-kernel `Queue`."""
  _, steps, last_idx, out_shape = _extract_queue_steps(q)
  defs: list[str] = []
  unfold_names: list[str] = []
  has_mma = False
  k_tiles_set: set[int] = set()

  for idx, st in enumerate(steps):
    px = f"k{idx}"
    kinfo = _emit_stage4_kernel(st["prog"], prefix=px)
    oinfo = kinfo["outputs"][0]
    if kinfo["has_mma"]: has_mma = True
    if kinfo["k_tiles"] is not None and kinfo["k_tiles"] > 1:
      k_tiles_set.add(int(kinfo["k_tiles"]))
    defs.append(_emit_kernel_defs(kinfo))
    cases = []
    for slot, (kind, src_id, src_shape) in enumerate(st["in_wiring"]):
      if kind == "ext":
        cases.append(f"  | {slot} => env {src_id} coords")
      else:
        cases.append(f"  | {slot} => k{src_id}Out env (unflatIndex {_lean_nat_list(src_shape)} (coords.getD 0 0))")
    cases.append("  | _ => zero")
    eval_call = _eval_out_call(oinfo, f"({px}Env env)", "coords")
    defs.append(f"""def {px}Env (env : Nat → List Nat → R) (slot : Nat) (coords : List Nat) : R :=
  match slot with
{chr(10).join(cases)}

def {px}Out (env : Nat → List Nat → R) (coords : List Nat) : R :=
  {eval_call}
""")
    unfold_names.extend([f"{px}Out", f"{px}Env", f"{oinfo['prefix']}Writes", f"{oinfo['prefix']}Witness"])

  spec_lets, spec_root = emit_raw_tensor(ref_uop)
  coord_vars = [f"c{i}" for i in range(len(out_shape))]
  coord_binders = " ".join(f"({v} : Nat)" for v in coord_vars)
  bound_hyps = " ".join(f"(h{i} : {v} < {int(sz)})" for i, (v, sz) in enumerate(zip(coord_vars, out_shape)))
  coords_list = "[" + ", ".join(coord_vars) + "]"

  proof_lines = [
    f"  simp [{', '.join(unfold_names + ['refSpec'])},",
    _CORE_SIMP_NAMES + "]",
  ]
  if has_mma:
    for kt in sorted(k_tiles_set):
      proof_lines.append(f"  have htile_{kt} : ∀ f : Nat → R, sumN {kt * 16} f = sumN {kt} (fun i => sumN 16 (fun j => f (i * 16 + j))) := fun f => sumN_tile {kt} 16 f")
      proof_lines.append(f"  try simp only [htile_{kt}]")
  proof_lines += [
    "  try simp only [loopFold_prod2, loopFold_prod2_fpuMma, loopFold_prod2_add, loopFold_fpuMma_zero, loopFold_fpuMma_fn, loopFold_fpuMma, loopFold_add_zero, loopFold_add_fn, loopFold_add, loopFold_max, loopFold_l1_acc, loopFold_l1_acc_ne]",
    "  bh_close",
  ]

  return f"""import Blackhole.Equiv
open Blackhole.Equiv BHField
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false

section VerifyQueueObligation
variable {{R : Type}} [BHField R]

{chr(10).join(defs)}
def refSpec : RawTensor R :=
{chr(10).join(spec_lets)}
  {spec_root}

theorem queue_equiv (env : Nat → List Nat → R)
    {coord_binders}
    {bound_hyps} :
    k{last_idx}Out env {coords_list} =
    evalTensor env refSpec {coords_list} := by
{chr(10).join(proof_lines)}

end VerifyQueueObligation

#print axioms queue_equiv
"""


def build_layers_equiv_lean_source(p: KernelProgram, ref_uop: UOp, *, state_slot: int = 0) -> str:
  """Generate a Lean 4 proof that proves ONE layer `(p, ref_uop)` and immediately composes it to
  ARBITRARY `N` layers via Lean's proved `runLayers_congr` theorem!"""
  kinfo = _emit_stage4_kernel(p, prefix="kernel")
  oinfo = kinfo["outputs"][0]
  spec_lets, spec_root = emit_raw_tensor(ref_uop)
  out_shape = tuple(int(d) for d in oinfo["out_shape"])
  in_shape = tuple(int(d) for d in p.inputs[state_slot].shape)
  if out_shape != in_shape:
    raise ValueError(f"layer state shape mismatch: input slot {state_slot} has {in_shape}, output has {out_shape}")

  fin_types = " → ".join(f"Fin {d}" for d in out_shape)
  fin_vars = [f"c{i}" for i in range(len(out_shape))]
  fin_vals = "[" + ", ".join(f"{v}.val" for v in fin_vars) + "]"
  bound_hyps = "\n".join(f"  have h{i} : {v}.val < {d} := {v}.isLt" for i, (v, d) in enumerate(zip(fin_vars, out_shape)))

  strides = []
  acc = 1
  for d in reversed(out_shape):
    strides.append(acc)
    acc *= d
  strides.reverse()
  unflat_args = [f"⟨(idx / {st}) % {d}, Nat.mod_lt _ (by decide)⟩" for d, st in zip(out_shape, strides)]
  state_lookup = f"(let idx := coords.getD 0 0; x {' '.join(unflat_args)})"
  eval_call = _eval_out_call(oinfo, "(layerEnv w x)", fin_vals)
  proof_block = _build_output_proof_body(kinfo, oinfo, "refSpec", fin_vals)

  return f"""import Blackhole.Equiv
open Blackhole.Equiv BHField
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false

section VerifyLayersObligation
variable {{R : Type}} [BHField R]

abbrev LayerState (R : Type) := {fin_types} → R
abbrev LayerWeights (R : Type) := Nat → List Nat → R

def layerEnv (w : LayerWeights R) (x : LayerState R) (slot : Nat) (coords : List Nat) : R :=
  if slot = {state_slot} then {state_lookup} else w slot coords

{_emit_kernel_defs(kinfo)}
def refSpec : RawTensor R :=
{chr(10).join(spec_lets)}
  {spec_root}

def layerImpl (w : LayerWeights R) (x : LayerState R) : LayerState R :=
  fun {' '.join(fin_vars)} =>
    {eval_call}

def layerSpec (w : LayerWeights R) (x : LayerState R) : LayerState R :=
  fun {' '.join(fin_vars)} =>
    evalTensor (layerEnv w x) refSpec {fin_vals}

theorem layer_equiv (w : LayerWeights R) (x : LayerState R) :
    layerImpl w x = layerSpec w x := by
  funext {' '.join(fin_vars)}
{bound_hyps}
  dsimp only [layerImpl, layerSpec]
  generalize layerEnv w x = env
{proof_block}

theorem model_equiv (ws : List (LayerWeights R)) (x : LayerState R) :
    runLayers layerImpl ws x = runLayers layerSpec ws x :=
  runLayers_congr layer_equiv ws x

end VerifyLayersObligation

#print axioms model_equiv
"""


# **** 5. Lean Proof Runner & Public APIs (Zero `sorryAx` Enforced!) ****

def run_lean_proof(lean_src: str, *, theorem_name: str = "kernel_equiv", timeout: float = 30.0) -> list[str]:
  """Typecheck `lean_src` with Lean 4 against precompiled `Blackhole.Equiv` `.olean`s.
  Raises `ValueError` if typechecking fails or if any disallowed axiom (e.g. `sorryAx`) is used."""
  olean_dir = _olean_search_dir()
  env = dict(os.environ)
  env["LEAN_PATH"] = str(olean_dir)
  with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False) as tf:
    tf.write(lean_src)
    tmp_path = tf.name
  try:
    proc = subprocess.run([_lean_bin(), tmp_path], capture_output=True, text=True, env=env, timeout=timeout)
  finally:
    try: os.unlink(tmp_path)
    except OSError: pass
  if proc.returncode != 0:
    msg = (proc.stderr or proc.stdout or "lean exited non-zero").strip()
    raise ValueError(f"LEAN_EQUIV FAILED:\n{msg}")
  axioms: list[str] | None = None
  prefix = f"'{theorem_name}' depends on axioms: ["
  for line in proc.stdout.splitlines():
    s = line.strip()
    if s.startswith(prefix) and s.endswith("]"):
      inner = s[len(prefix):-1].strip()
      axioms = [a.strip() for a in inner.split(",") if a.strip()]
      break
    if s == f"'{theorem_name}' does not depend on any axioms":
      axioms = []
      break
  if axioms is None:
    raise ValueError(f"LEAN_EQUIV REJECTED: missing `#print axioms {theorem_name}` confirmation")
  bad = [a for a in axioms if a not in _ALLOWED_AXIOMS]
  if bad:
    raise ValueError(f"LEAN_EQUIV REJECTED: theorem used disallowed axioms {bad}")
  return axioms


def check_queue_equiv_lean(q, ref, *, timeout: float = 60.0) -> bool:
  """Prove functional math equivalence between a multi-kernel `Queue`/`CompiledQueue` and a raw tinygrad
  `Tensor` spec in Lean 4 by composing each kernel's verified `ForwardWrites` semantics."""
  ext_refs, _, _, out_shape = _extract_queue_steps(q)
  if isinstance(ref, Tensor): ref_t = ref
  elif callable(ref): ref_t = ref(*[tg_param(s, b.shape, b.dtype) for s, b in enumerate(ext_refs)])
  else: raise TypeError(f"unsupported reference type {type(ref).__name__}")
  if tuple(ref_t.shape) != tuple(out_shape):
    raise ValueError(f"DIFFERENT: expected output shape {tuple(ref_t.shape)}, got {tuple(out_shape)}")
  src = build_queue_equiv_lean_source(q, ref_t.uop)
  run_lean_proof(src, theorem_name="queue_equiv", timeout=timeout)
  return True


def check_layers_equiv_lean(layer_impl, layer_ref, *args, state_slot: int = 0, grid=P150, timeout: float = 60.0, **kwargs) -> bool:
  """Prove 1-layer equivalence in Lean 4 AND compose it via `runLayers_congr` to prove arbitrary-N-layer
  model equivalence (`model_equiv`) with zero `sorryAx`."""
  p = layer_impl if isinstance(layer_impl, KernelProgram) else layer_impl.lower(*args, grid=grid, to="streams", **kwargs)
  if p.streams is None: p = (p.trace or p).lower("streams")
  if isinstance(layer_ref, Tensor): ref_t = layer_ref
  elif callable(layer_ref):
    sym = [tg_param(s, b.shape, b.dtype) for s, b in enumerate(args)] if args else [
      tg_param(s, x.shape, x.dtype) for s, x in enumerate(p.inputs)
    ]
    ref_t = layer_ref(*sym)
  else: raise TypeError(f"unsupported reference type {type(layer_ref).__name__}")
  if tuple(ref_t.shape) != tuple(p.outputs[0].shape):
    raise ValueError(f"DIFFERENT: expected output shape {tuple(ref_t.shape)}, got {tuple(p.outputs[0].shape)}")
  src = build_layers_equiv_lean_source(p, ref_t.uop, state_slot=state_slot)
  run_lean_proof(src, theorem_name="model_equiv", timeout=timeout)
  return True


def _call_ref_with_params(ref, sym_inputs: list[Tensor], params: tuple[tuple[str, int, int], ...]):
  if not params:
    return ref(*sym_inputs)
  sym_params = [(nm, UOp.variable(f"p_{i}", int(lo), int(hi))) for i, (nm, lo, hi) in enumerate(params)]
  sig = inspect.signature(ref)
  has_kw = any(pr.kind is inspect.Parameter.VAR_KEYWORD for pr in sig.parameters.values())
  if has_kw or all(nm in sig.parameters for nm, _ in sym_params):
    return ref(*sym_inputs, **{nm: u for nm, u in sym_params})
  return ref(*sym_inputs, *(u for _, u in sym_params))


def check_2card_equiv_lean(impl, ref, *args, grid=P150, timeout: float = 45.0, **kwargs) -> bool:
  """Prove functional equivalence of a 2-card kernel (using `.exchange()`) across BOTH cards in Lean 4.
  `ref` receives `(*card0_inputs, *card1_inputs)` (plus runtime `g.param` `UOp.variable`s if present)
  and returns either one shared output (`Tensor` or tuple of `Tensor`s for multi-output) or
  `(card0_outputs, card1_outputs)`."""
  p = impl if isinstance(impl, KernelProgram) else impl.lower(*args, grid=grid, to="streams", **kwargs)
  if p.streams is None: p = (p.trace or p).lower("streams")
  n = len(p.inputs)
  n_out = len(p.outputs)
  in_specs = args if args else p.inputs
  sym0 = [tg_param(s, b.shape, b.dtype) for s, b in enumerate(in_specs)]
  sym1 = [tg_param(n + s, b.shape, b.dtype) for s, b in enumerate(in_specs)]
  out = _call_ref_with_params(ref, [*sym0, *sym1], p.params) if callable(ref) else ref
  if n_out == 1:
    r0, r1 = out if isinstance(out, tuple) else (out, out)
    refs0, refs1 = (r0,), (r1,)
  else:
    if isinstance(out, tuple) and len(out) == 2 and isinstance(out[0], tuple) and isinstance(out[1], tuple):
      refs0, refs1 = out
    elif isinstance(out, tuple) and len(out) == n_out and all(isinstance(t, Tensor) for t in out):
      refs0, refs1 = out, out
    else:
      raise ValueError(f"DIFFERENT: expected {n_out} outputs or (card0_tuple, card1_tuple)")
  for idx, (rt0, rt1, po) in enumerate(zip(refs0, refs1, p.outputs)):
    if tuple(rt0.shape) != tuple(po.shape) or tuple(rt1.shape) != tuple(po.shape):
      raise ValueError(f"DIFFERENT at output {idx}: expected shape {tuple(po.shape)}, got {tuple(rt0.shape)} / {tuple(rt1.shape)}")
  src = build_2card_equiv_lean_source(p, (tuple(t.uop for t in refs0), tuple(t.uop for t in refs1)))
  run_lean_proof(src, theorem_name="kernel_2card_equiv", timeout=timeout)
  return True


def check_equiv_lean(impl, ref, *args, grid=P150, timeout: float = 30.0, **kwargs) -> bool:
  """Prove functional math equivalence between a Stage-4 Blackhole kernel (single or multi-output,
  DRAM or L1, with optional runtime `g.param`s and in-place partial updates), `Queue`/`CompiledQueue`,
  or multi-kernel callable and a raw tinygrad `Tensor` spec in Lean 4."""
  from tinybh.compiler.dsl import BuiltKernel, Kernel
  from tinybh.runtime.graph import CompiledQueue, Queue, jit
  if isinstance(impl, (Queue, CompiledQueue)):
    return check_queue_equiv_lean(impl, ref, timeout=max(timeout, 60.0))
  if isinstance(impl, jit) and not args and not kwargs and impl.queue is not None:
    return check_queue_equiv_lean(impl.queue, ref, timeout=max(timeout, 60.0))
  if not isinstance(impl, (KernelProgram, Kernel, BuiltKernel)) and callable(impl):
    q = Queue.capture(impl, *args, grid=grid, stage="streams", **kwargs)
    return check_queue_equiv_lean(q, ref, timeout=max(timeout, 60.0))
  p = impl if isinstance(impl, KernelProgram) else impl.lower(*args, grid=grid, to="streams", **kwargs)
  if p.streams is None: p = (p.trace or p).lower("streams")
  if isinstance(ref, Tensor): ref_ts = (ref,)
  elif isinstance(ref, tuple) and all(isinstance(t, Tensor) for t in ref): ref_ts = ref
  elif callable(ref):
    sym = [tg_param(s, b.shape, b.dtype) for s, b in enumerate(args)] if args else [
      tg_param(s, x.shape, x.dtype) for s, x in enumerate(p.inputs)
    ]
    res = _call_ref_with_params(ref, sym, p.params)
    ref_ts = res if isinstance(res, tuple) else (res,)
  else: raise TypeError(f"unsupported reference type {type(ref).__name__}")
  if len(ref_ts) != len(p.outputs):
    raise ValueError(f"DIFFERENT: expected {len(ref_ts)} outputs, got {len(p.outputs)}")
  for idx, (rt, po) in enumerate(zip(ref_ts, p.outputs)):
    if tuple(rt.shape) != tuple(po.shape):
      raise ValueError(f"DIFFERENT at output {idx}: expected shape {tuple(rt.shape)}, got {tuple(po.shape)}")
  src = build_equiv_lean_source(p, tuple(t.uop for t in ref_ts))
  run_lean_proof(src, theorem_name="kernel_equiv", timeout=timeout)
  return True
