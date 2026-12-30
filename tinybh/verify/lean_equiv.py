"""Proof-producing Lean 4 functional equivalence verifier (`check_equiv_lean`).

Side A dumps the raw tinygrad Tensor DAG straight to Lean `RawTensor`.
Side B dumps the raw Stage-4 (`streams`) `KernelProgram` straight to Lean `MultiWrites`.
Python emits untrusted proof hints (write-bijection witnesses, `Gather` inverses, `online_softmax`
loop matchers); Lean 4 independently checks every step with zero `sorryAx`.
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
from tinybh.verify.tg import from_spec

_LEAN_DIR = Path(__file__).resolve().parents[2] / "lean"
_LAKE_OLEAN_DIR = _LEAN_DIR / ".lake" / "build" / "lib" / "lean"
_LOG2E, _LN2 = math.log2(math.e), math.log(2.0)
_ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})


def _lean_bin() -> str:
  if env := os.environ.get("LEAN_BIN"): return env
  if found := shutil.which("lean"): return found
  elan = Path.home() / ".elan" / "bin" / "lean"
  return str(elan) if elan.is_file() else "lean"


def _olean_search_dir() -> Path:
  if (_LAKE_OLEAN_DIR / "Blackhole" / "Equiv.olean").is_file(): return _LAKE_OLEAN_DIR
  raise FileNotFoundError(f"Precompiled Blackhole.Equiv.olean not found in {_LAKE_OLEAN_DIR}; run `lake build` in {_LEAN_DIR}")


def lean_available() -> bool:
  b = _lean_bin()
  if not (Path(b).is_file() or shutil.which(b)): return False
  try: _olean_search_dir(); return True
  except FileNotFoundError: return False


# **** 1. Formatting Helpers ****

def _lean_float(v: float) -> str:
  if math.isinf(v) and v < 0: return "negInf"
  if v == 0.0: return "zero"
  if v == 1.0: return "one"
  if v == -1.0: return "(neg one)"
  if abs(v - _LOG2E) <= 1e-6: return "log2e"
  if abs(v + _LOG2E) <= 1e-6: return "(neg log2e)"
  if abs(v - _LN2) <= 1e-6: return "ln2"
  if abs(v + _LN2) <= 1e-6: return "(neg ln2)"
  fr = Fraction(struct.unpack("<f", struct.pack("<f", float(v)))[0]).limit_denominator(10**9)
  return f"(ofRat {f'({fr.numerator})' if fr.numerator < 0 else fr.numerator} {fr.denominator})"

def _lean_list(xs) -> str: return "[" + ", ".join(str(int(x)) for x in xs) + "]"

def _lean_layout(m: MemRef, *, rows: int | None = None, face_grid=None) -> str:
  valid = "none" if m.valid is None else f"(some ({int(m.valid[0])}, {int(m.valid[1])}))"
  return f"({{ faceGrid := {_lean_list(m.face_grid if face_grid is None else face_grid)}, rows := {int(m.rows if rows is None else rows)}, valid := {valid} }} : TileLayout)"


# **** 2. Side A: Raw Tinygrad `UOp` -> Lean `RawTensor R` ****

_TG_UNARY = {Ops.NEG: "neg", Ops.EXP2: "exp2", Ops.LOG2: "log2", Ops.SQRT: "sqrt", Ops.RECIP: "recip"}
_TG_BINARY = {Ops.ADD: "add", Ops.SUB: "sub", Ops.MUL: "mul", Ops.FDIV: "div", Ops.MAX: "max"}
_TRANSPARENT = (Ops.DETACH, Ops.CONTIGUOUS_BACKWARD, Ops.EXPAND, Ops.RESHAPE, Ops.CAST)

def _strip_bcast_view(u: UOp) -> UOp:
  while u.op in (Ops.EXPAND, Ops.RESHAPE) and u.src[0].op is Ops.CONST: u = u.src[0]
  return u

def _same_uop(a: UOp, b: UOp) -> bool:
  if a is b: return True
  a0, b0 = _strip_bcast_view(a), _strip_bcast_view(b)
  if a0 is b0 or (a0.op is Ops.CONST and b0.op is Ops.CONST and float(a0.arg) == float(b0.arg)): return True
  return (a.op is Ops.EXPAND and _same_uop(a.src[0], b)) or (b.op is Ops.EXPAND and _same_uop(a, b.src[0]))

def _is_not_xor(u: UOp) -> bool:
  return u.op is Ops.XOR and _strip_bcast_view(u.src[1]).op is Ops.CONST and bool(_strip_bcast_view(u.src[1]).arg)

def _emit_uop_cond(u: UOp) -> str:
  while u.op in _TRANSPARENT: u = u.src[0]
  if u.op in (Ops.CMPLT, Ops.CMPEQ, Ops.CMPNE):
    sym = {Ops.CMPLT: "<", Ops.CMPEQ: "=", Ops.CMPNE: "≠"}[u.op]
    return f"({_emit_uop_nat(u.src[0])} {sym} {_emit_uop_nat(u.src[1])})"
  if u.op in (Ops.AND, Ops.OR):
    return f"({_emit_uop_cond(u.src[0])} {'∧' if u.op is Ops.AND else '∨'} {_emit_uop_cond(u.src[1])})"
  if _is_not_xor(u): return f"(¬ {_emit_uop_cond(u.src[0])})"
  raise NotImplementedError(f"unsupported symbolic UOp condition {u!r}")

def _emit_uop_nat(u: UOp | int) -> str:
  if isinstance(u, int): return str(u)
  while u.op in _TRANSPARENT: u = u.src[0]
  if u.op is Ops.CONST: return str(int(u.arg))
  if u.op is Ops.PARAM and u.arg.slot < 0: return str(u.arg.name)
  if u.op is Ops.ADD:
    a, b = u.src
    if b.op is Ops.CONST and int(b.arg) < 0: return f"({_emit_uop_nat(a)} - {-int(b.arg)})"
    if a.op is Ops.CONST and int(a.arg) < 0: return f"({_emit_uop_nat(b)} - {-int(a.arg)})"
    return f"({_emit_uop_nat(a)} + {_emit_uop_nat(b)})"
  if u.op in (Ops.SUB, Ops.MUL, Ops.DIV, Ops.TRUNCDIV, Ops.MOD, Ops.TRUNCMOD):
    sym = {Ops.SUB: "-", Ops.MUL: "*", Ops.DIV: "/", Ops.TRUNCDIV: "/", Ops.MOD: "%", Ops.TRUNCMOD: "%"}[u.op]
    return f"({_emit_uop_nat(u.src[0])} {sym} {_emit_uop_nat(u.src[1])})"
  if u.op is Ops.WHERE: return f"(if {_emit_uop_cond(u.src[0])} then {_emit_uop_nat(u.src[1])} else {_emit_uop_nat(u.src[2])})"
  if u.op is Ops.AND:
    for x, m in ((u.src[0], u.src[1]), (u.src[1], u.src[0])):
      if m.op is Ops.CONST and int(m.arg) >= 1 and (int(m.arg) & (int(m.arg) + 1)) == 0:
        return f"({_emit_uop_nat(x)} % {int(m.arg) + 1})"
  raise NotImplementedError(f"unsupported symbolic UOp index {u!r}")

def _try_emit_uop_scalar_int(u: UOp) -> str | None:
  while u.op in _TRANSPARENT: u = u.src[0]
  if u.op is Ops.CONST: return f"({int(u.arg)} : Int)"
  if u.op is Ops.PARAM and u.arg.slot < 0: return f"(Int.ofNat {u.arg.name})"
  if u.op in (Ops.ADD, Ops.SUB, Ops.MUL):
    a, b = _try_emit_uop_scalar_int(u.src[0]), _try_emit_uop_scalar_int(u.src[1])
    if a is None or b is None: return None
    return f"({a} {({Ops.ADD: '+', Ops.SUB: '-', Ops.MUL: '*'})[u.op]} {b})"
  if u.op in (Ops.DIV, Ops.TRUNCDIV, Ops.MOD, Ops.TRUNCMOD, Ops.AND):
    try: return f"(Int.ofNat {_emit_uop_nat(u)})"
    except NotImplementedError: return None
  return None

def _try_linear_coord_fn(u: UOp) -> str | None:
  if not tg_dtypes.is_int(u.dtype): return None
  params = [n for n in u.toposort() if n.op is Ops.PARAM]
  if any(n.arg.slot >= 0 for n in params): return None
  if params or not u.shape:
    return None if (se := _try_emit_uop_scalar_int(u)) is None else f"(fun _ => {se})"
  import numpy as np
  memo: dict[UOp, np.ndarray] = {}
  def ev(n: UOp) -> np.ndarray | None:
    if n in memo: return memo[n]
    op, res = n.op, None
    if op in (Ops.DETACH, Ops.CONTIGUOUS_BACKWARD): res = ev(n.src[0])
    elif op is Ops.CAST: res = None if (x := ev(n.src[0])) is None else x.astype(np.int64)
    elif op is Ops.CONST: res = np.full(n.shape, int(n.arg), dtype=np.int64)
    elif op is Ops.RESHAPE: res = None if (x := ev(n.src[0])) is None else x.reshape(n.shape)
    elif op is Ops.EXPAND: res = None if (x := ev(n.src[0])) is None else np.broadcast_to(x, n.shape)
    elif op is Ops.PERMUTE: res = None if (x := ev(n.src[0])) is None else np.transpose(x, n.marg)
    elif op is Ops.PAD and (x := ev(n.src[0])) is not None:
      res = np.pad(x, [(int(p[0]), int(od) - int(p[0]) - int(sd)) for p, sd, od in zip(n.marg, n.src[0].shape, n.shape)], mode="constant")
    elif op is Ops.SHRINK: res = None if (x := ev(n.src[0])) is None else x[tuple(slice(s, e) for s, e in n.marg)]
    elif op in (Ops.ADD, Ops.SUB, Ops.MUL) and (a := ev(n.src[0])) is not None and (b := ev(n.src[1])) is not None:
      res = a + b if op is Ops.ADD else (a - b if op is Ops.SUB else a * b)
    elif op is Ops.NEG: res = None if (x := ev(n.src[0])) is None else (-x)
    elif op is Ops.REDUCE and n.arg[0] is Ops.ADD: res = None if (x := ev(n.src[0])) is None else x.sum(axis=tuple(range(n.arg[1])), dtype=np.int64)
    if res is not None: memo[n] = res
    return res
  if (arr := ev(u)) is None: return None
  shape = tuple(int(d) for d in u.shape)
  base = int(arr[(0,) * len(shape)])
  weights = [0 if dim <= 1 else int(arr[tuple(int(i == ax) for i in range(len(shape)))]) - base for ax, dim in enumerate(shape)]
  grid = np.indices(shape, dtype=np.int64)
  pred = np.full(shape, base, dtype=np.int64)
  for ax, w in enumerate(weights):
    if w: pred = pred + w * grid[ax]
  if not np.array_equal(arr, pred): return None
  terms = [f"(cs.getD {ax} 0 : Int)" if w == 1 else (f"(-(cs.getD {ax} 0 : Int))" if w == -1 else f"({w} * (cs.getD {ax} 0 : Int))")
           for ax, w in enumerate(weights) if w]
  if base != 0 or not terms: terms.append(f"({base} : Int)")
  return f"(fun cs => {' + '.join(terms)})"

def emit_raw_tensor(u: UOp) -> tuple[list[str], str]:
  lets: list[str] = []
  names: dict[UOp, str] = {}

  def go(n: UOp) -> str:
    if n in names: return names[n]
    op = n.op
    if op in (Ops.DETACH, Ops.CONTIGUOUS_BACKWARD) or (op is Ops.CAST and tg_dtypes.is_float(n.dtype) and tg_dtypes.is_float(n.src[0].dtype)):
      names[n] = go(n.src[0]); return names[n]
    if op is Ops.PARAM: expr = f"RawTensor.param {int(n.arg.slot)} {_lean_list(n.shape)}"
    elif op is Ops.CONST: expr = f"RawTensor.constR {_lean_float(float(n.arg))} {_lean_list(n.shape)}"
    elif op is Ops.RESHAPE: expr = f"RawTensor.reshape {go(n.src[0])} {_lean_list(n.src[0].shape)} {_lean_list(n.shape)}"
    elif op is Ops.PERMUTE:
      inv = [0] * len(n.marg)
      for out_ax, in_ax in enumerate(n.marg): inv[in_ax] = out_ax
      expr = f"RawTensor.permute {go(n.src[0])} {_lean_list(inv)}"
    elif op is Ops.EXPAND: expr = f"RawTensor.expand {go(n.src[0])} {_lean_list(n.src[0].shape)}"
    elif op is Ops.PAD:
      expr = f"RawTensor.pad {go(n.src[0])} {_lean_list(p[0] for p in n.marg)} {_lean_list(p[1] for p in n.marg)} {_lean_list(n.src[0].shape)} zero"
    elif op is Ops.SHRINK:
      expr = f"RawTensor.shrink {go(n.src[0])} [{', '.join(_emit_uop_nat(s[0]) for s in n.marg)}]"
    elif op is Ops.STACK:
      pcs = [f"(RawTensor.reshape {go(s)} {_lean_list(s.shape)} {_lean_list((1, *s.shape))})" for s in n.src]
      expr = pcs[0]
      for idx, pc in enumerate(pcs[1:], 1): expr = f"(RawTensor.cat {expr} {pc} 0 {idx})"
    elif op.name == "FLIP":
      expr = f"RawTensor.flip {go(n.src[0])} [{', '.join('true' if b else 'false' for b in n.marg)}] {_lean_list(n.src[0].shape)}"
    elif op is Ops.WHERE:
      cond, t, f = n.src
      def _emit_where(c: UOp, t_s: str, f_s: str, t_sh, f_sh) -> str:
        while c.op in _TRANSPARENT: c = c.src[0]
        if c.op in (Ops.AND, Ops.MUL): return _emit_where(c.src[0], f"({_emit_where(c.src[1], t_s, f_s, t_sh, f_sh)})", f_s, n.shape, f_sh)
        if c.op is Ops.OR: return _emit_where(c.src[0], t_s, f"({_emit_where(c.src[1], t_s, f_s, t_sh, f_sh)})", t_sh, n.shape)
        if _is_not_xor(c): return _emit_where(c.src[0], f_s, t_s, f_sh, t_sh)
        if c.op in (Ops.CMPNE, Ops.CMPLT, Ops.CMPEQ):
          a, b = c.src
          if c.op is Ops.CMPNE: t_s, f_s, t_sh, f_sh = f_s, t_s, f_sh, t_sh
          is_lt = c.op is Ops.CMPLT
          if (fa := _try_linear_coord_fn(a)) is not None and (fb := _try_linear_coord_fn(b)) is not None:
            t_e = f"(RawTensor.expand {t_s} {_lean_list(t_sh)})" if t_sh != n.shape else t_s
            f_e = f"(RawTensor.expand {f_s} {_lean_list(f_sh)})" if f_sh != n.shape else f_s
            return f"RawTensor.{'whereLt' if is_lt else 'whereEq'} {fa} {fb} {t_e} {f_e}"
          if tg_dtypes.is_float(a.dtype) and tg_dtypes.is_float(b.dtype):
            return (f"RawTensor.{'whereValLt' if is_lt else 'whereValEq'} {go(a)} {go(b)} {t_s} {f_s} "
                    f"{_lean_list(a.shape)} {_lean_list(b.shape)} {_lean_list(t_sh)} {_lean_list(f_sh)}")
        raise NotImplementedError(f"unsupported WHERE condition {c.op.name}")
      if cond.op is Ops.CMPLT and _same_uop(cond.src[0], f) and _same_uop(cond.src[1], t):
        expr = f"RawTensor.binary .max {go(cond.src[0])} {go(cond.src[1])} {_lean_list(cond.src[0].shape)} {_lean_list(cond.src[1].shape)}"
      elif cond.op is Ops.CMPLT and _same_uop(cond.src[0], t) and _same_uop(cond.src[1], f):
        expr = f"RawTensor.binary .min {go(cond.src[0])} {go(cond.src[1])} {_lean_list(cond.src[0].shape)} {_lean_list(cond.src[1].shape)}"
      elif cond.op is Ops.CMPLT and _strip_bcast_view(cond.src[1]).op is Ops.CONST and float(_strip_bcast_view(cond.src[1]).arg) == 0.0 and t.op is Ops.NEG and _same_uop(t.src[0], cond.src[0]) and _same_uop(f, cond.src[0]):
        expr = f"RawTensor.unary .abs {go(cond.src[0])}"
      else:
        expr = _emit_where(cond, go(t), go(f), t.shape, f.shape)
    elif op is Ops.POW and (eu := _strip_bcast_view(n.src[1])).op is Ops.CONST and float(eu.arg) == int(eu.arg) and 1 <= int(eu.arg) <= 8:
      base, sh = go(n.src[0]), _lean_list(n.src[0].shape)
      expr = base
      for _ in range(int(eu.arg) - 1): expr = f"(RawTensor.binary .mul {expr} {base} {sh} {sh})"
    elif op in _TG_UNARY: expr = f"RawTensor.unary .{_TG_UNARY[op]} {go(n.src[0])}"
    elif op in _TG_BINARY: expr = f"RawTensor.binary .{_TG_BINARY[op]} {go(n.src[0])} {go(n.src[1])} {_lean_list(n.src[0].shape)} {_lean_list(n.src[1].shape)}"
    elif op is Ops.REDUCE and n.arg[0] in (Ops.ADD, Ops.MAX):
      rop = "add" if n.arg[0] is Ops.ADD else "max"
      expr = go(n.src[0])
      for ax in range(n.arg[1]): expr = f"(RawTensor.reduce .{rop} {expr} 0 {int(n.src[0].shape[ax])} false)"
    else: raise NotImplementedError(f"unsupported raw tinygrad UOp {op.name}")
    nm = f"t{len(lets)}"
    lets.append(f"  let {nm} : RawTensor R := {expr}")
    names[n] = nm
    return nm

  return lets, go(u)


# **** 3. Side B: Raw Stage-4 `KernelProgram` -> Lean `MultiWrites` ****

_VAL_BIN_NAT = {"add": "+", "sub": "-", "mul": "*", "div": "/", "rem": "%"}

def _emit_nat_val(v: Val, grid_rows: int, lvars: dict[int, str], cid_v: str = "cid") -> str:
  rec = lambda x: _emit_nat_val(x, grid_rows, lvars, cid_v)
  if v.op == "const":
    if v.arg < 0: raise ValueError(f"negative Nat index const {v.arg}")
    return str(int(v.arg))
  if v.op == "special": return cid_v if v.arg == "id" else f"({cid_v} {'/' if v.arg == 'x' else '%'} {grid_rows})"
  if v.op == "index": return lvars[v.arg]
  if v.op == "param": return f"p_{int(v.arg[0])}"
  if v.op in ("sll", "sra") and v.src[1].op == "const":
    return f"({rec(v.src[0])} {'*' if v.op == 'sll' else '/'} {1 << int(v.src[1].arg)})"
  if v.op in _VAL_BIN_NAT: return f"({rec(v.src[0])} {_VAL_BIN_NAT[v.op]} {rec(v.src[1])})"
  if v.op == "and":
    for x, m in ((v.src[0], v.src[1]), (v.src[1], v.src[0])):
      if m.op == "const" and int(m.arg) >= 1 and (int(m.arg) & (int(m.arg) + 1)) == 0:
        return f"({rec(x)} % {int(m.arg) + 1})"
  if v.op in ("slt", "eq", "ne", "and", "or") or (v.op == "xor" and v.src[1].op == "const" and v.src[1].arg == 1):
    return f"(if {_emit_cond_prop(v, grid_rows, lvars, cid_v)} then 1 else 0)"
  if v.op == "clamp": return f"(Nat.max {rec(v.src[1])} (Nat.min {rec(v.src[2])} {rec(v.src[0])}))"
  if v.op == "select": return f"(if {_emit_cond_prop(v.src[0], grid_rows, lvars, cid_v)} then {rec(v.src[1])} else {rec(v.src[2])})"
  raise NotImplementedError(f"unsupported Val op {v.op!r} in Lean Nat emitter")

def _emit_int_val(v: Val, grid_rows: int, lvars: dict[int, str], cid_v: str = "cid") -> str:
  if v.op == "const": return f"({int(v.arg)} : Int)"
  if v.op in ("add", "sub", "mul"):
    return f"({_emit_int_val(v.src[0], grid_rows, lvars, cid_v)} {_VAL_BIN_NAT[v.op]} {_emit_int_val(v.src[1], grid_rows, lvars, cid_v)})"
  return f"(Int.ofNat {_emit_nat_val(v, grid_rows, lvars, cid_v)})"

def _val_has(v: Val, ops: tuple[str, ...]) -> bool:
  return v.op in ops or any(_val_has(s, ops) for s in v.src)

def _subst_val_zero_core_loop(v: Val) -> Val:
  if v.op in ("special", "index"): return Val("const", (), 0, 0, 0)
  if not v.src: return v
  srcs = tuple(_subst_val_zero_core_loop(s) for s in v.src)
  if all(s.op == "const" for s in srcs): return Val("const", (), int(Val(v.op, srcs, v.arg, v.vmin, v.vmax).evaluate({})), 0, 0)
  if v.op == "add":
    if srcs[0].op == "const" and srcs[0].arg == 0: return srcs[1]
    if srcs[1].op == "const" and srcs[1].arg == 0: return srcs[0]
  if v.op == "mul" and any(s.op == "const" and s.arg == 0 for s in srcs): return Val("const", (), 0, 0, 0)
  if v.op in ("div", "rem") and srcs[0].op == "const" and srcs[0].arg == 0: return Val("const", (), 0, 0, 0)
  return Val(v.op, srcs, v.arg, v.vmin, v.vmax)

def _emit_cond_prop(v: Val, grid_rows: int, lvars: dict[int, str], cid_v: str = "cid", *, neg: bool = False) -> str:
  if v.op in ("slt", "eq", "ne"):
    a, b = _emit_nat_val(v.src[0], grid_rows, lvars, cid_v), _emit_nat_val(v.src[1], grid_rows, lvars, cid_v)
    if v.op == "slt": return f"({b} ≤ {a})" if neg else f"({a} < {b})"
    eq = (v.op == "eq") ^ neg
    return f"({a} {'=' if eq else '≠'} {b})"
  if v.op == "xor" and v.src[1].op == "const" and v.src[1].arg == 1:
    return _emit_cond_prop(v.src[0], grid_rows, lvars, cid_v, neg=not neg)
  if v.op in ("and", "or"):
    a, b = _emit_cond_prop(v.src[0], grid_rows, lvars, cid_v, neg=neg), _emit_cond_prop(v.src[1], grid_rows, lvars, cid_v, neg=neg)
    return f"({a} {'∨' if (v.op == 'and') == neg else '∧'} {b})"
  e = _emit_nat_val(v, grid_rows, lvars, cid_v)
  return f"({e} {'=' if neg else '≠'} 0)"

def _eval_val_py(v: Val, cid: int, grid_rows: int, loop_vals: dict[int, int], param_vals: dict[tuple[int, str], int] | None = None) -> int:
  env = {("special", "id"): cid, ("special", "x"): cid // grid_rows, ("special", "y"): cid % grid_rows,
         **{("index", k): lv for k, lv in loop_vals.items()},
         **({("param", pk): pv for pk, pv in param_vals.items()} if param_vals else {})}
  return int(v.evaluate(env))

_LANE_UNARY = {"neg", "exp2", "log2", "exp", "sqrt", "rsqrt", "recip", "silu", "gelu", "sigmoid", "tanh", "abs"}
_LANE_BINARY = {"add", "sub", "mul", "max", "min"}

def _emit_lane_int_expr(expr: lr.LaneExpr, r_var: str, c_var: str, sargs: list[str | None] | None = None) -> str | None:
  match expr:
    case lr.LConst(v, dt) if tg_dtypes.is_int(dt): return f"({int(v)} : Int)"
    case lr.LParam(slot) if sargs and slot < len(sargs) and sargs[slot] is not None: return sargs[slot]
    case lr.LSf("lane_row", _): return f"(Int.ofNat {r_var})"
    case lr.LSf("lane_col", _): return f"(Int.ofNat {c_var})"
    case lr.LBinary(op, a, b) if op in ("add", "sub", "mul"):
      ea, eb = _emit_lane_int_expr(a, r_var, c_var, sargs), _emit_lane_int_expr(b, r_var, c_var, sargs)
      return None if ea is None or eb is None else f"({ea} {_VAL_BIN_NAT[op]} {eb})"
    case _: return None

def _emit_lane_cond(cond: lr.LaneExpr, args: list[str], rv: str, cv: str, sargs=None, cargs=None) -> str:
  rec = lambda c: _emit_lane_cond(c, args, rv, cv, sargs, cargs)
  match cond:
    case lr.LParam(slot) if cargs and slot < len(cargs) and cargs[slot] is not None: return cargs[slot]
    case lr.LUnary("not", x): return f"(!{rec(x)})"
    case lr.LBinary("and" | "or" as op, a, b): return f"({rec(a)} {'&&' if op == 'and' else '||'} {rec(b)})"
    case lr.LBinary("ne" | "eq" as op, lr.LParam(slot), lr.LConst(0, _)) | lr.LBinary("ne" | "eq" as op, lr.LConst(0, _), lr.LParam(slot)) if cargs and slot < len(cargs) and cargs[slot] is not None:
      return cargs[slot] if op == "ne" else f"(!{cargs[slot]})"
    case lr.LBinary(op, a, b) if op in ("lt", "eq", "ne"):
      if (ia := _emit_lane_int_expr(a, rv, cv, sargs)) is not None and (ib := _emit_lane_int_expr(b, rv, cv, sargs)) is not None:
        return f"(decide ({ia} {({'lt': '<', 'eq': '=', 'ne': '≠'})[op]} {ib}))"
      fa, fb = _emit_lane_expr(a, args, rv, cv, sargs, cargs), _emit_lane_expr(b, args, rv, cv, sargs, cargs)
      return f"(!(BHField.eq {fa} {fb}))" if op == "ne" else f"(BHField.{op} {fa} {fb})"
    case _: raise NotImplementedError(f"unsupported LaneExpr condition {cond!r}")

def _emit_lane_expr(expr: lr.LaneExpr, args: list[str], rv: str, cv: str, sargs=None, cargs=None) -> str:
  rec = lambda e: _emit_lane_expr(e, args, rv, cv, sargs, cargs)
  match expr:
    case lr.LConst(v, _): return _lean_float(float(v))
    case lr.LParam(slot): return args[slot]
    case lr.LUnary(op, x):
      base = op[:-5] if op.endswith("_fast") else op
      if base in ("round_bf16", "stoch_round"): return rec(x)
      if base == "log": return f"(mul (log2 {rec(x)}) ln2)"
      if base in _LANE_UNARY: return f"({base} {rec(x)})"
      raise NotImplementedError(f"unsupported LaneExpr unary {op!r}")
    case lr.LBinary(op, a, b) if op in _LANE_BINARY: return f"({op} {rec(a)} {rec(b)})"
    case lr.LWhere(cond, t, f): return f"(if {_emit_lane_cond(cond, args, rv, cv, sargs, cargs)} then {rec(t)} else {rec(f)})"
    case lr.LCast(x, dt, False) if tg_dtypes.is_float(dt): return rec(x)
    case lr.LSf("abs", xs): return f"(abs {rec(xs[0])})"
    case lr.LSf("lane_row", _): return f"(ofRat (Int.ofNat {rv}) 1)"
    case lr.LSf("lane_col", _): return f"(ofRat (Int.ofNat {cv}) 1)"
    case _: raise NotImplementedError(f"unsupported LaneExpr node {expr!r}")

def _split_regions(ops: tuple[Op, ...]):
  idx, branches = ProgramIndex(ops), {o.arg.opener: i for i, o in enumerate(ops) if o.kind == "ELSE"}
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
      else: items.append(("OP", o)); i += 1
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
  if len(vals) >= 2 and (step := vals[1] - vals[0]) >= 0 and all(vals[i] == vals[0] + step * i for i in range(len(vals))):
    return f"({var} + {vals[0]})" if step == 1 else (f"({var} * {step} + {vals[0]})" if vals[0] else f"({var} * {step})")
  res = str(default)
  for i in range(len(vals) - 1, -1, -1): res = f"(if {var} = {i} then {vals[i]} else {res})"
  return res

def _param_sig(params: tuple[tuple[str, int, int], ...]) -> dict[str, str]:
  if not params: return {"binders": "", "hyps": "", "args": "", "hyp_args": ""}
  hyps, hyp_args = [], []
  for i, (_, lo, hi) in enumerate(params):
    hyps.append(f"(hp_{i} : p_{i} < {int(hi) + 1})"); hyp_args.append(f"hp_{i}")
    if lo > 0: hyps.append(f"(hp_{i}_lo : {int(lo)} ≤ p_{i})"); hyp_args.append(f"hp_{i}_lo")
  return {"binders": " " + " ".join(f"(p_{i} : Nat)" for i in range(len(params))), "hyps": " " + " ".join(hyps),
          "args": " " + " ".join(f"p_{i}" for i in range(len(params))), "hyp_args": " " + " ".join(hyp_args)}

def _infer_closed_form(table: dict[int, tuple[int, int, int, int]], stmts: list[dict[str, Any]],
                       flat_bounds: list[list[int]], cores: int, hit_lo: int, hit_hi: int, *, hit_s: str | None = None) -> tuple[str, bool]:
  """Infer a closed-form `WriteWitness` over `[hit_lo, hit_hi)` if possible, else finite lookup table."""
  K, span = len(stmts), hit_hi - hit_lo
  sh = "f" if hit_lo == 0 else f"(f - {hit_lo})"
  hp = f"hit := fun f => {hit_s}, " if hit_s is not None else ""
  if K == 1 and hit_lo == 0 and len(table) == span:
    L, T = int(stmts[0]["local_faces"]), prod(flat_bounds[0]) if flat_bounds[0] else 1
    cands = [
      (f"fun f => (f / {L}) / {T}", f"fun f => (f / {L}) % {T}", f"fun f => f % {L}", lambda f: (0, (f // L) // T, (f // L) % T, f % L)),
      (f"fun f => (f / {L}) % {cores}", f"fun f => (f / {L}) / {cores}", f"fun f => f % {L}", lambda f: (0, (f // L) % cores, (f // L) // cores, f % L)),
    ]
    if span > L * T and (cs := table[L * T][1] - (c0 := table[0][1])) > 0:
      ce = f"fun f => ((f / {L}) / {T}) * {cs} + {c0}" if c0 else f"fun f => ((f / {L}) / {T}) * {cs}"
      cands.append((ce, f"fun f => (f / {L}) % {T}", f"fun f => f % {L}", lambda f, cs=cs, c0=c0: (0, ((f // L) // T) * cs + c0, (f // L) % T, f % L)))
    for cc, ci, cl, fn in cands:
      if all(fn(f) == table[f] for f in range(span)):
        return f"{{ {hp}invStmt := fun _ => 0, invCid := {cc}, invI := {ci}, invLf := {cl} }}", False
  if K >= 2 and len(table) == span and span % K == 0:
    B, L0, T0 = span // K, int(stmts[0]["local_faces"]), prod(flat_bounds[0]) if flat_bounds[0] else 1
    if (all(int(st["local_faces"]) == L0 for st in stmts) and all((prod(fb) if fb else 1) == T0 for fb in flat_bounds)
        and all(((f - hit_lo) // B, (((f - hit_lo) % B) // L0) // T0, (((f - hit_lo) % B) // L0) % T0, ((f - hit_lo) % B) % L0) == table[f]
                for f in range(hit_lo, hit_hi))):
      return (f"{{ {hp}invStmt := fun f => {sh} / {B}, invCid := fun f => (({sh} % {B}) / {L0}) / {T0}, "
              f"invI := fun f => (({sh} % {B}) / {L0}) % {T0}, invLf := fun f => ({sh} % {B}) % {L0} }}"), False
  if K == 2 and hit_lo == 0:
    s0, s1 = sorted(f for f, v in table.items() if v[0] == 0), sorted(f for f, v in table.items() if v[0] == 1)
    if s0 == list(range(len(s0))) and s1 == list(range(len(s0), span)):
      sp = len(s0)
      L0, L1 = int(stmts[0]["local_faces"]), int(stmts[1]["local_faces"])
      T0, T1 = (prod(flat_bounds[0]) if flat_bounds[0] else 1), (prod(flat_bounds[1]) if flat_bounds[1] else 1)
      if (all((0, (f // L0) // T0, (f // L0) % T0, f % L0) == table[f] for f in s0)
          and all((1, ((f - sp) // L1) // T1, ((f - sp) // L1) % T1, (f - sp) % L1) == table[f] for f in s1)):
        return (f"{{ {hp}invStmt := fun f => if f < {sp} then 0 else 1, "
                f"invCid := fun f => if f < {sp} then (f / {L0}) / {T0} else ((f - {sp}) / {L1}) / {T1}, "
                f"invI := fun f => if f < {sp} then (f / {L0}) % {T0} else ((f - {sp}) / {L1}) % {T1}, "
                f"invLf := fun f => if f < {sp} then f % {L0} else (f - {sp}) % {L1} }}"), False
  total = max(table) + 1 if table else 0
  cols = [[table[f][k] if f in table else 0 for f in range(total)] for k in range(4)]
  return (f"{{ {hp}invStmt := fun f => {_emit_nat_lookup('f', cols[0])}, invCid := fun f => {_emit_nat_lookup('f', cols[1])}, "
          f"invI := fun f => {_emit_nat_lookup('f', cols[2])}, invLf := fun f => {_emit_nat_lookup('f', cols[3])} }}"), True


def _solve_output_writes(p: KernelProgram, out_idx: int, out_ref: MemRef, stmts: list[dict[str, Any]], *, prefix: str,
                         hints_by_opener: dict[int, Any], two_card: bool = False) -> dict[str, Any]:
  grid_rows, cores, psig, in_slot = p.grid.rows, int(p.cores), _param_sig(p.params), dict(p.updates).get(out_idx)
  env_param = ("(env : TwoCardEnv R) (card : Bool)" if two_card else "(env : Nat → List Nat → R)") + psig["binders"]
  row_subface = out_ref.rows == 16 and all(int(st["dst"].rows) == 1 for st in stmts)
  if row_subface:
    fg = [*out_ref.face_grid[:-2], int(out_ref.face_grid[-2]) * 16, int(out_ref.face_grid[-1])]
    out_layout_str, total_faces = _lean_layout(out_ref, rows=1, face_grid=fg), int(out_ref.faces) * 16
  else:
    out_layout_str, total_faces = _lean_layout(out_ref), int(out_ref.faces)
  writes_name = f"{prefix}Writes"

  def finish(kind: str, trips_fn: str, active_fn: str, lfaces_fn: str, woff_fn: str, wval_fn: str,
             wit_code: str, wit_proof: str, *, outer_loop_var: str | None = None,
             needs_case_split: bool = False, wit_has_params: bool = False) -> dict[str, Any]:
    return {
      "kind": kind, "prefix": prefix, "out_layout": out_layout_str, "out_shape": out_ref.shape,
      "cores": cores, "num_stmts": len(stmts), "trips_fn": trips_fn, "active_fn": active_fn,
      "lfaces_fn": lfaces_fn, "woff_fn": woff_fn, "wval_fn": wval_fn, "wit_code": wit_code,
      "wit_proof": wit_proof, "outer_loop_var": outer_loop_var, "env_param": env_param,
      "two_card": two_card, "needs_case_split": needs_case_split, "total_faces": total_faces,
      "wit_has_params": wit_has_params, "psig": psig, "in_slot": in_slot,
    }

  geom_uses_param = any(_val_has(st["dst"].offset, ("param",)) or any(_val_has(gv, ("param",)) for gv, _ in st["guards"]) for st in stmts)

  # Fast paths: single unguarded non-loop or `g.shard(total_faces)` write
  if len(stmts) == 1 and not stmts[0]["guards"] and len(stmts[0]["loops"]) <= 1 and not geom_uses_param and not row_subface:
    st, lf = stmts[0], int(stmts[0]["local_faces"])
    if not st["loops"] and not two_card and out_ref.space == "DRAM" and cores * lf == total_faces:
      off_e = _emit_nat_val(st["dst"].offset, grid_rows, {}, "cid")
      if cores == 1 and st["dst"].offset.op == "const" and st["dst"].offset.arg == 0 and lf == total_faces:
        wit = "{ invCid := fun _ => 0, invI := fun _ => 0, invLf := fun f => f }"
      elif st["dst"].offset.op == "special" and st["dst"].offset.arg == "id" and lf == 1 and cores == total_faces:
        wit = "{ invCid := fun f => f, invI := fun _ => 0, invLf := fun _ => 0 }"
      else:
        wit = f"{{ invCid := fun f => f / {lf}, invI := fun _ => 0, invLf := fun f => f % {lf} }}"
      proof = (f"  constructor\n"
               f"  · intro f hf _; refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> (simp [{writes_name}, {prefix}Witness, TileLayout.totalFaces] at hf ⊢; try omega)\n"
               f"  · intro s cid i lf hs hc hi ha hlf; refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> (simp [{writes_name}, {prefix}Witness, TileLayout.totalFaces] at hs hc hi ha hlf ⊢; try omega)")
      return finish("multi", "fun _ _ => 1", "fun _ _ _ => true", f"fun _ => {lf}",
                    f"fun _ cid _ => {off_e}", f"fun _ cid _ lf r c => ({st['val_expr']}) lf r c", wit, proof)
    if st["loops"]:
      (rop, lv_name) = st["loops"][0]
      if isinstance(hint := hints_by_opener.get(rop.id), ShardHint) and prod(hint.dims) == total_faces and lf == 1:
        bound_e = _emit_nat_val(rop.arg.bound, grid_rows, {}, "cid")
        off_e = _emit_nat_val(st["dst"].offset, grid_rows, {rop.arg.opener: lv_name}, "cid")
        wit = f"{{ invCid := shardInvCid {total_faces} {cores}, invI := shardInvI {total_faces} {cores}, invLf := fun _ => 0 }}"
        proof = (f"  apply shard_bijection_valid\n  · simp [{writes_name}]\n  · rfl\n  · intro _ _; rfl\n  · rfl\n"
                 f"  · intro cid; simp [{writes_name}, shardTrips, TileLayout.totalFaces]; try omega\n"
                 f"  · intro cid i; simp [{writes_name}, shardStart, TileLayout.totalFaces]; try omega")
        return finish("multi", f"fun _ cid => {bound_e}", "fun _ _ _ => true", "fun _ => 1",
                      f"fun _ cid {lv_name} => {off_e}", f"fun _ cid {lv_name} lf r c => ({st['val_expr']}) lf r c",
                      wit, proof, outer_loop_var=lv_name)

  stmt_trips, stmt_active, stmt_lfaces, stmt_woff, stmt_wval, flat_bounds, stmt_strides = [], [], [], [], [], [], []
  for st in stmts:
    loops, guards, dst_ref, lf = st["loops"], st["guards"], st["dst"], int(st["local_faces"])
    lbounds = []
    for rop, _ in loops:
      if rop.arg.bound.op != "const": raise NotImplementedError("nested/guarded write loop with non-constant bound in lean_equiv")
      lbounds.append(int(rop.arg.bound.arg))
    flat_bounds.append(lbounds)
    strides, acc = [], 1
    for b in reversed(lbounds): strides.append(acc); acc *= b
    strides.reverse(); stmt_strides.append(strides)
    llets, lmap = [], {}
    for (rop, lv_name), b, stride in zip(loops, lbounds, strides):
      llets.append(f"let {lv_name} := {f'((flat_i / {stride}) % {b})' if stride > 1 else f'(flat_i % {b})'}")
      lmap[rop.arg.opener] = lv_name
    lp = ("; ".join(llets) + "; ") if llets else ""
    stmt_trips.append(str(prod(lbounds) if lbounds else 1))
    stmt_active.append(f"{lp}decide ({' ∧ '.join(_emit_cond_prop(gv, grid_rows, lmap, 'cid', neg=gn) for gv, gn in guards)})" if guards else f"{lp}true")
    stmt_lfaces.append(lf)
    stmt_woff.append(f"{lp}{_emit_nat_val(dst_ref.offset, grid_rows, lmap, 'cid')}")
    stmt_wval.append(f"{lp}({st['val_expr']}) lf r c")

  disp = lambda xs, d: xs[0] if len(xs) == 1 else f"(match s with {' '.join(f'| {i} => {e}' for i, e in enumerate(xs))} | _ => {d})"
  trips_fn, active_fn = f"fun s _ => {disp(stmt_trips, '0')}", f"fun s cid flat_i => {disp(stmt_active, 'false')}"
  lfaces_fn, woff_fn = f"fun s => {_emit_nat_lookup('s', stmt_lfaces, 0)}", f"fun s cid flat_i => {disp(stmt_woff, '0')}"
  wval_fn = f"fun s cid flat_i lf r c => {disp(stmt_wval, '(zero : R)')}"

  # Case A: Param-guarded 2-statement full coverage (e.g. `embed_token`)
  if (geom_uses_param and len(stmts) == 2 and all(not _val_has(st["dst"].offset, ("param",)) for st in stmts)
      and all(len(st["guards"]) == 1 and not _val_has(st["guards"][0][0], ("special", "index")) for st in stmts)):
    g0_prop = _emit_cond_prop(stmts[0]["guards"][0][0], grid_rows, {}, "0", neg=stmts[0]["guards"][0][1])
    L0, T0 = int(stmts[0]["local_faces"]), prod(flat_bounds[0]) if flat_bounds[0] else 1
    if L0 == int(stmts[1]["local_faces"]) and T0 == (prod(flat_bounds[1]) if flat_bounds[1] else 1) and cores * T0 * L0 == total_faces:
      t0 = {
        _eval_val_py(stmts[0]["dst"].offset, cid, grid_rows, {rop.arg.opener: (fi // s) % b for (rop, _), b, s in zip(stmts[0]["loops"], flat_bounds[0], stmt_strides[0])}) + lf: (cid, fi, lf)
        for cid in range(cores) for fi in range(T0) for lf in range(L0)
      }
      if len(t0) == total_faces and all(((f // L0) // T0, (f // L0) % T0, f % L0) == t0[f] for f in range(total_faces)):
        wit = f"{{ invStmt := fun _ => if {g0_prop} then 0 else 1, invCid := fun f => (f / {L0}) / {T0}, invI := fun f => (f / {L0}) % {T0}, invLf := fun f => f % {L0} }}"
        proof = (f"  constructor\n  · intro f hf _\n    by_cases hg : {g0_prop}\n"
                 f"    · simp [{writes_name}, {prefix}Witness, TileLayout.totalFaces, hg] at hf ⊢; repeat apply And.intro; all_goals (first | trivial | rfl | bh_nat)\n"
                 f"    · simp [{writes_name}, {prefix}Witness, TileLayout.totalFaces, hg] at hf ⊢; repeat apply And.intro; all_goals (first | trivial | rfl | bh_nat)\n"
                 f"  · intro s cid i lf hs hc hi ha hlf; match s with\n"
                 f"    | 0 => simp [{writes_name}, {prefix}Witness, TileLayout.totalFaces] at hs hc hi ha hlf ⊢; try simp [ha]; repeat apply And.intro; all_goals (first | trivial | rfl | bh_nat)\n"
                 f"    | 1 => simp [{writes_name}, {prefix}Witness, TileLayout.totalFaces] at hs hc hi ha hlf ⊢; have hng : ¬ {g0_prop} := by omega; try simp [hng]; repeat apply And.intro; all_goals (first | trivial | rfl | bh_nat)\n"
                 f"    | _ + 2 => simp [{writes_name}] at hs; omega")
        return finish("multi", trips_fn, active_fn, lfaces_fn, woff_fn, wval_fn, wit, proof, wit_has_params=True)

  # Case B: Single unguarded parametric partial in-place write (`kv_cache_append`, `moe_add`, ...)
  if geom_uses_param and len(stmts) == 1 and not stmts[0]["guards"] and in_slot is not None:
    st, L, T = stmts[0], int(stmts[0]["local_faces"]), prod(flat_bounds[0]) if flat_bounds[0] else 1
    base0 = _subst_val_zero_core_loop(st["dst"].offset)
    sp0, lv0 = {(i, nm): lo for i, (nm, lo, _) in enumerate(p.params)}, {rop.arg.opener: 0 for rop, _ in st["loops"]}
    f00 = _eval_val_py(st["dst"].offset, 0, grid_rows, lv0, sp0)
    if T > 1:
      lv1 = {rop.arg.opener: (1 // s) % b for (rop, _), b, s in zip(st["loops"], flat_bounds[0], stmt_strides[0])}
      S = (_eval_val_py(st["dst"].offset, 0, grid_rows, lv1, sp0) - f00) // L
    else:
      S = (_eval_val_py(st["dst"].offset, 1, grid_rows, lv0, sp0) - f00) // (T * L) if cores > 1 else 1
    B = cores * T * L * S
    if S >= 1 and B > 0 and total_faces % B == 0:
      outer_s, inner_s = f"({_emit_nat_val(base0, grid_rows, {}, '0')} / {B})", ("0" if S == 1 else f"({_emit_nat_val(base0, grid_rows, {}, '0')} % {S})")
      if S == 1 and base0.op == "mul":
        for x, c in ((base0.src[0], base0.src[1]), (base0.src[1], base0.src[0])):
          if c.op == "const" and int(c.arg) == B: outer_s, inner_s = _emit_nat_val(x, grid_rows, {}, "0"), "0"
      elif base0.op == "add":
        for m, r in ((base0.src[0], base0.src[1]), (base0.src[1], base0.src[0])):
          if m.op == "mul" and m.src[1].op == "const" and int(m.src[1].arg) == B:
            outer_s, inner_s = _emit_nat_val(m.src[0], grid_rows, {}, "0"), _emit_nat_val(r, grid_rows, {}, "0")
      ok_py = all(
        _eval_val_py(st["dst"].offset, cid, grid_rows,
                     {rop.arg.opener: (fi // s) % b for (rop, _), b, s in zip(st["loops"], flat_bounds[0], stmt_strides[0])}, sp)
        == (b0 // B) * B + (cid * T + fi) * L * S + (0 if S == 1 else b0 % S)
        for sk in range(min(3, max((hi - lo + 1 for _, lo, hi in p.params), default=1)))
        for sp in ({(i, nm): min(lo + sk, hi) for i, (nm, lo, hi) in enumerate(p.params)},)
        for b0 in (_eval_val_py(base0, 0, grid_rows, {}, sp),)
        for cid in range(cores) for fi in range(T)
      )
      if ok_py:
        hit_s = f"decide (f / {B} = {outer_s})" if S == 1 else f"decide (f / {B} = {outer_s} ∧ f % {S} = {inner_s})"
        ds = "(f % {0})".format(B) if S == 1 else f"((f % {B}) / {S})"
        inv_c = "0" if cores == 1 else (ds if T * L == 1 else f"({ds} / {T * L})")
        inv_i = "0" if T == 1 else (f"({ds} % {T})" if L == 1 else f"(({ds} / {L}) % {T})")
        inv_l = "0" if L == 1 else f"({ds} % {L})"
        wit = f"{{ hit := fun f => {hit_s}, invStmt := fun _ => 0, invCid := fun f => {inv_c}, invI := fun f => {inv_i}, invLf := fun f => {inv_l} }}"
        proof = (f"  constructor\n"
                 f"  · intro f hf hhit; simp [{writes_name}, {prefix}Witness, TileLayout.totalFaces] at hf hhit ⊢; repeat apply And.intro; all_goals (first | trivial | rfl | bh_nat)\n"
                 f"  · intro s cid i lf hs hc hi ha hlf; simp [{writes_name}, {prefix}Witness, TileLayout.totalFaces] at hs hc hi ha hlf ⊢; repeat apply And.intro; all_goals (first | trivial | rfl | bh_nat)")
        return finish("partial", trips_fn, active_fn, lfaces_fn, woff_fn, wval_fn, wit, proof, wit_has_params=True)

  if geom_uses_param: raise NotImplementedError(f"unsupported param-dependent write pattern for output {out_ref}")

  # Concretely evaluate parameter-free write table to build untrusted inverse witness
  table: dict[int, tuple[int, int, int, int]] = {}
  for s_idx, st in enumerate(stmts):
    lbounds, strides, lf = flat_bounds[s_idx], stmt_strides[s_idx], int(st["local_faces"])
    for cid in range(cores):
      for fi in range(prod(lbounds) if lbounds else 1):
        lvals = {rop.arg.opener: (fi // s) % b for (rop, _), b, s in zip(st["loops"], lbounds, strides)}
        if any((_eval_val_py(gv, cid, grid_rows, lvals) != 0) if gn else (_eval_val_py(gv, cid, grid_rows, lvals) == 0) for gv, gn in st["guards"]):
          continue
        base_f = _eval_val_py(st["dst"].offset, cid, grid_rows, lvals)
        for lfi in range(lf):
          f = base_f + lfi
          if not (0 <= f < total_faces): raise ValueError(f"write face {f} out of bounds [0, {total_faces}) for output {out_ref}")
          if f in table: raise ValueError(f"overlapping writes to output face {f} for output {out_ref}")
          table[f] = (s_idx, cid, fi, lfi)

  dec_proof = (f"  apply validBijection_of_decidable\n"
               f"  · dsimp only [{writes_name}, {prefix}Witness, TileLayout.totalFaces]; rfl\n"
               f"  · dsimp only [{writes_name}, {prefix}Witness, TileLayout.totalFaces]; rfl")

  if len(table) < total_faces and in_slot is not None:
    written = sorted(table)
    hlo, hhi = (written[0], written[-1] + 1) if written else (0, 0)
    contig = written == list(range(hlo, hhi))
    hit_s = f"decide ({hlo} ≤ f ∧ f < {hhi})" if contig else "(" + " || ".join(f"(f == {w})" for w in written) + ")"
    wit, split = _infer_closed_form(table, stmts, flat_bounds, cores, hlo if contig else 0, hhi if contig else total_faces, hit_s=hit_s)
    return finish("partial", trips_fn, active_fn, lfaces_fn, woff_fn, wval_fn, wit, dec_proof, needs_case_split=split)

  if len(table) != total_faces:
    raise ValueError(f"incomplete output coverage for {out_ref}: missing faces {[f for f in range(total_faces) if f not in table][:4]} ({len(table)}/{total_faces})")

  wit, split = _infer_closed_form(table, stmts, flat_bounds, cores, 0, total_faces)
  return finish("multi", trips_fn, active_fn, lfaces_fn, woff_fn, wval_fn, wit, dec_proof, needs_case_split=split)


def _emit_stage4_kernel(p: KernelProgram, *, prefix: str = "kernel", two_card: bool = False) -> dict[str, Any]:
  if p.streams is None: p = (p.trace or p).lower("streams")
  tree, grid_rows, cores = _split_regions(p.ops), p.grid.rows, int(p.cores)
  hints_by_opener, out_ids, scratch_by_id = {h.opener: h for h in p.hints}, {o.id for o in p.outputs}, {s.id: s for s in p.scratch}

  def make_val_env(card_expr: str) -> dict[int, str]:
    e = f"(env {card_expr})" if two_card else "env"
    return {inp.id: f"(readTiledInput {e} {slot} {_lean_layout(inp)} {_lean_list(inp.shape)})" for slot, inp in enumerate(p.inputs)}

  online_sm_hints, gather_defs, gather_emitted = [], [], set()
  writes_by_out: dict[int, list[dict[str, Any]]] = defaultdict(list)

  def slice_expr(m: MemRef, env_map: dict[int, str], lvars: dict[int, str], cid_v: str) -> str:
    base = env_map[m.id]
    if m.row_pitch:
      return f"(sliceTile2D {base} {_emit_nat_val(m.offset, grid_rows, lvars, cid_v)} {int(m.faces) // int(m.tiles[0])} {int(m.row_pitch)})"
    if m.offset.op == "const" and m.offset.arg == 0 and m.pitch == 1: return base
    return f"(sliceTile {base} {_emit_nat_val(m.offset, grid_rows, lvars, cid_v)} {int(m.pitch)})"

  def _emit_gather_helper(o: Op) -> str:
    g: Gather = o.arg
    fn_name = f"{prefix}GatherInv_{o.id}"
    if o.id in gather_emitted: return fn_name
    gather_emitted.add(o.id)
    by_root: dict[int, dict[int, int]] = defaultdict(dict)
    for sc in range(cores):
      if _eval_val_py(g.pred, sc, grid_rows, {}) != 0:
        by_root[_eval_val_py(g.root_xy[0], sc, grid_rows, {}) * grid_rows + _eval_val_py(g.root_xy[1], sc, grid_rows, {})][_eval_val_py(g.at, sc, grid_rows, {})] = sc
    body = "0"
    for rcid, sm in reversed(sorted(by_root.items())):
      body = f"(if rcid = {rcid} then {_emit_nat_lookup('sl', [sm.get(s, 0) for s in range(g.count)])} else {body})"
    rx_e, ry_e, at_e = (_emit_nat_val(v, grid_rows, {}, "sc") for v in (*g.root_xy, g.at))
    pred_e = _emit_cond_prop(g.pred, grid_rows, {}, "sc")
    gather_defs.append(
      f"def {fn_name} (rcid sl : Nat) : Nat := {body}\n\n"
      f"theorem {fn_name}_valid :\n    ({_lean_list(sorted(by_root))}).all (fun rcid => (List.range {int(g.count)}).all (fun sl =>\n"
      f"      let sc := {fn_name} rcid sl\n"
      f"      decide (sc < {cores} ∧ {pred_e} ∧ {rx_e} * {grid_rows} + {ry_e} = rcid ∧ {at_e} = sl))) = true := by decide\n"
    )
    return fn_name

  def _merge_scratch(cur: dict[int, str], dst: MemRef, sfn: str, lvars: dict[int, str], cid_v: str) -> str:
    if dst.id not in scratch_by_id or (dst.offset.op == "const" and dst.offset.arg == 0 and dst.faces == scratch_by_id[dst.id].faces): return sfn
    off_s, prev, nf = _emit_nat_val(dst.offset, grid_rows, lvars, cid_v), cur.get(dst.id, "(fun _ _ _ => (zero : R))"), int(dst.faces)
    cond_s = f"(f_s = {off_s})" if nf == 1 else f"({off_s} ≤ f_s ∧ f_s < {off_s} + {nf})"
    return f"(fun f_s r_s c_s => if decide {cond_s} then ({sfn}) {'0' if nf == 1 else f'(f_s - {off_s})'} r_s c_s else ({prev}) f_s r_s c_s)"

  def walk(nodes, env_map: dict[int, str], lvars: dict[int, str], cid_v: str, card_v: str,
           active_loops: list[tuple[Op, str]], active_guards: list[tuple[Val, bool]],
           *, record_writes: bool = True, stop_at: int | None = None, stop_ref: MemRef | None = None,
           scalar_env: dict[int, str] | None = None, cond_env: dict[int, str] | None = None):
    cur, sc_env, cd_env = dict(env_map), dict(scalar_env or {}), dict(cond_env or {})
    def fwd_meta(sid: int, did: int):
      if sid in sc_env: sc_env[did] = sc_env[sid]
      if sid in cd_env: cd_env[did] = cd_env[sid]
    def rec_write(o: Op, dst: MemRef, val_expr: str):
      if record_writes:
        writes_by_out[dst.id].append({"op": o, "dst": dst, "local_faces": o.src[0].faces, "loops": list(active_loops), "guards": list(active_guards), "val_expr": val_expr})
    def peer_eval(peer_cid: str, peer_card: str, op_id: int, ref: MemRef) -> str:
      val, found = walk(tree, make_val_env(peer_card), lvars, peer_cid, peer_card, [], [], record_writes=False, stop_at=op_id, stop_ref=ref)
      if not found: raise NotImplementedError(f"could not resolve peer value for op #{op_id}")
      return val

    for item in nodes:
      tag = item[0]
      if tag == "OP":
        o: Op = item[1]
        if stop_at is not None and o.id == stop_at:
          assert stop_ref is not None
          return slice_expr(stop_ref, cur, lvars, cid_v), True
        if o.kind == "SYNC" or isinstance(o.arg, Barrier): continue
        if o.kind == "DMA" and isinstance(o.arg, str):
          sfn = slice_expr(o.src[0], cur, lvars, cid_v)
          if o.arg == "write": rec_write(o, o.dst[0], sfn)
          else:
            if o.arg == "l1_copy" and o.dst[0].id in out_ids: rec_write(o, o.dst[0], sfn)
            cur[o.dst[0].id] = _merge_scratch(cur, o.dst[0], sfn, lvars, cid_v)
        elif o.kind == "COMM" and o.arg == "exchange":
          if not two_card: raise NotImplementedError("exchange requires check_2card_equiv_lean (two_card=True)")
          cur[o.dst[0].id] = peer_eval(cid_v, f"(swapCard {card_v})", o.id, o.src[0])
        elif isinstance(o.arg, (Multicast, Send, RemoteRead)):
          coords = o.arg.peer_xy if isinstance(o.arg, RemoteRead) else (o.arg.from_xy if isinstance(o.arg, Send) else o.arg.root_xy)
          if not coords: raise NotImplementedError(f"{type(o.arg).__name__} missing peer coordinates")
          peer_cid = f"({_emit_nat_val(coords[0], grid_rows, lvars, cid_v)} * {grid_rows} + {_emit_nat_val(coords[1], grid_rows, lvars, cid_v)})"
          cur[o.dst[0].id] = slice_expr(o.src[0], cur, lvars, peer_cid) if o.dma else peer_eval(peer_cid, card_v, o.id, o.src[0])
        elif isinstance(o.arg, Gather):
          fn_name, sc_var = _emit_gather_helper(o), f"sc_{o.id}"
          cur[o.dst[0].id] = f"(commGather (fun {sc_var} => {peer_eval(sc_var, card_v, o.id, o.src[0])}) ({fn_name} {cid_v}) {int(o.src[0].faces)})"
        elif isinstance(o.arg, UnpackPlan):
          if not o.src: cur[o.dst[0].id] = f"(fun _ _ _ => ({'one' if o.arg.kind == 'ones' else 'zero'} : R))"
          else:
            sfn = slice_expr(o.src[0], cur, lvars, cid_v)
            cur[o.dst[0].id] = f"(unpackTranspose {sfn})" if o.arg.kind == "transpose" else sfn
            if o.arg.kind != "transpose": fwd_meta(o.src[0].id, o.dst[0].id)
        elif isinstance(o.arg, WidenPlan):
          sfn = slice_expr(o.src[0], cur, lvars, cid_v)
          if o.arg.bcast:
            sfn = f"(sfpuBcast {sfn} {f'(some {int(o.arg.row)})' if o.arg.bcast in (2, 3) else 'none'} {'(some 0)' if o.arg.bcast in (1, 3) else 'none'})"
          cur[o.dst[0].id] = f"(unpackTranspose {sfn})" if o.arg.kind == "transpose" else sfn
          if not o.arg.bcast and o.arg.kind != "transpose": fwd_meta(o.src[0].id, o.dst[0].id)
        elif isinstance(o.arg, ZeroAccPlan):
          cur[o.dst[0].id] = "(fun _ _ _ => (zero : R))"
        elif isinstance(o.arg, MatrixPlan):
          pk, bc, fns = o.arg.kind, int(o.arg.bcast), [slice_expr(x, cur, lvars, cid_v) for x in o.src]
          bcs = lambda fn_s, ref: fn_s if bc == 0 else f"(fpuBcastSrc {fn_s} {int(ref.faces)} {bc})"
          m_ops = {
            "mma": lambda: f"(fpuMma {fns[0]} {fns[1]} {fns[2]} {int(o.src[2].faces)})",
            "add": lambda: f"(fpuAdd {bcs(fns[0], o.src[0])} {fns[1]})",
            "sub": lambda: f"(fpuSub {fns[0]} {bcs(fns[1], o.src[1])})",
            "mul": lambda: f"(fpuMulAcc {fns[0]} {bcs(fns[1], o.src[1])} {fns[2]})",
            "gmpool": lambda: f"(sfpuColReduce .max 16 {fns[2]})",
            "sum_rows": lambda: f"(sfpuColReduce .add 16 {fns[2]})",
          }
          if pk not in m_ops: raise NotImplementedError(f"unsupported FPU kind {pk!r}")
          cur[o.dst[0].id] = m_ops[pk]()
        elif isinstance(o.arg, SfpuPlan):
          if o.arg.scalar is not None:
            iv = _emit_int_val(o.arg.scalar, grid_rows, lvars, cid_v)
            sc_env[o.dst[0].id], cur[o.dst[0].id] = iv, f"(fun _ _ _ => ofRat {iv} 1)"
          elif o.arg.kind == "copy":
            cur[o.dst[0].id] = slice_expr(o.src[0], cur, lvars, cid_v); fwd_meta(o.src[0].id, o.dst[0].id)
          elif o.arg.kind == "zero":
            for dst in o.dst: cur[dst.id] = "(fun _ _ _ => (zero : R))"
          elif o.arg.kind == "stack":
            cur[o.dst[0].id] = f"(sfpuStack [{', '.join(slice_expr(x, cur, lvars, cid_v) for x in o.src)}] {int(o.src[0].faces)})"
          elif o.arg.bcast is not None:
            ro = "none" if o.arg.bcast.row is None else f"(some {int(o.arg.bcast.row)})"
            co = "none" if o.arg.bcast.col is None else f"(some {int(o.arg.bcast.col)})"
            cur[o.dst[0].id] = f"(sfpuBcast {slice_expr(o.src[0], cur, lvars, cid_v)} {ro} {co})"
            if o.src[0].id in sc_env: sc_env[o.dst[0].id] = sc_env[o.src[0].id]
          elif (sh := o.arg.shuffle) is not None:
            sfn = slice_expr(o.src[0], cur, lvars, cid_v)
            by_s = f"({int(sh.by)})" if sh.by < 0 else str(int(sh.by))
            sh_ops = {
              "swap_adjacent": f"(sfpuSwapAdjacent {sfn})", "rotate_pairs": f"(sfpuRotatePairs {sfn})",
              "shift_rows": f"(sfpuShiftRows {by_s} {int(o.src[0].rows)} {sfn})", "shift_cols": f"(sfpuShiftCols {by_s} {sfn})",
              "sort_step": f"(sfpuSortStep {int(sh.by)} {int(sh.size)} {'true' if sh.descending else 'false'} {sfn})",
            }
            if sh.kind not in sh_ops: raise NotImplementedError(f"unsupported SFPU shuffle {sh.kind!r}")
            cur[o.dst[0].id] = sh_ops[sh.kind]
          elif o.arg.reduce is not None:
            sfn, rk = slice_expr(o.src[0], cur, lvars, cid_v), o.arg.reduce.kind
            rop = ".max" if "max" in rk else ".add"
            if rk in ("row_sum", "row_max"): cur[o.dst[0].id] = f"(sfpuRowReduce {rop} {sfn})"
            elif rk in ("col_sum", "col_max"): cur[o.dst[0].id] = f"(sfpuColReduce {rop} {int(o.src[0].rows)} {sfn})"
            elif rk in ("sum_all", "max_all"):
              vw = "none" if o.src[0].valid is None else f"(some {int(o.src[0].valid[1])})"
              cur[o.dst[0].id] = f"(sfpuAllReduce {rop} {int(o.src[0].faces)} {vw} {sfn})"
            else: raise NotImplementedError(f"unsupported SFPU reduce {rk!r}")
          elif o.arg.exprs:
            sfns = [(x, slice_expr(x, cur, lvars, cid_v)) for x in o.src]
            sargs, cargs = [sc_env.get(x.id) for x in o.src], [cd_env.get(x.id) for x in o.src]
            for dst, lexpr in zip(o.dst, o.arg.exprs):
              acalls = [f"({fn} {'0' if (x.faces == 1 and dst.faces > 1) else 'f_l'} r_l c_l)" for x, fn in sfns]
              if lexpr.dtype == tg_dtypes.bool:
                cond_s = _emit_lane_cond(lexpr, acalls, "r_l", "c_l", sargs, cargs)
                cd_env[dst.id], cur[dst.id] = cond_s, f"(fun f_l r_l c_l => if {cond_s} then (one : R) else (zero : R))"
              else:
                cur[dst.id] = f"(fun f_l r_l c_l => {_emit_lane_expr(lexpr, acalls, 'r_l', 'c_l', sargs, cargs)})"
          else: raise NotImplementedError(f"unsupported SfpuPlan {o.arg!r}")
        elif isinstance(o.arg, PackPlan):
          sfn, dst, acc_v = slice_expr(o.src[0], cur, lvars, cid_v), o.dst[0], o.arg.accumulate
          if o.arg.mask is not None:
            mh, mw = o.arg.mask; nr, nc = dst.face_grid[-2:]
            sfn = f"(packMask {sfn} {int(nr)} {int(nc)} {int(o.src[0].rows)} {int(mh)} {int(mw)} {_lean_float(o.arg.fill)})"
          if o.arg.relu is True: sfn = f"(packRelu {sfn})"
          elif o.arg.relu: sfn = f"(packReluThresh {sfn} {_lean_float(float(o.arg.relu))})"
          if acc_v is not None and not (acc_v.op == "const" and acc_v.arg == 0):
            prev_slice = slice_expr(dst, {dst.id: cur.get(dst.id, "(fun _ _ _ => (zero : R))")}, lvars, cid_v)
            if acc_v.op == "const": sfn = f"(fun f_a r_a c_a => add (({prev_slice}) f_a r_a c_a) (({sfn}) f_a r_a c_a))"
            else: sfn = f"(fun f_a r_a c_a => if decide {_emit_cond_prop(acc_v, grid_rows, lvars, cid_v)} then add (({prev_slice}) f_a r_a c_a) (({sfn}) f_a r_a c_a) else ({sfn}) f_a r_a c_a)"
          if dst.id in out_ids: rec_write(o, dst, sfn)
          cur[dst.id] = _merge_scratch(cur, dst, sfn, lvars, cid_v)
          if o.arg.mask is None and not o.arg.relu and (acc_v is None or (acc_v.op == "const" and acc_v.arg == 0)):
            fwd_meta(o.src[0].id, dst.id)
        else: raise NotImplementedError(f"unsupported op {o.kind} ({o.arg!r})")
      elif tag == "RANGE":
        _, rop, body, end_op = item
        r = rop.arg
        if r.test is not None or r.scalars: raise NotImplementedError("while_loop / RV32 scalar recurrences need explicit invariant")
        lv_name, inner_lvars = f"i_{rop.id}", {**lvars, r.opener: f"i_{rop.id}"}
        if rop.src:
          nc, bound_e = len(rop.src), _emit_nat_val(r.bound, grid_rows, lvars, cid_v)
          inits = [slice_expr(s, cur, lvars, cid_v) for s in rop.src]
          st_var = f"acc_{rop.id}" if nc == 1 else f"st_{rop.id}"
          inner_env = {**cur, **{d.id: _tuple_proj(st_var, ci, nc) for ci, d in enumerate(rop.dst)}}
          after_env, found = walk(body, inner_env, inner_lvars, cid_v, card_v, active_loops + [(rop, lv_name)], active_guards,
                                  record_writes=record_writes, stop_at=stop_at, stop_ref=stop_ref, scalar_env=sc_env, cond_env=cd_env)
          if found: return after_env, True
          nexts = [slice_expr(s, after_env, inner_lvars, cid_v) for s in end_op.src]
          if nc == 1:
            fold_e = f"(loopFold {inits[0]} (fun {lv_name} {st_var} => {nexts[0]}) {bound_e})"
          else:
            fold_e = f"(loopFold ({', '.join(inits)}) (fun {lv_name} ({st_var} : {' × '.join(['TileFn R'] * nc)}) => ({', '.join(nexts)})) {bound_e})"
          for ci, d in enumerate(end_op.dst): cur[d.id] = _tuple_proj(fold_e, ci, nc)
          if isinstance(lh := hints_by_opener.get(rop.id), LoopHint) and lh.kind == "online_softmax" and nc == 3 and record_writes:
            sc_e = next((slice_expr(b.src[0], after_env, inner_lvars, cid_v) for bi in body if bi[0] == "OP" for b in (bi[1],) if isinstance(b.arg, SfpuPlan) and b.arg.reduce and b.arg.reduce.kind == "row_max"), None)
            v_e = next((slice_expr(b.src[2], after_env, inner_lvars, cid_v) for bi in body if bi[0] == "OP" for b in (bi[1],) if isinstance(b.arg, MatrixPlan) and b.arg.kind == "mma"), None)
            if sc_e and v_e: online_sm_hints.append({"fold_expr": fold_e, "lv_name": lv_name, "bound_expr": bound_e, "sc_expr": sc_e, "v_expr": v_e})
        else:
          acc_sids = {bo.dst[0].id for bi in body if bi[0] == "OP" for bo in (bi[1],)
                      if isinstance(bo.arg, PackPlan) and bo.arg.accumulate is not None and not (bo.arg.accumulate.op == "const" and bo.arg.accumulate.arg == 0) and bo.dst[0].id in scratch_by_id}
          if len(acc_sids) == 1 and stop_at is None:
            sid, av = next(iter(acc_sids)), f"l1acc_{rop.id}"
            after_env, found = walk(body, {**cur, sid: av}, inner_lvars, cid_v, card_v, active_loops + [(rop, lv_name)], active_guards,
                                    record_writes=record_writes, stop_at=stop_at, stop_ref=stop_ref, scalar_env=sc_env, cond_env=cd_env)
            if found: return after_env, True
            cur[sid] = f"(loopFold {cur.get(sid, '(fun _ _ _ => (zero : R))')} (fun {lv_name} {av} => {after_env[sid]}) {_emit_nat_val(r.bound, grid_rows, lvars, cid_v)})"
          else:
            after_env, found = walk(body, cur, inner_lvars, cid_v, card_v, active_loops + [(rop, lv_name)], active_guards,
                                    record_writes=record_writes, stop_at=stop_at, stop_ref=stop_ref, scalar_env=sc_env, cond_env=cd_env)
            if found: return after_env, True
            folded_sids: set[int] = set()
            if r.bound.op == "const":
              n_unroll = int(r.bound.arg)
              for bi in body:
                if bi[0] != "OP": continue
                bo: Op = bi[1]
                if not ((bo.kind == "DMA" and bo.arg == "l1_copy") or isinstance(bo.arg, PackPlan)): continue
                bdst = bo.dst[0]
                if bdst.id not in scratch_by_id or bdst.id in folded_sids: continue
                lf_b = int(bdst.faces)
                if lf_b * n_unroll == int(scratch_by_id[bdst.id].faces) and all(_eval_val_py(bdst.offset, 0, grid_rows, {r.opener: k}) == k * lf_b for k in range(n_unroll)):
                  raw_v = slice_expr(bo.src[0], after_env, inner_lvars, cid_v)
                  cur[bdst.id] = f"(fun f_sf r_sf c_sf => let {lv_name} := {'f_sf' if lf_b == 1 else f'(f_sf / {lf_b})'}; ({raw_v}) {'0' if lf_b == 1 else f'(f_sf % {lf_b})'} r_sf c_sf)"
                  folded_sids.add(bdst.id)
              rem_sids = [sid for sid in scratch_by_id if sid not in folded_sids and sid in after_env and after_env[sid] != cur.get(sid)]
              if rem_sids:
                cur_u = dict(cur)
                for iter_k in range(n_unroll):
                  cur_u, found_u = walk(body, cur_u, {**lvars, r.opener: str(iter_k)}, cid_v, card_v, active_loops, active_guards,
                                        record_writes=False, stop_at=stop_at, stop_ref=stop_ref)
                  if found_u: return cur_u, True
                for sid in rem_sids:
                  if sid in cur_u and cur_u[sid] != cur.get(sid): cur[sid] = cur_u[sid]
      elif tag == "IF":
        _, iop, t_body, e_body, else_op, end_op = item
        pred_v = iop.arg.bound
        cond_prop = _emit_cond_prop(pred_v, grid_rows, lvars, cid_v)
        t_env, tf = walk(t_body, cur, lvars, cid_v, card_v, active_loops, active_guards + [(pred_v, False)],
                         record_writes=record_writes, stop_at=stop_at, stop_ref=stop_ref, scalar_env=sc_env, cond_env=cd_env)
        if tf: return t_env, True
        e_env, ef = walk(e_body, cur, lvars, cid_v, card_v, active_loops, active_guards + [(pred_v, True)],
                         record_writes=record_writes, stop_at=stop_at, stop_ref=stop_ref, scalar_env=sc_env, cond_env=cd_env)
        if ef: return e_env, True
        if end_op.dst:
          for ts, es, jd in zip(else_op.src if else_op.kind == "ELSE" else end_op.src, end_op.src, end_op.dst):
            cur[jd.id] = f"(fun f_i r_i c_i => if decide {cond_prop} then ({slice_expr(ts, t_env, lvars, cid_v)}) f_i r_i c_i else ({slice_expr(es, e_env, lvars, cid_v)}) f_i r_i c_i)"
        for sid in scratch_by_id:
          if t_env.get(sid) != cur.get(sid) or e_env.get(sid) != cur.get(sid):
            cur[sid] = f"(fun f_i r_i c_i => if decide {cond_prop} then ({t_env.get(sid) or '(fun _ _ _ => (zero : R))'}) f_i r_i c_i else ({e_env.get(sid) or '(fun _ _ _ => (zero : R))'}) f_i r_i c_i)"
    return cur, False

  final_env, _ = walk(tree, make_val_env("card"), {}, "cid", "card", [], [])
  out_infos = []
  for out_idx, out_ref in enumerate(p.outputs):
    out_prefix = prefix if len(p.outputs) == 1 else f"{prefix}_o{out_idx}"
    stmts = writes_by_out.get(out_ref.id, [])
    if not stmts and out_ref.space == "L1" and out_ref.id in final_env:
      guards = [] if cores == 1 else [(Val("eq", (Val("special", (), "id", 0, cores - 1), Val("const", (), 0, 0, 0)), None, 0, 1), False)]
      stmts = [{"op": None, "dst": out_ref, "local_faces": out_ref.faces, "loops": [], "guards": guards, "val_expr": final_env[out_ref.id]}]
    if not stmts: raise ValueError(f"kernel produced no writes for output {out_ref}")
    out_infos.append(_solve_output_writes(p, out_idx, out_ref, stmts, prefix=out_prefix, hints_by_opener=hints_by_opener, two_card=two_card))

  return {
    "prefix": prefix, "outputs": out_infos, "gather_defs": gather_defs, "online_sm_hints": online_sm_hints,
    "has_mma": any(isinstance(o.arg, MatrixPlan) and o.arg.kind == "mma" for o in p.ops),
    "k_tiles": next((o.arg.bound.arg for o in p.ops if o.kind == "RANGE" and len(o.src) == 1 and o.arg.bound.op == "const"), None),
    "two_card": two_card, "psig": _param_sig(p.params),
  }


def _emit_output_defs(oinfo: dict[str, Any]) -> str:
  px, ep, psig = oinfo["prefix"], oinfo["env_param"], oinfo["psig"]
  ep_args = ("env card" if oinfo["two_card"] else "env") + psig["args"]
  wit_binders = psig["binders"] if oinfo["wit_has_params"] else ""
  wit_app = f"({px}Witness{psig['args']})" if oinfo["wit_has_params"] else f"{px}Witness"
  valid_hyps = psig["hyps"] if oinfo["wit_has_params"] else ""
  return (
    f"def {px}Writes {ep} : MultiWrites R :=\n"
    f"  {{ outLayout := {oinfo['out_layout']}, cores := {oinfo['cores']}, numStmts := {oinfo['num_stmts']},\n"
    f"    trips := {oinfo['trips_fn']}, active := {oinfo['active_fn']}, localFaces := {oinfo['lfaces_fn']},\n"
    f"    writeOff := {oinfo['woff_fn']}, writeVal := {oinfo['wval_fn']} }}\n\n"
    f"def {px}Witness{wit_binders} : WriteWitness :=\n  {oinfo['wit_code']}\n\n"
    f"theorem {px}Witness_valid {ep}{valid_hyps} :\n    ValidBijection ({px}Writes {ep_args}) {wit_app} := by\n{oinfo['wit_proof']}\n"
  )


def _emit_kernel_defs(kinfo: dict[str, Any]) -> str:
  return "\n".join([*kinfo["gather_defs"], *(_emit_output_defs(o) for o in kinfo["outputs"])])


# **** 4. Lean Proof File Generators ****

def _wrap_lean_module(section: str, body: str, thm_name: str) -> str:
  return (
    "import Blackhole.Equiv\nopen Blackhole.Equiv BHField\n"
    "set_option linter.unusedSimpArgs false\nset_option linter.unusedVariables false\n\n"
    f"section {section}\nvariable {{R : Type}} [BHField R]\n\n{body}\nend {section}\n\n#print axioms {thm_name}\n"
  )

def _coord_spec(shape) -> tuple[list[str], str, str, str, str]:
  cv = [f"c{i}" for i in range(len(shape))]
  return (cv, " ".join(f"({v} : Nat)" for v in cv),
          " ".join(f"(h{i} : {v} < {int(sz)})" for i, (v, sz) in enumerate(zip(cv, shape))),
          " ".join(f"({v} < {int(sz)}) →" for v, sz in zip(cv, shape)), "[" + ", ".join(cv) + "]")

def _eval_out_call(oinfo: dict[str, Any], env_args: str, coords: str) -> str:
  px, psig = oinfo["prefix"], oinfo["psig"]
  w_args = env_args + psig["args"]
  wit_app = f"({px}Witness{psig['args']})" if oinfo["wit_has_params"] else f"{px}Witness"
  v_args = w_args + (psig["hyp_args"] if oinfo["wit_has_params"] else "")
  if oinfo["kind"] == "partial":
    fb_env = f"({env_args})" if " " in env_args else env_args
    fb = f"(readTiledInput {fb_env} {int(oinfo['in_slot'])} {oinfo['out_layout']} {_lean_list(oinfo['out_shape'])})"
    return f"evalPartialOut ({px}Writes {w_args}) {wit_app} ({px}Witness_valid {v_args}) {fb} {coords}"
  return f"evalMultiOut ({px}Writes {w_args}) {wit_app} ({px}Witness_valid {v_args}) rfl {coords}"

def _build_output_proof_body(kinfo: dict[str, Any], oinfo: dict[str, Any], ref_name: str,
                             coords_list: str, extra_unfolds: list[str] | None = None) -> str:
  px = oinfo["prefix"]
  g_names = [f"{kinfo['prefix']}GatherInv_{line.split('GatherInv_')[1].split()[0]}" for line in kinfo["gather_defs"] if "GatherInv_" in line]
  extra = ", ".join([f"{px}Writes", f"{px}Witness", ref_name, *g_names, *(extra_unfolds or [])])
  lines: list[str] = []
  if kinfo["online_sm_hints"] and oinfo["outer_loop_var"]:
    sm = kinfo["online_sm_hints"][0]
    lv, olv = sm["lv_name"], oinfo["outer_loop_var"]
    sub = lambda s: s.replace("cid", "cid_v").replace(olv, "lv_v")
    lines += [
      f"  dsimp only [{extra}, evalMultiOut, logicalToFace, flatIndex, TileLayout.totalFaces]",
      "  have h_sm_match : ∀ (cid_v lv_v : Nat),",
      f"      {sub(sm['fold_expr'])} = loopFold ((fun _ _ _ => (negInf : R)), (fun _ _ _ => (zero : R)), (fun _ _ _ => (zero : R)))",
      f"        (onlineSoftmaxStepTile (fun {lv} => {sub(sm['sc_expr'])}) (fun {lv} => {sub(sm['v_expr'])})) {sm['bound_expr']} := by",
      "    intro cid_v lv_v; apply loopFold_congr; · rfl",
      "    · intro k st _; first | rfl | (dsimp only [onlineSoftmaxStepTile, sfpuRowReduce, fpuMma]; try (refine Prod.ext ?_ (Prod.ext ?_ ?_) <;> (funext f_l r_l c_l; simp only [Nat.not_lt_of_le (Nat.le_refl 1), ↓reduceIte, exp, BHField.sub, mul_neg, neg_mul]; try bh_close)))",
      "  simp only [h_sm_match]; try rw [loopFold_onlineSoftmaxBlock]; try (rw [mul_comm (recip _)]; rw [loopFold_onlineSoftmaxBlock])",
    ]
  if oinfo["needs_case_split"] and oinfo["total_faces"] <= 64:
    N = oinfo["total_faces"]
    return "\n".join(lines + [
      f"  dsimp only [evalMultiOut, evalPartialOut, {px}Writes, {px}Witness]",
      f"  generalize hf_eq : (logicalToFace {oinfo['out_layout']} {coords_list}).1 = f_idx",
      f"  have hf_lt : f_idx < {N} := by rw [← hf_eq]; simp [logicalToFace, flatIndex]; bh_nat",
      f"  have hf_cases : {' ∨ '.join(f'f_idx = {i}' for i in range(N))} := by omega",
      f"  rcases hf_cases with {' | '.join(['rfl'] * N)}",
      "  all_goals",
      "    simp [logicalToFace, flatIndex] at hf_eq",
      f"    try simp (discharger := decide) only [evalTensor, {ref_name}, bcastCoords, listSet, listInsert, flatIndex_unflatIndex]",
      f"    bh_unfold [{extra}]",
      "    try simp only [loopFold_add_zero, loopFold_add, loopFold_max]",
      "    first | done | bh_close",
    ])
  lines += [
    f"  try simp (discharger := decide) only [evalTensor, {ref_name}, bcastCoords, listSet, listInsert, flatIndex_unflatIndex]",
    f"  bh_unfold [{extra}]",
  ]
  if kinfo["has_mma"] and kinfo["k_tiles"] is not None and kinfo["k_tiles"] > 1:
    kt = int(kinfo["k_tiles"])
    lines.append(f"  try (have htile : ∀ f : Nat → R, sumN {kt * 16} f = sumN {kt} (fun i => sumN 16 (fun j => f (i * 16 + j))) := fun f => sumN_tile {kt} 16 f; simp only [htile])")
  lines.append("  bh_finish")
  return "\n".join(lines)


def build_equiv_lean_source(p: KernelProgram, ref_uops: UOp | tuple[UOp, ...]) -> str:
  kinfo = _emit_stage4_kernel(p, prefix="kernel")
  psig, refs = kinfo["psig"], (ref_uops if isinstance(ref_uops, tuple) else (ref_uops,))
  if len(refs) != len(kinfo["outputs"]): raise ValueError(f"output count mismatch: kernel has {len(kinfo['outputs'])}, ref has {len(refs)}")
  specs, thms, sig_parts, pf_parts = [], [], [], []
  for idx, (oinfo, ruop) in enumerate(zip(kinfo["outputs"], refs)):
    rname, tname = ("refSpec", "kernel_equiv") if len(refs) == 1 else (f"refSpec_{idx}", f"kernel_equiv_{idx}")
    rapp = f"({rname}{psig['args']})" if psig["args"] else rname
    slets, sroot = emit_raw_tensor(ruop)
    specs.append(f"def {rname}{psig['binders']} : RawTensor R :=\n" + "\n".join(slets) + f"\n  {sroot}\n")
    cv, cb, hb, ha, cl = _coord_spec(oinfo["out_shape"])
    lhs = _eval_out_call(oinfo, "env", cl)
    thms.append(f"theorem {tname} (env : Nat → List Nat → R){psig['binders']} {cb}{psig['hyps']} {hb} :\n    {lhs} = evalTensor env {rapp} {cl} := by\n{_build_output_proof_body(kinfo, oinfo, rname, cl)}\n")
    if len(refs) > 1:
      sig_parts.append(f"(∀ (env : Nat → List Nat → R){psig['binders']} {cb}{psig['hyps']}, {ha} {lhs} = evalTensor env {rapp} {cl})")
      args_s = f"env{psig['args']} {' '.join(cv)}{psig['hyp_args']} {' '.join(f'h{i}' for i in range(len(cv)))}"
      pf_parts.append(f"fun {args_s} => {tname} {args_s}")
  if len(refs) > 1: thms.append(f"theorem kernel_equiv :\n    {' ∧ '.join(sig_parts)} :=\n  ⟨{', '.join(pf_parts)}⟩\n")
  return _wrap_lean_module("VerifyObligation", "\n".join([_emit_kernel_defs(kinfo), *specs, *thms]), "kernel_equiv")


def build_2card_equiv_lean_source(p: KernelProgram, ref_uops: tuple[tuple[UOp, ...], tuple[UOp, ...]]) -> str:
  kinfo = _emit_stage4_kernel(p, prefix="kernel", two_card=True)
  psig, refs0, refs1 = kinfo["psig"], ref_uops[0], ref_uops[1]
  if len(refs0) != len(kinfo["outputs"]) or len(refs1) != len(kinfo["outputs"]):
    raise ValueError(f"2-card output count mismatch: kernel has {len(kinfo['outputs'])}, refs have {len(refs0)}/{len(refs1)}")
  specs, thms, sig_parts, pf_parts = [], [], [], []
  for idx, (oinfo, u0, u1) in enumerate(zip(kinfo["outputs"], refs0, refs1)):
    sfx = "" if len(kinfo["outputs"]) == 1 else f"_{idx}"
    cv, cb, hb, ha, cl = _coord_spec(oinfo["out_shape"])
    args_s = f"env{psig['args']} {' '.join(cv)}{psig['hyp_args']} {' '.join(f'h{i}' for i in range(len(cv)))}"
    for card_i, card_b, u in ((0, "false", u0), (1, "true", u1)):
      rn, tn = f"refSpec{card_i}{sfx}", f"card{card_i}_equiv{sfx}"
      rapp = f"({rn}{psig['args']})" if psig["args"] else rn
      slets, sroot = emit_raw_tensor(u)
      specs.append(f"def {rn}{psig['binders']} : RawTensor R :=\n" + "\n".join(slets) + f"\n  {sroot}\n")
      lhs = _eval_out_call(oinfo, f"env {card_b}", cl)
      thms.append(f"theorem {tn} (env : TwoCardEnv R){psig['binders']} {cb}{psig['hyps']} {hb} :\n    {lhs} = evalTensor (flatEnv env) {rapp} {cl} := by\n{_build_output_proof_body(kinfo, oinfo, rn, cl, extra_unfolds=['flatEnv'])}\n")
      sig_parts.append(f"(∀ (env : TwoCardEnv R){psig['binders']} {cb}{psig['hyps']}, {ha} {lhs} = evalTensor (flatEnv env) {rapp} {cl})")
      pf_parts.append(f"fun {args_s} => {tn} {args_s}")
  thms.append(f"theorem kernel_2card_equiv :\n    {' ∧ '.join(sig_parts)} :=\n  ⟨{', '.join(pf_parts)}⟩\n")
  flat_env = f"def flatEnv (env : TwoCardEnv R) (slot : Nat) (coords : List Nat) : R :=\n  if slot < {len(p.inputs)} then env false slot coords else env true (slot - {len(p.inputs)}) coords\n"
  return _wrap_lean_module("Verify2CardObligation", "\n".join([flat_env, _emit_kernel_defs(kinfo), *specs, *thms]), "kernel_2card_equiv")


def _mem_key(x):
  if isinstance(x, Buffer): return ("B", id(x)) if x.mem is None else ("M", id(x.mem.card), x.mem.space, id(x.mem.root), x.mem.addr, x.mem.nbytes)
  return ("M", id(x.card), x.space, id(x.root), x.addr, x.nbytes)

def _extract_queue_steps(q) -> tuple[list[Any], list[dict[str, Any]], int, tuple[int, ...]]:
  ext_map, ext_refs, prod_map, steps = {}, [], {}, []
  def ensure_ext(x, fb):
    if (k := _mem_key(x)) not in ext_map:
      ext_map[k] = len(ext_refs); ext_refs.append(x if isinstance(x, Buffer) else fb)
    return ext_map[k]
  for b in getattr(q, "_inputs", ()):
    if isinstance(b, Buffer): ensure_ext(b, b)
  for op in q.ops:
    if op.kind in ("cpu_call", "timestamp", "signal", "wait"): continue
    if op.kind != "exec": raise NotImplementedError(f"check_queue_equiv_lean only supports `exec` Queue ops, got {op.kind!r}")
    p0 = op.payload[0]
    p = p0 if isinstance(p0, KernelProgram) else q._kernels.get(p0.pid)
    if p is None: raise ValueError(f"Queue op {op.name!r} has no retained KernelProgram")
    if p.streams is None: p = (p.trace or p).lower("streams")
    ins = op.buf_reads or (op.payload[1] if isinstance(p0, KernelProgram) else op.reads)
    outs = op.buf_writes or (op.payload[2] if isinstance(p0, KernelProgram) else op.writes)
    if len(outs) != 1: raise NotImplementedError("check_queue_equiv_lean currently supports single-output kernels")
    wiring = [("kern", *prod_map[k]) if (k := _mem_key(x)) in prod_map else ("ext", ensure_ext(x, ref), ref.shape) for x, ref in zip(ins, p.inputs)]
    out_shape = tuple(p.outputs[0].shape)
    prod_map[_mem_key(outs[0])] = (len(steps), out_shape)
    steps.append({"prog": p, "in_wiring": wiring, "out_shape": out_shape})
  if not steps: raise ValueError("Queue contains no `exec` ops")
  return ext_refs, steps, len(steps) - 1, steps[-1]["out_shape"]


def build_queue_equiv_lean_source(q, ref_uop: UOp) -> str:
  _, steps, last_idx, out_shape = _extract_queue_steps(q)
  defs, unfold_names, has_mma, kts = [], [], False, set()
  for idx, st in enumerate(steps):
    px = f"k{idx}"
    kinfo = _emit_stage4_kernel(st["prog"], prefix=px)
    oinfo = kinfo["outputs"][0]
    has_mma |= kinfo["has_mma"]
    if kinfo["k_tiles"] is not None and kinfo["k_tiles"] > 1: kts.add(int(kinfo["k_tiles"]))
    defs.append(_emit_kernel_defs(kinfo))
    cases = [f"  | {s} => env {sid} coords" if kind == "ext" else f"  | {s} => k{sid}Out env (unflatIndex {_lean_list(sh)} (coords.getD 0 0))"
             for s, (kind, sid, sh) in enumerate(st["in_wiring"])] + ["  | _ => zero"]
    defs.append(f"def {px}Env (env : Nat → List Nat → R) (slot : Nat) (coords : List Nat) : R :=\n  match slot with\n" + "\n".join(cases) +
                f"\n\ndef {px}Out (env : Nat → List Nat → R) (coords : List Nat) : R :=\n  {_eval_out_call(oinfo, f'({px}Env env)', 'coords')}\n")
    unfold_names += [f"{px}Out", f"{px}Env", f"{oinfo['prefix']}Writes", f"{oinfo['prefix']}Witness"]
  slets, sroot = emit_raw_tensor(ref_uop)
  _, cb, hb, _, cl = _coord_spec(out_shape)
  plines = [f"  bh_unfold [{', '.join([*unfold_names, 'refSpec'])}]"]
  if has_mma:
    for kt in sorted(kts):
      plines.append(f"  have htile_{kt} : ∀ f : Nat → R, sumN {kt * 16} f = sumN {kt} (fun i => sumN 16 (fun j => f (i * 16 + j))) := fun f => sumN_tile {kt} 16 f; try simp only [htile_{kt}]")
  plines.append("  first | done | (bh_simp_loops; first | done | bh_close)")
  body = "\n".join([*defs, "def refSpec : RawTensor R :=\n" + "\n".join(slets) + f"\n  {sroot}\n",
                    f"theorem queue_equiv (env : Nat → List Nat → R) {cb} {hb} :\n    k{last_idx}Out env {cl} = evalTensor env refSpec {cl} := by\n" + "\n".join(plines)])
  return _wrap_lean_module("VerifyQueueObligation", body, "queue_equiv")


def build_layers_equiv_lean_source(p: KernelProgram, ref_uop: UOp, *, state_slot: int = 0) -> str:
  kinfo = _emit_stage4_kernel(p, prefix="kernel")
  oinfo = kinfo["outputs"][0]
  out_shape, in_shape = tuple(int(d) for d in oinfo["out_shape"]), tuple(int(d) for d in p.inputs[state_slot].shape)
  if out_shape != in_shape: raise ValueError(f"layer state shape mismatch: input slot {state_slot} has {in_shape}, output has {out_shape}")
  slets, sroot = emit_raw_tensor(ref_uop)
  fvars = [f"c{i}" for i in range(len(out_shape))]
  fvals = "[" + ", ".join(f"{v}.val" for v in fvars) + "]"
  strides, acc = [], 1
  for d in reversed(out_shape): strides.append(acc); acc *= d
  strides.reverse()
  lookup = f"(let idx := coords.getD 0 0; x {' '.join(f'⟨(idx / {st}) % {d}, Nat.mod_lt _ (by decide)⟩' for d, st in zip(out_shape, strides))})"
  body = (
    f"abbrev LayerState (R : Type) := {' → '.join(f'Fin {d}' for d in out_shape)} → R\n"
    f"abbrev LayerWeights (R : Type) := Nat → List Nat → R\n\n"
    f"def layerEnv (w : LayerWeights R) (x : LayerState R) (slot : Nat) (coords : List Nat) : R :=\n  if slot = {state_slot} then {lookup} else w slot coords\n\n"
    f"{_emit_kernel_defs(kinfo)}\ndef refSpec : RawTensor R :=\n" + "\n".join(slets) + f"\n  {sroot}\n\n"
    f"def layerImpl (w : LayerWeights R) (x : LayerState R) : LayerState R :=\n  fun {' '.join(fvars)} => {_eval_out_call(oinfo, '(layerEnv w x)', fvals)}\n\n"
    f"def layerSpec (w : LayerWeights R) (x : LayerState R) : LayerState R :=\n  fun {' '.join(fvars)} => evalTensor (layerEnv w x) refSpec {fvals}\n\n"
    f"theorem layer_equiv (w : LayerWeights R) (x : LayerState R) : layerImpl w x = layerSpec w x := by\n"
    f"  funext {' '.join(fvars)}\n" + "\n".join(f"  have h{i} : {v}.val < {d} := {v}.isLt" for i, (v, d) in enumerate(zip(fvars, out_shape))) +
    f"\n  dsimp only [layerImpl, layerSpec]; generalize layerEnv w x = env\n{_build_output_proof_body(kinfo, oinfo, 'refSpec', fvals)}\n\n"
    f"theorem model_equiv (ws : List (LayerWeights R)) (x : LayerState R) :\n    runLayers layerImpl ws x = runLayers layerSpec ws x :=\n  runLayers_congr layer_equiv ws x"
  )
  return _wrap_lean_module("VerifyLayersObligation", body, "model_equiv")


# **** 5. Lean Proof Runner & Public APIs ****

def run_lean_proof(lean_src: str, *, theorem_name: str = "kernel_equiv", timeout: float = 30.0) -> list[str]:
  env = {**os.environ, "LEAN_PATH": str(_olean_search_dir())}
  with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False) as tf:
    tf.write(lean_src); tmp_path = tf.name
  try: proc = subprocess.run([_lean_bin(), tmp_path], capture_output=True, text=True, env=env, timeout=timeout)
  finally:
    try: os.unlink(tmp_path)
    except OSError: pass
  if proc.returncode != 0: raise ValueError(f"LEAN_EQUIV FAILED:\n{(proc.stderr or proc.stdout or 'lean exited non-zero').strip()}")
  axioms, prefix = None, f"'{theorem_name}' depends on axioms: ["
  for s in (l.strip() for l in proc.stdout.splitlines()):
    if s.startswith(prefix) and s.endswith("]"): axioms = [a.strip() for a in s[len(prefix):-1].split(",") if a.strip()]; break
    if s == f"'{theorem_name}' does not depend on any axioms": axioms = []; break
  if axioms is None: raise ValueError(f"LEAN_EQUIV REJECTED: missing `#print axioms {theorem_name}` confirmation")
  if bad := [a for a in axioms if a not in _ALLOWED_AXIOMS]: raise ValueError(f"LEAN_EQUIV REJECTED: theorem used disallowed axioms {bad}")
  return axioms

def _lower_streams(impl, args, grid, kwargs) -> KernelProgram:
  p = impl if isinstance(impl, KernelProgram) else impl.lower(*args, grid=grid, to="streams", **kwargs)
  return (p.trace or p).lower("streams") if p.streams is None else p

def _call_ref_with_params(ref, sym_inputs: list[Tensor], params: tuple[tuple[str, int, int], ...]):
  if not params: return ref(*sym_inputs)
  sym_p = [(nm, UOp.variable(f"p_{i}", int(lo), int(hi))) for i, (nm, lo, hi) in enumerate(params)]
  sig = inspect.signature(ref)
  if any(pr.kind is inspect.Parameter.VAR_KEYWORD for pr in sig.parameters.values()) or all(nm in sig.parameters for nm, _ in sym_p):
    return ref(*sym_inputs, **{nm: u for nm, u in sym_p})
  return ref(*sym_inputs, *(u for _, u in sym_p))

def _resolve_refs(ref, in_specs, params) -> tuple[Tensor, ...]:
  if isinstance(ref, Tensor): return (ref,)
  if isinstance(ref, tuple) and all(isinstance(t, Tensor) for t in ref): return ref
  if callable(ref):
    res = _call_ref_with_params(ref, [from_spec(b, s) for s, b in enumerate(in_specs)], params)
    return res if isinstance(res, tuple) else (res,)
  raise TypeError(f"unsupported reference type {type(ref).__name__}")

def check_queue_equiv_lean(q, ref, *, timeout: float = 60.0) -> bool:
  ext_refs, _, _, out_shape = _extract_queue_steps(q)
  ref_t = _resolve_refs(ref, ext_refs, ())[0]
  if tuple(ref_t.shape) != tuple(out_shape): raise ValueError(f"DIFFERENT: expected output shape {tuple(ref_t.shape)}, got {tuple(out_shape)}")
  run_lean_proof(build_queue_equiv_lean_source(q, ref_t.uop), theorem_name="queue_equiv", timeout=timeout)
  return True

def check_layers_equiv_lean(layer_impl, layer_ref, *args, state_slot: int = 0, grid=P150, timeout: float = 60.0, **kwargs) -> bool:
  p = _lower_streams(layer_impl, args, grid, kwargs)
  ref_t = _resolve_refs(layer_ref, args or p.inputs, ())[0]
  if tuple(ref_t.shape) != tuple(p.outputs[0].shape): raise ValueError(f"DIFFERENT: expected output shape {tuple(ref_t.shape)}, got {tuple(p.outputs[0].shape)}")
  run_lean_proof(build_layers_equiv_lean_source(p, ref_t.uop, state_slot=state_slot), theorem_name="model_equiv", timeout=timeout)
  return True

def check_2card_equiv_lean(impl, ref, *args, grid=P150, timeout: float = 45.0, **kwargs) -> bool:
  p = _lower_streams(impl, args, grid, kwargs)
  n, n_out, in_specs = len(p.inputs), len(p.outputs), (args or p.inputs)
  sym = [from_spec(b, s) for s, b in enumerate(in_specs)] + [from_spec(b, n + s) for s, b in enumerate(in_specs)]
  out = _call_ref_with_params(ref, sym, p.params) if callable(ref) else ref
  if n_out == 1: r0, r1 = out if isinstance(out, tuple) else (out, out); refs0, refs1 = (r0,), (r1,)
  elif isinstance(out, tuple) and len(out) == 2 and isinstance(out[0], tuple) and isinstance(out[1], tuple): refs0, refs1 = out
  elif isinstance(out, tuple) and len(out) == n_out and all(isinstance(t, Tensor) for t in out): refs0, refs1 = out, out
  else: raise ValueError(f"DIFFERENT: expected {n_out} outputs or (card0_tuple, card1_tuple)")
  for idx, (rt0, rt1, po) in enumerate(zip(refs0, refs1, p.outputs)):
    if tuple(rt0.shape) != tuple(po.shape) or tuple(rt1.shape) != tuple(po.shape):
      raise ValueError(f"DIFFERENT at output {idx}: expected shape {tuple(po.shape)}, got {tuple(rt0.shape)} / {tuple(rt1.shape)}")
  run_lean_proof(build_2card_equiv_lean_source(p, (tuple(t.uop for t in refs0), tuple(t.uop for t in refs1))), theorem_name="kernel_2card_equiv", timeout=timeout)
  return True

def check_equiv_lean(impl, ref, *args, grid=P150, timeout: float = 30.0, **kwargs) -> bool:
  from tinybh.compiler.dsl import BuiltKernel, Kernel
  from tinybh.runtime.graph import CompiledQueue, Queue, jit
  if isinstance(impl, (Queue, CompiledQueue)): return check_queue_equiv_lean(impl, ref, timeout=max(timeout, 60.0))
  if isinstance(impl, jit) and not args and not kwargs and impl.queue is not None: return check_queue_equiv_lean(impl.queue, ref, timeout=max(timeout, 60.0))
  if not isinstance(impl, (KernelProgram, Kernel, BuiltKernel)) and callable(impl):
    return check_queue_equiv_lean(Queue.capture(impl, *args, grid=grid, stage="streams", **kwargs), ref, timeout=max(timeout, 60.0))
  p = _lower_streams(impl, args, grid, kwargs)
  ref_ts = _resolve_refs(ref, args or p.inputs, p.params)
  if len(ref_ts) != len(p.outputs): raise ValueError(f"DIFFERENT: expected {len(ref_ts)} outputs, got {len(p.outputs)}")
  for idx, (rt, po) in enumerate(zip(ref_ts, p.outputs)):
    if tuple(rt.shape) != tuple(po.shape): raise ValueError(f"DIFFERENT at output {idx}: expected shape {tuple(po.shape)}, got {tuple(rt.shape)}")
  run_lean_proof(build_equiv_lean_source(p, tuple(t.uop for t in ref_ts)), theorem_name="kernel_equiv", timeout=timeout)
  return True
