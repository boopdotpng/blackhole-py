"""Phase 3b: Proof-producing Lean 4 functional equivalence verifier (`check_equiv_lean`).

ZERO trust in Python lifting or tinygrad simplification:
  - Side A: dumps the RAW, un-rewritten tinygrad Tensor DAG straight to Lean `RawTensor`.
  - Side B: dumps the RAW Stage-4 (`streams`) `KernelProgram` straight to Lean `ForwardWrites`.
  - Python only emits untrusted proof hints (write-bijection witness from `ShardHint`/affine guess,
    loop-closing / tiling steps); Lean 4 independently checks EVERY step with zero `sorryAx`.
"""
from __future__ import annotations
import math, os, subprocess, tempfile
from fractions import Fraction
from math import prod
from pathlib import Path
from typing import Any

from tinygrad import Ops, Tensor, UOp
from tinygrad.dtype import dtypes as tg_dtypes
from tinybh.compiler import sfpu as lr
from tinybh.compiler.ir import (
  Barrier, KernelProgram, MemRef, Multicast, Op, ProgramIndex, RemoteRead, Send, ShardHint, Val,
)
from tinybh.compiler.lower import MatrixPlan, PackPlan, SfpuPlan, UnpackPlan, WidenPlan, ZeroAccPlan
from tinybh.runtime.buffer import Buffer
from tinybh.runtime.grid import P150
from tinybh.verify.tg import param as tg_param

_LEAN_DIR = Path(__file__).resolve().parents[2] / "lean"
_EQUIV_OLEAN_DIR = _LEAN_DIR / ".equiv_olean"
_LOG2E = math.log2(math.e)
_LN2 = math.log(2.0)
_ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})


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
  fr = Fraction(float(v)).limit_denominator(10**9)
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
      starts = [s[0] for s in n.marg]
      expr = f"RawTensor.shrink {x} {_lean_nat_list(starts)}"
    elif op.name == "FLIP":
      x = go(n.src[0])
      axes = "[" + ", ".join("true" if b else "false" for b in n.marg) + "]"
      expr = f"RawTensor.flip {x} {axes} {_lean_nat_list(n.src[0].shape)}"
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
      # Tinygrad Ops.REDUCE reduces the leading `n_axes` axes in order 0..n_axes-1.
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


# **** 3. Side B: Raw Stage-4 `KernelProgram` -> Lean `ForwardWrites R` ****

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
  if v.op == "add": return f"({_emit_nat_val(v.src[0], grid_rows, loop_vars, cid_var)} + {_emit_nat_val(v.src[1], grid_rows, loop_vars, cid_var)})"
  if v.op == "sub": return f"({_emit_nat_val(v.src[0], grid_rows, loop_vars, cid_var)} - {_emit_nat_val(v.src[1], grid_rows, loop_vars, cid_var)})"
  if v.op == "mul": return f"({_emit_nat_val(v.src[0], grid_rows, loop_vars, cid_var)} * {_emit_nat_val(v.src[1], grid_rows, loop_vars, cid_var)})"
  if v.op == "div": return f"({_emit_nat_val(v.src[0], grid_rows, loop_vars, cid_var)} / {_emit_nat_val(v.src[1], grid_rows, loop_vars, cid_var)})"
  if v.op == "rem": return f"({_emit_nat_val(v.src[0], grid_rows, loop_vars, cid_var)} % {_emit_nat_val(v.src[1], grid_rows, loop_vars, cid_var)})"
  if v.op == "slt": return f"(if {_emit_nat_val(v.src[0], grid_rows, loop_vars, cid_var)} < {_emit_nat_val(v.src[1], grid_rows, loop_vars, cid_var)} then 1 else 0)"
  if v.op == "eq": return f"(if {_emit_nat_val(v.src[0], grid_rows, loop_vars, cid_var)} = {_emit_nat_val(v.src[1], grid_rows, loop_vars, cid_var)} then 1 else 0)"
  if v.op == "select":
    p_s = _emit_nat_val(v.src[0], grid_rows, loop_vars, cid_var)
    t_s = _emit_nat_val(v.src[1], grid_rows, loop_vars, cid_var)
    f_s = _emit_nat_val(v.src[2], grid_rows, loop_vars, cid_var)
    if v.src[0].op == "slt":
      a = _emit_nat_val(v.src[0].src[0], grid_rows, loop_vars, cid_var)
      b = _emit_nat_val(v.src[0].src[1], grid_rows, loop_vars, cid_var)
      return f"(if {a} < {b} then {t_s} else {f_s})"
    if v.src[0].op == "eq":
      a = _emit_nat_val(v.src[0].src[0], grid_rows, loop_vars, cid_var)
      b = _emit_nat_val(v.src[0].src[1], grid_rows, loop_vars, cid_var)
      return f"(if {a} = {b} then {t_s} else {f_s})"
    return f"(if {p_s} ≠ 0 then {t_s} else {f_s})"
  raise NotImplementedError(f"unsupported Val op {v.op!r} in Lean Nat emitter")

_LANE_UNARY = {
  "neg": "neg", "exp2": "exp2", "log2": "log2", "exp": "exp",
  "sqrt": "sqrt", "rsqrt": "rsqrt", "recip": "recip",
  "silu": "silu", "sigmoid": "sigmoid", "tanh": "tanh", "abs": "abs",
}
_LANE_BINARY = {
  "add": "add", "sub": "sub", "mul": "mul", "max": "max", "min": "min",
}

def _emit_lane_expr(expr: lr.LaneExpr, arg_exprs: list[str], r_var: str, c_var: str) -> str:
  match expr:
    case lr.LConst(v, _): return _lean_float(float(v))
    case lr.LParam(slot): return arg_exprs[slot]
    case lr.LUnary(op, x):
      base = op[:-5] if op.endswith("_fast") else op
      if base in ("round_bf16", "stoch_round"): return _emit_lane_expr(x, arg_exprs, r_var, c_var)
      if base in _LANE_UNARY: return f"({_LANE_UNARY[base]} {_emit_lane_expr(x, arg_exprs, r_var, c_var)})"
      raise NotImplementedError(f"unsupported LaneExpr unary {op!r}")
    case lr.LBinary(op, a, b) if op in _LANE_BINARY:
      return f"({_LANE_BINARY[op]} {_emit_lane_expr(a, arg_exprs, r_var, c_var)} {_emit_lane_expr(b, arg_exprs, r_var, c_var)})"
    case lr.LCast(x, dt, False) if tg_dtypes.is_float(dt):
      return _emit_lane_expr(x, arg_exprs, r_var, c_var)
    case lr.LSf("abs", args):
      return f"(abs {_emit_lane_expr(args[0], arg_exprs, r_var, c_var)})"
    case lr.LSf("lane_row", _): return f"(ofRat {r_var} 1)"
    case lr.LSf("lane_col", _): return f"(ofRat {c_var} 1)"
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

def _emit_stage4_kernel(p: KernelProgram) -> dict[str, Any]:
  """Translate a Stage-4 (`streams`) `KernelProgram` into a Lean `ForwardWrites R` definition
  plus an untrusted write-bijection witness (checked by Lean)."""
  if p.streams is None:
    p = (p.trace or p).lower("streams")
  if len(p.outputs) != 1:
    raise NotImplementedError("lean_equiv currently supports single-output kernels")
  out_ref = p.outputs[0]
  if out_ref.space != "DRAM":
    raise NotImplementedError("lean_equiv currently supports DRAM-output kernels")

  tree = _split_regions(p.ops)
  grid_rows = p.grid.rows
  hints_by_opener = {h.opener: h for h in p.hints}
  val_env: dict[int, str] = {}
  for slot, inp in enumerate(p.inputs):
    val_env[inp.id] = f"(readTiledInput env {slot} {_lean_layout(inp)} {_lean_nat_list(inp.shape)})"

  # Track active peer-evaluated functions for RemoteRead/Multicast/Send
  published_l1: dict[int, str] = {}

  def slice_expr(m: MemRef, env_map: dict[int, str], lvars: dict[int, str], cid_v: str) -> str:
    base = env_map[m.id]
    if m.offset.op == "const" and m.offset.arg == 0 and m.pitch == 1:
      return base
    off = _emit_nat_val(m.offset, grid_rows, lvars, cid_v)
    return f"(sliceTile {base} {off} {int(m.pitch)})"

  write_rec: dict[str, Any] | None = None

  def walk(nodes, env_map: dict[int, str], lvars: dict[int, str], cid_v: str, active_loops: list[tuple[Op, str]]):
    nonlocal write_rec
    cur = dict(env_map)
    for item in nodes:
      tag = item[0]
      if tag == "OP":
        o: Op = item[1]
        if o.kind == "SYNC" or isinstance(o.arg, Barrier):
          if isinstance(o.arg, Barrier):
            for s in o.src:
              if s.id in cur: published_l1[s.id] = cur[s.id]
          continue
        if o.kind == "DMA" and isinstance(o.arg, str):
          if o.arg == "write":
            if write_rec is not None:
              raise NotImplementedError("multiple DRAM writes in one kernel not yet supported in lean_equiv")
            src_fn = slice_expr(o.src[0], cur, lvars, cid_v)
            write_rec = {
              "op": o,
              "dst": o.dst[0],
              "local_faces": o.src[0].faces,
              "loops": list(active_loops),
              "val_expr": src_fn,
            }
          else:
            cur[o.dst[0].id] = slice_expr(o.src[0], cur, lvars, cid_v)
        elif isinstance(o.arg, (Multicast, Send, RemoteRead)):
          if isinstance(o.arg, RemoteRead):
            if not o.arg.peer_xy:
              raise NotImplementedError("RemoteRead missing peer_xy")
            rx = _emit_nat_val(o.arg.peer_xy[0], grid_rows, lvars, cid_v)
            ry = _emit_nat_val(o.arg.peer_xy[1], grid_rows, lvars, cid_v)
            peer_cid = f"({rx} * {grid_rows} + {ry})"
            # Re-evaluate the source value at `peer_cid`!
            peer_env = walk_peer(o.id, o.src[0], peer_cid, lvars)
            cur[o.dst[0].id] = peer_env
          else:
            coords = o.arg.from_xy if isinstance(o.arg, Send) else o.arg.root_xy
            rx = _emit_nat_val(coords[0], grid_rows, lvars, cid_v)
            ry = _emit_nat_val(coords[1], grid_rows, lvars, cid_v)
            peer_cid = f"({rx} * {grid_rows} + {ry})"
            if o.dma:
              cur[o.dst[0].id] = slice_expr(o.src[0], cur, lvars, peer_cid)
            else:
              cur[o.dst[0].id] = walk_peer(o.id, o.src[0], peer_cid, lvars)
        elif isinstance(o.arg, UnpackPlan):
          if not o.src:
            c = "one" if o.arg.kind == "ones" else "zero"
            cur[o.dst[0].id] = f"(fun _ _ _ => ({c} : R))"
          else:
            sfn = slice_expr(o.src[0], cur, lvars, cid_v)
            cur[o.dst[0].id] = f"(unpackTranspose {sfn})" if o.arg.kind == "transpose" else sfn
        elif isinstance(o.arg, WidenPlan):
          sfn = slice_expr(o.src[0], cur, lvars, cid_v)
          if o.arg.bcast:
            row_opt = f"(some {int(o.arg.row)})" if o.arg.bcast in (2, 3) else "none"
            col_opt = "(some 0)" if o.arg.bcast in (1, 3) else "none"
            sfn = f"(sfpuBcast {sfn} {row_opt} {col_opt})"
          cur[o.dst[0].id] = f"(unpackTranspose {sfn})" if o.arg.kind == "transpose" else sfn
        elif isinstance(o.arg, ZeroAccPlan):
          cur[o.dst[0].id] = "(fun _ _ _ => (zero : R))"
        elif isinstance(o.arg, MatrixPlan):
          pk = o.arg.kind
          fns = [slice_expr(x, cur, lvars, cid_v) for x in o.src]
          if pk == "mma":
            cur[o.dst[0].id] = f"(fpuMma {fns[0]} {fns[1]} {fns[2]} {int(o.src[2].faces)})"
          elif pk == "add":
            cur[o.dst[0].id] = f"(fpuAdd {fns[0]} {fns[1]})"
          elif pk == "sub":
            cur[o.dst[0].id] = f"(fpuSub {fns[0]} {fns[1]})"
          elif pk == "mul":
            cur[o.dst[0].id] = f"(fpuMulAcc {fns[0]} {fns[1]} {fns[2]})"
          elif pk == "gmpool":
            cur[o.dst[0].id] = f"(sfpuColReduce .max 16 {fns[2]})"
          elif pk == "sum_rows":
            cur[o.dst[0].id] = f"(sfpuColReduce .add 16 {fns[2]})"
          else:
            raise NotImplementedError(f"unsupported FPU kind {pk!r}")
        elif isinstance(o.arg, SfpuPlan):
          if o.arg.kind == "copy":
            cur[o.dst[0].id] = slice_expr(o.src[0], cur, lvars, cid_v)
          elif o.arg.bcast is not None:
            sfn = slice_expr(o.src[0], cur, lvars, cid_v)
            ro = "none" if o.arg.bcast.row is None else f"(some {int(o.arg.bcast.row)})"
            co = "none" if o.arg.bcast.col is None else f"(some {int(o.arg.bcast.col)})"
            cur[o.dst[0].id] = f"(sfpuBcast {sfn} {ro} {co})"
          elif o.arg.reduce is not None:
            sfn = slice_expr(o.src[0], cur, lvars, cid_v)
            rk = o.arg.reduce.kind
            rop = ".max" if "max" in rk else ".add"
            if rk in ("row_sum", "row_max"):
              cur[o.dst[0].id] = f"(sfpuRowReduce {rop} {sfn})"
            elif rk in ("col_sum", "col_max"):
              cur[o.dst[0].id] = f"(sfpuColReduce {rop} {int(o.src[0].rows)} {sfn})"
            else:
              raise NotImplementedError(f"unsupported SFPU reduce {rk!r}")
          elif o.arg.exprs:
            sfns = [(x, slice_expr(x, cur, lvars, cid_v)) for x in o.src]
            for dst, lexpr in zip(o.dst, o.arg.exprs):
              arg_calls = [f"({fn} {'0' if (x.faces == 1 and dst.faces > 1) else 'f_l'} r_l c_l)" for x, fn in sfns]
              body_s = _emit_lane_expr(lexpr, arg_calls, "r_l", "c_l")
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
          cur[o.dst[0].id] = sfn
        else:
          raise NotImplementedError(f"unsupported op {o.kind} ({o.arg!r})")
      elif tag == "RANGE":
        _, rop, body, end_op = item
        r = rop.arg
        if r.test is not None or r.scalars:
          raise NotImplementedError("while_loop / RV32 scalar recurrences need explicit invariant")
        lv_name = f"i_{rop.id}"
        if rop.src:
          if len(rop.src) != 1:
            raise NotImplementedError("multi-carry loop requires explicit loop invariant")
          init_expr = slice_expr(rop.src[0], cur, lvars, cid_v)
          bound_expr = _emit_nat_val(r.bound, grid_rows, lvars, cid_v)
          acc_var = f"acc_{rop.id}"
          inner_env = dict(cur)
          inner_env[rop.dst[0].id] = acc_var
          inner_lvars = {**lvars, r.opener: lv_name}
          after_env = walk(body, inner_env, inner_lvars, cid_v, active_loops)
          next_expr = slice_expr(end_op.src[0], after_env, inner_lvars, cid_v)
          cur[end_op.dst[0].id] = f"(loopFold {init_expr} (fun {lv_name} {acc_var} => {next_expr}) {bound_expr})"
        else:
          inner_lvars = {**lvars, r.opener: lv_name}
          after_env = walk(body, cur, inner_lvars, cid_v, active_loops + [(rop, lv_name)])
          cur = after_env
      elif tag == "IF":
        raise NotImplementedError("IF control flow in lean_equiv not yet wired")
    return cur

  def walk_peer(stop_op_id: int, ref: MemRef, peer_cid: str, lvars: dict[int, str]) -> str:
    """Re-evaluate the top-level ops up to `stop_op_id` at worker coordinate `peer_cid`."""
    p_env = dict(val_env)
    for item in tree:
      if item[0] != "OP": continue
      o: Op = item[1]
      if o.id == stop_op_id:
        return slice_expr(ref, p_env, lvars, peer_cid)
      if o.kind == "SYNC" or isinstance(o.arg, Barrier): continue
      if o.kind == "DMA" and o.arg == "read":
        p_env[o.dst[0].id] = slice_expr(o.src[0], p_env, lvars, peer_cid)
      elif isinstance(o.arg, (UnpackPlan, WidenPlan, PackPlan)):
        sfn = slice_expr(o.src[0], p_env, lvars, peer_cid)
        if isinstance(o.arg, (UnpackPlan, WidenPlan)) and o.arg.kind == "transpose":
          sfn = f"(unpackTranspose {sfn})"
        p_env[o.dst[0].id] = sfn
      elif isinstance(o.arg, SfpuPlan) and o.arg.exprs:
        sfns = [(x, slice_expr(x, p_env, lvars, peer_cid)) for x in o.src]
        for dst, lexpr in zip(o.dst, o.arg.exprs):
          arg_calls = [f"({fn} {'0' if (x.faces == 1 and dst.faces > 1) else 'f_l'} r_l c_l)" for x, fn in sfns]
          p_env[dst.id] = f"(fun f_l r_l c_l => {_emit_lane_expr(lexpr, arg_calls, 'r_l', 'c_l')})"
    raise NotImplementedError(f"could not resolve peer value for op #{stop_op_id}")

  walk(tree, val_env, {}, "cid", [])
  if write_rec is None:
    raise ValueError("kernel produced no DRAM write")

  loops = write_rec["loops"]
  if len(loops) > 1:
    raise NotImplementedError("nested write loops not yet supported in lean_equiv")

  dst_ref: MemRef = write_rec["dst"]
  local_faces = int(write_rec["local_faces"])
  total_faces = out_ref.faces
  cores = int(p.cores)

  if not loops:
    trips_expr = "fun _ => 1"
    off_expr = _emit_nat_val(dst_ref.offset, grid_rows, {}, "cid")
    val_body = f"fun cid _ lf r c => ({write_rec['val_expr']}) lf r c"
    # Guess untrusted write bijection witness
    if cores == 1 and dst_ref.offset.op == "const" and dst_ref.offset.arg == 0 and local_faces == total_faces:
      wit_code = "{ invCid := fun _ => 0, invI := fun _ => 0, invLf := fun f => f }"
      wit_proof = """  constructor
  · intro f hf; exact ⟨by omega, by omega, by omega, by omega⟩
  · intro cid i lf hc hi hlf; exact ⟨by omega, by omega, by omega, by omega⟩"""
    elif dst_ref.offset.op == "special" and dst_ref.offset.arg == "id" and local_faces == 1 and cores == total_faces:
      wit_code = "{ invCid := fun f => f, invI := fun _ => 0, invLf := fun _ => 0 }"
      wit_proof = """  constructor
  · intro f hf; exact ⟨by omega, by omega, by omega, by omega⟩
  · intro cid i lf hc hi hlf; exact ⟨by omega, by omega, by omega, by omega⟩"""
    elif local_faces > 1 and dst_ref.offset.op == "mul" and cores * local_faces == total_faces:
      wit_code = f"{{ invCid := fun f => f / {local_faces}, invI := fun _ => 0, invLf := fun f => f % {local_faces} }}"
      wit_proof = """  constructor
  · intro f hf; exact ⟨by omega, by omega, by omega, by omega⟩
  · intro cid i lf hc hi hlf; exact ⟨by omega, by omega, by omega, by omega⟩"""
    else:
      wit_code = f"{{ invCid := fun f => f / {local_faces}, invI := fun _ => 0, invLf := fun f => f % {local_faces} }}"
      wit_proof = """  constructor
  · intro f hf; exact ⟨by omega, by omega, by omega, by omega⟩
  · intro cid i lf hc hi hlf; exact ⟨by omega, by omega, by omega, by omega⟩"""
  else:
    rop, lv_name = loops[0]
    hint = hints_by_opener.get(rop.id)
    bound_expr = _emit_nat_val(rop.arg.bound, grid_rows, {}, "cid")
    trips_expr = f"fun cid => {bound_expr}"
    off_expr = _emit_nat_val(dst_ref.offset, grid_rows, {rop.arg.opener: lv_name}, "cid")
    val_body = f"fun cid {lv_name} lf r c => ({write_rec['val_expr']}) lf r c"
    if isinstance(hint, ShardHint) and prod(hint.dims) == total_faces and local_faces == 1:
      wit_code = f"{{ invCid := shardInvCid {total_faces} {cores}, invI := shardInvI {total_faces} {cores}, invLf := fun _ => 0 }}"
      wit_proof = """  apply shard_bijection_valid
  · simp [kernelWrites]
  · rfl
  · intro cid; simp [kernelWrites, shardTrips, TileLayout.totalFaces]; try omega
  · intro cid i; simp [kernelWrites, shardStart, TileLayout.totalFaces]; try omega"""
    else:
      # General affine loop guess (untrusted — Lean checks via `omega`!)
      trips_const = rop.arg.bound.arg if rop.arg.bound.op == "const" else 1
      wit_code = f"{{ invCid := fun f => (f / {local_faces}) / {trips_const}, invI := fun f => (f / {local_faces}) % {trips_const}, invLf := fun f => f % {local_faces} }}"
      wit_proof = """  constructor
  · intro f hf; exact ⟨by omega, by omega, by omega, by omega⟩
  · intro cid i lf hc hi hlf; exact ⟨by omega, by omega, by omega, by omega⟩"""

  return {
    "out_layout": _lean_layout(out_ref),
    "out_shape": out_ref.shape,
    "cores": cores,
    "local_faces": local_faces,
    "trips_expr": trips_expr,
    "off_expr": f"fun cid {loops[0][1] if loops else '_'} => {off_expr}",
    "val_body": val_body,
    "wit_code": wit_code,
    "wit_proof": wit_proof,
    "has_mma": any(isinstance(o.arg, MatrixPlan) and o.arg.kind == "mma" for o in p.ops),
    "k_tiles": next((o.arg.bound.arg for o in p.ops if o.kind == "RANGE" and o.src and o.arg.bound.op == "const"), None),
  }


# **** 4. Lean Proof File Generator & Runner (Zero `sorryAx` Enforced!) ****

def build_equiv_lean_source(p: KernelProgram, ref_uop: UOp) -> str:
  """Generate the complete self-contained `.lean` equivalence obligation for `(p, ref_uop)`."""
  kinfo = _emit_stage4_kernel(p)
  spec_lets, spec_root = emit_raw_tensor(ref_uop)
  out_shape = kinfo["out_shape"]
  coord_vars = [f"c{i}" for i in range(len(out_shape))]
  coord_binders = " ".join(f"({v} : Nat)" for v in coord_vars)
  bound_hyps = " ".join(f"(h{i} : {v} < {int(sz)})" for i, (v, sz) in enumerate(zip(coord_vars, out_shape)))
  coords_list = "[" + ", ".join(coord_vars) + "]"

  # Build clean proof script (untrusted — Lean verifies every single step!)
  proof_lines = [
    "  simp [kernelWrites, kernelWitness, refSpec,",
    "        evalTensor, evalForwardOut, evalUnary, evalBinary, evalLaneMath, evalMathVal,",
    "        readTiledInput, logicalToFace, faceToLogical, flatIndex, unflatIndex, bcastCoords,",
    "        listSet, listInsert, inPadBounds,",
    "        sliceTile, unpackTranspose, fpuMma, fpuAdd, fpuSub, fpuMulAcc,",
    "        sfpuRowReduce, sfpuColReduce, sfpuBcast, packMask, packRelu,",
    "        TileLayout.totalFaces, shardStart, shardInvCid, shardInvI,",
    "        loopFold_fpuMma_zero, loopFold_add_zero, loopFold_add, loopFold_max,",
    "        silu, sigmoid, exp, BHField.sub, BHField.div, rsqrt, relu, BHField.abs, BHField.min,",
    "        zero_add, add_zero, one_mul, mul_one, zero_mul, mul_zero, ofRat_zero, ofRat_one, if_same, mul_neg, neg_mul]",
  ]
  if kinfo["has_mma"] and kinfo["k_tiles"] is not None and kinfo["k_tiles"] > 1:
    k_tiles = int(kinfo["k_tiles"])
    proof_lines.append(f"  have htile : ∀ f : Nat → R, sumN {k_tiles * 16} f = sumN {k_tiles} (fun i => sumN 16 (fun j => f (i * 16 + j))) := fun f => sumN_tile {k_tiles} 16 f")
    proof_lines.append("  try simp only [htile]")
  proof_lines += [
    "  try simp only [loopFold_add_zero, loopFold_add, loopFold_max]",
    "  bh_close",
  ]

  spec_block = "\n".join(spec_lets)
  proof_block = "\n".join(proof_lines)

  return f"""import Blackhole.Equiv
open Blackhole.Equiv BHField
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false

section VerifyObligation
variable {{R : Type}} [BHField R]

def kernelWrites (env : Nat → List Nat → R) : ForwardWrites R :=
  {{ outLayout  := {kinfo['out_layout']}
  , cores      := {kinfo['cores']}
  , trips      := {kinfo['trips_expr']}
  , localFaces := {kinfo['local_faces']}
  , writeOff   := {kinfo['off_expr']}
  , writeVal   := {kinfo['val_body']} }}

def kernelWitness : WriteWitness :=
  {kinfo['wit_code']}

theorem kernelWitness_valid (env : Nat → List Nat → R) :
    ValidWriteBijection (kernelWrites env) kernelWitness := by
{kinfo['wit_proof']}

def refSpec : RawTensor R :=
{spec_block}
  {spec_root}

theorem kernel_equiv (env : Nat → List Nat → R)
    {coord_binders}
    {bound_hyps} :
    evalForwardOut (kernelWrites env) kernelWitness (kernelWitness_valid env) {coords_list} =
    evalTensor env refSpec {coords_list} := by
{proof_block}

end VerifyObligation

#print axioms kernel_equiv
"""


def run_lean_proof(lean_src: str, *, theorem_name: str = "kernel_equiv", timeout: float = 30.0) -> list[str]:
  """Typecheck `lean_src` with Lean 4 against precompiled `Blackhole.Equiv` `.olean`s.
  Raises `ValueError` if typechecking fails or if any disallowed axiom (e.g. `sorryAx`) is used."""
  if not (_EQUIV_OLEAN_DIR / "Blackhole" / "Equiv.olean").is_file():
    raise FileNotFoundError(f"Precompiled Blackhole.Equiv.olean not found in {_EQUIV_OLEAN_DIR}")
  env = dict(os.environ)
  env["LEAN_PATH"] = str(_EQUIV_OLEAN_DIR)
  with tempfile.NamedTemporaryFile("w", suffix=".lean", delete=False) as tf:
    tf.write(lean_src)
    tmp_path = tf.name
  try:
    proc = subprocess.run(["lean", tmp_path], capture_output=True, text=True, env=env, timeout=timeout)
  finally:
    try: os.unlink(tmp_path)
    except OSError: pass
  if proc.returncode != 0:
    msg = (proc.stderr or proc.stdout or "lean exited non-zero").strip()
    raise ValueError(f"LEAN_EQUIV FAILED:\n{msg}")
  # Parse `#print axioms <theorem_name>` output and reject `sorryAx` or any custom axiom
  axioms: list[str] = []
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
  bad = [a for a in axioms if a not in _ALLOWED_AXIOMS]
  if bad:
    raise ValueError(f"LEAN_EQUIV REJECTED: theorem used disallowed axioms {bad}")
  return axioms


def check_equiv_lean(impl, ref, *args, grid=P150, **kwargs) -> bool:
  """Prove functional math equivalence between a Stage-4 Blackhole kernel and a raw tinygrad `Tensor` spec in Lean 4."""
  p = impl if isinstance(impl, KernelProgram) else impl.lower(*args, grid=grid, to="streams", **kwargs)
  if p.streams is None:
    p = (p.trace or p).lower("streams")
  if isinstance(ref, Tensor):
    ref_t = ref
  elif callable(ref):
    sym = [tg_param(s, b.shape, b.dtype) for s, b in enumerate(args)] if args else [
      tg_param(s, x.shape, x.dtype) for s, x in enumerate(p.inputs)
    ]
    ref_t = ref(*sym)
  else:
    raise TypeError(f"unsupported reference type {type(ref).__name__}")
  if tuple(ref_t.shape) != tuple(p.outputs[0].shape):
    raise ValueError(f"DIFFERENT: expected output shape {tuple(ref_t.shape)}, got {tuple(p.outputs[0].shape)}")
  src = build_equiv_lean_source(p, ref_t.uop)
  run_lean_proof(src)
  return True
