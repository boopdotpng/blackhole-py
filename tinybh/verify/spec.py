"""Export arbitrary tinygrad-style `Tensor` UOp graphs to `Blackhole.Spec.Expr`
and verify Blackhole kernel graphs directly against them in Lean 4.

Python never guesses or summarizes what a spec computes: it serializes the
literal Tensor UOp DAG as `specExpr : Blackhole.Spec.Expr`, serializes the
Blackhole `CALL`/`AFTER` + `Lower.root` program as `candidate : Program`, and
asks Lean to certify `RefinesTensor specExpr width candidate`.
"""
from __future__ import annotations
from fractions import Fraction
import subprocess
from typing import Sequence
from tinybh.dtype import DType, dtypes
from tinybh.ir.ops import Ops, UOp
from tinybh.mixin import SpecContract, SpecIota, SpecTopK
from tinybh.verify.export_lean import DEFAULT_LEAN_DIR, find_lake
from tinybh.verify.gemv import GemvMismatch, UnsupportedGemv, _plan
from tinybh.verify.workload import _pack

class UnsupportedSpec(ValueError):
  """The Tensor spec graph contains an operation not yet modeled in Blackhole.Spec."""

class SpecMismatch(GemvMismatch):
  """Lean refuted refinement between the Tensor spec graph and the Blackhole program."""

_DTYPE_MAP: dict[DType, str] = {
  dtypes.bool: ".bool",
  dtypes.int32: ".int32",
  dtypes.weakint: ".int32",
  dtypes.uint16: ".uint16",
  dtypes.bfloat16: ".bf16",
  dtypes.float16: ".fp16",
  dtypes.float32: ".fp32",
  dtypes.weakfloat: ".fp32",
  dtypes.fp8e4m3: ".fp8e4m3",
  dtypes.fp8e5m2: ".fp8e5m2",
}

_UNARY_MAP: dict[Ops, str] = {
  Ops.NEG: ".neg",
  Ops.RECIP: ".recip",
  Ops.TRUNC: ".trunc",
  Ops.EXP2: ".exp2",
  Ops.LOG2: ".log2",
  Ops.SIN: ".sin",
  Ops.SQRT: ".sqrt",
}

_BINARY_MAP: dict[Ops, str] = {
  Ops.ADD: ".add",
  Ops.MUL: ".mul",
  Ops.MAX: ".max",
  Ops.SUB: ".sub",
  Ops.FDIV: ".div",
  Ops.DIV: ".idiv",
  Ops.TRUNCDIV: ".idiv",
  Ops.MOD: ".mod",
  Ops.TRUNCMOD: ".mod",
  Ops.CMPLT: ".cmplt",
  Ops.CMPEQ: ".cmpeq",
  Ops.CMPNE: ".cmpne",
}

_REDUCE_MAP: dict[Ops, str] = {
  Ops.ADD: ".add",
  Ops.MUL: ".mul",
  Ops.MAX: ".max",
}

def _unwrap(x) -> UOp:
  return x._uop if hasattr(x, "_uop") else x

def _lean_dtype(dt:DType) -> str:
  if dt in _DTYPE_MAP: return _DTYPE_MAP[dt]
  name = getattr(dt, "name", "")
  if name == "bfp4": return ".bfp4"
  if name == "bfp8": return ".bfp8"
  raise UnsupportedSpec(f"unsupported spec dtype {dt}")

def _lean_int(v:int) -> str:
  return f"({v})" if v < 0 else str(v)

def _lean_shape(shape:tuple) -> str:
  for d in shape:
    if type(d) is not int or d < 0: raise UnsupportedSpec(f"symbolic or negative spec dimension {d!r} in {shape}")
  return "[" + ", ".join(str(d) for d in shape) + "]"

def _lean_pairs(pairs:tuple[tuple[int, int], ...]) -> str:
  out = []
  for a, b in pairs:
    if type(a) is not int or type(b) is not int or a < 0 or b < 0:
      raise UnsupportedSpec(f"non-static bounds {(a, b)!r}")
    out.append(f"({a}, {b})")
  return "[" + ", ".join(out) + "]"

def _lean_str(s:str) -> str:
  esc = s.replace("\\", "\\\\").replace('"', '\\"')
  return f'"{esc}"'

def _lean_opt_dtype(dt:DType|None) -> str:
  return "none" if dt is None else f"some {_lean_dtype(dt)}"

def _lean_opt_rat(r:tuple[int, int]|None) -> str:
  if r is None: return "none"
  num, den = r
  if den <= 0: raise UnsupportedSpec(f"invalid rational denominator {den}")
  return f"some (({_lean_int(num)} : Rat) / ({den} : Rat))"

def _lean_contract(c:SpecContract) -> str:
  return (f"{{ storage := {_lean_opt_dtype(c.storage)}, accumulate := {_lean_opt_dtype(c.accumulate)}, "
          f"fullProduct := {'true' if c.full_product else 'false'}, "
          f"maxAbsErr := {_lean_opt_rat(c.max_abs_err)}, maxRelErr := {_lean_opt_rat(c.max_rel_err)} }}")

def export_tensor_expr(spec, inputs:Sequence=()) -> str:
  """Serialize any high-level Tensor/UOp graph as a Lean `Blackhole.Spec.Expr` term
  with `let`-bindings for shared DAG nodes (linear size in DAG node count)."""
  root = _unwrap(spec)
  input_slots: dict[UOp, int] = {}
  for slot, inp in enumerate(inputs):
    u = _unwrap(inp)
    if u in input_slots: raise UnsupportedSpec(f"duplicate input at slot {slot}")
    input_slots[u] = slot

  # Collect DAG nodes in topological order; stop descending into bound inputs.
  order: list[UOp] = []
  seen: set[UOp] = set()
  uses: dict[UOp, int] = {}
  def walk(u:UOp):
    if u in seen:
      uses[u] = uses.get(u, 0) + 1
      return
    seen.add(u)
    uses[u] = 1
    if u not in input_slots:
      children = u.src[1:] if u.op is Ops.CALL else (u.src[:1] if u.op in (Ops.RESHAPE, Ops.PERMUTE, Ops.EXPAND, Ops.PAD, Ops.SHRINK, Ops.REDUCE) else u.src)
      for s in children: walk(s)
    order.append(u)
  walk(root)

  exprs: dict[UOp, str] = {}
  lets: list[tuple[str, str]] = []

  def emit(u:UOp) -> str:
    if u in input_slots:
      return f"(.param {input_slots[u]} {_lean_shape(u.shape)} {_lean_dtype(u.dtype)})"
    if u.op is Ops.PARAM:
      return f"(.param {u.arg.slot} {_lean_shape(u.shape)} {_lean_dtype(u.dtype)})"
    if u.op is Ops.CONST:
      v = u.arg
      if isinstance(v, bool): return f"(.constInt {1 if v else 0} [])"
      if isinstance(v, int): return f"(.constInt {_lean_int(v)} [])"
      if isinstance(v, float):
        if v == 0.0: return "(.constInt 0 [])"
        if v.is_integer(): return f"(.constInt {_lean_int(int(v))} [])"
        frac = Fraction(v).limit_denominator(10**9)
        return f"(.constRat {_lean_int(frac.numerator)} {frac.denominator} [])"
      raise UnsupportedSpec(f"unsupported CONST value {v!r}")
    if u.op is Ops.RESHAPE:
      return f"(.reshape {exprs[u.src[0]]} {_lean_shape(u.shape)})"
    if u.op is Ops.PERMUTE:
      return f"(.permute {exprs[u.src[0]]} [{', '.join(str(a) for a in u.marg)}])"
    if u.op is Ops.EXPAND:
      return f"(.expand {_lean_shape(u.marg)} {exprs[u.src[0]]})"
    if u.op is Ops.PAD:
      return f"(.pad {exprs[u.src[0]]} {_lean_pairs(u.marg)})"
    if u.op is Ops.SHRINK:
      return f"(.shrink {exprs[u.src[0]]} {_lean_pairs(u.marg)})"
    if u.op is Ops.INDEX:
      acc = exprs[u.src[0]]
      axis = 0
      for idx_u in u.src[1:]:
        acc = f"(.index {acc} {axis} {exprs[idx_u]})"
        axis += len(idx_u.shape)
      return acc
    if u.op is Ops.REDUCE:
      rop, num_axes = u.arg
      if rop not in _REDUCE_MAP: raise UnsupportedSpec(f"unsupported reduce op {rop}")
      return f"(.reduce {_REDUCE_MAP[rop]} {num_axes} {exprs[u.src[0]]})"
    if u.op in _UNARY_MAP:
      return f"(.unary {_UNARY_MAP[u.op]} {exprs[u.src[0]]})"
    if u.op in _BINARY_MAP:
      return f"(.binary {_BINARY_MAP[u.op]} {exprs[u.src[0]]} {exprs[u.src[1]]})"
    if u.op is Ops.WHERE:
      return f"(.where_ {exprs[u.src[0]]} {exprs[u.src[1]]} {exprs[u.src[2]]})"
    if u.op is Ops.CAST:
      return f"(.cast {_lean_dtype(u.dtype)} {exprs[u.src[0]]})"
    if u.op in (Ops.DETACH, Ops.CONTIGUOUS_BACKWARD, Ops.STAGE):
      return exprs[u.src[0]]
    if u.op is Ops.CALL and u.body.op is Ops.NATIVE:
      code = u.body.arg.code
      args = u.src[1:]
      if isinstance(code, SpecIota):
        return f"(.iota {code.n} {_lean_int(code.start)} {_lean_int(code.step)})"
      if isinstance(code, SpecTopK):
        return (f"(.topk {code.k} {code.dim} {'true' if code.largest else 'false'} "
                f"{_lean_str(code.ties)} {'true' if code.output == 'indices' else 'false'} {exprs[args[0]]})")
      if isinstance(code, SpecContract):
        return f"(.contract {_lean_str(code.name)} {_lean_contract(code)} {exprs[args[0]]})"
      raise UnsupportedSpec(f"unsupported spec native op {code!r}")
    raise UnsupportedSpec(f"unsupported Tensor spec op {u.op}")

  for u in order:
    term = emit(u)
    if u is not root and uses.get(u, 0) > 1 and u not in input_slots and u.op is not Ops.CONST:
      name = f"n{len(lets)}"
      lets.append((name, term))
      exprs[u] = name
    else:
      exprs[u] = term

  if not lets: return exprs[root]
  prefix = "\n  ".join(f"let {nm} : Expr := {val}" for nm, val in lets)
  return f"\n  {prefix}\n  {exprs[root]}"

def _export_program_graph(output:UOp, *, weights:UOp, x:UOp) -> str:
  """Walk backwards from the Blackhole lazy output across CALL/AFTER launch boundaries."""
  leaves = (Ops.ALLOC, Ops.BUFFER, Ops.PARAM)
  if not (weights is not x and weights.op in leaves and x.op in leaves):
    raise UnsupportedGemv("expected distinct weight and vector inputs")
  used = {weights, x}

  def visit(value:UOp) -> str:
    if not (value.op is Ops.AFTER and len(value.src) == 2): raise UnsupportedGemv("missing producer")
    dest, call = value.src
    if not (call.op is Ops.CALL and call.body.op is Ops.SINK): raise UnsupportedGemv("expected a kernel call")
    args = call.src_without_body
    if not (len(args) in (2, 3) and args[0] is dest and dest.op in leaves and dest not in used):
      raise UnsupportedGemv("unexpected output or alias")
    used.add(dest)
    params = sorted((u for u in call.body.toposort() if u.op is Ops.PARAM), key=lambda u:u.arg.slot)
    if not (len(params) == len(args) and all(a.shape == p.shape and (a.dtype == p.dtype or
            (a.dtype == dtypes.uint16 and p.dtype == dtypes.bfloat16)) for a, p in zip(args, params))):
      raise UnsupportedGemv("argument layout")
    if len(args) == 3:
      if not (args[1] is weights and args[2] is x): raise UnsupportedGemv("projection reads different model inputs")
      return f".projection {_plan(call.body)}"
    return f".pack {_pack(call.body)} ({visit(args[1])})"

  return visit(output)

def export_tensor_verification(spec, output, *, inputs:Sequence, impl_inputs:Sequence|None=None) -> str:
  """Generate a standalone Lean 4 obligation proving that a Blackhole lazy graph
  refines a general tinygrad-style `Tensor` specification."""
  impl_in = tuple(_unwrap(u) for u in (inputs if impl_inputs is None else impl_inputs))
  if len(impl_in) != 2:
    raise UnsupportedGemv(f"current Blackhole kernel extractor supports 2 inputs, got {len(impl_in)}")
  spec_lean = export_tensor_expr(spec, inputs=inputs)
  out_uop = _unwrap(output)
  if out_uop.op is Ops.SINK:
    cand_lean = f".projection {_plan(out_uop)}"
  else:
    cand_lean = _export_program_graph(out_uop, weights=impl_in[0], x=impl_in[1])

  return f"""import Blackhole.Verify.TensorBridge
open Blackhole.Spec Blackhole.Graph Blackhole.GemvCheck Blackhole.Verify.TensorBridge

def specExpr : Expr := {spec_lean}

def candidate : Program := {cand_lean}

theorem checked : ∃ s, analyzeSpec specExpr = some s ∧ RefinesTensor specExpr s.width candidate :=
  verifyTensor specExpr candidate (by decide)
"""

def verify_tensor_spec(spec, output, *, inputs:Sequence, impl_inputs:Sequence|None=None) -> str:
  """Check in Lean 4 that `output` (a Blackhole kernel SINK or lazy CALL/AFTER graph)
  refines the general Tensor-UOp specification `spec`."""
  source = export_tensor_verification(spec, output, inputs=inputs, impl_inputs=impl_inputs)
  lake = find_lake()
  subprocess.run([lake, "build", "Blackhole.Verify.TensorBridge"], cwd=DEFAULT_LEAN_DIR, check=True, stdout=subprocess.DEVNULL)
  result = subprocess.run([lake, "env", "lean", "--stdin"], cwd=DEFAULT_LEAN_DIR, input=source, text=True, capture_output=True)
  if result.returncode:
    message = result.stdout + result.stderr
    if ("Tactic `decide` proved that the proposition" in message or
        "failed to synthesize" in message or
        "False" in message):
      raise SpecMismatch(message.strip())
    raise RuntimeError(message.strip())
  return source
