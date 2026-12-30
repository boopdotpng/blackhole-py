"""Export the value operations of Stage 4 as Lean terms, never a guessed value function.

Only the inverse write map is a hint: a Lean proof must validate it for every output.
"""
from __future__ import annotations
import math, struct
from functools import reduce
from math import prod

from tinygrad.dtype import dtypes
from tinybh.compiler import sfpu as lr
from tinybh.compiler.ir import Barrier, Gather, KernelProgram, MemRef, Multicast, ProgramIndex, RemoteRead, Send, ShardHint
from tinybh.compiler.lower import MatrixPlan, PackPlan, SfpuPlan, UnpackPlan, WidenPlan, ZeroAccPlan


def _literal(v) -> str:
  if v == -math.inf: return "negInf"
  if not math.isfinite(v): raise NotImplementedError(f"nonfinite constant {v}")
  # The ideal model starts with the encoded FP32 value, including subnormals.
  n, d = struct.unpack("<f", struct.pack("<f", v))[0].as_integer_ratio()
  if d == 1 and abs(n) <= 1: return {0: "zero", 1: "one", -1: "(neg one)"}[n]
  return f"(neg (ofRat {-n} {d}))" if n < 0 else f"(ofRat {n} {d})"


def _list(xs): return "[" + ", ".join(map(str, xs)) + "]"
def _opt(x): return "none" if x is None else f"(some {x})"


def _idx(v):
  if v.op == "param": return f"(.const p{v.arg[0]})"
  if v.op == "special": return {"x": ".coreX", "y": ".coreY", "id": ".id"}[v.arg]
  if v.op == "index": return f"(.index {v.arg})"
  if v.vmin < 0 or v.vmax >= 2**31: raise NotImplementedError(f"unproved Nat bounds for {v}")
  if v.op == "const": return f"(.const {int(v.arg)})"
  if v.op not in ("add", "sub", "mul", "div", "rem", "slt", "eq", "ne", "and", "or", "xor", "select", "clamp"):
    raise NotImplementedError(f"unsupported index {v}")
  return f"(.{v.op} {' '.join(map(_idx, v.src))})"


def _id(m): return 2 * m.id if m.id >= 0 else -2 * m.id - 1


def _ref(m):
  fields = [f"id := {_id(m)}"]
  if m.offset.op != "const" or m.offset.arg: fields.append(f"off := {_idx(m.offset)}")
  if m.faces != 1: fields.append(f"faces := {m.faces}")
  if m.rows != 16: fields.append(f"rows := {m.rows}")
  if m.pitch != 1: fields.append(f"pitch := {m.pitch}")
  if m.row_pitch: fields.extend((f"width := {m.faces // m.tiles[0]}", f"rowPitch := {m.row_pitch}"))
  return "{ " + ", ".join(fields) + " }"


def _layout(m): return f"⟨{_list(m.face_grid)}, {m.rows}, {_opt(m.valid)}⟩"


def _lane(e):
  match e:
    case lr.LConst(x, _): return f"(.lit {_literal(x)})"
    case lr.LParam(i): return f"(.arg {i})"
    case lr.LUnary(op, x):
      op = op.removesuffix("_fast")
      if op in ("round_bf16", "stoch_round"): return _lane(x)
      if op == "log": return f"(.binary .mul (.unary .log2 {_lane(x)}) (.lit ln2))"
      if op in ("neg", "exp", "exp2", "log2", "sqrt", "recip", "rsqrt", "sigmoid", "gelu", "silu", "tanh", "abs"):
        return f"(.unary .{op} {_lane(x)})"
    case lr.LBinary(op, x, y) if op in ("add", "sub", "mul", "max", "min"): return f"(.binary .{op} {_lane(x)} {_lane(y)})"
    case lr.LWhere(lr.LBinary(op, x, y), t, f) if op in ("lt", "eq", "ne"):
      if op == "ne": t, f = f, t
      return f"(.choose {str(op == 'lt').lower()} {_lane(x)} {_lane(y)} {_lane(t)} {_lane(f)})"
    case lr.LCast(x, dt, False) if dtypes.is_float(dt) and dtypes.is_float(x.dtype): return _lane(x)
    case lr.LSf("lane_row", _): return ".row"
    case lr.LSf("lane_col", _): return ".col"
    case lr.LSf("abs", xs): return f"(.unary .abs {_lane(xs[0])})"
  raise NotImplementedError(f"unsupported SFPU lane {e}")


def _plan(o, i, cores):
  a = o.arg
  if isinstance(a, str):
    if a in ("read", "write", "l1_copy"): return ".copy"
    if a == "exchange": return ".exchange"
  if isinstance(a, Send) and (a.send_pred.vmin != 1 or a.recv_pred.vmin != 1): raise NotImplementedError("predicated send")
  if isinstance(a, (RemoteRead, Send, Multicast)):
    peer = a.peer_xy if isinstance(a, RemoteRead) else a.from_xy if isinstance(a, Send) else a.root_xy
    if not peer: raise NotImplementedError("missing peer coordinates")
    x, y = peer
    return f"(.peer {_idx(x)} {_idx(y)})"
  if isinstance(a, Gather) and a.single_root and a.count == cores and a.pred.vmin == 1 and a.at.op == "special" and a.at.arg == "id":
    return f"(.gather {_idx(a.is_root)})"
  if isinstance(a, UnpackPlan): return {"ones": ".ones", "transpose": ".transpose", "unpack": ".copy"}[a.kind]
  if isinstance(a, ZeroAccPlan): return ".zero"
  if isinstance(a, WidenPlan) and a.kind in ("widen", "widen_b"):
    if not a.bcast: return ".copy"
    return f"(.bcast {_opt(a.row if a.bcast & 2 else None)} {_opt(0 if a.bcast & 1 else None)})"
  if isinstance(a, MatrixPlan):
    if a.kind == "mma": return ".mma"
    if a.kind in ("add", "sub", "mul"): return f"(.{a.kind} {a.bcast})"
    if a.kind in ("gmpool", "sum_rows"): return f"(.pool .{'max' if a.kind == 'gmpool' else 'add'})"
  if isinstance(a, PackPlan):
    acc = None if a.accumulate is None else _idx(a.accumulate)
    if acc and (a.relu or a.mask): raise NotImplementedError("masked or clamped L1 accumulation")
    mask = None if a.mask is None else f"({', '.join(map(str, (*o.dst[0].face_grid[-2:], *a.mask)))}, {_literal(a.fill)})"
    relu = "none" if not a.relu else "(some none)" if a.relu is True else f"(some (some {_literal(a.relu)}))"
    return f"(.pack {_opt(mask)} {relu} {_opt(acc)})"
  if isinstance(a, SfpuPlan):
    if a.kind in ("copy", "stack", "zero"): return "." + a.kind
    if b := a.bcast: return f"(.bcast {_opt(b.row)} {_opt(b.col)})"
    if sh := a.shuffle:
      if sh.kind == "sort_step": return f"(.sort_step {sh.by} {sh.size} {str(sh.descending).lower()})"
      if sh.kind.startswith("shift_"): return f"(.{sh.kind} ({sh.by}))"
      return "." + sh.kind
    if r := a.reduce:
      op = "max" if "max" in r.kind else "add"
      if r.kind.endswith("_all"): return f"(.total .{op} {_opt(o.src[0].valid and o.src[0].valid[1])})"
      return f"(.{r.kind.split('_')[0]} .{op})"
    if a.exprs: return f"(.lanes {_lane(a.exprs[i])})"
  raise NotImplementedError(f"unsupported Stage-4 op {o}")


def _check_memory(p: KernelProgram) -> None:
  """Validate the snapshot semantics of the projected program.

  Every read of a mutated input must be before the first store and have a
  matching store at the same point. Lean checks those stores are disjoint;
  thus no other worker or iteration can have overwritten a read. General
  loop-carried DRAM updates need a sequential memory semantics instead.
  """
  inputs = {m.id: i for i, m in enumerate(p.inputs)}
  outputs = {m.id for m in p.outputs}
  if p.updates != tuple((i, inputs[m.id]) for i, m in enumerate(p.outputs) if m.id in inputs):
    raise ValueError("inconsistent Stage 4 update bindings")
  for i, j in p.updates:
    if p.inputs[j].space != "DRAM" or p.inputs[j].signature != p.outputs[i].signature:
      raise NotImplementedError("only whole DRAM bindings support updates")
  stores = {(o.scope, _ref(m)) for o in p.ops if o.kind == "DMA" and o.arg == "write" for m in o.dst if m.id in inputs}
  written = set()
  rows = {m.id: m.rows for m in (*p.inputs, *p.outputs, *p.scratch)}
  for o in p.ops:
    for m in (*o.src, *o.dst):
      if m.space in ("L1", "DRAM") and rows.setdefault(m.id, m.rows) != m.rows:
        raise NotImplementedError("view changes the face height")
    for m in o.src:
      if m.id not in outputs: continue
      if m.id not in inputs: raise NotImplementedError("reading an output under construction")
      if o.kind != "DMA" or o.arg != "read" or m.id in written or (o.scope, _ref(m)) not in stores:
        raise NotImplementedError("in-place reads must precede writes and match a write in the same scope")
    for d in o.dst:
      if d.id not in inputs: continue
      if d.id not in outputs or o.kind != "DMA" or o.arg != "write":
        raise NotImplementedError("unmodeled input mutation")
      written.add(d.id)


def _steps(p: KernelProgram, two_card: bool) -> str:
  """Nest the flat Stage 4 regions and include mutable scratch in the loop state."""
  _check_memory(p)
  idx = ProgramIndex(p.ops)
  mids = {o.arg.opener: i for i, o in enumerate(p.ops) if o.kind == "ELSE"}
  outputs = {m.id for m in p.outputs}
  scratch = {m.id: m for m in p.scratch if m.id not in outputs}

  def block(start, stop, carry=False, depth=1):
    ops = []
    while start < stop:
      o = p.ops[start]
      start += 1
      if o.kind == "SYNC" or isinstance(o.arg, Barrier): continue
      if o.kind in ("IF", "RANGE"):
        end = idx.ends[o.id]
        close = p.ops[end]
        bound = _idx(o.arg.bound)
        if o.kind == "IF":
          if close.dst: raise NotImplementedError("branch result registers")
          mid = mids[o.id] if o.id in mids else end
          ops.append(f"branch {bound} {block(start, mid, carry, depth+1)} {block(mid + 1, end, carry, depth+1)}")
        else:
          if o.arg.test is not None or o.arg.scalars: raise NotImplementedError("scalar recurrence")
          if any(s.op == "index" for s in o.arg.bound.walk()): raise NotImplementedError("ragged loop")
          cs = [f"(carry {_ref(a)} {_id(b)} {_ref(c)} {_id(d)})" for a, b, c, d in zip(o.src, o.dst, close.src, close.dst, strict=True)]
          changed = {d.id for op in p.ops[start:end] for d in op.dst if d.id in scratch and o.id not in scratch[d.id].scope}
          for key in sorted(changed):
            m = scratch[key]
            cs.append(f"(carry {_ref(m)} {_id(m)} {_ref(m)} {_id(m)})")
          body = block(start, end, carry or bool(cs), depth+1)
          if cs:
            state = reduce(lambda tail, head: f"(pair {head} {tail})", reversed(cs))
            ops.append(f"recur {o.id} {bound} {state} {body}")
          else: ops.append(f"rangeOp {o.id} {bound} {body}")
        start = end + 1
        continue
      if not o.dst: raise NotImplementedError(str(o))
      if len(o.dst) > 1 and {d.id for d in o.dst} & {s.id for s in o.src}: raise NotImplementedError("aliased simultaneous writes")
      if o.arg == "exchange" and not two_card: raise NotImplementedError("exchange requires both cards")
      # A DRAM multicast inside a loop reads immutable input, not a peer's
      # carried state. COMM, on the other hand, may depend on such state.
      if carry and o.kind == "COMM": raise NotImplementedError("peer operation inside recurrence")
      for i, d in enumerate(o.dst):
        if d.pitch != 1 or d.row_pitch: raise NotImplementedError("strided store")
        if isinstance(o.arg, PackPlan) and o.arg.accumulate is not None and d.id not in scratch:
          raise NotImplementedError("non-scratch accumulate")
        partial = d.id in scratch and (d.offset.op != "const" or d.offset.arg or d.faces != scratch[d.id].faces)
        step = "scratchInstr" if partial else "instr"
        ops.append(f"{step} {_ref(d)} {_list(map(_ref, o.src))} {_plan(o, i, p.cores)}")
    indent = "  " * depth
    return "[" + (",\n" + indent + " ").join(ops) + "]"
  return block(0, len(p.ops))


def _witness(p: KernelProgram, out: MemRef) -> str:
  """Propose only an inverse. Lean computes the actual writes and checks both directions."""
  stores = [o for o in p.ops if any(d.id == out.id for d in o.dst)]
  if not stores: return "{ hit := fun _ => false, invCid := fun _ => 0, invI := fun _ => 0, invLf := fun _ => 0 }"
  first = stores[0]
  dst = next(d for d in first.dst if d.id == out.id)
  faces = dst.faces
  group = max(1, out.faces // len(stores))
  # One partial write, e.g. a cache append. Build the inverse relative to
  # the store's parameter-dependent base instead of relative to face 0.
  if len(stores) == 1 and not first.scope and p.cores == 1 and faces != out.faces and out.id in {m.id for m in p.inputs}:
    start = f"Idx.eval ⟨0,{p.grid.rows},false,fun _ => 0⟩ {_idx(dst.offset)}"
    return (f"let base := {start}; {{ hit := fun f => decide (base ≤ f ∧ f < base + {faces}), "
            "invCid := fun _ => 0, invI := fun _ => 0, invLf := fun f => f - base }")
  shard = next((h for h in p.hints if isinstance(h, ShardHint) and h.opener in first.scope), None)
  if shard and prod(shard.dims) * faces == out.faces and prod(shard.dims) % p.cores:
    n = prod(shard.dims)
    return (f"{{ invCid := fun f => shardInvCid {n} {p.cores} (f / {faces}), "
            f"invI := fun f => shardInvI {n} {p.cores} (f / {faces}), invLf := fun f => f % {faces} }}")
  trips = max(1, group // (p.cores * faces))
  if len(stores) == 1: return f".blocks {faces} {trips}"
  stmt, base = f"f / {group}", f"(f % {group})"
  if len(stores) == 2 and first.scope and first.scope[-1] >= 0 and all(o.dst[0].offset.op == "special" for o in stores):
    pred = ProgramIndex(p.ops).by_id[first.scope[-1]].arg.bound
    stmt, base = f"if Idx.eval ⟨f,{p.grid.rows},false,fun _ => 0⟩ {_idx(pred)} = 0 then 1 else 0", "f"
  return (f"{{ invStmt := fun f => {stmt}, invCid := fun f => {base} / {faces} / {trips}, "
          f"invI := fun f => {base} / {faces} % {trips}, invLf := fun f => f % {faces} }}")
