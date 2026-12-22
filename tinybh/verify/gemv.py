"""Check streamed BF16 GEMV at the logical loop tree, before RISC scheduling.

The adapter and Lower's view arithmetic are trusted. Lean checks the extracted
tile addresses, iteration space, packer and optional significand contract.
"""
from __future__ import annotations
import subprocess
from dataclasses import dataclass
from tinybh.compiler import MVMUL, PACKER, SHARE, lower
from tinybh.dtype import AddrSpace, dtypes
from tinybh.ir.ops import Ops, UOp, exec_alu
from tinybh.verify.export_lean import DEFAULT_LEAN_DIR, find_lake

@dataclass(frozen=True)
class GemvSpec:
  """y = W @ x, optionally followed by ReLU. Dimensions count scalar elements."""
  rows: int
  width: int
  relu: bool = True
  full_product: bool = True

class UnsupportedGemv(ValueError):
  """The candidate is outside the modeled fragment."""

class GemvMismatch(ValueError):
  """Lean refuted a required condition for this GEMV schedule."""

def _require(cond:bool, message:str):
  if not cond: raise UnsupportedGemv(message)

def _ring_shape(tree:lower.Lower, buf:UOp) -> tuple[int, ...]:
  ring = getattr(buf.arg, "ring", None)
  return ring.shape if ring is not None else tree.bufs[buf].shape[1:]

def _ring_unpinned(tree:lower.Lower, buf:UOp) -> bool:
  ring = getattr(buf.arg, "ring", None)
  return ring.at is None if ring is not None else tree.pin(tree.bufs[buf]) is None

def _eval_special(u:UOp, at:dict[str, int]) -> int:
  if hasattr(lower, "evaluate"): return lower.evaluate(u, at)
  vals: dict[UOp, object] = {}
  for x in u.toposort():
    vals[x] = x.arg if x.op is Ops.CONST else at[x.arg] if x.op is Ops.SPECIAL else int(vals[x.src[0]]) if x.op is Ops.CAST else \
      exec_alu(x.op, x.dtype, [vals[s] for s in x.src])
  return int(vals[u])

def _body(loop:lower.Loop, *want:str):
  got = tuple("loop" if isinstance(o, lower.Loop) else o.kind for o in loop.body)
  _require(got == want, f"expected {want}, found {got}")
  _require(type(loop.n) is int and loop.n > 0 and getattr(loop, "cond", None) is None and lower.gate_cond(loop.n) is None,
           "expected a positive static loop")
  return loop.body

def _literal(v) -> str:
  if type(v) is bool: return "true" if v else "false"
  if type(v) is int and v >= 0: return str(v)
  if type(v) is tuple: return "⟨" + ", ".join(map(_literal, v)) + "⟩"
  raise UnsupportedGemv(f"invalid certificate literal {v!r}")

def _request(spec:GemvSpec) -> str:
  _require(type(spec.rows) is type(spec.width) is int and min(spec.rows, spec.width) > 0 and
           type(spec.relu) is type(spec.full_product) is bool, "invalid GEMV spec")
  return _literal((spec.rows, spec.width, spec.relu, spec.full_product))

def _tree(sink:UOp, count:int):
  _require(sink.op is Ops.SINK and len(sink.src) == 2 and sink.src[1].op is Ops.SPECIAL and sink.src[1].arg == "cores",
           "expected a Layer 1 kernel with a single output")
  nodes = sink.toposort(enter_calls=True)
  _require(all(type(u.arg.code) in (MVMUL, PACKER, SHARE) for u in nodes if u.op is Ops.NATIVE), "unsupported native operation")
  params = tuple(sorted((u for u in sink.toposort() if u.op is Ops.PARAM), key=lambda u:u.arg.slot))
  _require([p.arg.slot for p in params] == list(range(count)) and all(p.addrspace is AddrSpace.GLOBAL for p in params),
           "unexpected parameter slots")
  tree = lower.Lower(sink, params)
  _require(tree.cores_uop.op is Ops.CONST and tree.cores > 0, "dynamic launch")
  return tree, params

def view(u, buf, shape, variable=False):
  _require(lower.base(u) is buf and u.dtype == buf.dtype and u.shape == shape and lower.runs(u) == [(u.max_numel(), 1)], "unexpected buffer or layout")
  if not variable: _require(lower.const(lower.offset(u)) == 0, "expected zero view offset")

def address(u:UOp, size:int, cores:int, loops=()):
  off = lower.offset(u)
  # Affine.of strips casts. Only allow value-preserving integer casts.
  for v in off.toposort():
    if v.op is Ops.CAST:
      _require(dtypes.is_int(v.dtype) and dtypes.is_int(v.src[0].dtype) and
               v.dtype.min <= v.src[0].vmin <= v.src[0].vmax <= v.dtype.max, "lossy index cast")
  terms = lower.Affine.of(off)
  axes = (None, UOp.special(cores, "core_id"), *(loop.r for loop in loops))
  _require(all(any(t is axis for axis in axes) for t in terms), f"unsupported address {off.render()}")
  _require(all(n >= 0 and n % size == 0 for n in terms.values()), f"expected whole tiles in {off.render()}")
  return tuple(terms.get(axis, 0) // size for axis in axes) + (0,) * (3-len(loops))

def _delivery(load, cores:int) -> str:
  if load.code is None and len(load.args) == 1: return ".direct"
  _require(type(load.code) is SHARE and len(load.args) == 6 and cores <= 10, "expected one multicast column")
  members = []
  for c in range(cores):
    at = {"core_id":c, "core_x":0, "core_y":c}
    members.append(_literal(tuple(_eval_special(v, at) for v in load.args[1:])))
  return ".column [" + ", ".join(members) + "]"

def _plan(sink:UOp) -> str:
  tree, params = _tree(sink, 3)
  y, w, x = params
  load_x, block = _body(tree.root, "read", "loop")
  if len(block.body) == 1:
    _require(block.n == 1, "repeated GEMV")
    block, = _body(block, "loop")
  delivery = _delivery(load_x, tree.cores)
  zero, outer, pack, write = _body(block, "zero", "loop", "pack", "write")
  load_w, inner = _body(outer, "read", "loop")
  a, b, dot = _body(inner, "unpack", "unpack", "mvmul")
  _require(all(o.code is None and len(o.args) == 1 for o in (load_w, write)), "expected plain DMA")
  _require(a.args == (0, "bfloat16", False, False) and b.args == (1, "bfloat16", False, False), "expected untransposed BF16")
  _require(type(dot.code) is MVMUL and len(dot.args) == 3 and dot.args[0] is a.out and dot.args[1] is b.out, "MVMUL operands")
  _require(type(pack.code) is PACKER and len(pack.args) == 1 and not pack.code.untileize and pack.code.fill == 0,
           "expected a zero-fill pack without accumulation or untileize")

  # Check that the tree really implements the wiring assumed by Plan.run.
  # The only variable offsets are the four maps serialized below.
  bf, fp = dtypes.bfloat16, dtypes.float32
  tile, nt = (4, 1, 16), outer.n * inner.n
  rows = tree.cores * block.n * 64
  _require([(p.dtype, p.shape) for p in params] == [(fp, (rows,)), (bf, (rows*nt*16,)), (bf, (nt*16,))], "parameter layout")
  xl, wl, acc, out = (lower.base(o.out) for o in (load_x, load_w, zero, pack))
  _require(len({xl, wl, acc, out}) == 4 and acc.addrspace is AddrSpace.REG and
           all(u.addrspace is AddrSpace.LOCAL and _ring_unpinned(tree, u) for u in (xl, wl, out)), "expected distinct, unpinned L1 buffers and Dst")

  for buf, dt, shape in ((xl, bf, (outer.n, inner.n, 1, 16)), (wl, bf, (inner.n, 4, 16, 16)), (acc, fp, tile), (out, fp, tile)):
    _require(buf.dtype == dt and _ring_shape(tree, buf) == shape, "unexpected ring shape or format")
  view(load_x.out, xl, _ring_shape(tree, xl))
  view(load_x.args[0], x, _ring_shape(tree, xl))
  view(load_w.out, wl, _ring_shape(tree, wl))
  view(load_w.args[0], w, _ring_shape(tree, wl), True)
  view(a.out, wl, (4, 16, 16), True)
  view(b.out, xl, (1, 16), True)
  for u in (zero.out, dot.args[2], dot.out, pack.args[0]): view(u, acc, tile)
  for u in (pack.out, write.args[0]): view(u, out, tile)
  view(write.out, y, tile, True)

  def tile_addr(u, size): return address(u, size, tree.cores, (block, outer, inner))
  plan = (tree.cores, block.n, outer.n, inner.n, tile_addr(load_w.args[0], 1024), tile_addr(a.out, 1024),
          tile_addr(b.out, 16), tile_addr(write.out, 64), pack.code.cols, pack.code.relu, *tree.fidelity(dot))
  return "⟨" + ", ".join(map(_literal, plan)) + ", " + delivery + "⟩"

def export_gemv(spec:GemvSpec, sink:UOp) -> str:
  """Produce a standalone Lean obligation. Generation alone certifies nothing."""
  return f"""import Blackhole.GemvCheck
open Blackhole.GemvCheck

def requested : Spec := {_request(spec)}
def candidate : Plan := {_plan(sink)}

theorem checked : Refines requested candidate := by
  apply verify
  unfold Valid
  repeat' apply And.intro
  all_goals decide
"""

def verify_gemv(spec:GemvSpec, sink:UOp) -> str:
  """Return the checked Lean source, or raise on unsupported input, mismatch or build failure."""
  return _check(export_gemv(spec, sink))

def _check(source:str) -> str:
  lake = find_lake()
  subprocess.run([lake, "build", "Blackhole.Graph"], cwd=DEFAULT_LEAN_DIR, check=True, stdout=subprocess.DEVNULL)
  result = subprocess.run([lake, "env", "lean", "--stdin"], cwd=DEFAULT_LEAN_DIR, input=source, text=True, capture_output=True)
  if result.returncode:
    message = result.stdout + result.stderr
    if "Tactic `decide` proved that the proposition" in message: raise GemvMismatch(message.strip())
    raise RuntimeError(message.strip())
  return source
