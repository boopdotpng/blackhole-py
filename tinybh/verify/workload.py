"""Check a lazy CALL/AFTER graph before scheduling. First fragment: one
streamed projection followed by zero or more distinct FP32 pack launches."""
from tinybh.compiler import PACKER, lower
from tinybh.dtype import AddrSpace, dtypes
from tinybh.ir.ops import Ops, UOp
from tinybh.verify.gemv import GemvSpec, _body, _check, _literal, _plan, _request, _require, _tree, address, view

def _pack(sink:UOp) -> str:
  tree, (y, x) = _tree(sink, 2)
  read, unpack, pack, write = _body(tree.root, "read", "todst", "pack", "write")
  _require(all(o.code is None and len(o.args) == 1 for o in (read, write)) and unpack.args[1:] == ("float", False, False),
           "expected direct FP32 transfers")
  _require(type(pack.code) is PACKER and len(pack.args) == 1 and not pack.code.untileize and pack.code.fill == 0,
           "unsupported pack")
  tile = (4, 1, 16)
  _require(y.shape == x.shape == (tree.cores*64,) and y.dtype == x.dtype == dtypes.float32, "pack parameters")
  view(read.args[0], x, tile, True)
  view(write.out, y, tile, True)
  for op, consumer, space in ((read, unpack, AddrSpace.LOCAL), (unpack, pack, AddrSpace.REG), (pack, write, AddrSpace.LOCAL)):
    buf = lower.base(op.out)
    _require(buf.addrspace is space and buf.dtype == dtypes.float32 and buf.arg.ring.shape == tile and
             (space is AddrSpace.REG or buf.arg.ring.at is None), "unexpected pack buffer")
    view(op.out, buf, tile)
    view(consumer.args[0], buf, tile)
  return _literal((tree.cores, address(read.args[0], 64, tree.cores), address(write.out, 64, tree.cores),
                   pack.code.cols, pack.code.relu))

def _program(output:UOp, *, weights:UOp, x:UOp) -> str:
  """Walk backwards from the returned value. Bind inputs by identity, independently of kernel names."""
  leaves = (Ops.ALLOC, Ops.BUFFER, Ops.PARAM)
  _require(weights is not x and weights.op in leaves and x.op in leaves, "expected distinct weight and vector inputs")
  used = {weights, x}

  def visit(value:UOp) -> str:
    _require(value.op is Ops.AFTER and len(value.src) == 2, "missing producer")
    dest, call = value.src
    _require(call.op is Ops.CALL and call.body.op is Ops.SINK, "expected a kernel call")
    args = call.src_without_body
    _require(len(args) in (2, 3) and args[0] is dest and dest.op in leaves and dest not in used, "unexpected output or alias")
    used.add(dest)
    params = sorted((u for u in call.body.toposort() if u.op is Ops.PARAM), key=lambda u:u.arg.slot)
    _require(len(params) == len(args) and all(a.shape == p.shape and (a.dtype == p.dtype or
             (a.dtype == dtypes.uint16 and p.dtype == dtypes.bfloat16)) for a,p in zip(args, params)), "argument layout")
    if len(args) == 3:
      _require(args[1] is weights and args[2] is x, "projection reads different model inputs")
      return f".projection {_plan(call.body)}"
    return f".pack {_pack(call.body)} ({visit(args[1])})"

  return visit(output)

def export_graph(spec:GemvSpec, output:UOp, *, weights:UOp, x:UOp) -> str:
  return f"""import Blackhole.Graph
open Blackhole.GemvCheck Blackhole.Graph

def requested : Spec := {_request(spec)}
def candidate : Program := {_program(output, weights=weights, x=x)}

theorem checked : ∀ W x n, n < requested.rows →
    Program.eval W x candidate n = spec requested W x n := by
  apply verifyGraph
  · simp only [candidate, Ready, Pack.Valid, Valid]
    repeat' apply And.intro
    all_goals decide
  · decide
"""

def verify_graph(spec:GemvSpec, output:UOp, *, weights:UOp, x:UOp) -> str:
  """Check the entire supported dependency chain of the given lazy output."""
  return _check(export_graph(spec, output, weights=weights, x=x))
