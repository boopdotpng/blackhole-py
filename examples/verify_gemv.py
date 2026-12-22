"""One fixed request, two legal schedules and a broken packer. No device needed.
Run from the repo root with DEV=CPU python3 -m examples.verify_gemv
"""
from examples.gemv import gemv
from tinybh import Tensor, dtypes
from tinybh.compiler import core_id, dst, kernel, l1, mcast, pack, put, run_kernel, tiles
from tinybh.verify.workload import verify_graph
from tinybh.ir.ops import UOp
from tinybh.verify.gemv import GemvMismatch, GemvSpec, verify_gemv
from tinybh.verify.spec import SpecMismatch, verify_tensor_spec

# The request is independent of the number of cores, tiles and loops.
# y = relu(W @ x), using all the bits in each BF16 significand product.
request = GemvSpec(rows=256, width=128, relu=True, full_product=True)

def candidate(cores:int, blocks:int, chunk:int, cols:int=16) -> UOp:
  y = UOp.param(0, dtypes.float32, 256)
  w = UOp.param(1, dtypes.uint16, 256 * 128)  # packed BF16 weights
  x = UOp.param(2, dtypes.uint16, 128)
  return gemv(cores, blocks, k=8, chunk=chunk, cols=cols, phases=4)(y, w, x)

def relu_kernel(y, x):
  c = core_id(4)
  a = put(l1(4, dtype=dtypes.float32, rows=1), tiles(x, 4, 4, rows=1)[c])
  d = put(dst(4, rows=1), a)
  return tiles(y, 4, 4, rows=1)[c].store(put(l1(4, dtype=dtypes.float32, rows=1), pack(d, relu=True)))

def model(w:Tensor, x:Tensor, fused:bool) -> Tensor:
  # Only the implementation chooses the launch boundary and multicast.
  project = gemv(4, 1, 8, chunk=2, phases=4, act="pack" if fused else None, x_group=mcast(0, 0, 1, 4, 0, 0, 1))
  h = run_kernel(project, Tensor.empty(256), w, x)[0]
  if fused: return h
  return run_kernel(kernel("relu", relu_kernel, 4), Tensor.empty(256), h)[0]

if __name__ == "__main__":
  W, X = Tensor.empty(256, 128, dtype=dtypes.bfloat16), Tensor.empty(128, dtype=dtypes.bfloat16)
  tensor_spec = (W @ X).require("proj", accumulate=dtypes.float32, full_product=True).relu()
  w, x = Tensor.empty(256*128, dtype=dtypes.uint16), Tensor.empty(128, dtype=dtypes.uint16)
  for fused in (True, False):
    verify_tensor_spec(tensor_spec, model(w, x, fused), inputs=(W, X), impl_inputs=(w, x))
    verify_graph(request, model(w, x, fused).uop, weights=w.uop, x=x.uop)
    print("Verified the same Tensor spec with", "one fused launch" if fused else "two launches")
  for cores, blocks, chunk in ((2, 2, 4), (4, 1, 2)):
    verify_tensor_spec(tensor_spec, candidate(cores, blocks, chunk), inputs=(W, X))
    print(f"Verified logical GEMV against Tensor spec (cores={cores}, blocks_per_core={blocks}, chunk={chunk})")
  try:
    verify_tensor_spec(tensor_spec, candidate(2, 2, 4, cols=15), inputs=(W, X))
  except SpecMismatch as e:
    print("Lean rejected the kernel that discards column 15")
    print(e)
  else:
    raise AssertionError("missing output column went undetected")
