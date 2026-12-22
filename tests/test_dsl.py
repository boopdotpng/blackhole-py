"""Tests for tinybh.dsl (@kernel Python-AST frontend)."""
import unittest
import tinybh as bh
from tinybh import dtypes
from tinybh.dtype import AddrSpace
from tinybh.renderer.tt import lower
from tinybh.uop.ops import UOp
from examples.gemv import gemv as ref_gemv

class TestDSL(unittest.TestCase):
  def test_gemv_bit_identical(self):
    cores, blocks, k, chunk = 4, 2, 32, 16
    n_o = k // chunk
    @bh.kernel(cores=cores, name=f"gemv_{cores}x{blocks}x{k}")
    def dsl_gemv(y, W, x):
      W = tiles(W, cores, blocks, n_o, chunk, 4, dtype=bf16)
      x = tiles(x, n_o, chunk, rows=1, dtype=bf16)
      y = tiles(y, cores, blocks, 4, rows=1)
      xl = l1(x, depth=1)
      for b in range(blocks):
        d = dst(4, rows=1)
        d[:] = 0
        for o in range(n_o):
          w = l1(W[core_id(cores), b, o], depth=2)
          for i in range(chunk):
            d += mvmul(w[i], xl[o, i])
        out = l1(pack(d, relu=True), depth=2)
        y[core_id(cores), b] = out
    ps = (UOp.param(0, dtypes.float32, 4*2*64), UOp.param(1, dtypes.uint16, 4*2*32*1024), UOp.param(2, dtypes.uint16, 32*16))
    self.assertEqual(lower.compile_kernel(dsl_gemv(*ps)), lower.compile_kernel(ref_gemv(cores, blocks, k, chunk)(*ps)))

  def test_symbolic_for_and_if(self):
    @bh.kernel(cores="n_cores")
    def kv_dot(y, x, kv, kv_len, n_cores):
      if core_id(16) < n_cores:
        lx = l1(tiles(x, 16, 1, dtype=bf16)[core_id(16)])
        d = dst(1, 1)
        d[:] = 0
        for k in range(kv_len):
          lk = l1(tiles(kv, 32, 1, dtype=bf16)[k], depth=2)
          d += mvmul(lk, lx)
        y_out = l1(d, dtype=f32)
        tiles(y, 16, 1)[core_id(16)] = y_out
    s = kv_dot(
      UOp.param(0, dtypes.float32, 16*256), UOp.param(1, dtypes.uint16, 16*256), UOp.param(2, dtypes.uint16, 32*256),
      UOp.param(3, dtypes.int, (), vmin_vmax=(1, 32), addrspace=AddrSpace.ALU),
      UOp.param(4, dtypes.int, (), vmin_vmax=(1, 16), addrspace=AddrSpace.ALU),
    )
    self.assertGreater(len(lower.compile_kernel(s)), 64)

if __name__ == "__main__": unittest.main()
