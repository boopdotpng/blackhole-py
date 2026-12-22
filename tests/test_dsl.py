"""Tests for tinybh.dsl: each statement is the UOp it says, in the order written."""
import unittest
from tinybh import dtypes
from tinybh.compiler import lower, lregs as L, math as M, mvmul, pack, sfpu, tiles
from tinybh.dsl import cores, dst, kernel, l1, loop, when
from tinybh.dtype import AddrSpace
from tinybh.ir.ops import Ops, UOp
from examples.gemv import gemv as ref_gemv

F32, BF16 = dtypes.float32, dtypes.bfloat16
def var(i:int, lo:int, hi:int) -> UOp: return UOp.param(i, dtypes.int, (), vmin_vmax=(lo, hi), addrspace=AddrSpace.ALU)
def stores(sink:UOp) -> list[UOp]: return [u for u in sink.toposort() if u.op is Ops.STORE]

class TestDSL(unittest.TestCase):
  def test_gemv_bit_identical(self):
    @kernel
    def gemv(y, W, x, *, n, blocks, k, chunk):
      core, W, xl = cores(n), tiles(W, n, blocks, k // chunk, chunk, 4, dtype=BF16), l1(tiles(x, k // chunk, chunk, rows=1, dtype=BF16))
      for b in loop(blocks):
        d = dst(4, rows=1)
        d[:] = 0
        for o in loop(k // chunk):
          w = l1(W[core, b, o], depth=2)
          for i in loop(chunk): d[:] = mvmul(w[i], xl[o, i], d)
        tiles(y, n, blocks, 4, rows=1)[core, b] = l1(pack(d, relu=True), depth=2)
    ps = (UOp.param(0, F32, 4*2*64), UOp.param(1, dtypes.uint16, 4*2*32*1024), UOp.param(2, dtypes.uint16, 32*16))
    self.assertEqual(lower.compile_kernel(gemv(*ps, n=4, blocks=2, k=32, chunk=16)), lower.compile_kernel(ref_gemv(4, 2, 32, 16)(*ps)))

  def test_arithmetic_is_the_sfpu_op(self):
    def make(write):
      @kernel
      def k(x, y):
        cores(1)
        a, b = dst(l1(tiles(x, 2, 1)[0]), at=0), dst(l1(tiles(x, 2, 1)[1]), at=1)
        for i in loop(3): write(a, b, i)
        tiles(y, 1, 1)[0] = l1(a)
      return lower.compile_kernel(k(UOp.param(0, F32, 512), UOp.param(1, F32, 256)))
    def short(a, b, i): a[:] = L.lane().eq(i).where(M.tanh(a*0.5) + b, 1.0 - a)
    def long(a, b, i): a[:] = sfpu(lambda i, a, b: L.lane().eq(i).where(M.tanh(a*0.5) + b, 1.0 - a), i, a, b)
    self.assertEqual(make(short), make(long))

  def test_statements_keep_their_order(self):
    @kernel
    def k(x, y, n):
      c, X = cores(4), tiles(x, 4, 1)
      a = l1(X[c])
      for i in loop(n):
        with when(c.eq(i)): a[:] = X[i]
      tiles(y, 4, 1)[c] = a
    sink = k(UOp.param(0, F32, 1024), UOp.param(1, F32, 1024), var(2, 1, 4))
    first, second, third = stores(sink)
    self.assertIn(first, second.toposort())
    self.assertIn(second, third.toposort())
    self.assertEqual([len(s.ranges) for s in (first, second, third)], [0, 2, 0])
    lower.compile_kernel(sink)

  def test_errors(self):
    p = UOp.param(0, F32, 256)
    def fails(err, msg, fxn):
      with self.assertRaisesRegex(err, msg): kernel(fxn)(p)
    def l1_math(x): cores(1); d = dst(1); l1(1, dtype=F32)[:] = d*2.0  # noqa: E702
    def empty(x):
      cores(1)
      for _ in loop(2): pass
    def left(x):
      cores(1)
      for _ in loop(2):
        dst(1)[:] = 0
        break
    def no_cores(x): dst(1)[:] = 0
    fails(TypeError, "done in Dst", l1_math)
    fails(SyntaxError, "no statement in it", empty)
    fails(SyntaxError, "before its end", left)
    fails(SyntaxError, "its cores", no_cores)
    with self.assertRaisesRegex(RuntimeError, "under @kernel"): dst(1)[:] = 0

if __name__ == "__main__": unittest.main()
