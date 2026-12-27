"""Tests for scalar Val/alu symbolic folds and their downstream effects."""
import unittest

import tinybh as bh
from tinybh import dtypes
from tinybh.compiler.ir import UNPACK, alu, param, val


class TestAluFolds(unittest.TestCase):
  def test_rem_under_divisor(self):
    x = param(0, "x", 0, 7)
    self.assertIs(x % 8, x)
    self.assertIs(x % 16, x)
    self.assertEqual((x % 4).op, "rem")

  def test_divmod_recombine(self):
    x = param(0, "x", 0, 63)
    self.assertIs((x // 4) * 4 + (x % 4), x)
    self.assertIs((x % 4) + 4 * (x // 4), x)
    self.assertIs((x // 4) * 8 + (x % 4) * 2, x * 2)
    self.assertIs((x % 4) * 2 + 8 * (x // 4), x * 2)

  def test_double_xor_and_otherwise_narrowing(self):
    x = param(0, "x", 0, 15)
    p = x < 8
    self.assertIs(~~p, p)
    self.assertIs((x >= 8) ^ 1, p)

    @bh.kernel(cores=1)
    def narrowed(g, a, b):
      idx = g.param("idx", 0, 16)
      out = g.l1((1, 16, 16))
      with g.when(idx >= 8): out[0] = b[idx - 8].read()
      with g.otherwise(): out[0] = a[idx].read()
      return out

    self.assertTrue(narrowed.compile(bh.Buffer((8, 16, 16)), bh.Buffer((8, 16, 16))).image)

  def test_eq_ne_and_identity_folds(self):
    a = param(0, "a", 0, 3)
    b = param(1, "b", 4, 7)
    self.assertIs(a == a, val(1))
    self.assertIs(a != a, val(0))
    self.assertIs(a == b, val(0))
    self.assertIs(a != b, val(1))
    self.assertIs(1 * a, a)
    self.assertIs(alu("select", a < 2, b, b), b)
    self.assertIs(a & 3, a)
    self.assertIs(3 & a, a)
    self.assertIs(a & 0, val(0))
    self.assertIs(a | 0, a)
    self.assertIs(0 | a, a)
    self.assertIs(a ^ 0, a)
    self.assertIs(0 ^ a, a)

  def test_step_unpack_after_divmod_recombine(self):
    @bh.kernel(cores=1)
    def gemm_step(g, x, w):
      k = g.range(16)
      return x[k // 4, k % 4].matmul(w[k], fidelity=2).sum(k).pack()

    p = gemm_step.lower(bh.l1((4, 4, 16, 16), dtypes.bf16), bh.l1((16, 4, 16, 16), dtypes.bf16))
    # Hardware counter stepping engages for the loop because (k // 4) * 4 + (k % 4) folded to k.
    unpack_notes = p.notes[UNPACK]
    self.assertTrue(any("hardware counters step" in n for ns in unpack_notes.values() for n in ns), unpack_notes)

    # Even for 1-row GEMV faces, the offset folds directly to the loop index with no div/rem.
    @bh.kernel(cores=1)
    def gemv_fold(g, x, w):
      k = g.range(16)
      return x[k // 4, k % 4].matmul(w[k], fidelity=2).sum(k).pack()

    tr = gemv_fold.lower(bh.l1((4, 4, 1, 16), dtypes.bf16), bh.l1((16, 4, 16, 16), dtypes.bf16), to="trace")
    unpack_b = next(o for o in tr.ops if o.kind == "UNPACK" and o.dst[0].space == "B")
    self.assertEqual(unpack_b.src[0].offset.op, "index")


if __name__ == "__main__":
  unittest.main()
