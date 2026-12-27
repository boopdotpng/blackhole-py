"""Tests for scalar Val/alu symbolic folds and their downstream effects."""
import unittest

import tinybh as bh
from tinybh import dtypes
from tinybh.compiler import dsl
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

    @dsl.kernel(cores=1)
    def narrowed(a: bh.dram((8, 16, 16), dtypes.f32), b: bh.dram((8, 16, 16), dtypes.f32), idx: dtypes.i32[0:16]):
      out = bh.dram.empty((1, 16, 16), dtypes.f32)
      v = bh.var()
      with bh.when(idx >= 8):
        v.set(b[idx - 8].read().unpack_dst())
      with bh.otherwise():
        v.set(a[idx].read().unpack_dst())
      out[0] = v.pack()
      return out

    self.assertTrue(narrowed.compile().image)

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
    @dsl.kernel(cores=1)
    def gemm_step(x: bh.l1((4, 4, 16, 16), dtypes.bf16), w: bh.l1((16, 4, 16, 16), dtypes.bf16)):
      acc = bh.zeros((16, 64))
      for k in bh.loop(16):
        acc.mvmul(x[k // 4, k % 4].unpack_b(), w[k].unpack_a(), fidelity=2)
      return acc.pack()

    p = gemm_step.lower()
    # Hardware counter stepping engages for the loop because (k // 4) * 4 + (k % 4) folded to k.
    unpack_notes = p.notes[UNPACK]
    self.assertTrue(any("hardware counters step" in n for ns in unpack_notes.values() for n in ns), unpack_notes)

    # Even for 1-row GEMV faces, the offset folds directly to the loop index with no div/rem.
    @dsl.kernel(cores=1)
    def gemv_fold(x: bh.l1((4, 4, 1, 16), dtypes.bf16), w: bh.l1((16, 4, 16, 16), dtypes.bf16)):
      acc = bh.zeros((1, 64))
      for k in bh.loop(16):
        acc.mvmul(x[k // 4, k % 4].unpack_b(), w[k].unpack_a(), fidelity=2)
      return acc.pack()

    tr = gemv_fold.lower(to="trace")
    unpack_b = next(o for o in tr.ops if o.kind == "UNPACK" and o.dst[0].space == "B")
    self.assertEqual(unpack_b.src[0].offset.op, "index")


if __name__ == "__main__":
  unittest.main()
