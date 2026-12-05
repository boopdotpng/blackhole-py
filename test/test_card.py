"""The ops.py and test kernels on card 0 against numpy. Skipped without a card.

  python -m unittest test.test_card"""
import os, sys, unittest
import numpy as np
sys.argv = sys.argv[:1]

@unittest.skipUnless(os.path.exists("/dev/tenstorrent/0"), "no card")
class TestCard(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    global bh, dtypes, ops, kernels
    import tinybh as bh
    from tinybh import dtypes
    from examples import ops
    from test import kernels

  def test_add(self):
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((20, 300)).astype(np.float32), rng.standard_normal((20, 300)).astype(np.float32)
    x, y, o = bh.array(a, dtypes.bf16), bh.array(b, dtypes.fp32), bh.zeros((20, 300), dtypes.bf16)
    ops.add(x, y, o).wait()
    self.assertTrue(ops._check("add bf16+fp32->bf16 [20,300]", o.numpy(), x.numpy() + b, 1e-2))

  def test_plus_one(self):
    """x + 1 on [9, 40]: exact, and the pad columns of the last column tile stay zero."""
    self.assertTrue(ops._pad(np.random.default_rng(1)))

  def test_chain(self):
    """SFPU temporaries dying mid-chain, a bf16 input via SrcA."""
    rng = np.random.default_rng(2)
    a, b = rng.standard_normal((16, 64)).astype(np.float32), rng.standard_normal((16, 64)).astype(np.float32)
    x, y, o = bh.array(a, dtypes.fp32), bh.array(b, dtypes.bf16), bh.zeros((16, 64), dtypes.fp32)
    kernels.chain(x, y, o).wait()
    yb = y.numpy()
    self.assertTrue(ops._check("chain [16,64]", o.numpy(), ((a * a + yb) * 2 - a) * yb + (yb - 3), 1e-5))

  def test_unary(self):
    """sqrt, exp, rsqrt and max: the SFPU sequences that use every LReg."""
    a = np.random.default_rng(3).standard_normal((16, 64)).astype(np.float32)
    x, o = bh.array(a, dtypes.fp32), bh.zeros((16, 64), dtypes.fp32)
    kernels.unary(x, o).wait()
    want = np.sqrt(a * a + 1) * a + np.exp(-a) + np.maximum(1 / np.sqrt(a * a + 2), a)
    self.assertTrue(ops._check("unary [16,64]", o.numpy(), want, 1e-4))

  def test_row_sums(self):
    """A Dst accumulator over each row's 19 tiles (bf16 via SrcA, pad columns zero), then an in-tile row sum."""
    a = np.random.default_rng(4).standard_normal((20, 300)).astype(np.float32)
    x, o = bh.array(a, dtypes.bf16), bh.zeros((20, 16), dtypes.fp32)
    kernels.row_sums(x, o).wait()
    want = np.repeat(x.numpy().astype(np.float64).sum(1, keepdims=True), 16, 1)
    self.assertTrue(ops._check("row_sums [20,300] -> [20,16]", o.numpy(), want, 1e-5))

  def _matmul(self, M, K, N, kb, fidelity, linear, tol):
    """bf16 x in SrcB, bf16 w in SrcA (as [K, N], or [N, K] transposed by the unpacker), f32 accumulation in Dst."""
    rng = np.random.default_rng(M * K + N)
    a, b = rng.standard_normal((M, K)).astype(np.float32), rng.standard_normal((K, N)).astype(np.float32)
    x = bh.array(a, dtypes.bf16)
    w = bh.array(np.ascontiguousarray(b.T) if linear else b, dtypes.bf16, layout=bh.layout.T(16))
    o = bh.zeros((M, N), dtypes.fp32)
    (ops.linear if linear else ops.matmul)(x, w, o, kb=kb, fidelity=fidelity).wait()
    wn = w.numpy().astype(np.float64)
    want = x.numpy().astype(np.float64) @ (wn.T if linear else wn)
    name = f"{'linear' if linear else 'matmul'} [{M},{K}] @ [{K},{N}] kb={kb} fidelity={fidelity}"
    self.assertTrue(ops._check(name, o.numpy(), want, tol))

  def test_matmul(self):
    """MVMUL with K in Dst: whole and ragged K tiles, kb K tiles per step. Each fidelity phase adds operand bits; even
    HiFi4 isn't exact (each lane sums 8 products in fixed point, 10 fractional bits)."""
    for M, K, N, kb in ((8, 16, 16, 1), (24, 128, 48, 4), (20, 100, 40, 1)):
      for fid, tol in ((1, 5e-2), (2, 1e-2), (4, 1e-3)):
        for linear in (False, True): self._matmul(M, K, N, kb, fid, linear, tol)

  def test_row_maxes(self):
    a = np.random.default_rng(5).standard_normal((20, 256)).astype(np.float32) - 3   # all negative: max isn't 0 by accident
    x, o = bh.array(a, dtypes.fp32), bh.zeros((20, 16), dtypes.fp32)
    kernels.row_maxes(x, o).wait()
    self.assertTrue(ops._check("row_maxes [20,256] -> [20,16]", o.numpy(), np.repeat(a.max(1, keepdims=True), 16, 1), 0))

if __name__ == "__main__": unittest.main()
