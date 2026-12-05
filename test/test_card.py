"""plus_one and add on card 0 against numpy. Skipped without a card.

  python -m unittest test.test_card"""
import os, sys, unittest
import numpy as np
sys.argv = sys.argv[:1]

@unittest.skipUnless(os.path.exists("/dev/tenstorrent/0"), "no card")
class TestCard(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    global bh, dtypes, ops
    import tinybh as bh
    from tinybh import dtypes
    from examples import ops

  def test_add(self):
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((20, 300)).astype(np.float32), rng.standard_normal((20, 300)).astype(np.float32)
    x, y, o = bh.array(a, dtypes.bf16), bh.array(b, dtypes.fp32), bh.zeros((20, 300), dtypes.bf16)
    ops.add(x, y, o).wait()
    self.assertTrue(ops._check("add bf16+fp32->bf16 [20,300]", o.numpy(), x.numpy() + b, 1e-2))

  def test_plus_one(self):
    """x + 1 on [9, 40]: exact, and the pad columns of the last column tile stay zero."""
    self.assertTrue(ops._pad(np.random.default_rng(1)))

if __name__ == "__main__": unittest.main()
