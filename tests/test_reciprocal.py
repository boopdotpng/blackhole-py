import unittest
import numpy as np
from tinybh.verify.hw_arith import _arecip

class TestReciprocalSeed(unittest.TestCase):
  def test_bins(self):
    # For each interval, check the entry at both endpoints against the
    # nearest 7-bit reciprocal of the midpoint and the sharp Lean bound.
    i = np.arange(128, dtype=np.uint32)
    a = (0x3f800000 + (i << 16))[:, None] + np.array([0, 65535], dtype=np.uint32)
    x = a.view(np.float32)
    expected = np.rint(256 / (1 + (i + 0.5) / 128)) / 256
    for sign in (1, -1):
      y = _arecip(sign*x)
      np.testing.assert_array_equal(y, sign*np.broadcast_to(expected[:, None], x.shape))
      self.assertEqual(np.max(np.abs(sign*x.astype(np.float64)*y - 1)), 183/32768)

  def test_thresholds_and_sign(self):
    a = np.array([0, 0x007fffff, 0x00800000, 0x3f800000, 0x7e7fffff, 0x7e800000, 0x7f800000, 0x7fc00000], np.uint32)
    expected = np.array([0x7f800000, 0x7f800000, 0x7e7f0000, 0x3f7f0000, 0x00800000, 0, 0, 0], np.uint32)
    for sign in (0, 0x80000000):
      np.testing.assert_array_equal(_arecip((a | sign).view(np.float32)).view(np.uint32), expected | sign)
