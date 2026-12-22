"""Weight files (safetensors) and Blackhole number formats (bf16, bfp8, bfp4, repack_bf16)."""
import json, pathlib, tempfile, unittest
import numpy as np
from tinybh.dtype import dtypes
from tinybh.io import SafeTensors, from_bf16, load_safetensors, pack_bfp, repack_bf16, to_bf16, unpack_bfp
from tinybh.sys import visible_cards

def write(path:pathlib.Path, **ts:tuple[str, np.ndarray]):
  info, blob = {"__metadata__": {"format": "pt"}}, b""
  for n, (dt, x) in ts.items():
    info[n] = {"dtype": dt, "shape": list(x.shape), "data_offsets": [len(blob), len(blob) + x.nbytes]}
    blob += x.tobytes()
  head = json.dumps(info).encode()
  path.write_bytes(len(head).to_bytes(8, "little") + head + blob)

class TestFormats(unittest.TestCase):
  def test_bf16(self):
    x = np.array([1.0, 1 + 1/256, 1 + 3/256, 1 + 1/256 + 2**-20, -0.0, 1e-40, np.inf, np.finfo(np.float32).max], np.float32)
    np.testing.assert_array_equal(to_bf16(x), [0x3f80, 0x3f80, 0x3f82, 0x3f81, 0x8000, 0x0001, 0x7f80, 0x7f80])
    nans = np.array([0x7f800001, 0x7fffffff, 0xffffffff], np.uint32).view(np.float32)
    self.assertTrue(np.isnan(from_bf16(to_bf16(nans))).all())
    every = np.arange(65536, dtype=np.uint16)
    every = every[~np.isnan(from_bf16(every))]
    np.testing.assert_array_equal(to_bf16(from_bf16(every)), every)
    with self.assertRaisesRegex(TypeError, "uint16"): from_bf16(x)

  def test_repack(self):
    w = np.arange(70 * 32, dtype=np.uint16).reshape(70, 32)
    p = repack_bf16(w, faces=4)
    self.assertEqual(p.shape, (2, 2, 4, 16, 16))
    self.assertEqual(p[1, 1, 0, 3, 5], w[64 + 5, 16 + 3])
    self.assertFalse(p[1, :, 0, :, 6:].any())
    with self.assertRaisesRegex(ValueError, "multiple of 16"): repack_bf16(w[:, :30])

  def test_bfp(self):
    x = np.random.default_rng(0).standard_normal((3, 4, 16, 16)).astype(np.float32) * 2.0**np.random.default_rng(1).integers(-9, 9, (3, 4, 16, 1))
    x[0, 0, 0], x[0, 0, 1, 1:] = 0, -1e-9
    for bits, tol in ((8, 2**-7), (4, 2**-3)):
      with self.subTest(bits=bits):
        b = pack_bfp(x.astype(np.float32), bits)
        self.assertEqual((b.shape, b.dtype), ((3, 4 * (1 + 2 * bits), 16), np.uint8))
        y = unpack_bfp(b, bits)
        self.assertTrue((np.abs(y - x) <= tol * np.abs(x).max(-1, keepdims=True)).all())
        self.assertFalse((np.signbit(y) & (y == 0)).any())
        np.testing.assert_array_equal(pack_bfp(y, bits), b)
    row = np.zeros((1, 16, 16), np.float32); row[0, 0, :2] = 1.0, -0.5
    self.assertEqual((pack_bfp(row, 4)[0, 0], pack_bfp(row, 4)[1, 0], *pack_bfp(row, 8)[1, :2]), (127, 0xa4, 0x40, 0xa0))
    with self.assertRaisesRegex(ValueError, "inf"): pack_bfp(np.full_like(row, np.inf), 8)

class TestSafeTensors(unittest.TestCase):
  def test_file(self):
    a, b, c = np.arange(12, dtype=np.float32).reshape(3, 4), to_bf16(np.linspace(-2, 2, 6, dtype=np.float32)).reshape(2, 3), np.arange(5, dtype=np.uint8)
    with tempfile.TemporaryDirectory() as d:
      write(p := pathlib.Path(d) / "w.safetensors", c=("U8", c), a=("F32", a), b=("BF16", b))
      f = SafeTensors(p)
      self.assertEqual((list(f), len(f), "a" in f, "x" in f, f.metadata), (["c", "a", "b"], 3, True, False, {"format": "pt"}))
      self.assertEqual((f.dtype("b"), f.shape("b")), (dtypes.bfloat16, (2, 3)))
      np.testing.assert_array_equal(f.slice("a")[1], a[1])
      np.testing.assert_array_equal(f["b"], b)
      np.testing.assert_array_equal(f.f32("b"), from_bf16(b))
      np.testing.assert_array_equal(f.bf16("a"), to_bf16(a))
      with self.assertRaises(ValueError): f["a"][0, 0] = 1
      if visible_cards():
        from tinybh.card import Card
        card = Card(0)
        try:
          ts = load_safetensors(p, device=card)
          self.assertEqual({n: (t.shape, t.dtype) for n, t in ts.items()},
                           {"a": ((3, 4), dtypes.float32), "b": ((2, 3), dtypes.bfloat16), "c": ((5,), dtypes.uint8)})
          np.testing.assert_array_equal(ts["a"].numpy(), a)
          np.testing.assert_array_equal(ts["b"].numpy(), b)
          np.testing.assert_array_equal(ts["c"].numpy(), c)
        finally:
          card.close()

if __name__ == "__main__": unittest.main()
