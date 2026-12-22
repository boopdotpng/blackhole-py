"""Weight files and number formats, and Tensors of the formats numpy doesn't have. None of it needs the card"""
import json, pathlib, tempfile, unittest
import numpy as np
from tinybh import Context, Device, Tensor, dtypes
from tinybh.io import SafeTensors, from_bf16, load_safetensors, pack_bfp, repack_bf16, to_bf16, to_device, unpack_bfp

def write(path:pathlib.Path, **ts:tuple[str, np.ndarray]):
  info, blob = {"__metadata__": {"format": "pt"}}, b""
  for n,(dt,x) in ts.items():
    info[n] = {"dtype": dt, "shape": list(x.shape), "data_offsets": [len(blob), len(blob) + x.nbytes]}
    blob += x.tobytes()
  head = json.dumps(info).encode()
  path.write_bytes(len(head).to_bytes(8, "little") + head + blob)

class TestFormats(unittest.TestCase):
  def test_bf16(self):
    # nearest, ties to even: down from 1 + 1/256, up from 1 + 3/256. Overflow goes to inf, a NaN stays one
    x = np.array([1.0, 1 + 1/256, 1 + 3/256, 1 + 1/256 + 2**-20, -0.0, 1e-40, np.inf, np.finfo(np.float32).max], np.float32)
    np.testing.assert_array_equal(to_bf16(x), [0x3f80, 0x3f80, 0x3f82, 0x3f81, 0x8000, 0x0001, 0x7f80, 0x7f80])
    nans = np.array([0x7f800001, 0x7fffffff, 0xffffffff], np.uint32).view(np.float32)
    self.assertTrue(np.isnan(from_bf16(to_bf16(nans))).all())
    every = np.arange(65536, dtype=np.uint16)
    every = every[~np.isnan(from_bf16(every))]
    np.testing.assert_array_equal(to_bf16(from_bf16(every)), every)
    with self.assertRaisesRegex(TypeError, "uint16"): from_bf16(x)
  def test_repack(self):
    w = np.arange(70*32, dtype=np.uint16).reshape(70, 32)
    p = repack_bf16(w, faces=4)
    self.assertEqual(p.shape, (2, 2, 4, 16, 16))
    self.assertEqual(p[1, 1, 0, 3, 5], w[64+5, 16+3])  # [block, k face, n face, k, n]
    self.assertFalse(p[1, :, 0, :, 6:].any())  # the padding
    with self.assertRaisesRegex(ValueError, "multiple of 16"): repack_bf16(w[:, :30])
  def test_bfp(self):
    x = np.random.default_rng(0).standard_normal((3, 4, 16, 16)).astype(np.float32) * 2.0**np.random.default_rng(1).integers(-9, 9, (3, 4, 16, 1))
    x[0, 0, 0], x[0, 0, 1, 1:] = 0, -1e-9
    for bits,tol in ((8, 2**-7), (4, 2**-3)):
      with self.subTest(bits=bits):
        b = pack_bfp(x.astype(np.float32), bits)
        self.assertEqual((b.shape, b.dtype), ((3, 4*(1 + 2*bits), 16), np.uint8))
        y = unpack_bfp(b, bits)
        self.assertTrue((np.abs(y - x) <= tol*np.abs(x).max(-1, keepdims=True)).all())
        self.assertFalse((np.signbit(y) & (y == 0)).any())  # the unpacker reads a negative zero as -inf
        np.testing.assert_array_equal(pack_bfp(y, bits), b)
    # 1.0, -0.5, ...: the exponent of the row, then sign and magnitude, the low nibble first
    row = np.zeros((1, 16, 16), np.float32); row[0, 0, :2] = 1.0, -0.5
    self.assertEqual((pack_bfp(row, 4)[0, 0], pack_bfp(row, 4)[1, 0], *pack_bfp(row, 8)[1, :2]), (127, 0xa4, 0x40, 0xa0))
    with self.assertRaisesRegex(ValueError, "inf"): pack_bfp(np.full_like(row, np.inf), 8)

class TestSafeTensors(unittest.TestCase):
  def test_file(self):
    a, b, c = np.arange(12, dtype=np.float32).reshape(3, 4), to_bf16(np.linspace(-2, 2, 6, dtype=np.float32)).reshape(2, 3), np.arange(5, dtype=np.uint8)
    with tempfile.TemporaryDirectory() as d:
      write(p:=pathlib.Path(d)/"w.safetensors", c=("U8", c), a=("F32", a), b=("BF16", b))  # c first: a and b aren't aligned
      f = SafeTensors(p)
      self.assertEqual((list(f), len(f), "a" in f, "x" in f, f.metadata), (["c", "a", "b"], 3, True, False, {"format": "pt"}))
      self.assertEqual((f.dtype("b"), f.shape("b")), (dtypes.bfloat16, (2, 3)))
      np.testing.assert_array_equal(f.slice("a")[1], a[1])
      np.testing.assert_array_equal(f["b"], b)
      np.testing.assert_array_equal(f.f32("b"), from_bf16(b))
      np.testing.assert_array_equal(f.bf16("a"), to_bf16(a))
      with self.assertRaises(ValueError): f["a"][0, 0] = 1  # a view of the file
      ts = load_safetensors(p, device="HOST")
      self.assertEqual({n:(t.shape, t.dtype) for n,t in ts.items()}, {"a": ((3, 4), dtypes.float32), "b": ((2, 3), dtypes.bfloat16), "c": ((5,), dtypes.uint8)})
      for n,ref in (("a", a), ("b", from_bf16(b)), ("c", c)): np.testing.assert_array_equal(ts[n].numpy(), ref)
      self.assertEqual(list(load_safetensors(p, "b", device="HOST")), ["b"])

class TestTensor(unittest.TestCase):
  def test_lazy_default(self):
    with Context(ALLOW_DEVICE_USAGE=0):
      self.assertEqual(Device.DEFAULT, "TT")
      x = Tensor.empty(2, 256)
      self.assertEqual((x[1] + 1).device, "TT")
      self.assertEqual(Tensor.empty(1, device="TT:1").device, "TT:1")
      data = Tensor(np.arange(8, dtype=np.int32)).contiguous()
      self.assertEqual(data.device, "TT")
      linear, _ = data.linear_with_externs()
      self.assertEqual([(c.src[1].device, c.src[2].device) for c in linear.src], [("TT", "HOST")])

  def test_no_numpy_dtype(self):
    x = np.array([[1.5, -2.25], [np.inf, 0.0]], np.float32)
    t = to_device(to_bf16(x), dtypes.bfloat16, "HOST")
    self.assertEqual(t.numpy().dtype, np.float32)
    np.testing.assert_array_equal(t.numpy(), x)
    self.assertEqual(t.tolist(), x.tolist())
    self.assertEqual(to_device(to_bf16(x[:1, :1]), dtypes.bfloat16, "HOST").item(), 1.5)
    np.testing.assert_array_equal(Tensor(to_bf16(x), device="HOST").realize().bitcast(dtypes.bfloat16).numpy(), x)
    self.assertEqual(to_device(np.array([0x38, 0xc0, 0x01], np.uint8), dtypes.fp8e4m3, "HOST").tolist(), [1.0, -2.0, 2**-9])
    with self.assertRaisesRegex(ValueError, "aren't"): to_device(x, dtypes.bfloat16, "HOST")

if __name__ == "__main__": unittest.main()
