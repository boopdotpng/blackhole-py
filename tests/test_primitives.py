"""Device programs that exercise RV32 state, lane permutations and worker communication."""
import os
import unittest
import numpy as np
import tinybh as bh
from tinybh import dtypes
from tinybh.compiler.uir import parse_uir, print_uir


@bh.kernel(cores=1)
def prefix(g, counts):
  limit = g.param("limit", 0, 33)
  x, offsets = counts.read(), g.l1(counts)
  for i, s in g.while_loop(lambda i, s: (s.total < limit) & (x.scalar(i) != 0), max_trips=8, carry=dict(total=0, a=3, b=-2)):
    offsets.store_l1(i, s.total)
    s.next(total=s.total + x.scalar(i), a=s.b, b=s.a)
  for j, v in enumerate((s.total, s.a, s.b)): g.store_l1(offsets, 8 + j, v)
  offsets.store_l1(11, offsets.scalar(8))
  return offsets


@bh.kernel(cores=1)
def traverse(g, data, steps):
  n = g.param("n", 0, 10)
  for i, s in g.while_loop(lambda i, s: s.offset < n, max_trips=5, carry=dict(offset=0, acc=bh.zeros((16, 16)))):
    s.next(offset=s.offset + steps[i].read(depth=1).scalar(), acc=s.acc + data[s.offset].read())
  return s.acc.pack()


@bh.kernel(cores=1)
def nested(g, data):
  for i, s in g.loop(g.param("n", 0, 9), carry=dict(index=0)):
    for j, b in g.loop(i + 1, carry=dict(count=s.index)): b.next(count=b.count + 1)
    s.next(index=b.count)
  return data[s.index].read()


@bh.kernel(cores=1)
def shuffle(g, data, *, op, args=()): return getattr(data.read(), op)(*args).pack()


@bh.kernel(cores=1)
def rotary(g, data, cos, sin): return data.read().rope(cos.read(), sin.read()).pack()


class TestPrimitives(unittest.TestCase):
  def check(self, kernel, *specs):
    p = kernel.lower(*specs, to="trace")
    text = print_uir(p)
    parsed = parse_uir(text)
    self.assertEqual(print_uir(parsed), text)
    self.assertEqual(parsed.lower().binary, p.lower().binary)
    return p

  def test_rv32_roundtrip(self):
    self.check(prefix, bh.Buffer((16, 16), dtypes.i32))
    self.check(traverse, bh.Buffer((9, 16, 16)), bh.Buffer((5, 16, 16), dtypes.i32))
    self.check(nested, bh.Buffer((40, 16, 16)))

  def test_shuffles(self):
    x = bh.Buffer((3, 16, 16))
    for op, args in (("shift_rows", (3,)), ("shift_cols", (-7,)), ("sort", ()), ("swap_adjacent", ())):
      self.check(shuffle.specialize(op=op, args=args), x)
    self.check(rotary, x, x, x)
    with self.assertRaises(ValueError): shuffle.specialize(op="sort_step", args=(8, 4)).lower(x)
    with self.assertRaises(TypeError): shuffle.specialize(op="sort").lower(bh.Buffer(x.shape, dtypes.i32))

  def test_rv32_guards(self):
    g = bh.Graph("bad", cores=1)
    with self.assertRaisesRegex(ValueError, "max_trips"): g.while_loop(True, max_trips=g.core.id)
    with self.assertRaises(TypeError): g.l1((16, 16)).store_l1(0, 1)
    with self.assertRaises(IndexError): g.l1((16, 16), dtypes.i32).store_l1(256, 1)

    @bh.kernel(cores=1)
    def stale(g, x):
      for _, s in g.loop(5, carry=dict(a=1)):
        inside = s.a
        s.next(a=s.a + 1)
      return x[inside].read()

    @bh.kernel(cores=1)
    def racy(g, x):
      for _ in g.while_loop(x.scalar(), max_trips=8): x.store_l1(0, 0)

    with self.assertRaisesRegex(ValueError, "escapes"): stale.lower(bh.Buffer((8, 16, 16)))
    with self.assertRaisesRegex(ValueError, "condition reads"): racy.lower(bh.l1((16, 16), dtypes.i32))


@unittest.skipUnless(int(os.getenv("TT_TEST_DEVICE") or 0), "requires a locked Blackhole card")
class TestSilicon(unittest.TestCase):
  def keep(self, x):
    self.addCleanup(x.free)
    return x

  def upload(self, x): return self.keep(bh.Buffer.from_numpy(x, device=0, layout=bh.TILED))

  def test_prefix(self):
    for length in (0, 5, 8):
      counts = np.full((16, 16), 2, np.int32)
      counts[0, length] = 0
      buf = self.upload(counts)
      for limit in (0, 1, 6, 32):
        out = self.keep(prefix(buf, limit=limit)).numpy(worker=0)[0]
        n = min((limit + 1) // 2, length, 8)
        np.testing.assert_array_equal(out[:n], 2 * np.arange(n))
        np.testing.assert_array_equal(out[8:12], [2 * n, *([-2, 3] if n % 2 else [3, -2]), 2 * n])

  def test_traverse(self):
    data = np.arange(40 * 256, dtype=np.float32).reshape(40, 16, 16)
    x, steps = self.upload(data), self.upload(np.full((5, 16, 16), 2, np.int32))
    for n in (0, 1, 3, 5, 8):
      np.testing.assert_array_equal(self.keep(traverse(x, steps, n=n)).numpy(worker=0), data[:n:2].sum(axis=0))
      np.testing.assert_array_equal(self.keep(nested(x, n=n)).numpy(worker=0), data[n * (n + 1) // 2])

  def test_shifts_and_bitonic_sort(self):
    rng = np.random.default_rng(4)
    for rows in (1, 8, 16):
      x = rng.standard_normal((3, rows, 16), dtype=np.float32)
      data = self.upload(x)
      def apply(op, *args): return self.keep(shuffle.specialize(op=op, args=args)(data)).numpy(worker=0)
      np.testing.assert_array_equal(apply("swap_adjacent"), x[..., np.arange(16) ^ 1])
      np.testing.assert_array_equal(apply("sort"), np.sort(x))
      for axis, op in ((1, "shift_rows"), (2, "shift_cols")):
        for k in (-15, -6, -1, 0, 1, 3, 4, 9, 16):
          ref = np.roll(x, k, axis=axis)
          ref.swapaxes(axis, 0)[slice(k) if k >= 0 else slice(k, None)] = 0
          np.testing.assert_array_equal(apply(op, k), ref)

  def test_rotary(self):
    rng = np.random.default_rng(31)
    x = rng.standard_normal((3, 16, 16), dtype=np.float32)
    angles = rng.standard_normal((3, 16, 8), dtype=np.float32).repeat(2, axis=-1)
    c, s = np.cos(angles), np.sin(angles)
    out = self.keep(rotary(*map(self.upload, (x, c, s))))
    ref = x[..., np.arange(16) ^ 1] * s
    ref[..., ::2] *= -1
    np.testing.assert_allclose(out.numpy(worker=0), x * c + ref, rtol=1e-5, atol=1e-6)
