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


@bh.kernel(cores=13)
def pull(g, x):
  w = g.l1((16, 16), x.dtype, shared=True)
  w[...] = x[g.core.id].read()
  g.barrier(g.core.col)
  return w.from_core(g.core.x, 0).read().l1_copy()


def dispatch(g, x, ids, *, capacity, rounds):
  token, router = x[g.core.id].read(), ids[g.core.id].read()
  out = g.l1((rounds, 16, 16))
  for t in g.loop(rounds):
    inbox, n = token.route(to_core=router.scalar(t), capacity=capacity)
    for i, s in g.loop(n, carry=dict(total=bh.zeros((16, 16)))): s.next(total=s.total + inbox[i])
    out[t] = s.total
  return out


@bh.kernel(cores=4)
def pipeline(g, x, *, depth):
  out, middle = g.dram(x), g.core[1:3]
  feed = g.channel((16, 16), x.dtype, depth=depth, src=0, dst=middle)
  done = g.channel((16, 16), x.dtype, depth=depth, src=middle, dst=3)
  with g.role(0):
    for i in g.loop(x.shape[0]): feed.push(x[i].read(), to=1 + i % 2)
  with g.role(middle) as rank:
    for i in g.loop(x.shape[0] // 2): done.push((feed.pop() + bh.splat(rank, (16, 16)).cast(dtypes.f32)).pack())
  with g.role(3):
    for i in g.loop(x.shape[0]): out[i] = done.pop(from_=1 + i % 2)
  return out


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

  def test_peer_transfers(self):
    p = self.check(pull, bh.Buffer((13, 16, 16), dtypes.bfp8))
    self.assertTrue(all(o.kind == "COPY" for o in p.ops))
    k = bh.kernel(dispatch, cores=7, capacity=4, rounds=3)
    self.check(k, bh.Buffer((7, 16, 16)), bh.Buffer((7, 1, 16), dtypes.i32))

    def bad(g, x, *, how):
      w = g.l1((16, 16), shared=True)
      w[...] = x.read()
      if how != "unpublished": g.barrier()
      if how == "read-only": w[...] = x.read()
      return w.remote_read(5)

    for how in ("read-only", "unpublished", "outside"):
      with self.assertRaisesRegex(ValueError, {"unpublished": "published", "outside": "inside"}.get(how, how)):
        bh.kernel(bad, cores=4, how=how).lower(bh.Buffer((16, 16)))

  def test_channels(self):
    self.check(pipeline.specialize(depth=3), bh.Buffer((50, 16, 16)))
    with self.assertRaisesRegex(ValueError, "unmatched"): pipeline.specialize(depth=3).lower(bh.Buffer((51, 16, 16)))

    def broken(g, x, *, how):
      y = g.dram(x)
      if how == "dynamic": p = g.param("p", 0, 2)
      a = g.channel((16, 16), depth=1, src=0, dst=1)
      b = g.channel((16, 16), depth=1, src=1 if how == "cycle" else 0, dst=0 if how == "cycle" else 1)
      with g.role(0):
        data = x.read()
        a.push(data, to=0 if how == "peer" else None)
        if how == "order": a.push(data)
        if how == "dynamic":
          with g.when(p): a.push(data)
        b.push(data)
      with g.role(1):
        b.pop()
        y[...] = a.pop()
        if how == "order": a.pop()
      return y

    for how, error in (("cycle", "cyclic"), ("order", "deadlock"), ("peer", "roles"), ("dynamic", "static")):
      with self.assertRaisesRegex(ValueError, error): bh.kernel(broken, cores=2, how=how).lower(bh.Buffer((16, 16)))
    with self.assertRaisesRegex(TypeError, "dtype"): bh.kernel(broken, cores=2, how="dtype").lower(bh.Buffer((16, 16), dtypes.bf16))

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

  def test_channels(self):
    data = np.arange(80 * 256, dtype=np.float32).reshape(80, 16, 16)
    x = self.upload(data)
    for depth in (1, 3):
      actual = self.keep(pipeline.specialize(depth=depth)(x)).numpy()
      np.testing.assert_array_equal(actual, data + (np.arange(80) % 2)[:, None, None])

  def test_overwritten_l1_words(self):
    @bh.kernel(cores=1)
    def reload(g, x, *, dma):
      w, out = g.l1((16, 16), dtypes.i32), g.l1((2, 1, 16), dtypes.i32)
      for i in range(2):
        if dma: x[i].read().l1_copy(to=w)
        else: w[...] = x[i].read()
        out[i] = bh.splat(w.scalar())
      return out

    @bh.kernel(cores=1)
    def indexed(g, x):
      k, data = g.l1((1, 16), dtypes.i32), x.read()
      k.store_l1(0, 1)
      a = data[k.scalar()] + 1
      k.store_l1(0, 0)
      return bh.stack(a, data[k.scalar()] + 1).pack()

    values = np.repeat(np.array([123, 123456], np.int32), 256).reshape(2, 16, 16)
    x = self.upload(values)
    for dma in (False, True):
      out = self.keep(reload.specialize(dma=dma)(x)).numpy(worker=0)
      np.testing.assert_array_equal(out, values[:, :1])
    out = self.keep(indexed(self.upload(values.astype(np.float32)))).numpy(worker=0)
    np.testing.assert_array_equal(out, values[::-1] + 1)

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

  def test_peer_transfers(self):
    data = np.arange(13 * 256, dtype=np.int32).reshape(13, 16, 16)
    out = self.keep(pull(self.upload(data)))
    rows = bh.device().grid.rows
    for w in range(13): np.testing.assert_array_equal(out.numpy(worker=w), data[w // rows * rows])

  def test_route(self):
    # A busy barrier root also receives atomic slot reservations. Mix empty
    # rounds and full fan-in to catch stale counts read by RV32 ahead of SEMWAIT.
    n, rounds = 96, 8
    data = np.broadcast_to(np.arange(1, n + 1, dtype=np.float32)[:, None, None], (n, 16, 16)).copy()
    dest = np.zeros((n, 1, 16), np.int32)
    dest[:, :, 1::2] = -1
    dest[:, 0, 2] = np.arange(n)[::-1]
    dest[:, 0, 4] = np.arange(n) % 3
    x, ids = self.upload(data), self.upload(dest)
    for cap in (1, n):
      y = self.keep(bh.kernel(dispatch, cores=n, capacity=cap, rounds=rounds)(x, ids))
      for w in range(n):
        actual = y.numpy(worker=w)
        for t in range(rounds):
          sent = data[dest[:, 0, t] == w]
          if len(sent) <= cap: np.testing.assert_array_equal(actual[t], sent.sum(axis=0))
          else: self.assertIn(actual[t, 0, 0], sent[:, 0, 0])
