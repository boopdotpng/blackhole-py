"""On-card L1-to-L1 throughput. Run under the device lock with TT_TEST_DEVICE=1 or 2.

Targets are per worker. Matrix targets use peak FLOP/cycle. Vector targets
count issue cycles per 32 lanes (including stalls). Movement, short faces,
control and combined pipelines use fixed Blackhole silicon baselines. Keep
targets independent of the compiler under test. See ramp/7-roofline.md.
"""

import operator
import os
import unittest
from statistics import median

import ml_dtypes
import numpy as np

from tinybh import (
  L1,
  ROW_MAJOR,
  TILED,
  Broadcast,
  Buffer,
  CommandGraph,
  Tile,
  bf16,
  bfp4,
  bfp8,
  cols,
  cond,
  dst,
  f16,
  f32,
  fold,
  fp8e4m3,
  fpu,
  get_card,
  i32,
  kernel,
  l1_scope,
  log,
  loop,
  pack,
  rows,
  sfpu,
  unpack,
  where,
)
from tinybh.compiler import lregs as lr
from tinybh.runtime.abi import WALL_CLOCK_HZ

WORKERS = 4
TRIPS = 1001
FACES = 16


@kernel(cores=WORKERS)
def matmul(a, b, *, trips, fidelity=None):
  def step(_, acc):
    return fpu.mvmul(acc, unpack.b(a), unpack.a(b), fidelity=fidelity)

  return pack(fold(trips, dst.zeros((4, 4), face=a.rows), step))


@kernel(cores=WORKERS)
def stepping(a, b, *, trips, fidelity, cyclic=False, strided=False):
  def step(k, acc):
    left = a[:, k % a.shape[1]] if strided else a[k % a.shape[0]] if cyclic else a[k]
    right = b[k % b.shape[0]] if cyclic else b[k]
    return fpu.mvmul(acc, unpack.b(left), unpack.a(right), fidelity=fidelity)

  init = dst.zeros((4, 4))
  if cyclic:
    return pack(fold(trips, init, step))
  return pack(fold(trips, init, lambda _, acc: fold(a.shape[0], acc, step)))


@kernel(cores=WORKERS)
def overlapped(a, b, *, trips, k):
  def block(i, prev):
    left = a[i % 2]
    def step(_, acc):
      return fpu.mvmul(acc, unpack.b(left), unpack.a(b))

    yield pack(fold(k, dst.zeros((4, 4)), step), add=prev)

  return fold(trips, L1[Tile[f32, 4, 4]], block)


@kernel(cores=WORKERS)
def vector(x, *, trips, fn):
  return pack(fold(trips, unpack.dst(x), lambda _, v: fn(v)))


@kernel(cores=WORKERS)
def reload(x, *, trips, fn):
  # Feed fresh inputs each time, e.g. iterating exp would overflow. Peel the
  # final iteration so we can return the result without a loop-carried copy.
  for _ in loop(trips - 1):
    fn(x)
  return pack(fn(x))


@kernel(cores=WORKERS)
def store(x, *, trips, start=0, **options):
  v = unpack.dst(x)[start:]
  for _ in loop(trips - 1):
    pack(v, **options)
  return pack(v, **options)


@kernel(cores=WORKERS)
def accumulate(x, *, trips, dtype, reset=False, reread=False):
  v = unpack.dst(x)
  if reset:
    total = fold(trips, pack(-v, dtype=dtype), lambda i, prev: pack(v, add=(prev, i > 0)))
  else:
    total = fold(trips - 1, pack(v, dtype=dtype), lambda _, prev: pack(v, add=prev))
  return pack(unpack.dst(total)) if reread else total


@kernel(cores=WORKERS)
def reset_then_store(x, *, trips: i32[1:4097]):
  # One trip skips the fold. Otherwise the final iteration leaves L1_Acc enabled.
  v = unpack.dst(x)
  total = fold(trips - 1, pack(v), lambda i, prev: pack(v, add=(prev, i > 0)))
  return total, pack(v[2] - v[0])


@kernel(cores=WORKERS)
def roundtrip(x, *, trips):
  return pack(fold(trips, unpack.dst(x), lambda _, v: unpack.dst(pack(v))))


@kernel(cores=WORKERS)
def indexed_sum(x, *, trips):
  return pack(fold(trips, dst.zeros((4,)), lambda i, v: v + unpack.dst(x[i % 2])))


@kernel(cores=WORKERS)
def swap(x, *, trips):
  a, b = unpack.dst(x[:4]), unpack.dst(x[4:])
  u, v = fold(trips, (a, b), lambda _, u, v: (v, u))
  return pack(u), pack(v)


@kernel(cores=WORKERS)
def branch(x, *, trips):
  def step(i, v):
    return cond(i % 2 == 0, lambda: v * -1.0, lambda: v + 1.0)

  return pack(fold(trips, unpack.dst(x), step))


@kernel(cores=WORKERS)
def two_products(x, y, *, trips):
  def step(_, u, v):
    b = unpack.b(x)
    return fpu.mvmul(u, b, unpack.a(y[:2])), fpu.mvmul(v, b, unpack.a(y[2:]))

  u, v = fold(trips, (dst.zeros((4, 2)), dst.zeros((4, 2))), step)
  return pack(u), pack(v)


def shard(card, x, dtype, valid):
  def worker(_, col, row):
    i = col * card.grid.rows + row
    return i if i < WORKERS else None

  if dtype in (bfp4, bfp8):
    # A group of four faces shares one 64-byte exponent section.
    raw = Buffer.shard_l1(x, [card], worker)[0]
    return raw.replace(shape=(*x.shape[1:-1], 4), dtype=dtype, layout=TILED, face=16)
  src = Buffer.from_numpy(x.astype(np.float16) if dtype is f16 else x, dtype, layout=TILED, device=card)
  return Buffer.shard_l1(src, [card], worker)[0].replace(valid=valid)


def check(result, expected, rtol, atol):
  if isinstance(result, tuple):
    for buf, ref in zip(result, expected, strict=True):
      check(buf, ref, rtol, atol)
    return
  for worker in range(WORKERS):
    actual = result.numpy(worker=worker, raw=True)
    if result.dtype is bf16:
      actual = actual.view(ml_dtypes.bfloat16).astype(np.float32)
    if callable(expected):
      expected(actual, worker)
    else:
      np.testing.assert_allclose(actual, expected[worker], rtol=rtol, atol=atol, equal_nan=False, err_msg=f"worker {worker}")


@unittest.skipUnless(int(os.getenv("TT_TEST_DEVICE") or 0) > 0, "requires a locked Blackhole card")
class TestRoofline(unittest.TestCase):
  def profile(
    self, name, op, input_dtype, inputs, reference, trips, cycles, *, rtol=0, atol=0, accumulated_rtol=None, valid=None, **kwargs
  ):
    for device in range(int(os.environ["TT_TEST_DEVICE"])):
      with self.subTest(device=device, kernel=name), l1_scope():
        card = get_card(device)
        args = [shard(card, x, input_dtype, valid) for x in inputs]
        # A second check at one step catches mistakes hidden by fixed points.
        check(op(*args, trips=1, **kwargs), reference(1), rtol, atol)
        graph = CommandGraph()
        result = op.enqueue(graph, *args, trips=trips, timed=True, **kwargs)
        run = graph.compile()
        run.run(wait=True)
        samples = []
        for _ in range(9):
          run.run(wait=True)
          ((_, us),) = run.timings_us()
          samples.append(us)
        check(result, reference(trips), rtol if accumulated_rtol is None else accumulated_rtol, atol)
        goal = trips * cycles / WALL_CLOCK_HZ
        elapsed = median(samples)
        target = "peak" if op in (matmul, two_products, overlapped, stepping) else "issue" if op is vector and args[0].face[0] == 16 else "baseline"
        print(f"card {device} {target:8s} {name:20s} {elapsed:9.3f} us vs {goal:9.3f} us  {elapsed / goal - 1:+.2%}", flush=True)
        self.assertGreater(min(samples), 0)
        self.assertAlmostEqual(elapsed, goal, delta=goal * 0.02, msg=f"{name}: {samples}")

  def test_matmul(self):
    # (4*rows)x16 @ 16x64 per worker per trip, 4096 FLOP/cycle per fidelity phase.
    a, b = np.random.default_rng(41).integers(-1, 2, (2, WORKERS, 4, 16, 16)).astype(np.float32)
    product = np.einsum("wmik,wnkj->wmnij", a, b)
    # Each extra phase changes the emitted MVMUL count. Cover default selection,
    # one override for LoFi, and the separate half-height address modifiers.
    for dtype, rows, fidelity, phases in [(bf16, 16, 1, 1), (bf16, 16, None, 3), (f16, 16, None, 4), (bf16, 8, 2, 2)]:
      self.profile(
        f"{dtype.name} {rows}r phase {phases}",
        matmul,
        dtype,
        (a[:, :, :rows], b),
        lambda n: product[:, :, :, :rows] * n,
        4096,
        2 * (4 * rows) * 16 * 64 * phases // 4096,
        fidelity=fidelity,
      )

    self.profile("shared SrcB", two_products, bf16, (a, b), lambda n: (product[:, :, :2] * n, product[:, :, 2:] * n), 4096, 32 * 3)

  def test_k_stepping(self):
    rng = np.random.default_rng(29)
    def values(n):
      return rng.integers(-1, 2, (WORKERS, n, 4, 16, 16)).astype(np.float32)

    for m, n in ((64, 64), (2, 8)):
      a, b = values(m), values(n)
      products = np.einsum("wkmij,wknjl->wkmnil", a[:, np.arange(n) % m], b)
      def ref(trips, products=products):
        q, r = divmod(trips, products.shape[1])
        return products.sum(1) * q + products[:, :r].sum(1)
      self.profile(f"LoFi K {m}x{n}", stepping, bf16, (a, b), ref, 8191, 32, fidelity=1, cyclic=True)

      if m == n:
        self.profile("LoFi strided K", stepping, bf16, (a.swapaxes(1, 2), b), ref, 8191, 32, fidelity=1, cyclic=True, strided=True)

    # A header per four faces. Vary the row exponent across K and both banks.
    def encode(x, dtype):
      scale = rng.integers(0, 2, (*x.shape[:-1], 1))
      mantissa = np.where(x < 0, 12, x * 4).astype(np.uint8)
      data = mantissa << 4 if dtype is bfp8 else mantissa[..., ::2] | (mantissa[..., 1::2] << 4)
      return np.concatenate(((scale + 127).astype(np.uint8).reshape(*x.shape[:2], -1),
                             data.reshape(*x.shape[:2], -1)), axis=-1), np.ldexp(x, scale)

    for dt, phases in ((bfp4, 1), (bfp8, 2)):
      a, x = encode(values(128), dt)
      b, y = encode(values(128), dt)
      product = np.einsum("wkmij,wknjl->wmnil", x, y)
      self.profile(f"{dt.name} K walk", stepping, dt, (a, b), lambda n, product=product: n * product, 127, 128 * 32 * phases, fidelity=phases)

  def test_overlap(self):
    a, b = np.random.default_rng(42).integers(-1, 2, (2, WORKERS, 4, 16, 16)).astype(np.float32)
    product = np.einsum("wmik,wnkj->wmnij", a, b)
    k = 16
    second = np.einsum("wmik,wnkj->wmnij", b, b)
    inputs = (np.stack([a, b], axis=1), b)
    def ref(n):
      return k * (product * ((n + 1) // 2) + second * (n // 2))
    self.profile("MVMUL + PACR", overlapped, f16, inputs, ref, 513, 32 * 4 * k, k=k)

  def test_control(self):
    x = np.random.default_rng(27).integers(-8, 9, (WORKERS, 8, 16, 16)).astype(np.float32)
    self.profile("parallel copies", swap, f32, (x,), lambda n: (x[:, 4:], x[:, :4]) if n % 2 else (x[:, :4], x[:, 4:]), 4097, 262)
    # Negate, add one, negate, add one is the identity after four trips.
    self.profile(
      "cond", branch, f32, (x[:, :4],), lambda n: (-x[:, :4], 1 - x[:, :4], x[:, :4] - 1, x[:, :4])[(n - 1) % 4], 4099, 241
    )

  def test_accumulate(self):
    x = np.random.default_rng(53).integers(-1, 2, (WORKERS, 4, 16, 16)).astype(np.float32)
    # Bound the number of updates so +/-1 remains exact in the accumulator.
    for name, dtype, trips, cost, options in [
      ("pack add", f32, 4096, 36.6, {}),
      ("pack add + read", f32, 4096, 61.4, dict(reread=True)),
      ("pack add fp16", f16, 2048, 37, {}),
      ("pack reset", f32, 4096, 57.8, dict(reset=True)),
      ("pack reset bf16", bf16, 251, 185, dict(reset=True)),
    ]:
      self.profile(name, accumulate, f32, (x,), lambda n: x * n, trips, cost, dtype=dtype, **options)

    self.profile(
      "reset then store", reset_then_store, f32, (x,), lambda n: (x * max(n - 1, 1), x[:, 2:3] - x[:, :1]), 4096, 57.8
    )

  def test_pipeline(self):
    x = np.random.default_rng(31).integers(-4, 5, (WORKERS, 8, 16, 16)).astype(np.float32)
    self.profile("pack then unpack", roundtrip, f32, (x,), lambda _: x, 2048, 339)
    blocks = x.reshape(WORKERS, 2, 4, 16, 16)
    self.profile(
      "dynamic L1 + zero", indexed_sum, f32, (blocks,), lambda n: blocks[:, 0] * ((n + 1) // 2) + blocks[:, 1] * (n // 2), 2049, 205
    )

  def test_short_faces(self):
    x = np.random.default_rng(47).normal(size=(WORKERS, FACES, 16, 16)).astype(np.float32)
    for rows in (1, 2, 4, 8):
      a = x[:, :, :rows]
      self.profile(
        f"short {rows}r", vector, f32, (a,), lambda n: -a if n % 2 else a, TRIPS, 195 if rows == 8 else 99, fn=lambda v: v * -1.0
      )
    for rows, cost in [(1, 40), (8, 72)]:
      a = x[:, :, :rows]
      self.profile(f"pack {rows}r", store, f32, (a,), lambda _: a, 8192, cost)

  def test_unpack(self):
    rng = np.random.default_rng(263)
    x = rng.integers(-8, 9, (WORKERS, FACES, 16, 16)).astype(np.float32) / 4
    for name, dtype, data, fn, expected, cost in [
      ("direct", f32, x, unpack.dst, x, 139),
      ("widen", bf16, x[:, :4], unpack.dst, x[:, :4], 17.5),
      ("half widen", f16, x[:, :4], unpack.dst, x[:, :4], 121),
      ("TF32 via A", f32, x[:, :4], lambda a: unpack.dst(unpack.a(a)), x[:, :4], 34.7),
      ("transpose", bf16, x[:, :4], lambda a: unpack.dst(a, T=True), x[:, :4].swapaxes(-2, -1), 17.5),
      ("pitch 2", bf16, x[:, :8].reshape(WORKERS, 4, 2, 16, 16), lambda a: unpack.dst(a[:, 1]), x[:, 1:8:2], 17.5),
      ("ELWADD", bf16, x[:, :8], lambda a: fpu.add(unpack.b(a[:4]), unpack.a(a[4:])), x[:, :4] + x[:, 4:8], 17.5),
    ]:
      self.profile(name, reload, dtype, (data,), lambda _: expected, 8192, cost, fn=fn)

  def test_low_precision(self):
    # Exactly representable values with a different shared exponent per row.
    rng = np.random.default_rng(75)
    m = rng.integers(-7, 8, (WORKERS, 4, 16, 16))
    m[..., 0] = 4
    scale = rng.integers(-4, 5, (*m.shape[:-1], 1))
    x = np.ldexp(m.astype(np.float32) / 4, scale)
    mag = np.where(m < 0, 8 - m, m).astype(np.uint8)
    for dtype, data in [(bfp4, mag[..., ::2] | (mag[..., 1::2] << 4)), (bfp8, mag << 4)]:
      bits = np.concatenate(((scale + 127).astype(np.uint8).reshape(WORKERS, -1), data.reshape(WORKERS, -1)), axis=1)
      self.profile(dtype.name, reload, dtype, (bits,), lambda _: x, 8192, 12.2, fn=unpack.dst)
      raw = bits.reshape(WORKERS, 4, -1, 16)
      self.profile(f"pack {dtype.name}", store, f32, (x,), lambda _: raw, 8192, 40, dtype=dtype)
    bits = x.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
    self.profile("fp8e4m3", reload, fp8e4m3, (bits,), lambda _: x, 4096, 121, fn=unpack.dst)
    self.profile("pack fp8e4m3", store, f32, (x,), lambda _: bits, 8192, 25.2, dtype=fp8e4m3)

  def test_pack(self):
    x = np.random.default_rng(63).uniform(-3, 3, (WORKERS, FACES, 16, 16)).astype(np.float32)
    for name, n, options, cost in [
      ("tiled", 16, {}, 139),
      ("pack_relu", 8, dict(relu=True), 72),
      ("pack_f16", 8, dict(dtype=f16), 72),
      ("pack_bf16", 8, dict(dtype=bf16), 302),
      ("row_major", 16, dict(layout=ROW_MAJOR), 139),
      ("row_major_bf16", 8, dict(layout=ROW_MAJOR, dtype=bf16), 302),
      ("row_major_slice", 8, dict(layout=ROW_MAJOR, start=1), 72),
      ("row_major_tail", 3, dict(layout=ROW_MAJOR), 40),
    ]:
      y = x[:, options.get("start", 0) : n]
      if options.get("relu"):
        y = np.maximum(y, 0)
      if options.get("dtype") is bf16:
        y = y.astype(ml_dtypes.bfloat16).astype(np.float32)
      if options.get("dtype") is f16:
        y = y.astype(np.float16)
      if options.get("layout") is ROW_MAJOR:
        y = y.swapaxes(1, 2).reshape(WORKERS, 16, -1)
      self.profile(name, store, f32, (x[:, :n],), lambda _: y, 8192, cost, **options)

  def test_sum(self):
    x = np.random.default_rng(77).integers(-4, 5, (WORKERS, 8, 1, 16)).astype(np.float32)
    y = np.broadcast_to(x.sum((1, 3), keepdims=True), (WORKERS, 1, 1, 16))
    self.profile("sum_all", reload, f32, (x,), lambda _: y, 4096, 113, fn=lambda a: sfpu.sum(unpack.dst(a)))

    # Nonzero padding makes a missing final-lane mask observable.
    padded = x.reshape(WORKERS, 1, 8, 1, 16)
    y = np.broadcast_to(x.reshape(WORKERS, -1)[:, :117].sum(1)[:, None, None, None], (WORKERS, 1, 1, 16))
    self.profile("masked sum", reload, f32, (padded,), lambda _: y, 4096, 130, valid=(1, 117), fn=lambda a: sfpu.sum(unpack.dst(a)))

  def test_reduce_axes(self):
    x = np.random.default_rng(32).integers(-18, 15, (WORKERS, 4, 16, 16)).astype(np.float32)
    for n, fn, ref, cost in [
      (16, sfpu.sum, np.sum, 228),
      (16, sfpu.max, np.max, 245),
      (8, sfpu.sum, np.sum, 180),
      (2, sfpu.max, np.max, 115),
    ]:
      a = x[:, :, :n]
      self.profile(
        f"{fn.__name__} rows {n}",
        reload,
        f32,
        (a,),
        lambda _: ref(a, axis=2, keepdims=True),
        4096,
        cost,
        fn=lambda v: fn(unpack.dst(v), over=rows),
      )
    for fn, ref, cost in [(sfpu.sum, np.sum, 267), (sfpu.max, np.max, 289)]:
      y = np.broadcast_to(ref(x, axis=(1, 2, 3), keepdims=True), (WORKERS, 1, 1, 16))
      self.profile(f"{fn.__name__} full", reload, f32, (x,), lambda _: y, 4096, cost, fn=lambda v: fn(unpack.dst(v)))
    # Zero would be the wrong identity for an all-negative partial max.
    a = -abs(x[:, :1, :8].reshape(WORKERS, 1, 8, 1, 16)) - 1
    a[:, :, -1, :, 5:] = 10
    y = np.broadcast_to(a.reshape(WORKERS, -1)[:, :117].max(1)[:, None, None, None], (WORKERS, 1, 1, 16))
    self.profile("masked max", reload, f32, (a,), lambda _: y, 4096, 143, valid=(1, 117), fn=lambda v: sfpu.max(unpack.dst(v)))

  def test_broadcast(self):
    x = np.random.default_rng(33).integers(-8, 9, (WORKERS, 4, 16, 16)).astype(np.float32)
    r = x[:, :, :1]
    for name, data, fn, ref, cost in [
      ("row", x, lambda a: unpack.dst(a).bcast(rows, 15), x[:, :, 15:], 144),
      ("expand row", r, lambda a: unpack.dst(a, bcast=Broadcast.ROW), r, 119),
      ("column", x, lambda a: unpack.dst(a).bcast(cols), x[..., :1], 473),
      ("scalar", x, lambda a: unpack.dst(a).bcast(Broadcast.SCALAR, 6), x[:, :, 6:7, :1], 226),
    ]:
      self.profile(name, reload, f32, (data,), lambda _: np.broadcast_to(ref, x.shape), 4096, cost, fn=fn)
    y = np.broadcast_to(r[:, :1, :, 11:12], (WORKERS, 1, 1, 16))
    self.profile("elem", reload, f32, (r,), lambda _: y, 4096, 72.4, fn=lambda a: a[0].elem[11])

    def scale(a):
      v = unpack.dst(a)
      return v * sfpu.sum(v)

    self.profile("scale", reload, f32, (r,), lambda _: r * r.sum((1, 3), keepdims=True), 4096, 121, fn=scale)

  def test_dst(self):
    x = np.random.default_rng(31).integers(-18, 15, (WORKERS, 4, 16, 16)).astype(np.float32) / 4

    def saved(v):
      mask = v < 0.0
      i = v.cast(i32)
      return where(mask, abs(v), i.cast(f32))

    def typed_stack(v):
      i, mask = v.cast(i32), v < 0.
      values = dst.stack((i[2], i[0]))
      return where(dst.stack((mask[0], mask[2])), values.cast(f32), 3.)

    for name, fn, ref, cost in [
      ("typed stack", typed_stack, np.where(x[:, [0, 2]] < 0., np.trunc(x[:, [2, 0]]), 3.), 923),
      ("slice and face", lambda v: v[:1] * v + v[2], x[:, :1] * x + x[:, 2:3], 237),
      ("saved mask and i32", saved, np.where(x < 0.0, abs(x), np.trunc(x)), 1151),
      ("face reuse", lambda v: v[0] * v, x[:, :1] * x, 204),
      ("sum faces", sum, x.sum(1, keepdims=True), 141),
      ("stack", lambda v: dst.stack(v[i] for i in (2, 0, 1)), x[:, [2, 0, 1]], 124),
    ]:
      self.profile(name, reload, f32, (x,), lambda _: ref, 4096, cost, fn=lambda a: fn(unpack.dst(a)), rtol=1e-6)

  def issue(self, name, x, fn, ref, cost, **tolerance):
    def reference(n):
      y = x
      for _ in range(n):
        y = ref(y)
      return y

    self.profile(name, vector, f32, (x,), reference, TRIPS, FACES * 8 * cost, fn=fn, **tolerance)

  def test_operators(self):
    x = np.random.default_rng(31).integers(-18, 15, (WORKERS, FACES, 16, 16)).astype(np.float32) / 4
    for name, fn, ref, cost in [
      ("neg", lambda v: -v, np.negative, 3),
      ("reverse sub", lambda v: 1.0 - v, lambda v: 1.0 - v, 3),
      ("min", lambda v: sfpu.minimum(v, 0.0), lambda v: np.minimum(v, 0.0), 4),
      ("div scalar", lambda v: v / 2.0, lambda v: v / 2.0, 3),
      ("div", lambda v: v / (abs(v) + 1.0), lambda v: v / (abs(v) + 1.0), 9),
      ("reverse div", lambda v: 3.0 / (abs(v) + 1.0), lambda v: 3.0 / (abs(v) + 1.0), 9),
      ("cast", lambda v: v.cast(i32).cast(f32), np.trunc, 13),
    ]:
      self.issue(name, x, fn, ref, cost, rtol=1e-5, atol=1e-7)
    for op in (operator.lt, operator.le, operator.gt, operator.ge, operator.eq, operator.ne):
      cost = 8 if op in (operator.eq, operator.ne) else 7
      self.issue(f"where {op.__name__}", x, lambda v: where(op(v, 0.0), 1.0, -1.0), lambda v: np.where(op(v, 0.0), 1.0, -1.0), cost)

  def test_exponentials(self):
    x = np.random.default_rng(71).uniform(-10, 4, (WORKERS, FACES, 16, 16)).astype(np.float32)
    for fn, ref, cost in [
      (sfpu.exp_fast, np.exp, 518),
      (sfpu.exp2_fast, np.exp2, 518),
      (sfpu.exp, np.exp, 3400),
      (sfpu.exp2, np.exp2, 3144),
      (sfpu.log2, np.log2, 3785),
    ]:
      data = x + 11 if fn is sfpu.log2 else x
      self.profile(
        fn.__name__,
        reload,
        f32,
        (data,),
        lambda _: ref(data),
        1024,
        cost,
        fn=lambda a: fn(unpack.dst(a)),
        rtol=0.032 if fn.__name__.endswith("_fast") else 1e-5,
        atol=1e-6,
      )

  def test_stochastic_rounding(self):
    # All values are halfway between two representable neighbors. Both
    # answers must occur. Reload to avoid accumulating hardware rounding bias.
    for dt, step in [(bf16, 2.0**-7), (f16, 2.0**-10)]:
      lo = 1 + np.random.default_rng(23).integers(0, 120, (WORKERS, FACES, 16, 16)).astype(np.float32) * step

      def check_neighbors(actual, worker):
        np.testing.assert_array_equal(np.unique(actual - lo[worker]), [0.0, step])

      self.profile(
        f"stochastic {dt.name}",
        reload,
        f32,
        (lo + step / 2,),
        lambda _: check_neighbors,
        2048,
        564,
        fn=lambda v: sfpu.map(lambda a: a.stoch_round(dt).cast(f32), unpack.dst(v)),
      )

  def test_lane(self):
    x = np.random.default_rng(25).uniform(-3, 3, (WORKERS, FACES, 16, 16)).astype(np.float32)
    for name, fn, ref, cost in [
      ("abs", abs, np.abs, 3),
      ("rotate", lr.ror8, lambda v: np.roll(v, 2, axis=-1), 4),
      (
        "transpose max4",
        lambda v: lr.fold_rows(v, "max"),
        lambda v: np.repeat(v.reshape(*v.shape[:-2], 4, 4, 16).max(-2), 4, axis=-2),
        12,
      ),
      ("setexp", lambda v: lr.setexp(v, 127), lambda v: np.frexp(v)[0] * 2, 3),
      ("mantissa", lambda v: lr.exman(v).cast(f32), lambda v: np.abs(np.frexp(v)[0]) * 2.0**24, 5),
      ("maximum", lambda v: lr.maximum(v, 0.0), lambda v: np.maximum(v, 0.0), 4),
      ("lane", lambda v: v + (lr.lane() & 1).cast(f32), lambda v: v + (np.arange(16, dtype=np.int32) & 1).astype(np.float32), 9),
      ("shift", lambda v: ((v.cast(i32) << 1) >> 1).cast(f32), np.trunc, 15),
      ("trunc", lambda v: v.trunc(), np.trunc, 13),
      ("predicated", lambda v: lr.where(v < 0.0, -v, v), np.abs, 8),
      (
        "bitcast",
        lambda v: ((v.bitcast(i32) ^ 0x800000) & 0x7FFFFFFF).bitcast(f32),
        lambda v: ((v.view(np.int32) ^ 0x800000) & 0x7FFFFFFF).view(np.float32),
        4,
      ),
    ]:
      self.issue(name, x, lambda v: sfpu.map(fn, v), ref, cost)

  def test_sfpu(self):
    # Static budgets per 32 lanes, including loads/stores and dependent MAD latency.
    # Keep the reference independent of the emitted instruction count.
    x = np.random.default_rng(24).uniform(0.5, 2, (WORKERS, FACES, 16, 16)).astype(np.float32)

    def sig(v):
      return 1 / (1 + np.exp(-v))

    def gelu(v):
      return v * sig(1.59576912 * v * (1 + 0.044715 * v * v))

    for name, fn, ref, cost in [
      ("row_max", sfpu.row_max, lambda v: np.broadcast_to(v.max(-1, keepdims=True), v.shape), 13),
      ("row_mean", lambda v: sfpu.row_sum(v * 0.0625), lambda v: np.broadcast_to(v.mean(-1, keepdims=True), v.shape), 16),
      ("max_abs", lambda v: sfpu.maximum(v, v * -1.0), np.abs, 5),
      ("sub", lambda v: v - v, np.zeros_like, 3),
      ("add", lambda v: v + 1.0, lambda v: v + 1.0, 3),
      ("mul", lambda v: v * -1.0, np.negative, 3),
      ("fused_mad", lambda v: v * -1.0 + 3.0, lambda v: 3.0 - v, 3),
      ("recip", sfpu.recip, np.reciprocal, 6),
      ("sqrt", sfpu.sqrt, np.sqrt, 11),
      ("rsqrt", sfpu.rsqrt, lambda v: 1 / np.sqrt(v), 11),
      ("exp_scale", lambda v: sfpu.exp(v) * -0.25, lambda v: np.exp(v) * -0.25, 28),
      ("exp2_scale", lambda v: sfpu.exp2(v) * -0.25, lambda v: np.exp2(v) * -0.25, 26),
      ("log2_bias", lambda v: sfpu.log2(v) + 3.0, lambda v: np.log2(v) + 3.0, 30),
      ("log_bias", lambda v: log(v) + 3.0, lambda v: np.log(v) + 3.0, 32),
      ("sigmoid", sfpu.sigmoid, sig, 36),
      ("silu", sfpu.silu, lambda v: v * sig(v), 39),
      ("tanh", sfpu.tanh, np.tanh, 48),
      ("gelu", sfpu.gelu, gelu, 51),
      # Fused expressions bypass the standalone SFPLOADMACRO paths.
      ("fused_exp_fast", lambda v: sfpu.exp_fast(v) * -0.25, lambda v: np.exp(v) * -0.25, 28),
      ("fused_exp2_fast", lambda v: sfpu.exp2_fast(v) * -0.25, lambda v: np.exp2(v) * -0.25, 17),
      ("fused_recip_fast", lambda v: sfpu.recip_fast(v) * 1.5, lambda v: 1.5 / v, 6),
      ("fused_sigmoid_fast", lambda v: sfpu.sigmoid_fast(v) * 0.5, lambda v: sig(v) * 0.5, 8),
      ("fused_silu_fast", lambda v: sfpu.silu_fast(v) * 0.5, lambda v: v * sig(v) * 0.5, 9),
      ("fused_tanh_fast", lambda v: sfpu.tanh_fast(v) * 0.5, lambda v: np.tanh(v) * 0.5, 6),
      ("fused_gelu_fast", lambda v: sfpu.gelu_fast(v) * 0.5, lambda v: gelu(v) * 0.5, 9),
      ("rsqrt_fast", sfpu.rsqrt_fast, lambda v: 1 / np.sqrt(v), 7),
      ("recip_fast", sfpu.recip_fast, np.reciprocal, 1),
      ("sigmoid_fast", sfpu.sigmoid_fast, sig, 3),
      ("silu_fast", sfpu.silu_fast, lambda v: v * sig(v), 3),
      ("gelu_fast", sfpu.gelu_fast, gelu, 3),
    ]:
      fast = name.endswith("_fast")
      # Repeated reciprocal and tanh accumulate roundoff over 1001 steps.
      accumulated = {"recip": 1e-4, "tanh": 3e-4}.get(name)
      self.issue(
        name,
        x,
        fn,
        ref,
        cost,
        accumulated_rtol=accumulated,
        rtol=0.06 if fast else 1e-5,
        atol=0.02 if fast else 1e-6,
      )

  def test_tanh_fast(self):
    # Stay in the first segment of the odd LUT. Its nonzero intercept
    # changes the fixed point, so iterate the quantized line explicitly.
    x = np.random.default_rng(71).uniform(-0.45, 0.45, (WORKERS, FACES, 16, 16)).astype(np.float32)

    def reference(n):
      y = x
      for _ in range(n):
        y = y * 0.92431640625 + np.copysign(np.float32(0.00702667236328125), y)
      return y

    self.profile("tanh_fast", vector, f32, (x,), reference, TRIPS, FACES * 256 // 32, fn=sfpu.tanh_fast, atol=1e-6)
