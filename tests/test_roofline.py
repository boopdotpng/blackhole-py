"""Single-core Blackhole Tensix compute roofline & full compiler verification suite.

Organized into five hardware groups (all 1-core, direct L1 I/O) plus offline codegen checks:
  1. Unpack   (Dst, SrcA; every dtype; TILED & ROW_MAJOR; short faces; transpose; pitch)
  2. Pack     (every dtype; TILED & ROW_MAJOR; short faces; ReLU/ReLU6; edge mask & -inf; L1_Acc)
  3. FPU      (elwadd/elwsub/elwmul & mvmul; SrcA+SrcB; every dtype & mixed; .T; fidelity 1..4; K-stepping)
  4. SFPU     (SFPLOADMACRO, unary/binary/transcendentals, i32, compound bools, intrinsics, reductions/bcast/shuffles,
               weird fusions, allocator/spill/split torture tests, mixed random DAG fuzzer)
  5. Control  (loops incl. 0-trip, while_loop, when/otherwise, view, blocks, mutated inputs, jit/Variable,
               Dst half-rotation, L1 rings, feedback, format switch, raw_kernel)

Every timed test measures steady-state cycles `(time(hi) - time(lo)) / (hi - lo)` against
`Steady(hw_floor, limit)`: `hw_floor` is the theoretical silicon minimum, `limit` is the
current-compiler regression ceiling, so faster refactors pass and improve `% of hw`.
"""
from __future__ import annotations

import itertools
import operator
import os
from dataclasses import dataclass
from math import ceil
from statistics import median

import ml_dtypes
import numpy as np
import pytest

import tinybh as bh
from extra.bfp import pack_bfp4, pack_bfp8, unpack_bfp4, unpack_bfp8
from tinybh import dtypes
from tinybh.dtype import DType
from tinybh.autogen import cfg
from tinybh.autogen import tensix as tt
from tinybh.compiler.authored import build_kernel
from tinybh.compiler.ir import MATH, PACK, UNPACK
from tinybh.runtime import Cluster, Queue
from tinybh.runtime.abi import WALL_CLOCK_HZ

O = tt.TensixOp
TRIPS = 1001
FACES = 16
L1_BW = 128.0  # Nominal Blackhole per-port L1 datapath (1024-bit = 128 B/cycle).

HAVE_DEVICE = bool(int(os.getenv("TT_TEST_DEVICE") or 0) or os.getenv("TT_DEVICES"))
hw = pytest.mark.skipif(not HAVE_DEVICE, reason="set TT_TEST_DEVICE=1 or TT_DEVICES=<id> for Blackhole hardware")


@dataclass(frozen=True)
class Steady:
  floor: float  # True hardware minimum in cycles/trip.
  limit: float  # Tight current-compiler upper bound in cycles/trip.


def _dtype_face_bytes(dtype, rows=16):
  if dtype is dtypes.bfp4: return 144
  if dtype is dtypes.bfp8: return 272
  return rows * 16 * dtype.itemsize


def pack_floor(faces, *, rows=16, dtype=dtypes.f32, row_major=False, start=0):
  pacrs = rows * ((start % 4 + faces + 3) // 4) if row_major else faces * ((rows + 3) // 4)
  nbytes = faces * _dtype_face_bytes(dtype, rows)
  return max(nbytes / L1_BW, pacrs * (1.0 if dtype is dtypes.fp8e4m3 else 2.0) if rows >= 4 else float(pacrs))


def matrix_bound(m, n, height, phases, a_dt=dtypes.bf16, b_dt=dtypes.bf16, *, limit=None):
  math = max(6, m * n * ((height + 7) // 8)) * phases
  payload = max(n * _dtype_face_bytes(b_dt, 16), m * _dtype_face_bytes(a_dt, height))
  floor = max(math, payload / L1_BW)
  if limit is None:
    unpack_cycles = max(payload / 118.15, 2 * m + 3 if height < 16 else 0)
    if height in (2, 8) and m > 1 and unpack_cycles > math:
      unpack_cycles += 1
    limit = max(math, ceil(unpack_cycles))
  return Steady(floor, limit)


def elw_floor(faces, phases, a_dt, b_dt=None):
  b_dt = a_dt if b_dt is None else b_dt
  payload = max(faces * _dtype_face_bytes(a_dt), faces * _dtype_face_bytes(b_dt))
  return max(2 * faces * phases, payload / L1_BW)


FAST_MACROS = {"recip": (1, 1), "tanh": (1, 1), "sigmoid": (3, 1), "silu": (3, 1), "gelu": (3, 1), "exp": (19, 16), "exp2": (19, 16)}


def fast(name): return operator.methodcaller(name, fast=True)


def sig(v): return 1 / (1 + np.exp(-np.clip(v, -40, 40)))


def gelu(v): return v * sig(1.59576912 * v * (1 + 0.044715 * v * v))


def exact_lut6(v, name):
  from tinybh.compiler import sfpu as _sfpu
  slopes, offsets, cut, odd = _sfpu._LUTS[name]
  av = np.abs(v).astype(np.float32)
  # Hardware SFPLUTFP32 breakpoints: cut=3 -> [0.5, 1, 1.5, 2, 3], cut=4 -> [0.5, 1, 1.5, 2, 4]
  edges = (0.5, 1.0, 1.5, 2.0, float(cut))
  idx = np.searchsorted(edges, av, side="right")
  s = np.asarray(slopes, dtype=np.float32)[idx]
  b = np.asarray(offsets, dtype=np.float32)[idx]
  out = s * av + b
  if odd: out = np.copysign(out, v)
  if name == "sigmoid_fast": out = out + 0.5
  elif name in ("silu_fast", "gelu_fast"): out = v * 0.5 + out
  return out.astype(np.float32)


# ---- Fixtures & single-core L1 measurement harness ----

@pytest.fixture(scope="session")
def card():
  cl = Cluster([0], eth=False)
  return cl[0]


def upload_l1(card, x, dtype, *, layout=bh.TILED, valid=None, tilize=False):
  if dtype in dtypes.bfps:
    raw, spec = bh.Buffer.pack_numpy(x, dtype, layout=layout)
    buf = bh.Buffer.l1(spec, device=card, cores=1)
    card.at(card.workers[0], buf.mem.addr).mv[:buf.nbytes] = raw.tobytes()
    return buf.replace(valid=valid) if valid is not None else buf
  if dtype is dtypes.f16 and x.dtype != np.float16:
    x = x.astype(np.float16)
  elif dtype is dtypes.fp8e4m3 and x.dtype != np.uint8:
    x = x.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
  buf = bh.Buffer.from_numpy(x, dtype, device=card, layout=None if tilize else layout, tilize=tilize, l1=True, cores=1)
  return buf.replace(valid=valid) if valid is not None else buf


def read_l1(buf):
  raw = buf.numpy(worker=0, raw=True)
  if buf.dtype is dtypes.bf16:
    return raw.view(ml_dtypes.bfloat16).astype(np.float32)
  return raw


def check(result, expected, rtol=0, atol=0):
  if isinstance(result, tuple):
    for buf, ref in zip(result, expected, strict=True):
      check(buf, ref, rtol, atol)
    return
  actual = read_l1(result)
  if callable(expected):
    expected(actual)
  else:
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, equal_nan=False)


def measure(card, name, enqueue, reference, hi, budget: Steady, *, lo=None, rtol=0, atol=0):
  lo = max(1, hi // 4) if lo is None else lo

  def sample(n):
    graph = Queue()
    result = enqueue(graph, n)
    run = graph.compile()
    try:
      run.run(wait=True)
      samples = []
      for _ in range(9):
        run.run(wait=True)
        ((_, us),) = run.timings_us()
        samples.append(us)
      check(result, reference(n), rtol, atol)
      assert min(samples) > 0
      return median(samples)
    finally:
      for b in (result if isinstance(result, tuple) else (result,)):
        if isinstance(b, bh.Buffer): b.free()

  elapsed = sample(hi) - sample(lo)
  assert elapsed > 0, f"{name}: non-positive steady-state time {elapsed}"
  actual = elapsed * WALL_CLOCK_HZ / (hi - lo)
  print(f"card {card.node} {name:30s} {actual:8.2f} cyc  floor {budget.floor:7.2f}  limit {budget.limit:7.2f}  "
        f"{budget.floor / actual:5.1%} of hw", flush=True)
  assert actual >= budget.floor * 0.98, f"{name}: {actual:.2f} < floor {budget.floor:.2f} (floor wrong or loop DCE'd)"
  assert actual <= budget.limit * 1.02, f"{name}: {actual:.2f} > limit {budget.limit:.2f}"
  return actual


def profile(card, name, builder, input_dtype, inputs, reference, hi, budget: Steady, *,
            rtol=0, atol=0, accumulated_rtol=None, valid=None, in_layout=bh.TILED, dynamic=False, check_one=True, **kwargs):
  template = bh.kernel(builder, cores=1, **kwargs)
  expected = reference if callable(reference) else (lambda _n, r=reference: r)

  def bind(n):
    return (template, dict(trips=n)) if dynamic else (template.specialize(trips=n), {})

  dts = input_dtype if isinstance(input_dtype, tuple) else (input_dtype,) * len(inputs)
  lays = in_layout if isinstance(in_layout, tuple) else (in_layout,) * len(inputs)
  args = [upload_l1(card, x, dt, layout=lay, valid=valid) for x, dt, lay in zip(inputs, dts, lays, strict=True)]
  try:
    if check_one:
      k1, sc1 = bind(1)
      res1 = k1(*args, **sc1)
      try: check(res1, expected(1), rtol, atol)
      finally:
        for b in (res1 if isinstance(res1, tuple) else (res1,)):
          if isinstance(b, bh.Buffer): b.free()

    def enqueue(graph, n):
      k, sc = bind(n)
      return k.enqueue(graph, *args, timed=True, **sc)

    return measure(card, name, enqueue, expected, hi, budget, rtol=rtol if accumulated_rtol is None else accumulated_rtol, atol=atol)
  finally:
    for a in args: a.free()


# ---- Shared kernel builders ----

def reload(g, x, *, trips, op=None, load=None, via_srca=False, via_srcb=False):
  def step():
    v = g._dst(load(x) if load else x, via_srca=via_srca, via_srcb=via_srcb)
    return g._dst(op(v)) if op else v
  for _ in g.loop(trips - 1): step()
  return step().pack()


def store(g, x, *, trips, start=0, **options):
  v = g._dst(x)[start:] if start else x
  for _ in g.loop(trips - 1): v.pack(**options)
  return v.pack(**options)


def vector(g, x, *, trips, op):
  for _, c in g.loop(trips, carry=dict(v=x)): c.next(v=op(c.v))
  return c.v.pack()


def matmul(g, a, b, *, trips=None, fidelity=None, T=False):
  if trips is None: trips = g.param("trips", 0, 8193)
  initial = bh.zeros((a.shape[0], b.shape[0], a.rows, 16))
  for _, c in g.loop(trips, carry=dict(acc=initial)):
    c.next(acc=c.acc + a.matmul(b, T=T, fidelity=fidelity))
  return c.acc.pack()


def stepping(g, a, b, *, trips, fidelity, cyclic=False, strided=False):
  initial = bh.zeros((4, 4, 16, 16))
  if cyclic:
    for k, c in g.loop(trips, carry=dict(acc=initial)):
      left = a[:, k % a.shape[1]] if strided else a[k % a.shape[0]]
      c.next(acc=c.acc + left.matmul(b[k % b.shape[0]], fidelity=fidelity))
  else:
    for _, c in g.loop(trips, carry=dict(acc=initial)):
      for k, inner in g.loop(a.shape[0], carry=dict(acc=c.acc)):
        inner.next(acc=inner.acc + a[k].matmul(b[k], fidelity=fidelity))
      c.next(acc=inner.acc)
  return c.acc.pack()


def irregular(g, a, b, *, trips):
  for i, c in g.loop(trips, carry=dict(acc=bh.zeros((4, 4, 16, 16)))):
    j = (i * 3) % a.shape[0]
    c.next(acc=c.acc + a[j].matmul(b[j], fidelity=1))
  return c.acc.pack()


def two_products(g, x, y, *, trips, share_a=False):
  shape = (2, 4, 16, 16) if share_a else (4, 2, 16, 16)
  for _, c in g.loop(trips, carry=dict(u=bh.zeros(shape), v=bh.zeros(shape))):
    if share_a:
      c.next(u=c.u + x[:2] @ y, v=c.v + x[2:] @ y)
    else:
      c.next(u=c.u + x @ y[:2], v=c.v + x @ y[2:])
  return c.u.pack(), c.v.pack()


def overlapped(g, a, b, *, trips, k, negate=False):
  shape = (a.shape[1], b.shape[0], 16, 16)
  total = g.l1(shape)
  for i in g.loop(trips):
    for _, c in g.loop(k, carry=dict(acc=bh.zeros(shape))):
      c.next(acc=c.acc + a[i % 2] @ b)
    total[...] += -c.acc if negate else c.acc
  return total


def accumulate(g, x, *, trips, dtype, reset=False, reread=False):
  total = g.l1(x.shape, dtype)
  total[...] = -x if reset else x
  for i in g.loop(trips if reset else trips - 1):
    x.pack(to=total, add=i > 0 if reset else True, round=True)
  return total.pack() if reread else total


def reset_then_store(g, x):
  trips = g.param("trips", 1, 4097)
  total = g.l1(x.shape)
  total[...] = x
  for i in g.loop(trips - 1): x.pack(to=total, add=i > 0)
  return total, (x[2] - x[0]).pack()


def two_maps(g, x, *, trips):
  for _, c in g.loop(trips, carry=dict(u=x[:8], v=x[8:])):
    c.next(u=-c.u, v=abs(c.v))
  return c.u.pack(), c.v.pack()


def format_switch(g, a, b, *, trips):
  x, y = g.l1(a.shape), g.l1(b.shape, dtypes.f16)
  x[...], y[...] = a, b
  for _ in g.loop(trips - 1):
    a.pack(to=x, add=True)
    b.pack(to=y, add=True)
  return x, y


def roundtrip(g, x, *, trips):
  for _, c in g.loop(trips, carry=dict(v=x)): c.next(v=c.v.pack())
  return c.v.pack()


def indexed_sum(g, x, *, trips):
  for i, c in g.loop(trips, carry=dict(total=bh.zeros((4, 16, 16)))):
    c.next(total=c.total + x[i % 2])
  return c.total.pack()


def swap(g, x, *, trips):
  for _, c in g.loop(trips, carry=dict(u=x[:4], v=x[4:])): c.next(u=c.v, v=c.u)
  return c.u.pack(), c.v.pack()


def branch(g, x, *, trips):
  for i, c in g.loop(trips, carry=dict(v=x)):
    c.next(v=(i % 2 == 0).where(c.v * -1., c.v + 1.))
  return c.v.pack()


def nested_maps(g, x):
  trips = g.param("trips", 1, 8194)
  for _, c in g.loop(trips, carry=dict(u=x[:4], v=x[4:])):
    for _, a in g.loop(3, carry=dict(v=c.u)): a.next(v=1. - a.v)
    for _, b in g.loop(2, carry=dict(v=c.v)): b.next(v=2. - b.v)
    c.next(u=a.v, v=b.v)
  return c.u.pack(), c.v.pack()


def residual_mma(g, a, b, bias, *, trips):
  residual = g._dst(bias)
  total = g.l1(bias.shape)
  for i in g.loop(trips):
    for _, c in g.loop(4, carry=dict(acc=bh.zeros(bias.shape))):
      c.next(acc=c.acc + a[i % 2] @ b)
    total[...] += c.acc + residual
  return total


def changing_store(g, x, *, trips, stages, dtype):
  for _, c in g.loop(trips, carry=dict(v=x)): c.next(v=-c.v.pack(dtype, depth=stages))
  return c.v.pack()


def changing_pack(g, x, *, trips, dtype):
  total = g.l1((4, 16, 16), dtype)
  for i in g.loop(trips): x[i % 2].pack(to=total, add=i > 0)
  return total


def rms_norm(v): return v * ((v * v).sum() * (1 / 64) + 1e-5).rsqrt(fast=True)
def softmax(v):
  e = (v - v.max()).exp(fast=True)
  return e * e.sum().recip(fast=True)
def four_live(v):
  a, b, c, d = v[0], v[1], v[2], v[3]
  return (a * b + c * d) * (a * c + b * d) + (a * d + b * c)
def typed_stack(v):
  i, mask = v.cast(dtypes.i32), v < 0.
  values = bh.stack(i[2], i[0])
  return bh.stack(mask[0], mask[2]).where(values.cast(dtypes.f32), 3.)


# =============================================================================
# GROUP 1: UNPACK (Dst & SrcA, all dtypes, TILED & ROW_MAJOR, short, .T, pitch)
# =============================================================================

@hw
@pytest.mark.parametrize("dtype,faces,limit", [
  # Direct L1 -> Dst (32-bit exact copy)
  (dtypes.f32, 1, 10.0), (dtypes.f32, 2, 18.0), (dtypes.f32, 3, 27.0),
  (dtypes.f32, 4, 36.0), (dtypes.f32, 8, 71.0), (dtypes.f32, 16, 142.0),
  (dtypes.i32, 16, 142.0), (dtypes.u32, 16, 142.0),
  # Narrow L1 -> SrcA -> MOVA2D -> Dst32b
  (dtypes.bf16, 1, 5.5), (dtypes.bf16, 2, 10.0), (dtypes.bf16, 3, 14.5), (dtypes.bf16, 4, 19.0),
  (dtypes.f16, 4, 125.0),
  (dtypes.fp8e4m3, 4, 125.0),
], ids=lambda v: v.name if isinstance(v, DType) else str(v))
def test_unpack_tiled(card, dtype, faces, limit):
  rng = np.random.default_rng(263 + faces)
  if dtype in (dtypes.i32, dtypes.u32):
    bits = rng.integers(0, 2**32, (faces, 16, 16), dtype=np.uint32)
    data = bits.view(np.int32) if dtype is dtypes.i32 else bits
    ref = data
  elif dtype is dtypes.fp8e4m3:
    x = rng.integers(-8, 9, (faces, 16, 16)).astype(np.float32) / 4
    data, ref = x.astype(ml_dtypes.float8_e4m3fn).view(np.uint8), x
  else:
    data = rng.integers(-8, 9, (faces, 16, 16)).astype(np.float32) / 4
    ref = data
  floor = faces * _dtype_face_bytes(dtype) / L1_BW
  profile(card, f"unpack tiled {dtype.name} {faces}f", reload, dtype, (data,), ref, 4096, Steady(floor, limit))


@hw
@pytest.mark.parametrize("dtype,nf,limit", [
  (dtypes.bfp4, 1, 4.5), (dtypes.bfp4, 2, 6.5), (dtypes.bfp4, 3, 8.5), (dtypes.bfp4, 4, 11.0),
  (dtypes.bfp8, 1, 4.5), (dtypes.bfp8, 2, 6.5), (dtypes.bfp8, 3, 9.5), (dtypes.bfp8, 4, 11.5),
], ids=lambda v: v.name if isinstance(v, DType) else str(v))
def test_unpack_bfp(card, dtype, nf, limit):
  rng = np.random.default_rng(75 + nf)
  # Real varied mantissas + per-row exponents (verified via bit-exact extra/bfp.py).
  x = rng.uniform(-4, 4, (nf, 16, 16)).astype(np.float32) * (2.0 ** rng.integers(-3, 4, (nf, 16, 1)))
  raw = (pack_bfp8 if dtype is dtypes.bfp8 else pack_bfp4)(x, group=nf)
  ref = (unpack_bfp8 if dtype is dtypes.bfp8 else unpack_bfp4)(raw, group=nf)
  floor = nf * _dtype_face_bytes(dtype) / L1_BW
  profile(card, f"unpack {dtype.name} {nf}f", reload, dtype, (raw,), ref, 8192, Steady(floor, limit))


@hw
@pytest.mark.parametrize("rows,limit", [(1, 35.0), (2, 35.0), (4, 37.0), (8, 72.0)])
def test_unpack_short_faces(card, rows, limit):
  x = np.random.default_rng(47 + rows).normal(size=(FACES, rows, 16)).astype(np.float32)
  floor = max(FACES * rows * 64 / L1_BW, 2.0 * FACES)
  profile(card, f"unpack f32 {FACES}x{rows}r", reload, dtypes.f32, (x,), x, 8192, Steady(floor, limit))


@hw
@pytest.mark.parametrize("dtype,shape,limit", [
  (dtypes.f32, (32, 32), 175.0), (dtypes.f32, (16, 64), 175.0), (dtypes.f32, (1, 64), 10.0),
  (dtypes.i32, (32, 32), 175.0), (dtypes.u32, (32, 32), 175.0),
  (dtypes.bf16, (32, 32), 175.0), (dtypes.f16, (32, 32), 175.0), (dtypes.fp8e4m3, (32, 32), 175.0),
  (dtypes.f32, (8, 32), 68.0),
], ids=lambda v: v.name if isinstance(v, DType) else f"{v[0]}x{v[1]}" if isinstance(v, tuple) else str(v))
def test_unpack_row_major(card, dtype, shape, limit):
  rng = np.random.default_rng(91 + shape[0] + shape[1])
  h, w = shape
  if dtype in (dtypes.i32, dtypes.u32):
    bits = rng.integers(0, 2**32, shape, dtype=np.uint32)
    data = bits.view(np.int32) if dtype is dtypes.i32 else bits
    ref_rm = data
  elif dtype is dtypes.fp8e4m3:
    x = rng.integers(-8, 9, shape).astype(np.float32) / 4
    data, ref_rm = x.astype(ml_dtypes.float8_e4m3fn).view(np.uint8), x
  else:
    data = rng.integers(-8, 9, shape).astype(np.float32) / 4
    ref_rm = data
  # Packed output of reload() is TILED faces matching the logical (h, w) matrix.
  fh = h if h < 16 else 16
  nr, nc = h // fh, w // 16
  ref_tiled = ref_rm.reshape(nr, fh, nc, 16).swapaxes(1, 2)
  if nr == 1 and nc > 1: ref_tiled = ref_tiled.reshape(nc, fh, 16)
  elif nr == 1 and nc == 1: ref_tiled = ref_tiled.reshape(fh, 16)
  floor = (h * w * dtype.itemsize) / L1_BW  # True L1 hardware floor exposes per-row UNPACR overhead!
  profile(card, f"unpack rm {dtype.name} {h}x{w}", reload, dtype, (data,), ref_tiled, 2048,
          Steady(floor, limit), in_layout=bh.ROW_MAJOR)


@hw
@pytest.mark.parametrize("dtype,limit", [
  (dtypes.bf16, 20.0), (dtypes.f16, 125.0), (dtypes.f32, 38.0), (dtypes.fp8e4m3, 125.0),
], ids=lambda v: v.name if isinstance(v, DType) else str(v))
def test_unpack_transpose(card, dtype, limit):
  x = np.random.default_rng(19).integers(-8, 9, (4, 16, 16)).astype(np.float32) / 8
  data = x.astype(ml_dtypes.float8_e4m3fn).view(np.uint8) if dtype is dtypes.fp8e4m3 else x
  if dtype is dtypes.f32:
    # Add low mantissa bits to verify explicit TF32 truncation on f32.T -> SrcA -> MOVA2D.
    data = (x + np.float32(1e-4)).astype(np.float32)
    ref = (data.view(np.uint32) & np.uint32(0xFFFFE000)).view(np.float32).swapaxes(-2, -1)
  else:
    ref = x.swapaxes(-2, -1)
  floor = 4 * _dtype_face_bytes(dtype) / L1_BW
  profile(card, f"unpack T {dtype.name}", reload, dtype, (data,), ref, 4096, Steady(floor, limit), load=lambda v: v.T)


@hw
def test_unpack_pitch_and_widen_mad(card):
  x = np.random.default_rng(265).integers(-8, 9, (16, 16, 16)).astype(np.float32) / 4
  for pitch in (2, 3, 4):
    a = x[:4 * pitch].reshape(4, pitch, 16, 16)
    profile(card, f"unpack pitch {pitch} bf16", reload, dtypes.bf16, (a,), a[:, -1], 4096,
            Steady(2048 / L1_BW, 20.0), load=lambda v, p=pitch: v[:, p - 1])
  for dt in (dtypes.f16, dtypes.fp8e4m3):
    a = x[:4] / 2
    data = a.astype(ml_dtypes.float8_e4m3fn).view(np.uint8) if dt is dtypes.fp8e4m3 else a
    profile(card, f"unpack widen+MAD {dt.name}", reload, dt, (data,), a * 2 + 1, 4096,
            Steady(max(4 * _dtype_face_bytes(dt) / L1_BW, 32 * 3), 155.0), op=lambda v: v * 2.0 + 1.0)


@hw
def test_unpack_movb2d_and_fpu_bcast(card):
  """Unpacker 1 (SrcB) -> MOVB2D -> Dst32b plain widen & hardware row/col/scalar broadcasts."""
  rng = np.random.default_rng(277)
  x4 = rng.integers(-8, 9, (4, 16, 16)).astype(np.float32) / 4
  for dt, lim in ((dtypes.bf16, 19.5), (dtypes.f16, 132.0), (dtypes.fp8e4m3, 132.0), (dtypes.bfp8, 19.0), (dtypes.bfp4, 19.0)):
    if dt is dtypes.bfp8:
      data = pack_bfp8(x4, group=4); ref = unpack_bfp8(data, group=4)
    elif dt is dtypes.bfp4:
      data = pack_bfp4(x4, group=4); ref = unpack_bfp4(data, group=4)
    elif dt is dtypes.fp8e4m3:
      data = x4.astype(ml_dtypes.float8_e4m3fn).view(np.uint8); ref = x4
    else:
      data = x4; ref = x4
    floor = max(4 * _dtype_face_bytes(dt) / L1_BW, 16.0)
    profile(card, f"movb2d plain {dt.name} 4f", reload, dt, (data,), ref, 4096, Steady(floor, lim), via_srcb=True)

  # Automatic MOVB2D broadcasts on L1 bf16 / bfp8 / f16 / fp8e4m3 (row, col=0, scalar, 1-row expand)
  for name, dt, data, fn, ref, floor, lim in [
    ("movb2d bcast row bf16", dtypes.bf16, x4, lambda v: v.bcast(row=7), np.broadcast_to(x4[:, 7:8, :], x4.shape), 16.0, 19.5),
    ("movb2d bcast col bf16", dtypes.bf16, x4, lambda v: v.bcast(col=0), np.broadcast_to(x4[..., :1], x4.shape), 16.0, 19.5),
    ("movb2d bcast scalar bf16", dtypes.bf16, x4, lambda v: v.bcast(row=3, col=0), np.broadcast_to(x4[:, 3:4, :1], x4.shape), 16.0, 19.5),
    ("movb2d expand 1r bf16", dtypes.bf16, x4[:1, :1], lambda v: v.bcast(row=0), np.broadcast_to(x4[:1, :1], (1, 16, 16)), 2.0, 5.0),
    ("movb2d bcast row f16", dtypes.f16, x4, lambda v: v.bcast(row=0), np.broadcast_to(x4[:, :1, :], x4.shape), 16.0, 125.0),
    ("movb2d bcast scalar fp8", dtypes.fp8e4m3, x4.astype(ml_dtypes.float8_e4m3fn).view(np.uint8),
     lambda v: v.bcast(row=0, col=0), np.broadcast_to(x4[:, :1, :1], x4.shape), 8.0, 125.0),
  ]:
    profile(card, name, reload, dt, (data,), ref, 4096, Steady(floor, lim), load=fn)


# =============================================================================
# GROUP 2: PACK (all dtypes, TILED & ROW_MAJOR, short, ReLU/6, masks, L1_Acc)
# =============================================================================

@hw
@pytest.mark.parametrize("name,faces,rows,dtype,opts,limit", [
  # Tiled f32 across face counts
  ("pack tiled f32 1f", 1, 16, dtypes.f32, {}, 12.0),
  ("pack tiled f32 2f", 2, 16, dtypes.f32, {}, 20.0),
  ("pack tiled f32 3f", 3, 16, dtypes.f32, {}, 29.0),
  ("pack tiled f32 4f", 4, 16, dtypes.f32, {}, 38.0),
  ("pack tiled f32 8f", 8, 16, dtypes.f32, {}, 72.0),
  ("pack tiled f32 16f", 16, 16, dtypes.f32, {}, 142.0),
  # Short faces
  ("pack f32 16x1r", 16, 1, dtypes.f32, {}, 38.0),
  ("pack f32 16x2r", 16, 2, dtypes.f32, {}, 38.0),
  ("pack f32 16x4r", 16, 4, dtypes.f32, {}, 38.0),
  ("pack f32 16x8r", 16, 8, dtypes.f32, {}, 72.0),
  # Dtypes (tiled)
  ("pack tiled bf16 round", 8, 16, dtypes.bf16, {"dtype": dtypes.bf16}, 72.0),
  ("pack tiled bf16 trunc", 8, 16, dtypes.bf16, {"dtype": dtypes.bf16, "round": False}, 72.0),
  ("pack tiled f16 8f", 8, 16, dtypes.f16, {"dtype": dtypes.f16}, 72.0),
  ("pack tiled fp8e4m3 4f", 4, 16, dtypes.fp8e4m3, {"dtype": dtypes.fp8e4m3}, 21.0),
  ("pack tiled i32 16f", 16, 16, dtypes.i32, {}, 142.0),
  ("pack tiled u32 16f", 16, 16, dtypes.u32, {}, 142.0),
  # ReLU & ReLU6
  ("pack relu f32 8f", 8, 16, dtypes.f32, {"relu": True}, 72.0),
  ("pack relu6 bf16 8f", 8, 16, dtypes.bf16, {"dtype": dtypes.bf16, "relu": 6.0}, 72.0),
  ("pack relu6 f32 8f", 8, 16, dtypes.f32, {"relu": 6.0}, 72.0),
  # Row-major across dtypes & unaligned starts
  ("pack rm f32 16f", 16, 16, dtypes.f32, {"layout": bh.ROW_MAJOR}, 142.0),
  ("pack rm bf16 8f", 8, 16, dtypes.bf16, {"layout": bh.ROW_MAJOR, "dtype": dtypes.bf16}, 72.0),
  ("pack rm f16 8f", 8, 16, dtypes.f16, {"layout": bh.ROW_MAJOR, "dtype": dtypes.f16}, 72.0),
  ("pack rm fp8e4m3 4f", 4, 16, dtypes.fp8e4m3, {"layout": bh.ROW_MAJOR, "dtype": dtypes.fp8e4m3}, 20.5),
  ("pack rm f32 tail 3f", 3, 16, dtypes.f32, {"layout": bh.ROW_MAJOR}, 36.0),
  ("pack rm relu6 f32 4f", 4, 16, dtypes.f32, {"layout": bh.ROW_MAJOR, "relu": 6.0}, 38.0),
  ("pack tiled slice 1", 8, 16, dtypes.f32, {"start": 1}, 68.0),
  ("pack tiled slice 2", 8, 16, dtypes.f32, {"start": 2}, 58.0),
  ("pack tiled slice 3", 8, 16, dtypes.f32, {"start": 3}, 48.0),
  ("pack tiled slice 4", 8, 16, dtypes.f32, {"start": 4}, 38.0),
  ("pack rm slice 1", 8, 16, dtypes.f32, {"layout": bh.ROW_MAJOR, "start": 1}, 73.0),
  ("pack rm slice 2", 8, 16, dtypes.f32, {"layout": bh.ROW_MAJOR, "start": 2}, 73.0),
  ("pack rm slice 3", 8, 16, dtypes.f32, {"layout": bh.ROW_MAJOR, "start": 3}, 73.0),
  ("pack rm slice 4", 8, 16, dtypes.f32, {"layout": bh.ROW_MAJOR, "start": 4}, 38.0),
], ids=lambda v: v if isinstance(v, str) else "")
def test_pack_matrix(card, name, faces, rows, dtype, opts, limit):
  rng = np.random.default_rng(63 + faces + rows)
  in_dt = dtype if dtype in (dtypes.i32, dtypes.u32) else dtypes.f32
  if in_dt in (dtypes.i32, dtypes.u32):
    bits = rng.integers(0, 2**32, (faces, rows, 16), dtype=np.uint32)
    x = bits.view(np.int32) if in_dt is dtypes.i32 else bits
  elif dtype is dtypes.fp8e4m3:
    x = rng.integers(-8, 9, (faces, rows, 16)).astype(np.float32) / 4
  else:
    x = rng.uniform(-5, 9, (faces, rows, 16)).astype(np.float32)
  start = opts.get("start", 0)
  y = x[start:]
  relu = opts.get("relu", False)
  if relu is True: y = np.maximum(y, 0)
  elif relu: y = np.clip(y, 0, float(relu))
  out_dt = opts.get("dtype", in_dt)
  rtol = atol = 0.0
  if out_dt is dtypes.bf16:
    if opts.get("round", True) is False:
      y = (y.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)
    else:
      y = y.astype(ml_dtypes.bfloat16).astype(np.float32)
  elif out_dt is dtypes.f16:
    y = y.astype(np.float16)
    rtol, atol = 1e-3, 1e-3
  elif out_dt is dtypes.fp8e4m3:
    y = y.astype(ml_dtypes.float8_e4m3fn).view(np.uint8)
  if opts.get("layout") is bh.ROW_MAJOR:
    y = y.swapaxes(0, 1).reshape(rows, -1)
  floor = pack_floor(faces - start, rows=rows, dtype=out_dt, row_major=opts.get("layout") is bh.ROW_MAJOR, start=start)
  profile(card, name, store, in_dt, (x,), y, 4096, Steady(floor, limit), rtol=rtol, atol=atol, **opts)


@hw
@pytest.mark.parametrize("dtype,nf,limit", [
  (dtypes.bfp4, 1, 13.0), (dtypes.bfp4, 2, 21.0), (dtypes.bfp4, 3, 29.0), (dtypes.bfp4, 4, 38.0),
  (dtypes.bfp8, 1, 13.0), (dtypes.bfp8, 2, 21.0), (dtypes.bfp8, 3, 29.0), (dtypes.bfp8, 4, 38.0),
], ids=lambda v: v.name if isinstance(v, DType) else str(v))
def test_pack_bfp(card, dtype, nf, limit):
  rng = np.random.default_rng(79 + nf)
  m = rng.integers(-7, 8, (nf, 16, 16))
  m[..., 0] = 4
  scale = rng.integers(-4, 5, (nf, 16, 1))
  x = np.ldexp(m.astype(np.float32) / 4, scale)
  raw = (pack_bfp8 if dtype is dtypes.bfp8 else pack_bfp4)(x, group=nf)
  floor = pack_floor(nf, dtype=dtype)
  profile(card, f"pack {dtype.name} {nf}f", store, dtypes.f32, (x,), raw, 4096, Steady(floor, limit), dtype=dtype)


@hw
def test_pack_edge_masks_int_cast_and_odd_bf16(card):
  rng = np.random.default_rng(123)
  # 1. Tiled mask: multi-map (-inf fill), uniform single-map (lower.py:718), ReLU6 + mask, and config reset
  a = rng.uniform(-5, 10, (32, 32)).astype(np.float32)
  @bh.kernel(cores=1)
  def tiled_masks(g, x, x1):
    hold = x + 1.0
    y1 = (x + 0.0).pack(dtypes.f32, mask=(19, 25), fill=float("-inf"))  # multi row-map
    y2 = hold.pack(dtypes.bf16, relu=6.0, mask=(21, 27))
    y3 = (x + 0.0).pack(dtypes.f32)                                    # mask reset
    y4 = (x1 + 0.0).pack(dtypes.f32, mask=(11, 9))                     # single uniform row-map
    return y1, y2, y3, y4
  bx = upload_l1(card, a, dtypes.f32, tilize=True)
  bx1 = upload_l1(card, a[:16, :16].copy(), dtypes.f32)
  try:
    y1, y2, y3, y4 = tiled_masks(bx, bx1)
    try:
      exp1 = a.copy(); exp1[19:, :] = -np.inf; exp1[:, 25:] = -np.inf
      np.testing.assert_array_equal(read_l1(y1).swapaxes(1, 2).reshape(32, 32), exp1)
      exp2 = np.clip(a + 1.0, 0.0, 6.0); exp2[21:, :] = 0.0; exp2[:, 27:] = 0.0
      got2 = read_l1(y2).swapaxes(1, 2).reshape(32, 32)
      np.testing.assert_allclose(got2, exp2, rtol=1e-2, atol=1e-2)
      assert np.all(got2[21:, :] == 0) and np.all(got2[:, 27:] == 0)
      np.testing.assert_array_equal(read_l1(y3).swapaxes(1, 2).reshape(32, 32), a)
      exp4 = a[:16, :16].copy(); exp4[11:, :] = 0.0; exp4[:, 9:] = 0.0
      np.testing.assert_array_equal(read_l1(y4), exp4)
    finally:
      for b in (y1, y2, y3, y4): b.free()
  finally:
    bx.free(); bx1.free()

  # 2. Row-major edge masks: (a) mh < h with fill=-inf (lower.py:698-701), (b) nc > 4 single_face PACR (lower.py:781-787)
  a16 = rng.uniform(-3, 3, (16, 48)).astype(np.float32)
  a80 = rng.uniform(-3, 3, (16, 80)).astype(np.float32)
  @bh.kernel(cores=1)
  def rm_masks(g, x3, x5):
    o_inf = (x3 + 0.0).pack(dtypes.f32, layout=bh.ROW_MAJOR, mask=(11, 39), fill=float("-inf"))
    o_wide = (x5 + 0.0).pack(dtypes.f32, layout=bh.ROW_MAJOR, mask=(13, 73))
    return o_inf, o_wide
  b3, b5 = upload_l1(card, a16, dtypes.f32, tilize=True), upload_l1(card, a80, dtypes.f32, tilize=True)
  try:
    o_inf, o_wide = rm_masks(b3, b5)
    try:
      e_inf = a16.copy(); e_inf[11:, :] = -np.inf; e_inf[:, 39:] = -np.inf
      np.testing.assert_array_equal(read_l1(o_inf), e_inf)
      e_wide = a80.copy(); e_wide[13:, :] = 0.0; e_wide[:, 73:] = 0.0
      np.testing.assert_array_equal(read_l1(o_wide), e_wide)
    finally:
      for b in (o_inf, o_wide): b.free()
  finally:
    b3.free(); b5.free()

  # 3. Implicit f32 -> i32 / u32 pack conversion (trace.py:396)
  fvals = rng.integers(-50, 50, (2, 16, 16)).astype(np.float32) + np.float32(0.25)
  @bh.kernel(cores=1)
  def pack_f32_to_int(g, x):
    return x.pack(dtypes.i32), abs(x).pack(dtypes.u32)
  bf = upload_l1(card, fvals, dtypes.f32)
  try:
    oi, ou = pack_f32_to_int(bf)
    try:
      np.testing.assert_array_equal(read_l1(oi), np.trunc(fvals).astype(np.int32))
      np.testing.assert_array_equal(read_l1(ou), np.trunc(np.abs(fvals)).astype(np.uint32))
    finally:
      oi.free(); ou.free()
  finally:
    bf.free()

  # 4. Odd BF16 row count PACR must not clobber adjacent L1 slots (64-byte beat alignment)
  for nf in (1, 3):
    @bh.kernel(cores=1)
    def k_spill(g, a_in, sent):
      return a_in.pack(dtypes.bf16), sent.l1_copy()
    ba = upload_l1(card, np.full((nf, 1, 16), 3.0, np.float32), dtypes.f32)
    bs = upload_l1(card, np.full((2, 16, 16), 7.0, np.float32), dtypes.bf16)
    try:
      oa, os_buf = k_spill(ba, bs)
      try:
        np.testing.assert_array_equal(read_l1(oa), np.full((nf, 1, 16), 3.0, np.float32))
        np.testing.assert_array_equal(read_l1(os_buf), np.full((2, 16, 16), 7.0, np.float32))
      finally:
        oa.free(); os_buf.free()
    finally:
      ba.free(); bs.free()


@hw
@pytest.mark.parametrize("name,faces,dtype,trips,limit,opts", [
  ("pack add f32 1f", 1, dtypes.f32, 4096, 12.0, {}),
  ("pack add f32 2f", 2, dtypes.f32, 4096, 20.0, {}),
  ("pack add f32 3f", 3, dtypes.f32, 4096, 29.0, {}),
  ("pack add f32 4f", 4, dtypes.f32, 4096, 38.0, {}),
  ("pack add f32 8f", 8, dtypes.f32, 4096, 72.0, {}),
  ("pack add f32 16f", 16, dtypes.f32, 4096, 142.0, {}),
  ("pack add + read 4f", 4, dtypes.f32, 4096, 38.0, {"reread": True}),
  ("pack add f16 4f", 4, dtypes.f16, 2048, 38.0, {}),
  ("pack reset f32 4f", 4, dtypes.f32, 4096, 58.0, {"reset": True}),
  ("pack reset bf16 4f", 4, dtypes.bf16, 251, 66.0, {"reset": True}),
], ids=lambda v: v if isinstance(v, str) else "")
def test_pack_accumulate(card, name, faces, dtype, trips, limit, opts):
  x = np.random.default_rng(53 + faces).integers(-1, 2, (faces, 16, 16)).astype(np.float32)
  floor = pack_floor(faces, dtype=dtype)
  profile(card, name, accumulate, dtypes.f32, (x,), lambda n: x * n, trips, Steady(floor, limit), dtype=dtype, **opts)


@hw
def test_pack_l1_acc_dynamic_and_hoisted(card):
  x = np.random.default_rng(55).integers(-1, 2, (4, 16, 16)).astype(np.float32)
  profile(card, "pack reset then store", reset_then_store, dtypes.f32, (x,),
          lambda n: (x * max(n - 1, 1), x[2] - x[0]), 4096, Steady(pack_floor(4), 58.0), dynamic=True)

  # Loop-invariant runtime add predicate (hoists _l1_acc outside loop, emit.py:525-526)
  @bh.kernel(cores=1)
  def hoisted_acc(g, v):
    add_flag = g.param("add_flag", 0, 2)
    total = g.l1(v.shape, dtypes.f32)
    total[...] = v * 10.0
    for _ in g.loop(4):
      v.pack(to=total, add=add_flag)
    return total
  bx = upload_l1(card, x, dtypes.f32)
  try:
    for flag in (0, 1):
      out = hoisted_acc(bx, add_flag=flag)
      try:
        np.testing.assert_array_equal(read_l1(out), x * (14.0 if flag else 1.0))
      finally:
        out.free()
  finally:
    bx.free()


# =============================================================================
# GROUP 3: FPU (elwadd / elwsub / elwmul & mvmul; SrcA+SrcB; fidelity; .T)
# =============================================================================

@hw
@pytest.mark.parametrize("op,a_dt,b_dt,faces,phases,trans,layout,limit", [
  # Dual-port tiled ELWADD / ELWSUB across all supported dtypes
  ("elwadd", dtypes.bf16, dtypes.bf16, 2, 1, None, bh.TILED, 11.0),
  ("elwadd", dtypes.bf16, dtypes.bf16, 3, 1, None, bh.TILED, 15.0),
  ("elwadd", dtypes.bf16, dtypes.bf16, 4, 1, None, bh.TILED, 19.0),
  ("elwadd", dtypes.f16, dtypes.f16, 4, 1, None, bh.TILED, 19.0),
  ("elwadd", dtypes.f32, dtypes.f32, 4, 1, None, bh.TILED, 37.0),
  ("elwadd", dtypes.fp8e4m3, dtypes.fp8e4m3, 4, 1, None, bh.TILED, 19.0),
  ("elwadd", dtypes.bfp8, dtypes.bfp8, 4, 1, None, bh.TILED, 18.5),
  ("elwadd", dtypes.bfp4, dtypes.bfp4, 4, 1, None, bh.TILED, 11.0),
  ("elwadd", dtypes.bf16, dtypes.f32, 4, 1, None, bh.TILED, 37.0),
  ("elwadd", dtypes.f16, dtypes.fp8e4m3, 4, 1, None, bh.TILED, 26.0),
  ("elwsub", dtypes.bf16, dtypes.bf16, 4, 1, None, bh.TILED, 19.0),
  ("elwsub", dtypes.f16, dtypes.f16, 4, 1, None, bh.TILED, 19.0),
  ("elwsub", dtypes.f32, dtypes.f32, 4, 1, None, bh.TILED, 37.0),
  ("elwsub", dtypes.fp8e4m3, dtypes.fp8e4m3, 4, 1, None, bh.TILED, 19.0),
  # Transposed FPU elementwise (.T on right for add/mul, left for add/sub)
  ("elwadd", dtypes.bf16, dtypes.bf16, 4, 1, "right", bh.TILED, 19.0),
  ("elwadd", dtypes.bf16, dtypes.bf16, 4, 1, "left", bh.TILED, 19.0),
  ("elwsub", dtypes.bf16, dtypes.bf16, 4, 1, "left", bh.TILED, 19.0),
  ("elwmul", dtypes.bf16, dtypes.bf16, 4, 3, "right", bh.TILED, 32.0),
  # Row-major dual-port (exercises Unpacker 1 SrcB with nc > 1)
  ("elwadd", dtypes.bf16, dtypes.bf16, 4, 1, None, bh.ROW_MAJOR, 330.0),
  ("elwsub", dtypes.f16, dtypes.f16, 4, 1, None, bh.ROW_MAJOR, 330.0),
  # ELWMUL fidelity phases (real mantissas distinguish phases 1..4!)
  ("elwmul", dtypes.bf16, dtypes.bf16, 4, 1, None, bh.TILED, 19.0),
  ("elwmul", dtypes.bf16, dtypes.bf16, 4, 2, None, bh.TILED, 24.0),
  ("elwmul", dtypes.bf16, dtypes.bf16, 4, 3, None, bh.TILED, 31.0),
  ("elwmul", dtypes.f16, dtypes.f16, 4, 4, None, bh.TILED, 39.0),
  ("elwmul", dtypes.bfp8, dtypes.bfp8, 4, 2, None, bh.TILED, 25.0),
  ("elwmul", dtypes.fp8e4m3, dtypes.fp8e4m3, 4, 1, None, bh.TILED, 19.0),
], ids=lambda v: v.name if isinstance(v, DType) else ("RM" if v is bh.ROW_MAJOR else "T" if v is bh.TILED else str(v)))
def test_fpu_elementwise(card, op, a_dt, b_dt, faces, phases, trans, layout, limit):
  rng = np.random.default_rng(301 + faces + phases)
  shape = (32, 32) if layout is bh.ROW_MAJOR else (faces, 16, 16)
  a = rng.integers(-4, 5, shape).astype(np.float32) / 2
  b = rng.integers(-4, 5, shape).astype(np.float32) / 2
  # Plant exact phase-discriminating mantissas on [0, 0] for elwmul!
  if op == "elwmul" and a_dt in (dtypes.bf16, dtypes.f16) and b_dt in (dtypes.bf16, dtypes.f16):
    # SrcA = right operand (b), SrcB = left operand (a) unless left is transposed.
    # Phase 0: 1*1, Phase 1: SrcA_lo(1/32)*1, Phase 2: 1*SrcB_lo(1/128), Phase 3: (1/32)*(1/128).
    a_val, b_val = (1 + 1 / 32, 1 + 1 / 128) if trans == "left" else (1 + 1 / 128, 1 + 1 / 32)
    a[..., 0, 0], b[..., 0, 0] = a_val, b_val

  def enc(arr, dt):
    if dt is dtypes.bfp8:
      raw = pack_bfp8(arr, group=faces)
      return raw, unpack_bfp8(raw, group=faces)
    if dt is dtypes.bfp4:
      raw = pack_bfp4(arr, group=faces)
      return raw, unpack_bfp4(raw, group=faces)
    if dt is dtypes.fp8e4m3:
      raw = arr.astype(ml_dtypes.float8_e4m3fn)
      return raw.view(np.uint8), raw.astype(np.float32)
    if dt is dtypes.f16:
      return arr.astype(np.float16), arr.astype(np.float16).astype(np.float32)
    if dt is dtypes.bf16:
      return arr, arr.astype(ml_dtypes.bfloat16).astype(np.float32)
    return arr, arr

  da, ra = enc(a, a_dt)
  db, rb = enc(b, b_dt)
  ra_eff = ra.swapaxes(-2, -1) if trans == "left" else ra
  rb_eff = rb.swapaxes(-2, -1) if trans == "right" else rb
  if op == "elwadd": ref = ra_eff + rb_eff
  elif op == "elwsub": ref = ra_eff - rb_eff
  else:
    ref = ra_eff * rb_eff
    if a_dt in (dtypes.bf16, dtypes.f16) and b_dt in (dtypes.bf16, dtypes.f16):
      ref[..., 0, 0] = sum((1.0, 1 / 32, 1 / 128, 1 / 4096)[:phases])
  if layout is bh.ROW_MAJOR:
    ref = ref.reshape(2, 16, 2, 16).swapaxes(1, 2)

  def run_elw(g, x, y, *, trips):
    def step():
      lx, ly = (x.T if trans == "left" else x), (y.T if trans == "right" else y)
      if op == "elwadd": return g._dst(lx.elwadd(ly))
      if op == "elwsub": return g._dst(lx.elwsub(ly))
      return g._dst(lx.elwmul(ly, fidelity=phases))
    for _ in g.loop(trips - 1): step()
    return step().pack()

  floor = elw_floor(faces, phases, a_dt, b_dt)
  rtol = 1e-2 if dtypes.bfp4 in (a_dt, b_dt) or dtypes.bfp8 in (a_dt, b_dt) else 1e-3
  profile(card, f"{op} {a_dt.name}/{b_dt.name} {faces}f p{phases} {trans or ''}", run_elw, (a_dt, b_dt), (da, db), ref,
          4096 if layout is bh.TILED else 1024, Steady(floor, limit), in_layout=layout, rtol=rtol, atol=1e-4)


@hw
def test_fpu_elwmul_accumulate_and_live_acc(card):
  rng = np.random.default_rng(311)
  a = rng.integers(-2, 3, (4, 16, 16)).astype(np.float32) / 2
  b = rng.integers(-2, 3, (4, 16, 16)).astype(np.float32) / 2
  a[..., 0, 0], b[..., 0, 0] = 1 + 1 / 128, 1 + 1 / 32

  # 1. Loop-carried accumulating elwmul (acc + a.elwmul(b), authored.py:926)
  def elwmul_acc(g, x, y, *, trips):
    for _, c in g.loop(trips, carry=dict(acc=bh.zeros((4, 16, 16)))):
      c.next(acc=c.acc + x.elwmul(y, fidelity=3))
    return c.acc.pack()
  prod = a * b
  prod[..., 0, 0] = 1 + 1 / 32 + 1 / 128
  profile(card, "elwmul acc HiFi3", elwmul_acc, dtypes.bf16, (a, b), lambda n: prod * n, 4096,
          Steady(elw_floor(4, 3, dtypes.bf16), 30.0))

  # 2. Live accumulator after accumulating MVMUL (exercises _coalesce remap_plan, lower.py:1029-1033)
  @bh.kernel(cores=1)
  def live_acc_mma(g, x, y, seed):
    acc = g._dst(seed)
    updated = acc + (x @ y)
    return acc.pack(), updated.pack()
  seed = rng.integers(-4, 5, (1, 1, 16, 16)).astype(np.float32)
  bx = upload_l1(card, a[:1], dtypes.bf16)
  by = upload_l1(card, b[:1], dtypes.bf16)
  bs = upload_l1(card, seed, dtypes.f32)
  try:
    o0, o1 = live_acc_mma(bx, by, bs)
    try:
      np.testing.assert_array_equal(read_l1(o0), seed)
      np.testing.assert_allclose(read_l1(o1), seed + np.einsum("mik,nkj->mnij", a[:1], b[:1]), rtol=1e-3, atol=1e-3)
    finally:
      o0.free(); o1.free()
  finally:
    bx.free(); by.free(); bs.free()


@hw
@pytest.mark.parametrize("op,bc,b_faces,b_rows,trans,via_kw,limit", [
  ("elwadd", "row", 1, 16, False, False, 19.0),
  ("elwadd", "row", 4, 16, False, False, 19.0),
  ("elwadd", "row", 1, 1, False, True, 19.0),
  ("elwadd", "col", 1, 16, False, False, 19.0),
  ("elwadd", "col", 4, 16, False, True, 19.0),
  ("elwadd", "scalar", 1, 16, False, False, 19.0),
  ("elwadd", "scalar", 4, 16, False, True, 19.0),
  ("elwsub", "row", 1, 16, False, False, 19.0),
  ("elwsub", "col", 4, 16, True, False, 19.0),
  ("elwsub", "scalar", 1, 16, True, True, 19.0),
  ("elwmul", "row", 1, 16, False, False, 31.0),
  ("elwmul", "col", 4, 16, False, True, 31.0),
  ("elwmul", "scalar", 1, 16, True, False, 31.0),
], ids=lambda v: str(v))
def test_fpu_elw_bcast(card, op, bc, b_faces, b_rows, trans, via_kw, limit):
  rng = np.random.default_rng(351 + b_faces + b_rows)
  a = rng.integers(-4, 5, (4, 16, 16)).astype(np.float32) / 2
  b = rng.integers(-4, 5, (b_faces, b_rows, 16)).astype(np.float32) / 2
  a_eff = a.swapaxes(-2, -1) if trans else a
  b_eff = b[:, :1, :] if bc == "row" else (b[:, :, :1] if bc == "col" else b[:, :1, :1])
  ref = (a_eff + b_eff) if op == "elwadd" else ((a_eff - b_eff) if op == "elwsub" else (a_eff * b_eff))

  def run_bc(g, x, y, *, trips):
    def step():
      lx = x.T if trans else x
      if via_kw:
        if op == "elwadd": return g._dst(lx.elwadd(y, bcast=bc))
        if op == "elwsub": return g._dst(lx.elwsub(y, bcast=bc))
        return g._dst(lx.elwmul(y, fidelity=3, bcast=bc))
      ly = y.bcast(row=0) if bc == "row" else (y.bcast(col=0) if bc == "col" else y.bcast(row=0, col=0))
      if op == "elwadd": return g._dst(lx.elwadd(ly))
      if op == "elwsub": return g._dst(lx.elwsub(ly))
      return g._dst(lx.elwmul(ly, fidelity=3))
    for _ in g.loop(trips - 1): step()
    return step().pack()

  phases = 3 if op == "elwmul" else 1
  floor = max(2 * 4 * phases, 4 * _dtype_face_bytes(dtypes.bf16) / L1_BW)
  profile(card, f"{op} bc={bc} {b_faces}x{b_rows}r {'T' if trans else ''}", run_bc, dtypes.bf16, (a, b), ref, 4096,
          Steady(floor, limit), rtol=1e-3, atol=1e-4)

  # Also test loop-accumulating elwmul with SrcB row broadcast
  if op == "elwmul" and bc == "row" and b_faces == 1 and not trans:
    def acc_bc(g, x, y, *, trips):
      for _, c in g.loop(trips, carry=dict(acc=bh.zeros((4, 16, 16)))):
        c.next(acc=c.acc + x.elwmul(y.bcast(row=0), fidelity=3))
      return c.acc.pack()
    profile(card, "elwmul acc bc=row 1f", acc_bc, dtypes.bf16, (a, b), lambda n: ref * n, 4096,
            Steady(floor, 26.0), rtol=1e-3, atol=1e-4)


@hw
def test_fpu_reduce_gmpool_and_sum_rows(card):
  """FPU GMPOOL max(over=bh.rows) and MVMUL-ones sum(over=bh.rows) on narrow L1 tiles."""
  rng = np.random.default_rng(389)
  # Include ALL-NEGATIVE columns so GMPOOL proves ZEROACC -> -inf (NOT 0.0)!
  x4 = rng.uniform(-6.0, 6.0, (4, 16, 16)).astype(np.float32)
  x4[0, :, :8] = -np.abs(x4[0, :, :8]) - 1.5
  x4[1] = -np.abs(x4[1]) - 0.5

  def enc(arr, dt, nf):
    if dt is dtypes.bfp8:
      raw = pack_bfp8(arr, group=nf); return raw, unpack_bfp8(raw, group=nf)
    if dt is dtypes.bfp4:
      raw = pack_bfp4(arr, group=nf); return raw, unpack_bfp4(raw, group=nf)
    if dt is dtypes.fp8e4m3:
      raw = arr.astype(ml_dtypes.float8_e4m3fn)
      f32 = raw.astype(np.float32)
      # Blackhole FPU flushes FP8 E4M3 subnormals (|x| < 2^-6) to zero (fp8_e4m3_subnormal_ftz).
      return raw.view(np.uint8), np.where(np.abs(f32) < 2.0**-6, np.float32(0.0), f32)
    if dt is dtypes.f16:
      return arr.astype(np.float16), arr.astype(np.float16).astype(np.float32)
    return arr, arr.astype(ml_dtypes.bfloat16).astype(np.float32)

  # 1. GMPOOL max(over=bh.rows) across bf16, bfp8, bfp4 (1f & 4f) + full max()
  for dt, nf, lim in ((dtypes.bf16, 1, 7.5), (dtypes.bf16, 4, 19.0), (dtypes.bfp8, 4, 11.0), (dtypes.bfp4, 4, 11.0)):
    data, ref_in = enc(x4[:nf], dt, nf)
    floor = max(nf * _dtype_face_bytes(dt) / L1_BW, float(nf))
    profile(card, f"fpu gmpool {dt.name} {nf}f", reload, dt, (data,), ref_in.max(axis=1, keepdims=True), 4096,
            Steady(floor, lim), load=lambda v: v.max(over=bh.rows))
  data4, ref4 = enc(x4, dtypes.bf16, 4)
  profile(card, "fpu gmpool full max bf16", reload, dtypes.bf16, (data4,), np.broadcast_to(ref4.max(), (1, 16)), 4096,
          Steady(16.0, 72.0), load=lambda v: v.max())

  # 2. MVMUL-ones sum(over=bh.rows) across bf16, bfp8, bfp4, fp8e4m3 (1f & 4f) + full sum()
  # FPU lane alignment rounds products in the 16-term sum to 10 fractional bits (2^-9 * max(|x|) ~ 5e-3).
  for dt, nf, lim in ((dtypes.bf16, 1, 14.0), (dtypes.bf16, 4, 19.0), (dtypes.bfp8, 4, 17.0),
                      (dtypes.bfp4, 4, 11.0), (dtypes.fp8e4m3, 4, 11.0)):
    data, ref_in = enc(x4[:nf], dt, nf)
    phases = 1 if dt in (dtypes.bfp4, dtypes.fp8e4m3) else 2
    floor = max(nf * _dtype_face_bytes(dt) / L1_BW, float(nf * phases))
    profile(card, f"fpu sum_rows {dt.name} {nf}f", reload, dt, (data,), ref_in.sum(axis=1, keepdims=True), 4096,
            Steady(floor, lim), load=lambda v: v.sum(over=bh.rows), rtol=2e-3, atol=5e-3)
  profile(card, "fpu sum_rows full sum bf16", reload, dtypes.bf16, (data4,), np.broadcast_to(ref4.sum(), (1, 16)), 4096,
          Steady(16.0, 72.0), load=lambda v: v.sum(), rtol=2e-3, atol=2e-2)

  # 3. Verify f16/fp8e4m3 max(over=bh.rows) stay on SFPU and do NOT underflow (GMPOOL FP16 quirk)
  for dt in (dtypes.f16, dtypes.fp8e4m3):
    data, ref_in = enc(x4[:2], dt, 2)
    bx = upload_l1(card, data, dt)
    try:
      out = bh.kernel(lambda g, v: v.max(over=bh.rows).pack(), cores=1)(bx)
      try: np.testing.assert_allclose(read_l1(out), ref_in.max(axis=1, keepdims=True), rtol=1e-4, atol=1e-4)
      finally: out.free()
    finally: bx.free()


@hw
def test_fpu_movd2src(card):
  """MOVD2A / MOVD2B (.to_src()): Dst -> SrcA/SrcB FPU ops with zero L1 round-trip."""
  rng = np.random.default_rng(409)
  q = rng.uniform(-1.0, 1.0, (2, 16, 16)).astype(np.float32)
  k = rng.uniform(-1.0, 1.0, (2, 16, 16)).astype(np.float32)
  v = rng.uniform(-1.0, 1.0, (2, 16, 16)).astype(np.float32)
  q_bf = q.astype(ml_dtypes.bfloat16).astype(np.float32)
  k_bf = k.astype(ml_dtypes.bfloat16).astype(np.float32)
  v_bf = v.astype(ml_dtypes.bfloat16).astype(np.float32)

  # 1. MOVD2B: p.to_src() @ v (steady-state loop)
  def movd2b_mm(g, x, y, *, trips):
    p = x + 0.5
    for _, c in g.loop(trips, carry=dict(acc=bh.zeros((2, 2, 16, 16)))):
      c.next(acc=c.acc + p.to_src().matmul(y, fidelity=4))
    return c.acc.pack()
  p_ref = ((q + 0.5).view(np.uint32) & np.uint32(0xFFFFE000)).view(np.float32)
  mm_ref = np.einsum("mik,nkj->mnij", p_ref, v_bf)
  profile(card, "movd2b p.to_src() @ v", movd2b_mm, (dtypes.f32, dtypes.bf16), (q, v),
          lambda n: lambda got: np.testing.assert_allclose(got, mm_ref * n, rtol=3e-3, atol=max(3e-3, 3e-3 * n)),
          1024, Steady(32.0, 52.0))

  # 2. MOVD2A: q @ k.to_src() (steady-state loop)
  def movd2a_mm(g, x, y, *, trips):
    kr = y + 0.25
    for _, c in g.loop(trips, carry=dict(acc=bh.zeros((2, 2, 16, 16)))):
      c.next(acc=c.acc + x.matmul(kr.to_src(), fidelity=4))
    return c.acc.pack()
  k_ref = ((k + 0.25).view(np.uint32) & np.uint32(0xFFFFE000)).view(np.float32)
  mm_a_ref = np.einsum("mik,nkj->mnij", q_bf, k_ref)
  profile(card, "movd2a q @ k.to_src()", movd2a_mm, (dtypes.bf16, dtypes.f32), (q, k),
          lambda n: lambda got: np.testing.assert_allclose(got, mm_a_ref * n, rtol=3e-3, atol=max(3e-3, 3e-3 * n)),
          1024, Steady(32.0, 52.0))

  # 3. Both MOVD2B + MOVD2A, FlashAttention-style (q @ k.T).exp2().to_src() @ v, and elwadd/sub/mul + bcast_src!
  @bh.kernel(cores=1)
  def d2s_all(g, ql, kl, vl):
    o_attn = ((ql[0] @ kl[0].T).exp2().to_src() @ vl[0]).pack()
    o_both = ((ql[0] + 0.5).to_src() @ (vl[0] - 0.25).to_src()).pack()
    o_mul = (ql + 0.5).to_src().elwmul(vl).pack()
    o_add_bc = ql.elwadd((vl[:1] * 2.0).to_src().bcast_src(row=0)).pack()
    o_sub_both = (ql + 1.0).to_src().elwsub((vl - 1.0).to_src()).pack()
    return o_attn, o_both, o_mul, o_add_bc, o_sub_both

  bq, bk, bv = upload_l1(card, q, dtypes.bf16), upload_l1(card, k, dtypes.bf16), upload_l1(card, v, dtypes.bf16)
  try:
    o_attn, o_both, o_mul, o_add_bc, o_sub_both = d2s_all(bq, bk, bv)
    try:
      scores = q_bf[0] @ k_bf[0].T
      np.testing.assert_allclose(read_l1(o_attn), np.exp2(scores) @ v_bf[0], rtol=5e-3, atol=5e-3)
      np.testing.assert_allclose(read_l1(o_both), (q_bf[0] + 0.5) @ (v_bf[0] - 0.25), rtol=5e-3, atol=5e-3)
      np.testing.assert_allclose(read_l1(o_mul), (q_bf + 0.5) * v_bf, rtol=3e-3, atol=3e-3)
      np.testing.assert_allclose(read_l1(o_add_bc), q_bf + (v_bf[:1, :1, :] * 2.0), rtol=3e-3, atol=3e-3)
      np.testing.assert_allclose(read_l1(o_sub_both), (q_bf + 1.0) - (v_bf - 1.0), rtol=3e-3, atol=3e-3)
    finally:
      for o in (o_attn, o_both, o_mul, o_add_bc, o_sub_both): o.free()
  finally:
    bq.free(); bk.free(); bv.free()


@hw
@pytest.mark.parametrize("height,m,n,phases", list(itertools.product((1, 2, 8, 16), range(1, 5), range(1, 5), range(1, 5))),
                         ids=lambda v: str(v))
def test_fpu_mvmul_saturation(card, height, m, n, phases):
  rng = np.random.default_rng(789)
  a, b = rng.integers(-1, 2, (2, 4, 16, 16)).astype(np.float32)
  a[..., 0, :] = a[..., :, 0] = b[..., 0, :] = b[..., :, 0] = 0
  a[..., 0, 0], b[..., 0, 0] = 1 + 1 / 128, 1 + 1 / 32
  product = np.einsum("mik,nkj->mnij", a, b)
  product[..., 0, 0] = sum((1, 1 / 32, 1 / 128, 1 / 4096)[:phases])
  expected = product[:m, :n, :height]
  profile(card, f"mvmul {m}x{n} {height}r p{phases}", matmul, dtypes.bf16, (a[:m, :height], b[:n]),
          lambda t: expected * t, 1024 if phases == 4 else 4096, matrix_bound(m, n, height, phases), fidelity=phases)


@hw
@pytest.mark.parametrize("name,a_dt,b_dt,height,phases,trans,limit", [
  ("f16 16r p4", dtypes.f16, dtypes.f16, 16, 4, False, 132.0),
  ("f16 2r p4", dtypes.f16, dtypes.f16, 2, 4, False, 72.0),
  ("f32 16r p4", dtypes.f32, dtypes.f32, 16, 4, False, 132.0),
  ("fp8e4m3 16r p1", dtypes.fp8e4m3, dtypes.fp8e4m3, 16, 1, False, 34.0),
  ("fp8e4m3 2r p1", dtypes.fp8e4m3, dtypes.fp8e4m3, 2, 1, False, 18.0),
  ("bfp8 16r p2", dtypes.bfp8, dtypes.bfp8, 16, 2, False, 67.0),
  ("bfp4 16r p1", dtypes.bfp4, dtypes.bfp4, 16, 1, False, 34.0),
  ("bf16 T 16r p3", dtypes.bf16, dtypes.bf16, 16, 3, True, 99.0),
  ("f16 T 16r p4", dtypes.f16, dtypes.f16, 16, 4, True, 132.0),
  ("f16 x fp8e4m3", dtypes.f16, dtypes.fp8e4m3, 16, 2, False, 67.0),
  ("fp8e4m3 x f16", dtypes.fp8e4m3, dtypes.f16, 16, 2, False, 67.0),
  ("bf16 x f32", dtypes.bf16, dtypes.f32, 16, 4, False, 132.0),
  ("f32 x bf16", dtypes.f32, dtypes.bf16, 16, 4, False, 132.0),
  ("bf16 x bfp8", dtypes.bf16, dtypes.bfp8, 16, 2, False, 67.0),
  ("bfp8 x bf16", dtypes.bfp8, dtypes.bf16, 16, 3, False, 99.0),
  ("bfp4 x bfp8", dtypes.bfp4, dtypes.bfp8, 16, 2, False, 67.0),
], ids=lambda v: v if isinstance(v, str) else "")
def test_fpu_mvmul_dtypes_and_transpose(card, name, a_dt, b_dt, height, phases, trans, limit):
  rng = np.random.default_rng(41 + height + phases)
  # Use non-trivial mantissas for EVERY dtype (including fp8e4m3 and bfp4/bfp8)!
  a = rng.integers(-6, 7, (4, height, 16)).astype(np.float32) / 4
  b = rng.integers(-6, 7, (4, 16, 16)).astype(np.float32) / 4

  def enc(arr, dt):
    if dt is dtypes.bfp8:
      raw = pack_bfp8(arr, group=4)
      return raw, unpack_bfp8(raw, group=4)
    if dt is dtypes.bfp4:
      raw = pack_bfp4(arr, group=4)
      return raw, unpack_bfp4(raw, group=4)
    if dt is dtypes.fp8e4m3:
      raw = arr.astype(ml_dtypes.float8_e4m3fn)
      return raw.view(np.uint8), raw.astype(np.float32)
    if dt is dtypes.f16:
      return arr.astype(np.float16), arr.astype(np.float16).astype(np.float32)
    if dt is dtypes.bf16:
      return arr, arr.astype(ml_dtypes.bfloat16).astype(np.float32)
    return arr, arr

  da, ra = enc(a, a_dt)
  db, rb = enc(b, b_dt)
  rb_eff = rb.swapaxes(-2, -1) if trans else rb
  prod = np.einsum("mik,nkj->mnij", ra, rb_eff)
  profile(card, f"mvmul {name}", matmul, (a_dt, b_dt), (da, db), lambda n: prod * n,
          1024 if phases >= 3 else 2048, matrix_bound(4, 4, height, phases, a_dt, b_dt, limit=limit),
          fidelity=phases, T=trans, rtol=5e-3, atol=5e-3)


@hw
def test_fpu_mvmul_shared_stepping_and_odd_rm(card):
  rng = np.random.default_rng(29)
  a, b = rng.integers(-1, 2, (2, 4, 16, 16)).astype(np.float32)
  product = np.einsum("mik,nkj->mnij", a, b)
  profile(card, "mvmul shared SrcB", two_products, dtypes.bf16, (a, b),
          lambda n: (product[:, :2] * n, product[:, 2:] * n), 4096, Steady(96.0, 99.0))
  profile(card, "mvmul shared SrcA", two_products, dtypes.bf16, (a, b),
          lambda n: (product[:2] * n, product[2:] * n), 4096, Steady(96.0, 99.0), share_a=True)
  profile(card, "mvmul dynamic K", matmul, dtypes.bf16, (a, b), lambda n: product * n, 4095,
          Steady(96.0, 100.0), dynamic=True)

  # Dynamic 0-trip matmul check (trips=0 must return all zeros!)
  ba, bb = upload_l1(card, a, dtypes.bf16), upload_l1(card, b, dtypes.bf16)
  try:
    z = bh.kernel(matmul, cores=1)(ba, bb, trips=0)
    try: np.testing.assert_array_equal(read_l1(z), np.zeros((4, 4, 16, 16), np.float32))
    finally: z.free()
  finally:
    ba.free(); bb.free()

  # K-stepping: linear, cyclic, strided, irregular, BFP4/BFP8 with real mantissas
  for m, n in ((64, 64), (2, 8)):
    ak = rng.integers(-1, 2, (m, 4, 16, 16)).astype(np.float32)
    bk = rng.integers(-1, 2, (n, 4, 16, 16)).astype(np.float32)
    prods = np.einsum("kmij,knjl->kmnil", ak[np.arange(n) % m], bk)
    def ref_k(trips, prods=prods):
      q, r = divmod(trips, prods.shape[0])
      return prods.sum(0) * q + prods[:r].sum(0)
    profile(card, f"mvmul LoFi K {m}x{n}", stepping, dtypes.bf16, (ak, bk), ref_k, 4095,
            Steady(32.0, 34.0), fidelity=1, cyclic=True)
    if m == n:
      profile(card, "mvmul LoFi linear K", stepping, dtypes.bf16, (ak, bk), lambda t, ln=n: ref_k(t * ln), 63,
              Steady(n * 32.0, n * 33.5), fidelity=1)
      profile(card, "mvmul LoFi strided K", stepping, dtypes.bf16, (ak.swapaxes(0, 1), bk), ref_k, 4095,
              Steady(32.0, 34.0), fidelity=1, cyclic=True, strided=True)

  for dt, phases in ((dtypes.bfp4, 1), (dtypes.bfp8, 2)):
    ak = rng.uniform(-2, 2, (128, 4, 16, 16)).astype(np.float32)
    bk = rng.uniform(-2, 2, (128, 4, 16, 16)).astype(np.float32)
    enc_fn, dec_fn = (pack_bfp8, unpack_bfp8) if dt is dtypes.bfp8 else (pack_bfp4, unpack_bfp4)
    da, db = enc_fn(ak, group=4), enc_fn(bk, group=4)
    ra, rb = dec_fn(da, group=4), dec_fn(db, group=4)
    prod_k = np.einsum("kmij,knjl->mnil", ra, rb)
    scale = float(np.abs(prod_k).max())
    def chk_k(n, p=prod_k, sc=scale):
      return lambda got: np.testing.assert_allclose(got, n * p, rtol=2e-2, atol=max(0.05, 5e-4 * n * sc))
    profile(card, f"mvmul {dt.name} K walk", stepping, dt, (da, db), chk_k, 63,
            Steady(128 * 32.0 * phases, 128 * 34.0 * phases), fidelity=phases)

  for k in (5, 17):
    ak, bk = rng.integers(-1, 2, (2, k, 4, 16, 16)).astype(np.float32)
    prods = np.einsum("kmij,knjl->kmnil", ak, bk)[np.arange(k) * 3 % k]
    def ref_irr(n, prods=prods):
      q, r = divmod(n, prods.shape[0])
      return prods.sum(0) * q + prods[:r].sum(0)
    profile(card, f"mvmul irregular K{k}", irregular, dtypes.bf16, (ak, bk), ref_irr, 4095,
            Steady(32.0, 75.0))

  # Odd-shaped row-major matmul with packer edge masks
  M, K, N = 21, 13, 25
  Ao = rng.uniform(-1, 1, (M, K)).astype(np.float32)
  Bo = rng.uniform(-1, 1, (K, N)).astype(np.float32)
  Ap = np.full((32, 16), 999.0, np.float32); Ap[:M, :K] = Ao
  Bp = np.full((16, 32), -888.0, np.float32); Bp[:K, :N] = Bo
  @bh.kernel(cores=1)
  def odd_rm_mm(g, ma, mb):
    al = ma.pack(dtypes.bf16, mask=(M, K))
    bl = mb.pack(dtypes.bf16, mask=(K, N))
    acc = g.l1((32, 32), dtypes.f32, layout=bh.ROW_MAJOR)
    (al @ bl).pack(dtypes.f32, to=acc, mask=(M, N))
    return acc
  ba, bb = upload_l1(card, Ap, dtypes.f32, layout=bh.ROW_MAJOR), upload_l1(card, Bp, dtypes.f32, layout=bh.ROW_MAJOR)
  try:
    got = odd_rm_mm(ba, bb)
    try:
      arr = read_l1(got)
      np.testing.assert_allclose(arr[:M, :N], Ao @ Bo, rtol=1e-2, atol=1e-2)
      assert np.all(arr[M:, :] == 0) and np.all(arr[:, N:] == 0)
    finally: got.free()
  finally:
    ba.free(); bb.free()


# =============================================================================
# GROUP 4: SFPU (macros, unary/binary/transcendentals, i32, bools, intrinsics,
#                reductions/bcast/shuffles, weird fusions & random DAG fuzzer)
# =============================================================================

MACRO_FAST = (
  ("exp", lambda v: v.exp(fast=True) * -0.25, lambda v: np.exp(v) * -0.25, 5.4, 6.6),
  ("exp2", lambda v: v.exp2(fast=True) * -0.25, lambda v: np.exp2(v) * -0.25, 5.4, 6.4),
  ("recip", lambda v: v.recip(fast=True) * 1.5, lambda v: 1.5 / v, 4.0, 4.4),
)
FUSED_FAST = (
  ("sigmoid", lambda v: v.sigmoid(fast=True) * 0.5, lambda v: sig(v) * 0.5, 5, 5.0, 8.5),
  ("silu", lambda v: v.silu(fast=True) * 0.5, lambda v: v * sig(v) * 0.5, 6, 6.0, 9.5),
  ("tanh", lambda v: v.tanh(fast=True) * 0.5, lambda v: np.tanh(v) * 0.5, 4, 4.0, 6.5),
  ("gelu", lambda v: v.gelu(fast=True) * 0.5, lambda v: gelu(v) * 0.5, 6, 6.0, 9.5),
  ("rsqrt", lambda v: v.rsqrt(fast=True) * 0.5, lambda v: 0.5 / np.sqrt(v), 16, 8.0, 8.5),
)


def _iter_ref(ref, x):
  def f(n):
    y = x
    for _ in range(n): y = ref(y)
    return y
  return f


@hw
@pytest.mark.parametrize("name,fn,ref,floor_32,limit_32,domain,rtol,atol", [
  # Basic arithmetic & unary (32-lane hardware floor vs current limit)
  ("neg", lambda v: -v, np.negative, 3, 3.2, "sym", 0, 0),
  ("abs", abs, np.abs, 3, 3.2, "sym", 0, 0),
  ("add", lambda v: v + 1.0, lambda v: v + 1.0, 3, 3.2, "sym", 0, 0),
  ("sub", lambda v: v - v, np.zeros_like, 3, 3.2, "sym", 0, 0),
  ("reverse sub", lambda v: 1.0 - v, lambda v: 1.0 - v, 3, 3.2, "sym", 0, 0),
  ("mul", lambda v: v * -1.0, np.negative, 3, 3.2, "sym", 0, 0),
  ("fused mad", lambda v: v * -1.0 + 3.0, lambda v: 3.0 - v, 3, 3.2, "sym", 0, 0),
  ("div scalar", lambda v: v / 2.0, lambda v: v / 2.0, 3, 3.2, "sym", 0, 0),
  ("div", lambda v: v / (abs(v) + 1.0), lambda v: v / (abs(v) + 1.0), 9, 9.4, "sym", 1e-5, 1e-6),
  ("reverse div", lambda v: 3.0 / (abs(v) + 1.0), lambda v: 3.0 / (abs(v) + 1.0), 9, 9.4, "sym", 1e-5, 1e-6),
  ("min", lambda v: v.minimum(0.0), lambda v: np.minimum(v, 0.0), 3, 4.2, "sym", 0, 0),
  ("max", lambda v: v.maximum(0.0), lambda v: np.maximum(v, 0.0), 3, 4.2, "sym", 0, 0),
  ("max_abs", lambda v: v.maximum(v * -1.0), np.abs, 4, 5.2, "sym", 0, 0),
  ("trunc", lambda v: v.trunc(), np.trunc, 13, 13.5, "sym", 0, 0),
  ("cast f32->i32->f32", lambda v: v.cast(dtypes.i32).cast(dtypes.f32), np.trunc, 13, 13.5, "sym", 0, 0),
  ("predicated abs", lambda v: (v < 0.0).where(-v, v), np.abs, 8, 8.4, "sym", 0, 0),
  ("bitcast xor+and", lambda v: ((v.bitcast(dtypes.i32) ^ 0x800000) & 0x7FFFFFFF).bitcast(dtypes.f32),
   lambda v: ((v.view(np.int32) ^ 0x800000) & 0x7FFFFFFF).view(np.float32), 4, 4.2, "sym", 0, 0),
  ("shift i32", lambda v: ((v.cast(dtypes.i32) << 1) >> 1).cast(dtypes.f32), np.trunc, 15, 15.6, "sym", 0, 0),
  # Exact transcendentals (hw floor = raw non-bubble instruction count/32L!)
  ("recip", lambda v: v.recip(), np.reciprocal, 6, 6.4, "pos", 1e-4, 1e-6),
  ("sqrt", lambda v: v.sqrt(), np.sqrt, 11, 11.5, "pos", 1e-5, 1e-6),
  ("rsqrt", lambda v: v.rsqrt(), lambda v: 1 / np.sqrt(v), 11, 11.5, "pos", 1e-5, 1e-6),
  ("exp_scale", lambda v: v.exp() * -0.25, lambda v: np.exp(v) * -0.25, 20, 29.0, "pos", 1e-5, 1e-6),
  ("exp2_scale", lambda v: v.exp2() * -0.25, lambda v: np.exp2(v) * -0.25, 16, 27.0, "pos", 1e-5, 1e-6),
  ("log2_bias", lambda v: v.log2() + 3.0, lambda v: np.log2(v) + 3.0, 24, 31.0, "pos", 1e-5, 1e-6),
  ("log_bias", lambda v: v.log() + 3.0, lambda v: np.log(v) + 3.0, 25, 33.5, "pos", 1e-5, 1e-6),
  ("sigmoid", lambda v: v.sigmoid(), sig, 25, 37.5, "pos", 1e-5, 1e-6),
  ("silu", lambda v: v.silu(), lambda v: v * sig(v), 28, 40.5, "pos", 1e-5, 1e-6),
  ("tanh", lambda v: v.tanh(), np.tanh, 36, 49.5, "pos", 3e-4, 1e-6),
  ("gelu", lambda v: v.gelu(), gelu, 40, 52.5, "pos", 1e-5, 1e-6),
  # Fast transcendentals & load macros
  ("rsqrt_fast", fast("rsqrt"), lambda v: 1 / np.sqrt(v), 7, 7.4, "pos", 0.02, 0.01),
  ("recip_fast", fast("recip"), np.reciprocal, 1, 1.15, "pos", 0.02, 0.01),
  ("sigmoid_fast", fast("sigmoid"), sig, 3, 3.3, "pos", 0.06, 0.02),
  ("silu_fast", fast("silu"), lambda v: v * sig(v), 3, 3.3, "pos", 0.06, 0.02),
  ("gelu_fast", fast("gelu"), gelu, 3, 3.3, "pos", 0.06, 0.02),
  ("tanh_fast", fast("tanh"), lambda v: exact_lut6(v, "tanh_fast"), 1, 1.15, "tanh0", 1e-5, 1e-6),
  # Row reductions
  ("row_max", lambda v: v.max(over=bh.cols), lambda v: np.broadcast_to(v.max(-1, keepdims=True), v.shape), 7.5, 13.5, "sym", 0, 0),
  ("row_mean", lambda v: (v * 0.0625).sum(over=bh.cols),
   lambda v: np.broadcast_to(v.mean(-1, keepdims=True), v.shape), 10.5, 16.5, "sym", 1e-5, 1e-6),
], ids=lambda v: v if isinstance(v, str) else "")
def test_sfpu_issue_roofline(card, name, fn, ref, floor_32, limit_32, domain, rtol, atol):
  rng = np.random.default_rng(24)
  if domain == "pos": x = rng.uniform(0.5, 2.0, (FACES, 16, 16)).astype(np.float32)
  elif domain == "tanh0": x = rng.uniform(-0.45, 0.45, (FACES, 16, 16)).astype(np.float32)
  else: x = rng.integers(-18, 15, (FACES, 16, 16)).astype(np.float32) / 4
  n32 = FACES * 8
  profile(card, f"sfpu {name}", vector, dtypes.f32, (x,), _iter_ref(ref, x), TRIPS,
          Steady(n32 * floor_32, n32 * limit_32), op=fn, rtol=rtol, atol=atol)


@hw
def test_sfpu_wide_domains_and_all_lut_pieces(card):
  """Verify transcendentals, fast LUTs, exp/tanh clamps, and negative divisors over full domains (no fixed-point masking)."""
  rng = np.random.default_rng(71)
  # Cover negative + positive, piece 0..5 of every 6-piece LUT ([-6, 6]), and clamp extremes ([-140, 140])!
  wide = np.concatenate([
    rng.uniform(-6.0, 6.0, (8, 16, 16)),
    rng.uniform(-140.0, 140.0, (4, 16, 16)),
    np.broadcast_to(np.array([-130, -89, -25, -4.5, -3.5, -2.5, -1.75, -1.25, -0.75, -0.25, 0.0, 0.25, 0.75, 1.75, 3.5, 90],
                             np.float32), (4, 16, 16)),
  ], axis=0).astype(np.float32)
  # 1. Exact & fast LUTs across ALL 6 pieces and both signs (odd=True & odd=False!)
  for name, fn, ref, rtol, atol in [
    ("tanh_fast all pieces", fast("tanh"), lambda v: exact_lut6(v, "tanh_fast"), 1e-5, 1e-5),
    ("sigmoid_fast all pieces", fast("sigmoid"), lambda v: exact_lut6(v, "sigmoid_fast"), 1e-5, 1e-5),
    ("silu_fast all pieces", fast("silu"), lambda v: exact_lut6(v, "silu_fast"), 1e-4, 1e-4),
    ("gelu_fast all pieces", fast("gelu"), lambda v: exact_lut6(v, "gelu_fast"), 1e-4, 1e-4),
    ("sigmoid exact wide", lambda v: v.sigmoid(), lambda v: sig(v), 1e-5, 1e-6),
    ("silu exact wide", lambda v: v.silu(), lambda v: v * sig(v), 1e-4, 1e-5),
    ("tanh exact wide+clamp", lambda v: v.tanh(), np.tanh, 3e-4, 1e-5),
    ("gelu exact wide", lambda v: v.gelu(), gelu, 1e-4, 1e-4),
  ]:
    w = wide[:8] if "silu" in name or "gelu" in name else wide
    bx = upload_l1(card, w, dtypes.f32)
    try:
      out = bh.kernel(lambda g, v, f=fn: f(v).pack(), cores=1)(bx)
      try: np.testing.assert_allclose(read_l1(out), ref(w), rtol=rtol, atol=atol)
      finally: out.free()
    finally: bx.free()

  # 2. exp/exp2/log2/log with reload timing + wide negative/positive range (including clamps for exact exp/exp2)
  x = rng.uniform(-10, 4, (FACES, 16, 16)).astype(np.float32)
  for name, ref, floor, limit in [
    ("exp_fast", np.exp, 240.0, 510.0),
    ("exp2_fast", np.exp2, 240.0, 510.0),
    ("exp", np.exp, 2400.0, 3500.0),
    ("exp2", np.exp2, 1900.0, 3250.0),
    ("log2", np.log2, 2900.0, 3900.0),
  ]:
    data = x + 11 if name == "log2" else x
    cheap = name.endswith("_fast")
    fn = fast(name.removesuffix("_fast")) if cheap else operator.methodcaller(name)
    profile(card, f"sfpu reload {name}", reload, dtypes.f32, (data,), ref(data), 1024,
            Steady(floor, limit), op=fn, rtol=0.035 if cheap else 1e-5, atol=1e-6)

  # 3. Negative divisors and exact exp/exp2 clamping boundaries
  neg_div = np.where(np.abs(wide[:4]) < 0.25, -1.5, wide[:4]).astype(np.float32)
  bx = upload_l1(card, neg_div, dtypes.f32)
  try:
    out = bh.kernel(lambda g, v: (1.0 / v).pack(), cores=1)(bx)
    try: np.testing.assert_allclose(read_l1(out), 1.0 / neg_div, rtol=1e-5, atol=1e-6)
    finally: out.free()
  finally: bx.free()

  # 4. Stochastic rounding (bf16 & f16)
  for dt, step in [(dtypes.bf16, 2.0**-7), (dtypes.f16, 2.0**-10)]:
    lo = 1 + np.random.default_rng(23).integers(0, 120, (FACES, 16, 16)).astype(np.float32) * step
    def chk_sr(actual, lo=lo, step=step): np.testing.assert_array_equal(np.unique(actual - lo), [0.0, step])
    profile(card, f"sfpu stoch_round {dt.name}", reload, dtypes.f32, (lo + step / 2,),
            lambda _, chk=chk_sr: chk, 2048, Steady(384.0, 575.0), op=lambda v, dt=dt: v.stoch_round(dt))


@hw
@pytest.mark.parametrize("name,fn,ref,floor_32,limit_32,wide_in,rtol,atol", [
  *((f"fused_{n}_fast", fn, ref, fl, lim, False, 0.06, 0.02) for n, fn, ref, _, fl, lim in FUSED_FAST),
  *((f"macro_{n}_fast", fn, ref, fl, lim, n in ("exp", "exp2"), 0.035 if n in ("exp", "exp2") else 0.06,
     1e-7 if n in ("exp", "exp2") else 0.02) for n, fn, ref, fl, lim in MACRO_FAST),
], ids=lambda v: v if isinstance(v, str) else "")
def test_sfpu_fused_and_macro_fast(card, name, fn, ref, floor_32, limit_32, wide_in, rtol, atol):
  x = np.random.default_rng(82 if wide_in else 24).uniform(-10 if wide_in else 0.5, 4 if wide_in else 2.0, (FACES, 16, 16)).astype(np.float32)
  n32 = FACES * 8
  profile(card, name, vector, dtypes.f32, (x,), _iter_ref(ref, x), TRIPS,
          Steady(n32 * floor_32, n32 * limit_32), op=fn, rtol=rtol, atol=atol)


@hw
def test_sfpu_i32_bools_and_comparisons(card):
  """Cover ALL untested sfpu.py integer, sign-magnitude, variable ==/!=, -0.0, compound bool & mixed _common paths."""
  rng = np.random.default_rng(404)
  # 1. Float comparisons vs 0.0, variable-vs-variable (==, !=, <, <=, >, >=), and -0.0 == +0.0 / -0.0 < +0.0!
  a = rng.integers(-8, 9, (1, 16, 16)).astype(np.float32) / 2
  b = rng.integers(-8, 9, (1, 16, 16)).astype(np.float32) / 2
  a[0, 0, :4] = [-0.0, 0.0, -0.0, 1.5]
  b[0, 0, :4] = [0.0, -0.0, -0.0, 1.5]
  @bh.kernel(cores=1)
  def flt_cmp_and_bools(g, x, y):
    p_eq = x == y                 # var-vs-var == with -0.0 normalization (sfpu.py:451-452)
    p_ne = x != y                 # var-vs-var !=
    p_eq1 = x == 1.5              # non-zero const ==
    p_lt = x < y                  # var-vs-var < with _zeros(-0.0, +0.0)
    # Compound boolean conditions (sfpu.py:426-439): &, |, ~, ^, bool ==, nested where, cast(bool)
    p_and = (x < 0.0) & (y > 0.0)
    p_or = (x < -1.0) | (y > 1.0)
    p_demorgan = ~((x >= 0.0) & (y <= 0.0))
    p_xor = (x < 0.0) ^ (y < 0.0)
    p_beq = (x < 0.0) == (y < 0.0)
    p_nested = (x < 0.0).where(y < 0.0, y > 1.0)
    p_cast = x.cast(dtypes.bool)
    return (
      p_eq.where(1.0, -1.0).pack(),
      p_ne.where(1.0, -1.0).pack(),
      p_eq1.where(1.0, -1.0).pack(),
      p_lt.where(1.0, -1.0).pack(),
      p_and.where(x, y).pack(),
      p_or.where(x, y).pack(),
      p_demorgan.where(1.0, 0.0).pack(),
      p_xor.where(1.0, 0.0).pack(),
      p_beq.where(1.0, 0.0).pack(),
      p_nested.where(x + y, x - y).pack(),
      p_cast.where(1.0, 0.0).pack(),
    )
  ba, bb = upload_l1(card, a, dtypes.f32), upload_l1(card, b, dtypes.f32)
  try:
    outs = flt_cmp_and_bools(ba, bb)
    refs = (
      np.where(a == b, 1.0, -1.0),
      np.where(a != b, 1.0, -1.0),
      np.where(a == 1.5, 1.0, -1.0),
      np.where(a < b, 1.0, -1.0),
      np.where((a < 0) & (b > 0), a, b),
      np.where((a < -1) | (b > 1), a, b),
      np.where(~((a >= 0) & (b <= 0)), 1.0, 0.0),
      np.where((a < 0) ^ (b < 0), 1.0, 0.0),
      np.where((a < 0) == (b < 0), 1.0, 0.0),
      np.where(np.where(a < 0, b < 0, b > 1), a + b, a - b),
      np.where(a != 0, 1.0, 0.0),
    )
    try:
      for out, ref in zip(outs, refs, strict=True):
        np.testing.assert_array_equal(read_l1(out), ref.astype(np.float32))
    finally:
      for o in outs: o.free()
  finally:
    ba.free(); bb.free()

  # 2. Full i32 SFPU arithmetic, bitwise (~, |, &, ^, <<, >>), sign-magnitude ordering (<, <=, >, >=, min, max),
  #    non-negative fast path, large const iadd, * pow2, * -1, and mixed _common (f32 + i32, i32 + bool)!
  ia = rng.integers(-5000, 5000, (2, 16, 16), dtype=np.int32)
  ib = rng.integers(-5000, 5000, (2, 16, 16), dtype=np.int32)
  ia[0, 0, :5] = np.array([-2048, -1, 0, 1, 2047], dtype=np.int32)
  ib[0, 0, :5] = np.array([-5, -1, 0, 5, -2048], dtype=np.int32)
  @bh.kernel(cores=1)
  def i32_all(g, x, y, fx):
    o_arith = ((x + 17) - (y * 4) + (x * -1) + (-y) + 5000).pack(dtypes.i32)  # imm iadd, pow2 mul, neg, large const
    o_bit = ((~x) | (y & 0xFF) ^ (x >> 2) ^ (y << 3)).pack(dtypes.i32)       # ~, |, &, ^, arith shr, shl
    o_min_neg = x.minimum(y).pack(dtypes.i32)                                # sign-mag min (both signed)
    o_max_neg = x.maximum(y).pack(dtypes.i32)                                # sign-mag max (both signed)
    o_min_pos = x.minimum(5).pack(dtypes.i32)                                # _nonneg_int fast path
    o_cmp_signed = (x < y).where(1, 0).pack(dtypes.i32)                      # sign-mag <
    o_cmp_negc = (x < -10).where(1, 0).pack(dtypes.i32)                      # sign-mag const <
    o_cmp_posc = (x < 5).where(1, 0).pack(dtypes.i32)                        # _nonneg_int <
    o_common = (fx + x).pack(dtypes.f32)                                     # _common(f32, i32)
    o_refmax = bh.sfpu.maximum(1.5, fx).pack(dtypes.f32)                     # reflected maximum(scalar, x)
    return o_arith, o_bit, o_min_neg, o_max_neg, o_min_pos, o_cmp_signed, o_cmp_negc, o_cmp_posc, o_common, o_refmax
  bia, bib, bfx = upload_l1(card, ia, dtypes.i32), upload_l1(card, ib, dtypes.i32), upload_l1(card, a[:2], dtypes.f32)
  try:
    outs = i32_all(bia, bib, bfx)
    refs = (
      ((ia + 17) - (ib * 4) + (ia * -1) + (-ib) + 5000).astype(np.int32),
      ((~ia) | (ib & 0xFF) ^ (ia >> 2) ^ (ib << 3)).astype(np.int32),
      np.minimum(ia, ib),
      np.maximum(ia, ib),
      np.minimum(ia, 5),
      np.where(ia < ib, 1, 0).astype(np.int32),
      np.where(ia < -10, 1, 0).astype(np.int32),
      np.where(ia < 5, 1, 0).astype(np.int32),
      a[:2] + ia.astype(np.float32),
      np.maximum(1.5, a[:2]),
    )
    try:
      for out, ref in zip(outs, refs, strict=True):
        np.testing.assert_array_equal(read_l1(out), ref)
    finally:
      for o in outs: o.free()
  finally:
    bia.free(); bib.free(); bfx.free()


@hw
def test_sfpu_intrinsics_coords_and_transpose4(card):
  rng = np.random.default_rng(25)
  x = rng.uniform(-3, 3, (FACES, 16, 16)).astype(np.float32)
  n32 = FACES * 8
  for name, fn, ref, floor_32, limit_32 in [
    ("ror8", bh.sfpu.ror8, lambda v: np.roll(v, 2, axis=-1), 3, 4.2),
    ("fold_rows max4", lambda v: bh.sfpu.fold_rows(v, "max"),
     lambda v: np.repeat(v.reshape(*v.shape[:-2], 4, 4, 16).max(-2), 4, axis=-2), 9, 12.5),
    ("setexp", lambda v: bh.sfpu.setexp(v, 127), lambda v: np.frexp(v)[0] * 2, 3, 3.2),
    ("exman", lambda v: bh.sfpu.exman(v).cast(dtypes.f32), lambda v: np.abs(np.frexp(v)[0]) * 2.0**24, 5, 5.3),
    ("lane_col", lambda v: v + (bh.lane_col() & 1).cast(dtypes.f32),
     lambda v: v + (np.arange(16, dtype=np.int32) & 1).astype(np.float32), 8, 9.4),
  ]:
    profile(card, f"sfpu {name}", vector, dtypes.f32, (x,), _iter_ref(ref, x), TRIPS,
            Steady(n32 * floor_32, n32 * limit_32), op=fn)

  # exexp, custom lut6, lane_row + causal mask on silicon (incl. short faces), bh.full, 4-arg & 8-arg distinct transpose4!
  t4 = rng.uniform(0.25, 4.0, (4, 16, 16)).astype(np.float32)
  @bh.kernel(cores=1)
  def intrinsics_extra(g, v):
    # exexp: returns unbiased exponent (e - 127)
    o_exp = bh.sfpu.exexp(v[0]).cast(dtypes.f32).pack()
    # custom lut6 (cut=3, odd=False)
    o_lut = bh.sfpu.lut6(v[0], (1.0, 0.5, 0.25, 0.125, 0.0625, 0.0), (0.0, 0.25, 0.5, 0.75, 1.0, 2.0), cut=3, odd=False).pack()
    # lane_row & causal mask (lane_row < lane_col) & bh.full
    causal = (bh.lane_row() < bh.lane_col()).where(v[0], bh.full((16, 16), -9.0)).pack()
    coords = (bh.lane_row() * 16 + bh.lane_col() + bh.full((16, 16), 0, dtypes.i32)).pack(dtypes.i32, to=g.l1((16, 16), dtypes.i32))
    # fold_rows uses sfpu.transpose4 internally; also exercise direct 4-arg distinct bh.sfpu.transpose4 on silicon!
    o_fold = bh.sfpu.fold_rows(v[0], "add", rows=4).pack()
    r0, r1, r2, r3 = bh.sfpu.transpose4(v[3] + 1.0, v[1] + 2.0, v[0] + 3.0, v[2] + 4.0)
    o_tr4 = (r0 + r1 * 2.0 + r2 * 3.0 + r3 * 4.0).pack()
    return o_exp, o_lut, causal, coords, o_fold, o_tr4
  bt = upload_l1(card, t4, dtypes.f32)
  try:
    o_exp, o_lut, causal, coords, o_fold, o_tr4 = intrinsics_extra(bt)
    try:
      _, exp_ref = np.frexp(t4[0])
      np.testing.assert_array_equal(read_l1(o_exp), (exp_ref - 1).astype(np.float32))
      # Verify custom lut6 piecewise linear
      av = np.abs(t4[0])
      idx = np.searchsorted((0.5, 1.0, 1.5, 2.0, 3.0), av, side="right")
      lut_ref = np.array([1.0, 0.5, 0.25, 0.125, 0.0625, 0.0], np.float32)[idx] * av + np.array([0.0, 0.25, 0.5, 0.75, 1.0, 2.0], np.float32)[idx]
      np.testing.assert_allclose(read_l1(o_lut), lut_ref, rtol=2e-3, atol=2e-3)
      rows_i, cols_i = np.arange(16, dtype=np.int32)[:, None], np.arange(16, dtype=np.int32)[None, :]
      np.testing.assert_array_equal(read_l1(causal), np.where(rows_i < cols_i, t4[0], -9.0))
      np.testing.assert_array_equal(read_l1(coords), rows_i * 16 + cols_i)
      fold_ref = np.repeat(t4[0].reshape(4, 4, 16).sum(axis=1, keepdims=True), 4, axis=1).reshape(16, 16)
      np.testing.assert_allclose(read_l1(o_fold), fold_ref, rtol=1e-5)
      # SFPTRANSP transposes 4x4 groups along the 4-row dimension across L0..L3
      ins = np.stack([t4[3] + 1.0, t4[1] + 2.0, t4[0] + 3.0, t4[2] + 4.0], axis=0).reshape(4, 4, 4, 16)
      # Within each 4-row block (axis 2), transpose (lreg=axis 0, row_in_4=axis 2) -> swapaxes(0, 2)
      tr = ins.swapaxes(0, 2).reshape(4, 16, 16)
      np.testing.assert_allclose(read_l1(o_tr4), tr[0] + tr[1] * 2.0 + tr[2] * 3.0 + tr[3] * 4.0, rtol=1e-5)
    finally:
      for o in (o_exp, o_lut, causal, coords, o_fold, o_tr4): o.free()
  finally:
    bt.free()

  # Short-face lane_row on silicon (rows in (1, 2, 4, 8))
  for rows in (1, 2, 4, 8):
    s = np.zeros((2, rows, 16), dtype=np.int32)
    bs = upload_l1(card, s, dtypes.i32)
    try:
      out = bh.kernel(lambda g, v: (v + bh.lane_row() * 16 + bh.lane_col()).pack(dtypes.i32), cores=1)(bs)
      try:
        ref = np.broadcast_to(np.arange(rows, dtype=np.int32)[:, None] * 16 + np.arange(16, dtype=np.int32)[None, :], (2, rows, 16))
        np.testing.assert_array_equal(read_l1(out), ref)
      finally: out.free()
    finally: bs.free()


@hw
def test_sfpu_reduce_bcast_and_shuffles(card):
  # Reductions (sum & max: over=rows incl. rows=4, over=cols, over=all, masked valid)
  s = np.random.default_rng(77).integers(-4, 5, (8, 1, 16)).astype(np.float32)
  profile(card, "reduce sum_all 8x1r", reload, dtypes.f32, (s,), np.broadcast_to(s.sum(), (1, 16)), 4096,
          Steady(40.0, 105.0), op=lambda a: a.sum())
  y_m = np.broadcast_to(s.reshape(-1)[:117].sum(), (1, 16))
  profile(card, "reduce masked sum", reload, dtypes.f32, (s.reshape(1, 8, 1, 16),), y_m, 4096,
          Steady(45.0, 122.0), valid=(1, 117), op=lambda a: a.sum())
  x = np.random.default_rng(32).integers(-18, 15, (4, 16, 16)).astype(np.float32)
  for n, ref, floor, lim in [(16, np.sum, 120.0, 225.0), (16, np.max, 120.0, 240.0),
                             (8, np.sum, 90.0, 176.0), (4, np.sum, 60.0, 142.0), (2, np.max, 50.0, 108.0)]:
    a = x[:, :n]
    profile(card, f"reduce {ref.__name__} rows {n}", reload, dtypes.f32, (a,), ref(a, axis=1, keepdims=True), 4096,
            Steady(floor, lim), op=operator.methodcaller(ref.__name__, over=bh.rows))
  for ref, floor, lim in [(np.sum, 150.0, 265.0), (np.max, 150.0, 285.0)]:
    profile(card, f"reduce {ref.__name__} full", reload, dtypes.f32, (x,), np.broadcast_to(ref(x), (1, 16)), 4096,
            Steady(floor, lim), op=operator.methodcaller(ref.__name__))
  neg = -np.abs(x[:1, :8].reshape(1, 8, 1, 16)) - 1
  neg[:, -1, :, 5:] = 10
  profile(card, "reduce masked max", reload, dtypes.f32, (neg,), np.broadcast_to(neg.reshape(-1)[:117].max(), (1, 16)), 4096,
          Steady(50.0, 136.0), valid=(1, 117), op=lambda v: v.max())

  # Broadcasts (row, expand row, col 16r + short-face col 4r, scalar, elem, scale, implicit 1r->16r bcast)
  xb = np.random.default_rng(33).integers(-8, 9, (4, 16, 16)).astype(np.float32)
  r = xb[:, :1]
  for name, data, fn, ref, floor, lim in [
    ("bcast row", xb, lambda a: a.bcast(row=15), np.broadcast_to(xb[:, 15:], xb.shape), 64.0, 138.0),
    ("bcast expand row", r, lambda a: a.bcast(row=0), np.broadcast_to(r, xb.shape), 56.0, 112.0),
    ("bcast col 16r", xb, lambda a: a.bcast(col=0), np.broadcast_to(xb[..., :1], xb.shape), 240.0, 465.0),
    ("bcast col 4r", xb[:, :4], lambda a: a.bcast(col=0), np.broadcast_to(xb[:, :4, :1], (4, 4, 16)), 60.0, 160.0),
    ("bcast scalar", xb, lambda a: a.bcast(row=6, col=0), np.broadcast_to(xb[:, 6:7, :1], xb.shape), 100.0, 220.0),
  ]:
    profile(card, name, reload, dtypes.f32, (data,), ref, 4096, Steady(floor, lim), op=fn)
  profile(card, "bcast elem", reload, dtypes.f32, (r,), np.broadcast_to(r[0, :, 11:12], (1, 16)), 4096,
          Steady(25.0, 58.0), load=lambda a: a[0], op=lambda a: a.bcast(col=11))
  profile(card, "bcast scale", reload, dtypes.f32, (r,), r * r.sum(), 4096, Steady(50.0, 115.0), op=lambda v: v * v.sum())

  # Implicit 1-row -> 16-row broadcast in binary lane ops (authored.py:461)
  bx, br = upload_l1(card, xb, dtypes.f32), upload_l1(card, r, dtypes.f32)
  try:
    out = bh.kernel(lambda g, a, b: (a + b).pack(), cores=1)(bx, br)
    try: np.testing.assert_array_equal(read_l1(out), xb + r)
    finally: out.free()
  finally:
    bx.free(); br.free()

  # Shuffles, RoPE, and Bitonic Sort (including shift_rows >= 4 zero-fill & sort descending!)
  xs = np.random.default_rng(19).uniform(-2, 2, (FACES, 16, 16)).astype(np.float32)
  def shift_ref(axis, k):
    def f(v):
      y = np.roll(v, k, axis=axis)
      if abs(k) >= v.shape[axis]: y[...] = 0
      else: y.swapaxes(axis, 0)[slice(k) if k >= 0 else slice(k, None)] = 0
      return y
    return f
  def sort_step_ref(d, size=16, desc=False):
    def f(v):
      j = np.arange(16)
      p = v[..., j ^ d]
      asc = ((j & size) == 0) if size < 16 else np.ones(16, dtype=bool)
      if desc: asc = ~asc
      take_min = ((j // d) % 2 == 0) == asc
      return np.where(take_min, np.minimum(v, p), np.maximum(v, p))
    return f
  n32 = FACES * 8
  for name, fn, ref, floor_32, lim_32 in [
    ("swap_adjacent", lambda v: v.swap_adjacent(), lambda v: v[..., np.arange(16) ^ 1], 2.5, 3.2),
    ("shift_cols+3", lambda v: v.shift_cols(3), shift_ref(2, 3), 5.0, 5.4),
    ("shift_cols-5", lambda v: v.shift_cols(-5), shift_ref(2, -5), 20.0, 21.0),
    ("shift_rows+2", lambda v: v.shift_rows(2), shift_ref(1, 2), 4.0, 5.2),
    ("shift_rows-3", lambda v: v.shift_rows(-3), shift_ref(1, -3), 3.25, 3.6),
    ("shift_rows+5", lambda v: v.shift_rows(5), shift_ref(1, 5), 3.0, 5.0),
    ("shift_rows-6", lambda v: v.shift_rows(-6), shift_ref(1, -6), 3.0, 3.25),
    ("sort_step_1", lambda v: v.sort_step(1, 16), sort_step_ref(1, 16), 2.5, 3.2),
    ("sort_step_4_s8_desc", lambda v: v.sort_step(4, 8, descending=True), sort_step_ref(4, 8, True), 23.0, 30.5),
    ("sort_asc", lambda v: v.sort(), np.sort, 170.0, 192.0),
    ("sort_desc", lambda v: v.sort(descending=True), lambda v: np.sort(v)[..., ::-1], 170.0, 192.0),
  ]:
    profile(card, f"shuf {name}", vector, dtypes.f32, (xs,), _iter_ref(ref, xs), TRIPS,
            Steady(n32 * floor_32, n32 * lim_32), op=fn)

  def rope_loop(g, a, cos, sin, *, trips):
    for _, st in g.loop(trips, carry=dict(v=a)): st.next(v=st.v.rope(cos, sin))
    return st.v.pack()
  x4 = np.random.default_rng(20).uniform(-2, 2, (4, 16, 16)).astype(np.float32)
  theta = np.full_like(x4, 0.01)
  c, s_th = np.cos(theta), np.sin(theta)
  def rope_ref(n):
    cn, sn = np.cos(n * theta), np.sin(n * theta)
    rot = x4[..., np.arange(16) ^ 1].copy(); rot[..., ::2] *= -1
    return x4 * cn + rot * sn
  profile(card, "shuf rope", rope_loop, dtypes.f32, (x4, c, s_th), rope_ref, TRIPS,
          Steady(256.0, 395.0), rtol=1e-4, atol=1e-4)


@hw
def test_sfpu_composition_and_weird_fusions(card):
  # 1. Compositions (tightened softmax tolerance: atol=2e-3 instead of 0.02!)
  x = np.random.default_rng(46).integers(-8, 9, (4, 16, 16)).astype(np.float32) / 8
  r = x[:, :1]
  rms = r / np.sqrt(np.mean(r * r, keepdims=True) + 1e-5)
  soft = np.exp(r) / np.sum(np.exp(r), keepdims=True)
  a, b, c, d = x[0], x[1], x[2], x[3]
  for name, data, fn, expected, floor, limit, rtol, atol in (
    ("RMSNorm 64", r, rms_norm, rms, 80.0, 166.0, 0.02, 0.005),
    ("softmax 64", r, softmax, soft, 140.0, 398.0, 0.05, 0.002),
    ("SwiGLU", x, lambda v: v[:2].silu(fast=True) * v[2:], x[:2] * sig(x[:2]) * x[2:], 96.0, 218.0, 0.06, 0.02),
    ("live SiLU", x, lambda v: v.silu(fast=True) + v, x * sig(x) + x, 192.0, 365.0, 0.06, 0.02),
    ("four live faces", x, four_live, (a * b + c * d) * (a * c + b * d) + (a * d + b * c), 112.0, 210.0, 0, 0),
  ):
    profile(card, f"comp {name}", reload, dtypes.f32, (data,), expected, 2048, Steady(floor, limit), op=fn, rtol=rtol, atol=atol)

  # 2. Dst reuse, slices, stacks, mixed typed_stack
  xd = np.random.default_rng(31).integers(-18, 15, (4, 16, 16)).astype(np.float32) / 4
  def saved(v):
    mask, i = v < 0.0, v.cast(dtypes.i32)
    return mask.where(abs(v), i.cast(dtypes.f32))
  for name, fn, ref, floor, lim in [
    ("typed stack", typed_stack, np.where(xd[[0, 2]] < 0.0, np.trunc(xd[[2, 0]]), 3.0), 400.0, 920.0),
    ("slice and face", lambda v: v[:1] * v + v[2], xd[:1] * xd + xd[2:3], 128.0, 232.0),
    ("saved mask+i32", saved, np.where(xd < 0.0, np.abs(xd), np.trunc(xd)), 350.0, 660.0),
    ("face reuse", lambda v: v[0] * v, xd[:1] * xd, 112.0, 200.0),
    ("sum faces", sum, xd.sum(0), 64.0, 134.0),
    ("stack", lambda v: bh.stack(*(v[i] for i in (2, 0, 1))), xd[[2, 0, 1]], 48.0, 116.0),
  ]:
    profile(card, f"dst {name}", reload, dtypes.f32, (xd,), ref, 4096, Steady(floor, lim), op=fn, rtol=1e-6)

  # 3. Weird SFPU fusion/allocator/spill torture tests on silicon!
  rng = np.random.default_rng(32)
  # (a) LReg auto-split
  def split_lreg(g, x):
    values = [x + i for i in range(8)]
    return (sum(values) * sum(reversed(values))).pack()
  # (b) Dst auto-spill (17 pinned faces > 16 Dst faces)
  def spill_dst(g, x):
    values = [(v + 1)._pin() for v in x]
    total = values[0]
    for v in values[1:]: total = (total + v)._pin()
    return total.pack()
  # (c) >8 Dst operands auto-split pass (_split_pass "Dst operands", authored.py:1385, 1535)
  def split_dst_operands(g, x):
    # 10 separate pinned 1-face inputs summed in one expression -> >8 Dst operands!
    ps = [(x[i] + float(i))._pin() for i in range(10)]
    return sum(ps).pack()
  # (d) Auto-spill across branch join (_spill_join, authored.py:1466-1482)
  def spill_branch_join(g, x):
    p = g.param("p", 0, 2)
    keep = (x[:9] + 1.0)._pin()
    return p.where(keep, (x[:9] * 2.0)._pin()).pack(), keep.pack()
  # (e) Loop-invariant Dst spill inside a loop (authored.py:1436)
  def spill_loop_inv(g, x):
    vals = [(v + 1.0)._pin() for v in x]
    for _, c in g.loop(3, carry=dict(acc=bh.zeros((16, 16)))):
      c.next(acc=c.acc + sum(vals))
    return c.acc.pack()
  # (f) Two incompatible LUT6 tables + transpose4 + post-sort load-macro cancellation (lower.py:625)
  def weird_lut_macro_transp(g, x):
    # Two LUTs: must split into 2 passes
    two_luts = x[0].tanh(fast=True) + x[0].sigmoid(fast=True)
    # transpose4 + lut6: must split since SFPTRANSP clobbers L0..L7
    tr_lut = bh.sfpu.fold_rows(x[1], "max") + x[1].tanh(fast=True)
    # Post-sort macro cancellation: exp(fast) + another consumer reading x[2] AFTER exp(fast) is pinned
    a_e = x[2].exp(fast=True)._pin()
    b_e = (x[2] * 2.0 + 1.0)._pin()
    macro_cancel = a_e + b_e
    return two_luts.pack(), tr_lut.pack(), macro_cancel.pack()

  d1 = rng.integers(-8, 9, (16, 16)).astype(np.float32)
  d17 = rng.integers(-8, 9, (17, 16, 16)).astype(np.float32)
  d12 = rng.integers(-4, 5, (12, 16, 16)).astype(np.float32)
  d4 = rng.uniform(-2.0, 2.0, (4, 16, 16)).astype(np.float32)

  for fn, data, ref_fn, sc in [
    (split_lreg, d1, lambda d: (8 * d + 28) ** 2, {}),
    (spill_dst, d17, lambda d: (d + 1).sum(axis=0), {}),
    (split_dst_operands, d12, lambda d: sum(d[i] + i for i in range(10)), {}),
    (spill_branch_join, d12[:9].copy(), lambda d: (d + 1.0, d + 1.0), {"p": 1}),
    (spill_branch_join, d12[:9].copy(), lambda d: (d * 2.0, d + 1.0), {"p": 0}),
    (spill_loop_inv, d17, lambda d: (d + 1).sum(axis=0) * 3, {}),
  ]:
    bx = upload_l1(card, data, dtypes.f32)
    try:
      out = build_kernel(fn, bx, cores=1)(bx, **sc)
      try: check(out, ref_fn(data))
      finally:
        for o in (out if isinstance(out, tuple) else (out,)): o.free()
    finally: bx.free()

  bx4 = upload_l1(card, d4, dtypes.f32)
  try:
    o1, o2, o3 = bh.kernel(weird_lut_macro_transp, cores=1)(bx4)
    try:
      np.testing.assert_allclose(read_l1(o1), exact_lut6(d4[0], "tanh_fast") + exact_lut6(d4[0], "sigmoid_fast"), rtol=1e-4, atol=1e-4)
      fold_ref = np.repeat(d4[1].reshape(4, 4, 16).max(-2), 4, axis=-2)
      np.testing.assert_allclose(read_l1(o2), fold_ref + exact_lut6(d4[1], "tanh_fast"), rtol=1e-4, atol=1e-4)
      np.testing.assert_allclose(read_l1(o3), np.exp(d4[2]) + (d4[2] * 2 + 1), rtol=4e-2, atol=2e-2)
    finally:
      o1.free(); o2.free(); o3.free()
  finally:
    bx4.free()


@hw
def test_sfpu_random_mixed_dags(card):
  """Randomized multi-output SFPU DAG fuzzer mixing arithmetic, transcendentals, i32/bool casts, compound preds & coords."""
  def random_dag(r, leaves, ops, outputs, is_np):
    vals = [(v, 8.0, 0, True) for v in leaves]
    row_c = np.arange(16, dtype=np.int32)[:, None] if is_np else bh.lane_row()
    col_c = np.arange(16, dtype=np.int32)[None, :] if is_np else bh.lane_col()
    for _ in range(ops):
      (a, ba, da, ea), (b, bb, db, eb) = (vals[int(r.integers(len(vals)))] for _ in range(2))
      c = float(r.choice((-2.0, 0.5, 2.0, 3.0)))
      kind = int(r.integers(14))
      # Avoid discontinuous comparisons/trunc on 1-ULP transcendental outputs (e.g. sigmoid(0)==0.5, trunc(recip(1))).
      exact_ab = ea and eb
      if kind == 0: new, ex = (a + b, ba + bb), exact_ab
      elif kind == 1: new, ex = (a - b, ba + bb), exact_ab
      elif kind == 2: new, ex = ((a * b, ba * bb) if da == db == 0 else (a * c, ba * abs(c))), exact_ab if da == db == 0 else ea
      elif kind == 3: new, ex = ((np.maximum(a, b) if is_np else a.maximum(b)), max(ba, bb)), exact_ab
      elif kind == 4: new, ex = ((np.minimum(a, b) if is_np else a.minimum(b)), max(ba, bb)), exact_ab
      elif kind == 5: new, ex = (-a, ba), ea
      elif kind == 6 and exact_ab: new, ex = ((np.where(a < b, a, b * c) if is_np else (a < b).where(a, b * c)), max(ba, bb * abs(c))), True
      elif kind == 7: new, ex = (a * c + b, ba * abs(c) + bb), exact_ab
      elif kind == 8 and exact_ab:
        new, ex = ((np.where((a < b) & (b > 0.0), a + 1.0, b) if is_np else ((a < b) & (b > 0.0)).where(a + 1.0, b)), max(ba + 1, bb)), True
      elif kind == 9 and exact_ab:
        new, ex = ((np.where((a < -1.0) | (a == b), -a, b) if is_np else ((a < -1.0) | (a == b)).where(-a, b)), max(ba, bb)), True
      elif kind == 10:
        lv = leaves[int(r.integers(len(leaves)))]
        new, ex = ((np.trunc(lv) if is_np else lv.cast(dtypes.i32).cast(dtypes.f32)), 8.0), True
      elif kind == 11: new, ex = ((np.abs(a) + 1.0) ** -1 if is_np else (abs(a) + 1.0).recip(), 1.0), False
      elif kind == 12: new, ex = (sig(np.clip(a, -4, 4)) if is_np else a.maximum(-4.0).minimum(4.0).sigmoid(), 1.0), False
      else: new, ex = ((a + ((row_c + col_c) & 3).astype(np.float32)) if is_np else (a + ((row_c + col_c) & 3).cast(dtypes.f32)), ba + 3.0), ea
      if new[1] < 2**18: vals.append((*new, 1 + max(da, db), ex))
    made = vals[len(leaves):]
    return [made[int(i)][0] for i in r.choice(len(made), size=min(outputs, len(made)), replace=False)]

  def dag_kernel(g, a, b, *, seed, ops, outputs):
    outs = random_dag(np.random.default_rng(seed), [a, b], ops, outputs, is_np=False)
    return tuple(v.pack() for v in outs)

  rng5, multi = np.random.default_rng(5), 0
  for seed in range(24):
    faces, ops, outputs = (1, 2, 3)[seed % 3], 6 + seed, 1 + seed % 4
    data = [(rng5.integers(-16, 17, size=(faces, 16, 16)) / 2).astype(np.float32) for _ in range(2)]
    args = [upload_l1(card, v, dtypes.f32) for v in data]
    try:
      kernel = build_kernel(dag_kernel, *args, cores=1, seed=seed, ops=ops, outputs=outputs)
      multi += sum(o.kind == "SFPU" and len(o.dst) > 1 for o in kernel.lower(to="select").ops)
      got = kernel(*args)
      got = got if isinstance(got, tuple) else (got,)
      want = random_dag(np.random.default_rng(seed), data, ops, outputs, is_np=True)
      try:
        for out, ref in zip(got, want, strict=True):
          np.testing.assert_allclose(read_l1(out), ref, rtol=1e-4, atol=1e-4)
      finally:
        for out in got: out.free()
    finally:
      for a in args: a.free()
  assert multi > 0


# =============================================================================
# GROUP 5: CONTROL FLOW & CROSS-TRISC PIPELINES (1 core)
# =============================================================================

@hw
def test_control_flow_and_dsl_features(card):
  # 1. Parallel copies (cyclic swap), scalar branch, nested maps, RV32 while+store_l1
  x = np.random.default_rng(27).integers(-8, 9, (8, 16, 16)).astype(np.float32)
  profile(card, "ctrl parallel copies", swap, dtypes.f32, (x,),
          lambda n: (x[4:], x[:4]) if n % 2 else (x[:4], x[4:]), 4097, Steady(192.0, 206.0))
  profile(card, "ctrl scalar where", branch, dtypes.f32, (x[:4],),
          lambda n: (-x[:4], 1 - x[:4], x[:4] - 1, x[:4])[(n - 1) % 4], 4099, Steady(96.0, 118.0))
  a, b = np.random.default_rng(201).integers(-1, 2, (2, 4, 16, 16)).astype(np.float32)
  profile(card, "ctrl nested maps", nested_maps, dtypes.f32, (np.concatenate([a, b], axis=0),),
          lambda n: (1 - a if n % 2 else a, b), 2049, Steady(5 * 32 * 3, 575.0), dynamic=True)

  @bh.kernel(cores=1)
  def while_store(g, counts, *, trips):
    out = g.l1((1, 16), dtypes.i32)
    for i, s in g.while_loop(lambda i, s: s.total < 1000000, max_trips=trips, carry=dict(total=0)):
      out.store_l1(i % 16, s.total)
      s.next(total=s.total + counts.scalar(i % 16))
    out.store_l1(0, s.total)
    return out
  cnt = upload_l1(card, np.ones((1, 16), np.int32), dtypes.i32)
  try:
    def enq_while(graph, n):
      return while_store.specialize(trips=n).enqueue(graph, cnt, timed=True)
    measure(card, "ctrl RV32 while+store", enq_while, lambda n: lambda got: np.testing.assert_equal(int(got[0, 0]), n),
            2048, Steady(16.0, 62.0), lo=512)
  finally:
    cnt.free()

  # 2. Overwritten L1 words, while_loop (with & without carry), g.when + g.otherwise, g.blocks, view, mutated L1, @jit
  @bh.kernel(cores=1)
  def when_otherwise_and_blocks(g, x, out_mut):
    sel = g.param("sel", 0, 2)
    # g.blocks with first, loop, rem, last
    acc = g.l1((16, 16), dtypes.f32)
    for blk in g.blocks(7, 2, first=1, last=1):
      # Value.view: reinterpret (2, 16, 16) -> (1, 2, 16, 16) -> (2, 16, 16)
      chunk = x[blk]
      if blk.length == 2:
        chunk = chunk.view(1, 2, 16, 16).view(2, 16, 16)
      for j in range(blk.length):
        s = chunk[j]
        if blk.first and j == 0:
          with g.when(sel == 1): acc[...] = s * 2.0
          with g.otherwise(): acc[...] = s * -1.0
        else:
          acc[...] += s
    # while_loop without carry
    cnt = g.l1((1, 16), dtypes.i32)
    cnt.store_l1(0, 0)
    for i in g.while_loop(lambda i: i < 3, max_trips=6):
      cnt.store_l1(i + 1, i * 10 + 1)
    # Mutated input buffer (trace.py:128, lower.py:1155-1156)
    out_mut[...] = acc + bh.splat(cnt.scalar(3), (16, 16)).cast(dtypes.f32)
    return acc

  x7 = np.random.default_rng(77).integers(-3, 4, (7, 16, 16)).astype(np.float32)
  bx7 = upload_l1(card, x7, dtypes.f32)
  bmut = upload_l1(card, np.zeros((16, 16), np.float32), dtypes.f32)
  try:
    @bh.jit
    def run_jit(v, m, sel): return when_otherwise_and_blocks(v, m, sel=sel)
    sel_v = bh.Variable("sel", 0, 1)
    res = None
    for sv in (0, 1):
      res = run_jit(bx7, bmut, sel_v.bind(sv))
      exp = x7[0] * (2.0 if sv else -1.0) + x7[1:].sum(axis=0)
      np.testing.assert_array_equal(read_l1(res), exp)
      np.testing.assert_array_equal(read_l1(bmut), exp + 21.0)
    if res is not None: res.free()
  finally:
    bx7.free(); bmut.free()

  # 3. Overwritten L1 scalar reloads & early-exit while_loop with carry + scalar swap
  @bh.kernel(cores=1)
  def reload_word(g, x, *, dma):
    w, out = g.l1((16, 16), dtypes.i32), g.l1((2, 1, 16), dtypes.i32)
    for i in range(2):
      if dma: x[i].l1_copy(to=w)
      else: w[...] = x[i]
      out[i] = bh.splat(w.scalar())
    return out
  vals = np.repeat(np.array([123, 123456], np.int32), 256).reshape(2, 16, 16)
  bv = upload_l1(card, vals, dtypes.i32)
  try:
    for dma in (False, True):
      o = reload_word.specialize(dma=dma)(bv)
      try: np.testing.assert_array_equal(read_l1(o), vals[:, :1])
      finally: o.free()
  finally: bv.free()

  @bh.kernel(cores=1)
  def prefix(g, counts):
    limit = g.param("limit", 0, 33)
    offsets = g.l1(counts)
    for i, s in g.while_loop(lambda i, s: (s.total < limit) & (counts.scalar(i) != 0), max_trips=8, carry=dict(total=0, a=3, b=-2)):
      offsets.store_l1(i, s.total)
      s.next(total=s.total + counts.scalar(i), a=s.b, b=s.a)
    for j, v in enumerate((s.total, s.a, s.b)): offsets.store_l1(8 + j, v)
    offsets.store_l1(11, offsets.scalar(8))
    return offsets
  for length in (0, 5, 8):
    counts = np.full((16, 16), 2, np.int32); counts[0, length] = 0
    bc = upload_l1(card, counts, dtypes.i32)
    try:
      for lim in (0, 1, 6, 32):
        o = prefix(bc, limit=lim)
        try:
          out = read_l1(o)[0]
          n = min((lim + 1) // 2, length, 8)
          np.testing.assert_array_equal(out[:n], 2 * np.arange(n))
          np.testing.assert_array_equal(out[8:12], [2 * n, *([-2, 3] if n % 2 else [3, -2]), 2 * n])
        finally: o.free()
    finally: bc.free()

  # Launch param bounds validation
  @bh.kernel(cores=1)
  def offset_k(g, v): return (v + bh.splat(g.param("n", 0, 16), v.shape).cast(dtypes.f32)).pack()
  bx1 = upload_l1(card, np.arange(256, dtype=np.float32).reshape(16, 16), dtypes.f32)
  try:
    o = offset_k(bx1, n=3)
    try: np.testing.assert_array_equal(read_l1(o), np.arange(256, dtype=np.float32).reshape(16, 16) + 3)
    finally: o.free()
    with pytest.raises(ValueError, match="outside"): offset_k(bx1, n=16)
    with pytest.raises(TypeError, match="missing launch scalar"): offset_k(bx1)
  finally: bx1.free()


@hw
def test_pipeline_overlap_rings_and_raw_kernel(card):
  rng = np.random.default_rng(42)
  a, b = rng.integers(-1, 2, (2, 4, 16, 16)).astype(np.float32)
  product, second = np.einsum("mik,nkj->mnij", a, b), np.einsum("mik,nkj->mnij", b, b)

  # 1. Dst half-rotation: overlapped MVMUL + PACR (+ SFPU epilogue) & residual_mma (depth=1)
  for m, k, lim in ((4, 16, 2065.0), (2, 16, 1040.0), (4, 1, 170.0), (4, 2, 272.0), (4, 4, 528.0), (4, 8, 1040.0)):
    inputs = (np.stack([a[:m], b[:m]], axis=0), b)
    floor = max(32.0 * m * k, pack_floor(m * 4))
    profile(card, f"pipe MVMUL {m}x4 K{k} + PACR", overlapped, dtypes.f16, inputs,
            lambda n, k=k, m=m: k * (product[:m] * ((n + 1) // 2) + second[:m] * (n // 2)), 513, Steady(floor, lim), k=k)
  profile(card, "pipe MVMUL + neg + PACR", overlapped, dtypes.f16, (np.stack([a, b], axis=0), b),
          lambda n: -16 * (product * ((n + 1) // 2) + second * (n // 2)), 513, Steady(128 * 16 + 128 * 3, 2480.0), k=16, negate=True)

  bias = rng.integers(-1, 2, (2, 4, 16, 16)).astype(np.float32)
  left = np.stack([a[:2], b[:2]], axis=0)
  prods = np.einsum("kmij,njl->kmnil", left, b)
  profile(card, "pipe MVMUL + residual", residual_mma, (dtypes.f16, dtypes.f16, dtypes.f32), (left, b, bias),
          lambda n: 4 * (prods[0] * ((n + 1) // 2) + prods[1] * (n // 2)) + n * bias, 513, Steady(4 * 64 + 64 * 4, 665.0))

  # 2. L1 rings (depth 1, 2, 3), changing_pack, feedback roundtrip, indexed_sum, two_maps, format_switch
  xr = np.random.default_rng(52).normal(size=(4, 16, 16)).astype(np.float32)
  for dtype in (dtypes.f32, dtypes.bf16):
    y = xr if dtype is dtypes.f32 else xr.astype(ml_dtypes.bfloat16).astype(np.float32)
    floor = pack_floor(4, dtype=dtype) + 1024 * dtype.itemsize / L1_BW + 32 * (3 if dtype is dtypes.f32 else 6)
    for depth, lim in zip((1, 2, 3), (245.0, 265.0, 265.0) if dtype is dtypes.f32 else (375.0, 405.0, 405.0)):
      profile(card, f"pipe {dtype.name} ring d{depth}", changing_store, dtypes.f32, (xr,), lambda n, y=y: y * (-1) ** n,
              4097, Steady(floor, lim), stages=depth, dtype=dtype)

  xc = np.random.default_rng(83).integers(-1, 2, (2, 4, 16, 16)).astype(np.float32)
  for dt, trips, lim in ((dtypes.f32, 2047, 130.0), (dtypes.f16, 2047, 132.0), (dtypes.bf16, 251, 132.0)):
    profile(card, f"pipe changing pack {dt.name}", changing_pack, dtypes.f32, (xc,),
            lambda n: xc[0] * ((n + 1) // 2) + xc[1] * (n // 2), trips,
            Steady(4096 / L1_BW + pack_floor(4, dtype=dt), lim), dtype=dt)

  xf = np.random.default_rng(31).integers(-4, 5, (8, 16, 16)).astype(np.float32)
  for faces, fl, lim in ((1, 16.0, 70.0), (4, 64.0, 120.0), (8, 128.0, 190.0)):
    profile(card, f"pipe feedback {faces}f", roundtrip, dtypes.f32, (xf[:faces],), xf[:faces], 4096, Steady(fl, lim))
  profile(card, "pipe indexed_sum", indexed_sum, dtypes.f32, (xf.reshape(2, 4, 16, 16),),
          lambda n: xf[:4] * ((n + 1) // 2) + xf[4:] * (n // 2), 2049, Steady(128.0, 215.0))

  xm = np.random.default_rng(45).normal(size=(16, 16, 16)).astype(np.float32)
  profile(card, "pipe two maps", two_maps, dtypes.f32, (xm,), lambda n: ((-1) ** n * xm[:8], np.abs(xm[8:])),
          TRIPS, Steady(16 * 8 * 3, 16 * 8 * 3.15))
  profile(card, "pipe format switch", format_switch, (dtypes.bf16, dtypes.f32), (a, b), lambda n: (a * n, b * n),
          2048, Steady(2 * pack_floor(4), 148.0))

  # 3. _block_loops (disjoint L1 scratch slicing across loop without false loop syncs, lower.py:1225-1229)
  @bh.kernel(cores=1)
  def block_scratch(g, x):
    buf = g.l1((4, 16, 16), dtypes.f32)
    for i in g.loop(4): (x[i] + 1.0).pack(to=buf[i])
    return buf
  ba = upload_l1(card, a, dtypes.f32)
  try:
    o = block_scratch(ba)
    try: np.testing.assert_array_equal(read_l1(o), a + 1.0)
    finally: o.free()
  finally: ba.free()

  # 4. @bh.raw_kernel end-to-end on silicon (emit.py:267-394)
  @bh.raw_kernel(cores=1)
  def raw_add_one(k):
    buf = k.l1(1024)
    k.brisc.read(arg=0, to=buf, nbytes=1024)
    k.brisc.signal()
    k.trisc0.wait()
    k.trisc0.cfg(
      cfg.UNPACK[0].in_fmt(cfg.DF.FLOAT32), cfg.UNPACK[0].out_fmt(cfg.DF.FLOAT32),
      cfg.UNPACK[0].context_in_fmt[0](cfg.DF.FLOAT32), cfg.UNPACK[0].context_out_fmt[0](cfg.DF.FLOAT32),
      cfg.UNPACK[0].x_dim(256), cfg.UNPACK[0].y_dim(1), cfg.UNPACK[0].z_dim(1), cfg.UNPACK[0].w_dim(0),
      cfg.UNPACK[0].row_stride(64), cfg.UNPACK[0].face_stride(1024), cfg.UNPACK[0].w_stride(16384),
      cfg.UNPACK[0].unpack_to_dst[0](1), cfg.UNPACK[0].tile_x_dim[0](256), cfg.UNPACK[0].dst_addr[0](64),
      cfg.UNPACK[0].base_addr[0](buf // 16 - 1), cfg.THREAD.srca_override_addr(0),
    )
    k.trisc0.SETADCZW(counters=tt.Adc.UNPACK0, mask=15)
    k.trisc0.SETADCXY(counters=tt.Adc.UNPACK0, mask=11)
    k.trisc0.SETADCXX(counters=tt.Adc.UNPACK0, x_end=255)
    k.trisc0.UNPACR(unpacker=0, per_ctx=1, last=1)
    k.trisc0.SEMPOST(sems=1)
    k.trisc1.SEMWAIT(stall=tt.Stall.THREAD, sems=1, cond=tt.SemWait.STALL_ON_ZERO)
    k.trisc1.SEMGET(sems=1)
    k.trisc1.cfg(cfg.MATH.fp32_dst_acc(1))
    for r in range(0, 16, 2):
      k.trisc1.SFPLOAD(lreg=0, format=tt.SfpuFormat.FP32, addr=r)
      k.trisc1.SFPMAD(src_a=tt.LReg.ONE, src_b=0, src_c=tt.LReg.ONE, dest=0)
      k.trisc1.SFPSTORE(lreg=0, format=tt.SfpuFormat.FP32, addr=r)
    k.trisc1.SEMPOST(sems=2)
    k.trisc2.SEMWAIT(stall=tt.Stall.THREAD, sems=2, cond=tt.SemWait.STALL_ON_ZERO)
    k.trisc2.SEMGET(sems=2)
    pc = cfg.PACK.ctx[0]
    k.trisc2.cfg(
      pc.in_fmt(cfg.DF.FLOAT32), pc.out_fmt(cfg.DF.FLOAT32), cfg.PACK.read_32b(1),
      cfg.PACK.y_stride(64), cfg.PACK.z_stride(1024), cfg.PACK.w_stride(4096),
      cfg.PACK_ADDR_MOD[0].ysrc_incr(4), cfg.PACK_ADDR_MOD[0].ydst_incr(4),
      pc.l1_dest_addr(buf // 16 - 1),
    )
    k.trisc2.SETADCXX(counters=tt.Adc.PACK, x_end=15)
    k.trisc2.SETADCXY(counters=tt.Adc.PACK, mask=11)
    k.trisc2.SETADCZW(counters=tt.Adc.PACK, mask=5)
    for i in range(4):
      k.trisc2.PACR(rows=15, addr_mod=1 if i == 3 else 0, last=int(i == 3))
    k.trisc2.signal()
    k.ncrisc.wait()
    k.ncrisc.write(src=buf, arg=1, nbytes=1024)

  raw_in = np.arange(256, dtype=np.float32).reshape(16, 16)
  bd_in = bh.Buffer.from_numpy(raw_in, dtypes.f32, device=card, layout=bh.TILED)
  bd_out = bh.Buffer.empty((16, 16), dtypes.f32, device=card, layout=bh.TILED)
  try:
    raw_add_one(bd_in, bd_out)
    np.testing.assert_array_equal(bd_out.numpy(), raw_in + 1.0)
  finally:
    bd_in.free(); bd_out.free()


# =============================================================================
# OFFLINE CODEGEN CHECKS (always run without hardware!)
# =============================================================================

def tx(code): return [tt.decode(tt.outline(w)) for ins in code for w in ins.words if w & 3 != 3]


def inner_loop(code):
  end = next(i for i, ins in enumerate(code) if ins.op == "blt")
  start = next(i for i, ins in enumerate(code[:end]) if ins.op == "label" and ins.label == code[end].label)
  return code[start + 1:end]


def mop_config(code):
  regs, words = {}, []
  for ins in code:
    if ins.op == "li": regs[ins.rd] = ins.imm
    elif ins.rd is not None: regs.pop(ins.rd, None)
    if ins.op == "sw" and regs.get(ins.rs1) == cfg.MOP_CFG: words.append((ins.imm, regs[ins.rs2]))
  assert [off for off, _ in words] == list(range(0, 36, 4)), words
  return [v for _, v in words]


def lower(builder, *args, to="emit", **options):
  return bh.kernel(builder, cores=1, **options).lower(*args, to=to)


class TestRooflineCodegen:
  def test_face_coordinates(self):
    @bh.kernel(cores=1)
    def coords(g, x): return (x + bh.lane_row() + bh.lane_col()).pack()
    for rows in (1, 2, 4, 8, 16):
      words = tx(coords.lower(bh.Buffer((2, rows, 16), dtypes.i32, l1=True)).assembly[MATH])
      assert not any(w.op in (O.REPLAY, O.MOP) for w in words)
      assert [w.imm for w in words if w.op == O.SFPLOADI] == [15]
      offsets = [16 * f + j for f in (0, 1) for j in range(0, max(4, rows), 2)]
      assert [w.addr for w in words if w.op == O.SFPSTORE] == offsets
      adds = [w for w in words if w.op == O.SFPIADD and w.src == 15]
      assert len(adds) == len(offsets)
      for addr, add in zip(offsets, adds):
        assert add.mode == 5
        for i in range(32):
          row, col = (addr & 12) + i // 8, (i % 8) * 2 + ((addr >> 1) & 1)
          if row < rows:
            v = 2 * i + add.imm
            assert (v >> 4, v & 15) == (row, col)
      reg = adds[0].dest
      assert [w for w in words if w.op == O.SFPSHFT] == [tt.SFPSHFT(imm=0xFFC, src=reg, dest=1, mode=7)] * len(adds)
      assert [w for w in words if w.op == O.SFPAND] == [tt.SFPAND(imm=12, src=reg, dest=1, mode=1)] * len(adds)

  def test_column_replay(self):
    @bh.kernel(cores=1)
    def cols(g, x): return (x + bh.lane_col()).pack()
    code = cols.lower(bh.Buffer((2, 16, 16), dtypes.i32, l1=True)).assembly[MATH]
    words = tx(code)
    assert tt.MOP(template=1) in words
    assert tt.SETC16(word=cfg.ADDR_MOD[7].dst_incr.word, value=4) in words
    assert [w.imm for w in words if w.op == O.SFPIADD and w.src == 15] == [0, 1]
    assert [w.addr for w in words if w.op == O.SFPLOAD] == [0, 2]
    assert mop_config(code)[:2] == [8, 1]

  def test_splat_loads_and_loop(self):
    @bh.kernel(cores=1)
    def constant(g): return bh.splat(-0x1234567).pack(to=g.l1((1, 16), dtypes.i32))
    @bh.kernel(cores=1)
    def small(g): return bh.splat(g.param("v", 0, 65536)).pack(to=g.l1((1, 16), dtypes.i32))
    @bh.kernel(cores=1)
    def wide(g): return bh.splat(g.param("v"), shape=(2, 8, 16)).pack(to=g.l1((2, 8, 16), dtypes.i32))
    def pushed(code, v):
      regs, words = {}, []
      for i in code:
        match i.op:
          case "li": regs[i.rd] = i.imm
          case "lw": regs[i.rd] = v
          case "srai": regs[i.rd] = regs[i.rs1] >> i.imm
          case "and": regs[i.rd] = regs[i.rs1] & regs[i.rs2]
          case "or": regs[i.rd] = regs[i.rs1] | regs[i.rs2]
          case "push_word": words.append(regs[i.rs1])
      return words
    static = constant.lower().assembly[MATH]
    assert pushed(static, 0) == []
    assert [int(w) for w in tx(static) if w.op == O.SFPLOADI] == [0x7108FEDC, 0x710ABA99]
    assert [w.addr for w in tx(static) if w.op == O.SFPSTORE] == [0, 2]
    narrow = small.lower().assembly[MATH]
    for v in (0, 32768, 65535): assert pushed(narrow, v) == [0x71020000 | v]
    full = wide.lower().assembly[MATH]
    for v in (-2**31, -0x1234567, -1, 0, 65536, 2**31 - 1):
      assert pushed(full, v) == [0x71080000 | ((v >> 16) & 65535), 0x710A0000 | (v & 65535)]
    @bh.kernel(cores=1)
    def acc_splat(g):
      v = g.param("v", 0, 17)
      for i, c in g.loop(10, carry=dict(a=bh.splat(0))): c.next(a=c.a + bh.splat(i + v))
      return c.a.pack()
    code = inner_loop(acc_splat.lower().assembly[MATH])
    assert sum(i.op == "push_word" for i in code) == 1
    assert not any(w.op in (O.REPLAY, O.MOP) for w in tx(code))

  @pytest.mark.parametrize("dtype", [dtypes.f32, dtypes.i32, dtypes.u32, dtypes.bf16, dtypes.f16, dtypes.fp8e4m3, dtypes.bfp4, dtypes.bfp8],
                           ids=lambda d: d.name)
  def test_unpack_and_add(self, dtype):
    p = lower(reload, bh.Buffer((4, 16, 16), dtype, l1=True), trips=8192)
    direct = dtype in (dtypes.f32, dtypes.i32, dtypes.u32)
    body = tx(inner_loop(p.assembly[UNPACK]))
    assert not any(w.writes_cfg for w in body)
    assert [w.set_dvalid for w in body if w.op == O.UNPACR] == [int(not direct)]
    if direct:
      assert not tx(p.assembly[MATH])
    else:
      code = p.assembly[MATH]
      math = tx(inner_loop(code))
      if dtype in (dtypes.f16, dtypes.fp8e4m3):
        assert [w.addr_mod for w in math if w.op == O.MOVA2D] == [1] * 7 + [2]
        assert tt.SETRWC(release=1) in math and tt.MOP(template=1) in math
      else:
        assert math == [tt.MOP(template=1)]
        outer, inner, _, release, _, move, _, last, other = mop_config(code)
        assert (outer, inner) == (1, 8) and release == tt.SETRWC(release=1)
        assert move == tt.MOVA2D(rows=2, addr_mod=1) and last == tt.MOVA2D(rows=2, addr_mod=2) and other == last

  def test_elwadd_codegen(self):
    p = lower(reload, bh.Buffer((8, 16, 16), dtypes.bf16, l1=True), trips=8192, load=lambda a: a[:4].elwadd(a[4:]))
    assert tx(inner_loop(p.assembly[MATH])) == [tt.MOP(template=1)]
    assert mop_config(p.assembly[MATH])[2] == tt.replay_exec(7)
    assert mop_config(p.assembly[MATH])[5] == tt.ELWADD(addr_mod=2, release=3)

  def test_matrix_phases(self):
    for m, n, height, phases in itertools.product(range(1, 5), range(1, 5), (1, 2, 8, 16), range(1, 5)):
      p = lower(matmul, bh.Buffer((m, height, 16), dtypes.bf16, l1=True), bh.Buffer((n, 16, 16), dtypes.bf16, l1=True), trips=17, fidelity=phases)
      code = p.assembly[MATH]
      words = tx(code)
      assert sum(w.op == O.MOP for w in words) == 1
      assert not any(i.op == "blt" for i in code)
      outer, inner, _, _, _, loop, second, last, other = mop_config(code)
      assert (outer, inner) == (17, phases)
      row = ([4, 5] if height == 16 else [5]) * n; row[-1] = 3
      mods = (row * m)[:-1]
      assert [w for w in words if w.op == O.MVMUL] == [tt.MVMUL(addr_mod=i) for i in mods]
      assert [w.length for w in words if w.op == O.REPLAY and w.record] == ([len(mods)] if mods else [])
      if mods: assert loop == tt.replay_exec(len(mods))
      if phases > 1: assert (second if mods else loop) == tt.MVMUL(addr_mod=6)
      assert last == tt.MVMUL(addr_mod=2, release=3) and other == last

  def test_reuse_after_sfpu(self):
    @bh.kernel(cores=1)
    def reuse(g, a, b):
      for _, c in g.loop(11, carry=dict(v=bh.zeros((1, 1, 16, 16)))): c.next(v=c.v + a @ b)
      for _, d in g.loop(11, carry=dict(v=-c.v)): d.next(v=d.v + a @ b)
      return d.v.pack()
    tile = bh.Buffer((1, 16, 16), dtypes.bf16, l1=True)
    words = tx(reuse.lower(tile, tile).assembly[MATH])
    assert sum(w.op == O.REPLAY and w.record for w in words) == 1
    first, second = [i for i, w in enumerate(words) if w.op == O.MOP]
    store_i = max(i for i, w in enumerate(words) if w.op == O.SFPSTORE)
    assert first < store_i
    assert tt.STALLWAIT(stall=tt.Stall.THREAD, wait=tt.Wait.SFPU) in words[store_i + 1:second]

  def test_long_k_and_stepping(self):
    tile = bh.Buffer((4, 16, 16), dtypes.bf16, l1=True)
    code = bh.kernel(matmul, cores=1).lower(tile, tile, trips=4095).assembly[MATH]
    assert mop_config(code)[:2] == [1, 3] and tx(inner_loop(code)) == [tt.MOP(template=1)]
    for dtype, left, right, cyclic, strided, steps in [
      (dtypes.bf16, (64, 4), (64, 4), False, False, [1, 1]),
      (dtypes.bf16, (64, 4), (64, 4), True, False, [0, 0]),
      (dtypes.bf16, (4, 64), (64, 4), True, True, [17, 17, 17, 0, 0]),
      (dtypes.bf16, (2, 4), (8, 4), True, False, []),
      (dtypes.bfp8, (128, 4), (128, 4), False, False, [0, 0]),
    ]:
      p = lower(stepping, bh.Buffer((*left, 16, 16), dtype, l1=True), bh.Buffer((*right, 16, 16), dtype, l1=True),
                trips=8191, fidelity=1, cyclic=cyclic, strided=strided)
      code = inner_loop(p.assembly[UNPACK])
      words = tx(code)
      assert not any(w.op == O.WRCFG for w in words)
      assert [w.steps for w in words if w.op == O.UNPACR] == steps
      assert sum(w.op == O.CFGSHIFTMASK for w in words) == (2 if dtype is dtypes.bfp8 else 0)
      assert sum(i.op == "push_word" for i in code) == (2 if cyclic else 0)
      math = inner_loop(p.assembly[MATH])
      assert not any(i.op == "sw" for i in math) and tx(math) == [tt.MOP(template=1)]

  def test_fast_macros_and_live_input(self):
    for name, (length, loads) in FAST_MACROS.items():
      code = lower(vector, bh.Buffer((FACES, 16, 16), dtypes.f32, l1=True), trips=TRIPS, op=fast(name)).assembly[MATH]
      words = tx(code)
      config = mop_config(code)
      assert config[:2] == [TRIPS, FACES if loads == 16 else FACES * 8]
      assert sum(w.op == O.MOP for w in words) == 1 and tt.SFPCONFIG(target=8, mode=1) in words
      assert [w.length for w in words if w.op == O.REPLAY and w.record] == ([] if length == 1 else [length])
      if length == 1:
        assert tt.decode(config[5]).op == O.SFPLOADMACRO and tt.decode(config[7]).addr_mod == 2
      else:
        assert config[5] == tt.replay_exec(length) and sum(w.op == O.SFPLOADMACRO for w in words) == loads

    def saved(g, a, *, op):
      v = g._dst(a)
      return op(v).pack(), v.pack()
    for name in FAST_MACROS:
      p = lower(saved, bh.Buffer((8, 16, 16), dtypes.f32, l1=True), op=fast(name))
      op, = (o for o in p.ops if o.kind == "SFPU")
      assert p.placement[op.src[0].id].at != p.placement[op.dst[0].id].at
      assert not any(w.op == O.SFPLOADMACRO for w in tx(p.assembly[MATH]))
      assert tt.decode(mop_config(p.assembly[MATH])[5]).op == O.SFPSTORE

  def test_fused_replay_and_peeled_setup(self):
    tile = bh.Buffer((FACES, 16, 16), dtypes.f32, l1=True)
    for name, fn, _, budget, _, _ in FUSED_FAST:
      p = lower(vector, tile, trips=TRIPS, op=fn)
      words = tx(p.assembly[MATH])
      (record,) = [w for w in words if w.op == O.REPLAY and w.record]
      assert record.length <= budget and sum(w.op == O.MOP for w in words) == 1
      assert not any(w.op == O.SFPLOADMACRO for w in words)
      groups = mop_config(p.assembly[MATH])[1]
      for op in (O.SFPLOAD, O.SFPSTORE): assert groups * sum(w.op == op for w in words) == FACES * 8
    for name, fn, _, _, _ in MACRO_FAST:
      p = lower(vector, tile, trips=TRIPS, op=fn, to="select")
      macro, consumer = [o for o in p.ops if o.kind == "SFPU"]
      assert macro.arg.macro and not consumer.arg.macro and consumer.arg.repeat[0] == 4
    p = lower(vector, tile, trips=TRIPS, op=lambda v: v * -1.0 + 3.0)
    words = tx(p.assembly[MATH])
    start = words.index(tt.REPLAY(length=6, record=1)) + 1
    assert [w.op for w in words[start:start + 6]] == [O.SFPLOAD] * 2 + [O.SFPMAD] * 2 + [O.SFPSTORE] * 2

    p = lower(reload, tile, trips=1024, op=lambda a: a.exp(fast=True))
    for role in (UNPACK, MATH):
      body = inner_loop(p.assembly[role])
      assert not any(i.op in ("sw", "push_word") for i in body)
      assert not any(w.writes_cfg or w.op in (O.SFPCONFIG, O.SFPLOADI, O.REPLAY) for w in tx(body))
    assert tt.MOP(template=1) in tx(inner_loop(p.assembly[MATH]))
    assert sum(w.op == O.UNPACR for w in tx(inner_loop(p.assembly[UNPACK]))) == 4

  def test_weird_sfpu_codegen(self):
    # 1. i32 sign-magnitude SFPCAST(mode=3) vs _nonneg_int fast path
    @bh.kernel(cores=1)
    def i32_cmp(g, a, b): return a.minimum(b).pack(dtypes.i32), a.minimum(5).pack(dtypes.i32)
    t = bh.Buffer((16, 16), dtypes.i32, l1=True)
    words = tx(i32_cmp.lower(t, t).assembly[MATH])
    assert any(w.op == O.SFPCAST and w.mode == 3 for w in words)

    # 2. Compound bool (& emits chained SFPGT inside one SFPENCC; | emits multiple SFPENCC blocks)
    @bh.kernel(cores=1)
    def cmp_bool(g, a, b): return (((a < 0.0) & (b > 0.0)) | (a == b)).where(1.0, 0.0).pack()
    tf = bh.Buffer((16, 16), dtypes.f32, l1=True)
    words = tx(cmp_bool.lower(tf, tf).assembly[MATH])
    assert sum(w.op == O.SFPENCC and w.imm == 1 for w in words) >= 2
    assert any(w.op == O.SFPXOR for w in words)

    # 3. Post-toposort load-macro cancellation (lower.py:625)
    @bh.kernel(cores=1)
    def macro_cancel(g, x):
      a = x.exp(fast=True)._pin()
      b = (x * 2.0)._pin()
      return (a + b).pack()
    p = macro_cancel.lower(tf, to="select")
    assert not any(o.kind == "SFPU" and o.arg.macro for o in p.ops)

    # 4. Auto-split on >8 Dst operands (authored.py:1385) and _spill_join (authored.py:1466)
    @bh.kernel(cores=1)
    def many_ops(g, x):
      ps = [(x[i] + float(i))._pin() for i in range(10)]
      return sum(ps).pack()
    p_sp = many_ops.lower(bh.Buffer((10, 16, 16), dtypes.f32, l1=True), to="trace")
    assert any("auto-split SFPU" in n and "Dst operands" in n for n in p_sp.lowering_notes)

    @bh.kernel(cores=1)
    def branch_spill(g, x):
      p = g.param("p", 0, 2)
      keep = (x[:9] + 1.0)._pin()
      return p.where(keep, (x[:9] * 2.0)._pin()).pack(), keep.pack()
    p_bs = branch_spill.lower(bh.Buffer((9, 16, 16), dtypes.f32, l1=True), to="trace")
    assert any("across branch join" in n for n in p_bs.lowering_notes)

    # 5. Distinct 4-arg sfpu.transpose4 emits SFPSWAP + SFPTRANSP in sfpu.compile_sfpu
    from tinybh.compiler import sfpu as sfpu_mod
    xs = [sfpu_mod.LParam(i, dtypes.f32) + float(i + 1) for i in range(4)]
    t0, t1, t2, t3 = sfpu_mod.transpose4(xs[0], xs[1], xs[2], xs[3])
    r0, r1, r2, r3 = sfpu_mod.transpose4(t3, t2, t1, t0)
    prog = sfpu_mod.compile_sfpu(
      (r0 + r1 * 2.0 + r2 * 3.0 + r3 * 4.0,), (0, 2, 4, 6), (tt.SfpuFormat.FP32,) * 4, (((8,), tt.SfpuFormat.FP32),),
    )
    assert any(w.op == O.SFPTRANSP for w in prog.body)
    assert any(w.op == O.SFPSWAP for w in prog.body)

  def test_authored_transpose4_tuple_unpack(self):
    @bh.kernel(cores=1)
    def tr4(g, v):
      r0, r1, r2, r3 = bh.sfpu.transpose4(v[3] + 1.0, v[1] + 2.0, v[0] + 3.0, v[2] + 4.0)
      return (r0 + r1 + r2 + r3).pack()
    words = tx(tr4.lower(bh.Buffer((4, 16, 16), dtypes.f32, l1=True)).assembly[MATH])
    assert any(w.op == O.SFPTRANSP for w in words)

  def test_new_fpu_primitives_codegen(self):
    from tinybh.sim.graph import encode as sim_encode
    t4_bf = bh.Buffer((4, 16, 16), dtypes.bf16, l1=True)
    t1_bf = bh.Buffer((1, 16, 16), dtypes.bf16, l1=True)
    t4_f32 = bh.Buffer((4, 16, 16), dtypes.f32, l1=True)
    t4_f16 = bh.Buffer((4, 16, 16), dtypes.f16, l1=True)
    t4_bfp4 = bh.Buffer((4, 16, 16), dtypes.bfp4, l1=True)

    # 1. MOVB2D: via_srcb=True and auto-bcast on bf16, NEVER on f32
    p_mb = lower(reload, t4_bf, trips=100, via_srcb=True)
    assert any(w.op == O.MOVB2D for w in tx(p_mb.assembly[MATH]))
    assert any(w.op == O.UNPACR and w.unpacker == 1 for w in tx(p_mb.assembly[UNPACK]))
    p_bc_bf = lower(reload, t4_bf, trips=100, load=lambda v: v.bcast(row=0, col=0))
    assert any(w.op == O.MOVB2D and w.mode == 3 for w in tx(p_bc_bf.assembly[MATH]))
    p_bc_f32 = lower(reload, t4_f32, trips=100, load=lambda v: v.bcast(row=0, col=0))
    assert not any(w.op == O.MOVB2D for w in tx(p_bc_f32.assembly[MATH]))

    # 2. ELWADD/ELWSUB/ELWMUL broadcast encodings
    for op_name, bc_str, bc_enum, inst_op in [
      ("elwadd", "row", tt.Broadcast.ROW, O.ELWADD),
      ("elwsub", "col", tt.Broadcast.COLUMN, O.ELWSUB),
      ("elwmul", "scalar", tt.Broadcast.SCALAR, O.ELWMUL),
    ]:
      @bh.kernel(cores=1)
      def k_bc(g, a, b, _op=op_name, _bc=bc_str):
        return getattr(a, _op)(b, bcast=_bc).pack()
      p = k_bc.lower(t4_bf, t1_bf if bc_str != "col" else t4_bf)
      assert any(w.op == inst_op and w.broadcast == bc_enum for w in tx(p.assembly[MATH]))

    # 3. GMPOOL + UNPACR_NOP on bf16/bfp4, NEVER on f16/f32
    @bh.kernel(cores=1)
    def k_max(g, x): return x.max(over=bh.rows).pack()
    p_gp = k_max.lower(t4_bf)
    assert any(w.op == O.GMPOOL and w.mode == 1 for w in tx(p_gp.assembly[MATH]))
    assert any(w.op == O.UNPACR_NOP and w.fill_neg_inf == 2 for w in tx(p_gp.assembly[UNPACK]))
    assert not any(w.op == O.GMPOOL for w in tx(k_max.lower(t4_f16).assembly[MATH]))
    assert not any(w.op == O.GMPOOL for w in tx(k_max.lower(t4_f32).assembly[MATH]))

    # 4. MVMUL-ones sum_rows: 2 phases on bf16, 1 phase on bfp4, NEVER on f32
    @bh.kernel(cores=1)
    def k_sum(g, x): return x.sum(over=bh.rows).pack()
    p_sb = k_sum.lower(t4_bf)
    assert sum(w.op == O.MVMUL for w in tx(p_sb.assembly[MATH])) == 8
    assert any(w.op == O.UNPACR_NOP and w.fill_neg_inf == 2 for w in tx(p_sb.assembly[UNPACK]))
    p_s4 = k_sum.lower(t4_bfp4)
    assert sum(w.op == O.MVMUL for w in tx(p_s4.assembly[MATH])) == 4
    assert not any(w.op == O.MVMUL for w in tx(k_sum.lower(t4_f32).assembly[MATH]))

    # 5. MOVD2A / MOVD2B + STALLWAIT + UNPACR_NOP(empty) + sim.graph.encode compatibility
    @bh.kernel(cores=1)
    def k_d2s(g, q, k, v):
      p = (q @ k).exp2()
      return (p.to_src() @ (v + 1.0).to_src()).pack()
    p_d2s = k_d2s.lower(t1_bf, t1_bf, t1_bf)
    m_words = tx(p_d2s.assembly[MATH])
    assert any(w.op == O.MOVD2B for w in m_words) and any(w.op == O.MOVD2A for w in m_words)
    assert tt.STALLWAIT(stall=tt.Stall.MATH, wait=tt.Wait.SRCB_VLD) in m_words
    assert tt.STALLWAIT(stall=tt.Stall.MATH, wait=tt.Wait.SRCA_VLD) in m_words
    assert sum(w.op == O.UNPACR_NOP and w.fill_neg_inf == 0 for w in tx(p_d2s.assembly[UNPACK])) == 2
    for prog in (p_mb, p_bc_bf, p_gp, p_sb, p_d2s):
      nodes, _, _, _, _, gvec = sim_encode(prog)
      assert np.all(np.isfinite(nodes)) and np.all(np.isfinite(gvec))

  def test_dst_allocation_and_partial_rotation(self):
    tile = bh.Buffer((4, 16, 16), dtypes.f16, l1=True)
    p = lower(overlapped, bh.Buffer((2, 4, 16, 16), dtypes.f16, l1=True), tile, trips=513, k=16)
    mma = next(o for o in p.ops if o.kind == "FPU")
    slot = p.placement[mma.dst[0].id]
    assert (slot.at, slot.size, slot.depth) == (0, 256, 2) and slot is p.placement[mma.src[0].id]
    assert [o.arg.credits for o in p.ops if o.kind == "SYNC" and o.arg.src == PACK] == [1]
    for role in (MATH, PACK):
      body = tx(inner_loop(p.assembly[role]))
      assert tt.MOP(template=1) in body and not any(w.op in (O.REPLAY, O.WRCFG) for w in body)

    p = lower(overlapped, bh.Buffer((2, 4, 16, 16), dtypes.f16, l1=True), tile, trips=513, k=16, negate=True)
    epilogue = next(o for o in p.ops if o.kind == "SFPU" and o.arg.uses_sfpu)
    assert p.placement[epilogue.dst[0].id].depth == 2
    body = inner_loop(p.assembly[MATH])
    assert not any(i.op == "sw" for i in body) and sum(w.op == O.SFPSTORE for w in tx(body)) == 128

    for share_a in (True, False):
      p = lower(two_products, bh.Buffer((4, 16, 16), dtypes.bf16, l1=True), bh.Buffer((4, 16, 16), dtypes.bf16, l1=True), trips=17, share_a=share_a)
      products = [o for o in p.ops if o.kind == "FPU"]
      assert [o.arg.release for o in products] == [2 if share_a else 1, 3]
      assert {p.placement[o.dst[0].id].at for o in products} == {0, 128}
      assert not any(o.kind == "SFPU" and o.arg.kind == "copy" for o in p.ops)

    @bh.kernel(cores=1)
    def live(g, a, b):
      keep = g._dst(a)
      for _ in g.loop(17): (a[:2] @ b).pack()
      return keep.pack()
    p = live.lower(tile, tile)
    assert p.placement[next(o for o in p.ops if o.kind == "FPU").dst[0].id].depth == 1

  def test_resident_transfers_replay_feedback_and_l1_acc(self):
    for n in (1, 2, 3, 4, 8, 16):
      tile = bh.Buffer((n, 16, 16), dtypes.f32, l1=True)
      p = lower(reload, tile, trips=8192)
      assert [w.op for w in tx(inner_loop(p.assembly[UNPACK]))] == ([O.UNPACR] if n <= 4 else [O.SETADCZW] + [O.UNPACR] * (n // 4))
      p = lower(store, tile, trips=8192)
      body = tx(inner_loop(p.assembly[PACK]))
      assert body == ([tt.MOP(template=1)] if n == 16 else [tt.PACR(rows=15)] * (4 * n - 1) + [tt.PACR(rows=15, addr_mod=1, last=1)])

    p = lower(store, bh.Buffer((8, 16, 16), dtypes.f32, l1=True), trips=8192, start=1, layout=bh.ROW_MAJOR)
    assert [w.value for w in tx(inner_loop(p.assembly[PACK])) if w.op == O.SETADC] == [1, 4] * 16
    p = lower(store, bh.Buffer((8, 16, 16), dtypes.f32, l1=True), trips=8192, start=2)
    assert tx(inner_loop(p.assembly[PACK]))[0] == tt.SETADCZW(counters=tt.Adc.PACK, mask=5, ch0_z=2)
    p = lower(store, bh.Buffer((8, 16, 16), dtypes.f32, l1=True), trips=8192, dtype=dtypes.bf16)
    assert not any(o.kind == "SFPU" and o.scope for o in p.ops)

    tile16 = bh.Buffer((16, 16, 16), dtypes.f32, l1=True)
    for name, tail in (("tanh", 4), ("gelu", 8)):
      code = lower(vector, tile16, trips=TRIPS, op=operator.methodcaller(name)).assembly[MATH]
      assert [w.length for w in tx(code) if w.op == O.REPLAY and w.record] == [32]
      words = tx(inner_loop(code))
      assert words[0] == tt.replay_exec(32) and len(words) == 1 + tail and words[-1].addr_mod == 7

    p = lower(branch, bh.Buffer((4, 16, 16), dtypes.f32, l1=True), trips=4099)
    assert not any(o.kind == "SFPU" and o.arg.kind == "copy" for o in p.ops)
    assert not any(i.op == "sw" for i in inner_loop(p.assembly[MATH]))
    assert not any(w.op == O.REPLAY for w in tx(inner_loop(p.assembly[MATH])))
    assert sum(o.kind == "SFPU" and o.arg.kind == "copy" for o in lower(swap, bh.Buffer((8, 16, 16), l1=True), trips=4097).ops) == 3

    for faces in (1, 4, 8):
      p = lower(roundtrip, bh.Buffer((faces, 16, 16), dtypes.f32, l1=True), trips=4096)
      assert not tx(p.assembly[MATH])
      assert [(s.src, s.dst, s.credits) for s in (o.arg for o in p.ops if o.kind == "SYNC" and o.scope)] == [(PACK, UNPACK, 0), (UNPACK, PACK, 0)]

    p = lower(accumulate, bh.Buffer((FACES, 16, 16), dtypes.f32, l1=True), trips=4096, dtype=dtypes.f32)
    code = p.assembly[PACK]
    assert not any(w.writes_cfg for w in tx(inner_loop(code))) and tt.MOP(template=1) in tx(inner_loop(code))
    assert mop_config(code)[:2] == [1, 64]

  def test_local_composition_shuffles_and_rv32(self):
    for fn, rows in ((rms_norm, 1), (softmax, 1), (four_live, 16)):
      p = lower(reload, bh.Buffer((4, rows, 16), dtypes.f32, l1=True), trips=2048, op=fn)
      assert not any(o.kind == "PACK" and o.scope for o in p.ops) and sum(o.kind == "PACK" for o in p.ops) == 1
      if fn is four_live: assert [len(o.src) for o in p.ops if o.kind == "SFPU" and o.scope] == [4]
    p = lower(reload, bh.Buffer((4, 16, 16), l1=True), trips=2048, op=typed_stack)
    assert (dtypes.i32, dtypes.bool) in [tuple(v.dtype for v in o.dst) for o in p.ops if o.kind == "SFPU" and o.scope]

    tile = bh.Buffer((4, 16, 16), dtypes.f32, l1=True)
    for fn, need_op, single_mop in [
      (lambda v: v.swap_adjacent(), O.SFPSWAP, True), (lambda v: v.shift_cols(3), O.SFPSHFT2, True),
      (lambda v: v.shift_cols(-5), O.SFPSHFT2, False), (lambda v: v.shift_rows(2), O.SFPTRANSP, True),
      (lambda v: v.shift_rows(-3), O.SFPTRANSP, True), (lambda v: v.sort_step(4, 16), O.SFPSWAP, False),
      (lambda v: v.sort(), O.SFPSWAP, False),
    ]:
      p = lower(vector, tile, trips=64, op=fn)
      assert not [n for n in p.lowering_notes if "auto-spilled" in n]
      words = tx(p.assembly[MATH])
      assert need_op in [w.op for w in words]
      if single_mop: assert sum(w.op == O.MOP for w in words) == 1 and mop_config(p.assembly[MATH])[0] == 64
      else: assert any(w.op == O.REPLAY and w.record for w in words)

    bc_code = lower(reload, tile, trips=64, op=lambda a: a.bcast(col=0)).assembly[MATH]
    assert tt.MOP(template=1) in tx(inner_loop(bc_code)) and not any(w.op == O.SFPIADD for w in tx(inner_loop(bc_code)))

    @bh.kernel(cores=1)
    def scan(g, counts):
      limit = g.param("limit", 0, 33)
      out = g.l1((16, 16), dtypes.i32)
      for i, s in g.while_loop(lambda i, s: (s.total < limit) & (counts.scalar(i) != 0), max_trips=16, carry=dict(total=0)):
        out.store_l1(i, s.total); s.next(total=s.total + counts.scalar(i))
      out.store_l1(16, s.total)
      return out
    p = scan.lower(bh.Buffer((16, 16), dtypes.i32, l1=True))
    assert not tx(p.assembly[MATH])
    brisc_ops = [i.op for i in p.assembly[0]]
    assert any(op in ("beq", "bne", "blt", "bge") for op in brisc_ops) and "sw" in brisc_ops and "lw" in brisc_ops
