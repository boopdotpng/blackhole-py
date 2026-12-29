"""FPU roofline (elwadd/sub/mul, bcast, GMPOOL/sum_rows, MOVD2A/B, MVMUL saturation/dtypes/stepping) & offline codegen."""
from __future__ import annotations

import itertools
from math import ceil

import ml_dtypes
import numpy as np
import pytest

import tinybh as bh
from tinybh import dtypes
from tinybh.autogen import tensix as tt
from tinybh.compiler.ir import MATH, UNPACK
from tinygrad.dtype import DType
from .harness import L1_BW, O, Steady, dtype_face_bytes, encode_dtype, hw, inner_loop, lower, mop_config, profile, reload, run_l1, tx


def matrix_bound(m, n, height, phases, a_dt=dtypes.bf16, b_dt=dtypes.bf16, *, limit=None):
  math = max(6, m * n * ((height + 7) // 8)) * phases
  payload = max(n * dtype_face_bytes(b_dt, 16), m * dtype_face_bytes(a_dt, height))
  floor = max(math, payload / L1_BW)
  if limit is None:
    unpack_cycles = max(payload / 118.15, 2 * m + 3 if height < 16 else 0)
    if height in (2, 8) and m > 1 and unpack_cycles > math: unpack_cycles += 1
    limit = max(math, ceil(unpack_cycles))
  return Steady(floor, limit)


def elw_floor(faces, phases, a_dt, b_dt=None):
  b_dt = a_dt if b_dt is None else b_dt
  return max(2 * faces * phases, max(faces * dtype_face_bytes(a_dt), faces * dtype_face_bytes(b_dt)) / L1_BW)


def matmul(g, a, b, *, trips=None, fidelity=None, T=False):
  if trips is None: trips = g.param("trips", 0, 8193)
  for _, c in g.loop(trips, carry=dict(acc=bh.zeros((a.shape[0], b.shape[0], a.rows, 16)))):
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
    c.next(**(dict(u=c.u + x[:2] @ y, v=c.v + x[2:] @ y) if share_a else dict(u=c.u + x @ y[:2], v=c.v + x @ y[2:])))
  return c.u.pack(), c.v.pack()


@hw
@pytest.mark.parametrize("op,a_dt,b_dt,faces,phases,trans,layout,limit", [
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
  ("elwadd", dtypes.bf16, dtypes.bf16, 4, 1, "right", bh.TILED, 19.0),
  ("elwadd", dtypes.bf16, dtypes.bf16, 4, 1, "left", bh.TILED, 19.0),
  ("elwsub", dtypes.bf16, dtypes.bf16, 4, 1, "left", bh.TILED, 19.0),
  ("elwmul", dtypes.bf16, dtypes.bf16, 4, 3, "right", bh.TILED, 32.0),
  ("elwadd", dtypes.bf16, dtypes.bf16, 4, 1, None, bh.ROW_MAJOR, 330.0),
  ("elwsub", dtypes.f16, dtypes.f16, 4, 1, None, bh.ROW_MAJOR, 330.0),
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
  if op == "elwmul" and {a_dt, b_dt} <= {dtypes.bf16, dtypes.f16}:
    a[..., 0, 0], b[..., 0, 0] = (1 + 1 / 32, 1 + 1 / 128) if trans == "left" else (1 + 1 / 128, 1 + 1 / 32)
  da, ra = encode_dtype(a, a_dt, group=faces)
  db, rb = encode_dtype(b, b_dt, group=faces)
  ra_eff, rb_eff = (ra.swapaxes(-2, -1) if trans == "left" else ra), (rb.swapaxes(-2, -1) if trans == "right" else rb)
  ref = (ra_eff + rb_eff) if op == "elwadd" else ((ra_eff - rb_eff) if op == "elwsub" else ra_eff * rb_eff)
  if op == "elwmul" and {a_dt, b_dt} <= {dtypes.bf16, dtypes.f16}:
    ref[..., 0, 0] = sum((1.0, 1 / 32, 1 / 128, 1 / 4096)[:phases])
  if layout is bh.ROW_MAJOR: ref = ref.reshape(2, 16, 2, 16).swapaxes(1, 2)

  def run_elw(g, x, y, *, trips):
    def step():
      lx, ly = (x.T if trans == "left" else x), (y.T if trans == "right" else y)
      return g._dst(getattr(lx, op)(ly, **({"fidelity": phases} if op == "elwmul" else {})))
    for _ in g.loop(trips - 1): step()
    return step().pack()

  rtol = 1e-2 if dtypes.bfp4 in (a_dt, b_dt) or dtypes.bfp8 in (a_dt, b_dt) else 1e-3
  profile(card, f"{op} {a_dt.name}/{b_dt.name} {faces}f p{phases} {trans or ''}", run_elw, (a_dt, b_dt), (da, db), ref,
          4096 if layout is bh.TILED else 1024, Steady(elw_floor(faces, phases, a_dt, b_dt), limit),
          in_layout=layout, rtol=rtol, atol=1e-4)


@hw
def test_fpu_elwmul_accumulate_and_live_acc(card):
  rng = np.random.default_rng(311)
  a, b = (rng.integers(-2, 3, (4, 16, 16)).astype(np.float32) / 2 for _ in range(2))
  a[..., 0, 0], b[..., 0, 0] = 1 + 1 / 128, 1 + 1 / 32

  def elwmul_acc(g, x, y, *, trips):
    for _, c in g.loop(trips, carry=dict(acc=bh.zeros((4, 16, 16)))): c.next(acc=c.acc + x.elwmul(y, fidelity=3))
    return c.acc.pack()
  prod = a * b
  prod[..., 0, 0] = 1 + 1 / 32 + 1 / 128
  profile(card, "elwmul acc HiFi3", elwmul_acc, dtypes.bf16, (a, b), lambda n: prod * n, 4096,
          Steady(elw_floor(4, 3, dtypes.bf16), 30.0))

  seed = rng.integers(-4, 5, (1, 1, 16, 16)).astype(np.float32)
  o0, o1 = run_l1(card, lambda g, x, y, s: ((acc := g._dst(s)).pack(), (acc + (x @ y)).pack()),
                  (a[:1], b[:1], seed), (dtypes.bf16, dtypes.bf16, dtypes.f32))
  np.testing.assert_array_equal(o0, seed)
  np.testing.assert_allclose(o1, seed + np.einsum("mik,nkj->mnij", a[:1], b[:1]), rtol=1e-3, atol=1e-3)


@hw
@pytest.mark.parametrize("op,bc,b_faces,b_rows,trans,via_kw,limit", [
  ("elwadd", "row", 1, 16, False, False, 19.0), ("elwadd", "row", 4, 16, False, False, 19.0),
  ("elwadd", "row", 1, 1, False, True, 19.0), ("elwadd", "col", 1, 16, False, False, 19.0),
  ("elwadd", "col", 4, 16, False, True, 19.0), ("elwadd", "scalar", 1, 16, False, False, 19.0),
  ("elwadd", "scalar", 4, 16, False, True, 19.0), ("elwsub", "row", 1, 16, False, False, 19.0),
  ("elwsub", "col", 4, 16, True, False, 19.0), ("elwsub", "scalar", 1, 16, True, True, 19.0),
  ("elwmul", "row", 1, 16, False, False, 31.0), ("elwmul", "col", 4, 16, False, True, 31.0),
  ("elwmul", "scalar", 1, 16, True, False, 31.0),
], ids=lambda v: str(v))
def test_fpu_elw_bcast(card, op, bc, b_faces, b_rows, trans, via_kw, limit):
  rng = np.random.default_rng(351 + b_faces + b_rows)
  a = rng.integers(-4, 5, (4, 16, 16)).astype(np.float32) / 2
  b = rng.integers(-4, 5, (b_faces, b_rows, 16)).astype(np.float32) / 2
  a_eff = a.swapaxes(-2, -1) if trans else a
  b_eff = b[:, :1, :] if bc == "row" else (b[:, :, :1] if bc == "col" else b[:, :1, :1])
  ref = (a_eff + b_eff) if op == "elwadd" else ((a_eff - b_eff) if op == "elwsub" else (a_eff * b_eff))
  extra = {"fidelity": 3} if op == "elwmul" else {}

  def run_bc(g, x, y, *, trips):
    def step():
      lx = x.T if trans else x
      if via_kw: return g._dst(getattr(lx, op)(y, bcast=bc, **extra))
      ly = y.bcast(row=0 if bc != "col" else None, col=0 if bc != "row" else None)
      return g._dst(getattr(lx, op)(ly, **extra))
    for _ in g.loop(trips - 1): step()
    return step().pack()

  floor = max(2 * 4 * (3 if op == "elwmul" else 1), 4 * dtype_face_bytes(dtypes.bf16) / L1_BW)
  profile(card, f"{op} bc={bc} {b_faces}x{b_rows}r {'T' if trans else ''}", run_bc, dtypes.bf16, (a, b), ref, 4096,
          Steady(floor, limit), rtol=1e-3, atol=1e-4)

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
  x4 = np.random.default_rng(389).uniform(-6.0, 6.0, (4, 16, 16)).astype(np.float32)
  x4[0, :, :8] = -np.abs(x4[0, :, :8]) - 1.5
  x4[1] = -np.abs(x4[1]) - 0.5

  for dt, nf, lim in ((dtypes.bf16, 1, 7.5), (dtypes.bf16, 4, 19.0), (dtypes.bfp8, 4, 11.0), (dtypes.bfp4, 4, 11.0)):
    data, ref_in = encode_dtype(x4[:nf], dt, group=nf, fp8_ftz=True)
    profile(card, f"fpu gmpool {dt.name} {nf}f", reload, dt, (data,), ref_in.max(axis=1, keepdims=True), 4096,
            Steady(max(nf * dtype_face_bytes(dt) / L1_BW, float(nf)), lim), load=lambda v: v.max(over=bh.rows))
  data4, ref4 = encode_dtype(x4, dtypes.bf16, group=4)
  profile(card, "fpu gmpool full max bf16", reload, dtypes.bf16, (data4,), np.broadcast_to(ref4.max(), (1, 16)), 4096,
          Steady(16.0, 72.0), load=lambda v: v.max())

  for dt, nf, lim in ((dtypes.bf16, 1, 14.0), (dtypes.bf16, 4, 19.0), (dtypes.bfp8, 4, 17.0),
                      (dtypes.bfp4, 4, 11.0), (dtypes.fp8e4m3, 4, 11.0)):
    data, ref_in = encode_dtype(x4[:nf], dt, group=nf, fp8_ftz=True)
    phases = 1 if dt in (dtypes.bfp4, dtypes.fp8e4m3) else 2
    profile(card, f"fpu sum_rows {dt.name} {nf}f", reload, dt, (data,), ref_in.sum(axis=1, keepdims=True), 4096,
            Steady(max(nf * dtype_face_bytes(dt) / L1_BW, float(nf * phases)), lim),
            load=lambda v: v.sum(over=bh.rows), rtol=2e-3, atol=5e-3)
  profile(card, "fpu sum_rows full sum bf16", reload, dtypes.bf16, (data4,), np.broadcast_to(ref4.sum(), (1, 16)), 4096,
          Steady(16.0, 72.0), load=lambda v: v.sum(), rtol=2e-3, atol=2e-2)

  for dt in (dtypes.f16, dtypes.fp8e4m3):
    data, ref_in = encode_dtype(x4[:2], dt, group=2, fp8_ftz=True)
    np.testing.assert_allclose(run_l1(card, lambda g, v: v.max(over=bh.rows).pack(), (data,), dt),
                               ref_in.max(axis=1, keepdims=True), rtol=1e-4, atol=1e-4)


@hw
def test_fpu_movd2src(card):
  """MOVD2A / MOVD2B (.to_src()): Dst -> SrcA/SrcB FPU ops with zero L1 round-trip."""
  rng = np.random.default_rng(409)
  q, k, v = (rng.uniform(-1.0, 1.0, (2, 16, 16)).astype(np.float32) for _ in range(3))
  q_bf, k_bf, v_bf = (a.astype(ml_dtypes.bfloat16).astype(np.float32) for a in (q, k, v))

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

  outs = run_l1(card, lambda g, ql, kl, vl: (
    ((ql[0] @ kl[0].T).exp2().to_src() @ vl[0]).pack(),
    ((ql[0] + 0.5).to_src() @ (vl[0] - 0.25).to_src()).pack(),
    (ql + 0.5).to_src().elwmul(vl).pack(),
    ql.elwadd((vl[:1] * 2.0).to_src().bcast_src(row=0)).pack(),
    (ql + 1.0).to_src().elwsub((vl - 1.0).to_src()).pack(),
  ), (q, k, v), dtypes.bf16)
  refs = (np.exp2(q_bf[0] @ k_bf[0].T) @ v_bf[0], (q_bf[0] + 0.5) @ (v_bf[0] - 0.25),
          (q_bf + 0.5) * v_bf, q_bf + (v_bf[:1, :1, :] * 2.0), (q_bf + 1.0) - (v_bf - 1.0))
  for got, ref in zip(outs, refs, strict=True): np.testing.assert_allclose(got, ref, rtol=5e-3, atol=5e-3)


@hw
@pytest.mark.parametrize("height,m,n,phases", [
  *((h, 4, 4, p) for h in (1, 2, 8, 16) for p in range(1, 5)),
  *((16, 1, 1, p) for p in range(1, 5)),
  (1, 1, 4, 1), (2, 4, 1, 2), (8, 2, 3, 3), (8, 4, 2, 1),
  (16, 1, 4, 4), (16, 4, 1, 4), (16, 2, 2, 2), (16, 3, 3, 3),
], ids=lambda v: str(v))
def test_fpu_mvmul_saturation(card, height, m, n, phases):
  a, b = np.random.default_rng(789).integers(-1, 2, (2, 4, 16, 16)).astype(np.float32)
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
  da, ra = encode_dtype(rng.integers(-6, 7, (4, height, 16)).astype(np.float32) / 4, a_dt, group=4)
  db, rb = encode_dtype(rng.integers(-6, 7, (4, 16, 16)).astype(np.float32) / 4, b_dt, group=4)
  prod = np.einsum("mik,nkj->mnij", ra, rb.swapaxes(-2, -1) if trans else rb)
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
  np.testing.assert_array_equal(run_l1(card, matmul, (a, b), dtypes.bf16, trips=0), np.zeros((4, 4, 16, 16), np.float32))

  def cycle_sum(prods, trips):
    q, r = divmod(trips, prods.shape[0])
    return prods.sum(0) * q + prods[:r].sum(0)

  for m, n in ((64, 64), (2, 8)):
    ak, bk = rng.integers(-1, 2, (m, 4, 16, 16)).astype(np.float32), rng.integers(-1, 2, (n, 4, 16, 16)).astype(np.float32)
    prods = np.einsum("kmij,knjl->kmnil", ak[np.arange(n) % m], bk)
    profile(card, f"mvmul LoFi K {m}x{n}", stepping, dtypes.bf16, (ak, bk), lambda t, p=prods: cycle_sum(p, t), 4095,
            Steady(32.0, 34.0), fidelity=1, cyclic=True)
    if m == n:
      profile(card, "mvmul LoFi linear K", stepping, dtypes.bf16, (ak, bk), lambda t, p=prods, ln=n: cycle_sum(p, t * ln), 63,
              Steady(n * 32.0, n * 33.5), fidelity=1)
      profile(card, "mvmul LoFi strided K", stepping, dtypes.bf16, (ak.swapaxes(0, 1), bk), lambda t, p=prods: cycle_sum(p, t), 4095,
              Steady(32.0, 34.0), fidelity=1, cyclic=True, strided=True)

  for dt, phases in ((dtypes.bfp4, 1), (dtypes.bfp8, 2)):
    da, ra = encode_dtype(rng.uniform(-2, 2, (128, 4, 16, 16)).astype(np.float32), dt, group=4)
    db, rb = encode_dtype(rng.uniform(-2, 2, (128, 4, 16, 16)).astype(np.float32), dt, group=4)
    prod_k = np.einsum("kmij,knjl->mnil", ra, rb)
    scale = float(np.abs(prod_k).max())
    profile(card, f"mvmul {dt.name} K walk", stepping, dt, (da, db),
            lambda n, p=prod_k, sc=scale: lambda got: np.testing.assert_allclose(got, n * p, rtol=2e-2, atol=max(0.05, 5e-4 * n * sc)),
            63, Steady(128 * 32.0 * phases, 128 * 34.0 * phases), fidelity=phases)

  for k in (5, 17):
    ak, bk = rng.integers(-1, 2, (2, k, 4, 16, 16)).astype(np.float32)
    prods = np.einsum("kmij,knjl->kmnil", ak, bk)[np.arange(k) * 3 % k]
    profile(card, f"mvmul irregular K{k}", irregular, dtypes.bf16, (ak, bk), lambda n, p=prods: cycle_sum(p, n), 4095,
            Steady(32.0, 75.0))

  M, K, N = 21, 13, 25
  Ao, Bo = rng.uniform(-1, 1, (M, K)).astype(np.float32), rng.uniform(-1, 1, (K, N)).astype(np.float32)
  Ap, Bp = np.full((32, 16), 999.0, np.float32), np.full((16, 32), -888.0, np.float32)
  Ap[:M, :K], Bp[:K, :N] = Ao, Bo
  @bh.kernel(cores=1)
  def odd_rm_mm(g, ma, mb):
    acc = g.l1((32, 32), dtypes.f32, layout=bh.ROW_MAJOR)
    (ma.pack(dtypes.bf16, mask=(M, K)) @ mb.pack(dtypes.bf16, mask=(K, N))).pack(dtypes.f32, to=acc, mask=(M, N))
    return acc
  arr = run_l1(card, odd_rm_mm, (Ap, Bp), layout=bh.ROW_MAJOR)
  np.testing.assert_allclose(arr[:M, :N], Ao @ Bo, rtol=1e-2, atol=1e-2)
  assert np.all(arr[M:, :] == 0) and np.all(arr[:, N:] == 0)


# ---- Offline codegen checks ----

def test_elwadd_codegen():
  p = lower(reload, bh.Buffer((8, 16, 16), dtypes.bf16, l1=True), trips=8192, load=lambda a: a[:4].elwadd(a[4:]))
  assert tx(inner_loop(p.assembly[MATH])) == [tt.MOP(template=1)]
  assert mop_config(p.assembly[MATH])[2] == tt.replay_exec(7)
  assert mop_config(p.assembly[MATH])[5] == tt.ELWADD(addr_mod=2, release=3)


def test_matrix_phases_codegen():
  for m, n, height, phases in itertools.product(range(1, 5), range(1, 5), (1, 2, 8, 16), range(1, 5)):
    code = lower(matmul, bh.Buffer((m, height, 16), dtypes.bf16, l1=True),
                 bh.Buffer((n, 16, 16), dtypes.bf16, l1=True), trips=17, fidelity=phases).assembly[MATH]
    words = tx(code)
    assert sum(w.op == O.MOP for w in words) == 1 and not any(i.op == "blt" for i in code)
    outer, inner, _, _, _, loop, second, last, other = mop_config(code)
    assert (outer, inner) == (17, phases)
    row = ([4, 5] if height == 16 else [5]) * n
    row[-1] = 3
    mods = (row * m)[:-1]
    assert [w for w in words if w.op == O.MVMUL] == [tt.MVMUL(addr_mod=i) for i in mods]
    assert [w.length for w in words if w.op == O.REPLAY and w.record] == ([len(mods)] if mods else [])
    if mods: assert loop == tt.replay_exec(len(mods))
    if phases > 1: assert (second if mods else loop) == tt.MVMUL(addr_mod=6)
    assert last == tt.MVMUL(addr_mod=2, release=3) and other == last


@pytest.mark.parametrize("dtype,left,right,cyclic,strided,steps", [
  (dtypes.bf16, (64, 4), (64, 4), False, False, [1, 1]),
  (dtypes.bf16, (64, 4), (64, 4), True, False, [0, 0]),
  (dtypes.bf16, (4, 64), (64, 4), True, True, [17, 17, 17, 0, 0]),
  (dtypes.bf16, (2, 4), (8, 4), True, False, []),
  (dtypes.bfp8, (128, 4), (128, 4), False, False, [0, 0]),
])
def test_long_k_and_stepping_codegen(dtype, left, right, cyclic, strided, steps):
  if not cyclic and dtype is dtypes.bf16:
    tile = bh.Buffer((4, 16, 16), dtypes.bf16, l1=True)
    code = bh.kernel(matmul, cores=1).lower(tile, tile, trips=4095).assembly[MATH]
    assert mop_config(code)[:2] == [1, 3] and tx(inner_loop(code)) == [tt.MOP(template=1)]
  p = lower(stepping, bh.Buffer((*left, 16, 16), dtype, l1=True), bh.Buffer((*right, 16, 16), dtype, l1=True),
            trips=8191, fidelity=1, cyclic=cyclic, strided=strided)
  code = inner_loop(p.assembly[UNPACK])
  words = tx(code)
  assert not any(w.op == O.WRCFG for w in words) and [w.steps for w in words if w.op == O.UNPACR] == steps
  assert sum(w.op == O.CFGSHIFTMASK for w in words) == (2 if dtype is dtypes.bfp8 else 0)
  assert sum(i.op == "push_word" for i in code) == (2 if cyclic else 0)
  math = inner_loop(p.assembly[MATH])
  assert not any(i.op == "sw" for i in math) and tx(math) == [tt.MOP(template=1)]


@pytest.mark.parametrize("share_a", [True, False])
def test_two_products_dst_codegen(share_a):
  tile = bh.Buffer((4, 16, 16), dtypes.bf16, l1=True)
  p = lower(two_products, tile, tile, trips=17, share_a=share_a)
  products = [o for o in p.ops if o.kind == "FPU"]
  assert [o.arg.release for o in products] == [2 if share_a else 1, 3]
  assert {p.placement[o.dst[0].id].at for o in products} == {0, 128}
  assert not any(o.kind == "SFPU" and o.arg.kind == "copy" for o in p.ops)


def test_new_fpu_primitives_codegen():
  from tinybh.sim.graph import encode as sim_encode
  t4_bf, t1_bf = bh.Buffer((4, 16, 16), dtypes.bf16, l1=True), bh.Buffer((1, 16, 16), dtypes.bf16, l1=True)
  t4_f32, t4_f16, t4_bfp4 = (bh.Buffer((4, 16, 16), dt, l1=True) for dt in (dtypes.f32, dtypes.f16, dtypes.bfp4))

  p_mb = lower(reload, t4_bf, trips=100, via_srcb=True)
  assert any(w.op == O.MOVB2D for w in tx(p_mb.assembly[MATH]))
  assert any(w.op == O.UNPACR and w.unpacker == 1 for w in tx(p_mb.assembly[UNPACK]))
  p_bc_bf = lower(reload, t4_bf, trips=100, load=lambda v: v.bcast(row=0, col=0))
  assert any(w.op == O.MOVB2D and w.mode == 3 for w in tx(p_bc_bf.assembly[MATH]))
  assert not any(w.op == O.MOVB2D for w in tx(lower(reload, t4_f32, trips=100, load=lambda v: v.bcast(row=0, col=0)).assembly[MATH]))

  for op_name, bc_str, bc_enum, inst_op in (
    ("elwadd", "row", tt.Broadcast.ROW, O.ELWADD),
    ("elwsub", "col", tt.Broadcast.COLUMN, O.ELWSUB),
    ("elwmul", "scalar", tt.Broadcast.SCALAR, O.ELWMUL),
  ):
    p = lower(lambda g, a, b, _op=op_name, _bc=bc_str: getattr(a, _op)(b, bcast=_bc).pack(),
              t4_bf, t1_bf if bc_str != "col" else t4_bf)
    assert any(w.op == inst_op and w.broadcast == bc_enum for w in tx(p.assembly[MATH]))

  p_gp = lower(lambda g, x: x.max(over=bh.rows).pack(), t4_bf)
  assert any(w.op == O.GMPOOL and w.mode == 1 for w in tx(p_gp.assembly[MATH]))
  assert any(w.op == O.UNPACR_NOP and w.fill_neg_inf == 2 for w in tx(p_gp.assembly[UNPACK]))
  for dt_buf in (t4_f16, t4_f32):
    assert not any(w.op == O.GMPOOL for w in tx(lower(lambda g, x: x.max(over=bh.rows).pack(), dt_buf).assembly[MATH]))

  p_sb = lower(lambda g, x: x.sum(over=bh.rows).pack(), t4_bf)
  assert sum(w.op == O.MVMUL for w in tx(p_sb.assembly[MATH])) == 8
  assert any(w.op == O.UNPACR_NOP and w.fill_neg_inf == 2 for w in tx(p_sb.assembly[UNPACK]))
  assert sum(w.op == O.MVMUL for w in tx(lower(lambda g, x: x.sum(over=bh.rows).pack(), t4_bfp4).assembly[MATH])) == 4
  assert not any(w.op == O.MVMUL for w in tx(lower(lambda g, x: x.sum(over=bh.rows).pack(), t4_f32).assembly[MATH]))

  p_d2s = lower(lambda g, q, k, v: ((q @ k).exp2().to_src() @ (v + 1.0).to_src()).pack(), t1_bf, t1_bf, t1_bf)
  m_words = tx(p_d2s.assembly[MATH])
  assert any(w.op == O.MOVD2B for w in m_words) and any(w.op == O.MOVD2A for w in m_words)
  assert {tt.STALLWAIT(stall=tt.Stall.MATH, wait=tt.Wait.SRCB_VLD), tt.STALLWAIT(stall=tt.Stall.MATH, wait=tt.Wait.SRCA_VLD)} <= set(m_words)
  assert sum(w.op == O.UNPACR_NOP and w.fill_neg_inf == 0 for w in tx(p_d2s.assembly[UNPACK])) == 2
  for prog in (p_mb, p_bc_bf, p_gp, p_sb, p_d2s):
    nodes, _, _, _, _, gvec = sim_encode(prog)
    assert np.all(np.isfinite(nodes)) and np.all(np.isfinite(gvec))
