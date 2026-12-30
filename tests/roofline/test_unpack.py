"""Unpack roofline (Dst & SrcA/B, all dtypes, TILED & ROW_MAJOR, short faces, .T, pitch, MOVB2D) & offline codegen."""
from __future__ import annotations

import numpy as np
import pytest

import tinybh as bh
from tinybh import dtypes
from tinybh.autogen import tensix as tt
from tinybh.compiler.ir import MATH, UNPACK
from tinygrad.dtype import DType
from .harness import FACES, L1_BW, O, Steady, dtype_face_bytes, encode_dtype, hw, inner_loop, lower, mop_config, profile, reload, tx


def _make_data(rng, dtype, shape):
  if dtype in (dtypes.i32, dtypes.u32):
    bits = rng.integers(0, 2**32, shape, dtype=np.uint32)
    arr = bits.view(np.int32) if dtype is dtypes.i32 else bits
    return arr, arr
  return encode_dtype(rng.integers(-8, 9, shape).astype(np.float32) / 4, dtype)


@hw
@pytest.mark.parametrize("dtype,faces,limit", [
  # Direct L1 -> Dst (32-bit exact copy)
  (dtypes.f32, 1, 10.0), (dtypes.f32, 3, 27.0), (dtypes.f32, 4, 36.0), (dtypes.f32, 8, 71.0), (dtypes.f32, 16, 142.0),
  (dtypes.i32, 16, 142.0), (dtypes.u32, 16, 142.0),
  # Narrow L1 -> SrcA -> MOVA2D or ELWADD -> Dst32b
  (dtypes.bf16, 1, 5.5), (dtypes.bf16, 3, 14.5), (dtypes.bf16, 4, 19.0),
  (dtypes.f16, 4, 19.0),
  (dtypes.fp8e4m3, 4, 10.0),
], ids=lambda v: v.name if isinstance(v, DType) else str(v))
def test_unpack_tiled(card, dtype, faces, limit):
  data, ref = _make_data(np.random.default_rng(263 + faces), dtype, (faces, 16, 16))
  profile(card, f"unpack tiled {dtype.name} {faces}f", reload, dtype, (data,), ref, 4096,
          Steady(faces * dtype_face_bytes(dtype) / L1_BW, limit))


@hw
@pytest.mark.parametrize("dtype,nf,limit", [
  (dtypes.bfp4, 1, 4.5), (dtypes.bfp4, 4, 11.0),
  (dtypes.bfp8, 1, 4.5), (dtypes.bfp8, 3, 9.5), (dtypes.bfp8, 4, 11.5),
], ids=lambda v: v.name if isinstance(v, DType) else str(v))
def test_unpack_bfp(card, dtype, nf, limit):
  rng = np.random.default_rng(75 + nf)
  x = rng.uniform(-4, 4, (nf, 16, 16)).astype(np.float32) * (2.0 ** rng.integers(-3, 4, (nf, 16, 1)))
  raw, ref = encode_dtype(x, dtype, group=nf)
  profile(card, f"unpack {dtype.name} {nf}f", reload, dtype, (raw,), ref, 8192,
          Steady(max(nf * dtype_face_bytes(dtype) / L1_BW, 2.0 * nf + 1.0), limit))


@hw
@pytest.mark.parametrize("rows,limit", [(1, 35.0), (2, 35.0), (4, 37.0), (8, 72.0)])
def test_unpack_short_faces(card, rows, limit):
  x = np.random.default_rng(47 + rows).normal(size=(FACES, rows, 16)).astype(np.float32)
  profile(card, f"unpack f32 {FACES}x{rows}r", reload, dtypes.f32, (x,), x, 8192,
          Steady(max(FACES * rows * 64 / L1_BW, 2.0 * FACES), limit))


@hw
@pytest.mark.parametrize("dtype,shape,limit", [
  (dtypes.f32, (32, 32), 145.0), (dtypes.f32, (16, 64), 145.0), (dtypes.f32, (1, 64), 10.0),
  (dtypes.i32, (32, 32), 145.0), (dtypes.u32, (32, 32), 145.0),
  (dtypes.bf16, (32, 32), 145.0), (dtypes.f16, (32, 32), 145.0), (dtypes.fp8e4m3, (32, 32), 19.0),
  (dtypes.f32, (8, 32), 40.0),
], ids=lambda v: v.name if isinstance(v, DType) else f"{v[0]}x{v[1]}" if isinstance(v, tuple) else str(v))
def test_unpack_row_major(card, dtype, shape, limit):
  h, w = shape
  data, ref_rm = _make_data(np.random.default_rng(91 + h + w), dtype, shape)
  fh = min(h, 16)
  nr, nc = h // fh, w // 16
  ref_tiled = ref_rm.reshape(nr, fh, nc, 16).swapaxes(1, 2)
  if nr == 1: ref_tiled = ref_tiled.reshape((nc, fh, 16) if nc > 1 else (fh, 16))
  # Native 1-byte tilize unpacks 1 face/UNPACR; wider 2D RM unpacks 1 row/UNPACR (2 cyc/UNPACR floor).
  unpacrs = (nr * nc if dtype.itemsize == 1 or fh == 1 or nc == 1 else nr * nc * fh)
  profile(card, f"unpack rm {dtype.name} {h}x{w}", reload, dtype, (data,), ref_tiled, 2048,
          Steady(max((h * w * dtype.itemsize) / L1_BW, 2.0 * unpacrs), limit), in_layout=bh.ROW_MAJOR)


@hw
@pytest.mark.parametrize("dtype,limit", [
  (dtypes.bf16, 20.0), (dtypes.f16, 19.0), (dtypes.f32, 38.0), (dtypes.fp8e4m3, 10.0),
], ids=lambda v: v.name if isinstance(v, DType) else str(v))
def test_unpack_transpose(card, dtype, limit):
  x = np.random.default_rng(19).integers(-8, 9, (4, 16, 16)).astype(np.float32) / 8
  if dtype is dtypes.f32:
    data = (x + np.float32(1e-4)).astype(np.float32)
    ref = (data.view(np.uint32) & np.uint32(0xFFFFE000)).view(np.float32).swapaxes(-2, -1)
  else:
    data, ref_in = encode_dtype(x, dtype)
    ref = ref_in.swapaxes(-2, -1)
  profile(card, f"unpack T {dtype.name}", reload, dtype, (data,), ref, 4096,
          Steady(4 * dtype_face_bytes(dtype) / L1_BW, limit), load=lambda v: v.T)


@hw
def test_unpack_pitch_and_widen_mad(card):
  x = np.random.default_rng(265).integers(-8, 9, (16, 16, 16)).astype(np.float32) / 4
  for pitch in (2, 3, 4):
    a = x[:4 * pitch].reshape(4, pitch, 16, 16)
    profile(card, f"unpack pitch {pitch} bf16", reload, dtypes.bf16, (a,), a[:, -1], 4096,
            Steady(2048 / L1_BW, 20.0), load=lambda v, p=pitch: v[:, p - 1])
  for dt in (dtypes.f16, dtypes.fp8e4m3):
    data, ref = encode_dtype(x[:4] / 2, dt)
    profile(card, f"unpack widen+MAD {dt.name}", reload, dt, (data,), ref * 2 + 1, 4096,
            Steady(max(4 * dtype_face_bytes(dt) / L1_BW, 32 * 3), 125.0), op=lambda v: v * 2.0 + 1.0)
  # Loop-invariant L1 unpack hoisting (_hoist_loads): bias unpack stays outside the loop.
  def hoisted_bias(g, a, b, *, trips):
    for _, s in g.loop(trips, carry=dict(acc=a)): s.next(acc=s.acc + b)
    return s.acc.pack()
  profile(card, "unpack hoisted bias", hoisted_bias, dtypes.f32, (x[:4], x[4:8]),
          lambda n: x[:4] + x[4:8] * n, 2048, Steady(4 * 8 * 4, 136.0))
  p_h = lower(hoisted_bias, bh.Buffer((4, 16, 16), dtypes.f32, l1=True), bh.Buffer((4, 16, 16), dtypes.f32, l1=True), trips=2048)
  assert not any(o.kind == "UNPACK" and o.scope for o in p_h.ops)


@hw
def test_unpack_movb2d_and_fpu_bcast(card):
  """Unpacker 1 (SrcB) -> MOVB2D or ELWADD -> Dst32b hardware row/col/scalar broadcasts."""
  x4 = np.random.default_rng(277).integers(-8, 9, (4, 16, 16)).astype(np.float32) / 4
  for name, dt, raw_in, fn, ref, floor, lim in [
    ("movb2d bcast row bf16", dtypes.bf16, x4, lambda v: v.bcast(row=7), np.broadcast_to(x4[:, 7:8, :], x4.shape), 16.0, 19.5),
    ("movb2d bcast col bf16", dtypes.bf16, x4, lambda v: v.bcast(col=0), np.broadcast_to(x4[..., :1], x4.shape), 16.0, 19.5),
    ("movb2d bcast scalar bf16", dtypes.bf16, x4, lambda v: v.bcast(row=3, col=0), np.broadcast_to(x4[:, 3:4, :1], x4.shape), 16.0, 19.5),
    ("movb2d expand 1r bf16", dtypes.bf16, x4[:1, :1], lambda v: v.bcast(row=0), np.broadcast_to(x4[:1, :1], (1, 16, 16)), 2.0, 5.0),
    ("fpu bcast row f16", dtypes.f16, x4, lambda v: v.bcast(row=0), np.broadcast_to(x4[:, :1, :], x4.shape), 16.0, 19.0),
    ("fpu bcast scalar fp8", dtypes.fp8e4m3, x4, lambda v: v.bcast(row=0, col=0), np.broadcast_to(x4[:, :1, :1], x4.shape), 8.0, 10.0),
    ("movb2d bcast row3 f16", dtypes.f16, x4, lambda v: v.bcast(row=3), np.broadcast_to(x4[:, 3:4, :], x4.shape), 96.0, 135.0),
    ("movb2d bcast row3 fp8", dtypes.fp8e4m3, x4, lambda v: v.bcast(row=3), np.broadcast_to(x4[:, 3:4, :], x4.shape), 96.0, 135.0),
  ]:
    data, _ = encode_dtype(raw_in, dt)
    profile(card, name, reload, dt, (data,), ref, 4096, Steady(floor, lim), load=fn)


# ---- Offline codegen checks ----

@pytest.mark.parametrize("dtype", [dtypes.f32, dtypes.i32, dtypes.u32, dtypes.bf16, dtypes.f16, dtypes.fp8e4m3, dtypes.bfp4, dtypes.bfp8],
                         ids=lambda d: d.name)
def test_unpack_and_widen_codegen(dtype):
  p = lower(reload, bh.Buffer((4, 16, 16), dtype, l1=True), trips=8192)
  direct = dtype in (dtypes.f32, dtypes.i32, dtypes.u32)
  body = tx(inner_loop(p.assembly[UNPACK]))
  assert not any(w.writes_cfg for w in body) and [w.set_dvalid for w in body if w.op == O.UNPACR] == [int(not direct)]
  if direct:
    assert not tx(p.assembly[MATH])
  else:
    code = p.assembly[MATH]
    math = tx(inner_loop(code))
    assert math == [tt.MOP(template=1)]
    if dtype in (dtypes.f16, dtypes.fp8e4m3):
      assert body[-1] == tt.UNPACR_NOP(unpacker=1, set_dvalid=1, stall_own_bank=1, mode=1)
      assert mop_config(code)[5] == tt.ELWADD(addr_mod=2, release=3)
    else:
      outer, inner, _, release, _, move, _, last, other = mop_config(code)
      assert (outer, inner) == (1, 8) and release == tt.SETRWC(release=1)
      assert move == tt.MOVA2D(rows=2, addr_mod=1) and last == tt.MOVA2D(rows=2, addr_mod=2) and other == last


@pytest.mark.parametrize("n", [1, 2, 3, 4, 8, 16])
def test_unpack_resident_loop_codegen(n):
  p = lower(reload, bh.Buffer((n, 16, 16), dtypes.f32, l1=True), trips=8192)
  assert [w.op for w in tx(inner_loop(p.assembly[UNPACK]))] == ([O.UNPACR] if n <= 4 else [O.SETADCZW] + [O.UNPACR] * (n // 4))
