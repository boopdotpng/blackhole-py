"""Unpack roofline (Dst & SrcA/B, all dtypes, TILED & ROW_MAJOR, short faces, .T, pitch, MOVB2D) & offline codegen."""
from __future__ import annotations

import ml_dtypes
import numpy as np
import pytest

import tinybh as bh
from extra.bfp import pack_bfp4, pack_bfp8, unpack_bfp4, unpack_bfp8
from tinybh import dtypes
from tinybh.autogen import tensix as tt
from tinybh.compiler.ir import MATH, UNPACK
from tinygrad.dtype import DType
from .harness import FACES, L1_BW, O, Steady, dtype_face_bytes, hw, inner_loop, lower, mop_config, profile, reload, tx


@hw
@pytest.mark.parametrize("dtype,faces,limit", [
  # Direct L1 -> Dst (32-bit exact copy)
  (dtypes.f32, 1, 10.0), (dtypes.f32, 3, 27.0), (dtypes.f32, 4, 36.0), (dtypes.f32, 8, 71.0), (dtypes.f32, 16, 142.0),
  (dtypes.i32, 16, 142.0), (dtypes.u32, 16, 142.0),
  # Narrow L1 -> SrcA -> MOVA2D -> Dst32b
  (dtypes.bf16, 1, 5.5), (dtypes.bf16, 3, 14.5), (dtypes.bf16, 4, 19.0),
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
  floor = faces * dtype_face_bytes(dtype) / L1_BW
  profile(card, f"unpack tiled {dtype.name} {faces}f", reload, dtype, (data,), ref, 4096, Steady(floor, limit))


@hw
@pytest.mark.parametrize("dtype,nf,limit", [
  (dtypes.bfp4, 1, 4.5), (dtypes.bfp4, 4, 11.0),
  (dtypes.bfp8, 1, 4.5), (dtypes.bfp8, 3, 9.5), (dtypes.bfp8, 4, 11.5),
], ids=lambda v: v.name if isinstance(v, DType) else str(v))
def test_unpack_bfp(card, dtype, nf, limit):
  rng = np.random.default_rng(75 + nf)
  x = rng.uniform(-4, 4, (nf, 16, 16)).astype(np.float32) * (2.0 ** rng.integers(-3, 4, (nf, 16, 1)))
  raw = (pack_bfp8 if dtype is dtypes.bfp8 else pack_bfp4)(x, group=nf)
  ref = (unpack_bfp8 if dtype is dtypes.bfp8 else unpack_bfp4)(raw, group=nf)
  floor = nf * dtype_face_bytes(dtype) / L1_BW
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
  fh = h if h < 16 else 16
  nr, nc = h // fh, w // 16
  ref_tiled = ref_rm.reshape(nr, fh, nc, 16).swapaxes(1, 2)
  if nr == 1 and nc > 1: ref_tiled = ref_tiled.reshape(nc, fh, 16)
  elif nr == 1 and nc == 1: ref_tiled = ref_tiled.reshape(fh, 16)
  floor = (h * w * dtype.itemsize) / L1_BW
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
    data = (x + np.float32(1e-4)).astype(np.float32)
    ref = (data.view(np.uint32) & np.uint32(0xFFFFE000)).view(np.float32).swapaxes(-2, -1)
  else:
    ref = x.swapaxes(-2, -1)
  floor = 4 * dtype_face_bytes(dtype) / L1_BW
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
            Steady(max(4 * dtype_face_bytes(dt) / L1_BW, 32 * 3), 155.0), op=lambda v: v * 2.0 + 1.0)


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
    floor = max(4 * dtype_face_bytes(dt) / L1_BW, 16.0)
    profile(card, f"movb2d plain {dt.name} 4f", reload, dt, (data,), ref, 4096, Steady(floor, lim), via_srcb=True)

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


# ---- Offline codegen checks ----

@pytest.mark.parametrize("dtype", [dtypes.f32, dtypes.i32, dtypes.u32, dtypes.bf16, dtypes.f16, dtypes.fp8e4m3, dtypes.bfp4, dtypes.bfp8],
                         ids=lambda d: d.name)
def test_unpack_and_widen_codegen(dtype):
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


def test_unpack_resident_loop_codegen():
  for n in (1, 2, 3, 4, 8, 16):
    tile = bh.Buffer((n, 16, 16), dtypes.f32, l1=True)
    p = lower(reload, tile, trips=8192)
    assert [w.op for w in tx(inner_loop(p.assembly[UNPACK]))] == ([O.UNPACR] if n <= 4 else [O.SETADCZW] + [O.UNPACR] * (n // 4))
