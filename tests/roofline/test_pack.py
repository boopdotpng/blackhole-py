"""Pack roofline (all dtypes, TILED & ROW_MAJOR, short faces, ReLU/6, edge masks, L1_Acc) & offline codegen."""
from __future__ import annotations

import ml_dtypes
import numpy as np
import pytest

import tinybh as bh
from extra.bfp import pack_bfp4, pack_bfp8
from tinybh import dtypes
from tinybh.autogen import tensix as tt
from tinybh.compiler.ir import PACK
from tinygrad.dtype import DType
from .harness import FACES, O, Steady, hw, inner_loop, lower, mop_config, pack_floor, profile, read_l1, tx, upload_l1


def store(g, x, *, trips, start=0, **options):
  v = g._dst(x)[start:] if start else x
  for _ in g.loop(trips - 1): v.pack(**options)
  return v.pack(**options)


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


@hw
@pytest.mark.parametrize("name,faces,rows,dtype,opts,limit", [
  # Tiled f32 across face counts
  ("pack tiled f32 1f", 1, 16, dtypes.f32, {}, 12.0),
  ("pack tiled f32 3f", 3, 16, dtypes.f32, {}, 29.0),
  ("pack tiled f32 4f", 4, 16, dtypes.f32, {}, 38.0),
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
  ("pack tiled slice 4", 8, 16, dtypes.f32, {"start": 4}, 38.0),
  ("pack rm slice 1", 8, 16, dtypes.f32, {"layout": bh.ROW_MAJOR, "start": 1}, 73.0),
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
  (dtypes.bfp4, 1, 13.0), (dtypes.bfp4, 4, 38.0),
  (dtypes.bfp8, 1, 13.0), (dtypes.bfp8, 3, 29.0), (dtypes.bfp8, 4, 38.0),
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
  a = rng.uniform(-5, 10, (32, 32)).astype(np.float32)
  @bh.kernel(cores=1)
  def tiled_masks(g, x, x1):
    hold = x + 1.0
    y1 = (x + 0.0).pack(dtypes.f32, mask=(19, 25), fill=float("-inf"))
    y2 = hold.pack(dtypes.bf16, relu=6.0, mask=(21, 27))
    y3 = (x + 0.0).pack(dtypes.f32)
    y4 = (x1 + 0.0).pack(dtypes.f32, mask=(11, 9))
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
  ("pack add f32 4f", 4, dtypes.f32, 4096, 38.0, {}),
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


# ---- Offline codegen checks ----

def test_pack_and_l1_acc_codegen():
  for n in (1, 2, 3, 4, 8, 16):
    tile = bh.Buffer((n, 16, 16), dtypes.f32, l1=True)
    p = lower(store, tile, trips=8192)
    body = tx(inner_loop(p.assembly[PACK]))
    assert body == ([tt.MOP(template=1)] if n == 16 else [tt.PACR(rows=15)] * (4 * n - 1) + [tt.PACR(rows=15, addr_mod=1, last=1)])

  p = lower(store, bh.Buffer((8, 16, 16), dtypes.f32, l1=True), trips=8192, start=1, layout=bh.ROW_MAJOR)
  assert [w.value for w in tx(inner_loop(p.assembly[PACK])) if w.op == O.SETADC] == [1, 4] * 16
  p = lower(store, bh.Buffer((8, 16, 16), dtypes.f32, l1=True), trips=8192, start=2)
  assert tx(inner_loop(p.assembly[PACK]))[0] == tt.SETADCZW(counters=tt.Adc.PACK, mask=5, ch0_z=2)
  p = lower(store, bh.Buffer((8, 16, 16), dtypes.f32, l1=True), trips=8192, dtype=dtypes.bf16)
  assert not any(o.kind == "SFPU" and o.scope for o in p.ops)

  p = lower(accumulate, bh.Buffer((FACES, 16, 16), dtypes.f32, l1=True), trips=4096, dtype=dtypes.f32)
  code = p.assembly[PACK]
  assert not any(w.writes_cfg for w in tx(inner_loop(code))) and tt.MOP(template=1) in tx(inner_loop(code))
  assert mop_config(code)[:2] == [1, 64]
