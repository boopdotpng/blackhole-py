"""Unit tests for the Layer 1 Choreography IR reference interpreter (`tests/interp.py`)."""
from __future__ import annotations
from pathlib import Path
import sys
import unittest
import numpy as np

_TESTS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _TESTS_DIR.parent
for _p in (str(_REPO_ROOT), str(_TESTS_DIR)):
  if _p not in sys.path: sys.path.insert(0, _p)

from tinybh import (
  Broadcast, L1, Mut, PACK, ROW_MAJOR, Row, RowMajor, Spec, Tile, all_cores, arecip, bf16, bfp4, bfp8,
  cols, coord, core, dram, dst, dtypes, exexp, exman, exp, exp2, exp2_fast, exp_fast, f16, f32, fpu,
  gelu, gelu_fast, i32, kernel, l1, log, log2, loop, noc, on, pack, recip_fast, rect, ror8, rows,
  rsqrt, rsqrt_fast, scalar, setexp, sfpu, shard, sigmoid, sigmoid_fast, silu, silu_fast, sqrt, tanh,
  tanh_fast, tile_idx, transpose4, unpack, where,
)
from tinybh.kernel import (
  Atomic, Copy, Fill, Kernel, LConst, LParam, Pack, Scope, Sfpu, Unpack, ZeroDst, lower_kernel,
  sfpu_macro_for,
)
from tinybh.kernel.place import adj16, adj32
from tinybh.kernel.view import Buf, storage_shape

from interp import (
  HostBuf, PoisonReadError, ZeroAccSfpuError, _pad_logical_to_physical, host_buf, interpret, interpret_ir,
)
import check_dst
import check_validity
from examples import gdn


def _poison_padded(data: np.ndarray, spec: Spec) -> HostBuf:
  """Like `check_validity.poison`: fill inactive padding lanes with 3 instead of 0."""
  phys = _pad_logical_to_physical(data, spec).copy()
  # Build a mask of active elements by comparing against a sentinel-filled array
  marker = _pad_logical_to_physical(np.ones(spec.logical_shape, dtype=np.int8),
                                    Spec(spec.shape, dtypes.i8, valid=spec.valid))
  phys[marker == 0] = 3
  return host_buf(phys, spec)


class TestCheckDstKernels(unittest.TestCase):
  def test_reinterpret_f32_bf16_roundtrip(self):
    i = np.arange(1024, dtype=np.uint32)
    wide = (((0x3F00 + i) << 16) | ((i & 127) << 8) | (120 + i // 128)).reshape(4, 16, 16).view(np.float32)
    phys = np.empty((128, 16), np.uint16)
    for r_i, r in enumerate(wide.reshape(64, 16).view(np.uint32)):
      phys[adj32(r_i)] = r >> 16
      phys[adj32(r_i) + 8] = ((r & 255) << 7) | ((r >> 8) & 127)
    narrow = phys[[adj16(r_i) for r_i in range(128)]].reshape(8, 16, 16)

    out_bf = interpret(check_dst.reinterpret, host_buf(wide, Tile[f32, 4]), dtype=bf16)
    np.testing.assert_array_equal(out_bf.view(np.uint16), narrow.view(np.uint16))

    out_fp = interpret(check_dst.reinterpret, host_buf(narrow, Tile[bf16, 8]), dtype=f32)
    np.testing.assert_array_equal(out_fp.view(np.uint16), wide.view(np.uint16))

  def test_banks(self):
    x = np.arange(256, dtype=np.float32).reshape(1, 16, 16) - 128
    ones = np.ones_like(x)
    actual, pool = interpret(check_dst.banks, x, ones)
    xt = x.swapaxes(-1, -2)
    expected = np.stack([x + 2, xt, x, xt @ ones, np.pad(ones[:, :1], ((0, 0), (0, 15), (0, 0)))])
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(pool, ones[:, :1])

  def test_ring_multicast(self):
    a = np.arange(17 * 256, dtype=np.float32).reshape(17, 1, 16, 16)
    for d in (1, 3, 8):
      y = interpret(check_dst.ring, a, depth=d)
      np.testing.assert_array_equal(y, np.broadcast_to(a + 2, y.shape))

  def test_codec_bfp_fp8(self):
    ones = np.ones((1, 16, 16), dtype=np.float32)
    data = np.repeat(ones, 4, axis=0) * np.array([1.0, -2.0, 0.5, 4.0], dtype=np.float32)[:, None, None]
    for dt in (bfp4, bfp8, dtypes.fp8e4m3):
      with self.subTest(dtype=dt):
        got = interpret(check_dst.codec, data, dtype=dt)
        np.testing.assert_array_equal(got, data)

  def test_transpose_bf16(self):
    data = np.arange(4 * 256, dtype=np.float32).reshape(4, 16, 16) % 197 - 94
    bf = (data.view(np.uint32) >> 16).astype(np.uint16)
    got = interpret(check_dst.transpose, host_buf(bf, Tile[bf16, 4]))
    np.testing.assert_array_equal(got, bf.swapaxes(-2, -1))

  def test_elementwise(self):
    data = np.arange(4 * 256, dtype=np.float32).reshape(4, 16, 16) % 197 - 94
    x, b = data[0], data[1]
    res = interpret(check_dst.elementwise, x, b)
    for n, ref in enumerate((x + b, x - b, x * b, x - b + 4)):
      np.testing.assert_array_equal(res[n], ref)

  def test_snapshots(self):
    data = np.arange(4 * 256, dtype=np.float32).reshape(4, 16, 16) % 197 - 94
    x = data[0]
    v = x / 128
    old, a, b, d, z = interpret(check_dst.snapshots, v, data[0, :1])
    np.testing.assert_array_equal(old, v * 2)
    np.testing.assert_array_equal(a, v + x[0, 0])
    np.testing.assert_array_equal(b, v + 0.25)
    np.testing.assert_array_equal(d, 1.0)
    np.testing.assert_allclose(z, 8 * np.exp(2 * v + 0.25), rtol=5e-5)

  def test_matrix_and_batch(self):
    data = np.arange(4 * 256, dtype=np.float32).reshape(4, 16, 16) % 197 - 94
    x, bias = data[:2].reshape(16, 32), data[2, :2].reshape(2, 1, 16)
    y, z = interpret(check_dst.matrix, host_buf(x, RowMajor[f32, 16, 32]), bias)
    np.testing.assert_array_equal(z, x.reshape(16, 2, 16).transpose(1, 0, 2))
    np.testing.assert_array_equal(y, x + bias.ravel())

    a = (np.arange(6 * 256, dtype=np.float32) % 31 - 14).reshape(2, 3, 16, 16)
    b = a.reshape(3, 2, 16, 16)
    threshold = (np.arange(32, dtype=np.float32) % 3 - 1).reshape(2, 1, 16)
    tiled = interpret(check_dst.batch, b, threshold)
    np.testing.assert_array_equal(tiled, np.where(threshold > 0, b, 0.0).transpose(0, 2, 1, 3).reshape(48, 32))

  def test_reductions_regroup_short_indices_padded(self):
    data = np.arange(4 * 256, dtype=np.float32).reshape(4, 16, 16) % 197 - 94
    a = (np.arange(6 * 256, dtype=np.float32) % 31 - 14).reshape(2, 3, 16, 16)
    u, v, w, z = interpret(check_dst.reductions, a)
    np.testing.assert_array_equal(u, a.sum(0))
    np.testing.assert_array_equal(v, a.max(1))
    np.testing.assert_array_equal(w, a.sum((1, 2))[:, None])
    np.testing.assert_array_equal(z, np.full((1, 16), a.sum()))

    values = (data[:2] * np.float32(0.135791)).copy()
    single, packed, tall = interpret(check_dst.regroup, values)
    np.testing.assert_array_equal(single, values[:, 7:8] + 1)
    np.testing.assert_array_equal(tall, values[:1])
    expected_packed = values.copy()
    expected_packed[:, 3] = expected_packed[:, 9]
    expected_packed.reshape(-1, 16)[14:18] += 1
    np.testing.assert_array_equal(packed, expected_packed)

    short = interpret(check_dst.short_update, host_buf(data[0, :2], Tile[f32](rows=2)))
    np.testing.assert_array_equal(short, np.stack([data[0, 0] + 2, data[0, 0] + 3]))

    idx, selected = interpret(check_dst.indices, data[:2])
    np.testing.assert_array_equal(idx, np.arange(256, dtype=np.int32).reshape(16, 16))
    row, col = np.indices((16, 16))
    np.testing.assert_array_equal(selected, np.where(row < col, data[:2], data[0]))

    xp = data[:2].reshape(16, 32)[:11, :13]
    y, z = interpret(check_dst.padded, host_buf(xp, Tile[f32](valid=(11, 13))))
    np.testing.assert_array_equal(y, xp + 1)
    np.testing.assert_array_equal(z, np.full((1, 16), xp.sum()))

  def test_increment_and_owned_l1(self):
    x = np.full((16, 16), 2.0, dtype=np.float32)
    interpret(check_dst.increment, x)
    np.testing.assert_array_equal(x, 3.0)

    spec_a = Spec((16, 16), f32, dtypes.f32 and Tile[f32].space).concrete({})
    a_spec = L1[Tile[f32]]
    b_spec = L1[Tile[f32]]
    a_dict = {0: np.zeros((16, 16), dtype=np.float32), 2: np.zeros((16, 16), dtype=np.float32)}
    b_dict = {1: np.zeros((16, 16), dtype=np.float32)}
    out = interpret(check_dst.owned, host_buf(a_dict, a_spec), host_buf(b_dict, b_spec), init=True)
    np.testing.assert_array_equal(out, 2.0)
    # Now zero a_dict on cores 0, 2 and re-run with init=False
    a_dict[0][:] = 0.0
    a_dict[2][:] = 0.0
    out2 = interpret(check_dst.owned, host_buf(a_dict, a_spec), host_buf(b_dict, b_spec), init=False)
    np.testing.assert_array_equal(out2[[0, 2]], 0.0)
    np.testing.assert_array_equal(out2[1], 2.0)


class TestCheckValidityKernels(unittest.TestCase):
  def test_vector_and_matrix_validity_with_poisoned_padding(self):
    for spec in (check_validity.vector, check_validity.matrix):
      with self.subTest(spec=spec.logical_shape):
        data = -(np.arange(int(np.prod(spec.logical_shape)), dtype=np.float32) % 7 + 1).reshape(spec.logical_shape)
        t = _poison_padded(data, spec)
        y, sums = interpret(check_validity.stats, t)
        np.testing.assert_array_equal(y, data + 1)
        np.testing.assert_allclose(sums[:, 0, 0], [(data + 1).sum(), data.max(), np.exp(data).sum()], rtol=5e-5)
        # Verify physical padding bytes in y were zeroed by Pack
        y_raw, _ = interpret(check_validity.stats, t, raw=True)
        expected_raw = _pad_logical_to_physical(data + 1, spec)
        np.testing.assert_array_equal(y_raw, expected_raw)

        if spec == check_validity.vector:
          expected = np.add.reduceat(data + 1, np.arange(0, len(data), 16))
          np.testing.assert_array_equal(interpret(check_validity.sliced, t)[:, 0, 0], expected)
        else:
          np.testing.assert_array_equal(interpret(check_validity.columns, t), data.max(0))
          ys, zs = interpret(check_validity.strips, t)
          np.testing.assert_array_equal(ys, np.repeat(data.sum(1)[:, None], 16, axis=1))
          np.testing.assert_array_equal(zs, data[-1, 32:] + 1)

  def test_mm_pool_integers_compare(self):
    a, b = [-(np.arange(int(np.prod(s.logical_shape)), dtype=np.float32) % 7 + 1).reshape(s.logical_shape)
            for s in (check_validity.left, check_validity.right)]
    got_mm = interpret(check_validity.mm, _poison_padded(a, check_validity.left), _poison_padded(b, check_validity.right))
    np.testing.assert_array_equal(got_mm, a @ b)

    ones = np.ones((1, 16), dtype=np.float32)
    got_pool = interpret(check_validity.pool, _poison_padded(a, check_validity.left), ones)
    np.testing.assert_array_equal(got_pool, a.max(axis=0))

    lo, hi = np.iinfo(np.int32).min, np.iinfo(np.int32).max
    for data in (
      -np.arange(1, 101, dtype=np.int32),
      np.full(100, lo, dtype=np.int32),
      np.resize(np.array([lo, -1, hi, 1], dtype=np.int32), 100),
    ):
      sums = interpret(check_validity.integers, _poison_padded(data, Row[i32, 7](valid=100)))
      np.testing.assert_array_equal(sums[:, 0, 0], [data.max(), (data + 1).sum(dtype=np.int32)])

    edge = np.resize(np.array([lo, lo + 1, -5, -1, 0, 1, 5, hi - 1, hi], dtype=np.int32), 16)
    x, y = np.meshgrid(edge, edge)
    actual, reduced = interpret(check_validity.compare, x, y)
    np.testing.assert_array_equal(actual, np.stack([np.maximum(x, y), np.minimum(x, y), (x < y).astype(np.int32)]))
    np.testing.assert_array_equal(reduced, x.max(0, keepdims=True))


class TestGdnExample(unittest.TestCase):
  def test_gdn_step_sfpu_16_cores(self):
    rng = np.random.default_rng(19)
    def normal(*shape): return rng.standard_normal(shape, dtype=np.float32)
    def tiled(x): return x.reshape(16, 4, 16, 4, 16).swapaxes(2, 3).copy()
    def vector(x): return np.repeat(x.reshape(16, 4, 16, 1), 16, axis=3)

    state = normal(16, 64, 64) / 8
    s_buf = tiled(state)
    o_buf = np.zeros((16, 4, 16, 16), dtype=np.float32)
    for _ in range(3):
      q, k, v, gates = normal(16, 64), normal(16, 64), normal(16, 64), normal(16, 1, 16)
      interpret(gdn.gdn_step_sfpu, s_buf, q.reshape(16, 4, 1, 16), k.reshape(16, 4, 1, 16), vector(v), gates, o_buf)
      qn = q / np.sqrt((q * q).sum(1, keepdims=True) + 1e-6)
      kn = k / np.sqrt((k * k).sum(1, keepdims=True) + 1e-6)
      z, a, b = gates[:, :, :3].transpose(2, 0, 1)
      state = state * np.exp(-np.exp(a) * np.logaddexp(z, 0))[:, :, None]
      delta = (v - (state * kn[:, None]).sum(2)) / (1 + np.exp(-b))
      state += delta[:, :, None] * kn[:, None]
      out = (state * qn[:, None]).sum(2)
      for name, got, want in (("state", s_buf, tiled(state)), ("output", o_buf, vector(out))):
        rel = np.linalg.norm(got - want) / np.linalg.norm(want)
        self.assertLess(rel, 1e-4, f"{name} relative L2 error {rel:.3g}")


class TestCollectivesAndOps(unittest.TestCase):
  def test_multicore_send_ring(self):
    @kernel(cores=4)
    def ring_shift(x: Tile[f32, 4]):
      y = dram.alloc(x.spec)
      src = noc.read(x[core.id])
      dst_l1 = l1.alloc(Tile[f32])
      noc.send(src, to=dst_l1, peer=core.offset(dy=1, wrap=True))
      noc.write(dst_l1, to=y[core.id])
      return y

    data = np.arange(4 * 256, dtype=np.float32).reshape(4, 16, 16)
    got = interpret(ring_shift, data)
    # core i sends to (i+1)%4, so core k receives from (k-1)%4
    np.testing.assert_array_equal(got, np.roll(data, 1, axis=0))

  def test_multicore_gather_and_l1_broadcast_and_barrier(self):
    @kernel(cores=4)
    def gather_and_bcast(x: Row[f32, 4]):
      y = dram.alloc(Row[f32, 4, 4])
      local = noc.read(x[core.id])
      gathered = l1.alloc(Row[f32, 4])
      noc.gather(local, to=gathered[core.id], root=coord(0, 0))
      noc.barrier(all_cores())
      noc.broadcast(gathered, group=all_cores())
      noc.write(gathered, to=y[core.id])
      return y

    data = np.arange(4 * 16, dtype=np.float32).reshape(4, 1, 16)
    got = interpret(gather_and_bcast, data)
    for c in range(4):
      np.testing.assert_array_equal(got[c], data)

  def test_rect_multicast(self):
    @kernel(cores=(2, 2))
    def row_mcast(x: Row[f32, 2]):
      y = dram.alloc(Row[f32, 2, 2])
      g = rect(0, core.y, 2, 1, root=coord(0, core.y))
      tile = noc.read(x[core.y], multicast=g)
      noc.write(tile, to=y[core.x, core.y])
      return y

    data = np.arange(32, dtype=np.float32).reshape(2, 1, 16)
    got = interpret(row_mcast, data)
    for cx in range(2):
      for cy in range(2):
        np.testing.assert_array_equal(got[cx, cy], data[cy])

  def test_sfpu_all_unary_and_intrinsics(self):
    @kernel(cores=1)
    def math_ops(x: Row[f32]):
      v = unpack.dst(noc.read(x))
      outs = (
        exp(v), exp_fast(v), exp2(v), exp2_fast(v), log2(abs(v) + 1.0), log(abs(v) + 1.0),
        sqrt(abs(v) + 0.5), rsqrt(abs(v) + 0.5), rsqrt_fast(abs(v) + 0.5), recip_fast(abs(v) + 0.5),
        sigmoid(v), sigmoid_fast(v), tanh(v), tanh_fast(v), silu(v), silu_fast(v), gelu(v), gelu_fast(v),
        v.trunc(), -v, arecip(abs(v) + 0.5),
      )
      y = dram.alloc(Row[f32, len(outs)])
      for i, o in enumerate(outs):
        noc.write(pack(o), to=y[i])
      return y

    x = np.linspace(-2.5, 2.5, 16, dtype=np.float32).reshape(1, 16)
    res = interpret(math_ops, x)
    ax = np.abs(x)
    np.testing.assert_allclose(res[0], np.exp(x), rtol=1e-4)
    np.testing.assert_allclose(res[1], np.exp(x), rtol=1e-4)
    np.testing.assert_allclose(res[2], np.exp2(x), rtol=1e-4)
    np.testing.assert_allclose(res[3], np.exp2(x), rtol=2e-3)
    np.testing.assert_allclose(res[4], np.log2(ax + 1.0), rtol=1e-4)
    np.testing.assert_allclose(res[5], np.log(ax + 1.0), rtol=1e-4)
    np.testing.assert_allclose(res[6], np.sqrt(ax + 0.5), rtol=1e-4)
    np.testing.assert_allclose(res[7], 1.0 / np.sqrt(ax + 0.5), rtol=1e-4)
    np.testing.assert_allclose(res[8], 1.0 / np.sqrt(ax + 0.5), rtol=5e-3)
    np.testing.assert_allclose(res[9], 1.0 / (ax + 0.5), rtol=1e-4)
    sig = 1.0 / (1.0 + np.exp(-x))
    np.testing.assert_allclose(res[10], sig, rtol=1e-4)
    np.testing.assert_allclose(res[11], sig, atol=2e-2)
    np.testing.assert_allclose(res[12], np.tanh(x), rtol=2e-4, atol=1e-4)
    np.testing.assert_allclose(res[13], np.tanh(x), atol=2e-2)
    np.testing.assert_allclose(res[14], x * sig, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(res[15], x * sig, atol=3e-2)
    k = np.sqrt(8.0 / np.pi)
    gelu_ref = x / (1.0 + np.exp(-((0.044715 * k * x * x + k) * x)))
    np.testing.assert_allclose(res[16], gelu_ref, rtol=2e-4, atol=1e-4)
    np.testing.assert_allclose(res[17], gelu_ref, atol=3e-2)
    np.testing.assert_array_equal(res[18], np.trunc(x))
    np.testing.assert_array_equal(res[19], -x)
    np.testing.assert_allclose(res[20], 1.0 / (ax + 0.5), rtol=1e-5)

  def test_sfpu_intrinsics_exexp_exman_setexp_ror8_transpose4(self):
    @kernel(cores=1)
    def bits_ops(x: Tile[f32]):
      v = unpack.dst(noc.read(x))
      e_out = dram.alloc(Tile[i32])
      m_out = dram.alloc(Tile[i32])
      s_out = dram.alloc(Tile[f32])
      r_out = dram.alloc(Tile[f32])
      t_out = dram.alloc(Tile[f32, 4])
      noc.write(pack(exexp(v)), to=e_out)
      noc.write(pack(exman(v)), to=m_out)
      noc.write(pack(setexp(v, 128)), to=s_out)
      noc.write(pack(ror8(v)), to=r_out)
      ts = transpose4(v, v + 1.0, v + 2.0, v + 3.0)
      for i, t in enumerate(ts):
        noc.write(pack(t), to=t_out[i])
      return e_out, m_out, s_out, r_out, t_out

    x = (np.arange(256, dtype=np.float32).reshape(16, 16) + 1.5)
    e, m, s, r, t = interpret(bits_ops, x)
    u = x.view(np.uint32)
    np.testing.assert_array_equal(e, ((u >> 23) & 0xFF).astype(np.int32) - 127)
    np.testing.assert_array_equal(m, ((u & 0x7FFFFF) | (1 << 23)).astype(np.int32))
    np.testing.assert_array_equal(s, ((u & 0x807FFFFF) | (128 << 23)).view(np.float32))
    # ror8 rotates even cols and odd cols independently right by 1 within 8 lanes
    exp_r = np.empty_like(x)
    exp_r[:, 0::2] = np.roll(x[:, 0::2], 1, axis=1)
    exp_r[:, 1::2] = np.roll(x[:, 1::2], 1, axis=1)
    np.testing.assert_array_equal(r, exp_r)
    # transpose4 swaps register index (0..3) and row-in-4-group (0..3)
    for k in range(4):
      for g in range(4):
        for r_in in range(4):
          np.testing.assert_array_equal(t[k, 4 * g + r_in], x[4 * g + k] + float(r_in))

  def test_pack_relu_l1_acc_int8_and_mvmul_bcast(self):
    @kernel(cores=1)
    def pack_modes(x: Tile[f32, 3], n: int):
      acc = l1.alloc(Tile[f32])
      for k in loop(n.clamp(1, 3)):
        pack(unpack.dst(noc.read(x[k])), to=acc, add=k > 0)
      y_acc = dram.alloc(Tile[f32])
      y_relu = dram.alloc(Tile[f32])
      y_min = dram.alloc(Tile[f32])
      y_max = dram.alloc(Tile[f32])
      y_i8 = dram.alloc(Tile[dtypes.i8])
      y_u8 = dram.alloc(Tile[dtypes.u8])
      noc.write(acc, to=y_acc)
      d = unpack.dst(noc.read(x[0]))
      noc.write(pack(d, relu=True), to=y_relu)
      noc.write(pack(d, relu=("min", 1.5)), to=y_min)
      noc.write(pack(d, relu=("max", 2.0)), to=y_max)
      di = d.cast(i32)
      noc.write(pack(di, dtype=dtypes.i8), to=y_i8)
      noc.write(pack(di, dtype=dtypes.u8), to=y_u8)
      return y_acc, y_relu, y_min, y_max, y_i8, y_u8

    x = (np.arange(3 * 256, dtype=np.float32).reshape(3, 16, 16) - 100.0) / 10.0
    x[0, 0, :4] = [-500.0, -2.0, 1.0, 500.0]
    y_acc, y_relu, y_min, y_max, y_i8, y_u8 = interpret(pack_modes, x, 3)
    np.testing.assert_allclose(y_acc, x.sum(axis=0), rtol=1e-5)
    np.testing.assert_array_equal(y_relu, np.maximum(x[0], 0.0))
    np.testing.assert_array_equal(y_min, np.where(x[0] < 1.5, 0.0, x[0]))
    np.testing.assert_array_equal(y_max, np.where(x[0] <= 0.0, 0.0, np.minimum(x[0], 2.0)))
    np.testing.assert_array_equal(y_i8, np.clip(np.trunc(x[0]), -127, 127).astype(np.int8))
    np.testing.assert_array_equal(y_u8, np.clip(np.trunc(x[0]), 0, 255).astype(np.uint8))

  def test_scalar_indirection_and_zero_trip_loop(self):
    @kernel(cores=1)
    def gather_idx(table: Tile[f32, 4], idx: Row[i32], n: int):
      out = dram.alloc(Tile[f32])
      ix = noc.read(idx)
      acc = dst.alloc(Tile[f32], 5.0)
      for _ in loop(n.clamp(0, 4)):
        acc += unpack.dst(noc.read(table[scalar(ix.elem[0], clamp=(0, 3))]))
      noc.write(pack(acc), to=out)
      return out

    table = np.arange(4 * 256, dtype=np.float32).reshape(4, 16, 16)
    idx = np.zeros((1, 16), dtype=np.int32)
    idx[0, 0] = 2
    # 0-trip loop keeps initial fill 5.0
    np.testing.assert_array_equal(interpret(gather_idx, table, idx, 0), np.full((16, 16), 5.0, dtype=np.float32))
    # 2-trip loop adds table[2] twice
    np.testing.assert_array_equal(interpret(gather_idx, table, idx, 2), 5.0 + 2 * table[2])

  def test_sfpmacro_with_spec_and_lowered_ir_equivalence(self):
    # Verify interpreter executes both Choreography IR and Layer 2 lowered IR (including ZeroDst & SfpMacro)
    @kernel(cores=1)
    def fused(x: Tile[f32], y: Tile[f32]):
      out = dram.alloc(Tile[f32])
      acc = dst.alloc(Tile[f32], 0.0)
      fpu.mvmul(acc, unpack.b(noc.read(x)), unpack.a(noc.read(y)))
      acc.set(tanh_fast(acc))
      noc.write(pack(acc), to=out)
      return out

    x = (np.arange(256, dtype=np.float32).reshape(16, 16) - 128.0) / 100.0
    y = np.eye(16, dtype=np.float32)
    ir = fused.trace()
    lowered = lower_kernel(ir)
    res_l1 = interpret_ir(ir, {ir.params[0]: x, ir.params[1]: y})[ir.outputs[0]]
    res_l2 = interpret_ir(ir, {ir.params[0]: x, ir.params[1]: y}, body=lowered.lowered.body, strict_zeroacc=True)[ir.outputs[0]]
    np.testing.assert_allclose(res_l1, res_l2, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(res_l1, np.tanh(x @ y), atol=2e-2)

    # Explicit SfpMacro node created via sfpu_macro_for
    from tinybh.dtype import AddrSpace
    p_in = Buf(1, AddrSpace.GLOBAL, f32, (16, 16), "x", slot=0)
    p_out = Buf(2, AddrSpace.GLOBAL, f32, (16, 16), "y", slot=1, output=True)
    l1_b = Buf(3, AddrSpace.LOCAL, f32, (16, 16), "s")
    d_b = Buf(4, AddrSpace.REG, f32, (16, 16), "d")
    mac = sfpu_macro_for("tanh_fast", d_b.view())
    self.assertIsNotNone(mac)
    k = Kernel("macro_test", (p_in, p_out), 1, (
      Copy(l1_b.view(), p_in.view()),
      Unpack(0, l1_b.view(), d_b.view()),
      mac,
      Pack(l1_b.view(), d_b.view()),
      Copy(p_out.view(), l1_b.view()),
    ), (l1_b, d_b, p_out), (p_out,))
    got_mac = interpret_ir(k, {p_in: x})[p_out]
    np.testing.assert_allclose(got_mac, np.tanh(x), atol=2e-2)

  def test_atomic_and_link(self):
    from tinybh.dtype import AddrSpace
    p_in = Buf(1, AddrSpace.GLOBAL, i32, (1, 16), "x", slot=0)
    p_out = Buf(2, AddrSpace.GLOBAL, i32, (1, 16), "y", slot=1, output=True)
    a_l1 = Buf(3, AddrSpace.LOCAL, i32, (1, 16), "a")
    b_l1 = Buf(4, AddrSpace.LOCAL, i32, (1, 16), "b")
    k = Kernel("atomic_test", (p_in, p_out), 1, (
      Copy(a_l1.view(), p_in.view()),
      Copy(b_l1.view(), p_in.view()),
      Copy(a_l1.view()[0, 0], b_l1.view()[0, 0], Atomic("add")),
      Copy(p_out.view(), a_l1.view()),
    ), (a_l1, b_l1, p_out), (p_out,))
    inp = np.arange(16, dtype=np.int32).reshape(1, 16) + 7
    out = interpret_ir(k, {p_in: inp})[p_out]
    expected = inp.copy()
    expected[0, 0] *= 2
    np.testing.assert_array_equal(out, expected)

    @kernel(cores=2)
    def link_test(x: Row[f32, 2]):
      y = dram.alloc(x.spec)
      peer = l1.alloc(Row[f32])
      noc.send(noc.read(x[core.id]), to=peer, peer=core.remote(device=1))
      noc.write(peer, to=y[core.id])
      return y

    data = np.arange(32, dtype=np.float32).reshape(2, 1, 16)
    with self.assertRaises(NotImplementedError):
      interpret(link_test, data)
    got = interpret(link_test, data, link_fn=lambda dev, payloads: {c: arr * 10.0 for c, arr in payloads.items()})
    np.testing.assert_array_equal(got, data * 10.0)

  def test_mvmul_bcast_multitile_elw_bcast_stoch_round_and_bitwise(self):
    @kernel(cores=1)
    def extra_ops(a: Tile[f32, 2], b: Tile[f32, 2], row_b: Row[f32], iv: Tile[i32]):
      la, lb, lr = noc.read(a), noc.read(b), noc.read(row_b)
      # 2x2 multi-tile mvmul: (2,16,16) @ (2,16,16) -> 4 faces
      acc = dst.alloc(Tile[f32, 2, 2])
      fpu.mvmul(acc, unpack.b(lb), unpack.a(la))
      out_mm = dram.alloc(Tile[f32, 2, 2])
      noc.write(pack(acc), to=out_mm)

      # mvmul with single-row SrcB broadcast
      acc_r = dst.alloc(Row[f32])
      fpu.mvmul(acc_r, unpack.b(lr), unpack.a(la[0]), bcast=True)
      out_rb = dram.alloc(Row[f32])
      noc.write(pack(acc_r), to=out_rb)

      # Elw with Broadcast.ROW, COLUMN, SCALAR
      out_elw = dram.alloc(Tile[f32, 3])
      for idx, (bc, src_b) in enumerate(((Broadcast.ROW, lr), (Broadcast.COLUMN, lb[0]), (Broadcast.SCALAR, lr))):
        d = dst.alloc(Tile[f32], fill=None)
        fpu.elwadd(d, unpack.a(la[0]), unpack.b(src_b), bcast=bc)
        noc.write(pack(d), to=out_elw[idx])

      # stoch_round + pack fill=-inf + integer bitwise ops
      out_sr = dram.alloc(Tile[bf16])
      noc.write(pack(unpack.dst(la[0]).stoch_round(bf16), dtype=bf16), to=out_sr)
      out_neginf = dram.alloc(Tile[f32])
      noc.write(pack(unpack.dst(la[0]), mask=(4, 8), fill=-float("inf")), to=out_neginf)

      di = unpack.dst(noc.read(iv))
      out_bits = dram.alloc(Tile[i32])
      noc.write(pack((((di & 0xF0) | 0x05) ^ 0x0F) + ((~di) >> 2) + ((di & 7) << 1)), to=out_bits)
      return out_mm, out_rb, out_elw, out_sr, out_neginf, out_bits

    rng = np.random.default_rng(7)
    a = rng.integers(-4, 5, size=(2, 16, 16)).astype(np.float32)
    b = rng.integers(-4, 5, size=(2, 16, 16)).astype(np.float32)
    rb = rng.integers(-4, 5, size=(1, 16)).astype(np.float32)
    iv = rng.integers(-100, 100, size=(16, 16), dtype=np.int32)

    out_mm, out_rb, out_elw, out_sr, out_neginf, out_bits = interpret(extra_ops, a, b, rb, iv)
    for bi in range(2):
      for ai in range(2):
        np.testing.assert_array_equal(out_mm[bi, ai], b[bi] @ a[ai])
    np.testing.assert_array_equal(out_rb, rb @ a[0])
    np.testing.assert_array_equal(out_elw[0], a[0] + rb)
    np.testing.assert_array_equal(out_elw[1], a[0] + b[0, :, :1])
    np.testing.assert_array_equal(out_elw[2], a[0] + rb[0, 0])
    from interp import f32_to_bf16
    np.testing.assert_array_equal(out_sr, f32_to_bf16(a[0]))
    exp_neginf = a[0].copy()
    exp_neginf[4:, :] = -np.inf
    exp_neginf[:, 8:] = -np.inf
    np.testing.assert_array_equal(out_neginf, exp_neginf)
    exp_bits = ((((iv & 0xF0) | 0x05) ^ 0x0F) + ((~iv) >> 2) + ((iv & 7) << 1)).astype(np.int32)
    np.testing.assert_array_equal(out_bits, exp_bits)


class TestPoisonDetection(unittest.TestCase):
  def test_uninit_l1_read_raises(self):
    @kernel(cores=1)
    def bad_l1():
      s = l1.alloc(Tile[f32])
      y = dram.alloc(Tile[f32])
      noc.write(s, to=y)
      return y
    with self.assertRaises(PoisonReadError):
      interpret(bad_l1)

  def test_uninit_int_l1_read_raises(self):
    @kernel(cores=1)
    def bad_int_l1():
      s = l1.alloc(Row[i32])
      y = dram.alloc(Row[i32])
      noc.write(s, to=y)
      return y
    with self.assertRaises(PoisonReadError):
      interpret(bad_int_l1)

  def test_uninit_dst_read_raises(self):
    @kernel(cores=1)
    def bad_dst():
      d = dst.alloc(Tile[f32], fill=None)
      y = dram.alloc(Tile[f32])
      noc.write(pack(d), to=y)
      return y
    with self.assertRaises(PoisonReadError):
      interpret(bad_dst)

  def test_incomplete_dram_output_raises(self):
    @kernel(cores=1)
    def partial_out(x: Tile[f32]):
      y = dram.alloc(Tile[f32, 2])
      noc.write(noc.read(x), to=y[0])
      return y
    with self.assertRaises(PoisonReadError):
      interpret(partial_out, np.ones((16, 16), dtype=np.float32))

  def test_loop_local_reset_catches_uninit_on_second_iter(self):
    @kernel(cores=1)
    def bad_loop(x: Tile[f32]):
      y = dram.alloc(Tile[f32, 2])
      for i in loop(2):
        s = l1.alloc(Tile[f32])
        with on(i == 0):
          noc.read(x, to=s)
        noc.write(s, to=y[i])
      return y
    with self.assertRaises(PoisonReadError):
      interpret(bad_loop, np.ones((16, 16), dtype=np.float32))

  def test_strict_zeroacc_catches_sfpu_reading_zerodst(self):
    from tinybh.dtype import AddrSpace
    p_out = Buf(1, AddrSpace.GLOBAL, f32, (16, 16), "y", slot=0, output=True)
    l1_b = Buf(2, AddrSpace.LOCAL, f32, (16, 16), "s")
    d_b = Buf(3, AddrSpace.REG, f32, (16, 16), "d")
    k = Kernel("zeroacc_sfpu", (p_out,), 1, (
      ZeroDst(d_b.view()),
      Sfpu(d_b.view(), LParam(0, f32) + LConst(1.0, f32), (d_b.view(),)),
      Pack(l1_b.view(), d_b.view()),
      Copy(p_out.view(), l1_b.view()),
    ), (l1_b, d_b, p_out), (p_out,))
    with self.assertRaises(ZeroAccSfpuError):
      interpret_ir(k, {}, strict_zeroacc=True)


if __name__ == "__main__":
  unittest.main()
