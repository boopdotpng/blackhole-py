"""End-to-end tests for the `extra/ttsim` (`libttsim.so`) backend.

Run with:
  TTSIM=/path/to/libttsim.so python3 -m unittest extra/ttsim/test_ttsim.py
"""
from __future__ import annotations
import math, os, unittest
import ml_dtypes, numpy as np
import tinybh as bh
from tinybh import dtypes
from extra.bfp import pack_bfp8


@unittest.skipUnless(os.getenv("TTSIM"), "set TTSIM=/path/to/libttsim.so to run")
class TestTTSim(unittest.TestCase):
  def test_mlp_bf16_multicore(self):
    rng = np.random.default_rng(42)

    @bh.kernel(cores=4)
    def mlp(g, a, b, bias):
      out = g.dram((a.shape[0], b.shape[1]), dtypes.bf16)
      a_f, b_f = a.view(2, 2, 16, 16), b.view(2, 2, 16, 16)
      bias_f, out_f = bias.view(2, 16, 16), out.view(2, 2, 16, 16)
      for r, c in g.shard(2, 2):
        for k, s in g.loop(2, carry=dict(acc=bh.zeros((16, 16)))):
          s.next(acc=s.acc + (a_f[r, k].read() @ b_f[k, c].read()))
        out_f[r, c] = (s.acc + bias_f[c].read()).silu()
      return out

    A = rng.normal(0, 0.5, (32, 32)).astype(np.float32)
    B = rng.normal(0, 0.5, (32, 32)).astype(np.float32)
    bias = rng.normal(0, 0.1, (16, 32)).astype(np.float32)
    out = mlp(bh.Buffer.from_numpy(A, dtypes.bf16, tilize=True),
              bh.Buffer.from_numpy(B, dtypes.bf16, tilize=True),
              bh.Buffer.from_numpy(bias, dtypes.f32, tilize=True)).numpy().view(ml_dtypes.bfloat16).astype(np.float32)
    ref = A @ B + np.tile(bias, (2, 1))
    ref = ref / (1.0 + np.exp(-ref))
    self.assertLess(np.max(np.abs(out - ref)), 0.05)

  def test_sfpu_transcendentals_and_reduction(self):
    rng = np.random.default_rng(1)

    @bh.kernel(cores=2)
    def sfpu_ops(g, x):
      out = g.dram(x)
      for i in g.shard(x.shape[0]):
        v = x[i].read()
        u = v.gelu() + v.tanh() + (v * v + 1.0).rsqrt()
        out[i] = u - u.max(over=bh.cols)
      return out

    X = rng.normal(0, 1.0, (4, 16, 16)).astype(np.float32)
    out = sfpu_ops(bh.Buffer.from_numpy(X, dtypes.f32, tilize=True)).numpy()
    gelu = 0.5 * X * (1.0 + np.vectorize(math.erf)(X / math.sqrt(2.0)))
    u = gelu + np.tanh(X) + 1.0 / np.sqrt(X * X + 1.0)
    ref = u - u.max(axis=-1, keepdims=True)
    self.assertLess(np.max(np.abs(out - ref)), 1e-3)

  def test_collectives_nonrect_mcast_gather_channel_barrier(self):
    rng = np.random.default_rng(7)

    # Non-rectangular mcast(to=g.core.all) with 12 cores (1 full col + 2 rows).
    @bh.kernel(cores=12)
    def mcast12(g, x, s):
      out = g.dram(x)
      sv = s.read().mcast(to=g.core.all)
      for i in g.shard(x.shape[0]): out[i] = x[i].read() + sv
      return out

    X12 = rng.normal(0, 1.0, (12, 16, 16)).astype(np.float32)
    S1 = rng.normal(0, 1.0, (16, 16)).astype(np.float32)
    np.testing.assert_allclose(mcast12(bh.Buffer.from_numpy(X12, dtypes.f32, tilize=True),
                                       bh.Buffer.from_numpy(S1, dtypes.f32, tilize=True)).numpy(), X12 + S1, atol=1e-5)

    # Gather + channel + barrier/remote_read
    X4 = X12[:4]

    @bh.kernel(cores=4)
    def gather_k(g, x):
      out = g.dram(x)
      buf = x[g.core.id].read().gather(root=(0, 0), at=g.core.id, count=4)
      with g.when(g.core.id == 0):
        for i in range(4): out[i] = buf[i] * 2.0
      return out

    np.testing.assert_allclose(gather_k(bh.Buffer.from_numpy(X4, dtypes.f32, tilize=True)).numpy(), X4 * 2.0, atol=1e-5)

    @bh.kernel(cores=4)
    def chan_k(g, x):
      out = g.dram((3, 16, 16), dtypes.f32)
      ch = g.channel((16, 16), dtypes.f32, depth=2, src=0, dst=g.core[1:4])
      with g.role(0):
        for i in range(3): ch.push(x[i].read(), to=i + 1)
      with g.role(g.core[1:4]) as rank:
        out[rank] = ch.pop(from_=0) + 1.0
      return out

    np.testing.assert_allclose(chan_k(bh.Buffer.from_numpy(X4[:3], dtypes.f32, tilize=True)).numpy(), X4[:3] + 1.0, atol=1e-5)

    @bh.kernel(cores=4)
    def bar_k(g, x):
      out = g.dram(x)
      s = g.l1((16, 16), dtypes.f32, shared=True)
      s[...] = x[g.core.id].read()
      g.barrier(g.core.all)
      out[g.core.id] = s.remote_read((g.core.id + 1) % 4)
      return out

    np.testing.assert_allclose(bar_k(bh.Buffer.from_numpy(X4, dtypes.f32, tilize=True)).numpy(), np.roll(X4, -1, axis=0), atol=1e-5)

  def test_bfp8_pack_acc_sort_rope_row_major(self):
    rng = np.random.default_rng(11)

    @bh.kernel(cores=2)
    def mm_bfp8(g, a, b):
      out = g.dram((32, 16), dtypes.f32)
      a_f, b_f, out_f = a.view(2, 2, 16, 16), b.view(2, 16, 16), out.view(2, 16, 16)
      for r in g.shard(2):
        acc = bh.zeros((16, 16))
        for k in range(2): acc = acc + (a_f[r, k].read() @ b_f[k].read())
        out_f[r] = acc
      return out

    A8 = rng.normal(0, 0.5, (32, 32)).astype(np.float32)
    B8 = rng.normal(0, 0.5, (32, 16)).astype(np.float32)
    o8 = mm_bfp8(bh.Buffer.from_numpy(pack_bfp8(A8, tilize=True), dtypes.bfp8, layout=bh.TILED),
                 bh.Buffer.from_numpy(pack_bfp8(B8, tilize=True), dtypes.bfp8, layout=bh.TILED)).numpy()
    self.assertLess(np.max(np.abs(o8 - (A8 @ B8))), 0.05)

    X4 = rng.normal(0, 1.0, (4, 16, 16)).astype(np.float32)

    @bh.kernel(cores=1)
    def acc_and_sort(g, x):
      acc = g.l1((16, 16), dtypes.f32)
      for i in g.loop(4): acc[...] += x[i].read()
      out = g.dram((16, 16), dtypes.f32)
      out[...] = acc.sort()
      return out

    np.testing.assert_allclose(acc_and_sort(bh.Buffer.from_numpy(X4, dtypes.f32, tilize=True)).numpy(),
                               np.sort(X4.sum(axis=0), axis=-1), atol=1e-4)

    @bh.kernel(cores=1)
    def rope_rm(g, x, cos, sin):
      out = g.dram((16, 16), dtypes.f32, layout=bh.ROW_MAJOR)
      out[...] = x.read().rope(cos.read(), sin.read()).pack(layout=bh.ROW_MAJOR)
      return out

    rx = rng.normal(0, 1.0, (16, 16)).astype(np.float32)
    theta = rng.uniform(-1, 1, (16, 8)).astype(np.float32)
    c, s = np.repeat(np.cos(theta), 2, axis=-1), np.repeat(np.sin(theta), 2, axis=-1)
    ref = np.empty_like(rx)
    ref[:, 0::2] = rx[:, 0::2] * np.cos(theta) - rx[:, 1::2] * np.sin(theta)
    ref[:, 1::2] = rx[:, 0::2] * np.sin(theta) + rx[:, 1::2] * np.cos(theta)
    np.testing.assert_allclose(rope_rm(bh.Buffer.from_numpy(rx, dtypes.f32, tilize=True),
                                       bh.Buffer.from_numpy(c, dtypes.f32, tilize=True),
                                       bh.Buffer.from_numpy(s, dtypes.f32, tilize=True)).numpy(), ref, atol=1e-5)

  def test_jit_variable_l1_and_streaming_queue_copy(self):
    rng = np.random.default_rng(13)
    T = rng.normal(0, 1.0, (4, 16, 16)).astype(np.float32)

    @bh.kernel(cores=2)
    def pick(g, table, w):
      p = g.param("pos", 0, table.shape[0])
      out = g.dram((16, 16), dtypes.f32)
      with g.when(g.core.id == 0): out[...] = table[p].read() + w
      return out

    @bh.jit
    def run_pick(t, w, p): return pick(t, w, pos=p)

    tbuf = bh.Buffer.from_numpy(T, dtypes.f32, tilize=True)
    w_l1 = bh.Buffer.from_numpy(T[0], dtypes.f32, tilize=True, cores=2)
    pos = bh.Variable("pos", 0, 3)
    for i in (0, 2, 3):
      np.testing.assert_allclose(run_pick(tbuf, w_l1, pos.bind(i)).numpy(), T[i] + T[0], atol=1e-5)
    w_l1.free()

    # >1 MiB streaming H2D -> D2D -> D2H via Queue.copy
    big = rng.normal(0, 1.0, (1500, 16, 16)).astype(np.float32)
    b1, b2, out_raw = bh.Buffer.empty(big.shape, dtypes.f32), bh.Buffer.empty(big.shape, dtypes.f32), np.empty_like(big)
    q = bh.Queue()
    q.copy(b1.mem, memoryview(big.tobytes()))
    q.copy(b2.mem, b1.mem)
    q.copy(memoryview(out_raw).cast("B"), b2.mem)
    q.run()
    np.testing.assert_array_equal(out_raw, big)

  def test_gdn_64_cores(self):
    from examples import gdn
    gdn.check()


if __name__ == "__main__":
  unittest.main()
