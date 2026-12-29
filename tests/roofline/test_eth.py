"""Distributed 2-card Ethernet DRAM copy, PCIe ring copy, and FW_EXCHANGE rooflines."""
from __future__ import annotations

import random
from statistics import median

import numpy as np

import tinybh as bh
from tinybh import dtypes
from tinybh.compiler.ir import MATH, NCRISC
from tinybh.runtime import Queue, abi
from tinybh.runtime.abi import WALL_CLOCK_HZ
from .harness import ETH_LINK_GBPS, O, bw, hw, tx


@hw
def test_distributed(cluster):
  c0, c1 = cluster.cards[:2]
  nw = len(c0.workers)
  links = cluster.links.get((c0, c1), [])
  assert len(links) > 0, "expected trained Ethernet links between cards 0 and 1"

  sz = 32 << 20
  s0, d0, s1, d1 = c0.alloc_dram(sz), c0.alloc_dram(sz), c1.alloc_dram(sz), c1.alloc_dram(sz)
  try:
    p0 = random.Random(101).randbytes(sz)
    p1 = random.Random(202).randbytes(sz)
    c0.copy_host(True, s0.addr, p0)
    c1.copy_host(True, s1.addr, p1)
    for name, ml, bidir, min_gbps in (
      ("ETH DRAM 1-link unidir", 1, False, 45.0),
      ("ETH DRAM 2-link unidir", 2, False, 90.0),
      ("ETH DRAM 2-link bidir", 2, True, 180.0),
    ):
      if len(links) < ml: continue
      peak = ETH_LINK_GBPS * ml * (2 if bidir else 1)
      g = Queue(cluster)
      g.copy(d1, s0, via="eth", max_links=ml, timed=True)
      if bidir: g.copy(d0, s1, via="eth", max_links=ml, timed=True)
      bw(name, "0+1", g.compile(), sz * (2 if bidir else 1), peak, min_gbps, samples=7)
      out1 = bytearray(sz)
      c1.copy_host(False, d1.addr, out1)
      assert out1 == p0
      if bidir:
        out0 = bytearray(sz)
        c0.copy_host(False, d0.addr, out0)
        assert out0 == p1

    n_pcie = 2**20 + 64
    g = Queue(cluster)
    g.copy(d1.view(0, n_pcie), s0.view(0, n_pcie), via="pcie")
    g.compile().run(wait=True)
    out_p = bytearray(n_pcie)
    c1.copy_host(False, d1.addr, out_p)
    assert out_p == p0[:n_pcie]
  finally:
    for m in (s0, d0, s1, d1): m.free()

  @bh.kernel(cores=nw)
  def eth_exchange(g, x, *, trips):
    for _ in g.loop(trips): x.exchange()
    return x.exchange()

  check_ws = sorted({0, nw // 2, nw - 1})
  n_links = min(len(links), 2)
  peak_bidir = ETH_LINK_GBPS * n_links * 2
  for faces, hi, lo, min_gbps in ((4, 32, 8, 50.0), (64, 16, 4, 150.0)):
    f_idx = np.arange(faces, dtype=np.float32)[None, :, None, None] * 0.01
    p0_np = np.arange(nw, dtype=np.float32)[:, None, None, None] + f_idx + np.zeros((1, 1, 16, 16), np.float32)
    p1_np = 1000.0 + p0_np
    e0 = bh.Buffer.shard_l1(p0_np, c0, layout=bh.TILED)
    e1 = bh.Buffer.shard_l1(p1_np, c1, layout=bh.TILED)
    try:
      def sample(n):
        g = Queue(cluster)
        y0 = eth_exchange.specialize(trips=n).enqueue(g, e0, timed=True)
        y1 = eth_exchange.specialize(trips=n).enqueue(g, e1, timed=True)
        cg = g.compile()
        cg.run(wait=True)
        ts = [max(t for _, t in cg.timings_us()) for _ in range(7) if cg.run(wait=True) is None]
        try:
          for w in check_ws:
            np.testing.assert_array_equal(y0.numpy(worker=w, raw=True), p1_np[w])
            np.testing.assert_array_equal(y1.numpy(worker=w, raw=True), p0_np[w])
        finally: y0.free(); y1.free()
        return median(ts)
      dt = sample(hi) - sample(lo)
    finally:
      e0.free(); e1.free()
    gbps = (2 * (hi - lo) * nw * faces * 1024) / (dt * 1e3)
    print(f"0+1      bandwidth ETH exch {faces * 1024:5d}B/w bidir       {gbps:6.1f} GB/s vs {peak_bidir:5.1f} hw "
          f"({gbps / peak_bidir:5.1%} of hw, {dt / (hi - lo):6.1f} us/exch, min {min_gbps:.0f} GB/s)", flush=True)
    assert gbps >= min_gbps

  # 4. Ethernet exchange overlapped with local FPU matmul compute on all workers.
  @bh.kernel(cores=nw)
  def eth_overlap_mma(g, x, a, b, *, trips):
    for _, s in g.loop(trips, carry=dict(acc=bh.zeros((4, 4, 16, 16)))):
      x.exchange()
      for _, inner in g.loop(8, carry=dict(acc=s.acc)):
        inner.next(acc=inner.acc + a.matmul(b, fidelity=3))
      s.next(acc=inner.acc)
    return x.exchange(), s.acc.pack()

  rng = np.random.default_rng(303)
  a_np = rng.integers(-1, 2, (4, 16, 16)).astype(np.float32)
  b_np = rng.integers(-1, 2, (4, 16, 16)).astype(np.float32)
  prod_ref = np.einsum("mik,nkj->mnij", a_np, b_np)
  p0_ov = np.arange(nw, dtype=np.float32)[:, None, None, None] + np.zeros((1, 4, 16, 16), np.float32)
  p1_ov = 500.0 + p0_ov
  e0, e1 = bh.Buffer.shard_l1(p0_ov, c0, layout=bh.TILED), bh.Buffer.shard_l1(p1_ov, c1, layout=bh.TILED)
  a0, b0 = (bh.Buffer.from_numpy(m, dtypes.bf16, device=c0, layout=bh.TILED, l1=True) for m in (a_np, b_np))
  a1, b1 = (bh.Buffer.from_numpy(m, dtypes.bf16, device=c1, layout=bh.TILED, l1=True) for m in (a_np, b_np))
  try:
    def sample_ov(n):
      g = Queue(cluster)
      y0 = eth_overlap_mma.specialize(trips=n).enqueue(g, e0, a0, b0, timed=True)
      y1 = eth_overlap_mma.specialize(trips=n).enqueue(g, e1, a1, b1, timed=True)
      cg = g.compile()
      cg.run(wait=True)
      ts = [max(t for _, t in cg.timings_us()) for _ in range(7) if cg.run(wait=True) is None]
      try:
        for w in check_ws:
          np.testing.assert_array_equal(y0[0].numpy(worker=w, raw=True), p1_ov[w])
          np.testing.assert_array_equal(y1[0].numpy(worker=w, raw=True), p0_ov[w])
          np.testing.assert_allclose(y0[1].numpy(worker=w, raw=True), prod_ref * (8 * n), rtol=1e-4, atol=1e-3)
          np.testing.assert_allclose(y1[1].numpy(worker=w, raw=True), prod_ref * (8 * n), rtol=1e-4, atol=1e-3)
      finally:
        for b in (*y0, *y1): b.free()
      return median(ts)
    dt_ov = sample_ov(32) - sample_ov(8)
    cyc_per = dt_ov * WALL_CLOCK_HZ / 24
    # 8x 4x4 HiFi3 matmul = 8*96 = 768 cyc math vs 4 KiB/worker Ethernet swap (~8 us -> ~10,800 cyc).
    eth_floor = (2 * nw * 4 * 1024) / (peak_bidir * 1e3) * WALL_CLOCK_HZ
    floor_ov = max(768.0, eth_floor)
    print(f"0+1      overlap   ETH 4K + 8xMMA HiFi3         {cyc_per:8.1f} cyc vs {floor_ov:8.1f} hw "
          f"({floor_ov / cyc_per:5.1%} of hw)", flush=True)
    assert cyc_per >= floor_ov * 0.90 and cyc_per <= 32000.0
  finally:
    for b in (e0, e1, a0, b0, a1, b1): b.free()


# ---- Offline Ethernet overlap codegen check ----

def test_eth_overlap_codegen():
  @bh.kernel(cores=140)
  def eth_mma(g, x, a, b):
    for _, s in g.loop(8, carry=dict(acc=bh.zeros((4, 4, 16, 16)))):
      x.exchange()
      for _, inner in g.loop(8, carry=dict(acc=s.acc)):
        inner.next(acc=inner.acc + a.matmul(b, fidelity=3))
      s.next(acc=inner.acc)
    return x.exchange(), s.acc.pack()
  p = eth_mma.lower(bh.Buffer((4, 16, 16), dtypes.f32, l1=True),
                    bh.Buffer((4, 16, 16), dtypes.bf16, l1=True),
                    bh.Buffer((4, 16, 16), dtypes.bf16, l1=True))
  assert any(i.op == "call" and i.imm == abi.FW_EXCHANGE for i in p.assembly[NCRISC])
  assert any(w.op == O.MVMUL for w in tx(p.assembly[MATH]))
