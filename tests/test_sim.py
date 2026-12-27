import unittest
from unittest.mock import patch

import tinybh as bh
from tinybh import dtypes
from tests.kernels import PRODUCTS, activate, activation_args, two_products
from tinybh.sim import rank, simulate


@bh.kernel
def read(g, x, *, n):
  stride = g.param("stride", 0, 129)
  start = g.core.id * stride
  return x[start:start+n].read()[:1].pack()


class TestSim(unittest.TestCase):
  def test_stages(self):
    p = two_products.lower(*PRODUCTS, to="trace")
    with patch("tinybh.compiler.emit.emit", side_effect=AssertionError("unexpected assembly")):
      r = simulate(p)
    self.assertEqual(r, simulate(p.lower()))
    self.assertEqual((r.bytes_read, r.bytes_written), (32768, 512))
    self.assertEqual(r.workers[0].ops["FPU"], 16)
    self.assertEqual([t.calls for t in r.transfers], [8, 8, 1])
    self.assertGreater(r.scratch, 0)

  def test_shard(self):
    for n in (2, 11):
      r = simulate(activate.lower(*activation_args(n), to="select"))
      self.assertEqual(r.bytes_read, 4096 + 512*n)
      self.assertEqual(r.bytes_written, 512*n)
      for i, w in enumerate(r.workers):
        self.assertEqual(w.ops["PACK"], n//4 + (i < n%4))
        self.assertEqual(w.read, w.write + 1024)
        self.assertEqual(w.math > 0, bool(w.write))

  def test_runtime_and_bank_swizzle(self):
    p = read.specialize(n=4).lower(bh.Buffer((138*128, 16, 16), dtypes.f32), stride=0, to="place")
    with self.assertRaises(ValueError):
      simulate(p)
    with self.assertRaises(ValueError):
      simulate(p, params={"stride": 129})
    shared = simulate(p, params={"stride": 0})
    separate = simulate(p, params={"stride": 128})
    self.assertEqual(shared.bytes_read, separate.bytes_read)
    self.assertEqual(shared.transfers[0].duplicate_bytes, 137*4096)
    self.assertEqual(shared.transfers[0].banks, (138*4096,) + (0,)*7)
    self.assertIsNone(shared.transfers[0].worker_cycles)
    self.assertEqual(separate.transfers[0].duplicate_bytes, 0)
    self.assertEqual(sum(separate.transfers[0].banks), 138*4096)
    self.assertLess(max(separate.transfers[0].banks), 20*4096)
    self.assertEqual(rank({"s": shared, "a": separate, "b": separate}), [("a", "b"), ("s",)])

  def test_dense(self):
    for n, expected in ((128, (6789, 37446.5, 58454)), (6, (1540, 2864.5, 3931)), (1, None)):
      p = read.specialize(n=n).lower(bh.Buffer((138*128, 16, 16), dtypes.f32), stride=n, to="place")
      r = simulate(p, params={"stride": n})
      self.assertEqual(r.transfers[0].worker_cycles, expected)
      self.assertEqual(r.bytes_read, 138*n*1024)

  def test_pitched_and_crossing(self):
    @bh.kernel(cores=1)
    def pitched(g, x):
      return x[:, :2].read()[0].pack()
    p = pitched.lower(bh.Buffer((2, 8, 16, 16), dtypes.f32), to="place")
    r = simulate(p, bases={p.inputs[0].id: 3072})
    self.assertEqual(r.transfers[0].banks, (1024,)*4 + (0,)*4)
    self.assertEqual(r.bytes_read, 4096)

  def test_control_and_zero_trips(self):
    @bh.kernel(cores=4)
    def branch(g, x):
      acc = g.l1((16, 16))
      acc[...] = bh.zeros(acc.shape)
      for j in g.loop(g.core.id):
        with g.when(j == 0): acc[...] = acc + x[0].read()
        with g.otherwise(): acc[...] = acc + x[j].read()
      return acc
    r = simulate(branch.lower(bh.Buffer((4, 16, 16), dtypes.f32), to="place"))
    self.assertEqual([w.read for w in r.workers], [0, 1024, 2048, 3072])
    self.assertEqual([t.calls for t in r.transfers], [3, 3])

  def test_compute_only(self):
    @bh.kernel(cores=1)
    def local(g, x, *, trips):
      for _, s in g.loop(trips, carry=dict(v=x)): s.next(v=-s.v)
      return s.v.pack()
    x = bh.l1((1, 16, 16), dtypes.f32)
    a, b = (simulate(local.specialize(trips=n).lower(x, to="place")) for n in (1, 1000000))
    self.assertEqual(b.workers[0].ops["SFPU"], 1000000)
    self.assertEqual(b.workers[0].math, a.workers[0].math*1000000)
    self.assertEqual(b.transfers, ())
    self.assertEqual(b.scratch, 0)

  def test_multicast(self):
    @bh.kernel
    def row(g, x, *, spread):
      w = (g.core.y < 8).where(14, 13)
      group = bh.rect(0, g.core.y, w, 1, root=(g.core.y if spread else 0, g.core.y))
      return x[g.core.y].multicast(to=group)[:1].pack()
    x = bh.Buffer((10, 128, 16, 16), dtypes.f32)
    fixed, spread = (simulate(row.specialize(spread=s).lower(x, to="place")) for s in (False, True))
    for r in (fixed, spread):
      self.assertEqual(r.bytes_read, 10*131072)
      self.assertEqual(r.transfers[0].calls, 10)
      self.assertEqual(r.transfers[0].delivered, 128*131072)
    self.assertLess(spread.score, fixed.score)

  def test_collectives(self):
    @bh.kernel(cores=4)
    def peers(g, x):
      a = x.send(to=(0, g.core.y ^ 1))
      return a.gather(root=(0, 0), at=g.core.id, count=4)
    r = simulate(peers.lower(bh.l1((1, 16, 16), dtypes.f32), to="place"))
    self.assertEqual(r.bytes_read + r.bytes_written, 0)
    self.assertEqual([(t.kind, t.payload) for t in r.transfers], [("send", 4096), ("gather", 4096)])

  def test_dynamic_address(self):
    @bh.kernel(cores=1)
    def indirect(g, x, ids):
      j = ids.scalar(0).clamp(0, 7)
      return x[j].read().pack()
    with self.assertRaisesRegex(ValueError, "L1-dependent"):
      simulate(indirect.lower(bh.Buffer((8, 16, 16), dtypes.f32), bh.l1((1, 16, 16), dtypes.i32), to="place"))

  def test_reject_unknown_grid(self):
    with self.assertRaisesRegex(ValueError, "P150"):
      simulate(two_products.lower(*PRODUCTS, grid=bh.P100, to="trace"))

  def test_matmul(self):
    from examples.matmul_peak import matmul_peak
    a, b = bh.Buffer((10, 10, 256, 64, 16), dtypes.bf16), bh.Buffer((14, 3, 256, 16, 64), dtypes.bf16)
    small = bh.kernel(matmul_peak).lower(a, bh.Buffer((12, 3, 256, 16, 64), dtypes.bf16), grid=bh.P100A)
    self.assertEqual((small.binary.cores, small.outputs[0].shape[0]), (118, 118))
    for tail, stages, reads, packs in ((80, 6, 2622, 690), (80, 2, 2622, 690), (64, 6, 2850, 750)):
      p = bh.kernel(matmul_peak, slab_last=tail, a_stages=stages, fidelity=2).lower(a, b, to="place")
      r = simulate(p)
      self.assertEqual((r.bytes_read, r.bytes_written), (74448896, 33914880))
      self.assertEqual(sum(t.calls for t in r.transfers if t.kind == "multicast"), reads)
      self.assertEqual(sum(t.delivered for t in r.transfers), 866123776)
      self.assertEqual(r.workers[0].ops["FPU"], 7680)
      self.assertEqual(r.workers[0].ops["PACK"], packs)

  def test_bhgraph5_encode_includes_sync_noc_and_priors(self):
    import numpy as np
    from tinybh.sim import EDGE_DIM, GLOBAL_DIM, NODE_DIM, WEIGHT_DIM, encode
    from tinybh.sim.graph import KIND_IDX

    p = two_products.lower(*PRODUCTS, to="place")
    nodes, roles, weights, edges, efeats, glob = encode(p)
    self.assertEqual(nodes.shape[1], NODE_DIM)
    self.assertEqual(weights.shape[1], WEIGHT_DIM)
    self.assertEqual(efeats.shape[1], EDGE_DIM)
    self.assertEqual(glob.shape, (GLOBAL_DIM,))
    self.assertTrue(np.isfinite(nodes).all())
    self.assertTrue(np.isfinite(weights).all())
    self.assertTrue(np.isfinite(glob).all())
    # Isolated boop-docs priors must be populated (local compute + NoC traffic).
    self.assertGreater(float(weights[:, 2].sum()), 0.0)
    self.assertGreater(float(weights[:, 3].sum() + weights[:, 4].sum()), 0.0)
    # SYNC ops must be present as explicit nodes and rel=3 edges.
    n_sync_nodes = int((nodes[:, KIND_IDX["SYNC"]] == 1.0).sum())
    n_sync_edges = int((edges[:, 1] == 3).sum()) if len(edges) else 0
    self.assertGreater(n_sync_nodes, 0)
    self.assertGreater(n_sync_edges, 0)
    # Distinct DRAM read schedules (shared vs disjoint) must produce distinct NoC features.
    p_shared = read.specialize(n=4).lower(bh.Buffer((138 * 128, 16, 16), dtypes.f32), stride=0, to="place")
    p_disjoint = read.specialize(n=4).lower(bh.Buffer((138 * 128, 16, 16), dtypes.f32), stride=128, to="place")
    n_s, *_ = encode(p_shared, params={"stride": 0})
    n_d, *_ = encode(p_disjoint, params={"stride": 128})
    self.assertFalse(np.allclose(n_s, n_d))

  def test_bhgraph5_predict_cycles_cpp(self):
    from tinybh.sim import DEFAULT_WEIGHTS, predict_cycles

    if not DEFAULT_WEIGHTS.exists():
      self.skipTest("no trained weights present")
    p = two_products.lower(*PRODUCTS, to="place")
    cyc = predict_cycles(p)
    self.assertGreater(cyc, 1000.0)
    # Shared single-bank read should be predicted slower than disjoint contiguous read.
    p_shared = read.specialize(n=4).lower(bh.Buffer((138 * 128, 16, 16), dtypes.f32), stride=0, to="place")
    p_disjoint = read.specialize(n=4).lower(bh.Buffer((138 * 128, 16, 16), dtypes.f32), stride=128, to="place")
    c_shared = predict_cycles(p_shared, params={"stride": 0})
    c_disjoint = predict_cycles(p_disjoint, params={"stride": 128})
    self.assertGreater(c_shared, c_disjoint)


