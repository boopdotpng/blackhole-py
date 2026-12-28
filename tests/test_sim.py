import unittest

import tinybh as bh
from tinybh import dtypes

PRODUCTS = bh.l1((8, 1, 16), dtypes.bf16), bh.Buffer((2, 8, 4, 16, 16), dtypes.bf16)


@bh.kernel(cores=1)
def two_products(g, x, w):
  for k, s in g.loop(8, carry=dict(a=bh.zeros((1, 64)), b=bh.zeros((1, 64)))):
    a, b = (w[j, k].read().view(16, 64) for j in range(2))
    s.next(a=s.a + x[k] @ a, b=s.b + x[k] @ b)
  out = g.dram((2, 1, 64))
  out[...] = bh.stack(s.a, s.b)
  return out


@bh.kernel
def read(g, x, *, n):
  stride = g.param("stride", 0, 129)
  start = g.core.id * stride
  return x[start:start+n].read()[:1].pack()


class TestSim(unittest.TestCase):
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
    self.assertGreater(float(weights[:, 2].sum()), 0.0)
    self.assertGreater(float(weights[:, 3].sum() + weights[:, 4].sum()), 0.0)
    n_sync_nodes = int((nodes[:, KIND_IDX["SYNC"]] == 1.0).sum())
    n_sync_edges = int((edges[:, 1] == 3).sum()) if len(edges) else 0
    self.assertGreater(n_sync_nodes, 0)
    self.assertGreater(n_sync_edges, 0)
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
    p_shared = read.specialize(n=4).lower(bh.Buffer((138 * 128, 16, 16), dtypes.f32), stride=0, to="place")
    p_disjoint = read.specialize(n=4).lower(bh.Buffer((138 * 128, 16, 16), dtypes.f32), stride=128, to="place")
    c_shared = predict_cycles(p_shared, params={"stride": 0})
    c_disjoint = predict_cycles(p_disjoint, params={"stride": 128})
    self.assertGreater(c_shared, c_disjoint)
