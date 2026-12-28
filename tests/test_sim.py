"""BHGraph6 cycle-model graph encoding and C++ inference tests."""
from __future__ import annotations

import numpy as np
import pytest

import tinybh as bh
from tinybh import dtypes
from tinybh.sim import DEFAULT_WEIGHTS, EDGE_DIM, GLOBAL_DIM, NODE_DIM, WEIGHT_DIM, encode, predict_cycles
from tinybh.sim.graph import KIND_IDX

PRODUCTS = bh.Buffer((8, 1, 16), dtypes.bf16, l1=True), bh.Buffer((2, 8, 4, 16, 16), dtypes.bf16)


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
  return x[start:start + n].read()[:1].pack()


def test_bhgraph6_encode_includes_sync_noc_and_priors():
  p = two_products.lower(*PRODUCTS, to="place")
  nodes, _, weights, edges, efeats, glob = encode(p)
  assert nodes.shape[1] == NODE_DIM
  assert weights.shape[1] == WEIGHT_DIM
  assert efeats.shape[1] == EDGE_DIM
  assert glob.shape == (GLOBAL_DIM,)
  assert np.isfinite(nodes).all() and np.isfinite(weights).all() and np.isfinite(glob).all()
  assert float(weights[:, 2].sum()) > 0.0
  assert float(weights[:, 3].sum() + weights[:, 4].sum()) > 0.0
  n_sync_nodes = int((nodes[:, KIND_IDX["SYNC"]] == 1.0).sum())
  n_sync_edges = int((edges[:, 1] == 3).sum()) if len(edges) else 0
  assert n_sync_nodes > 0 and n_sync_edges > 0

  p_shared = read.specialize(n=4).lower(bh.Buffer((140 * 128, 16, 16), dtypes.f32), stride=0, to="place")
  p_disjoint = read.specialize(n=4).lower(bh.Buffer((140 * 128, 16, 16), dtypes.f32), stride=128, to="place")
  n_s, *_ = encode(p_shared, params={"stride": 0})
  n_d, *_ = encode(p_disjoint, params={"stride": 128})
  assert not np.allclose(n_s, n_d)


def test_bhgraph6_encodes_all_12_op_primitives():
  @bh.kernel(cores=10)
  def k_comm(g, x, ids):
    w = g.l1(x, shared=True)
    w[...] = x
    g.barrier(g.core.col)
    g.barrier(g.core.col)
    r = w.remote_read((0, 0))
    out = g.l1((1, 16), dtypes.i32)
    _, n = r.route(to_core=ids.scalar(0), capacity=10, group=g.core.col)
    out.store_l1(0, n)
    return out

  @bh.kernel(cores=2)
  def k_chan_while(g, x):
    out = g.dram((1, 16, 16))
    ch = g.channel((16, 16), dtypes.f32, depth=2, src=0, dst=1)
    with g.role(0):
      for i in g.loop(4): ch.push(x[i].read())
    with g.role(1):
      for _, s in g.loop(4, carry=dict(acc=bh.zeros((16, 16)))):
        s.next(acc=s.acc + ch.pop().shift_rows(1))
      for _, w in g.while_loop(lambda i, w: w.k < 2, max_trips=4, carry=dict(acc=s.acc, k=0)):
        w.next(acc=w.acc + 1.0, k=w.k + 1)
      out[0] = w.acc.pack(mask=(8, 12), fill=float("-inf"))
    return out

  p1 = k_comm.lower(bh.Buffer((1, 16, 16), dtypes.f32, l1=True), bh.Buffer((1, 16), dtypes.i32, l1=True), to="place")
  n1, _, w1, _, _, g1 = encode(p1)
  assert np.isfinite(n1).all() and np.isfinite(w1).all() and np.isfinite(g1).all()
  assert g1[16] == 0.0  # not Ethernet exchange
  assert g1[24] == 1.0  # DMA/COMM/SCALAR only (no TRISC)
  for kname in ("L1_COPY", "BARRIER", "REMOTE_READ", "ROUTE", "STORE_L1"):
    assert float(n1[:, KIND_IDX[kname]].sum()) > 0.0, kname

  p2 = k_chan_while.lower(bh.Buffer((4, 16, 16), dtypes.f32), to="place")
  n2, _, w2, _, _, g2 = encode(p2)
  assert np.isfinite(n2).all() and np.isfinite(w2).all() and np.isfinite(g2).all()
  assert g2[16] == 0.0 and g2[24] == 0.0
  for kname in ("DRAM_READ", "PUSH", "POP", "SHUFFLE", "STEP", "PACK"):
    assert float(n2[:, KIND_IDX[kname]].sum()) > 0.0, kname


@pytest.mark.skipif(not DEFAULT_WEIGHTS.exists(), reason="no trained weights present")
def test_bhgraph6_predict_cycles_cpp():
  p = two_products.lower(*PRODUCTS, to="place")
  assert predict_cycles(p) > 1000.0
  p_shared = read.specialize(n=4).lower(bh.Buffer((140 * 128, 16, 16), dtypes.f32), stride=0, to="place")
  p_disjoint = read.specialize(n=4).lower(bh.Buffer((140 * 128, 16, 16), dtypes.f32), stride=128, to="place")
  assert predict_cycles(p_shared, params={"stride": 0}) > predict_cycles(p_disjoint, params={"stride": 128})
