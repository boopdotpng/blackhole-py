"""BHGraph7 cycle-model graph encoding and C++ inference tests."""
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


def test_bhgraph7_encode_includes_sync_noc_and_priors():
  p = two_products.lower(*PRODUCTS, to="place")
  nodes, _, weights, edges, efeats, glob = encode(p)
  assert nodes.shape[1] == NODE_DIM
  assert weights.shape[1] == WEIGHT_DIM
  assert efeats.shape[1] == EDGE_DIM
  assert glob.shape == (GLOBAL_DIM,)
  assert np.isfinite(nodes).all() and np.isfinite(weights).all() and np.isfinite(glob).all()
  assert float(weights[:, 1].sum()) > 0.0
  assert float(weights[:, 2].sum() + weights[:, 3].sum()) > 0.0
  n_sync_nodes = int((nodes[:, KIND_IDX["SYNC"]] == 1.0).sum())
  n_sync_edges = int((edges[:, 1] == 2).sum()) if len(edges) else 0
  assert n_sync_nodes > 0 and n_sync_edges > 0

  p_shared = read.specialize(n=4).lower(bh.Buffer((140 * 128, 16, 16), dtypes.f32), stride=0, to="place")
  p_disjoint = read.specialize(n=4).lower(bh.Buffer((140 * 128, 16, 16), dtypes.f32), stride=128, to="place")
  n_s, *_ = encode(p_shared, params={"stride": 0})
  n_d, *_ = encode(p_disjoint, params={"stride": 128})
  assert not np.allclose(n_s, n_d)


def test_bhgraph7_encodes_all_12_op_primitives():
  @bh.kernel(cores=10)
  def k_comm(g, x):
    w = g.l1(x, shared=True)
    w[...] = x
    g.barrier(g.core.col)
    g.barrier(g.core.col)
    r = w.remote_read((0, 0))
    out = g.l1((1, 16), dtypes.i32)
    out.store_l1(0, g.core.id)
    return r, out

  @bh.kernel(cores=1)
  def k_while(g, x):
    out = g.dram((1, 16, 16))
    for i, s in g.loop(4, carry=dict(acc=bh.zeros((16, 16)))):
      s.next(acc=s.acc + x[i].read())
    for _, w in g.loop(4, cond=lambda i, w: w.k < 2, carry=dict(acc=s.acc, k=0)):
      w.next(acc=w.acc + 1.0, k=w.k + 1)
    out[0] = w.acc.pack(mask=(8, 12), fill=float("-inf"))
    return out

  p1 = k_comm.lower(bh.Buffer((1, 16, 16), dtypes.f32, l1=True), to="place")
  n1, _, w1, _, _, g1 = encode(p1)
  assert np.isfinite(n1).all() and np.isfinite(w1).all() and np.isfinite(g1).all()
  assert g1[10] == 0.0  # not Ethernet exchange
  assert g1[18] == 1.0  # DMA/COMM/SCALAR only (no TRISC)
  for kname in ("L1_COPY", "BARRIER", "REMOTE_READ", "STORE_L1"):
    assert float(n1[:, KIND_IDX[kname]].sum()) > 0.0, kname

  p2 = k_while.lower(bh.Buffer((4, 16, 16), dtypes.f32), to="place")
  n2, _, w2, _, _, g2 = encode(p2)
  assert np.isfinite(n2).all() and np.isfinite(w2).all() and np.isfinite(g2).all()
  assert g2[10] == 0.0 and g2[18] == 0.0
  for kname in ("DRAM_READ", "STEP", "PACK"):
    assert float(n2[:, KIND_IDX[kname]].sum()) > 0.0, kname

  @bh.kernel(cores=1)
  def k_while_param(g, x):
    lim = g.param("lim", 1, 33)
    for i, s in g.loop(32, cond=lambda i, s: s.k < lim, carry=dict(acc=bh.zeros((16, 16)), k=0)):
      s.next(acc=s.acc + x[i % 4].read(), k=s.k + 1)
    return s.acc.pack()
  pw = k_while_param.lower(bh.Buffer((4, 16, 16), dtypes.f32), lim=8, to="place")
  _, _, w_lo, _, _, _ = encode(pw, params={"lim": 2})
  _, _, w_hi, _, _, _ = encode(pw, params={"lim": 24})
  assert float(w_hi[:, 0].max()) > float(w_lo[:, 0].max()) * 5.0


def test_training_and_cpp_inference_agree(tmp_path):
  torch = pytest.importorskip("torch")
  from extra.sim.model import CycleModel, pack_batch, save_weights
  from tinybh.sim import Predictor

  with torch.random.fork_rng(devices=[]), torch.no_grad():
    torch.manual_seed(42)
    model = CycleModel(hidden=16, depth=2).eval()
    path = tmp_path / "weights.bin"
    save_weights(model, path)
    program = two_products.lower(*PRODUCTS, to="place")
    expected = 2 ** model(pack_batch([encode(program)])).item()
    assert Predictor(path).cycles(program) == pytest.approx(expected, rel=1e-4)


@pytest.mark.skipif(not DEFAULT_WEIGHTS.exists(), reason="no trained weights present")
def test_bhgraph7_predict_cycles_cpp():
  p = two_products.lower(*PRODUCTS, to="place")
  assert predict_cycles(p) > 1000.0
  p_shared = read.specialize(n=4).lower(bh.Buffer((140 * 128, 16, 16), dtypes.f32), stride=0, to="place")
  p_disjoint = read.specialize(n=4).lower(bh.Buffer((140 * 128, 16, 16), dtypes.f32), stride=128, to="place")
  assert predict_cycles(p_shared, params={"stride": 0}) > predict_cycles(p_disjoint, params={"stride": 128})
