"""Offline emit, packing equivalence, and self-simulation tests for `examples/train_bhgraph.py`."""
from __future__ import annotations

import numpy as np
import pytest

from examples.train_bhgraph import (
  BHGraphConfig,
  BHGraphTrainer,
  DIR_RELS,
  NUM_ENG,
  _weights_match_dims,
  pack_dense_batch,
  pack_glob_h1_weight,
  predict_queue_cycles,
  tile_mat,
  unpack_glob_h1_weight,
  untile_mat,
)
from tinybh.runtime import P150
from tinybh.sim import DEFAULT_WEIGHTS, EDGE_DIM, GLOBAL_DIM, NODE_DIM, NUM_RELS


def test_offline_emit_and_self_sim():
  for n_pad, bs in ((64, 140), (128, 16)):
    cfg = BHGraphConfig(hidden=64, depth=4, rel_dim=16, n_pad=n_pad)
    trainer = BHGraphTrainer(cfg=cfg, batch_size=bs, offline=True, grid=P150)
    q = trainer.trace_offline(run_opt=True)
    uniq = {p.binary.pid: p for _, p in q.launches}
    assert len(q.launches) > 50 and len(uniq) > 10
    peak_l1 = max(p.binary.l1_end for p in uniq.values())
    assert peak_l1 < 1024 * 1024
    if _weights_match_dims(DEFAULT_WEIGHTS) and bs == 140:
      total_cyc, rows = predict_queue_cycles(q)
      assert total_cyc > 1e5 and len(rows) > 10


def test_weight_pack_roundtrip():
  cfg = BHGraphConfig(hidden=64, depth=4, rel_dim=16, n_pad=64)
  rng = np.random.default_rng(0)
  w_g = rng.standard_normal((2 * cfg.hidden + GLOBAL_DIM + NUM_ENG, cfg.hidden)).astype(np.float32)
  assert np.allclose(unpack_glob_h1_weight(pack_glob_h1_weight(w_g, cfg), cfg), w_g)
  m = rng.standard_normal((64, 128)).astype(np.float32)
  assert np.allclose(untile_mat(tile_mat(m), 64, 128), m)


def test_dense_adj_matches_sparse_mpnn_with_duplicate_edges():
  torch = pytest.importorskip("torch")
  from extra.sim.model import BiMPNNLayer

  cfg = BHGraphConfig(hidden=64, depth=1, rel_dim=16, n_pad=64)
  rng = np.random.default_rng(7)
  nv = 23
  nodes = rng.uniform(0.0, 1.0, (nv, NODE_DIM)).astype(np.float32)
  roles = rng.integers(-1, 5, size=(nv,), dtype=np.int32)
  weights = rng.uniform(0.1, 100.0, (nv, 4)).astype(np.float32)
  # Deliberately include duplicate (dst, rel, src) edges with distinct edge features
  edges = np.array([[1, 0, 0], [1, 0, 0], [2, 1, 1], [0, 2, 5], [5, 3, 2], [5, 3, 2]], dtype=np.int32)
  efeats = rng.uniform(0.0, 1.0, (len(edges), EDGE_DIM)).astype(np.float32)
  glob = rng.uniform(0.0, 1.0, (GLOBAL_DIM,)).astype(np.float32)

  packed = pack_dense_batch([(nodes, roles, weights, edges, efeats, glob)], np.array([12.0], np.float32), 1, cfg)
  adj = packed["adj"][0].transpose(0, 1, 2, 4, 3, 5).reshape(DIR_RELS, 3, cfg.n_pad, cfg.n_pad)

  torch.manual_seed(3)
  layer = BiMPNNLayer(cfg.hidden, cfg.rel_dim)
  with torch.no_grad():
    layer.edge_w.uniform_(-0.5, 0.5)
    h = torch.randn(nv, cfg.hidden)
    m = layer.msg(h).view(nv, DIR_RELS, cfg.rel_dim)
    ew = layer.edge_w.numpy()
    m_pad = np.zeros((cfg.n_pad, DIR_RELS, cfg.rel_dim), dtype=np.float32)
    m_pad[:nv] = m.numpy()
    dense_agg = np.zeros((nv, DIR_RELS, cfg.rel_dim), dtype=np.float32)
    for r in range(DIR_RELS):
      a_r = adj[r, 0] + ew[r, 0] * adj[r, 1] + ew[r, 1] * adj[r, 2]
      dense_agg[:, r] = (a_r @ m_pad[:, r])[:nv]

    # Compare against PyTorch BiMPNNLayer output
    e_dst = torch.from_numpy(edges[:, 0].astype(np.int64))
    e_rel = torch.from_numpy(edges[:, 1].astype(np.int64))
    e_src = torch.from_numpy(edges[:, 2].astype(np.int64))
    e_feat = torch.from_numpy(efeats)
    out_pt = layer(h, e_dst, e_rel, e_src, e_feat).numpy()
    agg_t = torch.from_numpy(dense_agg.reshape(nv, DIR_RELS * cfg.rel_dim))
    out_dense = (h + torch.nn.functional.silu(layer.norm(layer.upd(torch.cat((h, agg_t), dim=-1))))).numpy()
    assert np.allclose(out_dense, out_pt, atol=1e-5, rtol=1e-5)
